"""E2E: worker_index, run_id, carrier, and specialized_from reach HookContext inside a real spawned
MULTIPROCESSING worker process, for two independent root FeatureGroups (two workers).

An Extender's own instance state does not propagate back from a spawned child via the manager
proxy, so the recording extender here writes captured values to a file instead, read back by
the parent process after the run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup
from mloda.user import Feature, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework

_CARRIER = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}


class _WorkerIndexFeatureGroupOne(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"worker_index_e2e_col_one"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"worker_index_e2e_col_one": [1, 2, 3]}


class _WorkerIndexFeatureGroupTwoParent(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"worker_index_e2e_col_two"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"worker_index_e2e_col_two": [4, 5, 6]}


class _WorkerIndexFeatureGroupTwo(_WorkerIndexFeatureGroupTwoParent):
    """Subclass that replaces its parent via subclass preference."""


_ENABLED = PluginCollector.enabled_feature_groups(
    {_WorkerIndexFeatureGroupOne, _WorkerIndexFeatureGroupTwoParent, _WorkerIndexFeatureGroupTwo}
)


class _WorkerIndexRecordingExtender(Extender):
    """Writes worker_index/run_id/carrier/specialized_from to output_path as JSON, filtered to target_feature_group."""

    def __init__(self, output_path: Path, target_feature_group: type[FeatureGroup], priority: int = 100) -> None:
        self.priority = priority
        self._output_path = output_path
        self._target_feature_group_name = f"{target_feature_group.__module__}.{target_feature_group.__qualname__}"

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        context = HookContext.current()
        assert context is not None
        if context.feature_group_class == self._target_feature_group_name:
            self._output_path.write_text(
                json.dumps(
                    {
                        "worker_index": context.worker_index,
                        "run_id": context.run_id,
                        "plan_id": context.plan_id,
                        "structure_hash": context.structure_hash,
                        "content_hash": context.content_hash,
                        "step_uuid": str(context.step_uuid),
                        "carrier": context.carrier,
                        "specialized_from": list(context.specialized_from),
                    }
                )
            )
        return result


@pytest.mark.timeout(30)
class TestWorkerIndexReachesHookContextUnderMultiprocessing:
    def test_two_independent_root_feature_groups_each_see_a_worker_index_in_zero_or_one(
        self, tmp_path: Path, flight_server: Any
    ) -> None:
        output_one = tmp_path / "worker_index_one.txt"
        output_two = tmp_path / "worker_index_two.txt"
        extender_one = _WorkerIndexRecordingExtender(output_one, _WorkerIndexFeatureGroupOne)
        extender_two = _WorkerIndexRecordingExtender(output_two, _WorkerIndexFeatureGroupTwo)

        session = mloda.prepare(
            [
                Feature(name="worker_index_e2e_col_one"),
                Feature(name="worker_index_e2e_col_two"),
            ],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            function_extender={extender_one, extender_two},
        )

        session.run(
            parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            flight_server=flight_server,
            carrier=_CARRIER,
        )

        assert output_one.exists(), "extender_one never observed its feature group's calculate_feature call"
        assert output_two.exists(), "extender_two never observed its feature group's calculate_feature call"

        recorded_one = json.loads(output_one.read_text())
        recorded_two = json.loads(output_two.read_text())

        seen_indices = {recorded_one["worker_index"], recorded_two["worker_index"]}
        assert seen_indices == {0, 1}

        # run_id/carrier must survive the real pickle boundary into the spawned child unchanged.
        assert recorded_one["plan_id"] == session.plan_id
        assert recorded_two["plan_id"] == session.plan_id
        assert session.plan_context.structure_hash is not None
        assert recorded_one["structure_hash"] == session.plan_context.structure_hash
        assert recorded_two["structure_hash"] == session.plan_context.structure_hash
        assert session.plan_context.content_hash is not None
        assert recorded_one["content_hash"] == session.plan_context.content_hash
        assert recorded_two["content_hash"] == session.plan_context.content_hash
        assert recorded_one["run_id"] is not None
        assert recorded_one["run_id"] == recorded_two["run_id"]
        assert recorded_one["run_id"] != session.plan_id
        assert recorded_one["carrier"] == _CARRIER
        assert recorded_two["carrier"] == _CARRIER

        # step_uuid must match the plan's compute step for that feature group, across the worker boundary.
        plan = session.resolved_plan()
        for feature_group, recorded in (
            (_WorkerIndexFeatureGroupOne, recorded_one),
            (_WorkerIndexFeatureGroupTwo, recorded_two),
        ):
            step = next(s for s in plan if s.step_kind == "compute" and s.feature_group is feature_group)
            assert step.step_uuid is not None
            assert recorded["step_uuid"] != "None"
            assert recorded["step_uuid"] == str(step.step_uuid)
        assert recorded_one["step_uuid"] != recorded_two["step_uuid"]

        # specialized_from must also survive the boundary: the subclass names its replaced parent.
        parent = _WorkerIndexFeatureGroupTwoParent
        assert recorded_two["specialized_from"] == [f"{parent.__module__}.{parent.__qualname__}"]
        assert recorded_one["specialized_from"] == []

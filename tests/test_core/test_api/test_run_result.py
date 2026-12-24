"""Tests for run results that know their run.

Contract under test:
  * ``mloda.core.api.run_result.RunResult`` is the return type of ``mlodaAPI.run_all``. It IS the
    results list (drop-in for every existing list use) and additionally exposes a read-only
    ``plan`` property returning ``list[PlanStep]``, the resolved plan of the run that produced it.
  * ``mloda.core.api.run_result.ResultStream`` is the return type of ``mlodaAPI.stream_all``. It
    iterates exactly like the old generator, satisfies ``collections.abc.Generator``, is not a
    list, and exposes the same ``plan`` property, available before any element is consumed.
  * ``stream_all`` plans eagerly: an unresolvable request raises at the call, not at iteration.
  * One planning pass per one-shot call: ``run_all`` constructs exactly one Engine and accessing
    ``plan`` afterwards constructs no further Engine.
  * Both classes expose read-only ``run_id``/``plan_id``, the run's ``HookContext`` ids, set on a
    stream before consumption.
  * Both classes are exported from ``mloda.user``.
  * ``RunResult.frames()`` pairs each frame with the compute ``PlanStep`` that produced it, by
    ``step_uuid``, not by list position.
  * ``RunResult.frame_for(feature)`` returns the frame whose compute step requested the feature: a
    ``str`` matches by name, a ``Feature`` also by its group options, split context, connection,
    compute framework, domain and feature_group; no match or an ambiguous name raises ``ValueError``.

The chained ``plan_info_sales__mean_aggr`` request reuses the feature groups registered by
``tests/test_core/test_api/test_plan_info.py`` so no new registry-wide data creator group's name claim is made.
"""

import collections.abc
import copy
import dataclasses
import pickle  # nosec B403
import threading
import time
from collections.abc import Callable
from decimal import Decimal
from enum import Enum, IntEnum, StrEnum
from fractions import Fraction
from typing import Any, cast
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

# Aliased: a bare ``import mloda.user`` would bind the name ``mloda`` to the package and collide
# with the ``mloda`` mlodaAPI alias imported below.
import mloda.core.api.plan_info as plan_info
import mloda.user as mloda_user
from mloda.core.prepare.stable_text import stable_text
from mloda.core.api.request import Engine
from mloda.core.api.run_result import request_indices, steps_for_feature
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext
from mloda.provider import ComputeFramework, FeatureSet, DataCreatorFeatureGroup, PropertySpec
from mloda.user import Feature, Options, ParallelizationMode, PlanStep, PluginCollector, mloda, mlodaAPI
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pandas import PandasAggregation
from tests.test_core.test_abstract_plugins.test_multi_column_auto_resolution import (
    MultiColumnProducer,
    MultiColumnTestDataCreator,
)
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.credential_handle import handle_option_keys
from mloda.core.abstract_plugins.components.failed_rows import FailedRows
from mloda.core.abstract_plugins.components.hashable_dict import HashableDict
from mloda.core.abstract_plugins.components.credential import Credential
from mloda.core.abstract_plugins.components.run_outcome import RunOutcome
from mloda.core.abstract_plugins.components.step_duration import StepDuration
from tests.helpers.column_twin_groups import DomainPSource, DomainSSource
from tests.helpers.credential_handle_stubs import HANDLE_KEY, ChsRawSecretFG, ChsVaultFG
from tests.test_core.test_api.feature_config.test_feature_config_feature_group_scope import (
    ConfigScopeSourceA,
    ConfigScopeSourceB,
)
from tests.test_core.test_api.test_plan_info import PlanInfoPandasSource

_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoPandasSource, AggregatedFeatureGroup})

# A chained request: an aggregated feature over a source feature.
_CHAINED_FEATURES: list[Feature | str] = ["plan_info_sales__mean_aggr"]

# Two feature groups resolve here, so the stream yields two elements and can be closed early.
_TWO_GROUP_FEATURES: list[Feature | str] = ["plan_info_sales", "plan_info_sales__mean_aggr"]

_PROBE_VALUES = {"A": [1, 2, 3], "B": [10, 20, 30]}


class RunResultProbe(DataCreatorFeatureGroup):
    """Root source whose column values depend on the ``source_table`` group option."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_probe_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        assert features.options is not None
        return pd.DataFrame({"run_result_probe_value": _PROBE_VALUES[features.options.get("source_table")]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


_PROBE_PLUGINS = PluginCollector.enabled_feature_groups({RunResultProbe})


class RunResultSleepProbe(DataCreatorFeatureGroup):
    """Root source whose calculate_feature sleeps a short, fixed time."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_sleep_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        time.sleep(_SLEEP_SECONDS)
        return pd.DataFrame({"run_result_sleep_value": [1]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


_SLEEP_SECONDS = 0.05
_SLEEP_LOWER_BOUND = 0.04
_SLEEP_PLUGINS = PluginCollector.enabled_feature_groups({RunResultSleepProbe})


def _run_sleep(mode: ParallelizationMode = ParallelizationMode.SYNC, extenders: set[Extender] | None = None) -> Any:
    return mlodaAPI.run_all(
        ["run_result_sleep_value"],
        compute_frameworks=[PandasDataFrame],
        parallelization_modes={mode},
        plugin_collector=_SLEEP_PLUGINS,
        function_extender=extenders,
    )


class _CalcExtender(Extender):
    """Calculate-hook extender with an optional pre-sleep, a post-call duration write, and a skip switch."""

    def __init__(self, pre_sleep: float = 0.0, write_duration: float | None = None, call_func: bool = True) -> None:
        self.priority = 100
        self.pre_sleep = pre_sleep
        self.write_duration = write_duration
        self.call_func = call_func

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        time.sleep(self.pre_sleep)
        if not self.call_func:
            return pd.DataFrame({"run_result_sleep_value": [1]})
        result = func(*args, **kwargs)
        if self.write_duration is not None:
            context = HookContext.current()
            assert context is not None
            context.duration_seconds = self.write_duration
        return result


class _LoadOnlyExtender(Extender):
    """Wraps only INPUT_DATA_LOAD, so the calculate hook has no extender."""

    def __init__(self) -> None:
        self.priority = 100

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.INPUT_DATA_LOAD}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)


class RunResultNestedOuter(DataCreatorFeatureGroup):
    """Outer source that runs the sleeping probe inside its own calculate_feature."""

    inner_durations: list[Any] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_nested_outer_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.inner_durations.append(_run_sleep().step_durations)
        return pd.DataFrame({"run_result_nested_outer_value": [1]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class RunResultOrderProbe(DataCreatorFeatureGroup):
    """The "slow" role blocks on a class-level gate until "fast" signals it, then adds a short
    delay so a single THREADING poll pass can't hide the fix (a class attribute, since a
    threading.Event in Options wouldn't survive Engine.compute()'s per-step deepcopy)."""

    _gate: threading.Event = threading.Event()

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_order_probe_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        assert features.options is not None
        role = features.options.get("role")
        if role == "slow":
            assert cls._gate.wait(timeout=5.0), "fast role never signalled the gate"
            time.sleep(0.25)
        elif role == "fast":
            cls._gate.set()
        return pd.DataFrame({"run_result_order_probe_value": [features.options.get("probe_id")]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


_ORDER_PROBE_PLUGINS = PluginCollector.enabled_feature_groups({RunResultOrderProbe})


def _order_probe_feature(probe_id: str, role: str | None = None) -> Feature:
    context: dict[str, Any] = {} if role is None else {"role": role}
    return Feature("run_result_order_probe_value", options=Options(group={"probe_id": probe_id}, context=context))


def _order_probe_ids_in_plan(plan: list[PlanStep]) -> list[str]:
    """The requested probe_id of each order-probe compute step, in plan order."""
    ids: list[str] = []
    for step in plan:
        if step.step_kind != "compute" or "run_result_order_probe_value" not in step.feature_names:
            continue
        assert step.feature_set_options is not None
        ids.append(step.feature_set_options.get("probe_id"))
    return ids


def _run_sync(
    features: list[Feature | str],
    plugins: PluginCollector,
    data_access_collection: DataAccessCollection | None = None,
) -> Any:
    return mlodaAPI.run_all(
        features,
        data_access_collection=data_access_collection,
        compute_frameworks=[PandasDataFrame],
        parallelization_modes={ParallelizationMode.SYNC},
        plugin_collector=plugins,
    )


def _run_probe(features: list[Feature | str], data_access_collection: DataAccessCollection | None = None) -> Any:
    return _run_sync(features, _PROBE_PLUGINS, data_access_collection)


# Helpers return Any on purpose: the concrete return types (RunResult/ResultStream) are exactly
# what these tests assert at runtime.
def _run_all(features: list[Feature | str] | None = None) -> Any:
    return mlodaAPI.run_all(
        features if features is not None else _CHAINED_FEATURES,
        compute_frameworks=[PandasDataFrame],
        parallelization_modes={ParallelizationMode.SYNC},
        plugin_collector=_PLUGINS,
    )


def _stream_all(features: list[Feature | str] | None = None) -> Any:
    return mlodaAPI.stream_all(
        features if features is not None else _CHAINED_FEATURES,
        compute_frameworks=[PandasDataFrame],
        parallelization_modes={ParallelizationMode.SYNC},
        plugin_collector=_PLUGINS,
    )


class TestRunAllReturnsRunResult:
    """run_all returns a RunResult that is a list in every observable way."""

    def test_run_all_returns_a_run_result(self) -> None:
        from mloda.user import RunResult

        results = _run_all()

        assert type(results) is RunResult
        assert isinstance(results, list)

    def test_run_result_behaves_like_a_plain_list(self) -> None:
        """Backward-compat pin: len, indexing, iteration and equality with a plain list."""
        results = _run_all()

        as_list = list(results)
        assert results == as_list
        assert len(results) == len(as_list) == 1
        assert results[0] is as_list[0]
        assert [item for item in results] == as_list
        assert "plan_info_sales__mean_aggr" in results[0].columns


class TestRunResultPlan:
    """results.plan is the resolved plan of the run that produced the results."""

    def test_plan_is_a_list_of_plan_steps(self) -> None:
        results = _run_all()

        plan = results.plan

        assert isinstance(plan, list)
        assert len(plan) > 0
        assert all(isinstance(step, PlanStep) for step in plan)

    def test_repeated_plan_access_returns_equal_plans(self) -> None:
        results = _run_all()

        assert results.plan == results.plan

    @pytest.mark.parametrize("name", ["plan", "run_id", "plan_id", "step_durations"])
    def test_plan_and_ids_are_read_only(self, name: str) -> None:
        results = _run_all()

        with pytest.raises(AttributeError):
            setattr(results, name, [])

    def test_chained_request_plan_contains_the_aggregation_compute_step(self) -> None:
        """The plan names the concrete aggregation group and framework."""
        results = _run_all()

        compute_steps = [step for step in results.plan if step.step_kind == "compute"]
        aggregation_steps = [step for step in compute_steps if "plan_info_sales__mean_aggr" in step.feature_names]
        assert len(aggregation_steps) == 1, f"expected one aggregation step, got {compute_steps}"

        aggregation = aggregation_steps[0]
        assert aggregation.feature_group is AggregatedFeatureGroup
        assert aggregation.implementation is PandasAggregation
        assert aggregation.compute_framework is PandasDataFrame

    def test_plan_equals_resolved_plan_of_an_equivalent_prepared_session(self) -> None:
        results = _run_all()

        session = mloda.prepare(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_PLUGINS,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        assert results.plan == session.resolved_plan()
        session_results = session.run(parallelization_modes={ParallelizationMode.SYNC})
        assert session_results.plan == session.resolved_plan()


class TestRunResultArtifacts:
    """RunResult.artifacts is the artifacts dict of the run, the same object passed in (the attribute is read-only)."""

    def test_artifacts_default_to_an_empty_dict(self) -> None:
        from mloda.user import RunResult

        assert RunResult([], []).artifacts == {}

    def test_artifacts_are_the_passed_object_not_a_copy(self) -> None:
        from mloda.user import RunResult

        saved: dict[str, Any] = {"feature": {"state": 1}}

        assert RunResult([], [], artifacts=saved).artifacts is saved

    def test_artifacts_are_read_only(self) -> None:
        with pytest.raises(AttributeError):
            _run_all().artifacts = {}

    def test_run_returns_the_runs_artifacts(self) -> None:
        session = mloda.prepare(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_PLUGINS,
        )

        results = session.run(parallelization_modes={ParallelizationMode.SYNC})

        assert results.artifacts == {}

    def test_artifacts_survive_pickle_round_trip(self) -> None:
        from mloda.user import RunResult

        loaded = pickle.loads(pickle.dumps(RunResult([], [], artifacts={"a": {"b": 1}})))  # nosec B301

        assert loaded.artifacts == {"a": {"b": 1}}

    @pytest.mark.parametrize(
        "extra",
        [
            {"failed_rows": (FailedRows("g", "c", (0,), "r"),)},
            {"artifacts": {}},
            {"step_durations": (StepDuration("g", uuid4(), 0.1),)},
        ],
    )
    def test_outcome_with_loose_kwarg_raises(self, extra: dict[str, Any]) -> None:
        from mloda.user import RunResult

        with pytest.raises(TypeError):
            RunResult([], [], outcome=RunOutcome(), **extra)

    def test_artifacts_come_from_the_outcome(self) -> None:
        from mloda.user import RunResult

        saved: dict[str, Any] = {"feature": {"state": 1}}

        assert RunResult([], [], outcome=RunOutcome(artifacts=saved)).artifacts is saved


class TestRunResultStepDurations:
    """One StepDuration per feature group step that completed calculate_feature, timed around that call only."""

    def test_step_durations_default_to_an_empty_tuple(self) -> None:
        from mloda.user import RunResult

        assert RunResult([], []).step_durations == ()

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    def test_one_entry_per_step_with_plan_uuid_and_lower_bound(self, mode: ParallelizationMode) -> None:
        from mloda.user import StepDuration

        results = _run_sleep(mode)

        assert isinstance(results.step_durations, tuple)
        [entry] = results.step_durations
        assert isinstance(entry, StepDuration)
        assert entry.feature_group == RunResultSleepProbe.get_class_name()
        [step] = [s for s in results.plan if s.step_kind == "compute"]
        assert entry.step_uuid == step.step_uuid
        assert entry.duration_seconds >= _SLEEP_LOWER_BOUND

    def test_prepared_session_runs_do_not_accumulate(self) -> None:
        session = mloda.prepare(
            ["run_result_sleep_value"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_SLEEP_PLUGINS,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        first = session.run(parallelization_modes={ParallelizationMode.SYNC})
        second = session.run(parallelization_modes={ParallelizationMode.SYNC})

        assert len(first.step_durations) == 1
        assert len(second.step_durations) == 1
        assert second.step_durations[0].duration_seconds >= _SLEEP_LOWER_BOUND

    def test_extender_own_time_is_not_counted(self) -> None:
        [entry] = _run_sleep(extenders={_CalcExtender(pre_sleep=1.0)}).step_durations

        assert entry.duration_seconds < 1.0

    def test_extender_cannot_overwrite_the_reported_value(self) -> None:
        [entry] = _run_sleep(extenders={_CalcExtender(write_duration=999)}).step_durations

        assert entry.duration_seconds >= _SLEEP_LOWER_BOUND
        assert entry.duration_seconds < 999

    def test_present_without_a_calculate_extender(self) -> None:
        [entry] = _run_sleep(extenders={_LoadOnlyExtender()}).step_durations

        assert entry.feature_group == RunResultSleepProbe.get_class_name()
        assert entry.duration_seconds >= _SLEEP_LOWER_BOUND

    def test_extender_that_skips_func_leaves_no_entry(self) -> None:
        assert _run_sleep(extenders={_CalcExtender(call_func=False)}).step_durations == ()

    def test_nested_run_is_not_counted_in_the_outer_result(self) -> None:
        RunResultNestedOuter.inner_durations.clear()

        results = mlodaAPI.run_all(
            ["run_result_nested_outer_value"],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups({RunResultNestedOuter, RunResultSleepProbe}),
        )

        assert [d.feature_group for d in results.step_durations] == [RunResultNestedOuter.get_class_name()]
        [inner] = RunResultNestedOuter.inner_durations
        assert [d.feature_group for d in inner] == [RunResultSleepProbe.get_class_name()]


class TestSinglePlanningPass:
    """run_all plans exactly once; reading the plan afterwards must not re-plan."""

    def test_run_all_constructs_one_engine_and_plan_access_adds_none(self) -> None:
        constructions: list[object] = []

        class CountingEngine(Engine):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                constructions.append(object())
                super().__init__(*args, **kwargs)

        with patch("mloda.core.api.request.Engine", CountingEngine):
            results = _run_all()
            assert len(constructions) == 1

            _ = results.plan
            assert len(constructions) == 1


class TestStreamAllReturnsResultStream:
    """stream_all returns a ResultStream: a Generator with a plan, not a list."""

    def test_stream_all_returns_a_result_stream(self) -> None:
        from mloda.user import ResultStream

        stream = _stream_all()

        assert isinstance(stream, ResultStream)
        assert isinstance(stream, collections.abc.Generator)
        assert not isinstance(stream, list)

    def test_plan_available_before_consumption_and_unchanged_after(self) -> None:
        stream = _stream_all()

        plan_before = stream.plan
        assert isinstance(plan_before, list)
        assert all(isinstance(step, PlanStep) for step in plan_before)
        assert any(step.step_kind == "compute" for step in plan_before)

        results = list(stream)
        assert len(results) == 1

        assert stream.plan == plan_before

    def test_stream_content_still_matches_run_all(self) -> None:
        """Backward-compat pin: list(stream_all(...)) equals run_all(...) content-wise."""
        streamed = list(_stream_all())
        ran = _run_all()

        assert len(streamed) == len(ran) == 1
        assert streamed[0]["plan_info_sales__mean_aggr"].tolist() == ran[0]["plan_info_sales__mean_aggr"].tolist()


class TestStreamAllPlansEagerly:
    """An unresolvable request must raise at the stream_all call, not at first iteration."""

    def test_unresolvable_feature_raises_at_the_call(self) -> None:
        # Deliberately no iteration: the bare call itself must raise.
        with pytest.raises(ValueError, match="No feature groups found") as raised:
            mlodaAPI.stream_all(
                ["run_result_unresolvable_647"],
                compute_frameworks=[PandasDataFrame],
                parallelization_modes={ParallelizationMode.SYNC},
                plugin_collector=_PLUGINS,
            )
        assert getattr(raised.value, "__notes__", None) is None


class TestStreamEarlyClose:
    """A partially consumed stream can be closed without error."""

    def test_close_after_first_element(self) -> None:
        from mloda.user import ResultStream

        stream = _stream_all(_TWO_GROUP_FEATURES)
        assert isinstance(stream, ResultStream)

        first = next(stream)
        assert first is not None

        stream.close()


class TestResultStreamArtifactsAndFailedRows:
    """ResultStream.artifacts, failed_rows and step_durations are empty until the stream is exhausted or closed."""

    def test_defaults_before_consumption_and_after_exhaustion(self) -> None:
        stream = _stream_all()

        assert stream.artifacts == {}
        assert stream.failed_rows == ()
        assert stream.step_durations == ()

        list(stream)

        assert stream.artifacts == {}
        assert stream.failed_rows == ()
        assert len(stream.step_durations) == 2

    def test_readable_after_early_close(self) -> None:
        stream = _stream_all(_TWO_GROUP_FEATURES)
        next(stream)

        stream.close()

        assert isinstance(stream.artifacts, dict)
        assert stream.failed_rows == ()
        assert len(stream.step_durations) >= 1

    def test_properties_are_read_only(self) -> None:
        stream = _stream_all()

        with pytest.raises(AttributeError):
            stream.artifacts = {}
        with pytest.raises(AttributeError):
            stream.failed_rows = ()
        with pytest.raises(AttributeError):
            stream.step_durations = ()

    def test_stream_run_exposes_them_and_session_does_not(self) -> None:
        session = mloda.prepare(_CHAINED_FEATURES, compute_frameworks=[PandasDataFrame], plugin_collector=_PLUGINS)

        stream = session.stream_run(parallelization_modes={ParallelizationMode.SYNC})
        list(stream)

        assert stream.artifacts == {}
        assert stream.failed_rows == ()
        assert not hasattr(session, "get_artifacts")


class TestPublicExports:
    """RunResult and ResultStream are exported from mloda.user and back the entry points."""

    def test_exported_from_user_and_defined_in_run_result_module(self) -> None:
        from mloda.core.api.run_result import ResultStream as ModuleResultStream
        from mloda.core.api.run_result import RunResult as ModuleRunResult
        from mloda.user import ResultStream, RunResult

        assert RunResult is ModuleRunResult
        assert ResultStream is ModuleResultStream
        assert "RunResult" in mloda_user.__all__
        assert "ResultStream" in mloda_user.__all__

    # The API is provisional: when this fails because the shape changed, update
    # docs/docs/in_depth/mloda-api.md and the registry testing guide example.
    def test_step_duration_is_exported_and_a_frozen_dataclass(self) -> None:
        from mloda.core.abstract_plugins.components.step_duration import StepDuration as ModuleStepDuration
        from mloda.user import ResultStream, RunResult, StepDuration

        msg = "StepDuration changed: update docs/docs/in_depth/mloda-api.md and the registry testing guide example"

        assert StepDuration is ModuleStepDuration
        assert "StepDuration" in mloda_user.__all__
        assert dataclasses.is_dataclass(StepDuration)
        assert [f.name for f in dataclasses.fields(StepDuration)] == [
            "feature_group",
            "step_uuid",
            "duration_seconds",
        ], msg
        for cls in (RunResult, ResultStream):
            assert isinstance(getattr(cls, "step_durations"), property), msg
        entry = StepDuration("g", uuid4(), 0.1)
        with pytest.raises(dataclasses.FrozenInstanceError):
            entry.duration_seconds = 1.0  # type: ignore[misc]

    def test_entry_points_return_the_exported_classes(self) -> None:
        from mloda.user import ResultStream, RunResult

        assert type(_run_all()) is RunResult
        assert isinstance(_stream_all(), ResultStream)

        session = mloda.prepare(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_PLUGINS,
            parallelization_modes={ParallelizationMode.SYNC},
        )
        assert type(session.run(parallelization_modes={ParallelizationMode.SYNC})) is RunResult
        assert isinstance(session.stream_run(parallelization_modes={ParallelizationMode.SYNC}), ResultStream)


class TestRunResultIsPlainData:
    """RunResult is plain data: picklable, deep-copyable, and free of the producing session."""

    def test_pickle_round_trip_preserves_content(self) -> None:
        results = _run_all()

        loaded = pickle.loads(pickle.dumps(results))  # nosec B301

        assert len(loaded) == len(results) == 1
        assert loaded[0]["plan_info_sales__mean_aggr"].tolist() == results[0]["plan_info_sales__mean_aggr"].tolist()

    def test_pickle_round_trip_preserves_type_plan_and_ids(self) -> None:
        from mloda.user import RunResult

        results = _run_all()

        loaded = pickle.loads(pickle.dumps(results))  # nosec B301

        assert type(loaded) is RunResult
        assert loaded.plan == results.plan
        assert results.run_id is not None
        assert loaded.run_id == results.run_id
        assert loaded.plan_id == results.plan_id
        assert results.step_durations
        assert loaded.step_durations == results.step_durations

    def test_deepcopy_preserves_content(self) -> None:
        results = _run_all()

        copied = copy.deepcopy(results)

        assert len(copied) == len(results) == 1
        assert copied[0]["plan_info_sales__mean_aggr"].tolist() == results[0]["plan_info_sales__mean_aggr"].tolist()

    def test_run_result_does_not_retain_the_session(self) -> None:
        """Memory pin: the plan is snapshotted eagerly, the session reference is dropped."""
        results = _run_all()

        assert not hasattr(results, "_session")

    def test_result_stream_does_not_retain_the_session(self) -> None:
        """Memory pin: same session-free contract for stream_all."""
        stream = _stream_all()

        assert not hasattr(stream, "_session")


class TestSubclassDispatch:
    """Subclassed entry points keep dispatching and keep the new return type."""

    def test_subclass_run_all_returns_a_run_result(self) -> None:
        from mloda.user import RunResult

        class CustomAPI(mlodaAPI):
            pass

        results = CustomAPI.run_all(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=_PLUGINS,
        )

        assert isinstance(results, RunResult)
        assert len(results) == 1


class TestRunResultFrames:
    """frames() pairs each frame with the compute PlanStep that produced it."""

    def test_frames_pair_each_frame_with_the_step_whose_options_produced_it(self) -> None:
        results = _run_probe([Feature("run_result_probe_value", options={"source_table": t}) for t in ("A", "B")])

        pairs = results.frames()

        assert {step.feature_set_options.get("source_table") for step, _ in pairs} == {"A", "B"}
        for step, frame in pairs:
            table = step.feature_set_options.get("source_table")
            assert frame["run_result_probe_value"].tolist() == _PROBE_VALUES[table]

    def test_frames_pair_by_step_uuid_not_by_position(self) -> None:
        from mloda.user import RunResult

        uuid_a = uuid4()
        uuid_b = uuid4()
        step_a = PlanStep("compute", ("a",), None, None, None, None, step_uuid=uuid_a)
        step_b = PlanStep("compute", ("b",), None, None, None, None, step_uuid=uuid_b)
        frame_a, frame_b = object(), object()

        results = RunResult([frame_b, frame_a], [step_a, step_b], [(uuid_b, frame_b), (uuid_a, frame_a)])

        assert results.frames() == [(step_b, frame_b), (step_a, frame_a)]

    def test_unpicklable_options_context_does_not_block_pickling(self) -> None:
        options = Options(group={"source_table": "A"}, context={"unpicklable": lambda: None})
        results = _run_probe([Feature("run_result_probe_value", options=options)])

        loaded = pickle.loads(pickle.dumps(results))  # nosec B301

        [(step, frame)] = loaded.frames()
        assert step.feature_set_options == Options(group={"source_table": "A"})
        assert frame["run_result_probe_value"].tolist() == _PROBE_VALUES["A"]


class RunResultDefaultsProbe(DataCreatorFeatureGroup):
    """Root source whose step options gain a declared group default."""

    PROPERTY_MAPPING = {"run_result_mode": PropertySpec("Engine-filled group default", context=False, default="fast")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_defaults_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"run_result_defaults_value": [7]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


_DEFAULTS_PLUGINS = PluginCollector.enabled_feature_groups({RunResultDefaultsProbe})


def _run_defaults_probe() -> Any:
    return _run_defaults_probe_with(["run_result_defaults_value"])


def _run_defaults_probe_with(features: list[Feature | str]) -> Any:
    return _run_sync(features, _DEFAULTS_PLUGINS)


class RunResultAnyFrameworkProbe(DataCreatorFeatureGroup):
    """Root source with no framework rule, so it runs on any requested framework."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_any_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"run_result_any_value": [1, 2, 3]}


_ANY_PLUGINS = PluginCollector.enabled_feature_groups({RunResultAnyFrameworkProbe})


class RunResultSecretProbe(DataCreatorFeatureGroup):
    """Root source whose column value depends on a nested credential-shaped group option."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_secret_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        assert features.options is not None
        return pd.DataFrame({"run_result_secret_value": [features.options.get("cfg")["password"]]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


_SECRET_PLUGINS = PluginCollector.enabled_feature_groups({RunResultSecretProbe})
_SECRET_A = "aaaaaaaa"  # nosec B105
_SECRET_B = "bbbbbbbb"  # nosec B105


def _secret_feature(password: str) -> Feature:
    return Feature("run_result_secret_value", options={"cfg": {"password": password}})


def _run_secret_probe() -> Any:
    return mlodaAPI.run_all(
        [_secret_feature(_SECRET_A), _secret_feature(_SECRET_B)],
        compute_frameworks=[PandasDataFrame],
        parallelization_modes={ParallelizationMode.SYNC},
        plugin_collector=_SECRET_PLUGINS,
    )


def _split_twin(tag: Any) -> Feature:
    return Feature("run_result_defaults_value", Options(context={"tag": tag}), split_context_keys={"tag"})


def _run_split_twins() -> Any:
    return _run_defaults_probe_with([_split_twin("a"), _split_twin("b")])


_DOMAIN_GROUPS: dict[str, type[DataCreatorFeatureGroup]] = {"default_domain": DomainPSource, "Sales": DomainSSource}


def _run_domain_pins(domains: list[str]) -> Any:
    plugins = PluginCollector.enabled_feature_groups({DomainPSource, DomainSSource})
    return _run_sync([Feature("twin_pin", domain=d) for d in domains], plugins)


_SCOPE_PLUGINS = PluginCollector.enabled_feature_groups({ConfigScopeSourceA, ConfigScopeSourceB})


class RunResultParentScopeSource(DataCreatorFeatureGroup):
    """Parent of RunResultChildScopeSource, in the same domain."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_result_family_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"run_result_family_value": [1]}


class RunResultChildScopeSource(RunResultParentScopeSource):
    """Matches only the context mode "s"; its class name sorts before the parent's."""

    @classmethod
    def match_feature_group_criteria(cls, feature_name: Any, options: Any, data_access_collection: Any = None) -> bool:
        return options.get("mode") == "s" and super().match_feature_group_criteria(
            feature_name, options, data_access_collection
        )


_FAMILY_PLUGINS = PluginCollector.enabled_feature_groups({RunResultParentScopeSource, RunResultChildScopeSource})


def _split_digest(value: Any) -> str:
    """Keyed digest of a raw split context value."""
    return plan_info.split_digest(value)


def _secret_twin(token: str) -> Feature:
    return Feature("run_result_defaults_value", Options(context={"api_token": token}), split_context_keys={"api_token"})


def _leaves(obj: Any) -> list[Any]:
    if isinstance(obj, collections.abc.Mapping):
        return [leaf for k, v in obj.items() for leaf in (*_leaves(k), *_leaves(v))]
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [leaf for item in obj for leaf in _leaves(item)]
    return [obj]


_NO_VALUE = object()  # a key in the step's split-key set that holds no value


class _NoPropertyMappingGroup:
    PROPERTY_MAPPING = None

    @staticmethod
    def name_bindings(name: Any) -> dict[str, Any]:
        return {}

    @staticmethod
    def options_with_defaults(options: Options, bindings: dict[str, Any]) -> Options:
        return options


class _RaisingDomainGroup(_NoPropertyMappingGroup):
    @classmethod
    def get_class_name(cls) -> str:
        return cls.__name__

    @classmethod
    def get_domain(cls) -> Any:
        raise RuntimeError("no domain")


class _NoDomainGroup(_NoPropertyMappingGroup):
    @classmethod
    def get_class_name(cls) -> str:
        return cls.__name__


class _StrDomainGroup(_NoDomainGroup):
    @classmethod
    def get_domain(cls) -> str:
        return "Sales"


def _split_step(split_context: dict[str, Any], feature_group: Any = None) -> PlanStep:
    digests = {k: None if v is _NO_VALUE else _split_digest(v) for k, v in split_context.items()}
    return PlanStep(
        "compute",
        ("x",),
        feature_group,
        None,
        None,
        None,
        requested_feature_names=("x",),
        step_uuid=uuid4(),
        _split_context=digests,
    )


class _StrEnumValue(StrEnum):
    A = "a"


class _MixedStrValue(str, Enum):
    A = "a"


class _IntEnumValue(IntEnum):
    ONE = 1


@dataclasses.dataclass(frozen=True)
class _DtypeField:
    dtype: Any


class _PlainMapping(collections.abc.Mapping[str, int]):
    def __init__(self, data: dict[str, int]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> int:
        return self._data[key]

    def __iter__(self) -> collections.abc.Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _self_referential_list() -> list[Any]:
    items: list[Any] = []
    items.append(items)
    return items


def _arange_with_zeroed_middle() -> Any:
    array = np.arange(5000)
    array[2500] = 0
    return array


def _split_function() -> None:
    pass


def _same_named_class() -> type:
    class _Twin:
        pass

    return _Twin


_SAME_SPLIT_VALUE: list[tuple[str, Any, Any]] = [
    ("set_int_float", {1}, {1.0}),
    ("dict_key_bool_int", {1: "x"}, {True: "x"}),
    ("decimal_int", Decimal(1), 1),
    ("fraction_int", Fraction(1), 1),
    ("real_complex_int", 1 + 0j, 1),
    ("float_fraction", 0.5, Fraction(1, 2)),
    ("float_decimal", 0.5, Decimal("0.5")),
    ("infinite_decimal_float", Decimal("inf"), float("inf")),
    ("set_in_list_in_dict", {"k": [{1}]}, {"k": [{True}]}),
    ("frozenset_in_tuple_dict_key", {(frozenset({1}),): "x"}, {(frozenset({1.0}),): "x"}),
    ("str_enum_str", _StrEnumValue.A, "a"),
    ("mixed_str_enum_str", _MixedStrValue.A, "a"),
    ("int_enum_int", _IntEnumValue.ONE, 1),
    ("np_int64_int", np.int64(1), 1),
    ("np_bool_bool", np.True_, True),
    ("np_float32_float", np.float32(0.5), 0.5),
    ("np_str_str", np.str_("a"), "a"),
    ("np_complex64_complex", np.complex64(1 + 2j), 1 + 2j),
    ("options_differing_in_context", Options(context={"c": 1}), Options(context={"c": 2})),
    ("signed_zero_real_part", complex(-0.0, 1), complex(0.0, 1)),
    ("credentials_int_float", Credential(a=1), Credential(a=1.0)),
    ("zero_decimal_large_exponent", Decimal("0E-500"), 0),
    ("np_bytes_bytes", np.bytes_(b"a"), b"a"),
    ("np_longdoubles", np.longdouble(0.5), np.longdouble(0.5)),
    ("dataclass_with_dtype_field", _DtypeField(np.dtype("float32")), _DtypeField(np.dtype("float32"))),
    ("options_in_frozenset", frozenset({Options(group={"a": 1})}), frozenset({Options(group={"a": 1.0})})),
    ("array_memory_layout", np.arange(6).reshape(2, 3), np.asfortranarray(np.arange(6).reshape(2, 3))),
    ("object_arrays", np.array([1, "a"], dtype=object), np.array([1, "a"], dtype=object)),
    ("self_referential_lists", _self_referential_list(), _self_referential_list()),
    ("equal_bytearrays", bytearray(b"a"), bytearray(b"a")),
    ("function_in_list_tuple", [_split_function], (_split_function,)),
]

_OTHER_SPLIT_VALUE: list[tuple[str, Any, Any]] = [
    ("negative_ints", -1, -2),
    ("int_str", 1, "1"),
    ("floats", 0.5, 0.25),
    ("sets", {1}, {2}),
    ("imaginary_complex_int", 1 + 1j, 1),
    ("credentials", Credential(password="a"), Credential(password="b")),  # nosec B105, B106
    ("huge_decimal_int", Decimal("1E+5000"), 1),
    ("tiny_decimal_zero", Decimal("1E-5000"), 0),
    ("np_timedeltas", np.timedelta64(1, "s"), np.timedelta64(2, "s")),
    ("default_repr_mappings", _PlainMapping({"a": 1}), _PlainMapping({"a": 2})),
    ("empty_dict_list", {}, []),
    ("dict_items_nested", [{"a": 1}], [(("a", 1),)]),
    ("options_dict", Options(group={"a": 1}), {"a": 1}),
    ("credential_dict", Credential(a=1), {"a": 1}),
    ("credential_list_tuple", Credential(a=[1]), Credential(a=(1,))),
    (
        "options_list_tuple_in_frozenset",
        frozenset({Options(group={"a": [1]})}),
        frozenset({Options(group={"a": (1,)})}),
    ),
    ("arrays_with_equal_truncated_repr", np.arange(5000), _arange_with_zeroed_middle()),
    ("object_array_int_float", np.array([1, "a"], dtype=object), np.array([1.0, "a"], dtype=object)),
    ("cycle_literal", _self_referential_list(), ["<cycle>"]),
    ("bytearrays", bytearray(b"a"), bytearray(b"b")),
    ("bytearray_repr_str", bytearray(b"a"), "bytearray(b'a')"),
    ("hashable_dict_dict", HashableDict({"a": 1}), {"a": 1}),
    ("address_like_strs", "p at 0x1", "p at 0x2"),
    ("address_like_dict_keys", {"p at 0x1": 1}, {"p at 0x2": 1}),
    ("address_like_bytes", b"p at 0x1", b"p at 0x2"),
    ("address_like_bytearrays", bytearray(b"p at 0x1"), bytearray(b"p at 0x2")),
    ("lambdas", lambda: 1, lambda: 2),
    ("classes_sharing_a_qualname", _same_named_class(), _same_named_class()),
    ("lone_surrogates", "\ud800", "\udc00"),
]


_CLOSING_SENTENCE = "Pass a Feature with the domain, feature_group, compute_framework or options of the one you want."


class TestRunResultFrameFor:
    """frame_for finds the frame whose compute step requested the feature."""

    def test_masked_mappings_with_different_secret_values_resolve_to_their_own_frame(self) -> None:
        results = _run_secret_probe()

        assert results.frame_for(_secret_feature(_SECRET_A))["run_result_secret_value"].tolist() == [_SECRET_A]
        assert results.frame_for(_secret_feature(_SECRET_B))["run_result_secret_value"].tolist() == [_SECRET_B]

    @pytest.mark.parametrize(
        "make",
        [
            lambda tag: {1, tag},
            lambda tag: [{"b": 1, "a": tag}, {"d": 2, "c": 3}],
            lambda tag: ([{"b": 1, "a": tag}, {"d": 2, "c": 3}],),
        ],
        ids=["set", "list_of_dicts", "tuple_of_list_of_dicts"],
    )
    def test_frozen_nested_secret_values_with_different_repr_and_stable_text_resolve_to_their_own_frame(
        self, make: Callable[[int], Any]
    ) -> None:
        a, b = make(7), make(8)
        results = mlodaAPI.run_all(
            [_secret_feature(a), _secret_feature(b)],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=_SECRET_PLUGINS,
        )

        for value in (a, b):
            [got] = results.frame_for(_secret_feature(value))["run_result_secret_value"].tolist()
            assert got == value
            inner = got[0] if isinstance(got, tuple) else got
            assert type(inner).__name__ in ("ReadOnlySet", "ReadOnlyList")

    def test_a_tuple_cycle_group_option_resolves_to_its_own_frame(self) -> None:
        def make(tag: int) -> Any:
            inner: list[Any] = [tag]
            outer = (inner,)
            inner.append(outer)
            return outer

        a, b = make(7), make(8)
        results = mlodaAPI.run_all(
            [_secret_feature(a), _secret_feature(b)],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=_SECRET_PLUGINS,
        )

        for tag, value in ((7, a), (8, b)):
            [got] = results.frame_for(_secret_feature(value))["run_result_secret_value"].tolist()
            assert got[0][0] == tag

    def test_a_str_request_stays_ambiguous_for_masked_mappings(self) -> None:
        with pytest.raises(ValueError, match="ambiguous") as excinfo:
            _run_secret_probe().frame_for("run_result_secret_value")

        assert _SECRET_A not in str(excinfo.value)
        assert _SECRET_B not in str(excinfo.value)

    def test_match_digests_stay_out_of_repr_and_the_snapshot(self) -> None:
        plan = _run_secret_probe().plan

        steps = [s for s in plan if s.step_kind == "compute"]
        digests = {d for s in steps for d in s._match_digests.values()}
        assert len(digests) == 2
        for step in steps:
            text = repr(step) + str(step.feature_set_options)
            assert all(d not in text for d in digests)
            assert _SECRET_A not in text
            assert _SECRET_B not in text

    def test_unmatched_digests_fall_back_to_ambiguous_not_no_frame(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import mloda.core.api.plan_info as plan_info

        results = _run_secret_probe()
        assert results.frame_for(_secret_feature(_SECRET_A))["run_result_secret_value"].tolist() == [_SECRET_A]

        monkeypatch.setattr(plan_info, "_PROCESS_KEY", b"\x01" * 32, raising=False)

        with pytest.raises(ValueError, match="ambiguous"):
            results.frame_for(_secret_feature(_SECRET_A))

    def test_same_process_digests_matching_no_step_raise_no_frame_not_a_silent_pick(self) -> None:
        results = _run_secret_probe()

        with pytest.raises(ValueError, match="No frame requested feature 'run_result_secret_value'"):
            results.frame_for(_secret_feature("cccccccc"))  # nosec B105

    def test_match_key_id_is_set_on_compute_steps_and_stays_out_of_repr_and_equality(self) -> None:
        steps = [s for s in _run_secret_probe().plan if s.step_kind == "compute"]

        key_ids = {s._match_key_id for s in steps}
        assert len(key_ids) == 1
        [key_id] = key_ids
        assert isinstance(key_id, str) and key_id
        assert all(key_id not in repr(s) for s in steps)
        assert dataclasses.replace(steps[0], _match_key_id="other") == steps[0]

    def test_split_context_is_set_on_steps_stays_out_of_repr_and_equality_and_frame_for_finds_each_twin(self) -> None:
        results = _run_split_twins()
        steps = [s for s in results.plan if s.step_kind == "compute"]

        assert sorted(s._split_context["tag"] for s in steps) == sorted([_split_digest("a"), _split_digest("b")])
        assert dataclasses.replace(steps[0], _split_context={"tag": "other"}) == steps[0]
        assert all("_split_context" not in repr(s) for s in steps)

        by_tag = {step._split_context["tag"]: frame for step, frame in results.frames()}
        assert len(by_tag) == 2
        assert results.frame_for(_split_twin("a")) is by_tag[_split_digest("a")]
        assert results.frame_for(_split_twin("b")) is by_tag[_split_digest("b")]

    def test_secret_named_split_context_twins_resolve_to_their_own_frame_and_hold_no_raw_value(self) -> None:
        tokens = ("tok-raw-aaaa", "tok-raw-bbbb")
        results = _run_defaults_probe_with([_secret_twin(t) for t in tokens])

        frames = [frame for _, frame in results.frames()]
        got = [results.frame_for(_secret_twin(t)) for t in tokens]
        assert got[0] is not got[1]
        assert all(any(g is f for f in frames) for g in got)
        for step in results.plan:
            for value in vars(step).values():
                assert not any(isinstance(leaf, str) and t in leaf for leaf in _leaves(value) for t in tokens)

    def test_split_context_twins_differing_only_in_a_secret_inside_a_feature_share_a_twin_key(self) -> None:
        def twin(token: str) -> Feature:
            inner = Feature("inner", options={"password": token})  # nosec B106
            return Feature("run_result_defaults_value", Options(context={"cfg": inner}), split_context_keys={"cfg"})

        results = _run_defaults_probe_with([twin(_SECRET_A), twin(_SECRET_B)])

        steps = [s for s in results.plan if s.step_kind == "compute"]
        assert len(steps) == 2
        assert len({s.twin_key for s in steps}) == 1
        assert not any(t in stable_text(s.feature_set_options) for s in steps for t in (_SECRET_A, _SECRET_B))

    def test_requests_differing_only_in_a_secret_inside_an_options_value_resolve_to_their_own_frame(self) -> None:
        def feature(password: str) -> Feature:
            return Feature("run_result_secret_value", options={"cfg": Options(group={"password": password})})

        results = mlodaAPI.run_all(
            [feature(_SECRET_A), feature(_SECRET_B)],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=_SECRET_PLUGINS,
        )

        assert results.frame_for(feature(_SECRET_A))["run_result_secret_value"].tolist() == [_SECRET_A]
        assert results.frame_for(feature(_SECRET_B))["run_result_secret_value"].tolist() == [_SECRET_B]

    def test_a_str_request_stays_ambiguous_for_split_context_twins_and_names_the_split_key(self) -> None:
        with pytest.raises(ValueError, match="ambiguous") as excinfo:
            _run_split_twins().frame_for("run_result_defaults_value")

        assert _CLOSING_SENTENCE in str(excinfo.value)
        assert "split context key(s) ['tag']" in str(excinfo.value)

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            pytest.param("p at 0x1", "p at 0x2", id="address_like_strs"),
            pytest.param(lambda: 1, lambda: 2, id="lambdas"),
        ],
    )
    def test_split_twins_that_render_alike_resolve_to_their_own_frame(self, a: Any, b: Any) -> None:
        results = _run_defaults_probe_with([_split_twin(a), _split_twin(b)])

        assert len(results) == len(results.frames()) == 2
        assert results.frame_for(_split_twin(a)) is results[0]
        assert results.frame_for(_split_twin(b)) is results[1]

    @pytest.mark.parametrize(
        ("step_contexts", "context", "expected"),
        [
            ([{"tag": "a"}, {"tag": "b"}], {"tag": "c"}, [0, 1]),
            ([{"tag": "a"}, {"tag": "b"}], {}, [0, 1]),
            ([{"tag": "a"}, {"tag": "b"}], {"tag": "b"}, [1]),
            ([{"tag": "a"}, {"tag": _NO_VALUE}], {}, [1]),
            ([{"tag": "a"}, {"tag": _NO_VALUE}], {"tag": "a"}, [0]),
            ([{"k": (1, 2)}, {"k": "z"}], {"k": [1, 2]}, [0]),
            ([{"k": [1, 2]}, {"k": "z"}], {"k": (1, 2)}, [0]),
            ([{"k": ([1, (2,)], 3)}, {"k": "z"}], {"k": [(1, [2]), 3]}, [0]),
            ([{"top_k": 2}, {"top_k": 3, "mode": "b"}], {"top_k": 2, "mode": "a"}, [0]),
            ([{"top_k": 2}, {"top_k": 3, "mode": "b"}], {"top_k": 3, "mode": "b"}, [1]),
        ],
        ids=[
            "value_matching_none",
            "key_on_one_side_only",
            "same_values",
            "key_absent_on_one_step",
            "key_present_on_one_step",
            "list_ask_matches_tuple_step",
            "tuple_ask_matches_list_step",
            "nested_list_tuple_ask_matches",
            "key_outside_the_steps_own_set_is_ignored",
            "key_outside_the_steps_own_set_is_ignored_reverse",
        ],
    )
    def test_split_context_narrowing_of_the_matched_steps(
        self, step_contexts: list[dict[str, Any]], context: dict[str, Any], expected: list[int]
    ) -> None:
        steps = [_split_step(c) for c in step_contexts]

        matched = steps_for_feature(Feature("x", Options(context=context)), steps, {})

        assert [s.step_uuid for s in matched] == [steps[i].step_uuid for i in expected]

    @pytest.mark.parametrize(
        ("a", "b", "expected"),
        [pytest.param(a, b, True, id=name) for name, a, b in _SAME_SPLIT_VALUE]
        + [pytest.param(a, b, False, id=name) for name, a, b in _OTHER_SPLIT_VALUE],
    )
    def test_split_digests_agree_exactly_when_grouping_merges_the_values(self, a: Any, b: Any, expected: bool) -> None:
        keys = [Feature("x", Options(context={"k": v}))._split_context_hashable(frozenset({"k"})) for v in (a, b)]

        assert (len(set(keys)) == 1) is expected
        assert (_split_digest(a) == _split_digest(b)) is expected

    def test_split_context_narrowing_with_feature_groups_lacking_a_property_mapping(self) -> None:
        group = cast(Any, _NoPropertyMappingGroup)
        steps = [_split_step({"tag": "a"}, group), _split_step({"tag": "b"}, group)]

        matched = steps_for_feature(Feature("x", Options(context={"tag": "c"})), steps, {})

        assert [s.step_uuid for s in matched] == [s.step_uuid for s in steps]

    def test_each_name_in_two_groups_returns_its_own_frame(self) -> None:
        results = _run_all(_TWO_GROUP_FEATURES)

        source = results.frame_for("plan_info_sales")
        aggregated = results.frame_for("plan_info_sales__mean_aggr")

        assert source is not aggregated
        assert "plan_info_sales" in source.columns
        assert "plan_info_sales__mean_aggr" in aggregated.columns

    def test_two_features_of_one_feature_set_return_the_same_frame(self) -> None:
        results = _run_all(["plan_info_sales", "plan_info_price"])

        assert results.frame_for("plan_info_sales") is results.frame_for("plan_info_price")

    def test_same_name_with_two_option_sets_is_ambiguous_for_a_str(self) -> None:
        results = _run_probe([Feature("run_result_probe_value", options={"source_table": t}) for t in ("A", "B")])

        with pytest.raises(ValueError, match="ambiguous") as excinfo:
            results.frame_for("run_result_probe_value")

        assert "'A'" in str(excinfo.value)
        assert "'B'" in str(excinfo.value)
        assert "split context" not in str(excinfo.value)

    def test_feature_with_options_disambiguates(self) -> None:
        results = _run_probe([Feature("run_result_probe_value", options={"source_table": t}) for t in ("A", "B")])

        frame = results.frame_for(Feature("run_result_probe_value", options={"source_table": "B"}))

        assert frame["run_result_probe_value"].tolist() == _PROBE_VALUES["B"]

    def test_unknown_name_raises_and_lists_available_names(self) -> None:
        results = _run_probe([Feature("run_result_probe_value", options={"source_table": "A"})])

        with pytest.raises(ValueError, match="does_not_exist") as excinfo:
            results.frame_for("does_not_exist")

        assert "run_result_probe_value" in str(excinfo.value)
        assert "computed by" not in str(excinfo.value)

    def test_computed_but_unrequested_name_names_its_feature_group(self) -> None:
        """The chained source was computed, not requested: the error says who computed it."""
        results = _run_all()

        with pytest.raises(ValueError, match="computed by PlanInfoPandasSource") as excinfo:
            results.frame_for("plan_info_sales")

        assert "not requested; request it to get its frame" in str(excinfo.value)

    def test_feature_with_unmatched_group_options_raises(self) -> None:
        results = _run_probe([Feature("run_result_probe_value", options={"source_table": t}) for t in ("A", "B")])

        with pytest.raises(ValueError, match="run_result_probe_value"):
            results.frame_for(Feature("run_result_probe_value", options={"source_table": "C"}))

    def test_engine_added_group_keys_are_ignored_by_the_subset_rule(self) -> None:
        results = _run_defaults_probe()
        [(step, expected)] = results.frames()
        assert step.feature_set_options.group.get("run_result_mode") == "fast"

        assert results.frame_for(Feature("run_result_defaults_value")) is expected
        assert results.frame_for(Feature("run_result_defaults_value", options={"run_result_mode": "fast"})) is expected

    def test_group_option_not_on_the_step_does_not_match(self) -> None:
        results = _run_defaults_probe()

        with pytest.raises(ValueError, match="run_result_defaults_value"):
            results.frame_for(Feature("run_result_defaults_value", options={"run_result_absent": 1}))

    def test_options_object_form_disambiguates(self) -> None:
        results = _run_probe([Feature("run_result_probe_value", options={"source_table": t}) for t in ("A", "B")])

        frame = results.frame_for(Feature("run_result_probe_value", options=Options(group={"source_table": "B"})))

        assert frame["run_result_probe_value"].tolist() == _PROBE_VALUES["B"]

    def test_fewest_extra_group_keys_wins_and_str_stays_ambiguous(self) -> None:
        plain = Feature("run_result_defaults_value")
        extra = Feature("run_result_defaults_value", options={"run_result_extra": 1})
        results = _run_defaults_probe_with([plain, extra])
        by_extra = {"run_result_extra" in step.feature_set_options.group: frame for step, frame in results.frames()}
        assert len(by_extra) == 2

        assert results.frame_for(plain) is by_extra[False]
        assert results.frame_for(extra) is by_extra[True]
        with pytest.raises(ValueError, match="ambiguous"):
            results.frame_for("run_result_defaults_value")

    def test_compute_framework_pin_matches_only_that_framework(self) -> None:
        pandas_pin = Feature("run_result_any_value", compute_framework="PandasDataFrame")
        arrow_pin = Feature("run_result_any_value", compute_framework="PyArrowTable")
        results = mlodaAPI.run_all(
            [pandas_pin, arrow_pin],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=_ANY_PLUGINS,
        )

        assert isinstance(results.frame_for(pandas_pin), pd.DataFrame)
        assert isinstance(results.frame_for(arrow_pin), pa.Table)
        with pytest.raises(ValueError, match="ambiguous"):
            results.frame_for("run_result_any_value")

    @pytest.mark.parametrize(
        ("key", "secret_value"),
        [
            pytest.param("dsn", "postgres://user:s3cretpw@host/db", id="credential-shaped-option"),
            pytest.param("data_access_handle", "s3cretpw-pasted", id="unregistered-handle-value"),
        ],
    )
    def test_credential_group_values_are_redacted_in_errors(self, key: str, secret_value: str) -> None:
        results = _run_probe(
            [Feature("run_result_probe_value", options={"source_table": t, key: secret_value}) for t in ("A", "B")]
        )

        with pytest.raises(ValueError, match="ambiguous") as ambiguous:
            results.frame_for("run_result_probe_value")
        with pytest.raises(ValueError, match="run_result_probe_value") as no_match:
            results.frame_for(Feature("run_result_probe_value", options={"source_table": "C", key: secret_value}))

        assert "s3cretpw" not in str(ambiguous.value)
        assert "s3cretpw" not in str(no_match.value)
        assert "source_table" in str(no_match.value)
        assert "'C'" in str(no_match.value)

    def test_registered_handle_name_is_shown_in_errors_and_its_secret_is_not(self) -> None:
        secret = "named-cred-secret-5678"  # nosec B105

        def feature(table: str) -> Feature:
            return Feature(
                "run_result_probe_value", options={"source_table": table, "data_access_handle": "named-cred"}
            )

        results = _run_probe(
            [feature("A"), feature("B")],
            data_access_collection=DataAccessCollection(credentials={"named-cred": {"key": secret}}),
        )

        with pytest.raises(ValueError, match="ambiguous") as ambiguous:
            results.frame_for("run_result_probe_value")
        with pytest.raises(ValueError, match="run_result_probe_value") as no_match:
            results.frame_for(feature("C"))

        assert "'named-cred'" in str(ambiguous.value)
        assert "'named-cred'" in str(no_match.value)
        assert secret not in str(ambiguous.value)
        assert secret not in str(no_match.value)

    def test_frame_for_a_handle_feature_succeeds_and_a_miss_names_the_requested_options(self) -> None:
        secret = "chs-secret-value-1234"  # nosec B105

        def feature(other: int) -> Feature:
            return Feature("chs_vault_a", options={HANDLE_KEY: "vault-main", "chs_other": other})

        results = mlodaAPI.run_all(
            [feature(5)],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            data_access_collection=DataAccessCollection(credentials={"vault-main": {"key": secret}}),
            plugin_collector=PluginCollector.enabled_feature_groups({ChsVaultFG}),
        )

        assert results.frame_for(feature(5)) is not None
        with pytest.raises(ValueError) as no_match:
            results.frame_for(feature(6))
        assert "chs_other" in str(no_match.value)
        assert secret not in str(no_match.value)
        assert "'vault-main'" in str(no_match.value)

        pasted = "sk-pasted-unregistered-9876"  # nosec B105
        with pytest.raises(ValueError) as unregistered:
            results.frame_for(Feature("chs_vault_a", options={HANDLE_KEY: pasted, "chs_other": 7}))
        assert pasted not in str(unregistered.value)
        assert "'***'" in str(unregistered.value)

    def test_frame_for_miss_masks_a_raw_secret_under_a_key_another_group_declares_as_handle(self) -> None:
        assert HANDLE_KEY in handle_option_keys()
        raw = "sk-raw-secret-value-5555"  # nosec B105
        results = mlodaAPI.run_all(
            [Feature("chs_raw_a", options={HANDLE_KEY: raw, "chs_other": 5})],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups({ChsRawSecretFG}),
        )

        with pytest.raises(ValueError) as no_match:
            results.frame_for(Feature("chs_raw_a", options={HANDLE_KEY: raw, "chs_other": 6}))
        assert raw not in str(no_match.value)
        assert "'***'" in str(no_match.value)

    def test_multi_output_feature_is_found_by_its_base_name(self) -> None:
        results = mlodaAPI.run_all(
            ["base_feature"],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=PluginCollector.enabled_feature_groups({MultiColumnTestDataCreator, MultiColumnProducer}),
        )

        frame = results.frame_for("base_feature")

        assert "base_feature~0" in frame.columns

    @pytest.mark.parametrize("domains", [["default_domain", "Sales"], ["Sales", "default_domain"]])
    def test_feature_domain_selects_the_frame_of_that_domain(self, domains: list[str]) -> None:
        results = _run_domain_pins(domains)
        by_group = {step.feature_group: frame for step, frame in results.frames()}
        assert len(by_group) == 2

        for index, domain in enumerate(domains):
            expected = by_group[_DOMAIN_GROUPS[domain]]
            assert results.frame_for(Feature("twin_pin", domain=domain)) is expected
            assert results[index] is expected

    def test_a_str_request_over_two_domains_is_ambiguous_and_names_both(self) -> None:
        results = _run_domain_pins(["default_domain", "Sales"])

        with pytest.raises(ValueError, match="ambiguous") as excinfo:
            results.frame_for("twin_pin")

        assert "default_domain" in str(excinfo.value)
        assert "Sales" in str(excinfo.value)
        assert _CLOSING_SENTENCE in str(excinfo.value)

    @pytest.mark.parametrize(
        ("ask", "named"),
        [
            pytest.param(Feature("twin_pin", domain="Risk"), "Risk", id="domain"),
            pytest.param(Feature("twin_pin", feature_group="NoSuchGroup"), "NoSuchGroup", id="feature_group"),
            pytest.param(Feature("twin_pin", feature_group=RunResultProbe), "RunResultProbe", id="feature_group_class"),
        ],
    )
    def test_a_domain_or_feature_group_no_step_has_raises_and_names_it(self, ask: Feature, named: str) -> None:
        results = _run_domain_pins(["default_domain"])

        with pytest.raises(ValueError, match="No frame requested") as excinfo:
            results.frame_for(ask)

        assert named in str(excinfo.value)

    def test_a_parent_feature_group_is_ambiguous_until_the_domain_narrows_it(self) -> None:
        results = _run_domain_pins(["default_domain", "Sales"])
        by_group = {step.feature_group: frame for step, frame in results.frames()}

        with pytest.raises(ValueError, match="ambiguous"):
            results.frame_for(Feature("twin_pin", feature_group=DomainPSource))
        narrowed = Feature("twin_pin", domain="Sales", feature_group=DomainPSource)
        assert results.frame_for(narrowed) is by_group[DomainSSource]

    @pytest.mark.parametrize("as_name", [False, True], ids=["class", "class_name"])
    def test_a_parent_scope_in_one_domain_selects_the_parent_over_its_subclass(self, as_name: bool) -> None:
        def ask(group: type[DataCreatorFeatureGroup], mode: str) -> Feature:
            scope: str | type[DataCreatorFeatureGroup] = group.get_class_name() if as_name else group
            return Feature("run_result_family_value", Options(context={"mode": mode}), feature_group=scope)

        asks = [ask(RunResultParentScopeSource, "p"), ask(RunResultChildScopeSource, "s")]
        results = _run_sync([*asks], _FAMILY_PLUGINS)
        by_group = {step.feature_group: frame for step, frame in results.frames()}
        assert len(by_group) == 2

        for index, group in enumerate([RunResultParentScopeSource, RunResultChildScopeSource]):
            assert results.frame_for(asks[index]) is by_group[group]
            assert results[index] is by_group[group]

    def test_a_parent_scope_keeps_a_subclass_that_was_preferred_over_the_parent(self) -> None:
        parent = _split_step({}, RunResultParentScopeSource)
        child = dataclasses.replace(
            _split_step({}, RunResultChildScopeSource), specialized_from=(RunResultParentScopeSource,)
        )

        matched = steps_for_feature(Feature("x", feature_group=RunResultParentScopeSource), [parent, child], {})

        assert [s.step_uuid for s in matched] == [parent.step_uuid, child.step_uuid]

    @pytest.mark.parametrize(
        ("groups", "as_name"),
        [
            pytest.param([ConfigScopeSourceA, ConfigScopeSourceB], False, id="class"),
            pytest.param([ConfigScopeSourceB, ConfigScopeSourceA], True, id="class_name"),
        ],
    )
    def test_feature_group_scope_selects_the_frame_of_that_group(
        self, groups: list[type[DataCreatorFeatureGroup]], as_name: bool
    ) -> None:
        def ask(group: type[DataCreatorFeatureGroup], context: dict[str, Any] | None = None) -> Feature:
            scope: str | type[DataCreatorFeatureGroup] = group.get_class_name() if as_name else group
            return Feature("config_shared_token", Options(context=context or {}), feature_group=scope)

        # A plain context value, since requests differing only in feature_group are refused as duplicates.
        results = _run_sync([ask(g, {"tag": g.__name__}) for g in groups], _SCOPE_PLUGINS)
        by_group = {step.feature_group: frame for step, frame in results.frames()}
        assert len(by_group) == 2

        for index, group in enumerate(groups):
            assert results.frame_for(ask(group)) is by_group[group]
            assert results[index] is by_group[group]

    @pytest.mark.parametrize("group", [_RaisingDomainGroup, _NoDomainGroup, _StrDomainGroup, None])
    def test_a_step_without_a_readable_domain_matches_a_str_but_no_domain_ask(self, group: type | None) -> None:
        from mloda.user import RunResult

        steps = [_split_step({}, group), _split_step({}, group)]
        items = [(cast(Any, step.step_uuid), object()) for step in steps]
        results = RunResult([frame for _, frame in items], steps, items)

        with pytest.raises(ValueError, match="ambiguous"):
            results.frame_for("x")
        with pytest.raises(ValueError, match="No frame requested"):
            results.frame_for(Feature("x", domain="Sales"))
        if group is None:
            with pytest.raises(ValueError, match="No frame requested"):
                results.frame_for(Feature("x", feature_group="NoSuchGroup"))


class TestResultStreamFrames:
    """ResultStream.frames() pairs each frame with the compute PlanStep that produced it."""

    def test_frames_pair_each_frame_with_the_step_whose_options_produced_it(self) -> None:
        stream = mlodaAPI.stream_all(
            [Feature("run_result_probe_value", options={"source_table": t}) for t in ("A", "B")],
            compute_frameworks=[PandasDataFrame],
            parallelization_modes={ParallelizationMode.SYNC},
            plugin_collector=_PROBE_PLUGINS,
        )

        pairs = list(stream.frames())

        tables = set()
        for step, frame in pairs:
            assert step.feature_set_options is not None
            table = step.feature_set_options.get("source_table")
            tables.add(table)
            assert frame["run_result_probe_value"].tolist() == _PROBE_VALUES[table]
        assert tables == {"A", "B"}

    def test_frames_pair_by_step_uuid_not_by_position(self) -> None:
        from mloda.user import ResultStream

        uuid_a = uuid4()
        uuid_b = uuid4()
        step_a = PlanStep("compute", ("a",), None, None, None, None, step_uuid=uuid_a)
        step_b = PlanStep("compute", ("b",), None, None, None, None, step_uuid=uuid_b)
        frame_a, frame_b = object(), object()

        stream = ResultStream((item for item in [(uuid_b, frame_b), (uuid_a, frame_a)]), [step_a, step_b])

        assert list(stream.frames()) == [(step_b, frame_b), (step_a, frame_a)]


class TestRunAllListOrderMatchesPlanOrder:
    """run_all's list and frames() follow plan order, not THREADING completion order."""

    @pytest.fixture(params=["run_all", "session_run"])
    def entry(self, request: pytest.FixtureRequest) -> str:
        return str(request.param)

    def _run_with_plan_first_gated(self, entry: str) -> Any:
        session = mloda.prepare(
            [_order_probe_feature("alpha"), _order_probe_feature("beta")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_ORDER_PROBE_PLUGINS,
            parallelization_modes={ParallelizationMode.SYNC},
        )
        slow_probe_id = _order_probe_ids_in_plan(session.resolved_plan())[0]
        fast_probe_id = "beta" if slow_probe_id == "alpha" else "alpha"
        RunResultOrderProbe._gate = threading.Event()

        if entry == "session_run":
            gated = mloda.prepare(
                [
                    _order_probe_feature(slow_probe_id, role="slow"),
                    _order_probe_feature(fast_probe_id, role="fast"),
                ],
                compute_frameworks=[PandasDataFrame],
                plugin_collector=_ORDER_PROBE_PLUGINS,
                parallelization_modes={ParallelizationMode.THREADING},
            )
            result = gated.run(parallelization_modes={ParallelizationMode.THREADING})
            expected = _order_probe_ids_in_plan(result.plan)
            stored = [f["run_result_order_probe_value"].iloc[0] for f in result]
            assert stored == expected
            return result

        return mlodaAPI.run_all(
            [
                _order_probe_feature(slow_probe_id, role="slow"),
                _order_probe_feature(fast_probe_id, role="fast"),
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_ORDER_PROBE_PLUGINS,
            parallelization_modes={ParallelizationMode.THREADING},
        )

    def test_threading_list_and_frames_match_plan_order(self, entry: str) -> None:
        results = self._run_with_plan_first_gated(entry)

        expected_order = _order_probe_ids_in_plan(results.plan)
        actual_order = [frame["run_result_order_probe_value"].iloc[0] for frame in list(results)]
        frame_order = [frame["run_result_order_probe_value"].iloc[0] for _, frame in results.frames()]
        assert actual_order == expected_order
        assert frame_order == expected_order

    def test_sync_list_order_already_matches_plan_order(self) -> None:
        """Regression guard: SYNC is single-threaded, so this already passes today."""
        results = mlodaAPI.run_all(
            [_order_probe_feature("alpha"), _order_probe_feature("beta")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_ORDER_PROBE_PLUGINS,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        expected_order = _order_probe_ids_in_plan(results.plan)
        actual_order = [frame["run_result_order_probe_value"].iloc[0] for frame in list(results)]
        assert actual_order == expected_order


class TestRequestIndices:
    """request_indices maps each compute step uuid to the indices of the requested features it answers."""

    @staticmethod
    def _indices(features: list[Feature], steps: list[PlanStep], strict: bool = False) -> dict[Any, tuple[int, ...]]:
        if strict:
            return request_indices(features, steps, {}, strict=True)
        return request_indices(features, steps, {})

    def test_twins_map_to_their_request_positions(self) -> None:
        features = [Feature("run_result_probe_value", options={"source_table": t}) for t in ("B", "A")]
        plan = mloda.explain(features, compute_frameworks=[PandasDataFrame], plugin_collector=_PROBE_PLUGINS)
        steps = [s for s in plan if s.step_kind == "compute"]

        indices = self._indices(features, steps)

        by_table = {}
        for step in steps:
            assert step.feature_set_options is not None
            by_table[step.feature_set_options.get("source_table")] = indices[step.step_uuid]
        assert by_table == {"B": (0,), "A": (1,)}

    def test_one_step_answering_two_requested_names_lists_both(self) -> None:
        step = PlanStep(
            "compute", ("x", "y"), None, None, None, None, requested_feature_names=("x", "y"), step_uuid=uuid4()
        )

        assert self._indices([Feature("y"), Feature("x")], [step]) == {step.step_uuid: (0, 1)}

    def test_a_part_request_matches_its_step(self) -> None:
        step = PlanStep("compute", ("x",), None, None, None, None, requested_feature_names=("x~p",), step_uuid=uuid4())
        feature = Feature("x")
        feature.record_part("p")

        assert self._indices([Feature("other"), feature], [step]) == {step.step_uuid: (1,)}

    def test_a_step_without_uuid_and_a_non_compute_step_are_absent(self) -> None:
        compute = PlanStep("compute", ("x",), None, None, None, None, requested_feature_names=("x",), step_uuid=uuid4())
        no_uuid = PlanStep("compute", ("x",), None, None, None, None, requested_feature_names=("x",), step_uuid=None)
        join = PlanStep("join", ("x",), None, None, None, None, requested_feature_names=("x",), step_uuid=uuid4())

        assert self._indices([Feature("x")], [compute, no_uuid, join]) == {compute.step_uuid: (0,)}

    @staticmethod
    def _mode_steps(*modes: str) -> list[PlanStep]:
        return [
            PlanStep(
                "compute",
                ("x",),
                None,
                None,
                None,
                None,
                requested_feature_names=("x",),
                feature_set_options=Options(group={"mode": mode}),
                step_uuid=uuid4(),
            )
            for mode in modes
        ]

    @pytest.mark.parametrize("strict", [False, True])
    def test_options_matching_no_twin(self, strict: bool) -> None:
        steps = self._mode_steps("a", "b")

        indices = self._indices([Feature("x", options={"mode": "c"})], steps, strict=strict)

        for step in steps:
            assert indices.get(step.step_uuid) == (None if strict else (0,))

    def test_strict_gives_no_index_to_a_single_step_whose_options_do_not_match(self) -> None:
        (step,) = self._mode_steps("a")
        feature = Feature("x", options={"mode": "c"})

        assert self._indices([feature], [step], strict=True).get(step.step_uuid) is None
        assert self._indices([feature], [step]) == {step.step_uuid: (0,)}

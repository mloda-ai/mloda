"""E2E tests for run_id/carrier plumbing through the real mlodaAPI SYNC execution path,
down to HookContext."""

from typing import Any

import pytest

from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext
from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureSet
from mloda.user import Feature, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from tests.helpers.uuid7_assertions import assert_valid_uuid7

_CARRIER = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}


class _RunIdCarrierFeatureGroupOne(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_id_carrier_e2e_col_one"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"run_id_carrier_e2e_col_one": [1, 2, 3]}


class _RunIdCarrierFeatureGroupTwo(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"run_id_carrier_e2e_col_two"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"run_id_carrier_e2e_col_two": [4, 5, 6]}


_ENABLED = PluginCollector.enabled_feature_groups({_RunIdCarrierFeatureGroupOne, _RunIdCarrierFeatureGroupTwo})


def _noop_child_bootstrap() -> None:
    """Proves child_bootstrap threads through without error; SYNC mode never invokes it."""


class _ContextCapturingExtender(Extender):
    """Calls func like a real extender, then reads HookContext.current() afterward."""

    def __init__(self, priority: int = 100) -> None:
        self.priority = priority
        self.captured: HookContext | None = None

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        self.captured = HookContext.current()
        return result


class _MultiCaptureExtender(Extender):
    """Appends every captured HookContext for FEATURE_GROUP_CALCULATE_FEATURE, in call order."""

    def __init__(self, priority: int = 100) -> None:
        self.priority = priority
        self.captured: list[HookContext] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        context = HookContext.current()
        assert context is not None
        self.captured.append(context)
        return result


class TestCarrierParameterAcceptedAtEveryEntryPoint:
    """carrier is accepted at every entry point: run_all/stream_all and session.run()/stream_run()."""

    def test_run_all_accepts_carrier_kwarg(self) -> None:
        result = mloda.run_all(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
            carrier=_CARRIER,
        )

        assert len(result) == 1

    def test_stream_all_accepts_carrier_kwarg(self) -> None:
        result = list(
            mloda.stream_all(
                [Feature(name="run_id_carrier_e2e_col_one")],
                compute_frameworks=["PythonDictFramework"],
                plugin_collector=_ENABLED,
                parallelization_modes={ParallelizationMode.SYNC},
                carrier=_CARRIER,
            )
        )

        assert len(result) == 1

    def test_session_run_accepts_carrier_kwarg(self) -> None:
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        result = session.run(parallelization_modes={ParallelizationMode.SYNC}, carrier=_CARRIER)

        assert len(result) == 1

    def test_session_stream_run_accepts_carrier_kwarg(self) -> None:
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        result = list(session.stream_run(parallelization_modes={ParallelizationMode.SYNC}, carrier=_CARRIER))

        assert len(result) == 1


class TestChildBootstrapParameterAcceptedAtEveryEntryPoint:
    """child_bootstrap is accepted at every entry point, like carrier."""

    def test_run_all_accepts_child_bootstrap_kwarg(self) -> None:
        result = mloda.run_all(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
            child_bootstrap=_noop_child_bootstrap,
        )

        assert len(result) == 1

    def test_stream_all_accepts_child_bootstrap_kwarg(self) -> None:
        result = list(
            mloda.stream_all(
                [Feature(name="run_id_carrier_e2e_col_one")],
                compute_frameworks=["PythonDictFramework"],
                plugin_collector=_ENABLED,
                parallelization_modes={ParallelizationMode.SYNC},
                child_bootstrap=_noop_child_bootstrap,
            )
        )

        assert len(result) == 1

    def test_session_run_accepts_child_bootstrap_kwarg(self) -> None:
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        result = session.run(parallelization_modes={ParallelizationMode.SYNC}, child_bootstrap=_noop_child_bootstrap)

        assert len(result) == 1

    def test_session_stream_run_accepts_child_bootstrap_kwarg(self) -> None:
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
        )

        result = list(
            session.stream_run(parallelization_modes={ParallelizationMode.SYNC}, child_bootstrap=_noop_child_bootstrap)
        )

        assert len(result) == 1


class TestRunIdAndCarrierSurfaceOnHookContext:
    """The session's minted run_id and the exact carrier dict both reach the captured HookContext."""

    def test_captured_run_id_matches_session_and_carrier_matches_exact_dict_passed(self) -> None:
        extender = _ContextCapturingExtender()
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        session.run(
            parallelization_modes={ParallelizationMode.SYNC},
            carrier=_CARRIER,
        )

        assert extender.captured is not None
        assert extender.captured.run_id is not None
        assert_valid_uuid7(extender.captured.run_id)
        assert extender.captured.plan_id == session.plan_id
        assert extender.captured.structure_hash is not None
        assert extender.captured.structure_hash == session.plan_context.structure_hash
        assert extender.captured.content_hash is not None
        assert extender.captured.content_hash == session.plan_context.content_hash
        assert extender.captured.run_id != session.plan_id
        assert extender.captured.carrier == _CARRIER

    @pytest.mark.parametrize("entry", ["run_all", "stream_all", "run", "stream_run"])
    def test_result_ids_match_the_hook_context_ids(self, entry: str) -> None:
        extender = _ContextCapturingExtender()
        kwargs: dict[str, Any] = {
            "compute_frameworks": ["PythonDictFramework"],
            "plugin_collector": _ENABLED,
            "parallelization_modes": {ParallelizationMode.SYNC},
            "function_extender": {extender},
        }
        features = [Feature(name="run_id_carrier_e2e_col_one")]

        session_plan_id: str | None = None
        if entry in ("run", "stream_run"):
            session = mloda.prepare(features, **kwargs)
            session_plan_id = session.plan_id
            result = getattr(session, entry)(parallelization_modes={ParallelizationMode.SYNC})
        else:
            result = getattr(mloda, entry)(features, **kwargs)
        run_id_before = result.run_id
        plan_id_before = result.plan_id
        list(result)

        assert extender.captured is not None
        assert result.run_id == extender.captured.run_id
        assert result.plan_id == extender.captured.plan_id
        if session_plan_id is not None:
            assert result.plan_id == session_plan_id
        assert result.run_id is not None
        assert_valid_uuid7(result.run_id)
        assert result.run_id != result.plan_id
        assert (run_id_before, plan_id_before) == (result.run_id, result.plan_id)

    def test_stream_run_captures_the_session_structure_hash(self) -> None:
        extender = _ContextCapturingExtender()
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        list(session.stream_run(parallelization_modes={ParallelizationMode.SYNC}))

        assert extender.captured is not None
        assert extender.captured.plan_id == session.plan_id
        assert extender.captured.structure_hash is not None
        assert extender.captured.structure_hash == session.plan_context.structure_hash


class TestCarrierIsCopiedOnIngestNotAliased:
    """HookContext.carrier must be a copy, so a hook mutating it can't leak into the caller's dict."""

    def test_captured_carrier_is_not_the_same_object_as_the_dict_passed_in(self) -> None:
        extender = _ContextCapturingExtender()
        caller_carrier = dict(_CARRIER)
        session = mloda.prepare(
            [Feature(name="run_id_carrier_e2e_col_one")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        session.run(
            parallelization_modes={ParallelizationMode.SYNC},
            carrier=caller_carrier,
        )

        assert extender.captured is not None
        assert extender.captured.carrier == caller_carrier
        assert extender.captured.carrier is not caller_carrier
        assert extender.captured.carrier is not _CARRIER

        # The ComputeFramework-owned copy is read-only, and the caller's dict stays untouched.
        assert extender.captured.carrier is not None
        with pytest.raises(TypeError):
            extender.captured.carrier["mutated"] = "yes"
        assert "mutated" not in caller_carrier
        assert caller_carrier == _CARRIER


class TestTwoFeatureGroupsShareSameRunId:
    """Two feature groups computed within the SAME run_all()/run() call get the SAME run_id."""

    def test_both_feature_groups_capture_the_same_run_id(self) -> None:
        extender = _MultiCaptureExtender()
        session = mloda.prepare(
            [
                Feature(name="run_id_carrier_e2e_col_one"),
                Feature(name="run_id_carrier_e2e_col_two"),
            ],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_ENABLED,
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        session.run(parallelization_modes={ParallelizationMode.SYNC})

        assert len(extender.captured) == 2
        run_ids = {context.run_id for context in extender.captured}
        (run_id,) = run_ids
        assert run_id is not None
        assert_valid_uuid7(run_id)
        assert {context.plan_id for context in extender.captured} == {session.plan_id}
        assert session.plan_context.structure_hash is not None
        assert {context.structure_hash for context in extender.captured} == {session.plan_context.structure_hash}
        assert session.plan_context.content_hash is not None
        assert {context.content_hash for context in extender.captured} == {session.plan_context.content_hash}

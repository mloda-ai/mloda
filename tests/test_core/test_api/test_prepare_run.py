"""
Tests for the prepare() / run() public API on mlodaAPI.

These tests define the contract for a two-phase execution model:
  1. prepare() - classmethod that builds the execution plan and returns a reusable mlodaAPI instance
  2. run() - instance method that executes with fresh api_data, reusing the cached plan
"""

import dataclasses
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType
from unittest.mock import patch
from typing import Any
from uuid import uuid4

import numpy as np
import pytest

from mloda.core.abstract_plugins.components.framework_transformer.cfw_transformer import ComputeFrameworkTransformer
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext
from mloda.core.api.plan_lock import _lock_text, plan_structure_hash
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.runtime import mp_context
from mloda.core.runtime.flight.runner_flight_server import ParallelRunnerFlightServer
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.core.runtime.worker_manager import WorkerManager

from mloda.user import (
    mloda,
    mlodaAPI,
    Feature,
    FilterType,
    GlobalFilter,
    JoinSpec,
    Link,
    ParallelizationMode,
    PluginCollector,
)
from mloda.provider import (
    ApiDataFG,
    ComputeFramework,
    FeatureGroup,
    FeatureSet,
    DataCreatorFeatureGroup,
    PropertySpec,
    property_spec,
)
from tests.test_plugins.extender.test_hook_context_wiring import _MultiHookCapturingExtender
from tests.test_core.test_abstract_plugins.name_bound_fixtures import make_name_bound_fg, make_root_fg
from mloda.steward import RunSurface
from mloda.user import Options, FeatureName, Index
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from tests.test_plugins.api.test_simplified_api_data import (
    ApiNeutralBoundedFG,
    ApiNeutralGenericFG,
    ApiNeutralPandasOnlyFG,
)


CTX_DEFAULT = "prskip_ctx_val"
CTX_KEY = "prskip_ctx_default"


def _make_boundary_probe_fg(feature_name: str) -> type[FeatureGroup]:
    """Root FeatureGroup whose calculate_feature reads feature.options directly (no options_with_defaults)."""

    class PrSkipBoundaryProbeFeatureGroup(DataCreatorFeatureGroup):
        PROPERTY_MAPPING = {CTX_KEY: PropertySpec("A context concrete default.", context=True, default=CTX_DEFAULT)}

        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {feature_name}

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return {str(f.name): [{"ctx": f.options.get(CTX_KEY)}] for f in features.features}

    return PrSkipBoundaryProbeFeatureGroup


def _single_row(frame: Any, column: str) -> Any:
    values = list(frame[column]) if isinstance(frame, dict) else [row[column] for row in frame]
    assert len(values) == 1, f"expected exactly one row for {column}, got {values!r}"
    return values[0]


class PrepareRunApiFeature(FeatureGroup):
    """A simple feature that consumes api data for prepare/run tests."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="api_id", index=Index(("api_id",))),
            Feature(name="api_value", index=Index(("api_id",))),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["PrepareRunApiFeature"] = data["api_id"].astype(str) + "_" + data["api_value"]
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


_enabled = PluginCollector.enabled_feature_groups(
    {
        ApiDataFG,
        PrepareRunApiFeature,
    }
)


class PrepareRunDictCreator(DataCreatorFeatureGroup):
    """Dict-framework root keyed by prj_creator_id."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"prj_creator_id", "prj_creator_value"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"prj_creator_id": list(range(8)), "prj_creator_value": [f"c{i}" for i in range(8)]}


class PrepareRunJoinedFeature(FeatureGroup):
    """Pandas group left-joining api data with the dict creator, so the plan transforms and joins."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        link = Link.left(
            JoinSpec(ApiDataFG, Index(("api_id",))), JoinSpec(PrepareRunDictCreator, Index(("prj_creator_id",)))
        )
        return {
            Feature(name="api_value", link=link, index=Index(("api_id",))),
            Feature(name="prj_creator_value", index=Index(("prj_creator_id",))),
        }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["PrepareRunJoinedFeature"] = data["api_value"].fillna("") + "_" + data["prj_creator_value"].fillna("")
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


_joined_enabled = PluginCollector.enabled_feature_groups({ApiDataFG, PrepareRunDictCreator, PrepareRunJoinedFeature})


class TestPrepareReturnsInstance:
    """Test 1: prepare() returns an mlodaAPI instance."""

    def test_prepare_returns_mloda_api_instance(self) -> None:
        """Calling mlodaAPI.prepare() should return an mlodaAPI instance with a cached execution plan."""
        api_data = {
            "PrepareExample": {
                "api_id": [1, 2, 3],
                "api_value": ["a", "b", "c"],
            }
        }

        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]

        session = mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=api_data,
            plugin_collector=_enabled,
        )

        assert isinstance(session, mlodaAPI)


class TestRunReturnsResults:
    """Test 2: run() returns a list of results."""

    def test_run_returns_results(self) -> None:
        """After prepare(), calling run() should execute the plan and return a list of results."""
        api_data = {
            "PrepareExample": {
                "api_id": [1, 2, 3],
                "api_value": ["a", "b", "c"],
            }
        }

        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]

        session = mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=api_data,
            plugin_collector=_enabled,
        )

        result = session.run(api_data=api_data)

        assert isinstance(result, list)
        assert len(result) == 1
        df = result[0]
        assert "PrepareRunApiFeature" in df.columns
        assert len(df) == 3
        assert df["PrepareRunApiFeature"].tolist() == ["1_a", "2_b", "3_c"]


class TestRunMatchesRunAllOutput:
    """Test 3: run() output matches run_all() output."""

    def test_run_matches_run_all_output(self) -> None:
        """The prepare()+run() path must produce the same results as run_all()."""
        api_data = {
            "PrepareExample": {
                "api_id": [10, 20],
                "api_value": ["x", "y"],
            }
        }

        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]

        run_all_result = mloda.run_all(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=api_data,
            plugin_collector=_enabled,
        )

        session = mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=api_data,
            plugin_collector=_enabled,
        )
        prepare_run_result = session.run(api_data=api_data)

        assert len(run_all_result) == len(prepare_run_result)

        df_run_all = run_all_result[0]
        df_prepare_run = prepare_run_result[0]

        assert df_run_all["PrepareRunApiFeature"].tolist() == df_prepare_run["PrepareRunApiFeature"].tolist()


class TestMultipleSequentialRuns:
    """Test 4: Multiple sequential runs with different api_data produce correct, independent results."""

    def test_multiple_sequential_runs_with_different_api_data(self) -> None:
        """prepare() once, then run() twice with different api_data.
        Each run should produce results matching only its own input data.
        """
        initial_api_data = {
            "PrepareExample": {
                "api_id": [1],
                "api_value": ["initial"],
            }
        }

        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]

        session = mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=initial_api_data,
            plugin_collector=_enabled,
        )

        first_api_data = {
            "PrepareExample": {
                "api_id": [1, 2],
                "api_value": ["a", "b"],
            }
        }
        first_result = session.run(api_data=first_api_data)

        assert len(first_result) == 1
        df_first = first_result[0]
        assert df_first["PrepareRunApiFeature"].tolist() == ["1_a", "2_b"]

        second_api_data = {
            "PrepareExample": {
                "api_id": [10, 20, 30],
                "api_value": ["x", "y", "z"],
            }
        }
        second_result = session.run(api_data=second_api_data)

        assert len(second_result) == 1
        df_second = second_result[0]
        assert df_second["PrepareRunApiFeature"].tolist() == ["10_x", "20_y", "30_z"]


class _RefuseSecondRunStartExtender(Extender):
    """Raises from on_run_start on the second run only."""

    raise_on_error = True

    def __init__(self) -> None:
        self.starts = 0

    def wraps(self) -> set[ExtenderHook]:
        return set()

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    def on_run_start(self, run: Any, plan: Any, steps: Any) -> None:
        self.starts += 1
        if self.starts == 2:
            raise RuntimeError("refuse second run")


def _rerun(
    session: Any, path: str, api_data: dict[str, Any], modes: set[ParallelizationMode] | None = None
) -> list[Any]:
    extra: dict[str, Any] = {} if modes is None else {"parallelization_modes": modes}
    if path == "batch":
        return list(session.run(api_data=api_data, **extra))
    return list(session.stream_run(api_data=api_data, **extra))


class TestFailedRerunDoesNotExposeStaleResults:
    """A failed re-run raises, and the next successful run returns only its own fresh data."""

    _first = {"PrepareExample": {"api_id": [1, 2], "api_value": ["a", "b"]}}
    _fresh = {"PrepareExample": {"api_id": [7, 8, 9], "api_value": ["p", "q", "r"]}}

    def _prepare(self, function_extender: Any = None) -> Any:
        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]
        return mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data={"PrepareExample": {"api_id": [1], "api_value": ["initial"]}},
            plugin_collector=_enabled,
            function_extender=function_extender,
        )

    @staticmethod
    def _assert_fresh(frames: list[Any]) -> None:
        assert len(frames) == 1
        assert frames[0]["PrepareRunApiFeature"].tolist() == ["7_p", "8_q", "9_r"]

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_rerun_failing_in_computation_then_fresh_run(self, path: str) -> None:
        session = self._prepare()
        first = _rerun(session, path, self._first)
        assert first[0]["PrepareRunApiFeature"].tolist() == ["1_a", "2_b"]

        bad = {"PrepareExample": {"api_id": [1, 2], "api_value": [3, 4]}}
        with pytest.raises(TypeError) as raised:
            _rerun(session, path, bad)
        assert getattr(raised.value, "__notes__", None) is None

        self._assert_fresh(_rerun(session, path, self._fresh))
        assert not hasattr(session, "runner")

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_rerun_refused_at_start_then_fresh_run(self, path: str) -> None:
        session = self._prepare(function_extender={_RefuseSecondRunStartExtender()})
        _rerun(session, path, self._first)

        with pytest.raises(RuntimeError, match="refuse second run"):
            _rerun(session, path, self._first)

        self._assert_fresh(_rerun(session, path, self._fresh))
        assert not hasattr(session, "runner")


class TestSessionKeepsNoPerRunState:
    """The prepared session holds no orchestrator and RunResult carries none."""

    def test_removed_session_api_and_result_holds_no_orchestrator(self) -> None:
        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]
        data = {"PrepareExample": {"api_id": [1], "api_value": ["a"]}}
        session = mloda.prepare(
            features, compute_frameworks=[PandasDataFrame], api_data=data, plugin_collector=_enabled
        )

        session._connection_handles[0] = "handle"

        result = session.run(api_data=data)

        for name in ("runner", "get_result", "get_artifacts"):
            assert not hasattr(session, name)
        assert not hasattr(result, "runner")
        assert not any(isinstance(value, ExecutionOrchestrator) for value in vars(result).values())
        assert not any(isinstance(value, ExecutionOrchestrator) for value in vars(session).values())
        assert result._connection_handles is not session._connection_handles


class _RunIdRecordingExtender(Extender):
    """Records the run_id of every CALCULATE context."""

    def __init__(self) -> None:
        self.run_ids: list[str] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        assert context is not None and context.run_id is not None
        self.run_ids.append(context.run_id)
        return func(*args, **kwargs)


class TestConcurrentRunsOnOneSession:
    """One prepared session serves concurrent runs without sharing per-run state."""

    @staticmethod
    def _data(i: int) -> dict[str, Any]:
        return {"PrepareExample": {"api_id": [i, i + 100], "api_value": [f"v{i}", f"w{i}"]}}

    @staticmethod
    def _plan_state(session: Any) -> list[tuple[Any, dict[str, Any], dict[str, Any], list[dict[str, Any]], list[Any]]]:
        """Per step: vars, FeatureSet vars, Feature vars, and (group, context) copies of every Options."""
        state = []
        for step in session.engine.execution_planner:
            fs = getattr(step, "features", None)
            features = list(fs.features) if fs is not None else []
            options = [(f.options.group, f.options.context) for f in features]
            state.append(
                (
                    step,
                    dict(vars(step)),
                    dict(vars(fs)) if fs is not None else {},
                    [dict(vars(f)) for f in features],
                    [(f.options, dict(g), dict(c)) for f, (g, c) in zip(features, options)],
                )
            )
        return state

    @staticmethod
    def _prepare(plan: str, modes: set[ParallelizationMode] | None) -> Any:
        joined = plan != "single_framework"
        session = mloda.prepare(
            [Feature(name="PrepareRunJoinedFeature" if joined else "PrepareRunApiFeature")],
            compute_frameworks=[PandasDataFrame, PythonDictFramework] if joined else [PandasDataFrame],
            api_data=TestConcurrentRunsOnOneSession._data(0),
            plugin_collector=_joined_enabled if joined else _enabled,
            parallelization_modes=modes,
        )
        if joined:
            assert session.engine is not None
            kinds = {type(step) for step in session.engine.execution_planner}
            assert {TransformFrameworkStep, JoinStep} <= kinds
        return session

    @staticmethod
    def _drop_pandas_edges(registry: Any, rebuilds: list[int]) -> list[tuple[Any, Any]]:
        """Simulates a gated backend imported after prepare: pandas edges missing, rebuilds slowed and counted."""
        prefix = "mloda_plugins.compute_framework.base_implementations.pandas."
        dropped = [pair for pair, t in registry.transformer_map.items() if t.__module__.startswith(prefix)]
        assert dropped
        registry.transformer_map = {k: v for k, v in registry.transformer_map.items() if k not in dropped}
        registry._seen_lazy_dirs = registry._seen_lazy_dirs - {"pandas"}
        real_add = registry.add

        def slow_add(transformer: Any, into: Any = None) -> bool:
            if into is not None and into is not registry.transformer_map:
                time.sleep(0.005)
            return bool(real_add(transformer, into))

        registry.add = slow_add
        real_register_all = registry._register_all

        def counting_register_all() -> None:
            rebuilds.append(1)
            real_register_all()

        registry._register_all = counting_register_all
        return dropped

    @staticmethod
    def _snapshot(session: Any) -> tuple[Any, ...]:
        state = TestConcurrentRunsOnOneSession._plan_state(session)
        for _, step_vars, *_ in state:
            assert "step_is_done" not in step_vars and "location" not in step_vars
        return dict(vars(session)), dict(vars(session.engine)), session.resolved_plan(), state

    @staticmethod
    def _assert_unchanged(session: Any, snapshot: tuple[Any, ...]) -> None:
        session_before, engine_before, plan_before, plan_state_before = snapshot
        for before, after in ((session_before, vars(session)), (engine_before, vars(session.engine))):
            assert after.keys() == before.keys()
            assert all(after[key] is before[key] for key in before)
        assert session.resolved_plan() == plan_before
        plan_state_after = TestConcurrentRunsOnOneSession._plan_state(session)
        assert len(plan_state_after) == len(plan_state_before)
        for step_before, step_after in zip(plan_state_before, plan_state_after):
            assert step_before[0] is step_after[0]
            for vars_before, vars_after in ((step_before[1], step_after[1]), (step_before[2], step_after[2])):
                assert vars_after.keys() == vars_before.keys()
                assert all(vars_after[key] is vars_before[key] for key in vars_before)
            for feature_before, feature_after in zip(step_before[3], step_after[3]):
                assert feature_after.keys() == feature_before.keys()
                assert all(feature_after[key] is feature_before[key] for key in feature_before)
            for (_, group, context), (_, group_before, context_before) in zip(step_after[4], step_before[4]):
                assert group == group_before
                assert context == context_before

    @pytest.mark.parametrize(
        "modes", [{ParallelizationMode.SYNC}, {ParallelizationMode.THREADING}], ids=["sync", "threading"]
    )
    def test_concurrent_runs_with_an_extender_carry_their_own_run_id(self, modes: set[ParallelizationMode]) -> None:
        extender = _RunIdRecordingExtender()
        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature")],
            compute_frameworks=[PandasDataFrame],
            api_data=self._data(0),
            plugin_collector=_enabled,
            parallelization_modes=modes,
            function_extender={extender},
        )
        session.run(api_data=self._data(0))
        extender.run_ids.clear()
        barrier = threading.Barrier(8, timeout=5)

        def worker(i: int) -> str:
            barrier.wait()
            return str(session.run(api_data=self._data(i)).run_id)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, i) for i in range(8)]
            run_ids = [future.result(timeout=8) for future in futures]

        assert len(set(run_ids)) == 8
        assert set(extender.run_ids) == set(run_ids)
        per_run = {run_id: extender.run_ids.count(run_id) for run_id in run_ids}
        assert len(set(per_run.values())) == 1

    @pytest.mark.parametrize("plan", ["single_framework", "transform_join", "transform_join_lazy_refresh"])
    @pytest.mark.parametrize("path", ["batch", "stream"])
    @pytest.mark.parametrize(
        "modes", [{ParallelizationMode.SYNC}, {ParallelizationMode.THREADING}], ids=["sync", "threading"]
    )
    def test_threads_get_their_own_results_and_session_is_unchanged(
        self, path: str, modes: set[ParallelizationMode], plan: str
    ) -> None:
        session = self._prepare(plan, modes)
        column = "PrepareRunApiFeature" if plan == "single_framework" else "PrepareRunJoinedFeature"
        if plan == "single_framework":
            expected = {i: [f[column].tolist() for f in _rerun(session, path, self._data(i), modes)] for i in range(8)}
        else:
            expected = {i: [[f"v{i}_c{i}", f"w{i}_"]] for i in range(8)}
        rebuilds: list[int] = []
        lazy = plan.endswith("lazy_refresh")
        dropped = self._drop_pandas_edges(session.engine.transformer, rebuilds) if lazy else []

        snapshot = self._snapshot(session)
        barrier = threading.Barrier(8, timeout=5)

        def worker(i: int) -> list[Any]:
            barrier.wait()
            return [f[column].tolist() for f in _rerun(session, path, self._data(i), modes)]

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, i) for i in range(8)]
            got = {i: future.result(timeout=8) for i, future in enumerate(futures)}

        assert got == expected
        if lazy:
            assert len(rebuilds) == 1
        assert all(pair in session.engine.transformer.transformer_map for pair in dropped)
        self._assert_unchanged(session, snapshot)

    @staticmethod
    def _spy_modes(monkeypatch: pytest.MonkeyPatch) -> list[set[ParallelizationMode]]:
        seen: list[set[ParallelizationMode]] = []
        original = mlodaAPI._enter_runner_context

        def spy(self: Any, runner: Any, modes: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(set(modes))
            return original(self, runner, modes, *args, **kwargs)

        monkeypatch.setattr(mlodaAPI, "_enter_runner_context", spy)
        return seen

    @pytest.mark.parametrize("path", ["batch", "stream"])
    @pytest.mark.parametrize(
        "prepared, passed, expected",
        [
            ({ParallelizationMode.THREADING}, None, {ParallelizationMode.THREADING}),
            ({ParallelizationMode.THREADING}, {ParallelizationMode.SYNC}, {ParallelizationMode.SYNC}),
            (None, None, {ParallelizationMode.SYNC}),
        ],
        ids=["prepared_used", "passed_wins", "default_sync"],
    )
    def test_run_mode_comes_from_prepare_unless_passed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        path: str,
        prepared: set[ParallelizationMode] | None,
        passed: set[ParallelizationMode] | None,
        expected: set[ParallelizationMode],
    ) -> None:
        session = self._prepare("single_framework", prepared)
        seen = self._spy_modes(monkeypatch)

        frames = _rerun(session, path, self._data(3), passed)

        assert seen == [expected]
        assert [f["PrepareRunApiFeature"].tolist() for f in frames] == [["3_v3", "103_w3"]]

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_session_keeps_frozen_copy_of_prepared_modes(self, monkeypatch: pytest.MonkeyPatch, path: str) -> None:
        modes = {ParallelizationMode.THREADING}
        session = self._prepare("single_framework", modes)
        modes.discard(ParallelizationMode.THREADING)
        modes.add(ParallelizationMode.SYNC)
        seen = self._spy_modes(monkeypatch)

        frames = _rerun(session, path, self._data(3))

        assert seen == [{ParallelizationMode.THREADING}]
        assert [f["PrepareRunApiFeature"].tolist() for f in frames] == [["3_v3", "103_w3"]]

    # Two MULTIPROCESSING runs; the first may pay the Manager, forkserver and flight server cold starts.
    @pytest.mark.timeout(60)
    def test_repeated_multiprocessing_runs_get_their_own_results_and_session_is_unchanged(
        self, flight_server: Any
    ) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}
        session = self._prepare("transform_join", modes)
        snapshot = self._snapshot(session)

        for i in (1, 2):
            result = session.run(api_data=self._data(i), parallelization_modes=modes, flight_server=flight_server)
            assert [f["PrepareRunJoinedFeature"].tolist() for f in result] == [[f"v{i}_c{i}", f"w{i}_"]]

        self._assert_unchanged(session, snapshot)

    @pytest.fixture
    def fresh_server(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[ParallelRunnerFlightServer, list[Any]]]:
        """An unstarted flight server and every child process it spawns; all reaped on teardown."""
        started: list[Any] = []
        real_start = mp_context.start_daemon_process

        def spy(*args: Any, **kwargs: Any) -> Any:
            process = real_start(*args, **kwargs)
            started.append(process)
            return process

        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.start_daemon_process", spy)
        server = ParallelRunnerFlightServer()
        yield server, started
        server.end_flight_server_process()
        for process in started:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)

    # Three threads share one fresh flight server; the cold starts (Manager, forkserver, server) overlap.
    @pytest.mark.timeout(60)
    def test_concurrent_multiprocessing_runs_of_one_session_keep_their_own_flight_tables(
        self, fresh_server: tuple[ParallelRunnerFlightServer, list[Any]]
    ) -> None:
        server, started = fresh_server
        modes = {ParallelizationMode.MULTIPROCESSING}
        session = self._prepare("transform_join", modes)
        snapshot = self._snapshot(session)
        threads = 3
        barrier = threading.Barrier(threads, timeout=30)

        def run(i: int) -> Any:
            barrier.wait()
            return session.run(api_data=self._data(i), parallelization_modes=modes, flight_server=server)

        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = [pool.submit(run, i) for i in range(threads)]
            results = [f.result(timeout=55) for f in futures]

        for i, result in enumerate(results):
            assert [f["PrepareRunJoinedFeature"].tolist() for f in result] == [[f"v{i}_c{i}", f"w{i}_"]]
        self._assert_unchanged(session, snapshot)
        assert len(started) == 1

    @pytest.mark.parametrize("call_site", ["run", "stream_run", "run_all", "stream_all"])
    def test_multiprocessing_without_flight_server_is_refused_naming_it(self, call_site: str) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}
        with (
            patch("mloda.core.runtime.run.shared_manager") as shared,
            patch.object(WorkerManager, "prestart_workers") as prestart,
            pytest.raises(ValueError, match="flight_server") as raised,
        ):
            if call_site in ("run_all", "stream_all"):
                getattr(mloda, call_site)(
                    [Feature(name="PrepareRunJoinedFeature")],
                    compute_frameworks=[PandasDataFrame, PythonDictFramework],
                    api_data=self._data(0),
                    plugin_collector=_joined_enabled,
                    parallelization_modes=modes,
                )
            else:
                session = self._prepare("transform_join", modes)
                getattr(session, call_site)(api_data=self._data(1), parallelization_modes=modes)
        assert "worker process" in str(raised.value)
        shared.assert_not_called()
        prestart.assert_not_called()


class _StartCountingExtender(Extender):
    """Counts on_run_start calls and keeps the RunContexts it sees."""

    def __init__(self) -> None:
        self.starts = 0
        self.runs: list[Any] = []

    def wraps(self) -> set[ExtenderHook]:
        return set()

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    def on_run_start(self, run: Any, plan: Any, steps: Any) -> None:
        self.starts += 1
        self.runs.append(run)


class TestRunRefusesApiDataThatDiffersFromPrepare:
    """run()/stream_run() refuse api_data whose sets differ from prepare() before the run starts."""

    _prepared = {"PrepareExample": {"api_id": [1], "api_value": ["initial"]}}

    def _prepare(self, extender: Any) -> Any:
        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]
        return mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=self._prepared,
            plugin_collector=_enabled,
            function_extender={extender},
        )

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_missing_set_key_is_refused(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)

        with pytest.raises(ValueError, match="PrepareExample"):
            _rerun(session, path, {"OtherKey": {"api_id": [1], "api_value": ["a"]}})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_different_column_names_are_refused(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)

        with pytest.raises(ValueError, match=r"(?s)PrepareExample.*api_other"):
            _rerun(session, path, {"PrepareExample": {"api_id": [1], "api_other": ["a"]}})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_api_data_for_a_plan_prepared_without_it_is_refused(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = mloda.prepare(
            [Feature(f"{_PFEXT_MARKER}_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_pfext_enabled,
            function_extender={extender},
        )

        with pytest.raises(ValueError, match="PrepareExample"):
            _rerun(session, path, {"PrepareExample": {"api_id": [1]}})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_column_order_alone_is_accepted(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)

        _rerun(session, path, {"PrepareExample": {"api_value": ["a"], "api_id": [1]}})

        assert extender.starts == 1

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_empty_run_data_is_refused_when_the_plan_has_sets(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)

        with pytest.raises(ValueError, match="PrepareExample"):
            _rerun(session, path, {})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_non_mapping_set_value_is_refused_without_leaking_it(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)
        secret = "prepare_run_secret_value_q7"

        with pytest.raises(ValueError, match="PrepareExample") as raised:
            _rerun(session, path, {"PrepareExample": secret})

        assert secret not in str(raised.value)
        assert "str" in str(raised.value)
        assert extender.starts == 0


class TestRunRefusesShapeThatDiffersFromDefaultPrepare:
    """A default-prepared session records dict-of-list sets and refuses other shapes before the run starts."""

    _lists = {"NeutralSet": {"api_neutral_id": [1], "api_neutral_val": ["initial"]}}

    def _prepare(self, extender: Any, compute_frameworks: Any = None, group: Any = ApiNeutralBoundedFG) -> Any:
        return mloda.prepare(
            ["api_neutral_id"],
            compute_frameworks=compute_frameworks,
            api_data=self._lists,
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
            function_extender={extender},
        )

    @pytest.mark.parametrize("group", [ApiNeutralBoundedFG, ApiNeutralGenericFG])
    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_ndarray_column_is_refused_naming_set_and_column(self, path: str, group: Any) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender, group=group)

        with pytest.raises(ValueError, match=r"(?s)NeutralSet.*api_neutral_id"):
            _rerun(session, path, {"NeutralSet": {"api_neutral_id": np.array([1]), "api_neutral_val": ["a"]}})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_non_dict_mapping_is_refused_naming_the_set(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)

        data = MappingProxyType({"api_neutral_id": [1], "api_neutral_val": ["a"]})
        with pytest.raises(ValueError, match="NeutralSet"):
            _rerun(session, path, {"NeutralSet": data})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_dict_subclass_with_lists_is_accepted(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender)

        _rerun(session, path, {"NeutralSet": OrderedDict(api_neutral_id=[1], api_neutral_val=["a"])})

        assert extender.starts == 1

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_step_on_a_framework_not_taking_the_dict_accepts_an_ndarray_column(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender, group=ApiNeutralPandasOnlyFG)

        _rerun(session, path, {"NeutralSet": {"api_neutral_id": np.array([1]), "api_neutral_val": ["a"]}})

        assert extender.starts == 1

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_explicit_dict_framework_session_refuses_an_ndarray_column(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender, compute_frameworks=[PythonDictFramework])

        with pytest.raises(ValueError, match=r"(?s)NeutralSet.*api_neutral_id"):
            _rerun(session, path, {"NeutralSet": {"api_neutral_id": np.array([1]), "api_neutral_val": ["a"]}})

        assert extender.starts == 0

    @pytest.mark.parametrize("path", ["batch", "stream"])
    def test_explicit_list_session_accepts_a_tuple_column(self, path: str) -> None:
        extender = _StartCountingExtender()
        session = self._prepare(extender, compute_frameworks=[PandasDataFrame])

        _rerun(session, path, {"NeutralSet": {"api_neutral_id": (1,), "api_neutral_val": ("a",)}})

        assert extender.starts == 1


def _run_twice_under_spies(name_bound: bool) -> dict[str, Any]:
    """Prepare, then run twice under spies; throwaway groups never outlive this frame."""
    seen: dict[str, Any] = {}
    if name_bound:
        fg = make_name_bound_fg(
            "PrSkip",
            __name__,
            "prskipop",
            ("prskip_first", "prskip_second"),
            defaults={"prskip_first": "a", "prskip_second": "a"},
            seen=seen,
            input_column="prskip_src",
        )
        source = make_root_fg("PrSkipRoot", __name__, "prskip_src", [1, 2])
        name = "prskip_src__prskipop_q_b"
        expected: tuple[Any, ...] = ("q", "b")
    else:
        fg = _make_boundary_probe_fg("prskip_default_feature")
        source = fg
        name = "prskip_default_feature"
        expected = (CTX_DEFAULT,)
    session = mloda.prepare(
        [Feature(name)],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({fg, source}),
    )
    seen.clear()
    with (
        patch.object(FeatureGroup, "options_with_defaults", wraps=FeatureGroup.options_with_defaults) as defaults,
        patch.object(FeatureGroup, "name_bindings", wraps=FeatureGroup.name_bindings) as bindings,
        patch.object(Feature, "__hash__", autospec=True, side_effect=Feature.__hash__) as hashes,
    ):
        first = session.run()
        second = session.run()
    if not name_bound:
        seen[name] = (_single_row(second[0], name)["ctx"],)
    return {
        "defaults": defaults.call_count,
        "bindings": bindings.call_count,
        "hashes": hashes.call_count,
        "seen": seen.get(name),
        "expected": expected,
        "result_counts": (len(first), len(second)),
    }


def _replace_options_between_runs() -> list[Any]:
    """Prepare with copy_features=False, run, swap the plan feature's options for a fresh Options, run again."""
    fg = _make_boundary_probe_fg("prskip_replaced_feature")
    feature = Feature("prskip_replaced_feature")
    session = mloda.prepare(
        [feature],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({fg}),
        copy_features=False,
    )
    session.run()
    feature.options = Options()
    return list(session.run())


class TestStepStateDoesNotLeakBetweenRuns:
    """Test 5: Internal step state does not leak between runs."""

    def test_step_state_does_not_leak_between_runs(self) -> None:
        """prepare() once, run() twice with the same data.
        Both runs must succeed and produce identical results.
        If per-run step state leaked from the first run,
        the second run would fail or produce wrong results.
        """
        api_data = {
            "PrepareExample": {
                "api_id": [5, 6],
                "api_value": ["p", "q"],
            }
        }

        features: list[Feature | str] = [Feature(name="PrepareRunApiFeature")]

        session = mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=api_data,
            plugin_collector=_enabled,
        )

        first_result = session.run(api_data=api_data)
        second_result = session.run(api_data=api_data)

        assert len(first_result) == 1
        assert len(second_result) == 1

        df_first = first_result[0]
        df_second = second_result[0]

        assert df_first["PrepareRunApiFeature"].tolist() == ["5_p", "6_q"]
        assert df_second["PrepareRunApiFeature"].tolist() == ["5_p", "6_q"]
        assert df_first["PrepareRunApiFeature"].tolist() == df_second["PrepareRunApiFeature"].tolist()

    @pytest.mark.parametrize("name_bound", [False, True], ids=["declared_defaults", "name_bound_chain"])
    def test_runs_skip_default_materialization_recompute(self, name_bound: bool) -> None:
        """After prepare(), run() neither recomputes defaults/name bindings nor hashes features."""
        observed = _run_twice_under_spies(name_bound)

        assert observed["defaults"] == 0
        assert observed["bindings"] == 0
        assert observed["hashes"] == 0
        assert observed["seen"] == observed["expected"]
        assert observed["result_counts"] == (1, 1)

    def test_run_after_options_replacement_still_materializes_defaults(self) -> None:
        """With copy_features=False, replacing a plan feature's options after prepare() must not lose defaults."""
        results = _replace_options_between_runs()
        assert _single_row(results[0], "prskip_replaced_feature")["ctx"] == CTX_DEFAULT

    def test_runs_build_no_transformer_registry(self) -> None:
        """After prepare(), runs converting dict api_data to pandas reuse the plan's one registry."""
        api_data = {"PrepareExample": {"api_id": [5, 6], "api_value": ["p", "q"]}}
        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature")],
            compute_frameworks=[PandasDataFrame],
            api_data=api_data,
            plugin_collector=_enabled,
        )

        original_init = ComputeFrameworkTransformer.__init__
        constructed: list[int] = []

        def _counting_init(self: ComputeFrameworkTransformer) -> None:
            constructed.append(1)
            original_init(self)

        with patch.object(ComputeFrameworkTransformer, "__init__", _counting_init):
            session.run(api_data=api_data)
            session.run(api_data=api_data)

        assert constructed == []


_PFEXT_MARKER = "prepfallback051"


class _PrepareRunExtenderFeatureGroup(DataCreatorFeatureGroup):
    """Simple root feature group for pinning function_extender fallback between prepare() and run()."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {f"{_PFEXT_MARKER}_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {f"{_PFEXT_MARKER}_col": [1, 2, 3]}


class _CalculateHookRecordingExtender(Extender):
    """Counts FEATURE_GROUP_CALCULATE_FEATURE invocations it wraps."""

    def __init__(self, priority: int = 100) -> None:
        self.priority = priority
        self.call_count = 0

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        return func(*args, **kwargs)


_pfext_enabled = PluginCollector.enabled_feature_groups({_PrepareRunExtenderFeatureGroup})


class TestRunUsesSessionFunctionExtender:
    """function_extender is session-level: set once at prepare(), reused by every run()."""

    def test_run_fires_the_extender_passed_to_prepare(self) -> None:
        recorder = _CalculateHookRecordingExtender()

        session = mloda.prepare(
            [Feature(f"{_PFEXT_MARKER}_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_pfext_enabled,
            function_extender={recorder},
        )
        session.run()

        assert recorder.call_count == 1


class TestRunAndStreamRunRejectFunctionExtender:
    """run()/stream_run() no longer accept function_extender; it is session-level, set only via prepare()."""

    @pytest.mark.parametrize("name", ["run", "stream_run"])
    def test_function_extender_kwarg_raises_type_error(self, name: str) -> None:
        recorder = _CalculateHookRecordingExtender()

        session = mloda.prepare(
            [Feature(f"{_PFEXT_MARKER}_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=_pfext_enabled,
        )

        with pytest.raises(TypeError, match="unexpected keyword argument 'function_extender'"):
            getattr(session, name)(**{"function_extender": {recorder}})


class PrepareRunMutatingOptionsFG(FeatureGroup):
    """Writes feature.options in calculate_feature when the api data asks for it."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="api_id", index=Index(("api_id",))),
            Feature(name="api_value", index=Index(("api_id",))),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        trigger = data["api_value"].tolist()[0]
        for feature in features.features:
            if trigger == "set":
                feature.options.add_to_context("late_ctx_key", 1)
            elif trigger == "group":
                feature.options.group["late_group_key"] = 1
            elif trigger == "nested_list":
                feature.options.get("nested_list").append(2)
            elif trigger == "nested_dict":
                feature.options.get("nested_dict")["late"] = 2
            elif trigger == "nested_set":
                feature.options.get("nested_set").add(2)
        data["PrepareRunMutatingOptionsFG"] = data["api_id"]
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


_mutating_enabled = PluginCollector.enabled_feature_groups({ApiDataFG, PrepareRunMutatingOptionsFG})


class TestOptionWriteInCalculateFeatureIsRefused:
    """A plugin writing feature.options in calculate_feature gets a FrozenPlanError naming the key."""

    @staticmethod
    def _data(trigger: str) -> dict[str, Any]:
        return {"PrepareExample": {"api_id": [1, 2], "api_value": [trigger, trigger]}}

    @pytest.mark.timeout(30)
    @pytest.mark.parametrize(
        "modes",
        [{ParallelizationMode.SYNC}, {ParallelizationMode.THREADING}, {ParallelizationMode.MULTIPROCESSING}],
        ids=["sync", "threading", "multiprocessing"],
    )
    @pytest.mark.parametrize(
        "trigger,key",
        [
            ("set", "late_ctx_key"),
            ("group", "late_group_key"),
            ("nested_list", "nested_list"),
            ("nested_dict", "nested_dict"),
            ("nested_set", "nested_set"),
        ],
    )
    def test_write_raises_then_session_runs_cleanly(
        self, modes: set[ParallelizationMode], trigger: str, key: str, flight_server: Any
    ) -> None:
        from mloda.provider import FrozenPlanError

        nested = Options(context={"nested_list": [1], "nested_dict": {"a": 1}, "nested_set": {1}})
        features: list[Feature | str] = [Feature(name="PrepareRunMutatingOptionsFG", options=nested)]
        session = mloda.prepare(
            features,
            compute_frameworks=[PandasDataFrame],
            api_data=self._data("ok"),
            plugin_collector=_mutating_enabled,
            parallelization_modes=modes,
        )

        run_kwargs: dict[str, Any] = {"parallelization_modes": modes}
        if ParallelizationMode.MULTIPROCESSING in modes:
            run_kwargs["flight_server"] = flight_server

        with pytest.raises(Exception) as raised:
            session.run(api_data=self._data(trigger), **run_kwargs)

        message = str(raised.value)
        chain: list[BaseException] = []
        err: BaseException | None = raised.value
        while err is not None and err not in chain:
            chain.append(err)
            err = err.__cause__ or err.__context__
        if ParallelizationMode.MULTIPROCESSING in modes:
            assert any(isinstance(e, FrozenPlanError) for e in chain) or "FrozenPlanError" in message
        else:
            assert any(isinstance(e, FrozenPlanError) for e in chain)
        for fragment in (key, "before prepare", "run(api_data=", "run(artifacts="):
            assert fragment in message

        result = session.run(api_data=self._data("ok"), **run_kwargs)
        assert result[0]["PrepareRunMutatingOptionsFG"].tolist() == [1, 2]


def _plan_snapshot(session: Any) -> list[tuple[Any, ...]]:
    """Per planned Feature: name, hash, group and context options (copied) and its identity."""
    return [
        (str(f.name), hash(f), dict(f.options.group), dict(f.options.context), id(f))
        for step in session.engine.execution_planner
        for f in getattr(getattr(step, "features", None), "features", ())
    ]


def _plan_features(session: Any) -> list[Feature]:
    return [
        f for step in session.engine.execution_planner for f in getattr(getattr(step, "features", None), "features", ())
    ]


def _api_value_filter() -> GlobalFilter:
    """A GlobalFilter that matches: api_value equals "a"."""
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("api_value"), FilterType.EQUAL, {"value": "a"})
    return global_filter


_CACHED_ID = Feature(name="api_id", index=Index(("api_id",)))
_CACHED_VALUE = Feature(name="api_value", index=Index(("api_id",)))


class PrepareRunCachedInputsFG(FeatureGroup):
    """input_features returns class-level cached Feature objects and one nested in an option value."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        nested = options.get("nested_source")
        return {_CACHED_ID, nested if nested is not None else _CACHED_VALUE}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["PrepareRunCachedInputsFG"] = data["api_id"]
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


_cached_enabled = PluginCollector.enabled_feature_groups({ApiDataFG, PrepareRunCachedInputsFG})
_API = {"PrepareExample": {"api_id": [1, 2], "api_value": ["a", "b"]}}


def _writable_reachable(root: Any) -> list[str]:
    """Bounded walk over mloda objects and containers from root; names every one still writable."""
    import enum
    import inspect
    from mloda.core.abstract_plugins.components.plan_freeze import ReadOnlyDict, ReadOnlyList, ReadOnlySet
    from mloda.core.abstract_plugins.components.read_only_dict import _ReadOnlyDict

    read_only = (ReadOnlyDict, ReadOnlyList, ReadOnlySet, _ReadOnlyDict)  # _ReadOnlyDict: Options' own

    found: list[str] = []
    seen: set[int] = set()

    def walk_option_value(value: Any) -> None:
        """Only exact containers are walked; Feature objects, subclasses and other objects are leaves."""
        if id(value) in seen:
            return
        seen.add(id(value))
        kind = type(value)
        if kind in (list, dict, set):
            found.append(f"writable {kind.__name__} in an option value")
        if kind in (list, tuple, set, frozenset, ReadOnlyList, ReadOnlySet):
            for item in list(value):
                walk_option_value(item)
        elif kind in (dict, ReadOnlyDict):
            for key, item in dict.items(value):
                walk_option_value(key)
                walk_option_value(item)

    stack: list[Any] = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or obj is None or isinstance(obj, (str, bytes, int, float, bool, enum.Enum)):
            continue
        seen.add(id(obj))
        if inspect.isclass(obj) or inspect.ismodule(obj) or callable(obj):
            continue
        if isinstance(obj, (FeatureGroup, ComputeFramework)):
            continue
        if isinstance(obj, (list, dict, set, bytearray, deque)) and not isinstance(obj, read_only):
            found.append(f"writable {type(obj).__name__}")
        if isinstance(obj, dict):
            for key, value in dict.items(obj):
                stack.extend((key, value))
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(list(obj))
        elif type(obj).__module__.startswith("mloda") and not isinstance(obj, read_only):
            attrs = getattr(obj, "__dict__", {})
            if attrs:
                name = next(iter(attrs))
                try:
                    setattr(obj, name, attrs[name])
                    found.append(f"writable {type(obj).__name__}.{name}")
                except (TypeError, AttributeError):
                    pass
            if isinstance(obj, Options):
                for mapping in (obj.group, obj.context):
                    for value in dict.values(mapping):
                        walk_option_value(value)
            else:
                stack.extend(list(attrs.values()))
    return found


class TestPreparedPlanIsFrozen:
    """After prepare, every FeatureGroupStep's FeatureSet, Features and Options raise on write."""

    def test_feature_set_features_and_options_reject_writes(self) -> None:
        from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
        from mloda.core.core.step.feature_group_step import FeatureGroupStep

        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature", options={"k": 1})],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=_enabled,
        )

        assert session.engine is not None
        steps = [s for s in session.engine.execution_planner if isinstance(s, FeatureGroupStep)]
        assert steps
        for step in steps:
            with pytest.raises(FrozenPlanError):
                step.features.prepared = False
            with pytest.raises(FrozenPlanError):
                step.features.features.add(Feature(name="late"))
            for feature in step.features.features:
                with pytest.raises(FrozenPlanError):
                    feature.domain = None
                with pytest.raises(FrozenPlanError):
                    feature.options.add_to_context("late", 1)
                with pytest.raises(FrozenPlanError):
                    feature.options.group["late"] = 1

    def test_plan_global_filter_and_its_filters_reject_writes(self) -> None:
        from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
        from mloda.core.core.step.feature_group_step import FeatureGroupStep

        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature")],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=_enabled,
            global_filter=_api_value_filter(),
        )

        plan_filter = session.global_filter
        assert plan_filter is not None
        assert plan_filter.collection
        assert plan_filter.matched_filter_uuids
        with pytest.raises(FrozenPlanError):
            plan_filter.add_filter(Feature("api_id"), FilterType.EQUAL, {"value": 1})
        with pytest.raises(FrozenPlanError):
            plan_filter.matched_filter_uuids.add(uuid4())
        with pytest.raises(FrozenPlanError):
            plan_filter.collection.clear()
        with pytest.raises(FrozenPlanError):
            plan_filter.filters = set()
        for single in plan_filter.filters:
            with pytest.raises(FrozenPlanError):
                single.filter_type = "late"
            with pytest.raises(FrozenPlanError):
                single.filter_feature.domain = None
        assert session.engine is not None
        step_filters = [
            f
            for step in session.engine.execution_planner
            if isinstance(step, FeatureGroupStep)
            for f in (step.features.filters or ())
        ]
        assert step_filters
        for single in step_filters:
            with pytest.raises(FrozenPlanError):
                single.filter_type = "late"
            with pytest.raises(FrozenPlanError):
                single.filter_feature.domain = None

    def test_execution_plan_object_rejects_writes(self) -> None:
        from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError

        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature")],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=_enabled,
        )

        assert session.engine is not None
        plan = session.engine.execution_planner
        with pytest.raises(FrozenPlanError):
            plan.global_filter = None
        with pytest.raises(FrozenPlanError):
            plan.execution_plan = []
        with pytest.raises((TypeError, AttributeError)):
            plan.execution_plan.append(plan.execution_plan[0])  # type: ignore[attr-defined]
        with pytest.raises((TypeError, AttributeError)):
            plan.execution_plan[0] = plan.execution_plan[0]  # type: ignore[index]
        plan.freeze()

    def test_joinstep_collection_is_frozen_but_still_readable(self) -> None:
        from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError

        session = mloda.prepare(
            [Feature(name="PrepareRunJoinedFeature")],
            compute_frameworks=[PandasDataFrame, PythonDictFramework],
            api_data=_API,
            plugin_collector=_joined_enabled,
        )

        assert session.engine is not None
        joins = session.engine.execution_planner.joinstep_collection
        assert joins.collection
        with pytest.raises(FrozenPlanError):
            joins.collection.clear()
        with pytest.raises(FrozenPlanError):
            joins.collection = {}
        assert joins.similar_dependent_joins_uuids(PandasDataFrame, PythonDictFramework)

    def test_nothing_reachable_from_a_joined_filtered_plan_is_writable(self) -> None:
        cyclic_group: list[Any] = [1]
        cyclic_group.append(cyclic_group)
        cyclic_context: list[Any] = [1]
        cyclic_context.append(cyclic_context)
        nested = Options(
            group={
                "n_list": [1, [2]],
                "n_dict": {"a": {"b": [3]}},
                "n_set": {1, 2},
                "n_tuple": ([1],),
                "n_cyc": cyclic_group,
            },
            context={
                "c_list": [1],
                "c_dict": {"a": [3]},
                "c_set": {1},
                "c_tuple": ({"k": [1]},),
                "c_cyc": cyclic_context,
            },
        )
        session = mloda.prepare(
            [Feature(name="PrepareRunJoinedFeature", options=nested)],
            compute_frameworks=[PandasDataFrame, PythonDictFramework],
            api_data=_API,
            plugin_collector=_joined_enabled,
            global_filter=_api_value_filter(),
        )

        assert session.engine is not None
        plan = session.engine.execution_planner
        assert any(isinstance(step, JoinStep) for step in plan.execution_plan)
        assert session.global_filter is not None and session.global_filter.collection
        assert sorted(set(_writable_reachable(plan))) == []

    def test_the_walk_flags_a_writable_nested_list_and_skips_leaf_objects(self) -> None:
        from mloda.core.abstract_plugins.components.credential import RegisteredCredential

        leaves = Options(
            group={"f": Feature("x", options={"a": [1]}), "rc": RegisteredCredential({"u": "v"}), "t": (1, "p")},
        )
        leaves.freeze()
        assert _writable_reachable(leaves) == []

        frozen = Options(group={"g": [1]}, context={"c": {"d": {1}}})
        frozen.freeze()
        assert _writable_reachable(frozen) == []
        dict.__setitem__(frozen.group, "w", [2])
        assert _writable_reachable(frozen) == ["writable list in an option value"]


class TestSecondPrepareLeavesFirstPlanUnchanged:
    """Intake copies, so later prepares and caller edits never write into an earlier plan."""

    def test_reused_user_features_with_copy_features_false(self) -> None:
        user_feature = Feature(name="PrepareRunApiFeature", options={"k": 1})
        kwargs: dict[str, Any] = {
            "compute_frameworks": [PandasDataFrame],
            "api_data": _API,
            "plugin_collector": _enabled,
            "copy_features": False,
        }
        first = mloda.prepare([user_feature], **kwargs)
        before = _plan_snapshot(first)

        user_feature.options.add_to_context("later", 2)
        second = mloda.prepare([user_feature], **kwargs)

        assert _plan_snapshot(first) == before
        assert not any(f is user_feature for f in _plan_features(first) + _plan_features(second))
        assert first.run(api_data=_API)[0]["PrepareRunApiFeature"].tolist() == ["1_a", "2_b"]

    def test_a_caller_append_to_its_nested_list_option_after_prepare_changes_nothing(self) -> None:
        nested = [1, 2]
        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature", options={"k": nested})],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=_enabled,
        )
        before = _plan_snapshot(session)

        nested.append(3)

        assert type(nested) is list
        assert _plan_snapshot(session) == before
        assert [f.options.group["k"] for f in _plan_features(session)][0] == [1, 2]
        assert session.run(api_data=_API)[0]["PrepareRunApiFeature"].tolist() == ["1_a", "2_b"]

    def test_cached_and_nested_input_features_are_not_shared_between_plans(self) -> None:
        nested = Feature(name="api_value", index=Index(("api_id",)))
        kwargs: dict[str, Any] = {
            "compute_frameworks": [PandasDataFrame],
            "api_data": _API,
            "plugin_collector": _cached_enabled,
        }
        first = mloda.prepare([Feature(name="PrepareRunCachedInputsFG", options={"nested_source": nested})], **kwargs)
        before = _plan_snapshot(first)
        hashes = (hash(_CACHED_ID), hash(nested))

        second = mloda.prepare([Feature(name="PrepareRunCachedInputsFG", options={"tag": 2})], **kwargs)

        assert _plan_snapshot(first) == before
        assert (hash(_CACHED_ID), hash(nested)) == hashes
        shared = {id(_CACHED_ID), id(_CACHED_VALUE), id(nested)}
        assert not shared & {id(f) for f in _plan_features(first) + _plan_features(second)}
        assert first.run(api_data=_API)[0]["PrepareRunCachedInputsFG"].tolist() == [1, 2]

    def test_reused_global_filter_gives_each_plan_its_own_match_state(self) -> None:
        caller_filter = _api_value_filter()
        kwargs: dict[str, Any] = {
            "compute_frameworks": [PandasDataFrame],
            "api_data": _API,
            "plugin_collector": _enabled,
            "global_filter": caller_filter,
        }
        first = mloda.prepare([Feature(name="PrepareRunApiFeature")], **kwargs)
        assert first.global_filter is not None
        matched = set(first.global_filter.matched_filter_uuids)
        keys = set(first.global_filter.collection)
        assert matched
        assert keys

        second = mloda.prepare([Feature(name="PrepareRunApiFeature")], **kwargs)

        assert not caller_filter.matched_filter_uuids
        assert not caller_filter.collection
        assert set(first.global_filter.matched_filter_uuids) == matched
        assert set(first.global_filter.collection) == keys
        assert second.global_filter is not None
        assert second.global_filter is not first.global_filter
        assert second.global_filter.matched_filter_uuids == matched
        assert set(second.global_filter.collection) == keys
        third = mloda.prepare(
            [Feature(name="PrepareRunApiFeature")], **{**kwargs, "global_filter": first.global_filter}
        )
        assert third.global_filter is not None
        assert third.global_filter.matched_filter_uuids == matched
        assert set(third.global_filter.collection) == keys
        for session in (first, second, third):
            assert session.run(api_data=_API)[0]["PrepareRunApiFeature"].tolist() == ["1_a"]

    def test_a_frozen_feature_from_a_first_plan_can_be_requested_again_with_its_consumer(self) -> None:
        kwargs: dict[str, Any] = {
            "compute_frameworks": [PandasDataFrame],
            "api_data": _API,
            "plugin_collector": _enabled,
        }
        first = mloda.prepare([Feature(name="api_value", index=Index(("api_id",)))], **kwargs)
        frozen = _plan_features(first)[0]

        second = mloda.prepare([frozen, Feature(name="PrepareRunApiFeature")], **kwargs)

        frames = [f for f in second.run(api_data=_API) if "PrepareRunApiFeature" in f.columns]
        assert len(frames) == 1
        assert frames[0]["PrepareRunApiFeature"].tolist() == ["1_a", "2_b"]

    def test_session_global_filter_is_an_independent_copy_with_the_same_uuids(self) -> None:
        caller_filter = _api_value_filter()
        session = mloda.prepare(
            [Feature(name="PrepareRunApiFeature")],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=_enabled,
            global_filter=caller_filter,
        )

        plan_filter = session.global_filter
        assert plan_filter is not None
        assert plan_filter is not caller_filter
        assert {f.uuid for f in plan_filter.filters} == {f.uuid for f in caller_filter.filters}
        (caller_single,) = caller_filter.filters
        (plan_single,) = plan_filter.filters
        assert plan_single.filter_feature is not caller_single.filter_feature
        before = dict(plan_single.filter_feature.options.context)

        caller_single.filter_feature.options.add_to_context("late", 1)

        assert dict(plan_single.filter_feature.options.context) == before
        assert session.run(api_data=_API)[0]["PrepareRunApiFeature"].tolist() == ["1_a"]


class _TaggedOptions(Options):
    """Options subclass carrying an extra attribute the plan must keep."""

    def __init__(self, *args: Any, tag: str = "unset", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tag = tag


class PrepareRunSubclassOptionsFG(FeatureGroup):
    """input_features returns a Feature whose Options is a subclass with an extra attribute."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name="api_id", options=_TaggedOptions({"s": 1}, tag="kept"), index=Index(("api_id",)))}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["PrepareRunSubclassOptionsFG"] = data["api_id"]
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class TestIntakeCopiesKeepOptionsSubclass:
    """The plan's copies of a Feature keep its Options subclass and the subclass attributes."""

    def test_provider_input_feature_keeps_options_subclass(self) -> None:
        session = mloda.prepare(
            [Feature(name="PrepareRunSubclassOptionsFG")],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=PluginCollector.enabled_feature_groups({ApiDataFG, PrepareRunSubclassOptionsFG}),
        )
        planned = [f for f in _plan_features(session) if str(f.name) == "api_id"]
        assert planned
        for feature in planned:
            assert type(feature.options) is _TaggedOptions
            assert feature.options.tag == "kept"

    def test_requested_feature_keeps_options_subclass_with_copy_features_false(self) -> None:
        requested = Feature(name="PrepareRunApiFeature", options=_TaggedOptions({"k": 1}, tag="kept"))
        session = mloda.prepare(
            [requested],
            compute_frameworks=[PandasDataFrame],
            api_data=_API,
            plugin_collector=_enabled,
            copy_features=False,
        )
        planned = [f for f in _plan_features(session) if str(f.name) == "PrepareRunApiFeature"]
        assert planned
        for feature in planned:
            assert feature is not requested
            assert type(feature.options) is _TaggedOptions
            assert feature.options.tag == "kept"


_RTP_LEVELS = ("low", "mid", "high")


class RtpLevelFG(DataCreatorFeatureGroup):
    """Root group whose runtime parameter 'rtp_level' is read through runtime_parameter."""

    PROPERTY_MAPPING = {
        "rtp_level": property_spec("A level.", runtime=True, strict=True, allowed_values=_RTP_LEVELS, default="low")
    }
    calls = 0

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rtp_level_col", "rtp_level_col_b"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.calls += 1
        return {str(f.name): [features.runtime_parameter("rtp_level", f)] for f in features.features}


class RtpTightFG(DataCreatorFeatureGroup):
    """Declares the same runtime key as RtpLevelFG with a narrower value space."""

    PROPERTY_MAPPING = {
        "rtp_level": property_spec("A level.", runtime=True, strict=True, allowed_values=("low", "mid"), default="low")
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rtp_tight_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"rtp_tight_col": [features.runtime_parameter("rtp_level")]}


_RTP_EDGE_KEYS = ("rtp_coll", "rtp_none_no", "rtp_none_ok", "rtp_zero", "rtp_scalar")


class RtpEdgeFG(DataCreatorFeatureGroup):
    """Runtime keys for collection, explicit-None and falsy run values."""

    PROPERTY_MAPPING = {
        "rtp_coll": property_spec("Coll.", runtime=True, strict=True, allowed_values=("a", "b"), default="a"),
        "rtp_none_no": property_spec("No None.", runtime=True, default="base"),
        "rtp_none_ok": property_spec("None ok.", runtime=True, default="base", allow_explicit_none=True),
        "rtp_zero": property_spec("Falsy.", runtime=True, default="base"),
        "rtp_scalar": property_spec("S.", runtime=True, default="a", scalar=True),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rtp_edge_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"rtp_edge_col": [{k: features.runtime_parameter(k) for k in _RTP_EDGE_KEYS}]}


def _edge_session(*names: str) -> Any:
    return mloda.prepare(
        list(names) or ["rtp_edge_col"],
        compute_frameworks=["PythonDictFramework"],
        plugin_collector=PluginCollector.enabled_feature_groups({RtpLevelFG, RtpTightFG, RtpEdgeFG}),
    )


@pytest.fixture(autouse=True)
def _reset_rtp_calls() -> None:
    RtpLevelFG.calls = 0


def _rtp_enabled() -> PluginCollector:
    return PluginCollector.enabled_feature_groups({RtpLevelFG, RtpTightFG})


def _rtp_session(*features: Feature | str, extender: Extender | None = None) -> Any:
    return mloda.prepare(
        list(features) or ["rtp_level_col"],
        compute_frameworks=["PythonDictFramework"],
        plugin_collector=_rtp_enabled(),
        function_extender={extender} if extender else None,
    )


class RtpDeclaringFG(RtpLevelFG):
    """RtpLevelFG whose declared_attributes follow the run's rtp_level."""

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        if features is None:
            return {}
        return {"level": str(features.runtime_parameter("rtp_level"))}


class TestDeclaredAttributesFollowRuntimeParameters:
    """A declared_attributes derived from a runtime parameter follows each run, never a stored copy."""

    def test_each_run_sees_its_own_level_and_a_plain_run_sees_the_baseline(self) -> None:
        extender = _MultiHookCapturingExtender()
        session = mloda.prepare(
            ["rtp_level_col"],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({RtpDeclaringFG}),
            function_extender={extender},
        )

        for parameters, expected in (
            ({"rtp_level": "high"}, "high"),
            (None, "low"),
            ({"rtp_level": "mid"}, "mid"),
            (None, "low"),
        ):
            extender.captured.clear()
            session.run(parameters=parameters)
            assert set(extender.captured) == set(_MultiHookCapturingExtender().wraps())
            for context in extender.captured.values():
                assert context.declared_attributes == {"level": expected}, context.hook


class GroupOnlyKeyFG(DataCreatorFeatureGroup):
    """Root group declaring the group-only key 'go_key'."""

    PROPERTY_MAPPING = {"go_key": property_spec("A group-only key.", context=False, group_only=True, default="d")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"go_key_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"go_key_col": [1]}


def _rtp_values(result: Any) -> dict[str, Any]:
    return {name: values[0] for frame in result for name, values in frame.items()}


def _rtp_feature(name: str, level: str) -> Feature:
    return Feature(name, options=Options(group={}, context={"rtp_level": level}))


class TestRuntimeParametersPerRun:
    """run(parameters=...) replaces a declared runtime option for that run only."""

    def test_default_is_used_without_parameters(self) -> None:
        assert _rtp_values(_rtp_session().run()) == {"rtp_level_col": "low"}

    def test_run_override_is_seen_by_the_step_and_the_next_run_sees_the_baseline(self) -> None:
        session = _rtp_session()

        assert _rtp_values(session.run(parameters={"rtp_level": "high"})) == {"rtp_level_col": "high"}
        assert _rtp_values(session.run()) == {"rtp_level_col": "low"}

    def test_stream_run_accepts_parameters(self) -> None:
        session = _rtp_session()

        assert _rtp_values(list(session.stream_run(parameters={"rtp_level": "mid"}))) == {"rtp_level_col": "mid"}

    def test_prepare_time_context_value_is_the_baseline(self) -> None:
        session = _rtp_session(_rtp_feature("rtp_level_col", "mid"))

        assert _rtp_values(session.run()) == {"rtp_level_col": "mid"}
        assert _rtp_values(session.run(parameters={"rtp_level": "high"})) == {"rtp_level_col": "high"}

    def test_per_feature_baseline_through_runtime_parameter(self) -> None:
        session = _rtp_session(_rtp_feature("rtp_level_col", "mid"), _rtp_feature("rtp_level_col_b", "high"))

        assert _rtp_values(session.run()) == {"rtp_level_col": "mid", "rtp_level_col_b": "high"}
        assert _rtp_values(session.run(parameters={"rtp_level": "low"})) == {
            "rtp_level_col": "low",
            "rtp_level_col_b": "low",
        }

    def test_one_value_applies_to_every_group_declaring_the_key(self) -> None:
        session = _rtp_session("rtp_level_col", "rtp_tight_col")

        assert _rtp_values(session.run(parameters={"rtp_level": "mid"})) == {
            "rtp_level_col": "mid",
            "rtp_tight_col": "mid",
        }

    def test_runs_with_different_values_keep_plan_identity_and_lock(self) -> None:
        session = _rtp_session()
        before = session.resolved_plan()
        lock_before, hash_before = _lock_text(before), plan_structure_hash(before)

        first = session.run(parameters={"rtp_level": "high"})
        second = session.run(parameters={"rtp_level": "mid"})

        after = session.resolved_plan()
        assert first.plan_id == second.plan_id == session.plan_id
        assert _lock_text(after) == lock_before
        assert plan_structure_hash(after) == hash_before
        assert "high" not in lock_before
        assert "high" not in _lock_text(after)
        (step,) = [s for s in session.resolved_plan() if s.step_kind == "compute"]
        assert step.feature_set_options is not None
        assert "rtp_level" not in step.feature_set_options.group
        baseline = _rtp_values(session.run())
        assert baseline == {"rtp_level_col": "low"}

    def test_a_list_run_value_is_checked_per_element_like_prepare(self) -> None:
        session = _edge_session()

        assert _rtp_values(session.run(parameters={"rtp_coll": ["a", "b"]}))["rtp_edge_col"]["rtp_coll"] == ["a", "b"]
        with pytest.raises(ValueError, match="rtp_coll"):
            session.run(parameters={"rtp_coll": ["a", "x"]})

    @pytest.mark.parametrize("container", [["a"], (), {}], ids=["list", "tuple", "dict"])
    def test_a_container_run_value_is_refused_for_a_scalar_key(self, container: Any) -> None:
        session = _edge_session()

        assert _rtp_values(session.run(parameters={"rtp_scalar": "a"}))["rtp_edge_col"]["rtp_scalar"] == "a"
        with pytest.raises(ValueError, match="rtp_scalar") as caught:
            session.run(parameters={"rtp_scalar": container})
        assert "scalar" in str(caught.value)
        assert f"got a {type(container).__name__}" in str(caught.value)

    def test_none_is_refused_unless_the_spec_allows_it(self) -> None:
        session = _edge_session()

        with pytest.raises(ValueError, match="rtp_none_no"):
            session.run(parameters={"rtp_none_no": None})
        seen = _rtp_values(session.run(parameters={"rtp_none_ok": None}))["rtp_edge_col"]
        assert seen["rtp_none_ok"] is None

    @pytest.mark.parametrize("falsy", [0, "", False], ids=["zero", "empty", "false"])
    def test_falsy_run_values_replace_a_non_falsy_baseline(self, falsy: Any) -> None:
        seen = _rtp_values(_edge_session().run(parameters={"rtp_zero": falsy}))["rtp_edge_col"]

        assert seen["rtp_zero"] == falsy
        assert type(seen["rtp_zero"]) is type(falsy)

    def test_a_key_declared_only_outside_the_plan_is_unknown(self) -> None:
        session = _edge_session("rtp_level_col")

        with pytest.raises(ValueError, match="rtp_coll"):
            session.run(parameters={"rtp_coll": "a"})


class TestRuntimeParametersAreValidatedBeforeTheRun:
    """A bad parameters mapping is refused at the call, before on_run_start and before any step."""

    @staticmethod
    def _call(session: Any, how: str, parameters: Any) -> None:
        if how == "run":
            session.run(parameters=parameters)
        else:
            session.stream_run(parameters=parameters)

    @pytest.mark.parametrize("how", ["run", "stream_run"])
    @pytest.mark.parametrize(
        ("parameters", "match", "also_names"),
        [
            ({"rtp_nope": "x"}, "rtp_nope", ("rtp_level",)),
            ({"rtp_level": "extreme"}, "rtp_level", ("RtpLevelFG",)),
            ({1: "x"}, ".", ()),
            (["rtp_level"], ".", ()),
        ],
        ids=["unknown-key", "strict-value", "non-str-key", "non-mapping"],
    )
    def test_refused_at_the_call_before_on_run_start_and_any_step(
        self, how: str, parameters: Any, match: str, also_names: tuple[str, ...]
    ) -> None:
        extender = _StartCountingExtender()
        session = _rtp_session(extender=extender)
        calls_before = RtpLevelFG.calls

        with pytest.raises((ValueError, TypeError), match=match) as caught:
            self._call(session, how, parameters)

        assert all(name in str(caught.value) for name in also_names)
        assert extender.starts == 0
        assert RtpLevelFG.calls == calls_before

    def test_a_value_must_pass_every_declaring_group(self) -> None:
        session = _rtp_session("rtp_level_col", "rtp_tight_col")

        with pytest.raises(ValueError, match="RtpTightFG"):
            session.run(parameters={"rtp_level": "high"})

    def test_a_refused_value_is_not_printed_raw_for_a_secret_shaped_key(self) -> None:
        class RtpSecretFG(DataCreatorFeatureGroup):
            PROPERTY_MAPPING = {
                "rtp_api_token": property_spec(
                    "Token.", runtime=True, strict=True, allowed_values=("ok",), default="ok"
                )
            }

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"rtp_secret_col"}

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PythonDictFramework}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return {"rtp_secret_col": [features.runtime_parameter("rtp_api_token")]}

        session = mloda.prepare(
            ["rtp_secret_col"],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({RtpSecretFG}),
        )
        raw = "rtp-raw-secret-value-1234"  # nosec B105

        with pytest.raises(ValueError, match="rtp_api_token") as caught:
            session.run(parameters={"rtp_api_token": raw})

        assert raw not in str(caught.value)

    def test_a_refused_credential_shaped_value_is_not_printed_under_a_plain_key(self) -> None:
        session = _rtp_session()

        with pytest.raises(ValueError, match="rtp_level") as caught:
            session.run(parameters={"rtp_level": "postgres://u:pw@h/db"})

        assert "pw" not in str(caught.value)
        assert "RtpLevelFG" in str(caught.value)

    def test_group_placement_of_a_runtime_key_is_refused_at_prepare(self) -> None:
        feature = Feature("rtp_level_col", options={"rtp_level": "mid"})

        with pytest.raises(ValueError, match="rtp_level"):
            _rtp_session(feature)

    def test_a_group_only_key_in_the_context_is_refused_at_prepare(self) -> None:
        feature = Feature("go_key_col", Options(context={"go_key": "x"}))

        with pytest.raises(ValueError, match=r"Option 'go_key' .*group-only") as caught:
            mloda.prepare(
                [feature],
                compute_frameworks=["PythonDictFramework"],
                plugin_collector=PluginCollector.enabled_feature_groups({GroupOnlyKeyFG}),
            )

        assert "go_key_col" in str(caught.value)
        assert "GroupOnlyKeyFG" in str(caught.value)

    def test_a_group_only_key_in_the_group_prepares_and_runs(self) -> None:
        feature = Feature("go_key_col", Options(group={"go_key": "x"}))

        results = mloda.run_all(
            [feature],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({GroupOnlyKeyFG}),
        )

        assert len(results) == 1

    def test_runtime_parameter_of_an_undeclared_key_raises(self) -> None:
        with pytest.raises(ValueError, match="rtp_level"):
            FeatureSet().runtime_parameter("rtp_level")

    def test_a_fresh_feature_set_declares_no_runtime_parameters(self) -> None:
        assert FeatureSet().runtime_parameters == ()


class RtpRecordFG(DataCreatorFeatureGroup):
    """Declares plain, secret-shaped and nested runtime parameters for run-record tests."""

    PROPERTY_MAPPING = {
        "rtp_plain": property_spec("Plain.", runtime=True, default="base"),
        "api_token": property_spec("Token.", runtime=True, default="base-token"),  # nosec B106
        "rtp_config": property_spec("Nested.", runtime=True, default={"password": "base-pw", "plain": 1}),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rtp_record_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"rtp_record_col": [1]}


def _record_session(extender: Extender, *, api: bool = False, rtp: bool = False) -> Any:
    groups: set[type[FeatureGroup]] = {ApiDataFG, PrepareRunApiFeature, RtpRecordFG}
    features: list[Feature | str] = []
    if api:
        features.append("PrepareRunApiFeature")
    if rtp:
        features.append("rtp_record_col")
    return mloda.prepare(
        features,
        compute_frameworks=[PandasDataFrame, PythonDictFramework, "PyArrowTable"],
        api_data=_API if api else None,
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        function_extender={extender},
    )


class TestRunSurface:
    """session.run_surface lists what run() accepts."""

    def test_api_data_columns_per_set_are_sorted(self) -> None:
        session = _record_session(_StartCountingExtender(), api=True)

        surface = session.run_surface
        assert isinstance(surface, RunSurface)
        assert surface.api_data == {"PrepareExample": ("api_id", "api_value")}

    def test_parameters_map_each_key_to_the_sorted_declaring_groups(self) -> None:
        session = _rtp_session("rtp_level_col", "rtp_tight_col")

        assert session.run_surface.parameters == {"rtp_level": ("RtpLevelFG", "RtpTightFG")}

    def test_a_plan_without_inputs_has_an_empty_surface(self) -> None:
        surface = _record_session(_StartCountingExtender()).run_surface

        assert (dict(surface.api_data), surface.artifacts, dict(surface.parameters), surface.credentials) == (
            {},
            frozenset(),
            {},
            (),
        )

    def test_parameters_accepted_by_the_surface_run(self) -> None:
        session = _rtp_session()

        assert _rtp_values(session.run(parameters={k: "mid" for k in session.run_surface.parameters})) == {
            "rtp_level_col": "mid"
        }

    def test_mappings_are_read_only_and_the_surface_is_frozen(self) -> None:
        surface = _record_session(_StartCountingExtender(), api=True, rtp=True).run_surface

        with pytest.raises(TypeError):
            surface.api_data["x"] = ("c",)
        with pytest.raises(TypeError):
            surface.parameters["x"] = ("G",)
        with pytest.raises(dataclasses.FrozenInstanceError):
            surface.credentials = ("x",)


class TestRunInputsOnRunStart:
    """on_run_start sees the names and masked values this run was given."""

    def test_api_data_names_come_from_the_run_argument(self) -> None:
        recorder = _StartCountingExtender()
        session = _record_session(recorder, api=True)

        session.run(api_data=_API)

        assert recorder.runs[-1].run_inputs.api_data == ("PrepareExample",)

    def test_api_data_names_fall_back_to_the_prepared_sets(self) -> None:
        recorder = _StartCountingExtender()
        session = _record_session(recorder, api=True)

        session.run()

        assert recorder.runs[-1].run_inputs.api_data == ("PrepareExample",)

    @pytest.mark.parametrize(
        ("field", "empty"),
        [("api_data", ()), ("parameters", {})],
        ids=["api-data", "parameters"],
    )
    def test_a_run_without_that_input_records_none(self, field: str, empty: Any) -> None:
        recorder = _StartCountingExtender()
        _record_session(recorder, rtp=True).run()

        assert getattr(recorder.runs[-1].run_inputs, field) == empty

    def test_secret_shaped_parameter_values_are_masked_in_the_stored_record(self) -> None:
        recorder = _StartCountingExtender()
        session = _record_session(recorder, rtp=True)
        raw = "rtp-raw-token-1234"  # nosec B105

        session.run(parameters={"api_token": raw, "rtp_plain": "mine", "rtp_config": {"password": raw, "plain": 2}})

        record = recorder.runs[-1].run_inputs
        assert record.parameters["api_token"] == "***"
        assert record.parameters["rtp_plain"] == "mine"
        assert record.parameters["rtp_config"]["password"] == "***"
        assert record.parameters["rtp_config"]["plain"] == 2
        with pytest.raises(TypeError):
            record.parameters["x"] = 1

    def test_credential_shaped_value_under_a_plain_key_is_masked_in_the_stored_record(self) -> None:
        recorder = _StartCountingExtender()
        session = _record_session(recorder, rtp=True)

        session.run(parameters={"rtp_plain": "postgres://u:pw@h/db"})

        assert "pw" not in str(recorder.runs[-1].run_inputs.parameters["rtp_plain"])

    def test_scalars_stay_raw_and_non_scalars_are_stored_as_text(self) -> None:
        recorder = _StartCountingExtender()
        session = _record_session(recorder, rtp=True)
        caller_list = ["x", "y"]

        session.run(parameters={"rtp_plain": caller_list})
        listed = recorder.runs[-1].run_inputs.parameters["rtp_plain"]
        caller_list.append("z")
        assert isinstance(listed, str)
        assert "z" not in listed

        session.run(parameters={"rtp_plain": 7})
        assert recorder.runs[-1].run_inputs.parameters["rtp_plain"] == 7
        session.run(parameters={"rtp_plain": "mine"})
        assert recorder.runs[-1].run_inputs.parameters["rtp_plain"] == "mine"

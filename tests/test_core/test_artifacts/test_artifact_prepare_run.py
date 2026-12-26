"""Tests for artifact semantics under the prepare/run split.

Validates that artifact save/load mode can be resolved at run-time,
enabling train-then-predict and cross-validation workflows in a
single prepare() session.
"""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, ClassVar

import pyarrow as pa
import pytest

from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.provider import BaseArtifact, FeatureGroup, FeatureSet, DataCreatorFeatureGroup, property_spec
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.user import Feature, FeatureName, Index, JoinSpec, Link, Options, mloda, PluginCollector
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


class PrepareRunArtifactFeature(DataCreatorFeatureGroup):
    """Artifact-capable feature group for prepare/run tests."""

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if features.artifact_to_save:
            features.save_artifact = "trained_model_v1"

        if features.artifact_to_load:
            loaded = cls.load_artifact(features)
            if loaded != "trained_model_v1":
                raise ValueError(f"Expected 'trained_model_v1', got '{loaded}'")

        return {cls.get_class_name(): [1, 2, 3]}


class VerifiableArtifactFeature(DataCreatorFeatureGroup):
    """Artifact feature group that embeds the loaded artifact hash into its output.

    In save mode: stores a versioned model string as the artifact.
    In load mode: loads the artifact, verifies its structure, and writes a SHA-256
    hash of it into every output row. This lets the caller assert from outside
    which exact artifact was used during calculate_feature.

    The artifact is stored as a string (not a dict) to avoid triggering the
    multi-artifact save path in FeatureGroupStep.save_artifact.
    """

    ARTIFACT_VALUE = "model|v1-alpha|weights=0.1,0.2,0.3"

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if features.artifact_to_save:
            features.save_artifact = cls.ARTIFACT_VALUE

        if features.artifact_to_load:
            loaded = cls.load_artifact(features)
            if not isinstance(loaded, str) or "|" not in loaded:
                raise ValueError(f"Artifact has unexpected structure: {loaded}")

            artifact_hash = hashlib.sha256(loaded.encode()).hexdigest()[:16]
            return {cls.get_class_name(): [artifact_hash, artifact_hash, artifact_hash]}

        return {cls.get_class_name(): ["no_artifact", "no_artifact", "no_artifact"]}


class RecordingArtifactFeature(PrepareRunArtifactFeature):
    """Records the FeatureSet.features of each calculate_feature call."""

    seen: list[Any] = []

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.seen.append(features.features)
        if features.artifact_to_save:
            features.save_artifact = "trained_model_v1"
        return {cls.get_class_name(): [1, 2, 3]}


class FrozenArtifactOptionFeature(DataCreatorFeatureGroup):
    """Loads its artifact from an option and checks that the value it sees is the frozen option value."""

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        from mloda.provider import FrozenPlanError

        assert features.artifact_to_load
        assert features.options is not None
        assert features.artifact_value is features.options[features.artifact_to_load]
        with pytest.raises(FrozenPlanError, match="before prepare"):
            features.artifact_value.append("late")
        return {cls.get_class_name(): [1, 2, 3]}


class VerifiableArtifactFeatureB(VerifiableArtifactFeature):
    """Second artifact group in the same request."""


class RuntimeParameterParallelFeature(DataCreatorFeatureGroup):
    """Reads its runtime parameter in calculate_feature."""

    PROPERTY_MAPPING = {"rtpar_level": property_spec("A level.", runtime=True, default="low")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [features.runtime_parameter("rtpar_level")] * 3}


_enabled_runtime_parameter = PluginCollector.enabled_feature_groups({RuntimeParameterParallelFeature})
_enabled = PluginCollector.enabled_feature_groups({PrepareRunArtifactFeature})
_enabled_verifiable = PluginCollector.enabled_feature_groups({VerifiableArtifactFeature})
_enabled_recording = PluginCollector.enabled_feature_groups({RecordingArtifactFeature})
_enabled_two = PluginCollector.enabled_feature_groups({PrepareRunArtifactFeature, VerifiableArtifactFeatureB})


class TestArtifactSaveWithPrepareRun:
    """Save flow using prepare() + run() produces artifacts."""

    def test_prepare_run_save(self) -> None:
        session = mloda.prepare(
            ["PrepareRunArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled,
        )
        result = session.run()

        assert len(result) == 1
        assert result.artifacts == {"PrepareRunArtifactFeature": "trained_model_v1"}


class TestArtifactSaveWithStreamRun:
    """stream_run exposes saved artifacts once the stream is exhausted or closed."""

    @pytest.mark.parametrize("exit_style", ["exhaust", "next_then_close"])
    def test_stream_artifacts(self, exit_style: str) -> None:
        session = mloda.prepare(["PrepareRunArtifactFeature"], [PyArrowTable], plugin_collector=_enabled)
        stream = session.stream_run()
        assert stream.artifacts == {}

        if exit_style == "exhaust":
            assert len(list(stream)) == 1
        else:
            next(stream)
            stream.close()

        assert stream.artifacts == {"PrepareRunArtifactFeature": "trained_model_v1"}

    def test_stream_load_with_runtime_artifact(self) -> None:
        session = mloda.prepare(["VerifiableArtifactFeature"], [PyArrowTable], plugin_collector=_enabled_verifiable)
        value = "model|stream|weights=3"
        stream = session.stream_run(artifacts={"VerifiableArtifactFeature": value})

        tables = list(stream)

        assert len(tables) == 1
        assert list(tables[0].to_pandas()["VerifiableArtifactFeature"]) == [_artifact_hash(value)] * 3
        assert stream.artifacts == {}


class TestArtifactLoadViaOptionsWithPrepareRun:
    """Load flow using prepare() with artifact options + run()."""

    def test_prepare_run_load_via_options(self) -> None:
        feat = Feature(
            name="PrepareRunArtifactFeature",
            options={"PrepareRunArtifactFeature": "trained_model_v1"},
        )
        session = mloda.prepare(
            [feat],
            [PyArrowTable],
            plugin_collector=_enabled,
        )
        result = session.run()

        assert len(result) == 1
        # Load mode produces no new artifacts
        assert result.artifacts == {}

    def test_an_artifact_value_given_through_options_is_the_frozen_option_value(self) -> None:
        feat = Feature(name="FrozenArtifactOptionFeature", options={"FrozenArtifactOptionFeature": ["w", 1]})
        session = mloda.prepare(
            [feat],
            [PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({FrozenArtifactOptionFeature}),
        )

        assert len(session.run()) == 1


class TestArtifactSaveThenLoadSameSession:
    """The core fix: prepare() once, run() to save, run(artifacts=...) to load."""

    def test_save_then_load_same_session(self) -> None:
        session = mloda.prepare(
            ["PrepareRunArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled,
        )

        # First run: save mode (default, no artifacts param)
        save_result = session.run()
        saved_artifacts = save_result.artifacts
        assert saved_artifacts == {"PrepareRunArtifactFeature": "trained_model_v1"}
        assert len(save_result) == 1

        # Second run: load mode (pass saved artifacts)
        load_result = session.run(artifacts=saved_artifacts)
        assert len(load_result) == 1


class TestMultipleSaveRunsIndependent:
    """Multiple save-mode runs produce independent artifacts each time."""

    def test_multiple_saves(self) -> None:
        session = mloda.prepare(
            ["PrepareRunArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled,
        )

        artifacts_first = session.run().artifacts
        artifacts_second = session.run().artifacts

        assert artifacts_first == {"PrepareRunArtifactFeature": "trained_model_v1"}
        assert artifacts_second == {"PrepareRunArtifactFeature": "trained_model_v1"}


class TestFullRoundTripSeparateSessions:
    """Save in one session, load in a separate session (existing pattern)."""

    def test_round_trip_separate_sessions(self) -> None:
        # Session 1: save
        save_session = mloda.prepare(
            ["PrepareRunArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled,
        )
        saved = save_session.run().artifacts
        assert "PrepareRunArtifactFeature" in saved

        # Session 2: load via options (existing pattern)
        feat = Feature(name="PrepareRunArtifactFeature", options=saved)
        load_session = mloda.prepare(
            [feat],
            [PyArrowTable],
            plugin_collector=_enabled,
        )
        load_result = load_session.run()
        assert len(load_result) == 1
        assert load_result.artifacts == {}


class TestAlternatingSaveLoadCrossValidation:
    """Alternating save/load in same session (cross-validation pattern)."""

    def test_alternating_save_load(self) -> None:
        session = mloda.prepare(
            ["PrepareRunArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled,
        )

        # Fold 1: save (train)
        saved = session.run().artifacts
        assert saved == {"PrepareRunArtifactFeature": "trained_model_v1"}

        # Fold 2: load (predict using trained model)
        load_result = session.run(artifacts=saved)
        assert len(load_result) == 1

        # Fold 3: save again (retrain)
        saved_again = session.run().artifacts
        assert saved_again == {"PrepareRunArtifactFeature": "trained_model_v1"}

        # Fold 4: load again (predict with retrained model)
        load_result_2 = session.run(artifacts=saved_again)
        assert len(load_result_2) == 1


def _artifact_hash(artifact_value: str) -> str:
    return hashlib.sha256(artifact_value.encode()).hexdigest()[:16]


class TestArtifactValueAccessibleInCalculateFeature:
    """Integration test: verify the artifact is genuinely loaded and usable
    inside calculate_feature by checking a hash derived from its content."""

    def test_save_produces_no_artifact_hash_in_output(self) -> None:
        """Save mode: output contains 'no_artifact' sentinel, not a hash."""
        session = mloda.prepare(
            ["VerifiableArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled_verifiable,
        )
        result = session.run()
        df = result[0].to_pandas()
        assert list(df["VerifiableArtifactFeature"]) == ["no_artifact"] * 3

        artifacts = result.artifacts
        assert artifacts["VerifiableArtifactFeature"] == VerifiableArtifactFeature.ARTIFACT_VALUE

    def test_load_embeds_correct_artifact_hash_in_output(self) -> None:
        """Load mode: output contains a hash derived from the artifact content,
        proving calculate_feature actually accessed the artifact."""
        session = mloda.prepare(
            ["VerifiableArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled_verifiable,
        )

        # Save
        saved = session.run().artifacts

        # Load: the hash in the output must match the artifact we saved
        result = session.run(artifacts=saved)
        df = result[0].to_pandas()
        expected_hash = _artifact_hash(VerifiableArtifactFeature.ARTIFACT_VALUE)
        assert list(df["VerifiableArtifactFeature"]) == [expected_hash] * 3

    def test_different_artifacts_produce_different_hashes(self) -> None:
        """Pass two different artifact values to consecutive run() calls.
        Each must produce output with a hash matching its own artifact,
        proving the runtime artifact is truly swapped between runs."""
        session = mloda.prepare(
            ["VerifiableArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled_verifiable,
        )

        artifact_a = {"VerifiableArtifactFeature": "model|v2-beta|weights=0.4,0.5"}
        artifact_b = {"VerifiableArtifactFeature": "model|v3-release|weights=0.9"}

        # Run with artifact A
        result_a = session.run(artifacts=artifact_a)
        df_a = result_a[0].to_pandas()
        expected_a = _artifact_hash("model|v2-beta|weights=0.4,0.5")
        assert list(df_a["VerifiableArtifactFeature"]) == [expected_a] * 3

        # Run with artifact B
        result_b = session.run(artifacts=artifact_b)
        df_b = result_b[0].to_pandas()
        expected_b = _artifact_hash("model|v3-release|weights=0.9")
        assert list(df_b["VerifiableArtifactFeature"]) == [expected_b] * 3

        # The two hashes must differ
        assert expected_a != expected_b

    def test_save_then_load_then_different_artifact(self) -> None:
        """Full flow: save -> load saved -> load a completely different artifact.
        Verifies the output changes to match whatever artifact was provided."""
        session = mloda.prepare(
            ["VerifiableArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled_verifiable,
        )

        # Step 1: save
        save_result = session.run()
        df_save = save_result[0].to_pandas()
        assert list(df_save["VerifiableArtifactFeature"]) == ["no_artifact"] * 3
        saved = save_result.artifacts

        # Step 2: load the saved artifact
        load_result = session.run(artifacts=saved)
        df_load = load_result[0].to_pandas()
        expected_saved = _artifact_hash(VerifiableArtifactFeature.ARTIFACT_VALUE)
        assert list(df_load["VerifiableArtifactFeature"]) == [expected_saved] * 3

        # Step 3: load a different artifact entirely
        other_artifact = {"VerifiableArtifactFeature": "model|custom-42|weights=99.0"}
        other_result = session.run(artifacts=other_artifact)
        df_other = other_result[0].to_pandas()
        expected_other = _artifact_hash("model|custom-42|weights=99.0")
        assert list(df_other["VerifiableArtifactFeature"]) == [expected_other] * 3

        # All three outputs must be distinct
        assert len({"no_artifact", expected_saved, expected_other}) == 3


_PlanState = tuple[list[tuple[Any, dict[str, Any]]], list[tuple[Any, ...]]]


def _plan_state(session: Any) -> _PlanState:
    """Plan Feature Options (identity plus context copy) and per-FeatureSet artifact state."""
    steps = [getattr(step, "features", None) for step in session.engine.execution_planner]
    options = [(f.options, dict(f.options.context)) for fs in steps for f in getattr(fs, "features", [])]
    artifacts = [
        (fs.artifact_to_load, fs.artifact_to_save, fs.artifact_value, fs.save_artifact)
        for fs in steps
        if isinstance(fs, FeatureSet)
    ]
    return options, artifacts


class TestArtifactRunsLeavePlanUntouched:
    """Save, load and save runs on one session, serial or threaded, never write into the plan."""

    @staticmethod
    def _assert_plan_untouched(session: Any, before: _PlanState) -> None:
        after = _plan_state(session)
        assert after[1] == before[1]
        assert len(after[0]) == len(before[0]) > 0
        for (options_before, context_before), (options_after, context_after) in zip(before[0], after[0]):
            assert options_after is options_before
            assert context_after == context_before
        for step in session.engine.execution_planner:
            assert "step_is_done" not in vars(step)
            assert "location" not in vars(step)

    def test_save_load_save_serial(self) -> None:
        session = mloda.prepare(["PrepareRunArtifactFeature"], [PyArrowTable], plugin_collector=_enabled)
        before = _plan_state(session)

        saved = session.run().artifacts
        assert len(session.run(artifacts=saved)) == 1
        assert session.run().artifacts == saved

        self._assert_plan_untouched(session, before)

    def test_save_load_save_concurrent(self) -> None:
        session = mloda.prepare(["PrepareRunArtifactFeature"], [PyArrowTable], plugin_collector=_enabled)
        saved = session.run().artifacts
        before = _plan_state(session)
        barrier = threading.Barrier(6, timeout=5)

        def worker(i: int) -> Any:
            barrier.wait()
            return session.run().artifacts if i % 2 else len(session.run(artifacts=saved))

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = [future.result(timeout=8) for future in [pool.submit(worker, i) for i in range(6)]]

        assert results == [1, saved, 1, saved, 1, saved]
        self._assert_plan_untouched(session, before)

    def test_calculate_feature_sees_the_plan_feature_objects(self) -> None:
        RecordingArtifactFeature.seen.clear()
        session = mloda.prepare(
            ["RecordingArtifactFeature"],
            [PyArrowTable],
            plugin_collector=_enabled_recording,
        )
        assert session.engine is not None
        plan_features = [
            f
            for step in session.engine.execution_planner
            for f in getattr(getattr(step, "features", None), "features", [])
        ]
        session.run()
        session.run(artifacts={"RecordingArtifactFeature": "x"})

        assert len(RecordingArtifactFeature.seen) == 2
        for run_features in RecordingArtifactFeature.seen:
            assert all(any(f is p for p in plan_features) for f in run_features)

    def test_concurrent_predict_runs_with_different_artifacts(self) -> None:
        session = mloda.prepare(["VerifiableArtifactFeature"], [PyArrowTable], plugin_collector=_enabled_verifiable)
        values = [f"model|v{i}|weights={i}" for i in range(6)]
        barrier = threading.Barrier(6, timeout=5)

        def worker(value: str) -> list[str]:
            barrier.wait()
            result = session.run(artifacts={"VerifiableArtifactFeature": value})
            return list(result[0].to_pandas()["VerifiableArtifactFeature"])

        with ThreadPoolExecutor(max_workers=6) as pool:
            outputs = [future.result(timeout=8) for future in [pool.submit(worker, v) for v in values]]

        for value, output in zip(values, outputs):
            assert output == [_artifact_hash(value)] * 3

    def test_train_run_concurrent_with_predict_runs(self) -> None:
        session = mloda.prepare(["VerifiableArtifactFeature"], [PyArrowTable], plugin_collector=_enabled_verifiable)
        values = [f"model|v{i}|weights={i}" for i in range(5)]
        barrier = threading.Barrier(6, timeout=5)

        def predict(value: str) -> list[str]:
            barrier.wait()
            result = session.run(artifacts={"VerifiableArtifactFeature": value})
            return list(result[0].to_pandas()["VerifiableArtifactFeature"])

        def train() -> tuple[list[str], dict[str, Any]]:
            barrier.wait()
            result = session.run()
            return list(result[0].to_pandas()["VerifiableArtifactFeature"]), result.artifacts

        with ThreadPoolExecutor(max_workers=6) as pool:
            train_future = pool.submit(train)
            predict_futures = [pool.submit(predict, v) for v in values]
            outputs = [f.result(timeout=8) for f in predict_futures]
            trained, trained_artifacts = train_future.result(timeout=8)

        for value, output in zip(values, outputs):
            assert output == [_artifact_hash(value)] * 3
        assert trained == ["no_artifact"] * 3
        assert trained_artifacts == {"VerifiableArtifactFeature": VerifiableArtifactFeature.ARTIFACT_VALUE}


class TestRuntimeArtifactSurface:
    """run(artifacts=...) keys are validated against session.artifact_inputs before any step runs."""

    def test_artifact_inputs_lists_the_artifact_capable_names(self) -> None:
        session = mloda.prepare(
            ["PrepareRunArtifactFeature", "VerifiableArtifactFeatureB"],
            [PyArrowTable],
            plugin_collector=_enabled_two,
        )
        assert session.artifact_inputs == frozenset({"PrepareRunArtifactFeature", "VerifiableArtifactFeatureB"})

    @staticmethod
    def _call(session: Any, how: str, artifacts: dict[str, Any]) -> None:
        if how == "run":
            session.run(artifacts=artifacts)
        else:
            session.stream_run(artifacts=artifacts)

    @pytest.mark.parametrize("how", ["run", "stream_run"])
    def test_unknown_key_raises_at_the_call_before_any_step(self, how: str) -> None:
        RecordingArtifactFeature.seen.clear()
        session = mloda.prepare(["RecordingArtifactFeature"], [PyArrowTable], plugin_collector=_enabled_recording)

        with pytest.raises(ValueError, match="not_an_input") as exc_info:
            self._call(session, how, {"not_an_input": "x"})

        assert "RecordingArtifactFeature" in str(exc_info.value)
        assert RecordingArtifactFeature.seen == []

    @pytest.mark.parametrize("how", ["run", "stream_run"])
    def test_group_conflict_raises_at_the_call_before_any_step(self, how: str) -> None:
        feat = Feature("PrepareRunArtifactFeature", options={"PrepareRunArtifactFeature": "trained_model_v1"})
        session = mloda.prepare([feat], [PyArrowTable], plugin_collector=_enabled)

        with pytest.raises(ValueError, match="already stored in Options.group"):
            self._call(session, how, {"PrepareRunArtifactFeature": "other"})

    @staticmethod
    def _columns(result: Any) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = {}
        for table in result:
            frame = table.to_pandas()
            for column in frame.columns:
                out[column] = list(frame[column])
        return out

    def test_options_loaded_group_keeps_loading_when_other_group_binds_runtime(self) -> None:
        loaded = Feature("PrepareRunArtifactFeature", options={"PrepareRunArtifactFeature": "trained_model_v1"})
        session = mloda.prepare([loaded, "VerifiableArtifactFeatureB"], [PyArrowTable], plugin_collector=_enabled_two)
        value = "model|runtime|weights=7"

        result = session.run(artifacts={"VerifiableArtifactFeatureB": value})

        columns = self._columns(result)
        assert columns["PrepareRunArtifactFeature"] == [1, 2, 3]
        assert columns["VerifiableArtifactFeatureB"] == [_artifact_hash(value)] * 3
        assert result.artifacts == {}

    def test_save_mode_group_still_saves_when_other_group_binds_runtime(self) -> None:
        session = mloda.prepare(
            ["PrepareRunArtifactFeature", "VerifiableArtifactFeatureB"], [PyArrowTable], plugin_collector=_enabled_two
        )
        value = "model|runtime|weights=7"

        result = session.run(artifacts={"VerifiableArtifactFeatureB": value})

        assert result.artifacts == {"PrepareRunArtifactFeature": "trained_model_v1"}
        assert self._columns(result)["VerifiableArtifactFeatureB"] == [_artifact_hash(value)] * 3

    def test_runtime_value_wins_over_context_artifact_at_prepare(self) -> None:
        feat = Feature(
            "VerifiableArtifactFeature",
            options=Options(group={}, context={"VerifiableArtifactFeature": "model|prepared|weights=1"}),
        )
        session = mloda.prepare([feat], [PyArrowTable], plugin_collector=_enabled_verifiable)
        value = "model|runtime|weights=2"

        result = session.run(artifacts={"VerifiableArtifactFeature": value})

        assert list(result[0].to_pandas()["VerifiableArtifactFeature"]) == [_artifact_hash(value)] * 3

    @pytest.mark.parametrize("mode", [ParallelizationMode.THREADING, ParallelizationMode.MULTIPROCESSING])
    def test_save_then_load_in_parallel_mode(self, mode: ParallelizationMode, flight_server: Any) -> None:
        session = mloda.prepare(["VerifiableArtifactFeature"], [PyArrowTable], plugin_collector=_enabled_verifiable)
        saved = session.run(parallelization_modes={mode}, flight_server=flight_server).artifacts
        assert saved == {"VerifiableArtifactFeature": VerifiableArtifactFeature.ARTIFACT_VALUE}

        result = session.run(parallelization_modes={mode}, flight_server=flight_server, artifacts=saved)

        expected = _artifact_hash(VerifiableArtifactFeature.ARTIFACT_VALUE)
        assert list(result[0].to_pandas()["VerifiableArtifactFeature"]) == [expected] * 3


@pytest.mark.parametrize("mode", [ParallelizationMode.THREADING, ParallelizationMode.MULTIPROCESSING])
def test_runtime_parameter_reaches_the_step_and_the_next_run_sees_the_baseline(
    mode: ParallelizationMode, flight_server: Any
) -> None:
    name = "RuntimeParameterParallelFeature"
    session = mloda.prepare([name], [PyArrowTable], plugin_collector=_enabled_runtime_parameter)

    result = session.run(parallelization_modes={mode}, flight_server=flight_server, parameters={"rtpar_level": "high"})
    baseline = session.run(parallelization_modes={mode}, flight_server=flight_server)

    assert list(result[0].to_pandas()[name]) == ["high"] * 3
    assert list(baseline[0].to_pandas()[name]) == ["low"] * 3


class _RunRecorder(Extender):
    """Keeps the RunContexts handed to on_run_start."""

    def __init__(self) -> None:
        self.runs: list[Any] = []

    def wraps(self) -> set[ExtenderHook]:
        return set()

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)

    def on_run_start(self, run: Any, plan: Any, steps: Any) -> None:
        self.runs.append(run)


class TestArtifactNamesOnTheRunSurfaceAndRecord:
    """The run surface and on_run_start record name the artifact inputs."""

    def test_surface_artifacts_equal_the_artifact_inputs(self) -> None:
        session = mloda.prepare(["PrepareRunArtifactFeature"], [PyArrowTable], plugin_collector=_enabled)

        assert session.run_surface.artifacts == session.artifact_inputs
        assert session.run_surface.artifacts == frozenset({"PrepareRunArtifactFeature"})

    def test_artifact_names_are_recorded_sorted(self) -> None:
        recorder = _RunRecorder()
        session = mloda.prepare(
            ["PrepareRunArtifactFeature"], [PyArrowTable], plugin_collector=_enabled, function_extender={recorder}
        )

        session.run(artifacts={"PrepareRunArtifactFeature": "trained_model_v1"})
        assert recorder.runs[-1].run_inputs.artifacts == ("PrepareRunArtifactFeature",)

        session.run()
        assert recorder.runs[-1].run_inputs.artifacts == ()


class SplitArtifactSourceA(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"split_art_a"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"split_art_a": [1, 2, 3]}


class SplitArtifactSourceB(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"split_art_b"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"split_art_b": [10, 20, 30]}


class SplitArtifactOther(DataCreatorFeatureGroup):
    """Only the other side of the link that names the key."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"split_art_other_key"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"split_art_other_key": [0, 1, 2]}


_SPLIT_ARTIFACT_INPUTS = {"split_art_p1": "split_art_a", "split_art_p2": "split_art_b"}


class SplitArtifactFeature(FeatureGroup):
    """Each call trains on its own source; the link key sorts before the member names."""

    calls: ClassVar[list[tuple[tuple[str, ...], str | None, str | None]]] = []

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"split_art_key", *_SPLIT_ARTIFACT_INPUTS}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("split_art_key",))]

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        source = _SPLIT_ARTIFACT_INPUTS.get(str(feature_name))
        return None if source is None else {Feature(source)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = tuple(sorted(str(name) for name in features.get_all_names()))
        cls.calls.append((names, features.artifact_to_save, features.artifact_to_load))
        model = "model of " + ("split_art_a" if "split_art_a" in data.column_names else "split_art_b")
        if features.artifact_to_save:
            features.save_artifact = model
        if features.artifact_to_load:
            loaded = cls.load_artifact(features)
            if loaded != model:
                raise ValueError(f"Expected '{model}', got '{loaded}'")
        for name in names:
            source = _SPLIT_ARTIFACT_INPUTS.get(name)
            values = pa.array(range(data.num_rows)) if source is None else data[source]
            data = data.append_column(name, values)
        return data


def _split_artifact_arguments() -> dict[str, Any]:
    link = Link.inner(
        JoinSpec(SplitArtifactFeature, "split_art_key"), JoinSpec(SplitArtifactOther, "split_art_other_key")
    )
    return {
        "compute_frameworks": [PyArrowTable],
        "links": {link},
        "plugin_collector": PluginCollector.enabled_feature_groups(
            {SplitArtifactSourceA, SplitArtifactSourceB, SplitArtifactOther, SplitArtifactFeature}
        ),
    }


@pytest.mark.parametrize("supplied_by", ["run_artifacts", "options"])
def test_two_calls_sharing_a_link_key_save_and_load_their_own_artifacts(
    supplied_by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SplitArtifactFeature, "calls", [])
    arguments = _split_artifact_arguments()
    session = mloda.prepare(list(_SPLIT_ARTIFACT_INPUTS), **arguments)

    saved = session.run().artifacts

    assert saved == {"split_art_p1": "model of split_art_a", "split_art_p2": "model of split_art_b"}
    SplitArtifactFeature.calls.clear()

    if supplied_by == "run_artifacts":
        session.run(artifacts=saved)
    else:
        features: list[Feature | str] = [Feature(name, Options(group=dict(saved))) for name in _SPLIT_ARTIFACT_INPUTS]
        mloda.run_all(features, **arguments)

    assert sorted(SplitArtifactFeature.calls, key=lambda call: call[0]) == [
        (("split_art_key", "split_art_p1"), None, "split_art_p1"),
        (("split_art_key", "split_art_p2"), None, "split_art_p2"),
    ]


def test_one_call_of_a_split_group_loads_its_own_artifact_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SplitArtifactFeature, "calls", [])
    arguments = _split_artifact_arguments()
    saved = mloda.prepare(list(_SPLIT_ARTIFACT_INPUTS), **arguments).run().artifacts
    SplitArtifactFeature.calls.clear()

    # The call itself raises on the model of another source.
    mloda.run_all([Feature("split_art_p2", Options(group=dict(saved)))], **arguments)

    [(_, to_save, to_load)] = SplitArtifactFeature.calls
    assert (to_save, to_load) == (None, "split_art_p2")

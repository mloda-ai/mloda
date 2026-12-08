"""Tests for FeatureGroupStep.tfs_ids ambiguity detection.

Guards prepare_execute_step (ComputeFrameworkExecutor) and _cfw_to_occupy
(ExecutionOrchestrator): if two tfs_ids resolve to two DIFFERENT registered
compute frameworks, resolution must raise instead of picking one via set order.
It also covers the frames a step occupies (_cfw_to_occupy and _can_run_step).
"""

from __future__ import annotations

from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.core.cfw_manager import CfwManager
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.runtime.compute_framework_executor import ComputeFrameworkExecutor
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.core.runtime.worker_manager import WorkerManager
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

CLASS_NAME = "TestCFW"


def _register_two_distinct_cfws(cfw_register: CfwManager, tfs_id_a: UUID, tfs_id_b: UUID) -> tuple[UUID, UUID]:
    """Register two cfws under CLASS_NAME, each rooted on a different tfs_id."""
    cfw_uuid_a, cfw_uuid_b = uuid4(), uuid4()
    cfw_register.add_cfw_to_compute_frameworks(cfw_uuid_a, CLASS_NAME, {tfs_id_a})
    cfw_register.add_cfw_to_compute_frameworks(cfw_uuid_b, CLASS_NAME, {tfs_id_b})
    return cfw_uuid_a, cfw_uuid_b


def _register_one_shared_cfw(cfw_register: CfwManager, tfs_id_a: UUID, tfs_id_b: UUID) -> UUID:
    """Register a single cfw rooted on both tfs_ids (non-ambiguous)."""
    cfw_uuid = uuid4()
    cfw_register.add_cfw_to_compute_frameworks(cfw_uuid, CLASS_NAME, {tfs_id_a, tfs_id_b})
    return cfw_uuid


def _feature_group_step(tfs_ids: set[UUID]) -> Mock:
    step = Mock(spec=FeatureGroupStep)
    step.own_frame = False
    step.tfs_ids = tfs_ids
    step.join_tokens = frozenset()
    step.compute_framework = Mock()
    step.compute_framework.get_class_name.return_value = CLASS_NAME
    step.get_parallelization_mode.return_value = set()
    # A real FeatureGroupStep always has .features set; resolve_cfw_uuid_by_tfs_ids's callers
    # read .features.any_uuid unconditionally as an argument. Tests that care about its value
    # override it themselves below.
    step.features = Mock()
    step.features.any_uuid = uuid4()
    return step


class TestPrepareExecuteStepTfsIdsAmbiguity:
    """ComputeFrameworkExecutor.prepare_execute_step, FeatureGroupStep branch."""

    def test_raises_when_two_tfs_ids_resolve_to_different_cfws(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        worker_manager = Mock(spec=WorkerManager)
        executor = ComputeFrameworkExecutor(cfw_register, worker_manager)

        tfs_id_a, tfs_id_b = uuid4(), uuid4()
        _register_two_distinct_cfws(cfw_register, tfs_id_a, tfs_id_b)

        step = _feature_group_step({tfs_id_a, tfs_id_b})

        with pytest.raises(ValueError, match="(?i)ambiguous"):
            executor.prepare_execute_step(step, ParallelizationMode.SYNC)

    def test_returns_cfw_uuid_when_all_tfs_ids_resolve_to_same_cfw(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        worker_manager = Mock(spec=WorkerManager)
        executor = ComputeFrameworkExecutor(cfw_register, worker_manager)

        tfs_id_a, tfs_id_b = uuid4(), uuid4()
        cfw_uuid = _register_one_shared_cfw(cfw_register, tfs_id_a, tfs_id_b)

        step = _feature_group_step({tfs_id_a, tfs_id_b})

        result = executor.prepare_execute_step(step, ParallelizationMode.SYNC)

        assert result == cfw_uuid

    def test_returns_cfw_uuid_when_only_one_tfs_id_resolves(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        worker_manager = Mock(spec=WorkerManager)
        executor = ComputeFrameworkExecutor(cfw_register, worker_manager)

        tfs_id_resolved, tfs_id_unresolved = uuid4(), uuid4()
        cfw_uuid = uuid4()
        cfw_register.add_cfw_to_compute_frameworks(cfw_uuid, CLASS_NAME, {tfs_id_resolved})

        step = _feature_group_step({tfs_id_resolved, tfs_id_unresolved})

        result = executor.prepare_execute_step(step, ParallelizationMode.SYNC)

        assert result == cfw_uuid

    def test_falls_through_to_any_uuid_when_no_tfs_id_resolves(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        worker_manager = Mock(spec=WorkerManager)
        executor = ComputeFrameworkExecutor(cfw_register, worker_manager)

        any_uuid = uuid4()
        cfw_uuid = uuid4()
        cfw_register.add_cfw_to_compute_frameworks(cfw_uuid, CLASS_NAME, {any_uuid})

        step = _feature_group_step({uuid4(), uuid4()})
        step.features = Mock()
        step.features.any_uuid = any_uuid
        step.children_if_root = set()

        result = executor.prepare_execute_step(step, ParallelizationMode.SYNC)

        assert result == cfw_uuid


class TestCfwToOccupyTfsIdsAmbiguity:
    """ExecutionOrchestrator._cfw_to_occupy."""

    def _orchestrator(self, cfw_register: CfwManager) -> ExecutionOrchestrator:
        orchestrator = ExecutionOrchestrator(Mock(spec=ExecutionPlan))
        orchestrator.cfw_register = cfw_register
        return orchestrator

    def test_raises_when_two_tfs_ids_resolve_to_different_cfws(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        orchestrator = self._orchestrator(cfw_register)

        tfs_id_a, tfs_id_b = uuid4(), uuid4()
        _register_two_distinct_cfws(cfw_register, tfs_id_a, tfs_id_b)

        step = _feature_group_step({tfs_id_a, tfs_id_b})

        with pytest.raises(ValueError, match="(?i)ambiguous"):
            orchestrator._cfw_to_occupy(step)

    def test_returns_cfw_uuid_when_all_tfs_ids_resolve_to_same_cfw(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        orchestrator = self._orchestrator(cfw_register)

        tfs_id_a, tfs_id_b = uuid4(), uuid4()
        cfw_uuid = _register_one_shared_cfw(cfw_register, tfs_id_a, tfs_id_b)

        step = _feature_group_step({tfs_id_a, tfs_id_b})

        result = orchestrator._cfw_to_occupy(step)

        assert result == {cfw_uuid}

    def test_returns_cfw_uuid_when_only_one_tfs_id_resolves(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        orchestrator = self._orchestrator(cfw_register)

        tfs_id_resolved, tfs_id_unresolved = uuid4(), uuid4()
        cfw_uuid = uuid4()
        cfw_register.add_cfw_to_compute_frameworks(cfw_uuid, CLASS_NAME, {tfs_id_resolved})

        step = _feature_group_step({tfs_id_resolved, tfs_id_unresolved})

        result = orchestrator._cfw_to_occupy(step)

        assert result == {cfw_uuid}

    def test_falls_through_to_any_uuid_when_no_tfs_id_resolves(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        orchestrator = self._orchestrator(cfw_register)

        any_uuid = uuid4()
        cfw_uuid = uuid4()
        cfw_register.add_cfw_to_compute_frameworks(cfw_uuid, CLASS_NAME, {any_uuid})

        step = _feature_group_step({uuid4(), uuid4()})
        step.features = Mock()
        step.features.any_uuid = any_uuid

        result = orchestrator._cfw_to_occupy(step)

        assert result == {cfw_uuid}

    def test_worker_run_step_occupies_its_frame(self) -> None:
        cfw_register = CfwManager({ParallelizationMode.MULTIPROCESSING})
        orchestrator = self._orchestrator(cfw_register)
        orchestrator._register_modes = {ParallelizationMode.MULTIPROCESSING}

        tfs_id = uuid4()
        cfw_uuid = uuid4()
        cfw_register.add_cfw_to_compute_frameworks(cfw_uuid, CLASS_NAME, {tfs_id})

        step = _feature_group_step({tfs_id})
        step.get_parallelization_mode.return_value = {ParallelizationMode.MULTIPROCESSING}

        assert orchestrator._cfw_to_occupy(step) == {cfw_uuid}

    def test_returns_empty_set_when_nothing_resolves(self) -> None:
        orchestrator = self._orchestrator(CfwManager({ParallelizationMode.SYNC}))
        step = _feature_group_step({uuid4()})
        step.features.any_uuid = uuid4()

        assert orchestrator._cfw_to_occupy(step) == set()

    def test_returns_empty_set_for_no_step(self) -> None:
        orchestrator = self._orchestrator(CfwManager({ParallelizationMode.SYNC}))

        assert orchestrator._cfw_to_occupy(None) == set()


def _join_step(destination_uuid: UUID, token: UUID) -> JoinStep:
    return JoinStep(
        link=Mock(),
        destination_framework=PandasDataFrame,
        source_framework=PandasDataFrame,
        required_uuids=set(),
        destination_framework_uuids={destination_uuid},
        source_framework_uuids=set(),
        token=token,
    )


class TestJoinStepFrameHold:
    """A JoinStep holds its destination and source frames like a feature group step does."""

    def _setup(self) -> tuple[ExecutionOrchestrator, JoinStep, UUID, UUID, UUID, UUID]:
        cfw_register = CfwManager({ParallelizationMode.SYNC})
        orchestrator = ExecutionOrchestrator(Mock(spec=ExecutionPlan))
        orchestrator.cfw_register = cfw_register
        dest_id, token, dest_cfw, source_cfw = uuid4(), uuid4(), uuid4(), uuid4()
        cfw_register.add_cfw_to_compute_frameworks(dest_cfw, "PandasDataFrame", {dest_id})
        cfw_register.add_cfw_to_compute_frameworks(source_cfw, "PandasDataFrame", {token})
        return orchestrator, _join_step(dest_id, token), dest_id, token, dest_cfw, source_cfw

    def _holder(self, tfs_id: UUID) -> Mock:
        step = _feature_group_step({tfs_id})
        step.compute_framework.get_class_name.return_value = "PandasDataFrame"
        return step

    def test_occupies_destination_and_source_frames(self) -> None:
        orchestrator, join, _, _, dest_cfw, source_cfw = self._setup()

        assert orchestrator._cfw_to_occupy(join) == {dest_cfw, source_cfw}

    def test_occupies_only_the_destination_when_the_source_token_resolves_to_no_frame(self) -> None:
        orchestrator, _, dest_id, _, dest_cfw, _ = self._setup()
        join = _join_step(dest_id, uuid4())

        assert orchestrator._cfw_to_occupy(join) == {dest_cfw}

    @pytest.mark.parametrize("held", ["destination", "source"])
    def test_is_refused_while_a_feature_group_step_holds_either_frame(self, held: str) -> None:
        orchestrator, join, dest_id, token, dest_cfw, source_cfw = self._setup()
        held_cfw = dest_cfw if held == "destination" else source_cfw
        holder = self._holder(dest_id if held == "destination" else token)
        holder_uuids, finished, running = {uuid4()}, set[UUID](), set[UUID]()

        assert orchestrator._can_run_step(set(), holder_uuids, finished, running, step=holder)
        assert not orchestrator._can_run_step(set(), join.get_uuids(), finished, running, step=join)
        assert orchestrator._occupied_cfws == {held_cfw: frozenset(holder_uuids)}

        orchestrator._mark_step_as_finished(holder_uuids, finished, running)

        assert orchestrator._can_run_step(set(), join.get_uuids(), finished, running, step=join)
        assert orchestrator._occupied_cfws == {
            dest_cfw: frozenset(join.get_uuids()),
            source_cfw: frozenset(join.get_uuids()),
        }

        orchestrator._mark_step_as_finished(join.get_uuids(), finished, running)

        assert not orchestrator._occupied_cfws

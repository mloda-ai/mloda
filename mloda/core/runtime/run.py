from __future__ import annotations

import os
import pickle  # nosec B403
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, Generator
from uuid import UUID
import logging

from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook, build_hook_extenders
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.run_outcome import RunOutcome
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.framework_transformer.cfw_transformer import ComputeFrameworkTransformer
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.run_context import RunContext
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.runtime.worker_manager import WorkerManager
from mloda.core.runtime.worker.multiprocessing_worker import standby_worker
from mloda.core.runtime.data_lifecycle_manager import DataLifecycleManager
from mloda.core.runtime.compute_framework_executor import ComputeFrameworkExecutor
from mloda.core.abstract_plugins.components.feature_set import ArtifactBinding
from mloda.core.core.cfw_manager import CfwManager, drop_proxy_connection, release_shared_manager, shared_manager
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode, runs_in_worker
from mloda.core.runtime.flight.flight_server import FlightServer
from mloda.core.runtime.flight.runner_flight_server import ParallelRunnerFlightServer, location_publish_timeout_seconds
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep, resolve_join_destination_cfw
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.components.error_utils import MlodaRunError, internal_invariant_error
from mloda.core.abstract_plugins.components.utils import contained_raise_reason
from mloda.core.abstract_plugins.feature_group import format_feature_group_class
from mloda.core.runtime.validate_multiprocessing_link import (
    raise_on_multiprocessing_connection_conflict,
    raise_on_unpicklable_child_bootstrap,
    raise_on_unpicklable_extender,
    raise_on_unpicklable_join_link,
    raise_on_unpicklable_step_credentials,
    raise_on_unpicklable_step_feature_group,
)


logger = logging.getLogger(__name__)


_MAX_RENDERED_ENTRIES = 10

_THREAD_STEP_WAIT = 0.1  # safety timeout: a missed wakeup costs at most this


def _capped_join(entries: Sequence[str], separator: str, limit: int = _MAX_RENDERED_ENTRIES) -> str:
    """Join at most ``limit`` entries and name how many were left out."""
    if len(entries) <= limit:
        return separator.join(entries)
    return f"{separator.join(entries[:limit])}{separator}... and {len(entries) - limit} more"


def _describe_step(step: Any) -> str:
    """Render a step for error messages without relying on its repr.

    Every branch falls back to the generic rendering: an error renderer may not raise.
    """
    if isinstance(step, FeatureGroupStep):
        feature_group = getattr(step, "feature_group", None)
        features = getattr(step, "features", None)
        if feature_group is not None and features is not None:
            names = ", ".join(str(name) for name in features.get_all_names())
            return f"FeatureGroupStep {format_feature_group_class(feature_group)} for features {names}"
    if isinstance(step, JoinStep):
        link = getattr(step, "link", None)
        destination_framework = getattr(step, "destination_framework", None)
        source_framework = getattr(step, "source_framework", None)
        if link is not None and destination_framework is not None and source_framework is not None:
            return (
                f"JoinStep {link} into {destination_framework.get_class_name()} "
                f"from {source_framework.get_class_name()}"
            )
    if isinstance(step, TransformFrameworkStep):
        from_framework = getattr(step, "from_framework", None)
        to_framework = getattr(step, "to_framework", None)
        if from_framework is not None and to_framework is not None:
            return f"TransformFrameworkStep {from_framework.get_class_name()} to {to_framework.get_class_name()}"
    return f"{type(step).__name__} {getattr(step, 'uuid', None)}"


def raise_on_missing_flight_server(
    execution_plan: Any, register_modes: set[ParallelizationMode], flight_server: Any | None
) -> None:
    """Refuse a worker-bound step when no flight server is given."""
    if flight_server is not None:
        return
    for step in execution_plan:
        if runs_in_worker(register_modes, step.get_parallelization_mode()):
            raise ValueError(
                f"ParallelizationMode.MULTIPROCESSING sends {_describe_step(step)} to a worker process, "
                "which needs a flight server, but no flight_server was given. "
                "Resolution: pass flight_server=ParallelRunnerFlightServer() "
                "(from mloda.core.runtime.flight.runner_flight_server) to the run call, "
                "or run without ParallelizationMode.MULTIPROCESSING."
            )


def planned_worker_count(execution_plan: Any, register_modes: set[ParallelizationMode]) -> int:
    """Under-counting only cold-spawns later workers; over-counting leaves an idle standby that join reaps."""
    count = 0
    chain_children: dict[Any, set[UUID]] = {}
    for step in execution_plan:
        if not runs_in_worker(register_modes, step.get_parallelization_mode()):
            continue
        if isinstance(step, TransformFrameworkStep):
            count += 1
        elif isinstance(step, FeatureGroupStep):
            if step.own_frame:
                count += 1
                continue
            if step.tfs_ids:
                continue
            seen = chain_children.setdefault(step.compute_framework, set())
            if step.features.any_uuid in seen:
                continue
            count += 1
            seen.update(step.children_if_root)
    return count


def planned_worker_modules(
    execution_plan: Any, register_modes: set[ParallelizationMode], *, feature_groups: bool = True
) -> tuple[str, ...]:
    """Modules a standby warms: framework and (if feature_groups) feature group classes, minus `__main__`."""
    classes: list[Any] = []
    for step in execution_plan:
        if not runs_in_worker(register_modes, step.get_parallelization_mode()):
            continue
        if isinstance(step, FeatureGroupStep):
            classes.append(step.compute_framework)
            for feature in step.features.features:
                classes.extend(feature.compute_frameworks or ())
            if feature_groups:
                classes.append(step.feature_group)
        elif isinstance(step, TransformFrameworkStep):
            classes.extend((step.from_framework, step.to_framework))
            if feature_groups:
                classes.extend((step.from_feature_group, step.to_feature_group))
        elif isinstance(step, JoinStep):
            classes.extend((step.source_framework, step.destination_framework))
            if feature_groups:
                classes.extend((step.link.left_feature_group, step.link.right_feature_group))
    return tuple(sorted({cls.__module__ for cls in classes if cls is not None} - {"__main__"}))


class ExecutionOrchestrator:
    """
    Orchestrates the execution of an mloda based on a given execution plan.

    This class manages compute frameworks (CFWs), data dependencies, and parallel execution
    using threads or multiprocessing. It handles the execution of feature group steps,
    transform framework steps, and join steps, while also managing data dropping and result collection.
    """

    _owner_pid: int | None = None
    outcome: RunOutcome = RunOutcome()  # Visible to Mock(spec=...); __init__ assigns each instance its own.

    def __init__(
        self,
        execution_planner: ExecutionPlan,
        flight_server: ParallelRunnerFlightServer | None = None,
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
        connections: dict[str, Any] | None = None,
        run_context: RunContext | None = None,
        output_framework: type[ComputeFramework] | None = None,
        output_connection: Any = None,
        data_access_collection: DataAccessCollection | None = None,
        transformer: ComputeFrameworkTransformer | None = None,
    ) -> None:
        """
        Initializes the ExecutionOrchestrator with an execution plan and optional flight server.

        Args:
            execution_planner: The execution plan that defines the steps to be executed.
            flight_server: An optional flight server for data transfer.
            run_context: The default run context used when __enter__ is called without one.
        """
        self.outcome = RunOutcome()
        self.execution_planner = execution_planner
        self._plan_steps: list[tuple[Any, set[UUID], set[UUID]]] = []
        self.data_access_collection = data_access_collection
        self.transformer = transformer

        self.cfw_register: CfwManager
        self.manager: Any = None
        self.function_extender: set[Extender] | None = None
        self.worker_extender_payload: bytes | None = None
        self._hook_extenders: dict[ExtenderHook, Extender] | None = None
        self._default_run_context: RunContext = run_context if run_context is not None else RunContext()
        self._graceful_shutdown_timeout: float = self._default_run_context.graceful_shutdown_timeout

        # multiprocessing - delegate to WorkerManager
        self.location: str | None = None
        self.worker_manager = WorkerManager()

        # Data lifecycle - delegate to DataLifecycleManager
        self.data_lifecycle_manager = DataLifecycleManager(
            column_ordering=column_ordering,
            request_feature_order=request_feature_order,
            output_framework=output_framework,
            output_connection=output_connection,
            transformer=transformer,
        )

        self._step_lock = threading.Lock()
        self._occupied_cfws: dict[UUID, frozenset[UUID]] = {}
        self._register_modes: set[ParallelizationMode] = set()

        self.flight_server = None
        if flight_server:
            self.flight_server = flight_server

        self.connections: dict[str, Any] = connections or {}

    def _is_step_done(self, step_uuids: set[UUID], finished_ids: set[UUID]) -> bool:
        """
        Checks if all steps identified by the given UUIDs have already been finished.
        """
        return step_uuids <= finished_ids

    def _drop_data_for_finished_cfws(self, finished_ids: set[UUID]) -> None:
        """
        Handles the dropping of intermediate data based on finished steps.
        """
        self.data_lifecycle_manager.drop_data_for_finished_cfws(
            finished_ids, self.executor.cfw_collection, self.location, self._drop_cfw_data_routed
        )

    def _drop_cfw_data_routed(self, cfw_uuid: UUID, cfw: ComputeFramework) -> None:
        """Drop a cfw's uploaded data, routed through its worker if still alive: `cfw_collection`
        here only ever holds the pre-dispatch snapshot, whose `object_ids` stays empty."""
        process, command_queue, _ = self.worker_manager.process_register.get(cfw_uuid, (None, None, None))
        if command_queue is None or process is None or not process.is_alive():
            # No worker left to ask (never dispatched, or it already exited after resolving its
            # own drop earlier): cfw_collection's entry is then either the live in-process instance
            # or a pre-dispatch snapshot whose object_ids are empty, so this is a harmless no-op.
            cfw.drop_last_data(self.location)
            return

        command_queue.put(set(cfw.children_if_root))

    def _init_run(self) -> tuple[set[UUID], set[UUID], set[UUID]]:
        """Validate state, construct the executor, and return fresh id-tracking sets."""
        if self.cfw_register is None:
            raise ValueError(
                "Internal error: compute framework manager not initialized. This is likely a bug in mloda."
            )

        self.executor = ComputeFrameworkExecutor(
            self.cfw_register,
            self.worker_manager,
            connections=self.connections,
            function_extender=self.function_extender,
            worker_extender_payload=self.worker_extender_payload,
            hook_extenders=self._hook_extenders,
            data_access_collection=self.data_access_collection,
            transformer=self.transformer,
        )
        self._register_modes = self.cfw_register.get_parallelization_modes()

        finished_ids: set[UUID] = set()
        to_finish_ids: set[UUID] = set()
        # Step uuids are fixed at prepare time, so a run reads them once.
        self._plan_steps = [
            (step, set(step.get_uuids()), set(step.get_wait_uuids())) for step in self.execution_planner
        ]
        for _, uuids, _ in self._plan_steps:
            to_finish_ids.update(uuids)
        currently_running_steps: set[UUID] = set()
        return finished_ids, to_finish_ids, currently_running_steps

    def _run_planner_pass(self, finished_ids: set[UUID], currently_running_steps: set[UUID]) -> bool:
        """Run one pass over the plan. Returns True if a step was executed or marked finished."""
        made_progress = False

        for step, uuids, wait_uuids in self._plan_steps:
            if isinstance(step, FeatureGroupStep) and self.data_lifecycle_manager.track_data_to_drop:
                self._drop_data_for_finished_cfws(finished_ids)

            if self._is_step_done(uuids, finished_ids):
                continue

            # check if step is currently running
            if self.currently_running_step(uuids, currently_running_steps):
                if self._process_step_result(step):
                    self._mark_step_as_finished(uuids, finished_ids, currently_running_steps)
                    made_progress = True
                continue

            if not self._can_run_step(wait_uuids, uuids, finished_ids, currently_running_steps, step, made_progress):
                continue
            self._execute_step(step)
            made_progress = True

        return made_progress

    def _raise_if_stalled(
        self, made_progress: bool, finished_ids: set[UUID], currently_running_steps: set[UUID]
    ) -> None:
        """Abort a pass that scheduled nothing, finished nothing and left nothing in flight."""
        # A dispatched step sits in currently_running_steps while its uuid is not yet in result_uuids_collection,
        # so a pass that only polls it is progress.
        if made_progress or currently_running_steps:
            return
        raise MlodaRunError(self._stalled_plan_message(finished_ids))

    def _stalled_plan_message(self, finished_ids: set[UUID]) -> str:
        """Name the root-cause steps, what they wait for, and which tokens no step produces."""
        producible: set[UUID] = set()
        unfinished: list[tuple[Any, set[UUID]]] = []
        for step in self.execution_planner:
            producible.update(step.get_uuids())
            if not self._is_step_done(step.get_uuids(), finished_ids):
                unfinished.append((step, step.get_wait_uuids() - finished_ids))

        never_produced: set[UUID] = set()
        for _, missing in unfinished:
            never_produced.update(missing - producible)

        # A step waiting only on producible tokens is blocked by another step, not a cause. A cycle
        # produces every token it waits for, so that filter can select nothing: then all are causes.
        root_causes = [entry for entry in unfinished if entry[1] & never_produced] or unfinished

        waiting = [
            f"{_describe_step(step)} waits for {_capped_join(sorted(str(uuid) for uuid in missing), ', ')}"
            for step, missing in root_causes
        ]
        tokens = _capped_join(sorted(str(uuid) for uuid in never_produced), ", ")
        return internal_invariant_error(
            "the execution plan stalled: no step can run and none is in flight.",
            f"Stalled steps: {_capped_join(waiting, '; ')}. "
            f"Required tokens no step of the plan produces: {tokens or 'none'}.",
            "A step producing a required token is missing from the plan, e.g. a dropped join step.",
        )

    def _finalize(self, cancelled: bool = False, unwinding: bool = False) -> None:
        in_other_process = self._in_other_process()
        try:
            if not in_other_process:
                if unwinding:
                    self._read_outcome_while_unwinding()
                else:
                    self.outcome = self.cfw_register.get_run_outcome()
        finally:
            self.join(abandon_threads=cancelled)
        if not in_other_process:
            self._drop_all_uploaded_flight_tables()

    def _read_outcome_while_unwinding(self) -> None:
        # The propagating error must win over a dead manager or a desynced connection.
        try:
            drop_proxy_connection(self.cfw_register)
            self.outcome = self.cfw_register.get_run_outcome()
        except Exception as e:
            logger.warning("Failed to read the run outcome during an unwinding finalize: %s", contained_raise_reason(e))

    def _in_other_process(self) -> bool:
        """True in a forked child: the run's flight tables and register belong to the parent."""
        return self._owner_pid is not None and self._owner_pid != os.getpid()

    def _drop_all_uploaded_flight_tables(self) -> None:
        """Final sweep of every cfw's flight table by run-scoped key, including worker-dispatched cfws."""
        if not self.location:
            return
        table_keys = {cfw.flight_table_key(uuid) for uuid, cfw in self.executor.cfw_collection.items()}
        table_keys.update(oid for cfw in self.executor.cfw_collection.values() for oid in cfw.get_object_ids())
        if not table_keys:
            return
        try:
            FlightServer.drop_tables(self.location, table_keys)
        except Exception as e:
            # Best-effort cleanup runs inside a finally: raising here would replace whatever
            # real exception is propagating (e.g. a dead flight server) with this one.
            logger.warning("Failed to drop uploaded flight tables during finalize: %s", contained_raise_reason(e))

    def _raise_reported_error(self) -> None:
        if not self.cfw_register.get_error():
            return
        # The register outlives the raise; on SYNC/THREADING a retained exception pins its
        # traceback frames and through them the plugin class (pickling drops __traceback__).
        original = self.cfw_register.take_error_exception()
        if isinstance(original, BaseException):
            logger.debug(self.cfw_register.get_error_exc_info())
            raise original
        logger.error(self.cfw_register.get_error_exc_info())
        raise MlodaRunError(self.cfw_register.get_error_msg())

    def _check_for_error(self) -> bool:
        """Return True if the run loop should stop (compute framework manager gone).

        Raises if a worker reported an error.
        """
        if self.cfw_register:
            self._raise_reported_error()
            # Drain queues first: a fast worker can exit before its queue is ever polled,
            # which would otherwise false-positive as orphaned below.
            self.worker_manager.poll_result_queues()
            dead = self.worker_manager.find_dead_workers()
            if dead:
                self._raise_reported_error()
                raise MlodaRunError(f"Worker process(es) died unexpectedly: {dead}")
            # A clean exit is invisible above, so check assignments too: a worker that is
            # gone will never answer, and waiting on it hangs the run instead of failing it.
            orphaned = self.worker_manager.find_orphaned_steps()
            if orphaned:
                self._raise_reported_error()
                detail = "; ".join(
                    f"cfw {cfw_uuid} exited with code {exitcode} owing step(s) {', '.join(str(step) for step in steps)}"
                    for cfw_uuid, exitcode, steps in orphaned
                )
                raise MlodaRunError(f"Worker process(es) exited with steps still assigned: {detail}")
            return False
        return True

    def _pause_between_passes(self, made_progress: bool, currently_running_steps: set[UUID]) -> None:
        """Yield between passes: a re-checking loop holds the GIL and starves step threads."""
        if ParallelizationMode.MULTIPROCESSING in self._register_modes:
            time.sleep(0.01)  # worker results arrive on queues, which set no signal
        elif currently_running_steps and not made_progress:
            self.worker_manager.thread_step_finished.wait(_THREAD_STEP_WAIT)

    def compute(self) -> None:
        """
        Executes the mloda pipeline based on the execution plan.

        This method iterates through the execution plan, checks dependencies,
        and executes steps using the appropriate parallelization mode.
        It also handles errors, result collection, and data dropping.
        """
        finished_ids, to_finish_ids, currently_running_steps = self._init_run()
        cancelled = False
        unwinding = False
        try:
            while to_finish_ids != finished_ids or len(finished_ids) == 0:
                self.worker_manager.thread_step_finished.clear()
                if self._check_for_error():
                    break

                made_progress = self._run_planner_pass(finished_ids, currently_running_steps)

                if len(to_finish_ids) == 0:
                    break

                self._raise_if_stalled(made_progress, finished_ids, currently_running_steps)

                self._pause_between_passes(made_progress, currently_running_steps)

            # A cfw's last dependent can finish in the same pass that visited its own
            # drop-check with a stale finished_ids (see _run_planner_pass), so nothing
            # guarantees another FeatureGroupStep is iterated afterwards to flush it.
            self._drop_data_for_finished_cfws(finished_ids)
        except BaseException as error:
            cancelled = not isinstance(error, Exception)
            unwinding = True
            raise
        finally:
            self._finalize(cancelled, unwinding)

    def compute_stream(self) -> Generator[tuple[UUID, Any], None, None]:
        """Generator variant of ``compute()`` that yields results as they complete.

        Each yielded tuple is ``(step_uuid, result)`` where *result* is a fully
        materialized compute-framework object (e.g. ``pa.Table``).  Results are
        emitted at step granularity, there is no intra-step partial streaming.
        """
        finished_ids, to_finish_ids, currently_running_steps = self._init_run()
        cancelled = False
        unwinding = False
        try:
            while to_finish_ids != finished_ids or len(finished_ids) == 0:
                self.worker_manager.thread_step_finished.clear()
                if self._check_for_error():
                    break

                made_progress = self._run_planner_pass(finished_ids, currently_running_steps)

                yield from self.data_lifecycle_manager.pop_result_data_collection()

                if len(to_finish_ids) == 0:
                    break

                self._raise_if_stalled(made_progress, finished_ids, currently_running_steps)

                self._pause_between_passes(made_progress, currently_running_steps)

            # See compute(): flush anything left in track_data_to_drop once finished_ids
            # is fully up to date, since no further FeatureGroupStep iteration is guaranteed.
            self._drop_data_for_finished_cfws(finished_ids)
        except BaseException as error:
            cancelled = not isinstance(error, Exception)
            unwinding = True
            raise
        finally:
            self._finalize(cancelled, unwinding)

    def _process_step_result(self, step: Any) -> Any | bool:
        """
        Handles the result of a step based on its type.

        This method checks if a step is done, then performs specific actions based
        on the step's type, such as adding results to the data collection or dropping data.
        """
        # collect step completions from other processes via result queue
        self.worker_manager.poll_result_queues()
        if step.uuid not in self.worker_manager.result_uuids_collection:
            return False

        if isinstance(step, TransformFrameworkStep):
            self._drop_tfs_source_if_possible(step)
            return True

        if isinstance(step, JoinStep):
            self._drop_join_source_if_possible(step)
            return True

        if isinstance(step, FeatureGroupStep):
            if step.features.any_uuid is None:
                raise ValueError(f"from_feature_uuid should not be none. {step}")

            if step.own_frame:
                cfw = self.executor.cfw_collection[step.uuid]
            else:
                cfw = self.executor.get_cfw(
                    step.compute_framework,
                    step.features.any_uuid,
                    step.tfs_ids,
                    step.reads_join_result,
                    step.planned_frame,
                )
            self.add_to_result_data_collection(cfw, step.features, step.uuid)
            self._drop_data_if_possible(cfw, step)

        return True

    def _drop_data_if_possible(self, cfw: ComputeFramework, step: Any) -> None:
        """
        Drops data associated with a compute framework if possible.

        This method checks if data can be dropped based on the CFW's dependencies
        and either drops the data directly or sends a command to a worker process to do so.
        """
        feature_uuids_to_possible_drop = {f.uuid for f in step.features.features}
        self._mark_children_and_track(cfw, feature_uuids_to_possible_drop)

    def _drop_join_source_if_possible(self, step: JoinStep) -> None:
        """Marks the join's destination-registered cfw with the join's own token; applies to both
        same- and cross-framework joins, since only the join's own completion can supply it."""
        link_cfw_uuid = self.cfw_register.get_cfw_uuid_as_registered(
            step.destination_framework.get_class_name(), step.uuid
        )
        if link_cfw_uuid is None:
            return

        link_cfw = self.executor.cfw_collection[link_cfw_uuid]
        self._mark_children_and_track(link_cfw, {step.uuid})

    def _drop_tfs_source_if_possible(self, step: TransformFrameworkStep) -> None:
        """Marks a hop's SOURCE-side cfw with its owed tokens once the hop itself finishes, for both
        a plain hop and a join-triggered hop; best-effort, so an unresolved cfw is left for later."""
        if not step.owed_tokens:
            return

        from_cfw_uuid: UUID | None = None
        if step.source_framework_uuid:
            from_cfw_uuid = self.cfw_register.get_cfw_uuid(
                step.from_framework.get_class_name(), step.source_framework_uuid
            )
        else:
            # A subclass-clustered hop's required_uuids can name parents owned by different
            # sibling steps/frameworks (see execution_plan.py), so try each until one resolves
            # instead of picking an arbitrary, possibly-wrong member.
            for candidate_uuid in step.required_uuids:
                from_cfw_uuid = self.cfw_register.get_cfw_uuid(step.from_framework.get_class_name(), candidate_uuid)
                if from_cfw_uuid is not None:
                    break

        if from_cfw_uuid is None:
            return

        self._mark_children_and_track(self.executor.cfw_collection[from_cfw_uuid], set(step.owed_tokens))

    def _mark_children_and_track(self, cfw: ComputeFramework, children: set[UUID]) -> None:
        """
        Records newly-finished children on a CFW and, if not yet fully satisfied, tracks the
        remaining wait-condition so a later `_drop_data_for_finished_cfws` pass can flush it. The
        worker-owned branch always tracks, since that later flush is a safe no-op if the worker
        already resolved and exited on its own. Own-frame sources up the chain are credited too.
        """
        self._mark_children(cfw, children)
        source_uuid = self.executor.own_frame_sources.get(cfw.uuid)
        while source_uuid is not None:
            source = self.executor.cfw_collection[source_uuid]
            credited = children & source.children_if_root
            if credited:
                self._mark_children(source, credited)
            source_uuid = self.executor.own_frame_sources.get(source_uuid)

    def _mark_children(self, cfw: ComputeFramework, children: set[UUID]) -> None:
        _, command_queue, _ = self.worker_manager.process_register.get(cfw.uuid, (None, None, None))

        if command_queue is None:
            data_to_drop = cfw.add_already_calculated_children_and_drop_if_possible(children, self.location)
            if isinstance(data_to_drop, frozenset):
                self.data_lifecycle_manager.track_data_to_drop[cfw.uuid] = set(data_to_drop)
        else:
            command_queue.put(children)

            flyway_datasets = self.cfw_register.get_uuid_flyway_datasets(cfw.uuid) or set(cfw.children_if_root)
            if flyway_datasets:
                self.data_lifecycle_manager.track_data_to_drop[cfw.uuid] = flyway_datasets

    def _execute_step(self, step: Any) -> None:
        """
        Executes a step based on its parallelization mode.
        """
        execution_function = self.executor._get_execution_function(
            self._register_modes, step.get_parallelization_mode()
        )
        execution_function(step)

    def join(self, abandon_threads: bool = False) -> None:
        """
        Joins all tasks (threads or processes) and terminates multiprocessing processes.
        """
        self.worker_manager.join_all(graceful_timeout=self._graceful_shutdown_timeout, abandon_threads=abandon_threads)

    def add_to_result_data_collection(self, cfw: ComputeFramework, features: FeatureSet, step_uuid: UUID) -> None:
        """
        Adds the result data to the result data collection.
        """
        self.data_lifecycle_manager.add_to_result_data_collection(cfw, features, step_uuid, self.location)

    def get_result_data(
        self, cfw: ComputeFramework, selected_feature_names: Sequence[FeatureName], location: str | None = None
    ) -> Any:
        """
        Gets result data from the compute framework.
        """
        return self.data_lifecycle_manager.get_result_data(cfw, selected_feature_names, location)

    def currently_running_step(self, step_uuids: set[UUID], currently_running_steps: set[UUID]) -> bool:
        """True if any uuid of the step is running, the same rule _can_run_step refuses on."""
        return not step_uuids.isdisjoint(currently_running_steps)

    def preflight_multiprocessing(
        self,
        parallelization_modes: set[ParallelizationMode],
        function_extender: set[Extender] | None,
        run_context: RunContext,
    ) -> None:
        """Raises the MULTIPROCESSING refusals before any worker, manager or payload is created."""
        if ParallelizationMode.MULTIPROCESSING not in parallelization_modes:
            return
        raise_on_multiprocessing_connection_conflict(self.execution_planner, parallelization_modes)
        raise_on_unpicklable_join_link(self.execution_planner, parallelization_modes)
        raise_on_unpicklable_step_feature_group(self.execution_planner, parallelization_modes)
        raise_on_unpicklable_step_credentials(
            self.execution_planner, parallelization_modes, self.data_access_collection
        )
        raise_on_unpicklable_child_bootstrap(run_context.child_bootstrap)
        raise_on_unpicklable_extender(function_extender)
        raise_on_missing_flight_server(self.execution_planner, parallelization_modes, self.flight_server)
        if self.flight_server:
            location_publish_timeout_seconds()

    def __enter__(
        self,
        parallelization_modes: set[ParallelizationMode] = {ParallelizationMode.SYNC},
        function_extender: set[Extender] | None = None,
        api_data: dict[str, Any] | None = None,
        artifact_bindings: dict[UUID, ArtifactBinding] | None = None,
        run_context: RunContext | None = None,
        run_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Enters the context of the ExecutionOrchestrator.
        """
        self._owner_pid = os.getpid()
        run_context = run_context if run_context is not None else self._default_run_context
        self.function_extender = function_extender
        hook_extenders = build_hook_extenders(function_extender or ())
        self._hook_extenders = hook_extenders
        self._graceful_shutdown_timeout = run_context.graceful_shutdown_timeout

        if ParallelizationMode.MULTIPROCESSING not in parallelization_modes:
            self.cfw_register = CfwManager(parallelization_modes)
            self.manager = None
            self.worker_extender_payload = None
        else:
            self.preflight_multiprocessing(parallelization_modes, function_extender, run_context)
            # Snapshot right after the preflight, once, in this process: workers get this exact
            # (extenders, hook table) bytes payload, never a fetch through the register/proxy.
            self.worker_extender_payload = (
                pickle.dumps((function_extender, hook_extenders)) if function_extender is not None else None
            )

            # Cold starts overlap Manager and flight server startup; count is capped at the CPU count.
            # Standbys warm step modules early; feature group ones only without a child_bootstrap, which runs first.
            self.worker_manager.prestart_workers(
                min(planned_worker_count(self.execution_planner, parallelization_modes), os.cpu_count() or 1),
                standby_worker,
                (
                    planned_worker_modules(
                        self.execution_planner,
                        parallelization_modes,
                        feature_groups=run_context.child_bootstrap is None,
                    ),
                ),
            )
            manager: Any = shared_manager()
            self.manager = manager
            self.cfw_register = manager.CfwManager(parallelization_modes)

        self.cfw_register.set_run_context(run_context)

        if self.flight_server:
            self.flight_server.start_flight_server_process()
            self.location = self.flight_server.get_location()

            if self.location is None:
                raise ValueError("Location should not be None.")

            self.cfw_register.set_location(self.location)

        if api_data:
            self.cfw_register.set_api_data(api_data)

        if artifact_bindings:
            self.cfw_register.set_artifact_bindings(artifact_bindings)

        if run_parameters:
            self.cfw_register.set_run_parameters(run_parameters)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """
        Stops standby workers and releases this run's register and shared manager; safe if __enter__ raised.

        Args:
            exc_type: The exception type.
            exc_val: The exception value.
            exc_tb: The exception traceback.
        """
        try:
            self.worker_manager.stop_standbys()
            # A worker outliving its run could reach a later run's register on the shared manager.
            self.worker_manager.terminate_alive_processes()
            if self.manager is not None and hasattr(self, "cfw_register") and not self._in_other_process():
                try:
                    try:
                        drop_proxy_connection(self.cfw_register)
                    finally:
                        self.cfw_register.release()
                except Exception as e:
                    logger.warning("Failed to release the cfw register during exit: %s", contained_raise_reason(e))
        finally:
            if self.manager is not None:
                release_shared_manager(self.manager)
                self.manager = None

    def _cfw_to_occupy(self, step: Any) -> set[UUID]:
        """Resolve the cfws a step needs exclusively, without creating any."""
        if isinstance(step, JoinStep):
            frames = {
                resolve_join_destination_cfw(step, self.cfw_register),
                self.cfw_register.get_join_source_cfw_uuid(step.destination_framework.get_class_name(), step.uuid),
            }
            return {f for f in frames if f is not None}

        if not isinstance(step, FeatureGroupStep):
            return set()

        class_name = step.compute_framework.get_class_name()

        # See CfwManager.resolve_cfw_uuid_by_tfs_ids for the shared fallback chain.
        cfw_uuid = self.cfw_register.resolve_cfw_uuid_by_tfs_ids(
            class_name, step.tfs_ids, step.features.any_uuid, step.reads_join_result, step.planned_frame
        )
        return set() if cfw_uuid is None else {cfw_uuid}

    def _can_run_step(
        self,
        required_uuids: set[UUID],
        step_uuid: set[UUID],
        finished_steps: set[UUID],
        currently_running_steps: set[UUID],
        step: Any = None,
        made_progress: bool = False,
    ) -> bool:
        """
        Checks if a step can be run. If it can, add it to the currently_running_steps set.

        A cfw instance holds a single data slot and is shared by every step of a chain within one
        framework, so at most one feature group step may occupy it at a time, and a step run in a worker
        process holds its frame until the parent has read the result from the frame's Flight table.
        An own-frame step occupies its source frame, since its own frame does not exist yet.
        A join holds its destination and source frames, since it rewrites the one and reads or redirects the other.
        No step occupies a frame its own dispatch creates: the plan makes every feature group step that
        resolves to such a frame wait for its creator.
        """

        with self._step_lock:
            if not required_uuids.issubset(finished_steps) or step_uuid.intersection(currently_running_steps):
                return False

            if self._defer_ready_step(step, made_progress):
                return False

            cfw_uuids = self._cfw_to_occupy(step)
            if any(c in self._occupied_cfws for c in cfw_uuids):
                return False
            for cfw_uuid in cfw_uuids:
                self._occupied_cfws[cfw_uuid] = frozenset(step_uuid)

            currently_running_steps.update(step_uuid)
            return True

    def _defer_ready_step(self, step: Any, made_progress: bool) -> bool:
        """Test seam: return True to refuse an otherwise-runnable step for this pass.

        Always False in production. Tests monkeypatch this to inject scheduling jitter.
        """
        return False

    def _mark_step_as_finished(
        self, step_uuid: set[UUID], finished_steps: set[UUID], currently_running_steps: set[UUID]
    ) -> None:
        """
        Marks a step as finished and releases the cfw it occupied.

        The release happens here, not when the worker finishes, because the result is read off
        cfw.data (or the worker frame's Flight table) in _process_step_result, which runs just before this call.
        """
        with self._step_lock:
            currently_running_steps.difference_update(step_uuid)
            finished_steps.update(step_uuid)

            for cfw_uuid, owner in list(self._occupied_cfws.items()):
                if owner & step_uuid:
                    del self._occupied_cfws[cfw_uuid]

    def get_result_items(self) -> list[tuple[UUID, Any]]:
        """
        Gets the results with their step uuids, ordered by position in the resolved execution
        plan. A uuid absent from the plan sorts last.
        """
        plan_position = {step.uuid: index for index, step in enumerate(self.execution_planner)}
        items = self.data_lifecycle_manager.get_result_items()
        return sorted(items, key=lambda item: plan_position.get(item[0], len(plan_position)))

from __future__ import annotations

import multiprocessing  # noqa: F401
import threading
import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, Callable
from uuid import UUID, uuid4

from mloda.core.abstract_plugins.components.credential_grant import CredentialGrant, StaticGrant, grant_scope
from mloda.core.abstract_plugins.components.credential_leaves import CredentialKeyPolicy
from mloda.core.abstract_plugins.components.credential_scrub import (
    current_identity_secrets,
    current_registered_secrets,
    redact_exception,
)
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.log_masking import (
    DISABLE_LOG_MASKING_COMMAND,
    ENABLE_PROCESS_WIDE_LOG_MASKING_COMMAND,
    log_masking_disabled,
    process_wide_log_masking_enabled,
)
from mloda.core.abstract_plugins.components.credential_leaves import (
    credential_identity_literals,
    credential_secret_literals,
)
from mloda.core.abstract_plugins.components.error_utils import internal_invariant_error
from mloda.core.abstract_plugins.components.framework_transformer.cfw_transformer import ComputeFrameworkTransformer
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.abstract_plugins.components.input_data.read_db_fg import DBQuery, DBTable
from mloda.core.abstract_plugins.components.input_data.api_data_scope import ApiDataRef
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.components.utils import failure_report, is_nominal_subclass
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode, runs_in_worker
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.core.cfw_manager import CfwManager
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep, resolve_join_source_cfw
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.runtime.validate_multiprocessing_link import refuse_unpicklable_credentials
from mloda.core.runtime.worker_manager import WorkerManager
from mloda.core.abstract_plugins.hook_context import in_input_data_load_gate_scope
from mloda.core.runtime.worker.thread_worker import thread_worker
from mloda.core.runtime.worker.multiprocessing_worker import worker

logger = logging.getLogger(__name__)


class ComputeFrameworkExecutor:
    """
    Manages compute framework initialization and step execution.

    Extracted from Runner class to handle CFW lifecycle and step execution logic.
    """

    _grant_kind: Callable[[Mapping[str, Any], CredentialKeyPolicy | None], CredentialGrant] = StaticGrant

    def __init__(
        self,
        cfw_register: CfwManager,
        worker_manager: WorkerManager,
        connections: dict[str, Any] | None = None,
        function_extender: set[Extender] | None = None,
        worker_extender_payload: bytes | None = None,
        hook_extenders: dict[ExtenderHook, Extender] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        transformer: ComputeFrameworkTransformer | None = None,
    ) -> None:
        """
        Initialize the executor with dependencies.

        Args:
            cfw_register: The CFW manager for registering compute frameworks.
            worker_manager: The worker manager for handling parallel execution.
            connections: Setup-resolved map of DataAccessCollection handle to its connection
                (e.g. duckdb.DuckDBPyConnection, sqlite3.Connection); steps carry only the handle.
            function_extender: The caller's extenders; a resident framework gets a read-only
                copy at attach time.
            worker_extender_payload: Pickled (extenders, hook table) snapshot for a framework dispatched
                to a spawned worker. Never unpickled here; attached to the new instance as
                `_pending_extender_payload` and materialized by `ComputeFramework.__setstate__`
                only once the instance is actually unpickled in the worker.
            hook_extenders: The run's hook table; a resident framework gets a read-only copy at attach time.
            data_access_collection: Source of the credentials a step declared, granted to it at dispatch.
        """
        self.cfw_collection: dict[UUID, ComputeFramework] = {}
        self.cfw_register = cfw_register
        self.worker_manager = worker_manager
        self.connections: dict[str, Any] = connections or {}
        self.function_extender = function_extender
        self.worker_extender_payload = worker_extender_payload
        self.hook_extenders = hook_extenders
        self.data_access_collection = data_access_collection
        self.transformer = transformer
        self._cfw_lock = threading.Lock()
        self.own_frame_sources: dict[UUID, UUID] = {}

    def init_compute_framework(
        self,
        cf_class: type[ComputeFramework],
        parallelization_mode: ParallelizationMode,
        children_if_root: set[UUID],
        uuid: UUID | None = None,
    ) -> UUID:
        """
        Initializes a compute framework.

        Returns:
            The UUID of the compute framework.
        """
        # Re-checking cf_class.supported_parallelization_modes() here is defensive: no current
        # call path can pass MULTIPROCESSING for a class that does not support it.
        # The worker-bound payload is deferred, never unpickled here: materializing it in this
        # (parent) process would run any extender's own __setstate__ (e.g. building a live handle)
        # under the wrong pid, and a second unpickle in the worker would then silently skip it.
        dispatched_to_worker = (
            parallelization_mode is ParallelizationMode.MULTIPROCESSING
            and ParallelizationMode.MULTIPROCESSING in cf_class.supported_parallelization_modes()
        )
        if dispatched_to_worker:
            # Never the caller's own extender objects here; a payload (if any) is attached
            # below, after construction, as the still-pickled _pending_extender_payload.
            function_extender = None
        else:
            # Framework stays resident in this process: it receives read-only copies at attach time.
            function_extender = self.function_extender

        # init framework
        new_cfw = cf_class(
            parallelization_mode,
            frozenset(children_if_root),
            uuid or uuid4(),
            function_extender=function_extender,
        )
        if dispatched_to_worker and self.worker_extender_payload is not None:
            # Materialization happens only in ComputeFramework.__setstate__, once this instance is
            # actually unpickled in the worker; never here in the parent that dispatches it.
            new_cfw._pending_extender_payload = self.worker_extender_payload
        if not dispatched_to_worker and self.hook_extenders is not None:
            new_cfw._hook_extenders = self.hook_extenders
        # replace() re-runs __post_init__, so each framework owns its carrier copy.
        object.__setattr__(new_cfw, "run_context", replace(self.cfw_register.get_run_context()))
        new_cfw._seal_extenders()
        if self.transformer is not None:
            new_cfw.transformer = self.transformer

        # add to register
        self.cfw_register.add_cfw_to_compute_frameworks(new_cfw.get_uuid(), cf_class.get_class_name(), children_if_root)

        # add to collection
        self.cfw_collection[new_cfw.get_uuid()] = new_cfw

        return new_cfw.get_uuid()

    def add_compute_framework(
        self,
        step: Any,
        parallelization_mode: ParallelizationMode,
        feature_uuid: UUID,
        children_if_root: set[UUID],
    ) -> UUID:
        """
        Adds a compute framework to the CFW register and CFW collection.

        Returns:
            The UUID of the compute framework.
        """
        with self._cfw_lock:
            cfw_uuid = self.cfw_register.get_cfw_uuid(step.compute_framework.get_class_name(), feature_uuid)
            # if cfw does not exist, create a new one
            if cfw_uuid is None:
                cfw_uuid = self.init_compute_framework(
                    step.compute_framework, parallelization_mode, children_if_root, step.uuid
                )

            return cfw_uuid

    def get_cfw(
        self,
        compute_framework: type[ComputeFramework],
        feature_uuid: UUID,
        tfs_ids: set[UUID] | None = None,
        reads_join_result: bool = True,
        planned_frame: UUID | None = None,
    ) -> ComputeFramework:
        """
        Retrieves a compute framework based on its type and a feature UUID.

        tfs_ids, when given, is tried first via get_unique_cfw_uuid: a bare feature_uuid lookup
        cannot tell apart two same-class cfws with identical children_if_root (e.g. a root and a
        back-hop into that same root's own framework), while tfs_ids carries the step's own-key
        signal that can.

        Args:
            compute_framework: The type of compute framework to retrieve.
            feature_uuid: The UUID of the feature associated with the compute framework.
            tfs_ids: The step's own tfs_ids, tried first when given.
            planned_frame: Breaks a tie only when its cfw holds the looked-up uuid.
        """
        cfw_uuid: UUID | None = None
        cls_name = compute_framework.get_class_name()
        if tfs_ids:
            # See CfwManager.resolve_cfw_uuid_by_tfs_ids for the shared fallback chain.
            cfw_uuid = self.cfw_register.resolve_cfw_uuid_by_tfs_ids(
                cls_name, tfs_ids, feature_uuid, reads_join_result, planned_frame
            )

        if cfw_uuid is None:
            cfw_uuid = self.cfw_register.get_cfw_uuid(cls_name, feature_uuid)
        if cfw_uuid is None and planned_frame is not None:
            cfw_uuid = self.cfw_register.tied_planned_frame(cls_name, planned_frame, {feature_uuid, *(tfs_ids or ())})
        if cfw_uuid is None:
            raise ValueError(f"cfw_uuid should not be none: {compute_framework}.")
        return self.cfw_collection[cfw_uuid]

    def _get_execution_function(
        self, mode_by_cfw_register: set[ParallelizationMode], mode_by_step: set[ParallelizationMode]
    ) -> Callable[[Any], None]:
        """
        Identifies the execution mode and returns the corresponding execute step function.

        Returns:
            The execute step function corresponding to the identified mode.
        """
        modes = mode_by_cfw_register.intersection(mode_by_step)

        if runs_in_worker(mode_by_cfw_register, mode_by_step):
            return self.multi_execute_step
        elif ParallelizationMode.THREADING in modes:
            return self.thread_execute_step
        return self.sync_execute_step

    def _prepare_own_frame(
        self, step: FeatureGroupStep, parallelization_mode: ParallelizationMode, source_uuid: UUID | None
    ) -> UUID:
        """Create the cfw and copy the connection; the step seeds it in FeatureGroupStep._source_data."""
        cls_name = step.compute_framework.get_class_name()
        if source_uuid is None:
            raise ValueError(
                internal_invariant_error("an own-frame step has no source frame to seed its own frame", f"step={step}")
            )
        children = set(step.children_if_root)
        with self._cfw_lock:
            cfw_uuid = self.init_compute_framework(step.compute_framework, parallelization_mode, children, step.uuid)
            self.cfw_register.claim_children(cfw_uuid, cls_name, children)
            connection = self.cfw_collection[source_uuid].framework_connection_object
            if connection is not None:
                self.cfw_collection[cfw_uuid].set_framework_connection_object(connection)
        self.own_frame_sources[step.uuid] = source_uuid
        return cfw_uuid

    def _check_planned_frame(self, step: FeatureGroupStep, cfw_uuid: UUID) -> None:
        planned = step.planned_frame
        if (
            isinstance(planned, UUID)
            and planned != cfw_uuid
            and not self.cfw_register.same_frame(planned, cfw_uuid, step.compute_framework.get_class_name())
        ):
            raise ValueError(
                internal_invariant_error(
                    "A step resolved to a compute framework other than the one the plan predicted.",
                    f"step={step}, planned frame={planned}, resolved frame={cfw_uuid}",
                    "The planner's frame map and the run must agree on the frame each step writes into.",
                )
            )

    def prepare_execute_step(self, step: Any, parallelization_mode: ParallelizationMode) -> UUID:
        """
        Prepares a step for execution by initializing or retrieving the associated CFW.
        """
        cfw_uuid: UUID | None = None

        if isinstance(step, FeatureGroupStep):
            cls_name = step.compute_framework.get_class_name()
            # See CfwManager.resolve_cfw_uuid_by_tfs_ids for the shared fallback chain: an
            # already-established cfw the step's own output uuid already belongs to (e.g. a chained
            # join's final destination) wins over creating a brand new, empty cfw for a step that
            # really has an existing home.
            resolved_uuid = self.cfw_register.resolve_cfw_uuid_by_tfs_ids(
                cls_name, step.tfs_ids, step.features.any_uuid, step.reads_join_result, step.planned_frame
            )

            if step.own_frame:
                if resolved_uuid is not None:
                    self._check_planned_frame(step, resolved_uuid)
                return self._prepare_own_frame(step, parallelization_mode, resolved_uuid)

            if resolved_uuid is not None:
                # A reused frame never registers this step's children_if_root, so record its join tokens.
                if step.join_tokens:
                    self.cfw_register.add_join_tokens(resolved_uuid, step.join_tokens)
                self._check_planned_frame(step, resolved_uuid)
                return resolved_uuid

            feature_uuid = step.features.any_uuid

            if feature_uuid is None:
                raise ValueError(f"from_feature_uuid should not be none. {step, feature_uuid}")

            cfw_uuid = self.add_compute_framework(step, parallelization_mode, feature_uuid, set(step.children_if_root))
            self._check_planned_frame(step, cfw_uuid)
        elif isinstance(step, TransformFrameworkStep):
            from_feature_uuid, from_cfw_uuid = None, None
            for r_f in step.required_uuids:
                from_cfw_uuid = self.cfw_register.get_cfw_uuid(step.from_framework.get_class_name(), r_f)
                if from_cfw_uuid:
                    from_feature_uuid = r_f
                    break

            if from_feature_uuid is None or from_cfw_uuid is None:
                raise ValueError(
                    f"from_feature_uuid or from_cfw_uuid should not be none. {step, from_feature_uuid, from_cfw_uuid}"
                )

            if step.link_id:
                childrens = {step.link_id}
            elif step.private_copy:
                childrens = set(step.copy_readers)
            else:
                from_cfw = self.cfw_collection[from_cfw_uuid]
                childrens = set(from_cfw.children_if_root)

            with self._cfw_lock:
                cfw_uuid = self.init_compute_framework(step.to_framework, parallelization_mode, childrens, step.uuid)

        elif isinstance(step, JoinStep):
            cfw_uuid = self.cfw_register.get_cfw_uuid(
                step.destination_framework.get_class_name(),
                step.destination_hop_uuid or next(iter(step.destination_framework_uuids)),
            )

        if cfw_uuid is None:
            raise ValueError(
                internal_invariant_error(
                    "cfw_uuid is None after processing step in prepare_execute_step.",
                    f"step type={type(step).__name__}, step={step}",
                    "The compute framework UUID must be resolved for every step type "
                    "(FeatureGroupStep, TransformFrameworkStep, or JoinStep).",
                )
            )

        return cfw_uuid

    def prepare_tfs_right_cfw(self, step: TransformFrameworkStep) -> UUID:
        """
        Prepares the right CFW for a TransformFrameworkStep.
        """
        if step.source_framework_uuid:
            cfw_uuid = self.cfw_register.get_cfw_uuid(step.from_framework.get_class_name(), step.source_framework_uuid)
        else:
            # A subclass-clustered hop's required_uuids can name parents owned by different
            # sibling steps/frameworks (see execution_plan.py), so try each until one resolves
            # instead of picking an arbitrary, possibly-wrong member.
            cfw_uuid = None
            for candidate_uuid in step.required_uuids:
                cfw_uuid = self.cfw_register.get_cfw_uuid(step.from_framework.get_class_name(), candidate_uuid)
                if cfw_uuid is not None:
                    break

        if cfw_uuid is None or isinstance(cfw_uuid, UUID) is False:
            raise ValueError(
                f"cfw_uuid should not be none in prepare_tfs: {step.from_framework.get_class_name()}, "
                f"{step.source_framework_uuid or step.required_uuids}"
            )

        return cfw_uuid

    def prepare_tfs_and_joinstep(self, step: Any) -> ComputeFramework | UUID | None:
        """Resolve the source cfw for a transform or join step; a UUID when a worker owns the transform source."""
        from_cfw: ComputeFramework | None = None
        if isinstance(step, TransformFrameworkStep):
            source_uuid = self.prepare_tfs_right_cfw(step)
            if self.worker_manager.get_process_queues(source_uuid) is not None:
                # A worker owns this source cfw; its data lives on the flight server, not here.
                return source_uuid
            from_cfw = self.cfw_collection[source_uuid]
        elif isinstance(step, JoinStep):
            # Both join sides are destination-framework cfws, whose modes kept this join in the
            # parent, so neither can be worker-owned.
            from_cfw = self.cfw_collection[resolve_join_source_cfw(step, self.cfw_register)]
        elif isinstance(step, FeatureGroupStep) and step.own_frame:
            from_cfw = self.cfw_collection[self.own_frame_sources[step.uuid]]
        return from_cfw

    def _bind_connection(self, step: Any, cfw_uuid: UUID) -> None:
        """Bind the step's handle to its cfw: eagerly when explicit or a transform, else as a fallback."""
        conn = self.connections.get(step.connection_handle)
        if conn is None:
            return
        cfw = self.cfw_collection[cfw_uuid]
        if step.connection_explicit or isinstance(step, TransformFrameworkStep):
            if cfw.framework_connection_object is None:
                cfw.set_framework_connection_object(conn)
            elif step.connection_explicit and cfw.framework_connection_object is not conn:
                raise ValueError(
                    f"{cfw.__class__.__name__} is already bound to another connection than the one selected by "
                    f"{CONNECTION_HANDLE_OPTION} '{step.connection_handle}' in the DataAccessCollection."
                )
        else:
            cfw.fallback_connection_object = conn

    def _credential_grant(self, step: Any, *, to_process: bool = False) -> CredentialGrant | None:
        """A fresh grant of the credentials the step declared, or None when it declared none."""
        collection = self.data_access_collection
        if collection is None or not isinstance(step, FeatureGroupStep) or not step.credential_handles:
            return None
        values = {h: collection.credentials[h] for h in step.credential_handles}
        grant = self._grant_kind(values, collection.credential_key_policy())
        if to_process:
            refuse_unpicklable_credentials(grant, values)
        return grant

    def _step_secrets(self, step: Any) -> tuple[frozenset[str], frozenset[str]]:
        """The run literals the step's source access needs: its credential's, those in a str access, else all."""
        empty: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())
        if not isinstance(step, FeatureGroupStep):
            return empty
        match = step.features.input_data_match
        if not isinstance(match, tuple) or not isinstance(match[1], SourceMatch):
            return empty
        access = match[1].access
        if isinstance(access, (DBTable, DBQuery)):
            collection = self.data_access_collection
            policy = collection.credential_key_policy() if collection is not None else None
            return credential_secret_literals(access.credentials, policy), credential_identity_literals(
                access.credentials, policy
            )
        if isinstance(access, str):
            return (
                frozenset(s for s in current_registered_secrets() if s in access),
                frozenset(s for s in current_identity_secrets() if s in access),
            )
        if isinstance(access, ApiDataRef):
            return empty
        if is_nominal_subclass(step.feature_group, SourceFeatureGroup):
            return current_registered_secrets(), current_identity_secrets()
        return empty

    def sync_execute_step(self, step: Any) -> None:
        """
        Executes a step synchronously.
        """
        cfw_uuid = self.prepare_execute_step(step, ParallelizationMode.SYNC)

        self._bind_connection(step, cfw_uuid)

        with grant_scope(self._credential_grant(step)):
            try:
                from_cfw = self.prepare_tfs_and_joinstep(step) or None
                cfw = self.cfw_collection[cfw_uuid]
                step.execute(self.cfw_register, cfw, from_cfw=from_cfw)
                self.worker_manager.result_uuids_collection.add(step.uuid)

            except Exception as e:
                masked = redact_exception(e, current_registered_secrets())
                msg, exc_info = failure_report(masked)
                self.cfw_register.set_error(msg, exc_info, exception=masked)

    def thread_execute_step(self, step: Any) -> None:
        """
        Executes a step in a separate thread.
        """
        cfw_uuid = self.prepare_execute_step(step, ParallelizationMode.THREADING)

        self._bind_connection(step, cfw_uuid)

        from_cfw = self.prepare_tfs_and_joinstep(step) or None

        task = threading.Thread(
            target=thread_worker,
            args=(
                step,
                self.cfw_register,
                self.cfw_collection[cfw_uuid],
                from_cfw,
                current_registered_secrets(),
                current_identity_secrets(),
                self._credential_grant(step),
                self.worker_manager.result_uuids_collection.add,
                in_input_data_load_gate_scope(),
                self.worker_manager.thread_step_finished.set,
            ),
            daemon=True,  # an abandoned step thread must not block interpreter exit
        )

        self.worker_manager.add_thread_task(task)

    def multi_execute_step(self, step: Any) -> None:
        """
        Executes a step in a separate process.
        """
        cfw_uuid = self.prepare_execute_step(step, ParallelizationMode.MULTIPROCESSING)

        grant = self._credential_grant(step, to_process=True)

        from_cfw = None
        if isinstance(step, TransformFrameworkStep):
            from_cfw = self.prepare_tfs_right_cfw(step)
        elif isinstance(step, FeatureGroupStep) and step.own_frame:
            from_cfw = self.own_frame_sources[step.uuid]

        existing = self.worker_manager.get_process_queues(cfw_uuid)

        if existing is None:
            process, command_queue, result_queue = self.worker_manager.create_worker_process(
                cfw_uuid,
                worker,
                (
                    self.cfw_register,
                    self.cfw_collection[cfw_uuid],
                    from_cfw,
                ),
            )
        else:
            process, command_queue, result_queue = existing

        secrets, identity = self._step_secrets(step)
        if log_masking_disabled():
            self.worker_manager.send_command(cfw_uuid, DISABLE_LOG_MASKING_COMMAND)
        elif process_wide_log_masking_enabled():
            self.worker_manager.send_command(cfw_uuid, ENABLE_PROCESS_WIDE_LOG_MASKING_COMMAND)
        self.worker_manager.send_command(
            cfw_uuid,
            (step, grant, secrets, identity, in_input_data_load_gate_scope()),
        )
        # Track by step.get_result_uuid() (== step.uuid), the id a worker reports back via
        # result_queue. get_uuids() returns feature uuids instead, a different namespace that
        # made find_orphaned_steps flag every finished worker as still owing a result.
        self.worker_manager.record_assignment(cfw_uuid, {step.get_result_uuid()})

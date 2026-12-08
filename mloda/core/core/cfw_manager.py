import functools
import multiprocessing.process
import os
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping
from multiprocessing.managers import BaseManager, BaseProxy
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.components.error_utils import internal_invariant_error
from mloda.core.abstract_plugins.components.failed_rows import FailedRows
from mloda.core.abstract_plugins.components.run_outcome import RunOutcome
from mloda.core.abstract_plugins.components.step_duration import StepDuration
from mloda.core.abstract_plugins.components.feature_set import ArtifactBinding
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.abstract_plugins.run_context import RunContext
from mloda.core.runtime.mp_context import mp_start_context
from mloda.core.runtime.parent_death_watchdog import start_parent_death_watchdog

import logging


logger = logging.getLogger(__name__)


def leave_parent_working_directory() -> None:
    """Windows child processes only: moves this process out of the parent's working directory.

    A spawned child chdirs into the parent's working directory at start, and Windows refuses to
    delete or rename a directory while a process has it as its current directory. Long-lived
    children (the shared Manager server, a kept flight server) would otherwise keep the first run's
    working directory in use until interpreter exit. sys.path entries are made absolute first, so
    user modules imported later while unpickling still resolve to the same places.
    """
    if os.name != "nt" or multiprocessing.parent_process() is None:
        return
    sys.path[:] = [os.path.abspath(entry) for entry in sys.path]
    os.chdir(os.path.expanduser("~"))


def _watchdog_then_initializer(initializer: Callable[..., object] | None, initargs: Iterable[Any]) -> None:
    start_parent_death_watchdog()
    leave_parent_working_directory()
    if initializer is not None:
        initializer(*initargs)


_started_managers: "weakref.WeakSet[MyManager]" = weakref.WeakSet()


class MyManager(BaseManager):
    users: int = 0

    def start(self, initializer: Callable[..., object] | None = None, initargs: Iterable[Any] = ()) -> None:
        # BaseManager._run_server() runs initializer inside the freshly started manager server
        # process, so the watchdog must always run there; a caller-supplied initializer is
        # chained after it rather than replaced. A module-level function plus functools.partial
        # is used, not a closure, because BaseManager.start() pickles the initializer to send it
        # to the server process, and closures are not picklable.
        _started_managers.add(self)
        super().start(functools.partial(_watchdog_then_initializer, initializer, initargs), ())

    def is_alive(self) -> bool:
        # A temp cleaner can remove the listener socket file while the server process lives.
        address = self.address
        socket_present = os.name != "posix" or not isinstance(address, str) or os.path.exists(address)
        return bool(self._process.is_alive()) and socket_present  # type: ignore[attr-defined]


class CfwManager:
    """
    Manages Compute Frameworks (CFWs) and related data.

    This class handles the registration, merging, and retrieval of Compute Frameworks,
    along with managing multiprocessing resources and error tracking.  It aims to
    centralize and simplify the management of CFWs within the mloda core.

    Does not carry extenders: it is a cross-process object, and crossing that proxy strips
    extender state; workers get extenders on the pickled ComputeFramework they own.
    """

    def __init__(
        self,
        parallelization_modes: set[ParallelizationMode],
    ) -> None:
        """
        Initializes the CfwManager.

        Args:
            parallelization_modes: The set of parallelization modes to use.
        """
        self.parallelization_modes = parallelization_modes

        self.compute_frameworks: dict[
            UUID, tuple[str, set[UUID]]
        ] = {}  # cfw uuid -> (cfw class name, children_if_root)
        self.cfw_merge_relation: dict[UUID, tuple[UUID, str]] = {}  # merge relation
        self.reused_join_tokens: dict[UUID, set[UUID]] = {}  # join token -> frames that reuse-registered it

        self.location: str | None = None  # multiprocessing location
        self.error = False  # multiprocessing error flag
        self.msg: Any = None
        self.exc_info: Any = None
        self.exception: Any = None

        self.uuid_flyway_datasets: dict[UUID, set[UUID]] = {}

        self.artifact_to_save: dict[str, Any] = {}

        self.failed_rows: list[FailedRows] = []
        self.step_durations: list[StepDuration] = []

        self.artifact_bindings: dict[UUID, ArtifactBinding] = {}
        self.run_parameters: Mapping[str, Any] = {}

        self.api_data: dict[str, Any] | None = None

        self.run_context: RunContext = RunContext()

    def release(self) -> None:
        """Resets the register to its freshly constructed state."""
        CfwManager.__init__(self, self.parallelization_modes)

    def add_uuid_flyway_datasets(self, cf_uuid: UUID, object_ids: set[UUID]) -> None:
        """Unions a set of Flyway dataset UUIDs into those already associated with a Compute Framework UUID."""
        self.uuid_flyway_datasets[cf_uuid] = self.uuid_flyway_datasets.get(cf_uuid, set()) | set(object_ids)

    def get_uuid_flyway_datasets(self, cf_uuid: UUID) -> set[UUID] | None:
        """Retrieves the set of Flyway dataset UUIDs associated with a Compute Framework UUID."""
        return self.uuid_flyway_datasets.get(cf_uuid, None)

    def get_cfw_uuid(
        self,
        cf_class_name: str,
        feature_uuid: UUID,
    ) -> UUID | None:
        """
        Retrieves the UUID of a Compute Framework based on its class name and a feature UUID.

        Usually, the feature UUID is a parent of the current feature; it also matches a cfw's own
        registered key directly, since a TFS-created cfw is keyed by its own step uuid rather than
        listed in anyone's children_if_root. Among matches, the narrowest children_if_root wins (a
        proper subset of every other match's), since a hop back into a framework re-registers the
        same lineage more narrowly; unrelated routes whose children_if_root sets aren't nested keep
        the first one registered, same as before. A genuine tie between two or more matches with the
        EXACT SAME children_if_root set is not this method's job to break: it returns None rather
        than pick one via incidental iteration/registration order, unless a later, strictly narrower
        match resolves it.

        Args:
            cf_class_name: The class name of the Compute Framework.
            feature_uuid: The UUID of the feature.

        Returns:
            The UUID of the Compute Framework, or None if not found or tied.
        """
        best_match: UUID | None = None
        best_children_if_root: set[UUID] | None = None
        tied = False
        for cfw_uuid, value in self.compute_frameworks.items():
            cls_name, children_if_root = value
            if cf_class_name != cls_name:
                continue
            if cfw_uuid != feature_uuid and feature_uuid not in children_if_root:
                continue
            if best_children_if_root is None:
                best_match, best_children_if_root, tied = cfw_uuid, children_if_root, False
            elif children_if_root == best_children_if_root:
                tied = True
            elif children_if_root <= best_children_if_root:
                best_match, best_children_if_root, tied = cfw_uuid, children_if_root, False

        if best_match is None or tied:
            return None

        return self.find_leftmost(best_match, cf_class_name)

    def add_join_tokens(self, cfw_uuid: UUID, tokens: Iterable[UUID]) -> None:
        """Records join tokens a reused frame carries, for the join's source lookup."""
        for token in tokens:
            self.reused_join_tokens.setdefault(token, set()).add(cfw_uuid)

    def get_join_source_cfw_uuid(self, cf_class_name: str, token: UUID) -> UUID | None:
        """Resolves a join token: a frame listing it wins, else the single reused frame; raises if several."""
        for cfw_uuid, (cls_name, children_if_root) in self.compute_frameworks.items():
            if cls_name == cf_class_name and (cfw_uuid == token or token in children_if_root):
                return self.get_cfw_uuid(cf_class_name, token)
        frames = {
            self.find_leftmost(cfw_uuid, cf_class_name)
            for cfw_uuid in self.reused_join_tokens.get(token, set())
            if cfw_uuid in self.compute_frameworks and self.compute_frameworks[cfw_uuid][0] == cf_class_name
        }
        if len(frames) == 1:
            return next(iter(frames))
        if len(frames) > 1:
            raise ValueError(
                internal_invariant_error(
                    "join token resolved to more than one distinct reused frame: ambiguous.",
                    f"cf_class_name={cf_class_name}, token={token}, frames={frames}",
                )
            )
        return None

    def get_cfw_uuid_as_registered(self, cf_class_name: str, feature_uuid: UUID) -> UUID | None:
        """Same lookup as `get_cfw_uuid`, but without canonicalizing through `find_leftmost`/
        `cfw_merge_relation`, which a join already executed would re-point at a different cfw.

        Applies the same narrowest-children_if_root-wins tie-break as `get_cfw_uuid` (a genuine tie,
        identical children_if_root, returns None rather than picking a winner by iteration order):
        a same-framework JoinStep's source side can span more than one FeatureGroupStep (a
        subclass-clustered case-override hop), and add_tfs's same-framework JoinStep branch tags
        EVERY matching FeatureGroupStep's own children_if_root with the JoinStep token, not just
        one, so this lookup can face the same multi-match shape `get_cfw_uuid` does.
        """
        best_match: UUID | None = None
        best_children_if_root: set[UUID] | None = None
        tied = False
        for cfw_uuid, value in self.compute_frameworks.items():
            cls_name, children_if_root = value
            if cf_class_name != cls_name or feature_uuid not in children_if_root:
                continue
            if best_children_if_root is None:
                best_match, best_children_if_root, tied = cfw_uuid, children_if_root, False
            elif children_if_root == best_children_if_root:
                tied = True
            elif children_if_root <= best_children_if_root:
                best_match, best_children_if_root, tied = cfw_uuid, children_if_root, False

        if tied:
            return None
        return best_match

    def get_unique_cfw_uuid(self, cf_class_name: str, tfs_ids: set[UUID]) -> UUID | None:
        """
        Resolves a set of tfs_ids to at most one distinct Compute Framework UUID.

        Each tfs_id is checked directly against `self.compute_frameworks` first: a tfs_id that IS
        itself some cfw's own registered key for cf_class_name is a strictly stronger signal than
        `get_cfw_uuid`'s membership-or-tie resolution, so it is resolved via `find_leftmost` alone,
        without going through `get_cfw_uuid`. Several tfs_ids each independently matching their own
        cfw this way is the ordinary shape of a consumer reaching several independent hops into the
        same framework, even after a JoinStep merge re-points each into a different destination, so
        it never raises: it is treated the same as no resolution at all, deferring to the caller's
        own-feature-uuid fallback. Tfs_ids that aren't themselves a registered key fall back to
        `get_cfw_uuid`'s children_if_root-membership resolution. Raises only when several tfs_ids
        resolve, via genuine membership, to more than one distinct cfw (ambiguous).
        """
        membership_resolved: set[UUID] = set()
        own_key_resolved: set[UUID] = set()
        for tfs_id in tfs_ids:
            own_entry = self.compute_frameworks.get(tfs_id)
            if own_entry is not None and own_entry[0] == cf_class_name:
                own_key_resolved.add(self.find_leftmost(tfs_id, cf_class_name))
                continue
            resolved = self.get_cfw_uuid(cf_class_name, tfs_id)
            if resolved is not None:
                membership_resolved.add(resolved)

        if len(membership_resolved) > 1:
            raise ValueError(
                internal_invariant_error(
                    "step.tfs_ids resolved to more than one distinct compute framework: ambiguous.",
                    f"cf_class_name={cf_class_name}, resolved cfw_uuids={membership_resolved}, tfs_ids={tfs_ids}",
                )
            )
        if len(membership_resolved) == 1:
            return next(iter(membership_resolved))
        if len(own_key_resolved) == 1:
            return next(iter(own_key_resolved))
        return None

    def resolve_cfw_uuid_by_tfs_ids(
        self,
        cf_class_name: str,
        tfs_ids: set[UUID],
        own_feature_uuid: UUID | None,
        reads_join_result: bool = True,
        planned_frame: UUID | None = None,
    ) -> UUID | None:
        """Resolves a step's tfs_ids to at most one cfw uuid, the shared fallback chain behind
        `ComputeFrameworkExecutor.prepare_execute_step`, `ComputeFrameworkExecutor.get_cfw`, and
        `ExecutionOrchestrator._cfw_to_occupy`.

        Tries `get_unique_cfw_uuid(tfs_ids)` first. A resolution that is still literally one of the
        queried tfs_ids only proves that hop's own freshly created cfw exists, not that the caller
        should read from it over an already-established cfw a redundant hop leaves unused, so it is
        cross-checked against `own_feature_uuid` (e.g. a chained join's final destination) and
        overridden when that resolves. When `get_unique_cfw_uuid` resolves nothing at all (several
        tfs_ids are each independently some cfw's own key - an ordinary shape, see
        `get_unique_cfw_uuid`'s own docstring), `own_feature_uuid` is tried first, then each tfs_id
        candidate directly, since any one of them beats treating the step as having no cfw at all.

        The override applies only when `reads_join_result` (a join consumer whose own hop may be
        redundant); any other step keeps the frame its own tfs_ids resolved.

        planned_frame only breaks a tie among frames holding a looked-up uuid; it never overrides a resolution.
        """
        resolved_uuid = self.get_unique_cfw_uuid(cf_class_name, tfs_ids)

        if (
            reads_join_result
            and resolved_uuid is not None
            and resolved_uuid in tfs_ids
            and own_feature_uuid is not None
        ):
            by_feature_uuid = self.get_cfw_uuid(cf_class_name, own_feature_uuid)
            if by_feature_uuid is not None:
                resolved_uuid = by_feature_uuid

        if resolved_uuid is None:
            if own_feature_uuid is not None:
                resolved_uuid = self.get_cfw_uuid(cf_class_name, own_feature_uuid)
            if resolved_uuid is None:
                for candidate_uuid in tfs_ids:
                    resolved_uuid = self.get_cfw_uuid(cf_class_name, candidate_uuid)
                    if resolved_uuid is not None:
                        break

        if resolved_uuid is None and planned_frame is not None:
            looked_up = set(tfs_ids)
            if own_feature_uuid is not None:
                looked_up.add(own_feature_uuid)
            resolved_uuid = self.tied_planned_frame(cf_class_name, planned_frame, looked_up)

        return resolved_uuid

    def tied_planned_frame(self, cf_class_name: str, planned_frame: UUID, looked_up: set[UUID]) -> UUID | None:
        """Returns planned_frame when its registered cfw holds a looked-up uuid, else None."""
        entry = self.compute_frameworks.get(planned_frame)
        if entry is not None and entry[0] == cf_class_name and entry[1] & looked_up:
            return planned_frame
        return None

    def add_to_merge_relation(self, left_uuid: UUID, right_uuid: UUID, cls_name: str) -> None:
        """
        Adds a merge relation between two Compute Framework UUIDs.

        Calling this a second time for a pair already merged, with either uuid on either
        side, can create a cycle in cfw_merge_relation, which find_leftmost will detect and raise on.

        Args:
            left_uuid: The UUID of the left Compute Framework.
            right_uuid: The UUID of the right Compute Framework.
            cls_name: The class name of the Compute Framework.
        """
        self.cfw_merge_relation[right_uuid] = (left_uuid, cls_name)

        if left_uuid not in self.cfw_merge_relation:
            self.cfw_merge_relation[left_uuid] = (left_uuid, cls_name)

    def same_frame(self, a: UUID, b: UUID, cls_name: str) -> bool:
        """Whether two uuids resolve to one frame, read in a single register call."""
        return self.find_leftmost(a, cls_name) == self.find_leftmost(b, cls_name)

    def find_leftmost(self, uuid: UUID, cls_name: str) -> UUID:
        """
        Finds the leftmost UUID in a merge relation chain.

        Args:
            uuid: The starting UUID.
            cls_name: The class name of the Compute Framework.

        Returns:
            The leftmost UUID in the chain.

        Raises:
            ValueError: If cfw_merge_relation contains a cycle.
        """
        if uuid not in self.cfw_merge_relation:
            return uuid

        start_uuid = uuid
        leftmost_uuid = uuid
        visited = {uuid}

        while self.cfw_merge_relation[uuid][0] != uuid:
            uuid = self.cfw_merge_relation[uuid][0]

            if uuid in visited:
                raise ValueError(
                    internal_invariant_error(
                        "cfw_merge_relation contains a cycle while resolving leftmost uuid.",
                        f"start_uuid={start_uuid}, cls_name={cls_name}, visited={visited}",
                    )
                )
            visited.add(uuid)

            if self.cfw_merge_relation[uuid][1] == cls_name:
                leftmost_uuid = uuid
        return leftmost_uuid

    def add_cfw_to_compute_frameworks(self, uuid: UUID, cls_name: str, children_if_root: set[UUID]) -> None:
        """
        Adds a Compute Framework to the registered frameworks.

        Args:
            uuid: The UUID of the Compute Framework.
            cls_name: The class name of the Compute Framework.
            children_if_root: The set of child UUIDs if the CFW is a root..
        """
        if self.compute_frameworks.get(uuid):
            raise ValueError(f"UUID {uuid} already exists in compute_frameworks")
        self.compute_frameworks[uuid] = (cls_name, children_if_root)

    def claim_children(self, cfw_uuid: UUID, cls_name: str, children: set[UUID]) -> None:
        """Removes children from every other registered frame of cls_name, so lookups for them resolve to cfw_uuid."""
        for other_uuid, (other_cls, other_children) in list(self.compute_frameworks.items()):
            if other_uuid != cfw_uuid and other_cls == cls_name and other_children & children:
                self.compute_frameworks[other_uuid] = (other_cls, other_children - children)

    def set_location(self, location: str) -> None:
        """Sets the location for multiprocessing."""
        if not self.location:
            self.location = location

    def get_location(self) -> str | None:
        """Retrieves the location for multiprocessing."""
        return self.location

    def get_parallelization_modes(self) -> set[ParallelizationMode]:
        """Retrieves the set of parallelization modes."""
        return self.parallelization_modes

    def set_error(self, msg: Any, exc_info: Any, exception: Any = None) -> None:
        """Sets an error message and exception information."""
        self.error = True
        self.msg = msg
        self.exc_info = exc_info
        self.exception = exception

    def get_error(self) -> bool:
        """Retrieves the error flag."""
        return self.error

    def take_error_exception(self) -> Any:
        """Hands over the original exception object, if captured, and drops the register's reference."""
        # error and msg stay set on purpose, so a later flag read still raises the typed fallback.
        exception = self.exception
        self.exception = None
        return exception

    def get_error_msg(self) -> Any:
        """Retrieves the error message."""
        return self.msg

    def get_error_exc_info(self) -> Any:
        """Retrieves the exception information."""
        return self.exc_info

    def set_artifact_to_save(self, artifact_name: str, artifact: Any) -> None:
        """
        Saves an artifact or meta-information to the artifact_to_save dictionary.

        Args:
            artifact_name: The name of the artifact.
            artifact: The artifact to save.
        """
        if artifact_name in self.artifact_to_save:
            raise ValueError(f"Artifact name {artifact_name} already exists.")

        self.artifact_to_save[artifact_name] = artifact

    def add_failed_rows(self, entries: list[FailedRows]) -> None:
        """Appends the failed-row entries one step reported."""
        self.failed_rows.extend(entries)

    def add_step_duration(self, entry: StepDuration) -> None:
        """Appends one completed step's calculate_feature duration."""
        self.step_durations.append(entry)

    def get_run_outcome(self) -> RunOutcome:
        """Retrieves the artifacts, failed rows and step durations of the run."""
        return RunOutcome(self.artifact_to_save, tuple(self.failed_rows), tuple(self.step_durations))

    def set_artifact_bindings(self, bindings: dict[UUID, ArtifactBinding]) -> None:
        """Sets the per-step artifact bindings resolved from run(artifacts=...)."""
        self.artifact_bindings = bindings

    def get_artifact_binding(self, step_uuid: UUID) -> ArtifactBinding | None:
        """Retrieves the artifact binding of a step, or None."""
        return self.artifact_bindings.get(step_uuid)

    def set_run_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Sets the validated run(parameters=...) mapping."""
        self.run_parameters = parameters

    def get_run_parameters(self) -> Mapping[str, Any]:
        """Retrieves the run parameters."""
        return self.run_parameters

    def set_api_data(self, api_data: dict[str, Any]) -> None:
        """Sets the API data."""
        self.api_data = api_data

    def get_api_data_by_name(self, key: str) -> Any | None:
        """
        Retrieves API data by name.

        Args:
            key: The name of the API data.

        Returns:
            The API data, or None if not found.
        """
        if self.api_data is None:
            raise ValueError("No api data set.")

        api_data = self.api_data.get(key, None)

        if api_data is None:
            raise ValueError(f"Api data with key {key} not found.")

        return api_data

    def set_run_context(self, run_context: RunContext) -> None:
        """Sets the run context every compute framework of this run receives."""
        self.run_context = run_context

    def get_run_context(self) -> RunContext:
        """Retrieves the run context."""
        return self.run_context


MyManager.register("CfwManager", CfwManager)

_shared_manager_lock = threading.Lock()
_shared_manager: tuple[MyManager, int, tuple[str, ...]] | None = None


def drop_proxy_connection(register: Any) -> None:
    """Close this thread's manager connection (shared by every proxy to it); an interrupt mid reply can desync it."""
    if not isinstance(register, BaseProxy):
        return
    tls: Any = register._tls  # type: ignore[attr-defined]
    connection = getattr(tls, "connection", None)
    if connection is None:
        return
    del tls.connection
    connection.close()


def shared_manager() -> MyManager:
    """Returns the interpreter-wide Manager server, starting a new one when the cached one is unusable."""
    global _shared_manager
    replaced: MyManager | None = None
    with _shared_manager_lock:
        cached = _shared_manager
        # The pid check must precede is_alive(): in a forked child Process.is_alive() raises.
        # The sys.path check is needed because the server only sees the import path it started with.
        if cached is None or cached[1] != os.getpid() or not cached[0].is_alive() or cached[2] != tuple(sys.path):
            if cached is not None and cached[1] == os.getpid() and cached[0].users == 0:
                replaced = cached[0]
            manager = MyManager(ctx=mp_start_context())
            manager.start()
            cached = (manager, os.getpid(), tuple(sys.path))
            _shared_manager = cached
        cached[0].users += 1
        result = cached[0]
    if replaced is not None:
        replaced.shutdown()
    return result


def release_shared_manager(manager: MyManager) -> None:
    """Drops one user of a shared manager and stops it once unused and replaced."""
    with _shared_manager_lock:
        if manager.users == 0:
            return
        manager.users -= 1
        cached = _shared_manager
        stop = manager.users == 0 and (cached is None or cached[0] is not manager)
    if stop:
        manager.shutdown()


def _forget_shared_manager_after_fork() -> None:
    global _shared_manager, _shared_manager_lock
    for manager in list(_started_managers):
        process = getattr(manager, "_process", None)
        # The child's exit hook would otherwise try to join a process it does not own.
        getattr(multiprocessing.process, "_children", set()).discard(process)
    _shared_manager_lock = threading.Lock()
    _shared_manager = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_shared_manager_after_fork)

from copy import copy
from dataclasses import replace
from typing import Any
from uuid import UUID, uuid4
from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import COLUMN_SEPARATOR
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.merge.base_merge_engine import (
    BaseMergeEngine,
    pick_helper_column_name,
)
from mloda.core.abstract_plugins.components.error_utils import internal_invariant_error
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.function_extender import ExtenderHook, _invoke_extender
from mloda.core.abstract_plugins.hook_context import HookContext, instrument
from mloda.core.core.cfw_manager import CfwManager

from mloda.core.core.step.abstract_step import Step
from mloda.core.abstract_plugins.components.link import JoinType, Link


def covers(read: str, column: str) -> bool:
    """A read name covers its own column and its `~` parts."""
    return column == read or column.startswith(f"{read}{COLUMN_SEPARATOR}")


def _covered(reads: frozenset[str], column: str) -> bool:
    return any(covers(read, column) for read in reads)


def resolve_join_source_cfw(step: "JoinStep", cfw_register: CfwManager) -> UUID:
    """Find the frame a join reads: the token's frame, else the single frame that reused it."""
    dest_cls = step.destination_framework.get_class_name()
    from_cfw_uuid = cfw_register.get_join_source_cfw_uuid(dest_cls, step.uuid)
    if from_cfw_uuid is None:
        raise ValueError(
            internal_invariant_error(
                "no single frame lists the join token",
                f"link {step.link.uuid}, join token {step.uuid}",
                "Cross-framework joins find their source by the hop's link_id and routed joins by copy_readers.",
            )
        )
    return from_cfw_uuid


def resolve_join_destination_cfw(step: "JoinStep", cfw_register: CfwManager) -> UUID | None:
    """Find the frame a join merges into."""
    return cfw_register.get_cfw_uuid(
        step.destination_framework.get_class_name(),
        step.destination_hop_uuid or next(iter(step.destination_framework_uuids)),
    )


class JoinStep(Step):
    destination_hop_uuid: UUID | None = None
    split_consumers: frozenset[UUID] | None = None  # set only for parts of a carrier-frame split
    # Consumers of every join feeding the same frame; the merged frame is kept until all of them ran.
    keep_alive: frozenset[UUID] = frozenset()
    consumers: frozenset[UUID] = frozenset()  # the steps reading the merged frame, set at plan time
    runs_after_joins: frozenset[UUID] = frozenset()  # tokens of earlier joins of the same link this join waits for
    # Column names the join's readers take from each side; undecided ones are checked against the frames at run time.
    left_reads: frozenset[str] = frozenset()
    right_reads: frozenset[str] = frozenset()
    undecided_reads: frozenset[str] = frozenset()
    reader_names: tuple[str, ...] = ()
    reader_inputs: tuple[str, ...] = ()
    reader_paths: tuple[tuple[str, ...], ...] = ()

    def __init__(
        self,
        link: Link,
        destination_framework: type[ComputeFramework],
        source_framework: type[ComputeFramework],
        required_uuids: set[UUID],
        destination_framework_uuids: set[UUID],
        source_framework_uuids: set[UUID],
        swap_merge_sides: bool = False,
        token: UUID | None = None,
        carriers: frozenset[UUID] = frozenset(),
        shared_source: bool = False,
        shared_destination: bool = False,
    ) -> None:
        # Sibling joins merge into their own copy of the shared destination side.
        self.shared_destination = shared_destination
        # Sibling joins read the source frame, so it is not redirected to this join's result.
        self.shared_source = shared_source
        self.link = link
        # Consumer parents on another framework descending from a side; read through the destination hop.
        self.carriers = carriers
        self.swap_merge_sides = swap_merge_sides
        self.destination_framework = destination_framework
        self.source_framework = source_framework
        self.required_uuids = required_uuids
        self.destination_framework_uuids = destination_framework_uuids
        self.source_framework_uuids = source_framework_uuids
        self.uuid = token if token is not None else uuid4()

    def get_uuids(self) -> set[UUID]:
        """Only this step's uuid is a completion token; the link uuid is shared by both orientations."""
        return {self.uuid}

    def get_parallelization_mode(self) -> set[ParallelizationMode]:
        return self.destination_framework.supported_parallelization_modes()

    def _merge_data(self, cfw: ComputeFramework, from_cfw_data: Any) -> None:
        """Merges data from another ComputeFramework into the current one."""
        extender = cfw.get_function_extender(ExtenderHook.JOIN)
        if extender is None:
            self._do_merge_data(cfw, from_cfw_data)
            return

        context = HookContext(
            hook=ExtenderHook.JOIN,
            feature_group_class=None,
            feature_group_version=None,
            plugin_version=None,
            feature_names=(),
            input_features=None,
            compute_framework_name=cfw.get_class_name(),
            join_type=self.link.jointype.value,
            join_keys=self.join_keys(),
            asof_config=self.link.asof_config,
            join_left_feature_group=f"{self.link.left_feature_group.__module__}.{self.link.left_feature_group.__qualname__}",
            join_right_feature_group=f"{self.link.right_feature_group.__module__}.{self.link.right_feature_group.__qualname__}",
            run_id=cfw.run_context.run_id,
            plan_id=cfw.run_context.plan_id,
            structure_hash=cfw.run_context.structure_hash,
            content_hash=cfw.run_context.content_hash,
            carrier=cfw.run_context.carrier,
            tenant_id=cfw.run_context.tenant_id,
            project_id=cfw.run_context.project_id,
            principal=cfw.run_context.principal,
            worker_index=cfw.worker_index,
        )
        with context.activate():
            _invoke_extender(extender, instrument(context, self._do_merge_data), cfw, from_cfw_data)

    def join_keys(self) -> tuple[str, ...] | None:
        """Pairs each left column with its corresponding right column; None for APPEND/UNION, which merge without keys."""
        if self.link.jointype in (JoinType.APPEND, JoinType.UNION):
            return None
        return tuple(f"{left}={right}" for left, right in zip(self.link.left_index.index, self.link.right_index.index))

    def _do_merge_data(self, cfw: ComputeFramework, from_cfw_data: Any) -> None:
        merge_engine_class = cfw.merge_engine()
        framework_connection = cfw.get_framework_connection_object()
        merge_engine_instance = merge_engine_class(framework_connection)

        # Link indices are bound to the feature groups, so the left group's data must stay the left argument.
        if self.swap_merge_sides:
            left_data, right_data = from_cfw_data, cfw.data
        else:
            left_data, right_data = cfw.data, from_cfw_data

        if self.link.jointype not in (JoinType.APPEND, JoinType.UNION):
            left_columns = self.link.left_index.index
            right_columns = self.link.right_index.index
            asof = self.link.asof_config
            if asof is not None:
                left_columns = (*left_columns, asof.left_time_column)
                right_columns = (*right_columns, asof.right_time_column)
            self._check_link_keys(cfw, "left", left_data, left_columns, self.link.left_feature_group)
            self._check_link_keys(cfw, "right", right_data, right_columns, self.link.right_feature_group)
            cfw.data = self._merge_read_sides(cfw, merge_engine_instance, left_data, right_data)
        else:
            cfw.data = merge_engine_instance.merge(left_data, right_data, self.link)
        cfw.set_column_names()

    def _merge_read_sides(self, cfw: ComputeFramework, engine: BaseMergeEngine, left: Any, right: Any) -> Any:
        """Merge after dropping each clashing column from the side nobody reads it from."""
        link = self.link
        # only string labels can be read, so only they can clash
        names = [{n for n in cfw._extract_column_names(data) if isinstance(n, str)} for data in (left, right)]
        same_keys = {a for a, b in zip(link.left_index.index, link.right_index.index) if a == b}
        clashing = sorted((names[0] & names[1]) - same_keys)
        # A frame joined with itself holds each column once; two sources held it only if an earlier join dropped one.
        undecided = [
            c
            for c in clashing
            if _covered(self.undecided_reads, c) and (not cfw.merging_own_frame or c in cfw.join_dropped_columns)
        ]
        if undecided:
            groups = (link.left_feature_group, link.right_feature_group)
            classes = tuple(dict.fromkeys(g.get_class_name() for g in groups))
            raise self.collision_error(undecided[0], classes, undecided=True)

        losing: list[set[str]] = [set(), set()]
        asof = link.asof_config
        for column in clashing:
            if _covered(self.left_reads, column):
                # every engine keeps the left one of a same-named as-of time pair
                if asof is None or not column == asof.left_time_column == asof.right_time_column:
                    losing[1].add(column)
            elif _covered(self.right_reads, column):
                losing[0].add(column)
        cfw.join_dropped_columns |= losing[0] | losing[1]
        if not any(losing):
            return engine.merge(left, right, link)

        taken = names[0] | names[1]
        data = [left, right]
        indexes = [link.left_index.index, link.right_index.index]
        times = [] if asof is None else [asof.left_time_column, asof.right_time_column]
        if any(losing[s] & {*indexes[s], *times[s : s + 1]} for s in (0, 1)):
            self._check_before_renaming(engine, left, right)
        helpers: list[str] = []
        for side in (0, 1):
            if not losing[side]:
                continue
            if engine.get_column_names(data[side]) is None:
                raise ValueError(
                    f"{type(engine).__name__}.get_column_names returns None, so the join cannot take the column "
                    f"'{min(losing[side])}' off the side nobody reads it from."
                )
            renamed: dict[str, str] = {}
            for column in sorted(losing[side]):
                if column in indexes[side] or (times and column == times[side]):
                    renamed[column] = pick_helper_column_name(taken, "__mloda_join")
                    taken.add(renamed[column])
            dropped = losing[side] - set(renamed)
            if dropped:
                data[side] = engine._drop_columns(data[side], sorted(dropped))
            if renamed:
                data[side] = engine._rename_columns(data[side], renamed)
                indexes[side] = tuple(renamed.get(c, c) for c in indexes[side])
                if times:
                    times[side] = renamed.get(times[side], times[side])
                helpers += renamed.values()

        # the Link belongs to the frozen plan and is shared, so the helper names go into a copy
        merge_link = copy(link)
        object.__setattr__(merge_link, "left_index", Index(indexes[0]))
        object.__setattr__(merge_link, "right_index", Index(indexes[1]))
        if asof is not None:
            config = replace(asof, left_time_column=times[0], right_time_column=times[1])
            object.__setattr__(merge_link, "asof_config", config)
        result = engine.merge(data[0], data[1], merge_link)
        return engine._drop_columns(result, helpers) if helpers else result

    def _check_before_renaming(self, engine: BaseMergeEngine, left: Any, right: Any) -> None:
        """Run the engine's key checks on the original names, so their errors name no helper."""
        link = self.link
        if link.asof_config is not None:
            if type(engine).column_classifier is None:
                return
            engine.validate_asof_time_columns(left, right, link.asof_config)
        engine._validate_equi_join_time_columns(left, right, link.left_index, link.right_index)

    def collision_error(self, column: str, groups: tuple[str, ...], undecided: bool = False) -> ColumnCollisionError:
        named = " and ".join(groups)
        readers = f"the step(s) providing {', '.join(self.reader_names)}, with the joins they need,"
        cause = (
            f"mloda cannot tell which side {readers} mean"
            if undecided
            else f"{readers} read it from both: a joined frame holds one column per name"
        )
        return ColumnCollisionError(
            f"The join of {named} has the column '{column}' on both sides, and {cause}. "
            f"Rename '{column}' in one of the two groups.",
            feature=column,
            feature_group=", ".join(groups),
            compute_framework=self.destination_framework.get_class_name(),
            inputs=tuple(sorted({column, *self.reader_inputs})),
            resolving_paths=self.reader_paths,
            planned_names=tuple(sorted({column, *self.reader_names})),
            reason="join",
        )

    def _check_link_keys(
        self, cfw: ComputeFramework, side: str, data: Any, index: tuple[str, ...], feature_group: type[FeatureGroup]
    ) -> None:
        """Raise if a schema-bearing side lacks a column of its link index or as-of time column."""
        available = set(cfw._extract_column_names(data))
        if not available:
            return
        missing = [column for column in index if column not in available]
        if missing:
            raise ValueError(
                f"Link {self.link}: {side} side ({feature_group.get_class_name()}) lacks link key columns {missing}; "
                f"available columns: {sorted(available)}"
            )

    def _upload_data_if_needed(self, cfw: ComputeFramework, cfw_register: CfwManager, location: str | None) -> None:
        """Uploads the merged data to the flight server if a location is configured."""
        if location:
            if cfw_register.get_uuid_flyway_datasets(cfw.uuid):
                cfw.upload_finished_data(location)

    def execute(
        self,
        cfw_register: CfwManager,
        cfw: ComputeFramework,
        from_cfw: ComputeFramework | UUID | None = None,
        data: Any | None = None,
    ) -> Any | None:
        location = cfw_register.get_location()

        if from_cfw is None:
            raise ValueError("From_cfw should not be none for join step.")

        if location and isinstance(cfw.data, str):
            # the destination frame's worker already handed its data to the flight server
            cfw.set_data(cfw.download_frame(location, cfw.data))

        from_cfw_data, from_cfw_uuid = self.get_data(from_cfw, cfw, location)

        cfw.merging_own_frame = from_cfw_uuid == cfw.uuid
        self._merge_data(cfw, from_cfw_data)
        cfw.keep_alive |= self.keep_alive

        if not self.shared_source:
            # a frame merged away is never read by the group's consumers, only the frame it merged into
            if isinstance(from_cfw, ComputeFramework):
                from_cfw.keep_alive = set()
            cfw_register.add_to_merge_relation(cfw.uuid, from_cfw_uuid, cls_name=cfw.get_class_name())

        self._upload_data_if_needed(cfw, cfw_register, location)

        return None

    def get_data(self, from_cfw: UUID | ComputeFramework, cfw: ComputeFramework, location: str | None) -> Any:
        """
        This method is used to get the data from the compute framework.
        If we are using multiprocessing, we use flightserver to transport the data.

        If we are not using multiprocessing, we just get the data from the compute framework.
        """
        if location and isinstance(from_cfw, UUID):
            return cfw.download_frame(location, from_cfw), from_cfw
        if isinstance(from_cfw, UUID):
            raise ValueError("From_cfw is a UUID, but we are not using flightserver.")
        return from_cfw.get_data(), from_cfw.uuid

    def reads_join_frame(self, required_uuids: set[UUID]) -> bool:
        """Whether a step with these required uuids reads both join sides, so it reads the merged frame."""
        return bool(required_uuids & self.destination_framework_uuids) and bool(
            required_uuids & self.source_framework_uuids
        )

    def serves(self, framework: type[ComputeFramework], uuid: UUID, required_uuids: set[UUID]) -> bool:
        """Whether this join delivers uuid pre-merged to a step on framework reading required_uuids."""
        return self.matched(framework, uuid, required_uuids) is not None and self.reads_join_frame(required_uuids)

    def matched(
        self, other_framework: type[ComputeFramework], uuid: UUID, required_uuids: set[UUID] | None = None
    ) -> UUID | None:
        """
        If matched, return the uuid of the join step; a carrier matches only for a step reading the merged frame.
        """

        carried = uuid in self.carriers and required_uuids is not None and self.reads_join_frame(required_uuids)
        if not carried and uuid not in self.destination_framework_uuids and uuid not in self.source_framework_uuids:
            return None

        if other_framework == self.destination_framework:
            return self.uuid

        if other_framework == self.source_framework:
            return self.uuid
        return None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, JoinStep):
            return False
        return self.uuid == other.uuid

    def __hash__(self) -> int:
        return hash(self.uuid)

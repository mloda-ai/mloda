from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generator, NamedTuple, cast
from uuid import UUID, uuid4

from mloda.core.abstract_plugins.components.connection_requirement import ConnectionRequirement
from mloda.core.abstract_plugins.components.credential_handle import declared_credential_handles
from mloda.core.abstract_plugins.components.plan_freeze import ReadOnlyDict, ReadOnlySet, attribute_write_error
from mloda.core.abstract_plugins.components.property_spec import declared_split_keys, runtime_parameter_keys
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.data_access_collection import (
    RESERVED_HANDLE_NAMES,
    DataAccessCollection,
    credential_handle_of,
    resolve_connection_handle,
)
from mloda.core.abstract_plugins.components.error_utils import REPORT_URL, internal_invariant_error
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass, safe_field
from mloda.core.abstract_plugins.components.index.index import Index

from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.implementation import Implementation, step_allowed_variants, step_divergences
from mloda.core.abstract_plugins.operation_feature_group import OperationFeatureGroup
from mloda.core.filter.global_filter import GlobalFilter
from mloda.core.filter.single_filter import SingleFilter
from mloda.core.prepare.declared_sides import (
    DeclaredSideSplit,
    narrow_by_right_index,
    one_framework_members_reason,
    several_consumers_members_reason,
    split_by_declared_side,
)
from mloda.core.prepare.join_decision import AppendOrUnionSides, JoinDecision
from mloda.core.prepare.joinstep_collection import JoinStepCollection
from mloda.core.prepare.column_collision import resolve_column_collisions, stamp_planned_frames
from mloda.core.prepare.frame_map import (
    direct_ancestors as _direct_ancestors,
    edge_parents,
    own_frame_blind as _shared_own_frame_blind,
    build_frame_map,
    root_frames_of,
    same_framework_lineage,
    seeds_frame,
    writes_overlap,
)
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.graph.properties import NodeProperties
from mloda.core.prepare.reader_frames import ReaderFrames
from mloda.core.prepare.stable_text import stable_text
from mloda.core.prepare.resolve_links import LinkFrameworkTrekker, LinkTrekker, trekker_content_key
from mloda.core.prepare.resolved_join import (
    JoinSide,
    ResolvedJoin,
    ResolvedJoinPlan,
)
from mloda.core.prepare.resolved_join_builder import (
    DeclaredFrameworks,
    build_resolved_join_side,
    raise_on_join_plan_divergence,
    wire_join_dependencies,
)
from mloda.core.prepare.validate_resolved_join import (
    raise_on_consumer_missing_a_star_join,
    raise_on_dishonest_join_record,
    raise_on_join_star_keeping_two_groups,
    raise_on_orphaned_join_source,
)
from mloda.core.core.step.abstract_step import Step
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.abstract_plugins.feature_group import FeatureGroup, format_feature_group_class
from mloda.core.filter.filter_engine import BaseFilterEngine
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import COLUMN_SEPARATOR
from mloda.core.abstract_plugins.components.feature_set import (
    FeatureSet,
    eliminates_rows,
    merge_input_feature_edges,
    option_split_paragraph,
)
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal, _deep_hashable
from mloda.core.abstract_plugins.components.link import JoinType, Link
from collections import Counter, defaultdict
import logging

if TYPE_CHECKING:
    from mloda.core.prepare.resolve_graph import PlannedQueue


logger = logging.getLogger(__name__)


def _filter_options_sort_key(single_filter: SingleFilter) -> tuple[str, str]:
    """Order enrichment variants: stable for values with a value-based repr, repr-identity ordering
    otherwise; a raising repr degrades to the value's type name."""
    options = single_filter.filter_feature.options
    return (
        repr(sorted((str(k), safe_field(lambda: repr(v), type(v).__name__)) for k, v in options.group.items())),
        repr(sorted((str(k), safe_field(lambda: repr(v), type(v).__name__)) for k, v in options.context.items())),
    )


def _describe_step(step: Step) -> str:
    """Name a step of the plan for an error message."""
    if isinstance(step, JoinStep):
        return f"JoinStep(link={step.link})"
    if isinstance(step, FeatureGroupStep):
        return f"FeatureGroupStep({format_feature_group_class(step.feature_group)}, uuid={step.uuid})"
    if isinstance(step, TransformFrameworkStep):
        return (
            f"TransformFrameworkStep({step.from_framework.get_class_name()} -> "
            f"{step.to_framework.get_class_name()}, uuid={step.uuid})"
        )
    return f"{type(step).__name__}(uuid={step.uuid})"


def _read_only(value: Any, label: str) -> Any:
    """Recursively read-only form of plain containers."""
    if isinstance(value, dict) and not isinstance(value, ReadOnlyDict):
        return ReadOnlyDict({key: _read_only(item, label) for key, item in value.items()}, label)
    if type(value) in (list, tuple):
        return tuple(_read_only(item, label) for item in value)
    if isinstance(value, set) and not isinstance(value, ReadOnlySet):
        return frozenset(value)
    return value


class _JoinServedParent(NamedTuple):
    """Stand-in for a parent delivered by a JoinStep (no TransformFrameworkStep is built for it), so it
    can still be named in the missing-Links conflict error."""

    from_feature_group: type[FeatureGroup]


class _LineageMemo:
    """Per-add_tfs memo of lineages, per-node direct parents and reverse edges (the latter built on first use)."""

    def __init__(self) -> None:
        self.lineages: dict[UUID, set[UUID]] = {}
        self.direct_parents: dict[UUID, set[UUID]] = {}
        self._edge_parents: dict[UUID, set[UUID]] | None = None

    def edge_parents(self, graph: Graph) -> dict[UUID, set[UUID]]:
        if self._edge_parents is None:
            self._edge_parents = edge_parents(graph)
        return self._edge_parents


class _SameFrameworkParent(NamedTuple):
    """Stand-in for a parent already in the step's framework, so unlinked ones are still detected."""

    from_feature_group: type[FeatureGroup]


@dataclass
class _SourceCall:
    """One calculate call of a feature group while its members are packed."""

    position: int
    sources: frozenset[Any]
    members: list[Feature] = field(default_factory=list)
    # Input name to the steps producing it; one name must mean one column in a call.
    inputs: dict[str, set[Any]] = field(default_factory=dict)
    outputs: dict[str, set[UUID]] = field(default_factory=lambda: defaultdict(set))
    # Inputs that are features of the call's own group, by name.
    own_inputs: dict[str, set[UUID]] = field(default_factory=lambda: defaultdict(set))

    def takes(self, feature: Feature, inputs: dict[str, set[Any]], own_inputs: dict[str, set[UUID]]) -> bool:
        """Whether no input name changes its column and no member outputs another version of a read feature."""
        return (
            all(self.inputs.get(name, steps) == steps for name, steps in inputs.items())
            and not any(self.outputs.get(name, set()) - read for name, read in own_inputs.items())
            and not self.own_inputs.get(str(feature.name), set()) - {feature.uuid}
        )


def _member_order(feature: Feature) -> tuple[str, str, str, str]:
    return str(feature.name), str(feature.data_type), stable_text(feature.options), str(feature.uuid)


def _holds_column(member: Feature, column: Feature) -> bool:
    """Whether the member already makes what the filter column or key would."""
    return (
        member.name == column.name
        and column.requested_parts <= member.requested_parts
        and (column.parts_only or not member.parts_only)
    )


def _column_name(feature: Feature) -> str:
    """The feature's name as requested, with its output parts."""
    if not feature.parts_only:
        return str(feature.name)
    return ", ".join(f"{feature.name}{COLUMN_SEPARATOR}{part}" for part in sorted(feature.requested_parts))


def _group_signature(group: set[Feature], split_keys: frozenset[str], *extra: Any) -> Any:
    """What groups of one feature group share when only data type or allowed frameworks differ; None if mixed."""
    chosen = {f.get_compute_framework() for f in group}
    if len(chosen) != 1:
        return None
    rep = next(iter(group))
    split_context = rep._split_context_hashable(split_keys)
    sig = (next(iter(chosen)), rep.options, split_context, rep._input_data_match_part(), *extra)
    # The leading hash makes == follow a dict lookup, which checks hashes first.
    return (hash(sig), sig)


def _tied_by_host(ties: Collection[tuple[UUID, UUID]]) -> dict[UUID, set[UUID]]:
    """Host uuid to the other uuids tied to it."""
    tied: dict[UUID, set[UUID]] = defaultdict(set)
    for host, other in ties:
        if host != other:
            tied[host].add(other)
    return dict(tied)


def _join_cycle_error(feature_group_name: str) -> str:
    return (
        f"Feature group '{feature_group_name}' forms a join dependency cycle: it produces a join side "
        "and also waits for that join's merged frame. "
        "Split the side feature and the join reader into separate feature groups."
    )


class ExecutionPlan:
    def __init__(
        self,
        global_filter: GlobalFilter | None = None,
        resolved_input_feature_names: dict[UUID, frozenset[str] | None] | None = None,
        specialized_from: dict[UUID, tuple[str, ...]] | None = None,
        implementations: Collection[type[Implementation[Any]]] | None = None,
        data_access_collection: Any = None,
        input_feature_columns: dict[UUID, tuple[str, ...]] | None = None,
        filter_ties: Collection[tuple[UUID, UUID]] = (),
        key_ties: Collection[tuple[UUID, UUID]] = (),
        reader_indexes: Mapping[UUID, Mapping[UUID, Index]] | None = None,
    ) -> None:
        self.implementations = () if implementations is None else implementations
        # Read only while building; cleared afterwards so the plan never holds a connection.
        self.data_access_collection = data_access_collection
        # Maps a step to itself so a dedup hit can recover the already-inserted canonical member.
        self.tfs_collection: dict[TransformFrameworkStep, TransformFrameworkStep] = {}
        self.joinstep_collection = JoinStepCollection()
        self.global_filter = global_filter
        self.resolved_input_feature_names = resolved_input_feature_names
        self.specialized_from = specialized_from
        self.input_feature_columns = input_feature_columns
        # Host uuid to the filter columns and the link keys that have to share its calls.
        self._filter_columns = _tied_by_host(filter_ties)
        self._link_keys = _tied_by_host(key_ties)
        # Copies of filter columns and keys, by the uuid they copy.
        self._copy_origin: dict[UUID, UUID] = {}
        # Keys and filter columns placed into the calls of a split group.
        self._handed_out: set[UUID] = set()
        # Members of a split option group, by one uuid standing for that group.
        self._split_group_of: dict[UUID, UUID] = {}
        # The links each feature reads itself, by their uuid.
        self._links_of: dict[UUID, set[UUID]] = {}
        self.reader_indexes = reader_indexes or {}

        # Helper variable
        self.feature_set_collections: list[set[UUID]] = []
        self._feature_set_index_cache: dict[UUID, list[int]] = {}
        self._feature_set_index_source: list[set[UUID]] | None = None
        self._feature_set_index_length = 0

        # Report each divergence once, then at DEBUG.
        self.reported_unmatched: set[tuple[type[FeatureGroup], str, tuple[str, ...]]] = set()

        self.planned_records: list[ResolvedJoin] = []
        self.declared_frameworks: DeclaredFrameworks = {}
        self.resolved_join_plan = ResolvedJoinPlan(())

        # Per root feature_group class, the distinct option/context buckets run_feature_group split
        # it into: grouping key -> (a representative feature, the union of feature uuids in that bucket).
        # Non-root feature groups (their features have upstream ancestors) are never recorded here,
        # since a split with no ancestors can never be the actual cause of a missing-Links error.
        # Feeds the missing-Links error's option-split hint.
        self._option_split_buckets: dict[type[FeatureGroup], dict[Any, tuple[Feature, set[UUID]]]] = {}
        # Per root or replaces_rows feature_group class, the union of split_context_keys and split_key keys used to key
        # its buckets (the actual split_keys `group_features_by_compute_framework_and_options` used).
        self._option_split_keys: dict[type[FeatureGroup], frozenset[Any]] = {}
        # The graph's direct edges reversed, set only while the plan is built.
        self._edge_parents: dict[UUID, set[UUID]] = {}

    def __iter__(self) -> Generator[TransformFrameworkStep | JoinStep | FeatureGroupStep, None, None]:
        yield from self.execution_plan

    def __len__(self) -> int:
        return len(self.execution_plan)

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_frozen"):
            raise attribute_write_error("ExecutionPlan", name)
        object.__setattr__(self, name, value)

    def freeze(self) -> None:
        """Freeze every step (including those only in tfs_collection), then every container."""
        if self.__dict__.get("_frozen"):
            return
        for step in (*self.execution_plan, *self.tfs_collection.values()):
            step.freeze()
        self.joinstep_collection.freeze()
        self.__dict__.update(_feature_set_index_cache={}, _feature_set_index_source=None, _feature_set_index_length=0)
        for name, value in list(self.__dict__.items()):
            self.__dict__[name] = _read_only(value, name)
        self.__dict__["_frozen"] = True

    def create_execution_plan(
        self,
        queue: "PlannedQueue",
        graph: Graph,
        link_trekker: LinkTrekker,
        declared_frameworks: DeclaredFrameworks | None = None,
        validate: bool = True,
    ) -> None:
        self.planned_records = []
        self.tfs_collection = {}
        self.joinstep_collection = JoinStepCollection()
        self.feature_set_collections = []
        self.declared_frameworks = declared_frameworks if declared_frameworks is not None else {}
        self._option_split_buckets = {}
        self._option_split_keys = {}
        self._copy_origin = {}
        self._handed_out = set()
        self._split_group_of = {}
        self._edge_parents = edge_parents(graph)

        child_links = self.invert_link_trekker(link_trekker)
        self._links_of = {u: {link_fw[0].uuid for link_fw in link_fws} for u, link_fws in child_links.items()}
        pre_execution_plan = self.add_feature_group_step(
            queue, graph.parent_to_children_mapping, child_links, graph.get_nodes()
        )
        fw_execution_plan = self.add_joinstep(pre_execution_plan, link_trekker, graph)
        self._resolve_column_collisions(fw_execution_plan, graph)

        # Run after add_joinstep, not inside add_feature_group_step: self.planned_records (which
        # records already-resolved Links) is only populated by add_joinstep's join builds, and a
        # split already bridged by a Link must not be blamed (see _stamp_option_split_hints).
        self._stamp_option_split_hints(fw_execution_plan, graph.parent_to_children_mapping)
        self._stamp_link_index_columns(fw_execution_plan, graph.parent_to_children_mapping)
        all_consumers = frozenset().union(*(r.consumers for r in self.planned_records))
        for planned_step in fw_execution_plan:
            if isinstance(planned_step, FeatureGroupStep):
                planned_step.reads_join_result = bool(planned_step.get_uuids() & all_consumers)

        self._stamp_connection_handles(fw_execution_plan)

        # Built before add_tfs, whose write serialization edges are not part of the join decision.
        join_steps = [step for step in fw_execution_plan if isinstance(step, JoinStep)]
        resolved_records = wire_join_dependencies(self.planned_records, join_steps)
        self.resolved_join_plan = ResolvedJoinPlan(resolved_records)
        raise_on_join_plan_divergence(self.resolved_join_plan, join_steps)
        raise_on_dishonest_join_record(self.resolved_join_plan, join_steps, graph)
        if validate:
            raise_on_join_star_keeping_two_groups(self.resolved_join_plan, graph)
            raise_on_consumer_missing_a_star_join(self.resolved_join_plan, graph)
            raise_on_orphaned_join_source(self.resolved_join_plan)

        final_plan = self.add_tfs(fw_execution_plan, graph)
        self.execution_plan: Sequence[TransformFrameworkStep | JoinStep | FeatureGroupStep] = final_plan
        self._anchor_join_consumers_on_destination(self.execution_plan)
        ReaderFrames(final_plan, graph).place()
        stamp_planned_frames(fw_execution_plan, self.execution_plan, graph)
        self.raise_on_step_cycle(self.execution_plan)

        # Only read during add_joinstep above; ExecutionPlan is shared by every Engine.compute()
        # call, so this (potentially O(#features), UUID-keyed) dict and its live reference into
        # ResolveComputeFrameworks's own dict must not linger past the plan build that needs it, and
        # neither must the engine's resolved_input_feature_names map that run_feature_group read.
        self.declared_frameworks = {}
        self._edge_parents = {}
        self._copy_origin = {}
        self._handed_out = set()
        self._split_group_of = {}
        self._links_of = {}
        self.data_access_collection = None
        self.resolved_input_feature_names = None
        self.input_feature_columns = None
        self.specialized_from = None
        self._feature_set_index_cache = {}
        self._feature_set_index_source = None
        self._feature_set_index_length = 0

    def _resolve_column_collisions(self, steps: Sequence[Step], graph: Graph) -> None:
        """Fork or refuse twin steps that would write one column into one frame (before add_tfs reads own_frame)."""
        consumers_by_token = {r.token: r.consumers for r in self.planned_records}
        for step in steps:
            if isinstance(step, JoinStep):
                step.consumers = consumers_by_token.get(step.uuid, frozenset())
        resolve_column_collisions(steps, graph)

    def _connection_for(
        self, framework: type[ComputeFramework], options: Any, hop: bool = False
    ) -> tuple[str | None, bool]:
        """The handle and whether named; a hop raises on ambiguity or on a named handle a REQUIRED target cannot use."""
        handle, explicit, reason = resolve_connection_handle(framework, self.data_access_collection, options)
        needs = not explicit or framework.connection_requirement() is ConnectionRequirement.REQUIRED
        if hop and handle is None and reason is not None and needs:
            raise ValueError(
                f"{framework.get_class_name()}: "
                + (reason if explicit else f"Ambiguous resolve for kind 'connection': {reason}")
            )
        return handle, explicit

    def _source_handle(self, step: FeatureGroupStep) -> str | None:
        """The collection handle whose connection the step's matched source group reads from, by identity."""
        match = step.features.input_data_match
        if match is None or self.data_access_collection is None:
            return None
        connection = match[0].match_connection(match[1])
        if connection is None:
            return None
        connections = self.data_access_collection.connections
        if step.connection_handle in connections and connections[step.connection_handle] is connection:
            return step.connection_handle
        return next((h for h, c in connections.items() if c is connection), None)

    def _bound_credential_handle(self, step: FeatureGroupStep, collection: DataAccessCollection | None) -> str | None:
        """The handle of the credential the step's source match binds: `<unnamed>`, `<pointer>`, or its name."""
        match = step.features.input_data_match
        if match is None or not is_nominal_subclass(match[0], SourceFeatureGroup):
            return None
        credentials = match[0].match_credentials(match[1])
        if credentials is None:
            return None
        handle = credential_handle_of(collection, credentials)
        if handle is None:
            return "<pointer>"
        return "<unnamed>" if collection is not None and handle in collection.auto_handles else handle

    def source_bound_handles(self, collection: DataAccessCollection | None) -> set[str]:
        """Named handles a source step binds at match time, recomputed from the matches against `collection`."""
        bound = {
            self._bound_credential_handle(step, collection)
            for step in self.execution_plan
            if isinstance(step, FeatureGroupStep)
        }
        return {h for h in bound if h is not None and h not in RESERVED_HANDLE_NAMES}

    def _stamp_connection_handles(self, steps: Sequence[Step]) -> None:
        """Stamp connection, declared and bound credential handles on every feature group and join step."""
        owner = {u: s for s in steps if isinstance(s, FeatureGroupStep) for u in s.get_uuids()}
        records = {r.token: r.consumers for r in self.planned_records}
        for step in steps:
            if isinstance(step, FeatureGroupStep):
                step.connection_handle, step.connection_explicit = self._connection_for(
                    step.compute_framework, step.features.options
                )
                step.source_connection_handle = self._source_handle(step)
                step.credential_handles = declared_credential_handles(
                    step.feature_group, step.features.options or Options()
                )
                step.features.runtime_parameters = tuple(sorted(runtime_parameter_keys(step.feature_group)))
                bound = self._bound_credential_handle(step, self.data_access_collection)
                step.features.bound_credential_handle = bound
                step.features.credential_handles = (
                    step.credential_handles if bound is None else tuple(sorted({*step.credential_handles, bound}))
                )
            elif isinstance(step, JoinStep):
                consumers = [owner[u] for u in records.get(step.uuid, ()) if u in owner] or [
                    owner[u] for u in step.destination_framework_uuids if u in owner
                ]
                resolved = [self._connection_for(step.destination_framework, c.features.options) for c in consumers]
                handles = {handle for handle, _ in resolved}
                if len(handles) > 1:
                    names = " and ".join(f"'{h}'" for h in sorted(str(h) for h in handles))
                    raise ValueError(f"The consumers of one join use different connections: {names}.")
                if not resolved:
                    resolved = [self._connection_for(step.destination_framework, None)]
                step.connection_handle = resolved[0][0]
                step.connection_explicit = any(explicit for _, explicit in resolved)

    @staticmethod
    def _shared_frame_error(
        graph: Graph, frame_step: Step, consumers: frozenset[UUID], rival_consumers: frozenset[UUID]
    ) -> str:
        nodes = graph.get_nodes()

        def names(uuids: Iterable[UUID]) -> str:
            return " and ".join(sorted({nodes[uuid].feature_group_class.get_class_name() for uuid in uuids}))

        shared = names(u for u in frame_step.get_uuids() if u in nodes)
        first, second = sorted((names(consumers), names(rival_consumers)))
        return (
            f"The consumers {first} and {second} each join {shared} through their own joins, and each group's "
            f"joins would see the other's rows.\n"
            f"Resolution: read {shared} through one consumer group, or declare separate links or groups for each."
        )

    @staticmethod
    def _hopped_requested_error(
        graph: Graph,
        step: FeatureGroupStep,
        reader: FeatureGroupStep,
        join_step: JoinStep,
        consumers_by_token: Mapping[UUID, frozenset[UUID]],
    ) -> str:
        nodes = graph.get_nodes()

        def names(uuids: Iterable[UUID]) -> str:
            return " and ".join(sorted({nodes[uuid].feature_group_class.get_class_name() for uuid in uuids}))

        requested = names(u for u in step.get_uuids() if u in nodes)
        read_by = names(u for u in reader.get_uuids() if u in nodes)
        consumers = names(consumers_by_token[join_step.uuid])
        framework = join_step.destination_framework.__name__
        return (
            f"{requested} is requested, but {read_by} reads it on a frame hopped after the join of {consumers}, "
            f"so it would return the joined rows instead of its own.\n"
            f"Resolution: request {requested} in a separate run, or allow {requested} on {framework}."
        )

    def _anchor_join_consumers_on_destination(
        self, plan: Sequence[TransformFrameworkStep | JoinStep | FeatureGroupStep]
    ) -> None:
        """Anchor a hop-less join consumer's frame lookup on the destination step's frame."""
        fg_steps = [step for step in plan if isinstance(step, FeatureGroupStep)]
        listers_of: dict[tuple[type[ComputeFramework], UUID | None], set[int]] = defaultdict(set)
        for position, other in enumerate(fg_steps):
            for child in other.children_if_root:
                listers_of[(other.compute_framework, child)].add(position)
        records_of: dict[UUID, list[ResolvedJoin]] = defaultdict(list)
        for record in self.planned_records:
            for consumer in record.consumers:
                records_of[consumer].append(record)
        for position, step in enumerate(fg_steps):
            if step.tfs_ids:
                continue
            # A single lister is unambiguous; re-anchoring it would only change the pinned plan shape.
            if len(listers_of.get((step.compute_framework, step.features.any_uuid), set()) - {position}) < 2:
                continue
            step_uuids = step.get_uuids()
            step_records = {id(r): r for uuid in step_uuids for r in records_of.get(uuid, [])}.values()
            anchors = {
                min(dest.get_uuids() & record.destination_uuids)
                for record in step_records
                if record.destination_framework == step.compute_framework
                for dest in fg_steps
                if dest is not step
                and dest.compute_framework == step.compute_framework
                and dest.get_uuids() & record.destination_uuids
            }
            if len(anchors) == 1:
                step.features.any_uuid = next(iter(anchors))

    def add_feature_group_step(
        self,
        queue: "PlannedQueue",
        parent_to_children_mapping: dict[UUID, set[UUID]],
        child_links: dict[UUID, set[LinkFrameworkTrekker]],
        nodes: dict[UUID, NodeProperties] | None = None,
    ) -> list[LinkFrameworkTrekker | FeatureGroupStep]:
        root_parent_children_mapping = self.get_parent_children_mapping(parent_to_children_mapping)
        groups: dict[int, tuple[type[FeatureGroup], set[Feature]]] = {}

        for position, element in enumerate(queue):
            if isinstance(element[0], Link):
                continue

            elif is_nominal_subclass(element[0], FeatureGroup):
                if not isinstance(element[1], set):
                    raise ValueError(f"Element {element} is not a valid element.")
                groups[position] = element

            else:
                raise ValueError(f"Element {element} is not a valid element.")

        # A split reads the steps of its sources, so producers are planned first.
        planned: dict[int, list[FeatureGroupStep]] = {}
        for position in self._producers_first(groups):
            planned[position] = list(
                self.run_feature_group(
                    groups[position],
                    parent_to_children_mapping,
                    child_links,
                    nodes,
                    root_parent_children_mapping=root_parent_children_mapping,
                ).values()
            )

        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep] = []
        for position, element in enumerate(queue):
            if isinstance(element[0], Link):
                pre_execution_plan.append(element)
            else:
                pre_execution_plan.extend(planned[position])
        return pre_execution_plan

    def _producers_first(self, groups: Mapping[int, tuple[type[FeatureGroup], set[Feature]]]) -> list[int]:
        """Queue positions, each after the positions it reads; queue order otherwise and within a cycle."""
        position_of = {f.uuid: position for position, (_, features) in groups.items() for f in features}
        order: list[int] = []
        seen: set[int] = set()
        for start in groups:
            stack: list[tuple[int, bool]] = [(start, False)]
            while stack:
                position, expanded = stack.pop()
                if expanded:
                    order.append(position)
                    continue
                if position in seen:
                    continue
                seen.add(position)
                stack.append((position, True))
                producers = {
                    position_of[parent]
                    for f in groups[position][1]
                    for parent in self._edge_parents.get(f.uuid, ())
                    if parent in position_of
                }
                stack.extend((producer, False) for producer in sorted(producers - seen, reverse=True))
        return order

    def _stamp_option_split_hints(
        self,
        plan: list[JoinStep | FeatureGroupStep],
        parent_to_children_mapping: dict[UUID, set[UUID]],
    ) -> None:
        """Stamp an option-split hint on steps whose ancestors span two option/context buckets of a
        root feature group, computing the differing keys only from the buckets that consumer's own
        ancestors actually intersect, and only when those buckets are not already bridged by a
        resolved Link."""
        candidate_feature_groups = {
            feature_group: buckets for feature_group, buckets in self._option_split_buckets.items() if len(buckets) >= 2
        }
        if not candidate_feature_groups:
            self._option_split_buckets = {}
            self._option_split_keys = {}
            return

        ordered_feature_groups = sorted(candidate_feature_groups, key=lambda fg: fg.get_class_name())

        for step in plan:
            if not isinstance(step, FeatureGroupStep):
                continue

            ancestor_union: set[UUID] = set()
            for uuid in step.features.get_all_feature_ids():
                ancestor_union.update(parent_to_children_mapping.get(uuid, set()))

            for feature_group in ordered_feature_groups:
                buckets = candidate_feature_groups[feature_group]
                intersected_hashes = [f_hash for f_hash, (_, uuids) in buckets.items() if ancestor_union & uuids]
                if len(intersected_hashes) < 2:
                    continue

                unresolved_hashes = self._exclude_link_resolved_buckets(intersected_hashes, buckets)
                if len(unresolved_hashes) < 2:
                    continue

                representatives = [buckets[f_hash][0] for f_hash in unresolved_hashes]
                split_keys = self._option_split_keys.get(feature_group, frozenset())
                differing_keys = self._differing_option_keys(representatives, split_keys)
                if not differing_keys:
                    continue

                step.features.option_split_hint = (feature_group.get_class_name(), differing_keys)
                break

        self._option_split_buckets = {}
        self._option_split_keys = {}

    def _stamp_link_index_columns(
        self,
        plan: list[JoinStep | FeatureGroupStep],
        parent_to_children_mapping: dict[UUID, set[UUID]],
    ) -> None:
        """Stamp link-read columns on the join members and every step upstream of them, which may pass them through."""
        steps_holding: dict[UUID, list[FeatureGroupStep]] = defaultdict(list)
        for plan_step in plan:
            if isinstance(plan_step, FeatureGroupStep):
                for held in plan_step.get_uuids():
                    steps_holding[held].append(plan_step)
        for join_step in plan:
            if not isinstance(join_step, JoinStep):
                continue
            members = join_step.destination_framework_uuids | join_step.source_framework_uuids
            index_columns = frozenset(join_step.link.left_index.index) | frozenset(join_step.link.right_index.index)
            asof_config = join_step.link.asof_config
            if asof_config is not None:
                index_columns = index_columns | frozenset({asof_config.left_time_column, asof_config.right_time_column})

            reached: set[UUID] = set(members)
            stack: list[UUID] = list(members)
            while stack:
                for parent in parent_to_children_mapping.get(stack.pop(), set()) - reached:
                    reached.add(parent)
                    stack.append(parent)

            stamped = {id(step): step for uuid in reached for step in steps_holding.get(uuid, ())}
            for step in stamped.values():
                step.features.link_index_columns = step.features.link_index_columns | index_columns

    def _exclude_link_resolved_buckets(
        self,
        hashes: list[Any],
        buckets: dict[Any, tuple[Feature, set[UUID]]],
    ) -> list[Any]:
        """Collapse the given buckets into connected components bridged by an already-resolved Link
        (``self.planned_records``); one representative hash survives per component. All buckets
        already resolved into a single component means the split caused no actual problem."""
        parent: dict[Any, Any] = {f_hash: f_hash for f_hash in hashes}

        def find(x: Any) -> Any:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: Any, b: Any) -> None:
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                parent[root_a] = root_b

        for record in self.planned_records:
            left_hashes = [f_hash for f_hash in hashes if buckets[f_hash][1] & record.left.uuids]
            right_hashes = [f_hash for f_hash in hashes if buckets[f_hash][1] & record.right.uuids]
            for left_hash in left_hashes:
                for right_hash in right_hashes:
                    union(left_hash, right_hash)

        components: dict[Any, Any] = {}
        for f_hash in hashes:
            components.setdefault(find(f_hash), f_hash)
        return list(components.values())

    def _differing_option_keys(self, representatives: list[Feature], split_keys: frozenset[Any]) -> frozenset[Any]:
        """Option/forwarded-context keys whose value differs across the given representative features, counting a key present in one and absent in another as differing."""
        if len(representatives) < 2:
            return frozenset()

        candidate_keys: set[Any] = set()
        for feature in representatives:
            candidate_keys.update(feature.options.group.keys())
            candidate_keys.update(key for key in split_keys if key in feature.options.context)

        differing_keys: set[Any] = set()
        for key in candidate_keys:
            held: list[tuple[bool, Any]] = []  # (from split context, value)
            for feature in representatives:
                if key in feature.options.group:
                    held.append((False, feature.options.group[key]))
                elif key in split_keys and key in feature.options.context:
                    held.append((True, feature.options.context[key]))
            if len(held) < len(representatives):
                differing_keys.add(key)
                continue
            # A group holder goes first if there is one, so list and tuple are alike only among split context.
            in_context, first = min(held, key=lambda item: item[0])
            # Grouping's dict lookup keeps == values with different hashes apart.
            first_hash = hash(_deep_hashable(first))
            if not all(
                _deep_equal(first, value, sequences_alike=in_context) and hash(_deep_hashable(value)) == first_hash
                for _, value in held
            ):
                differing_keys.add(key)
        return frozenset(differing_keys)

    def add_joinstep(
        self,
        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep],
        link_trekker: LinkTrekker,
        graph: Graph,
    ) -> list[JoinStep | FeatureGroupStep]:
        fw_execution_plan: list[JoinStep | FeatureGroupStep] = []
        child_links = self.invert_link_trekker(link_trekker)
        pre_execution_plan = self._stacks_before_keyed_links(pre_execution_plan, link_trekker)

        owning_steps = self._owning_steps(pre_execution_plan)
        decided: dict[UUID, dict[LinkFrameworkTrekker, list[JoinDecision]]] = {}
        keys_by_link: dict[UUID, list[LinkFrameworkTrekker]] = defaultdict(list)
        for pex in pre_execution_plan:
            if isinstance(pex, tuple):
                keys_by_link[pex[0].uuid].append(pex)
        for pex in pre_execution_plan:
            if isinstance(pex, tuple):
                if pex[0].uuid not in decided:
                    decided[pex[0].uuid] = self.decide_link_joins(
                        keys_by_link[pex[0].uuid],
                        link_trekker,
                        graph,
                        pre_execution_plan,
                        child_links,
                        owning_steps,
                    )
                fw_execution_plan.extend(self._build_decisions(decided[pex[0].uuid][pex]))
            else:
                fw_execution_plan.append(pex)

        fw_execution_plan = self.handle_append_or_union_joinstep(fw_execution_plan)

        self.expand_link_tokens(fw_execution_plan, link_trekker, graph)
        self._raise_on_split_side_and_reader(fw_execution_plan, link_trekker)

        return fw_execution_plan

    def _raise_on_split_side_and_reader(
        self, plan: list[JoinStep | FeatureGroupStep], link_trekker: LinkTrekker
    ) -> None:
        """Refuse calls split from one option group of which one is a join side and another waits for that link."""
        if not self._split_group_of:
            return
        readers: dict[UUID, set[UUID]] = defaultdict(set)
        for link_fw, children in link_trekker.data.items():
            readers[link_fw[0].uuid] |= children
        owner = {u: s for s in plan if isinstance(s, FeatureGroupStep) for u in s.get_uuids()}
        for record in self.planned_records:
            sides = {
                self._split_group_of[u]
                for u in record.destination_uuids | record.source_uuids
                if u in self._split_group_of
            }
            if not sides:
                continue
            refused = {
                format_feature_group_class(owner[u].feature_group)
                for u in readers[record.link_uuid]
                if u in owner and self._split_group_of.get(u) in sides
            }
            if refused:
                raise ValueError(_join_cycle_error(min(refused)))

    @staticmethod
    def _stacks_before_keyed_links(
        plan: list[LinkFrameworkTrekker | FeatureGroupStep], link_trekker: LinkTrekker
    ) -> list[LinkFrameworkTrekker | FeatureGroupStep]:
        """Move each stack before the first keyed link it shares a reader with; another reader may have queued that one."""
        stacking = (JoinType.APPEND, JoinType.UNION)
        ordered: list[LinkFrameworkTrekker | FeatureGroupStep] = []
        for entry in plan:
            position = len(ordered)
            if isinstance(entry, tuple) and entry[0].jointype in stacking:
                readers = link_trekker.data.get(entry, set())
                position = next(
                    (
                        i
                        for i, other in enumerate(ordered)
                        if isinstance(other, tuple)
                        and other[0].jointype not in stacking
                        and readers & link_trekker.data.get(other, set())
                    ),
                    position,
                )
            ordered.insert(position, entry)
        return ordered

    def expand_link_tokens(
        self, fw_execution_plan: list[JoinStep | FeatureGroupStep], link_trekker: LinkTrekker, graph: Graph
    ) -> None:
        """Replace each waited-on link uuid with its JoinSteps; a consumer step keeps only the joins recording it."""
        consumers_by_token: dict[UUID, frozenset[UUID]] = {r.token: r.consumers for r in self.planned_records}
        links_by_uuid: dict[UUID, Link] = {trekker[0].uuid: trekker[0] for trekker in link_trekker.data}

        joinstep_uuids: dict[UUID, set[UUID]] = defaultdict(set)
        for step in fw_execution_plan:
            if isinstance(step, JoinStep):
                joinstep_uuids[step.link.uuid].add(step.uuid)

        # The planned steps are a source of link uuids of their own, and handle_append_or_union_joinstep waits on them.
        link_uuids = set(links_by_uuid) | set(link_trekker.order) | set(joinstep_uuids)

        # Collected first: a raise on a later step must not leave a half expanded plan behind.
        expansions: list[tuple[JoinStep | FeatureGroupStep, set[UUID], set[UUID]]] = []
        for step in fw_execution_plan:
            required_links = step.required_uuids & link_uuids
            if not required_links:
                continue

            expanded: set[UUID] = set()
            for link_uuid in required_links:
                produced = joinstep_uuids.get(link_uuid)
                if not produced:
                    raise ValueError(self._no_joinstep_for_link_error(links_by_uuid.get(link_uuid, link_uuid), graph))
                own = (
                    {t for t in produced if consumers_by_token.get(t, frozenset()) & step.get_uuids()}
                    if isinstance(step, FeatureGroupStep)
                    else set()
                )
                expanded.update(own or produced)

            # A step must never wait for a token it produces itself.
            expansions.append((step, required_links, expanded - step.get_uuids()))

        for step, required_links, expanded in expansions:
            step.required_uuids.difference_update(required_links)
            step.required_uuids.update(expanded)

    @staticmethod
    def _discriminator_miss_lines(link: Link, graph: Graph) -> list[str]:
        """One line per side whose discriminator matches no node of that side's feature group."""
        lines: list[str] = []
        for side, group, discriminator in (
            ("left", link.left_feature_group, link.left_discriminator),
            ("right", link.right_feature_group, link.right_discriminator),
        ):
            if discriminator is None:
                continue
            nodes = [n for n in graph.nodes.values() if is_nominal_subclass(n.feature_group_class, group)]
            if any(Link.matches_discriminator(discriminator, n.feature.options) for n in nodes):
                continue
            seen: set[str] = set()
            for node in nodes:
                options = node.feature.options
                values = {key: options.get(key) if key in options else "<missing>" for key in discriminator}
                seen.add(f"{Link._masked_discriminator(values)} (keys: {sorted(map(str, options.keys()))})")
            name = group.get_class_name()
            lines.append(
                f"{side}_discriminator {Link._masked_discriminator(discriminator)} matched no {name} node; "
                f"options seen on {name} nodes: {', '.join(sorted(seen)) or 'none'}"
            )
        return lines

    @staticmethod
    def _no_joinstep_for_link_error(link: Link | UUID, graph: Graph) -> str:
        """A link a step waits for that planned no join step is a configuration problem, not a bug."""
        miss_lines = ExecutionPlan._discriminator_miss_lines(link, graph) if isinstance(link, Link) else []
        return (
            f"No join step was planned for a link that a step of the plan waits for: {link}\n"
            + "".join(f"{line}\n" for line in miss_lines)
            + "Possible causes:\n"
            "  - The left_discriminator or right_discriminator values match none of the features' options.\n"
            "  - The left compute framework of the link is not the compute framework of the child feature.\n"
            "Resolution: align the discriminator values with the options you set on the features, and declare "
            "the link on the compute framework the child is computed in.\n"
            f"If neither applies, please report this issue at {REPORT_URL} with the full traceback."
        )

    @staticmethod
    def _shares_graph_ancestor(uuid_a: UUID, uuid_b: UUID, graph: Graph) -> bool:
        """Whether two parents' full transitive ancestor closures (already computed by
        Graph.set_all_parents_for_each_child) intersect."""
        closure_a = {uuid_a} | graph.parent_to_children_mapping.get(uuid_a, set())
        closure_b = {uuid_b} | graph.parent_to_children_mapping.get(uuid_b, set())
        return bool(closure_a & closure_b)

    @staticmethod
    def _join_adjacency(join_steps: Collection[JoinStep]) -> dict[UUID, set[UUID]]:
        """Feature uuid to the uuids it is joined with through a JoinStep's sides and carriers."""
        adjacency: dict[UUID, set[UUID]] = defaultdict(set)
        for js in join_steps:
            for dest_uuid in js.destination_framework_uuids:
                adjacency[dest_uuid].update(js.source_framework_uuids)
            for src_uuid in js.source_framework_uuids:
                adjacency[src_uuid].update(js.destination_framework_uuids)
            for carrier in js.carriers:
                adjacency[carrier].update(js.destination_framework_uuids | js.source_framework_uuids)
                for side_uuid in js.destination_framework_uuids | js.source_framework_uuids:
                    adjacency[side_uuid].add(carrier)
        return adjacency

    @staticmethod
    def _parents_linked_by_join(
        uuid_a: UUID,
        uuid_b: UUID,
        adjacency: dict[UUID, set[UUID]],
        graph: Graph,
        memo: _LineageMemo | None = None,
    ) -> bool:
        """Whether two parents are linked, directly or transitively, via JoinSteps' genuine sides, in either order.
        Sides widen only through same-framework ancestors."""
        if uuid_a == uuid_b:
            return True

        starts = ExecutionPlan._same_framework_lineage(uuid_a, graph, memo)
        targets = ExecutionPlan._same_framework_lineage(uuid_b, graph, memo)

        # Test join neighbours before dropping visited ones, so a target that is also a start still counts.
        visited = set(starts)
        frontier = set(starts)
        while frontier:
            reached = set().union(*(adjacency.get(node, set()) for node in frontier))
            if reached & targets:
                return True
            frontier = reached - visited
            visited |= frontier
        return False

    @staticmethod
    def _same_framework_lineage(
        uuid: UUID,
        graph: Graph,
        memo: _LineageMemo | None = None,
    ) -> set[UUID]:
        """`uuid` plus its ancestors reachable without crossing a compute-framework change."""
        if memo is not None and uuid in memo.lineages:
            return memo.lineages[uuid]
        local_memo = memo if memo is not None else _LineageMemo()
        lineage = same_framework_lineage(uuid, graph, local_memo.edge_parents(graph), local_memo.direct_parents)
        if memo is not None:
            memo.lineages[uuid] = lineage
        return lineage

    def _variant_conflict(
        self, feature_a: Feature, feature_b: Feature
    ) -> tuple[Feature, Feature, frozenset[Any]] | None:
        """Two same-name features differing in data type or scoped option values, else None."""
        if feature_a.name != feature_b.name:
            return None
        split_keys = feature_a.options.split_context_keys | feature_b.options.split_context_keys
        option_keys = self._differing_option_keys([feature_a, feature_b], split_keys)
        if feature_a.data_type != feature_b.data_type or option_keys:
            return feature_a, feature_b, option_keys
        return None

    @staticmethod
    def direct_ancestors(uuid: UUID, ancestors_of: dict[UUID, set[UUID]]) -> set[UUID]:
        """Transitive reduction of uuid's ancestors; assumes a transitively closed mapping."""
        return _direct_ancestors(uuid, ancestors_of)

    def _split_by_sources(
        self,
        features: set[Feature],
        parent_to_children_mapping: dict[UUID, set[UUID]],
        nodes: dict[UUID, NodeProperties],
    ) -> list[set[Feature]]:
        """Bucket features so that one call holds only features reading the same sources through the same links."""
        by_uuid = {f.uuid: f for f in features}
        members = {uuid: f for uuid, f in by_uuid.items() if self._edge_parents.get(uuid)}
        if len(members) < 2:
            return [features]

        # Members without inputs run together, so they are one source, except a column that exists in two versions.
        rootless = {uuid: str(f.name) for uuid, f in by_uuid.items() if uuid not in members}
        versions = Counter(rootless.values())
        call_of = {uuid: -1 for uuid, name in rootless.items() if versions[name] == 1}
        calls = self._pack_calls(members, call_of, parent_to_children_mapping, nodes)
        self._raise_on_ambiguous_file_column(calls, nodes)
        self._hand_out_tied(calls, call_of, by_uuid, members, parent_to_children_mapping, nodes)
        if len(calls) > 1:
            group_uuid = calls[0].members[0].uuid
            for call in calls:
                self._split_group_of.update((f.uuid, group_uuid) for f in call.members)
        return [set(call.members) for call in calls]

    def _pack_calls(
        self,
        members: dict[UUID, Feature],
        call_of: dict[UUID, int],
        parent_to_children_mapping: dict[UUID, set[UUID]],
        nodes: dict[UUID, NodeProperties],
    ) -> list[_SourceCall]:
        """Pack the members with inputs greedily, siblings' ancestors first; notes each member's call in call_of."""
        edges = self._edge_parents
        calls: list[_SourceCall] = []
        calls_of: dict[frozenset[Any], list[_SourceCall]] = defaultdict(list)

        all_links: set[UUID] = set().union(*self._links_of.values())

        def sources(uuid: UUID) -> frozenset[Any]:
            return self._row_sources(edges[uuid], nodes, call_of) | self._links_read(uuid, nodes)

        def place(feature: Feature, needed: frozenset[Any], foreign: list[UUID], may_open: bool) -> None:
            inputs = self._input_steps([feature.uuid, *foreign], members, nodes)
            own_inputs: dict[str, set[UUID]] = defaultdict(set)
            for parent in edges[feature.uuid]:
                if nodes[parent].feature_group_class is nodes[feature.uuid].feature_group_class:
                    own_inputs[str(nodes[parent].feature.name)].add(parent)
            # A feature that joins a call for its filter column may read fewer links than that call.
            fitting = calls_of[needed] if may_open else [c for c in calls if needed <= c.sources <= needed | all_links]
            call = next((c for c in fitting if c.takes(feature, inputs, own_inputs)), None)
            if call is None:
                if not may_open:
                    raise ValueError(self._unfiltered_call_error(feature, foreign, nodes))
                call = _SourceCall(len(calls), needed)
                calls.append(call)
                calls_of[needed].append(call)
            call.members.append(feature)
            call.inputs.update(inputs)
            call.outputs[str(feature.name)].add(feature.uuid)
            for name, read in own_inputs.items():
                call.own_inputs[name] |= read
            call_of[feature.uuid] = call.position

        def order(feature: Feature) -> tuple[int, tuple[str, str, str, str]]:
            return len(parent_to_children_mapping.get(feature.uuid, set()) & members.keys()), _member_order(feature)

        # A feature filtered by a column it cannot make joins a call that the others have opened.
        later: list[tuple[Feature, frozenset[Any], list[UUID]]] = []
        for feature in sorted(members.values(), key=order):
            own = sources(feature.uuid)
            foreign = self._foreign_filter_columns(feature, members, nodes)
            needed = own.union(*(sources(column) for column in foreign))
            if needed == own:
                place(feature, needed, foreign, True)
            else:
                later.append((feature, needed, foreign))
        for feature, needed, foreign in later:
            place(feature, needed, foreign, False)
        return calls

    def _links_read(self, uuid: UUID, nodes: dict[UUID, NodeProperties]) -> set[UUID]:
        """The links whose joined rows the feature takes, its own and those of the steps on its way up."""
        found: set[UUID] = set()
        seen: set[UUID] = set()
        todo = [uuid]
        while todo:
            read = todo.pop()
            if read in seen:
                continue
            seen.add(read)
            found |= self._links_of.get(read, set())
            todo += [p for p in self._edge_parents.get(read, ()) if not nodes[p].feature_group_class.replaces_rows()]
        return found

    def _row_sources(
        self, uuids: Iterable[UUID], nodes: dict[UUID, NodeProperties], call_of: Mapping[UUID, int] | None = None
    ) -> frozenset[Any]:
        """The steps whose rows the features take: the first root or row-replacing step on each way up."""
        index = self._feature_set_index()
        found: set[Any] = set()
        seen: set[UUID] = set()
        todo = list(uuids)
        while todo:
            uuid = todo.pop()
            if uuid in seen:
                continue
            seen.add(uuid)
            parents = self._edge_parents.get(uuid)
            if parents and not nodes[uuid].feature_group_class.replaces_rows():
                todo.extend(parents)
            elif call_of is not None and uuid in call_of:
                found.add(("call", call_of[uuid]))
            else:
                found.add(index[uuid][-1] if uuid in index else uuid)
        return frozenset(found)

    def _foreign_filter_columns(
        self, feature: Feature, members: Mapping[UUID, Feature], nodes: dict[UUID, NodeProperties]
    ) -> list[UUID]:
        """The feature's filter columns that read an input name the feature does not read."""

        def input_names(uuid: UUID) -> set[str]:
            return {str(nodes[parent].feature.name) for parent in self._edge_parents[uuid]}

        read = input_names(feature.uuid)
        return sorted(
            uuid
            for uuid in self._filter_columns.get(feature.uuid, ())
            if uuid in members and not input_names(uuid) <= read
        )

    def _input_steps(
        self, readers: list[UUID], members: Mapping[UUID, Feature], nodes: dict[UUID, NodeProperties]
    ) -> dict[str, set[Any]]:
        """Input name to producing steps, including the inputs of non-replacing siblings the readers read."""
        index = self._feature_set_index()
        found: dict[str, set[Any]] = defaultdict(set)
        seen: set[UUID] = set()
        todo = list(readers)
        while todo:
            reader = todo.pop()
            if reader in seen:
                continue
            seen.add(reader)
            for parent in self._edge_parents[reader]:
                if parent in members and not nodes[parent].feature_group_class.replaces_rows():
                    todo.append(parent)
                if reader in readers or parent not in members:
                    step = index[parent][-1] if parent in index and parent not in members else parent
                    found[str(nodes[parent].feature.name)].add(step)
        return found

    def _hand_out_tied(
        self,
        calls: list[_SourceCall],
        call_of: Mapping[UUID, int],
        by_uuid: Mapping[UUID, Feature],
        members: Mapping[UUID, Feature],
        parent_to_children_mapping: dict[UUID, set[UUID]],
        nodes: dict[UUID, NodeProperties],
    ) -> None:
        """Give every call the filter columns and keys of its features and place the features without inputs."""
        tied = {u for host in by_uuid for u in (*self._filter_columns.get(host, ()), *self._link_keys.get(host, ()))}
        loose = {uuid: f for uuid, f in by_uuid.items() if uuid not in members}
        # A call in which every member reads a sibling gets its keys from that sibling.
        siblings_only = [
            all(parent_to_children_mapping.get(f.uuid, set()) & members.keys() for f in call.members) for call in calls
        ]
        for uuid in [uuid for uuid in loose if uuid not in tied]:
            calls[0].members.append(loose.pop(uuid))

        for call, reads_siblings in zip(calls, siblings_only):
            held = list(call.members)
            for host in sorted(call.members, key=_member_order):
                wanted = set(self._filter_columns.get(host.uuid, ()))
                if not reads_siblings:
                    wanted.update(
                        key
                        for key in self._link_keys.get(host.uuid, ())
                        if key not in members
                        or self._row_sources(self._edge_parents[key], nodes, call_of) <= call.sources
                    )
                for feature in sorted((by_uuid[u] for u in wanted if u in by_uuid), key=_member_order):
                    if any(_holds_column(member, feature) for member in held):
                        continue
                    held.append(feature)
                    if loose.pop(feature.uuid, None) is None:
                        feature = self._copy_member(feature, nodes)
                    call.members.append(feature)
                    if len(calls) > 1:
                        self._handed_out.add(feature.uuid)
        calls[0].members.extend(loose.values())
        self._raise_on_unreachable_made_key(calls, siblings_only, by_uuid, members, nodes)

    def _raise_on_unreachable_made_key(
        self,
        calls: list[_SourceCall],
        siblings_only: list[bool],
        by_uuid: Mapping[UUID, Feature],
        members: Mapping[UUID, Feature],
        nodes: dict[UUID, NodeProperties],
    ) -> None:
        """Refuse a made link key that no call holds with a feature needing it: the join would read a raw column."""
        targets = {u for host in by_uuid for u in self._link_keys.get(host, ())}
        unrequested = (f for u, f in members.items() if u in targets and not f.initial_requested_data)
        for key in sorted(unrequested, key=_member_order):
            hosts = {u for u in by_uuid if key.uuid in self._link_keys.get(u, ())}
            needing: list[Feature] = []
            for call, reads_siblings in zip(calls, siblings_only):
                held_hosts = [f for f in call.members if f.uuid in hosts]
                if held_hosts and any(f.name == key.name for f in call.members):
                    break
                # A call reading the group's own key already has the made column.
                if not reads_siblings and str(key.name) not in call.own_inputs:
                    needing.extend(held_hosts)
            else:
                if needing:
                    group = nodes[key.uuid].feature_group_class.get_class_name()
                    host = min(needing, key=_member_order)
                    raise ValueError(
                        f"{group} makes the link key '{key.name}' from other sources than '{host.name}', which a "
                        f"link joins on it, so no call can hold both. Make the key and the feature from the same "
                        f"sources, or put the key in its own feature group."
                    )

    def _copy_member(self, feature: Feature, nodes: dict[UUID, NodeProperties]) -> Feature:
        """An unrequested copy of a filter column or key for one more call."""
        made = copy(feature)
        made.uuid = uuid4()
        made.initial_requested_data = False
        nodes[made.uuid] = NodeProperties(made, nodes[feature.uuid].feature_group_class)
        self._copy_origin[made.uuid] = self._copy_origin.get(feature.uuid, feature.uuid)
        return made

    @staticmethod
    def _unfiltered_call_error(feature: Feature, columns: list[UUID], nodes: dict[UUID, NodeProperties]) -> str:
        group = format_feature_group_class(nodes[feature.uuid].feature_group_class)
        names = ", ".join(sorted(f"'{nodes[uuid].feature.name}'" for uuid in columns))
        return (
            f"'{group}' cannot apply the global filter to feature '{feature.name}': filter column {names} reads "
            "sources that no call of the feature has. Request the features in separate runs, "
            "or filter a root column instead."
        )

    def _raise_on_ambiguous_file_column(self, calls: list[_SourceCall], nodes: dict[UUID, NodeProperties]) -> None:
        """Refuse a file column read directly by one call while another joins that file with one of its class."""
        group = nodes[calls[0].members[0].uuid].feature_group_class
        if len(calls) < 2 or group.replaces_rows():
            return

        edges, index = self._edge_parents, self._feature_set_index()

        def column(uuid: UUID) -> tuple[type[FeatureGroup], str]:
            return nodes[uuid].feature_group_class, str(nodes[uuid].feature.name)

        def ancestors(uuids: set[UUID]) -> set[UUID]:
            found: set[UUID] = set()
            todo = list(uuids)
            while todo:
                new = edges.get(todo.pop(), set()) - found
                found |= new
                todo.extend(new)
            return found

        inputs = [{p for f in call.members for p in edges[f.uuid]} for call in calls]
        raw = [{p for p in read if not edges.get(p) and p in index} for read in inputs]
        below = [ancestors(read) for read in inputs]
        everywhere = set().union(*raw)
        steps_of_column: dict[tuple[type[FeatureGroup], str], set[int]] = defaultdict(set)
        for uuid in everywhere:
            steps_of_column[column(uuid)].add(index[uuid][-1])

        for i, call in enumerate(calls):
            steps_of_class: dict[type[FeatureGroup], set[int]] = defaultdict(set)
            for uuid in everywhere | below[i]:
                if uuid in index and index[uuid][-1] in call.sources:
                    steps_of_class[nodes[uuid].feature_group_class].add(index[uuid][-1])
            for j, read in enumerate(raw):
                if i == j:
                    continue
                for uuid in sorted(read, key=lambda u: str(nodes[u].feature.name)):
                    source, name = column(uuid)
                    if index[uuid][-1] not in call.sources or len(steps_of_class[source]) < 2:
                        continue
                    twins = steps_of_column[(source, name)] & call.sources
                    if len(twins) > 1 or (uuid in below[i] and uuid in below[j]):
                        raise ValueError(
                            f"'{format_feature_group_class(group)}' reads column '{name}' of "
                            f"'{format_feature_group_class(source)}' directly in one call, while another call joins "
                            "that file with another one of the same class, so the column is ambiguous there. "
                            "Resolution: read each file through its own feature group, "
                            "or request the features in separate runs."
                        )

    @staticmethod
    def _conflicting_variants_error(
        ep: FeatureGroupStep,
        source: type[FeatureGroup],
        feature_a: Feature,
        feature_b: Feature,
        option_keys: frozenset[Any],
    ) -> str:
        """One consumer reads one name from two unbound variants of the same source feature group."""
        differences = []
        if option_keys:
            differences.append(f"options {sorted(str(key) for key in option_keys)}")
        if feature_a.data_type != feature_b.data_type:
            differences.append(f"data types {sorted([str(feature_a.data_type), str(feature_b.data_type)])}")
        return (
            f"'{format_feature_group_class(ep.feature_group)}' reads feature '{feature_a.name}' from two steps of "
            f"'{format_feature_group_class(source)}' that differ in {' and '.join(differences)}. "
            "Only one of the two steps can be bound, so one variant's values would be read for both. "
            "Request the input once with the same options and data type."
        )

    @staticmethod
    def _filtered_name(step: FeatureGroupStep) -> str:
        """The step's feature a filter names, else its first feature."""
        names = sorted(str(f.name) for f in step.features.features)
        filter_names = {f.name for f in step.features.filters or ()}
        return next((n for n in names if n in filter_names), names[0])

    @staticmethod
    def _split_frame_error(
        ep: FeatureGroupStep,
        first: tuple[str, type[FeatureGroup]],
        second: tuple[str, type[FeatureGroup]],
        linked: bool = False,
        filtered: str | None = None,
    ) -> str:
        """Error for a consumer reading inputs from two different frames."""
        if filtered is not None:
            return (
                f"'{format_feature_group_class(ep.feature_group)}' reads '{first[0]}' "
                f"('{format_feature_group_class(first[1])}') and '{second[0]}' "
                f"('{format_feature_group_class(second[1])}'), which are on different frames: "
                f"a filter on '{filtered}' eliminates rows, so '{filtered}' is computed on its own frame.\n"
                + (
                    f"Name '{filtered}' on the left side of the Link, "
                    "filter the root column instead, or filter the consumer instead of its input."
                    if linked
                    else "Filter the root column instead, filter the consumer instead of its input, "
                    "or join the two with a Link."
                )
            )
        head = (
            f"'{format_feature_group_class(ep.feature_group)}' reads '{first[0]}' "
            f"('{format_feature_group_class(first[1])}') and '{second[0]}' "
            f"('{format_feature_group_class(second[1])}'), which are on different frames "
            "(a replaces_rows() group's output lives on its own frame).\n"
        )
        if first[1] is second[1]:
            return (
                head + f"Both are steps of the replaces_rows() group '{format_feature_group_class(first[1])}'; "
                "split the logic into separate feature groups and join them with a Link."
            )
        if linked:
            return head + (
                "A Link already joins these groups, but the replaces_rows() frame lacks the link key; "
                "expose the needed column as a feature of the replaces_rows() group."
            )
        return head + (
            "Join them with a Link, for example:\n"
            "    from mloda.user import Link, JoinSpec\n\n"
            f'    Link.inner(JoinSpec({first[1].get_class_name()}, "key"), '
            f'JoinSpec({second[1].get_class_name()}, "key"))\n'
            "or expose the needed column as a feature of the replaces_rows() group."
        )

    @staticmethod
    def _conflicting_transform_hops_error(
        ep: FeatureGroupStep,
        first_hop: TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent,
        second_hop: TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent,
        further_hops: list[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent],
    ) -> str:
        """A FeatureGroupStep can only bind one incoming source; two distinct, unlinked ones is a
        missing-Link configuration problem, not a bug."""
        split_text = option_split_paragraph(ep.features.option_split_hint)
        feature_name = format_feature_group_class(ep.feature_group)

        hops = [first_hop, second_hop, *further_hops]
        step_counts: dict[type[FeatureGroup], int] = {}
        for hop in hops:
            step_counts[hop.from_feature_group] = step_counts.get(hop.from_feature_group, 0) + 1
        source_texts = [
            f"'{format_feature_group_class(group)}'" + (f" ({count} separate steps)" if count > 1 else "")
            for group, count in step_counts.items()
        ]
        sources_text = " and ".join(source_texts)

        hint = ep.features.option_split_hint
        hinted_class_name = hint[0] if hint is not None else None
        repeated_paragraph = ""
        for group, count in step_counts.items():
            if count > 1 and group.get_class_name() != hinted_class_name:
                repeated_paragraph += (
                    f"\n'{format_feature_group_class(group)}' ran as separate steps because its requests differ in "
                    "data type, compute framework, or source, or read differing variants of one input. "
                    "Align those requests so one step serves them all.\n"
                )

        example_groups = list(step_counts)
        first_class_name = example_groups[0].get_class_name()
        second_class_name = example_groups[1].get_class_name() if len(example_groups) > 1 else first_class_name
        link_options = ""
        if first_class_name != second_class_name:
            link_options = f"""
Option 1: Explicit JoinSpec (works with any feature group):
    from mloda.user import Link, JoinSpec

    links = {{
        Link.inner(
            JoinSpec({first_class_name}, "shared_column"),
            JoinSpec({second_class_name}, "shared_column"),
        )
    }}

Option 2: Shorthand via index_columns() (requires feature groups to define index_columns()):
    from mloda.user import Link

    links = {{
        Link.inner_on({first_class_name}, {second_class_name})
    }}
"""
        elif first_class_name == hinted_class_name:
            link_options = f"""
Option 1: Explicit JoinSpec (works with any feature group):
    from mloda.user import Link, JoinSpec

    links = {{
        Link.inner(
            JoinSpec({first_class_name}, "shared_column"),
            JoinSpec({second_class_name}, "shared_column"),
            left_discriminator={{"option_key": "left_value"}},
            right_discriminator={{"option_key": "right_value"}},
        )
    }}
"""

        return f"""
Feature group '{feature_name}' depends on parents from {len(hops)} unlinked sources (missing Links): {sources_text}.
{split_text}{repeated_paragraph}
When a feature depends on multiple input features from different sources, you must provide explicit
Links to specify how to merge them. Without Links, the framework cannot determine how to combine the
data, and only one of the sources would ever be read. A parent counts as reaching a join side only
through ancestors on its own compute framework, not through a compute-framework hop.
{link_options}
Available join types:
- Link.inner(left, right)    - Keep only matching rows from both sides
- Link.left(left, right)     - Keep all rows from left, matching from right
- Link.right(left, right)    - Keep all rows from right, matching from left
- Link.outer(left, right)    - Keep all rows from both sides
- Link.inner_on(left, right) - Shorthand using index_columns() definitions
""".strip()

    @staticmethod
    def _step_waits_for(
        start: UUID,
        goal: UUID,
        steps_by_uuid: Mapping[UUID, Step],
        producer_of: Mapping[UUID, UUID],
        known_clear: set[UUID] | None = None,
    ) -> bool:
        """Walks live wait sets; steps already known not to reach the goal are skipped and extended on False."""
        clear = known_clear if known_clear is not None else set()
        if start in clear:
            return False
        stack, visited = [start], {start}
        while stack:
            step = steps_by_uuid[stack.pop()]
            if step.uuid == goal:
                return True
            for token in step.get_wait_uuids():
                owner = producer_of.get(token)
                if owner is not None and owner not in visited and owner not in clear:
                    visited.add(owner)
                    stack.append(owner)
        clear |= visited
        return False

    @staticmethod
    def _join_content_key(join: JoinStep, graph: Graph) -> tuple[str, ...]:
        """Order key of a join from its link, frameworks and member classes, equal across interpreters."""
        nodes = graph.get_nodes()

        def members(uuids: set[UUID]) -> str:
            return ",".join(
                sorted(
                    f"{nodes[u].feature_group_class.__module__}:{nodes[u].feature_group_class.__qualname__}:{nodes[u].feature.name}:{stable_text(nodes[u].feature.options)}"
                    for u in uuids
                    if u in nodes
                )
            )

        key = trekker_content_key((join.link, join.destination_framework, join.source_framework))
        return key + (members(join.destination_framework_uuids), members(join.source_framework_uuids))

    def _order_joins_sharing_consumers(self, plan: Sequence[Step], graph: Graph) -> set[UUID]:
        """Chain joins that feed one consumer in a content based order, and make each consumer wait on all of them.

        Returns the destinations of joins whose merged frame a later join sharing the source reads back.
        """
        steps_by_uuid = {step.uuid: step for step in plan}
        producer_of = {token: step.uuid for step in plan for token in step.get_uuids()}
        joins = [step for step in plan if isinstance(step, JoinStep)]
        consumers_by_token = {r.token: r.consumers for r in self.planned_records}
        groups = JoinStepCollection.groups_sharing_consumers(joins, consumers_by_token)

        def waits(waiter: Step, awaited: Step) -> bool:
            return self._step_waits_for(waiter.uuid, awaited.uuid, steps_by_uuid, producer_of)

        destinations: set[UUID] = set()
        for group in groups:
            if len(group) > 1:
                kept = frozenset().union(*(consumers_by_token[join.uuid] for join in group))
                for join in group:
                    join.keep_alive = kept
            remaining = sorted(group, key=lambda join: self._join_content_key(join, graph))
            ordered: list[JoinStep] = []
            while remaining:
                chosen = next(
                    (j for j in remaining if not any(waits(j, other) for other in remaining if other is not j)),
                    remaining[0],
                )
                remaining.remove(chosen)
                ordered.append(chosen)
            for earlier, later in zip(ordered, ordered[1:]):
                if not waits(later, earlier) and not waits(earlier, later):
                    later.required_uuids.add(earlier.uuid)
                if earlier.source_framework_uuids & later.source_framework_uuids:
                    destinations |= earlier.destination_framework_uuids

        group_of_consumer: dict[UUID, int] = {}
        for index, group in enumerate(groups):
            for join in group:
                for consumer in consumers_by_token[join.uuid]:
                    group_of_consumer[consumer] = index
        for step in plan:
            if not isinstance(step, FeatureGroupStep):
                continue
            for index in sorted({group_of_consumer[u] for u in step.get_uuids() if u in group_of_consumer}):
                for join in groups[index]:
                    if join.uuid not in step.required_uuids and not waits(join, step):
                        step.required_uuids.add(join.uuid)
        return destinations

    def _order_hop_after_same_framework_parent(
        self,
        consumer: FeatureGroupStep,
        hop: TransformFrameworkStep,
        parent: UUID,
        plan: Sequence[Step],
        steps_by_uuid: Mapping[UUID, Step],
        owning_step_of: dict[UUID, UUID],
        graph: Graph,
        memo: _LineageMemo,
        join_steps: set[JoinStep],
    ) -> str | tuple[TransformFrameworkStep, str] | None:
        """Order the upstream hop copying `parent`'s frame after it; an error text if none can, or a mirror hop to redirect to."""
        nodes = graph.get_nodes()
        consumer_name = format_feature_group_class(consumer.feature_group)
        parent_name = format_feature_group_class(nodes[parent].feature_group_class)
        hop_name = format_feature_group_class(hop.from_feature_group)

        def error(cause: str) -> str:
            return (
                f"'{consumer_name}' reads '{parent_name}' on {consumer.compute_framework.get_class_name()} and "
                f"'{hop_name}' through a hop from {hop.from_framework.get_class_name()}, but {cause} "
                "Compute the inputs on one compute framework."
            )

        parent_owners = {owning_step_of.get(u, u) for u in self._same_framework_lineage(parent, graph, memo)}
        targets: list[TransformFrameworkStep] = []
        seen: set[UUID] = set()
        frontier = [hop]
        while frontier:
            current = frontier.pop()
            source = steps_by_uuid.get(current.source_step_uuid) if current.source_step_uuid else None
            if not isinstance(source, FeatureGroupStep):
                continue
            lineage_hops = set(source.tfs_ids)
            for member in source.get_uuids():
                for ancestor in self._same_framework_lineage(member, graph, memo):
                    ancestor_step = steps_by_uuid.get(owning_step_of.get(ancestor, ancestor))
                    if isinstance(ancestor_step, FeatureGroupStep) and not ancestor_step.own_frame:
                        lineage_hops |= ancestor_step.tfs_ids
            for hop_uuid in sorted(lineage_hops, key=str):
                upstream = steps_by_uuid.get(hop_uuid)
                if not isinstance(upstream, TransformFrameworkStep) or upstream.link_id is not None:
                    continue
                if upstream.uuid in seen:
                    continue
                seen.add(upstream.uuid)
                lineage_owners = {
                    owning_step_of.get(u, u)
                    for req in upstream.required_uuids
                    for u in self._same_framework_lineage(req, graph, memo)
                }
                if upstream.from_framework == consumer.compute_framework and lineage_owners & parent_owners:
                    targets.append(upstream)
                else:
                    frontier.append(upstream)

        joined = any(js.reads_join_frame(consumer.required_uuids) for js in join_steps)
        producer_of = {token: step.uuid for step in plan for token in step.get_uuids()}

        if not targets:
            hop_owners = {
                owning_step_of.get(u, u)
                for req in hop.required_uuids
                for u in self._same_framework_lineage(req, graph, memo)
            }
            mirrors: dict[UUID, TransformFrameworkStep] = {}
            for owner in parent_owners:
                owner_step = steps_by_uuid.get(owner)
                if not isinstance(owner_step, FeatureGroupStep):
                    continue
                for hop_uuid in owner_step.tfs_ids:
                    cand = steps_by_uuid.get(hop_uuid)
                    if (
                        isinstance(cand, TransformFrameworkStep)
                        and cand is not hop
                        and cand.link_id is None
                        and cand.from_framework == hop.from_framework
                        and cand.to_framework == consumer.compute_framework
                        and hop_owners
                        & {
                            owning_step_of.get(u, u)
                            for req in cand.required_uuids
                            for u in self._same_framework_lineage(req, graph, memo)
                        }
                    ):
                        mirrors[cand.uuid] = cand
            if len(mirrors) != 1 and joined:
                return None
            if len(mirrors) != 1:
                return error(
                    f"'{parent_name}' and the hopped frame live in two separate "
                    f"{consumer.compute_framework.get_class_name()} frames that nothing merges."
                )
            mirror = next(iter(mirrors.values()))
            dropped_starts = {owning_step_of.get(u, u) for u in hop.required_uuids}
            if hop.source_step_uuid is not None:
                dropped_starts.add(hop.source_step_uuid)
            if any(self._step_waits_for(start, mirror.uuid, steps_by_uuid, producer_of) for start in dropped_starts):
                if joined:
                    return None
                return error(f"'{parent_name}' itself depends on that hop, so it cannot be ordered before it.")
            return mirror, error(
                f"'{parent_name}' and the hopped frame live in two separate "
                f"{consumer.compute_framework.get_class_name()} frames that nothing merges."
            )

        def waits_for(start: UUID, goal: UUID) -> bool:
            return self._step_waits_for(start, goal, steps_by_uuid, producer_of)

        parent_step = owning_step_of.get(parent, parent)
        for target in targets:
            if waits_for(parent_step, target.uuid):
                return error(f"'{parent_name}' itself depends on that hop, so it cannot be ordered before it.")
        for target in targets:
            target.order_after_uuids.add(parent)
        return None

    @staticmethod
    def _read_through_own_input_error(
        ep: FeatureGroupStep, declared: type[FeatureGroup], via: type[FeatureGroup]
    ) -> str:
        """A consumer reads a feature that its same-framework input already consumed through a hop."""
        consumer = format_feature_group_class(ep.feature_group)
        return (
            f"'{consumer}' reads '{format_feature_group_class(declared)}' and also '{format_feature_group_class(via)}', "
            f"which already consumed it through a compute-framework hop. The second read would need a frame that "
            "nothing merges. Read only the feature derived from it, or compute both on one compute framework."
        )

    def raise_on_step_cycle(self, steps: Sequence[Step]) -> None:
        """Required tokens order the steps of the finished plan against each other, and a cycle would never run."""
        producer_of: dict[UUID, UUID] = {}
        steps_by_uuid: dict[UUID, Step] = {}
        for step in steps:
            steps_by_uuid[step.uuid] = step
            for token in step.get_uuids():
                producer_of[token] = step.uuid

        # A token no step produces is not a cycle; the runtime reports it as a missing producer.
        pending = {
            step.uuid: {producer_of[token] for token in step.get_wait_uuids() if token in producer_of} for step in steps
        }

        dependents: dict[UUID, list[UUID]] = defaultdict(list)
        unmet = {uuid: len(waits_for) for uuid, waits_for in pending.items()}
        for uuid, waits_for in pending.items():
            for producer in waits_for:
                dependents[producer].append(uuid)
        queue = [uuid for uuid, count in unmet.items() if count == 0]
        while queue:
            done = queue.pop()
            del pending[done]
            for dependent in dependents.get(done, ()):
                unmet[dependent] -= 1
                if unmet[dependent] == 0:
                    queue.append(dependent)

        if pending:

            def depends_on(start: UUID, target: UUID) -> bool:
                seen = {start}
                waiting = list(pending[start])
                while waiting:
                    producer = waiting.pop()
                    if producer == target:
                        return True
                    if producer not in seen:
                        seen.add(producer)
                        waiting.extend(pending.get(producer, ()))
                return False

            join_steps = [step for step in steps if isinstance(step, JoinStep) and step.uuid in pending]
            conflicting_groups = {
                format_feature_group_class(step.feature_group)
                for step in steps
                if isinstance(step, FeatureGroupStep) and step.uuid in pending
                for join in join_steps
                if step.get_uuids() & (join.destination_framework_uuids | join.source_framework_uuids)
                and depends_on(step.uuid, join.uuid)
                and depends_on(join.uuid, step.uuid)
            }
            if conflicting_groups:
                raise ValueError(_join_cycle_error(min(conflicting_groups)))
            raise ValueError(
                internal_invariant_error(
                    "the steps of the plan form a cycle.",
                    f"steps={sorted(_describe_step(steps_by_uuid[uuid]) for uuid in pending)}",
                )
            )

    def handle_append_or_union_joinstep(
        self,
        fw_execution_plan: list[JoinStep | FeatureGroupStep],
    ) -> list[JoinStep | FeatureGroupStep]:
        """
        This part is for the case that we have a join step with append or union.

        Example:
        UUID1 - UUID2 : UUID2 - UUID3 -> UUID1 must wait for UUID2 completion
        -> we add this to the required_uuids of the join step of UUID1

        We use two loops to make sure that we have the correct order.
        1) We map the destination framework uuid to the link uuid
        2) We use the mapping to update the required_uuids of the join step
        """

        stacks_into: dict[UUID, set[UUID]] = defaultdict(set)
        consumers_by_token = {r.token: r.consumers for r in self.planned_records}

        # Map the destination framework uuid to the link uuid
        for fw in fw_execution_plan:
            if isinstance(fw, JoinStep) and fw.link.jointype in (JoinType.APPEND, JoinType.UNION):
                if len(fw.destination_framework_uuids) > 1:
                    raise ValueError(
                        internal_invariant_error(
                            "APPEND/UNION JoinStep should have exactly 1 destination_framework_uuid.",
                            f"destination_framework_uuids={fw.destination_framework_uuids}, link={fw.link}",
                        )
                    )
                stacks_into[next(iter(fw.destination_framework_uuids))].add(fw.uuid)

        # Use the mapping to update the required_uuids of the join step
        for fw in fw_execution_plan:
            if isinstance(fw, JoinStep) and fw.link.jointype in (JoinType.APPEND, JoinType.UNION):
                if len(fw.source_framework_uuids) > 1:
                    raise ValueError(
                        internal_invariant_error(
                            "APPEND/UNION JoinStep should have exactly 1 source_framework_uuid.",
                            f"source_framework_uuids={fw.source_framework_uuids}, link={fw.link}",
                        )
                    )

                mine = consumers_by_token.get(fw.uuid)
                fw.required_uuids |= {
                    token
                    for token in stacks_into.get(next(iter(fw.source_framework_uuids)), ())
                    if mine is None or mine & consumers_by_token.get(token, mine)
                }

        return fw_execution_plan

    def fill_tfs_by_joinstep(self, ep: JoinStep) -> TransformFrameworkStep:
        """The hop moves the source side into the destination side; swap_merge_sides names which side that is."""
        if ep.swap_merge_sides:
            from_feature_group, to_feature_group = ep.link.left_feature_group, ep.link.right_feature_group
        else:
            from_feature_group, to_feature_group = ep.link.right_feature_group, ep.link.left_feature_group

        return TransformFrameworkStep(
            from_framework=ep.source_framework,
            to_framework=ep.destination_framework,
            required_uuids=deepcopy(ep.required_uuids),
            from_feature_group=from_feature_group,
            to_feature_group=to_feature_group,
            link_id=ep.uuid,
            source_framework_uuids=ep.source_framework_uuids,
            connection_handle=ep.connection_handle,
            connection_explicit=ep.connection_explicit,
        )

    @staticmethod
    def _destination_hop(
        ep: JoinStep, graph: Graph, owning_step_of: Mapping[UUID, UUID], private_copy: bool
    ) -> TransformFrameworkStep:
        """The hop that copies the carriers' (or the shared destination side's) frame for the join to merge into."""
        nodes = graph.get_nodes()
        members = ep.carriers or ep.destination_framework_uuids
        carrier = min(members)
        if len({owning_step_of.get(c, c) for c in members}) > 1:
            names = sorted(format_feature_group_class(nodes[c].feature_group_class) for c in members)
            raise ValueError(
                f"The consumers of {ep.link} read one link side through several steps on another compute framework "
                f"({', '.join(names)}), which the join cannot read through one hop. "
                "Read the side through one feature or compute them on one compute framework."
            )
        destination_group = ep.link.right_feature_group if ep.swap_merge_sides else ep.link.left_feature_group
        return TransformFrameworkStep(
            from_framework=nodes[carrier].feature.get_compute_framework(),
            to_framework=ep.destination_framework,
            required_uuids=set(members),
            from_feature_group=nodes[carrier].feature_group_class,
            to_feature_group=destination_group,
            source_step_uuid=owning_step_of.get(carrier, carrier),
            private_copy=private_copy,
            connection_handle=ep.connection_handle,
            connection_explicit=ep.connection_explicit,
        )

    @staticmethod
    def _both_side_readers(ep: JoinStep, required_by: Mapping[UUID, Sequence[int]]) -> set[int]:
        """Plan positions of the steps requiring a destination uuid and a source uuid of the join."""
        destination = {p for u in ep.destination_framework_uuids for p in required_by.get(u, ())}
        return destination & {p for u in ep.source_framework_uuids for p in required_by.get(u, ())}

    @staticmethod
    def _redirect_consumers_to_hop(
        ep: JoinStep,
        hop: TransformFrameworkStep,
        execution_plan: Sequence[JoinStep | FeatureGroupStep],
        only_consumers: frozenset[UUID] | None = None,
        required_by: Mapping[UUID, Sequence[int]] | None = None,
        visible: Callable[[FeatureGroupStep], set[UUID]] = lambda step: step.required_uuids,
    ) -> frozenset[UUID]:
        """Point the join's consumers on its destination framework at the hop's frame; returns the readers."""
        readers: set[UUID] = set()
        candidates: Sequence[JoinStep | FeatureGroupStep] = execution_plan
        if required_by is not None:
            candidates = [execution_plan[p] for p in sorted(ExecutionPlan._both_side_readers(ep, required_by))]
        for inner_ep in candidates:
            if (
                isinstance(inner_ep, FeatureGroupStep)
                and inner_ep.compute_framework == ep.destination_framework
                and ep.reads_join_frame(visible(inner_ep))
                and (only_consumers is None or inner_ep.get_uuids() & only_consumers)
            ):
                inner_ep.tfs_ids = {hop.uuid}
                inner_ep.features.any_uuid = hop.uuid
                readers |= inner_ep.get_uuids()
        hop.copy_readers |= frozenset(readers)
        return frozenset(readers)

    def _carrier_scan(
        self,
        children_uuids: set[UUID],
        split: DeclaredSideSplit,
        graph: Graph,
        frameworks: set[type[ComputeFramework]],
        side_frameworks: set[type[ComputeFramework]] | None = None,
    ) -> tuple[frozenset[UUID], set[bool], set[UUID]]:
        """Non-raising scan: carriers, the sides they descend from, and the children reading through them."""
        nodes = graph.get_nodes()
        side_members = split.left_uuids_any_distance | split.right_uuids_any_distance
        carriers: set[UUID] = set()
        sides: set[bool] = set()
        carried_children: set[UUID] = set()
        for child in children_uuids:
            for parent in self.direct_ancestors(child, graph.parent_to_children_mapping):
                if parent in side_members or nodes[parent].feature.get_compute_framework() in frameworks:
                    continue
                above = graph.parent_to_children_mapping.get(parent, set())
                from_left = bool(above & split.left_uuids_any_distance)
                from_right = bool(above & split.right_uuids_any_distance)
                # Same-framework join: one-sided mids over other-framework members arrive via another join of the link.
                if (
                    side_frameworks is not None
                    and not (from_left and from_right)
                    and not any(
                        nodes[a].feature.get_compute_framework() in side_frameworks for a in above & side_members
                    )
                ):
                    continue
                if from_left or from_right:
                    carriers.add(parent)
                    carried_children.add(child)
                    sides.add(from_left)
                    if from_left and from_right:
                        sides.add(False)
        return frozenset(carriers), sides, carried_children

    def _join_carriers(
        self,
        children_uuids: set[UUID],
        split: DeclaredSideSplit,
        frameworks: set[type[ComputeFramework]],
        graph: Graph,
        side_frameworks: set[type[ComputeFramework]] | None = None,
    ) -> tuple[frozenset[UUID], bool]:
        """Consumer parents on another framework that descend from a link side, and whether that side is the left."""
        carriers, sides, _ = self._carrier_scan(children_uuids, split, graph, frameworks, side_frameworks)
        if len(sides) > 1:
            nodes = graph.get_nodes()
            names = sorted(format_feature_group_class(nodes[c].feature_group_class) for c in carriers)
            raise ValueError(
                f"The consumers read both sides of a link through features on another compute framework "
                f"({', '.join(names)}), which the join cannot read. Compute them on one compute framework."
            )
        return carriers, next(iter(sides), True)

    @staticmethod
    def _reads_merged_frame(ep: FeatureGroupStep, js: JoinStep, parent_uuid: UUID) -> bool:
        """Whether the parent is served by a matching join whose merged frame ep reads."""
        return js.serves(ep.compute_framework, parent_uuid, ep.required_uuids)

    @staticmethod
    def _consumer_groups(
        joins: Sequence[JoinStep],
        consumers_by_token: Mapping[UUID, frozenset[UUID]],
        side_steps: Callable[[JoinStep], frozenset[UUID]],
        graph: Graph,
    ) -> dict[UUID, int]:
        """Group number per join: joins sharing a consumer, or where a consumer of one builds on the other's."""
        sides_joined_for: dict[UUID, set[frozenset[UUID]]] = defaultdict(set)
        for join in joins:
            for consumer in consumers_by_token[join.uuid]:
                sides_joined_for[consumer].add(side_steps(join))

        grouped_by: dict[UUID, frozenset[UUID]] = {}
        for join in joins:
            own = consumers_by_token[join.uuid]
            below = set().union(*(graph.parent_to_children_mapping.get(c, set()) for c in own))
            built_on = below & sides_joined_for.keys()
            # A reader below that has its own join of the same sides stays apart.
            joined_again = any(side_steps(join) in sides_joined_for[c] for c in built_on)
            grouped_by[join.uuid] = own if joined_again else own | built_on

        groups = JoinStepCollection.groups_sharing_consumers(joins, grouped_by)
        return {join.uuid: number for number, group in enumerate(groups) for join in group}

    def _order_group_readers_first(
        self,
        execution_plan: Sequence[JoinStep | FeatureGroupStep],
        joins: Sequence[JoinStep],
        consumers_by_token: Mapping[UUID, frozenset[UUID]],
        group_of: Mapping[UUID, int],
        joins_on_frame: Mapping[UUID, Sequence[JoinStep]],
        frames_of: Callable[[set[UUID]], set[UUID]],
        graph: Graph,
    ) -> None:
        """A reader of one join of a group reads the frame before another join of the group changes it."""
        steps_by_uuid: dict[UUID, Step] = {ep.uuid: ep for ep in execution_plan}
        producer_of = {token: ep.uuid for ep in execution_plan for token in ep.get_uuids()}
        groups_read: dict[UUID, set[int]] = defaultdict(set)
        for join in joins:
            for consumer in consumers_by_token[join.uuid]:
                groups_read[consumer].add(group_of[join.uuid])

        for step in execution_plan:
            if not isinstance(step, FeatureGroupStep):
                continue
            own = step.get_uuids()
            reads = own.union(*(graph.parent_to_children_mapping.get(u, set()) for u in own))
            groups = set().union(*(groups_read.get(u, set()) for u in reads))
            if not groups:
                continue
            on_frames = {j.uuid: j for f in frames_of(step.required_uuids) for j in joins_on_frame.get(f, ())}
            for join in on_frames.values():
                if (
                    group_of.get(join.uuid) in groups
                    and join.destination_framework is step.compute_framework
                    and reads.isdisjoint(consumers_by_token[join.uuid])
                    and not self._step_waits_for(step.uuid, join.uuid, steps_by_uuid, producer_of)
                ):
                    join.required_uuids |= own

    def add_tfs(
        self,
        execution_plan: list[JoinStep | FeatureGroupStep],
        graph: Graph,
    ) -> list[TransformFrameworkStep | JoinStep | FeatureGroupStep]:
        new_execution_plan: list[TransformFrameworkStep | JoinStep | FeatureGroupStep] = []

        left_join_frameworks: set[JoinStep] = {ep for ep in execution_plan if isinstance(ep, JoinStep)}
        need_to_upload_collector: set[UUID] = set()

        # Which JoinStep uuids a canonical cross-framework join hop serves; a join hop's owed-token
        # route tokens are these, not its own uuid (see the owed-token block below).
        hop_serves: dict[UUID, set[UUID]] = defaultdict(set)

        # Features produced together by one FeatureGroupStep live on the same physical source cfw
        # instance, so a hop should key on the owning step, not each member feature's own uuid.
        owning_step_of: dict[UUID, UUID] = {
            feature_uuid: ep.uuid
            for ep in execution_plan
            if isinstance(ep, FeatureGroupStep)
            for feature_uuid in ep.get_uuids()
        }

        root_steps: set[UUID] = {
            ep.uuid
            for ep in execution_plan
            if isinstance(ep, FeatureGroupStep)
            and not any(graph.parent_to_children_mapping.get(uuid) for uuid in ep.get_uuids())
        }

        own_frame_steps: set[UUID] = {
            ep.uuid for ep in execution_plan if isinstance(ep, FeatureGroupStep) and ep.own_frame
        }

        blind_cache: dict[UUID, set[UUID]] = {}

        def own_frame_blind(ep: FeatureGroupStep) -> set[UUID]:
            """Required uuids reached only through an own-frame parent, whose frame hides them from ep."""
            if ep.uuid not in blind_cache:
                blind_cache[ep.uuid] = _own_frame_blind(ep)
            return blind_cache[ep.uuid]

        def _own_frame_blind(ep: FeatureGroupStep) -> set[UUID]:
            return _shared_own_frame_blind(
                ep.get_uuids(),
                memo.edge_parents(graph),
                lambda n: owning_step_of.get(n, n) in own_frame_steps,
            )

        def visible_uuids(ep: FeatureGroupStep) -> set[UUID]:
            return ep.required_uuids - own_frame_blind(ep) if own_frame_steps else ep.required_uuids

        def serving_joins(ep: FeatureGroupStep) -> list[JoinStep]:
            """Joins whose both sides ep reaches without crossing an own-frame parent."""
            visible = visible_uuids(ep)
            # This group-wide list also feeds lineage ownership, independent of a parent/framework binding.
            return [js for js in left_join_frameworks if js.reads_join_frame(visible)]

        def root_steps_of(parent: UUID) -> set[UUID]:
            closure = {parent} | graph.parent_to_children_mapping.get(parent, set())
            return {owning_step_of.get(uuid, uuid) for uuid in closure} & root_steps

        steps_by_uuid: dict[UUID, Step] = {ep.uuid: ep for ep in execution_plan}
        producer_of: dict[UUID, UUID] = {token: ep.uuid for ep in execution_plan for token in ep.get_uuids()}

        join_side_uuids: set[UUID] = set()
        for js in left_join_frameworks:
            join_side_uuids |= js.destination_framework_uuids | js.source_framework_uuids
        positions_holding: dict[UUID, list[int]] = defaultdict(list)
        required_by: dict[UUID, list[int]] = defaultdict(list)
        if join_side_uuids:
            for position, plan_step in enumerate(execution_plan):
                if isinstance(plan_step, FeatureGroupStep):
                    for held in plan_step.get_uuids():
                        positions_holding[held].append(position)
                    for required in plan_step.required_uuids & join_side_uuids:
                        required_by[required].append(position)

        memo = _LineageMemo()
        adjacency_of: dict[frozenset[JoinStep], dict[UUID, set[UUID]]] = {}
        joins_by_feature: dict[UUID, list[JoinStep]] = defaultdict(list)
        for js in left_join_frameworks:
            for side_uuid in js.destination_framework_uuids | js.source_framework_uuids | js.carriers:
                joins_by_feature[side_uuid].append(js)
        # (consumer step, its hop, same-framework parent) triples, resolved once the plan list is complete.
        hop_same_framework_pairs: list[tuple[FeatureGroupStep, TransformFrameworkStep, UUID]] = []
        destination_index = self.joinstep_collection.joins_by_destination_owner(owning_step_of)

        # Joins of unrelated consumer groups touching one frame must not redirect or merge into it in place.
        consumers_by_token = {r.token: r.consumers for r in self.planned_records}
        planned_joins = [ep for ep in execution_plan if isinstance(ep, JoinStep) and ep.uuid in consumers_by_token]

        def side_steps(j: JoinStep) -> frozenset[UUID]:
            return frozenset(owning_step_of.get(u, u) for u in j.destination_framework_uuids | j.source_framework_uuids)

        group_of = self._consumer_groups(planned_joins, consumers_by_token, side_steps, graph)

        # A join read through one own-frame step merges into that frame.
        join_frames = build_frame_map(execution_plan, graph)
        own_join_owner = {j.uuid: owner for j in planned_joins if (owner := join_frames.own_join_frame(j)) is not None}

        twin_count: dict[frozenset[UUID], int] = defaultdict(int)
        for j in planned_joins:
            twin_count[side_steps(j)] += 1

        def own_consumers(j: JoinStep) -> frozenset[UUID] | None:
            """The readers a join may redirect if others share its sides: its own, and what builds on them."""
            own = j.split_consumers
            if own is None:
                if twin_count[side_steps(j)] < 2:
                    return None
                own = consumers_by_token[j.uuid]
            # A reader with a join on one of these sides is not redirected with this one.
            rivals = set().union(
                *(consumers_by_token[k.uuid] for k in planned_joins if not side_steps(k).isdisjoint(side_steps(j)))
            )
            return own | {
                child
                for child, above in graph.parent_to_children_mapping.items()
                if child not in rivals and not own.isdisjoint(above)
            }

        def frames_of(uuids: set[UUID]) -> set[UUID]:
            return root_frames_of(
                uuids, owning_step_of, root_steps, lambda u: self._same_framework_lineage(u, graph, memo)
            )

        side_frames = {
            j.uuid: frames_of(j.destination_framework_uuids | j.source_framework_uuids) for j in planned_joins
        }
        destination_frames = {j.uuid: frames_of(j.destination_framework_uuids) for j in planned_joins}
        source_frames = {j.uuid: frames_of(j.source_framework_uuids) for j in planned_joins}
        side_ancestors = {
            j.uuid: set().union(
                *(
                    {u} | graph.parent_to_children_mapping.get(u, set())
                    for u in j.destination_framework_uuids | j.source_framework_uuids
                )
            )
            for j in planned_joins
        }
        joins_on_frame: dict[UUID, list[JoinStep]] = defaultdict(list)
        for j in planned_joins:
            for frame in side_frames[j.uuid]:
                joins_on_frame[frame].append(j)

        # A step reading a side frame without a join record runs before any join that mutates or redirects it.
        record_consumers = frozenset().union(*consumers_by_token.values())
        consumer_ancestors = set().union(*(graph.parent_to_children_mapping.get(c, set()) for c in record_consumers))
        all_carriers = set().union(*(j.carriers for j in left_join_frameworks))
        excluded_readers = record_consumers | consumer_ancestors | join_side_uuids | all_carriers
        # A hopped parent off the frameworks of the joins on the frames it reads stays unordered, as awaiting it
        # would cycle through its hop; otherwise the join waits for it.
        hopped_excluded: set[UUID] = set()
        hopped_by: dict[UUID, FeatureGroupStep] = {}  # keyed per feature uuid
        for reader in execution_plan:
            if not isinstance(reader, FeatureGroupStep) or not any(
                not graph.parent_to_children_mapping.get(u, set()).isdisjoint(record_consumers)
                for u in reader.get_uuids()
            ):
                continue
            through_hop = any(
                isinstance(consumer_step := steps_by_uuid[owning_step_of[c]], FeatureGroupStep)
                and consumer_step.compute_framework is not reader.compute_framework
                for u in reader.get_uuids()
                for c in graph.parent_to_children_mapping.get(u, set()) & record_consumers
                if c in owning_step_of
            )
            for parent in reader.required_uuids:
                parent_step = steps_by_uuid.get(owning_step_of.get(parent, parent))
                if isinstance(parent_step, FeatureGroupStep) and (
                    parent_step.compute_framework is not reader.compute_framework or through_hop
                ):
                    if parent_step.compute_framework not in {
                        j.destination_framework
                        for f in frames_of(parent_step.required_uuids)
                        for j in joins_on_frame.get(f, ())
                    }:
                        hopped_excluded |= parent_step.get_uuids()
                        for u in parent_step.get_uuids():
                            hopped_by.setdefault(u, reader)
        base_excluded = set(excluded_readers)
        excluded_readers |= hopped_excluded
        for step in execution_plan:
            if not isinstance(step, FeatureGroupStep) or not joins_on_frame:
                continue
            own = step.get_uuids()
            hopped_only = own.isdisjoint(base_excluded) and not own.isdisjoint(hopped_excluded)
            # A call split from others runs before joins on its frame, even as a join side or a consumer's input.
            if not own.isdisjoint(excluded_readers) and not hopped_only and own.isdisjoint(self._split_group_of):
                continue
            if any(not graph.parent_to_children_mapping.get(u, set()).isdisjoint(record_consumers) for u in own):
                continue
            read_frames = frames_of(step.required_uuids)
            hopped_joins: list[JoinStep] = []
            for js in {j.uuid: j for frame in read_frames for j in joins_on_frame.get(frame, ())}.values():
                if read_frames & destination_frames[js.uuid] and read_frames & (
                    side_frames[js.uuid] - destination_frames[js.uuid]
                ):
                    continue
                mutated = set(destination_frames[js.uuid])
                if js.destination_framework == js.source_framework and not js.shared_source:
                    mutated |= source_frames[js.uuid]
                if not read_frames & mutated:
                    continue
                if hopped_only:
                    hopped_joins.append(js)
                    continue
                if self._step_waits_for(step.uuid, js.uuid, steps_by_uuid, producer_of):
                    continue
                js.required_uuids |= own
                if read_frames & source_frames[js.uuid]:
                    need_to_upload_collector |= own
            if hopped_joins and any(f.initial_requested_data for f in step.features.features):
                reader = next(hopped_by[u] for u in sorted(own) if u in hopped_by)
                first = min(
                    hopped_joins,
                    key=lambda j: self._hopped_requested_error(graph, step, reader, j, consumers_by_token),
                )
                raise ValueError(self._hopped_requested_error(graph, step, reader, first, consumers_by_token))

        # A step reading a side on its own frame runs before a join of others that uses that frame.
        for js in planned_joins:
            if js.link.jointype in (JoinType.APPEND, JoinType.UNION):
                continue
            sides = js.destination_framework_uuids | js.source_framework_uuids
            own_sides = {owning_step_of[u] for u in sides if u in owning_step_of} & own_frame_steps
            if not own_sides:
                continue
            for side_reader in execution_plan:
                if not isinstance(side_reader, FeatureGroupStep) or side_reader.uuid in own_sides:
                    continue
                own = side_reader.get_uuids()
                read = {owning_step_of.get(p, p) for u in own for p in memo.edge_parents(graph).get(u, ())}
                if not read & own_sides or own & consumers_by_token[js.uuid]:
                    continue
                if not self._step_waits_for(side_reader.uuid, js.uuid, steps_by_uuid, producer_of):
                    js.required_uuids |= own
                    need_to_upload_collector |= own

        self._order_group_readers_first(
            execution_plan, planned_joins, consumers_by_token, group_of, joins_on_frame, frames_of, graph
        )

        group_touched: dict[int, set[UUID]] = defaultdict(set)
        chain_errors: dict[int, tuple[Step, frozenset[UUID], frozenset[UUID]]] = {}
        for js in planned_joins:
            if js.uuid not in group_of:
                continue
            touched: set[UUID] = set()
            rival_of: dict[UUID, JoinStep] = {}
            for frame in side_frames[js.uuid]:
                for rival in joins_on_frame[frame]:
                    if rival.uuid not in group_of or group_of[rival.uuid] == group_of[js.uuid]:
                        continue
                    # A join reading another join's consumer works on its result, so it shares the frame on purpose.
                    if side_ancestors[rival.uuid] & consumers_by_token[js.uuid]:
                        continue
                    if side_ancestors[js.uuid] & consumers_by_token[rival.uuid]:
                        continue
                    touched.add(frame)
                    rival_of[frame] = rival
            for frame in touched:
                own_joins = [
                    j
                    for j in joins_on_frame[frame]
                    if group_of.get(j.uuid) == group_of[js.uuid]
                    and (j.destination_framework == j.source_framework or frame in destination_frames[j.uuid])
                ]
                if len(own_joins) > 1:
                    chain_errors.setdefault(
                        group_of[js.uuid],
                        (steps_by_uuid[frame], consumers_by_token[js.uuid], consumers_by_token[rival_of[frame].uuid]),
                    )
            group_touched[group_of[js.uuid]] |= touched
            if source_frames[js.uuid] & touched:
                js.shared_source = True
            if len(destination_frames[js.uuid]) == 1 and destination_frames[js.uuid] & touched:
                js.shared_destination = True

        # A group joining one touched frame several times chains its joins through private hops.
        chain_of: dict[UUID, int] = {}
        for js in planned_joins:
            chain_id = group_of.get(js.uuid)
            if chain_id not in chain_errors:
                continue
            if (
                js.carriers
                or js.split_consumers is not None
                or len(destination_frames[js.uuid]) != 1
                or len(source_frames[js.uuid]) != 1
            ):
                raise ValueError(self._shared_frame_error(graph, *chain_errors[chain_id]))
            js.shared_source = js.shared_destination = False
            chain_of[js.uuid] = chain_id
        for js in planned_joins:  # the chain orders its own joins
            if js.uuid in chain_of and js.link.jointype in (JoinType.APPEND, JoinType.UNION):
                js.required_uuids -= {u for u, chain_id in chain_of.items() if chain_id == chain_of[js.uuid]}
        chain_hops: dict[int, dict[UUID, TransformFrameworkStep]] = defaultdict(dict)
        last_writer: dict[UUID, UUID] = {}
        routed_joins: set[UUID] = set()

        def copy_after_inputs(ep: JoinStep, hop: TransformFrameworkStep) -> None:
            """Let a private copy wait for the inputs of the join's consumers that land in the frame it copies."""
            copied = destination_frames[ep.uuid]
            read = set().union(*(graph.parent_to_children_mapping[c] for c in consumers_by_token[ep.uuid]))
            inputs = {u for u in read - ep.source_framework_uuids if u in owning_step_of}
            hop.order_after_uuids |= {u for u in inputs if frames_of({u}) & copied}
            # Multiprocessing also needs the inputs uploaded that land outside the copied frame.
            need_to_upload_collector.update(inputs)

        def chain_join(ep: JoinStep) -> None:
            group = chain_of[ep.uuid]
            group_hops = chain_hops[group]
            (dest_frame,), (source_frame,) = destination_frames[ep.uuid], source_frames[ep.uuid]
            hop = group_hops.get(dest_frame)
            if hop is None:
                hop = group_hops[dest_frame] = self._destination_hop(ep, graph, owning_step_of, True)
                copy_after_inputs(ep, hop)
                new_execution_plan.append(hop)
            source_hop = group_hops.get(source_frame)
            same_framework = ep.destination_framework == ep.source_framework
            if source_hop is not None and (not same_framework or source_hop.to_framework != ep.source_framework):
                raise ValueError(self._shared_frame_error(graph, *chain_errors[group]))
            ep.destination_hop_uuid = hop.uuid
            ep.required_uuids.add(hop.uuid)
            need_to_upload_collector.update(ep.destination_framework_uuids)
            for read_hop in (hop, source_hop):
                if read_hop is not None and read_hop.uuid in last_writer:
                    ep.required_uuids.add(last_writer[read_hop.uuid])
            last_writer[hop.uuid] = ep.uuid
            if source_hop is not None:
                routed_joins.add(ep.uuid)
                source_hop.copy_readers |= {ep.uuid}
                source_hop.read_by_join = True
                for key, mapped in group_hops.items():
                    if mapped is source_hop:
                        group_hops[key] = hop
            else:
                ep.shared_source = source_frame in group_touched[group]
                if same_framework:
                    group_hops[source_frame] = hop
            readers = self._redirect_consumers_to_hop(
                ep, hop, execution_plan, own_consumers(ep), required_by, visible_uuids
            )
            for other in {id(h): h for h in (*group_hops.values(), source_hop) if h is not None}.values():
                if other is not hop:
                    other.copy_readers -= readers

        def merge_into_own_frame(join: JoinStep, joined_on: FeatureGroupStep) -> None:
            join.destination_hop_uuid = joined_on.uuid
            join.required_uuids |= joined_on.get_uuids()
            need_to_upload_collector.update(joined_on.get_uuids())
            for consumer in execution_plan:
                if isinstance(consumer, FeatureGroupStep) and consumer.get_uuids() & consumers_by_token[join.uuid]:
                    consumer.tfs_ids = {joined_on.uuid}
                    consumer.features.any_uuid = joined_on.uuid
                    consumer.required_uuids.add(join.uuid)

        for ep in execution_plan:
            if isinstance(ep, JoinStep):
                if ep.destination_framework != ep.source_framework:
                    new_tfs = self.fill_tfs_by_joinstep(ep)

                    # link_id is the join token, so each join owns its hop and re-finds its hopped cfw by it.
                    self.tfs_collection[new_tfs] = new_tfs
                    new_execution_plan.append(new_tfs)
                    ep.required_uuids.add(new_tfs.uuid)
                    hop_serves[new_tfs.uuid].add(ep.uuid)

                    cross_joined_on = own_join_owner.get(ep.uuid)
                    if cross_joined_on is not None:
                        merge_into_own_frame(ep, cross_joined_on)
                    elif ep.shared_destination or ep.carriers:
                        destination_hop = self._destination_hop(
                            ep, graph, owning_step_of, not ep.carriers or ep.split_consumers is not None
                        )
                        new_execution_plan.append(destination_hop)
                        ep.required_uuids.add(destination_hop.uuid)
                        ep.destination_hop_uuid = destination_hop.uuid
                        need_to_upload_collector.update(ep.carriers or ep.destination_framework_uuids)
                        if not ep.carriers:
                            copy_after_inputs(ep, destination_hop)
                        self._redirect_consumers_to_hop(
                            ep, destination_hop, execution_plan, own_consumers(ep), required_by, visible_uuids
                        )
                    elif ep.uuid in chain_of:
                        chain_join(ep)

                    need_to_upload_collector.update(ep.source_framework_uuids)

                    # We are updating the required uuids after the tfs is added as this makes sure, that the TFS can run in parallel before the join.
                    ep.required_uuids.update(
                        token
                        for token in sorted(self.joinstep_collection.get_required_join_uuids(ep))
                        if not self._split_group_of
                        or not self._step_waits_for(producer_of.get(token, token), ep.uuid, steps_by_uuid, producer_of)
                    )
                    # Earlier joins of the same link, unless a wait through another link's join already implies them.
                    # Decided against the edges before this loop, so the result does not depend on token order.
                    ep.required_uuids.update(
                        token
                        for token in sorted(ep.runs_after_joins)
                        if not self._step_waits_for(ep.uuid, producer_of[token], steps_by_uuid, producer_of)
                    )
                else:
                    # We need to do two things:
                    # 1) source feature group of the join step needs to know of the link, so that the cfw can be used by the joinstep
                    # 2) The child feature using this join needs to know which cfw to use. We use the tfs vehicle for this.
                    store_val = None

                    # Serialize joins merging into one owning step's frame (any link), unless the earlier one
                    # already waits for this join. Edges added here leave ep, so non-reaching steps stay valid.
                    known_clear: set[UUID] = set()
                    earlier = self.joinstep_collection.earlier_joins_sharing_destination(
                        ep, owning_step_of, destination_index
                    )
                    for token in sorted(earlier | ep.runs_after_joins):
                        if not self._step_waits_for(
                            producer_of[token], ep.uuid, steps_by_uuid, producer_of, known_clear
                        ):
                            ep.required_uuids.add(token)

                    joined_on = own_join_owner.get(ep.uuid)
                    if joined_on is not None:
                        merge_into_own_frame(ep, joined_on)
                    elif ep.carriers or ep.shared_destination:
                        destination_hop = self._destination_hop(
                            ep, graph, owning_step_of, not ep.carriers or ep.split_consumers is not None
                        )
                        new_execution_plan.append(destination_hop)
                        ep.required_uuids.add(destination_hop.uuid)
                        ep.destination_hop_uuid = destination_hop.uuid
                        need_to_upload_collector.update(ep.carriers)
                        if not ep.carriers:
                            copy_after_inputs(ep, destination_hop)
                            need_to_upload_collector.update(ep.destination_framework_uuids)
                        self._redirect_consumers_to_hop(
                            ep, destination_hop, execution_plan, own_consumers(ep), required_by, visible_uuids
                        )
                    elif ep.uuid in chain_of:
                        chain_join(ep)

                    scope = own_consumers(ep)
                    candidate_positions = {
                        p
                        for u in ep.source_framework_uuids | ep.destination_framework_uuids
                        for p in positions_holding.get(u, ())
                    } | self._both_side_readers(ep, required_by)
                    for inner_ep in (execution_plan[p] for p in sorted(candidate_positions)):
                        if isinstance(inner_ep, FeatureGroupStep):
                            visible = (
                                inner_ep.required_uuids - own_frame_blind(inner_ep)
                                if own_frame_steps
                                else inner_ep.required_uuids
                            )
                            # 1) We do 1 here:
                            for uuid in inner_ep.get_uuids():
                                if uuid in ep.source_framework_uuids:
                                    # add the JoinStep token to the children_if_root of the source feature group
                                    if ep.uuid not in routed_joins:
                                        inner_ep.add_join_token(ep.uuid)

                                    # add to upload as this source feature group gets accessed in mp by other process
                                    need_to_upload_collector.update(ep.source_framework_uuids)
                                    break

                                if uuid in ep.destination_framework_uuids:
                                    # remember the destination feature group's uuid for the JoinStep token

                                    store_val = uuid

                            if store_val is None:
                                continue

                            # Check if any element of ep.destination_framework_uuids is in inner_ep.required_uuids
                            # same for source framework
                            if (
                                ep.destination_hop_uuid is None
                                and (scope is None or inner_ep.get_uuids() & scope)
                                and any(elem in visible for elem in ep.destination_framework_uuids)
                                and any(elem in visible for elem in ep.source_framework_uuids)
                            ):
                                if ep.link.jointype in (JoinType.APPEND, JoinType.UNION):
                                    self.set_store_value_to_left_most_index_and_update_feature_group(
                                        inner_ep, store_val
                                    )
                                else:
                                    inner_ep.tfs_ids = {store_val}
                                    inner_ep.features.any_uuid = (
                                        store_val  # Resets the any_uuid to one of the left side
                                    )

            elif isinstance(ep, FeatureGroupStep):
                if ep.features.any_uuid is None:
                    raise ValueError(f"Feature group {format_feature_group_class(ep.feature_group)} has no uuid.")

                # A parentless member (an index column) is not in the parent frame's children, so it cannot locate it.
                if not ep.tfs_ids and not graph.parent_to_children_mapping.get(ep.features.any_uuid):
                    derived = sorted(u for u in ep.get_uuids() if graph.parent_to_children_mapping.get(u))
                    if derived:
                        ep.features.any_uuid = derived[0]

                parents: set[UUID] = set()
                for member_uuid in ep.get_uuids():
                    parents |= self.direct_ancestors(member_uuid, graph.parent_to_children_mapping)
                if ep.own_frame:
                    need_to_upload_collector.update(parents)

                names_by_step: dict[UUID, set[str]] = defaultdict(set)
                for parent in parents:
                    names_by_step[owning_step_of.get(parent, parent)].add(str(graph.get_nodes()[parent].feature.name))
                consumed_names_by_step = {step: frozenset(names) for step, names in names_by_step.items()}

                # Explicit hops and join-served parents (delivered pre-merged by a JoinStep, no hop built)
                # both compete for this step's one binding, so both get grouped by the same linkage test
                # below. Order-independent: collected here, grouped once after the loop.
                bound_entries: list[tuple[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent, UUID]] = []
                join_served_entries: list[tuple[type[FeatureGroup], UUID]] = []
                same_framework_entries: list[tuple[type[FeatureGroup], UUID]] = []
                seen_hop_uuids: set[UUID] = set()

                for parent in parents:
                    parent_node_property = graph.get_nodes()[parent]
                    parent_feature_uuid = parent_node_property.feature.uuid
                    matching_join_steps = [
                        js
                        for js in joins_by_feature.get(parent_feature_uuid, ())
                        if self._reads_merged_frame(ep, js, parent_feature_uuid)
                    ]
                    if matching_join_steps:
                        # Served by a join, no explicit hop needed.
                        join_served_entries.append((parent_node_property.feature_group_class, parent))
                        continue

                    if ep.compute_framework != parent_node_property.feature.get_compute_framework():
                        hop_handle, hop_explicit = self._connection_for(ep.compute_framework, ep.features.options, True)
                        new_tfs = TransformFrameworkStep(
                            from_framework=parent_node_property.feature.get_compute_framework(),
                            to_framework=ep.compute_framework,
                            required_uuids={parent},
                            from_feature_group=parent_node_property.feature_group_class,
                            to_feature_group=ep.feature_group,
                            source_step_uuid=owning_step_of.get(parent, parent),
                            connection_handle=hop_handle,
                            connection_explicit=hop_explicit,
                        )
                        canonical_tfs = self.tfs_collection.get(new_tfs)
                        if canonical_tfs is None:
                            self.tfs_collection[new_tfs] = new_tfs
                            new_execution_plan.append(new_tfs)
                            canonical_tfs = new_tfs

                        if canonical_tfs.uuid not in seen_hop_uuids:
                            seen_hop_uuids.add(canonical_tfs.uuid)
                            bound_entries.append((canonical_tfs, parent))

                        # Records every parent the hop covers. On its own this doesn't change the
                        # scheduling gate, since canonical_tfs is still the one owning step here;
                        # but the subclass-cluster widening further below can still merge this
                        # hop's required_uuids with a SIBLING hop's, so the set can end up spanning
                        # more than one owning step/framework after all.
                        canonical_tfs.required_uuids.add(parent)
                        ep.required_uuids.add(canonical_tfs.uuid)

                        # Record the surviving hop's uuid so the step resolves its compute framework from it.
                        ep.tfs_ids.add(canonical_tfs.uuid)

                        need_to_upload_collector.add(parent)
                    else:
                        same_framework_entries.append((parent_node_property.feature_group_class, parent))

                # Not serving_joins(ep): hiding inputs behind own-frame parents would report missing Links, not frames.
                read_joins = frozenset(js for js in left_join_frameworks if js.reads_join_frame(ep.required_uuids))
                if read_joins not in adjacency_of:
                    adjacency_of[read_joins] = self._join_adjacency(read_joins)
                step_adjacency = adjacency_of[read_joins]

                def _conflicting_variants(
                    parent_a: UUID, parent_b: UUID
                ) -> tuple[Feature, Feature, frozenset[Any]] | None:
                    """Two same-name parents of the step differing in data type or options."""
                    nodes = graph.get_nodes()
                    return self._variant_conflict(nodes[parent_a].feature, nodes[parent_b].feature)

                # Group entries by transitive linkage: same feature-group class (unless split across
                # unrelated root steps), one entry's own class a subclass (or superclass) of the other's
                # (catches a case-override hop whose parent lost the JoinStep's own uuid to a same-role sibling,
                # see `_case_override_beats_nearer_wrong_framework_left`, without also bridging two entries that
                # merely share an unrelated common ancestor via some third join's declared side), or
                # `_parents_linked_by_join`. A subclass pairing must additionally share genuine graph ancestry
                # unless it is join-served, so two plain hops that merely subclass one another over otherwise
                # unrelated roots are not merged.
                def _entries_linked(
                    entry_a: tuple[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent, UUID],
                    entry_b: tuple[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent, UUID],
                ) -> bool:
                    hop_a, parent_a = entry_a
                    hop_b, parent_b = entry_b
                    if hop_a.from_feature_group is hop_b.from_feature_group:
                        # Steps match by column name only, a heuristic: same names means either step
                        # supplies every column, except a conflicting variant pair read by one consumer feature.
                        if root_steps_of(parent_a) & root_steps_of(parent_b):
                            return True
                        step_a = owning_step_of.get(parent_a, parent_a)
                        step_b = owning_step_of.get(parent_b, parent_b)
                        if (
                            consumed_names_by_step[step_a] == consumed_names_by_step[step_b]
                            and _conflicting_variants(parent_a, parent_b) is None
                        ):
                            return True
                    if isinstance(hop_a, _SameFrameworkParent) or isinstance(hop_b, _SameFrameworkParent):
                        closure_a = {parent_a} | graph.parent_to_children_mapping.get(parent_a, set())
                        closure_b = {parent_b} | graph.parent_to_children_mapping.get(parent_b, set())
                        owners_a = {owning_step_of.get(u, u) for u in closure_a}
                        if any(owning_step_of.get(u, u) in owners_a for u in closure_b):
                            return True
                    if is_nominal_subclass(hop_a.from_feature_group, hop_b.from_feature_group) or is_nominal_subclass(
                        hop_b.from_feature_group, hop_a.from_feature_group
                    ):
                        join_adjacent = isinstance(hop_a, _JoinServedParent) or isinstance(hop_b, _JoinServedParent)
                        if join_adjacent or self._shares_graph_ancestor(parent_a, parent_b, graph):
                            return True
                    return self._parents_linked_by_join(parent_a, parent_b, step_adjacency, graph, memo)

                def _add_to_groups(
                    groups: list[list[tuple[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent, UUID]]],
                    entry: tuple[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent, UUID],
                ) -> None:
                    linked_groups = [
                        group for group in groups if any(_entries_linked(entry, member) for member in group)
                    ]
                    if linked_groups:
                        target_group = linked_groups[0]
                        target_group.append(entry)
                        for other_group in linked_groups[1:]:
                            target_group.extend(other_group)
                            groups.remove(other_group)
                    else:
                        groups.append([entry])

                hop_groups: list[
                    list[tuple[TransformFrameworkStep | _JoinServedParent | _SameFrameworkParent, UUID]]
                ] = []
                for entry in bound_entries:
                    _add_to_groups(hop_groups, entry)

                # Join-served parents compete for the same binding, so merge them into the same groups too.
                for served_feature_group, served_parent in join_served_entries:
                    _add_to_groups(hop_groups, (_JoinServedParent(served_feature_group), served_parent))

                for same_feature_group, same_parent in same_framework_entries:
                    _add_to_groups(hop_groups, (_SameFrameworkParent(same_feature_group), same_parent))

                edge_parents = memo.edge_parents(graph)
                nodes = graph.get_nodes()
                cycle_errors = [
                    self._read_through_own_input_error(
                        ep, nodes[declared].feature_group_class, nodes[via].feature_group_class
                    )
                    for member_uuid in ep.get_uuids()
                    for via in edge_parents.get(member_uuid, set())
                    if nodes[via].feature.get_compute_framework() == ep.compute_framework
                    and any(not edge_parents.get(u) for u in self._same_framework_lineage(via, graph, memo) - {via})
                    for declared in edge_parents.get(member_uuid, set()) & edge_parents.get(via, set())
                    if nodes[declared].feature.get_compute_framework() != ep.compute_framework
                    and not any(
                        declared in js.carriers and self._reads_merged_frame(ep, js, declared)
                        for js in joins_by_feature.get(declared, ())
                    )
                ]
                if cycle_errors:
                    raise ValueError(min(cycle_errors))

                for group in hop_groups:
                    for same_hop, same_parent_uuid in group:
                        if isinstance(same_hop, _SameFrameworkParent):
                            hop_same_framework_pairs.extend(
                                (ep, hop, same_parent_uuid)
                                for hop, _hop_parent in group
                                if isinstance(hop, TransformFrameworkStep)
                            )

                # Two distinct hops linked only because one's from_feature_group subclasses the other's
                # read the same physical source cfw instance at runtime, but each
                # only ever waited on its own parent; whichever a later runtime lookup happens to pick
                # may transform a stale snapshot, taken before the sibling's parent landed in it. Widen
                # each to wait on the other's parent too, scoped to the subclass pairing specifically:
                # the same-class and join-bridged linkages `_entries_linked` also groups by already have
                # their own, narrower reasons to keep separate required_uuids (see the two multi-member
                # tests in test_add_tfs_multi_member_parents.py). This widening does not re-check
                # `_shares_graph_ancestor` for a pair only transitively grouped via a third member.
                def _subclass_only_linked(hop_a: TransformFrameworkStep, hop_b: TransformFrameworkStep) -> bool:
                    if hop_a.from_feature_group is hop_b.from_feature_group:
                        return False
                    return is_nominal_subclass(
                        hop_a.from_feature_group, hop_b.from_feature_group
                    ) or is_nominal_subclass(hop_b.from_feature_group, hop_a.from_feature_group)

                for group in hop_groups:
                    tfs_members = [hop for hop, _member_parent in group if isinstance(hop, TransformFrameworkStep)]
                    subclass_clusters: list[list[TransformFrameworkStep]] = []
                    for tfs in tfs_members:
                        linked_clusters = [
                            cluster
                            for cluster in subclass_clusters
                            if any(_subclass_only_linked(tfs, member) for member in cluster)
                        ]
                        if linked_clusters:
                            linked_clusters[0].append(tfs)
                            for other_cluster in linked_clusters[1:]:
                                linked_clusters[0].extend(other_cluster)
                                subclass_clusters.remove(other_cluster)
                        else:
                            subclass_clusters.append([tfs])

                    for cluster in subclass_clusters:
                        if len(cluster) > 1:
                            shared_required_uuids: set[UUID] = set().union(*(tfs.required_uuids for tfs in cluster))
                            for tfs in cluster:
                                # A step must never wait for a token it produces itself.
                                tfs.required_uuids = shared_required_uuids - tfs.get_uuids()

                # Hops of differing classes bridged by a join read one physical frame: each waits on every
                # sibling's parent, else a hop may snapshot the frame before a sibling's parent landed in it.
                for group in hop_groups:
                    bridged: list[tuple[TransformFrameworkStep, UUID]] = [
                        (bh, bp) for bh, bp in group if isinstance(bh, TransformFrameworkStep)
                    ]
                    snapshot = {id(bh): frozenset(bh.required_uuids) for bh, _ in bridged}
                    for bh, bp in bridged:
                        for other, other_parent in bridged:
                            if (
                                other is not bh
                                and other.from_feature_group is not bh.from_feature_group
                                and other.from_framework == bh.from_framework
                                and self._parents_linked_by_join(bp, other_parent, step_adjacency, graph, memo)
                            ):
                                bh.required_uuids |= snapshot[id(other)] - bh.get_uuids()

                if len(hop_groups) > 1:
                    variant_errors: list[tuple[str, str, str]] = []
                    for index, group_a in enumerate(hop_groups):
                        for group_b in hop_groups[index + 1 :]:
                            for hop_a, parent_a in group_a:
                                for hop_b, parent_b in group_b:
                                    if hop_a.from_feature_group is not hop_b.from_feature_group:
                                        continue
                                    conflict = _conflicting_variants(parent_a, parent_b)
                                    if conflict is not None:
                                        message = self._conflicting_variants_error(
                                            ep, hop_a.from_feature_group, conflict[0], conflict[1], conflict[2]
                                        )
                                        variant_errors.append(
                                            (hop_a.from_feature_group.get_class_name(), str(conflict[0].name), message)
                                        )
                    if variant_errors:
                        raise ValueError(min(variant_errors)[2])
                    # Set iteration order of parents varies with the hash seed, so name groups in a stable order.
                    reps = sorted(
                        (group[0][0] for group in hop_groups),
                        key=lambda hop: (hop.from_feature_group.get_class_name(), hop.from_feature_group.__module__),
                    )
                    raise ValueError(self._conflicting_transform_hops_error(ep, reps[0], reps[1], reps[2:]))

                if own_frame_steps:
                    # Same-framework parents on different frames (replaces_rows() outputs) cannot be read together.
                    frames_by_framework: dict[type, dict[frozenset[UUID], list[UUID]]] = defaultdict(
                        lambda: defaultdict(list)
                    )
                    # Own-frame splits additionally require both join sides to remain visible.
                    serving = serving_joins(ep)
                    own_served = [
                        js
                        for js in planned_joins
                        if js.uuid in own_join_owner and consumers_by_token[js.uuid] & ep.get_uuids()
                    ]
                    serving_frame_uuids: set[UUID] = set()
                    for js in serving + own_served:
                        serving_frame_uuids |= js.destination_framework_uuids | js.source_framework_uuids | js.carriers
                    serving_owners = {owning_step_of.get(u, u) for u in serving_frame_uuids}
                    serving_owners |= {own_join_owner[js.uuid].uuid for js in own_served}
                    joined_key = frozenset({ep.uuid})
                    split_parents: list[tuple[UUID, type, frozenset[UUID]]] = []

                    def step_lineage(step_uuid: UUID) -> set[UUID]:
                        member = next(iter(cast(FeatureGroupStep, steps_by_uuid[step_uuid]).get_uuids()))
                        return {owning_step_of.get(u, u) for u in self._same_framework_lineage(member, graph, memo)}

                    for parent_uuid in set().union(*(edge_parents.get(m, set()) for m in ep.get_uuids())):
                        parent_framework = nodes[parent_uuid].feature.get_compute_framework()
                        if parent_framework == ep.compute_framework and any(
                            js in serving and self._reads_merged_frame(ep, js, parent_uuid)
                            for js in joins_by_feature.get(parent_uuid, ())
                        ):
                            frames_by_framework[parent_framework][joined_key].append(parent_uuid)
                            continue
                        lineage = self._same_framework_lineage(parent_uuid, graph, memo)
                        frame_key = frozenset(
                            owner for owner in (owning_step_of.get(u, u) for u in lineage) if owner in own_frame_steps
                        )
                        if lineage & serving_frame_uuids and frame_key <= serving_owners:
                            frames_by_framework[parent_framework][joined_key].append(parent_uuid)
                            continue
                        split_parents.append((parent_uuid, parent_framework, frame_key))
                    for parent_uuid, parent_framework, frame_key in split_parents:
                        seeded = [
                            other_key
                            for other_uuid, other_framework, other_key in split_parents
                            if other_framework == parent_framework
                            and seeds_frame(
                                owning_step_of[parent_uuid],
                                owning_step_of[other_uuid],
                                step_lineage,
                                lambda s: s in own_frame_steps,
                                lambda s: not cast(FeatureGroupStep, steps_by_uuid[s]).feature_group.replaces_rows(),
                            )
                        ]
                        widest = max(seeded, key=len, default=frame_key)
                        if any(not key <= widest for key in seeded):
                            widest = frame_key
                        frames_by_framework[parent_framework][widest].append(parent_uuid)
                    for frame_parents in frames_by_framework.values():
                        if len(frame_parents) < 2:
                            continue
                        reps_by_frame = sorted(
                            (
                                min(
                                    ((str(nodes[p].feature.name), nodes[p].feature_group_class) for p in members),
                                    key=lambda item: (item[0], item[1].get_class_name()),
                                )
                                for members in frame_parents.values()
                            ),
                            key=lambda item: (item[0], item[1].get_class_name()),
                        )
                        rep_a, rep_b = reps_by_frame[0][1], reps_by_frame[1][1]
                        linked = (
                            (joined_key in frame_parents and bool(serving or own_served))
                            or any(consumers_by_token[js.uuid] & ep.get_uuids() for js in planned_joins)
                        ) or any(
                            (
                                is_nominal_subclass(rep_a, js.link.left_feature_group)
                                and is_nominal_subclass(rep_b, js.link.right_feature_group)
                            )
                            or (
                                is_nominal_subclass(rep_b, js.link.left_feature_group)
                                and is_nominal_subclass(rep_a, js.link.right_feature_group)
                            )
                            for js in left_join_frameworks
                        )
                        owners = [
                            cast(FeatureGroupStep, steps_by_uuid[o])
                            for key in frame_parents
                            for o in sorted(key)
                            if o != ep.uuid
                        ]
                        filtered = sorted(self._filtered_name(o) for o in owners if o.own_frame_reason == "filter")
                        replaced = any(o.feature_group.replaces_rows() for o in owners)
                        raise ValueError(
                            self._split_frame_error(
                                ep,
                                reps_by_frame[0],
                                reps_by_frame[1],
                                linked,
                                filtered[0] if filtered and not replaced else None,
                            )
                        )
            else:
                raise ValueError(f"Element {ep} is not a valid element.")
            new_execution_plan.append(ep)

        pair_outcomes: list[str] = []
        tfs_by_uuid = {step.uuid: step for step in new_execution_plan if isinstance(step, TransformFrameworkStep)}
        redirects: dict[UUID, tuple[FeatureGroupStep, dict[UUID, tuple[TransformFrameworkStep, str]]]] = {}
        steps_by_uuid = {step.uuid: step for step in new_execution_plan}
        for pair_consumer, pair_hop, pair_parent in hop_same_framework_pairs:
            pair_outcome = self._order_hop_after_same_framework_parent(
                pair_consumer,
                pair_hop,
                pair_parent,
                new_execution_plan,
                steps_by_uuid,
                owning_step_of,
                graph,
                memo,
                join_steps=left_join_frameworks,
            )
            if isinstance(pair_outcome, tuple):
                by_hop_entry = redirects.setdefault(pair_consumer.uuid, (pair_consumer, {}))[1]
                previous = by_hop_entry.get(pair_hop.uuid)
                if previous is not None:
                    pair_outcome = (pair_outcome[0], min(previous[1], pair_outcome[1]))
                by_hop_entry[pair_hop.uuid] = pair_outcome
                need_to_upload_collector.add(pair_parent)
            elif pair_outcome is not None:
                pair_outcomes.append(pair_outcome)
            else:
                need_to_upload_collector.add(pair_parent)
        for redirect_consumer, by_hop in redirects.values():
            mirror_uuids = {mirror.uuid for mirror, _text in by_hop.values()}
            ambiguous = any(
                sum(1 for c, h, _p in hop_same_framework_pairs if c is redirect_consumer and h.uuid == hop_uuid) > 1
                for hop_uuid in by_hop
            )
            if ambiguous or len(mirror_uuids) != 1 or set(by_hop) != set(redirect_consumer.tfs_ids) & set(tfs_by_uuid):
                pair_outcomes.append(min(text for _mirror, text in by_hop.values()))
        if pair_outcomes:
            raise ValueError(min(pair_outcomes))
        for redirect_consumer, by_hop in redirects.values():
            mirror = next(iter(by_hop.values()))[0]
            redirect_consumer.tfs_ids = {mirror.uuid}
            redirect_consumer.features.any_uuid = mirror.uuid
            if mirror.private_copy:
                mirror.copy_readers |= redirect_consumer.get_uuids()
            for dropped_uuid in sorted(by_hop):
                dropped = tfs_by_uuid[dropped_uuid]
                mirror.order_after_uuids |= dropped.required_uuids
                redirect_consumer.required_uuids.discard(dropped.uuid)
                if not any(
                    dropped.uuid in step.required_uuids
                    or dropped.uuid in getattr(step, "order_after_uuids", ())
                    or (isinstance(step, FeatureGroupStep) and dropped.uuid in step.tfs_ids)
                    for step in new_execution_plan
                    if step is not dropped
                ) and not any(dropped.uuid in served for served in hop_serves.values()):
                    new_execution_plan.remove(dropped)
                    self.tfs_collection.pop(dropped, None)
            redirect_consumer.required_uuids.add(mirror.uuid)

        need_to_upload_collector |= self._order_joins_sharing_consumers(new_execution_plan, graph)

        # We define that every parent of a transform framework step needs to be uploaded.
        # This step is only relevant for multi processing.
        #
        # One pass over the finished plan, not one per appended step: the marking is
        # monotone (only ever set to True, and need_to_upload_collector only grows),
        # nothing inside add_tfs reads need_to_upload, and no step escapes the list
        # mid-build - so a step ends up marked iff it is non-disjoint from the FINAL
        # collector either way. That drops the pass from O(steps^2 * features) to
        # O(steps * features).
        for _ep in new_execution_plan:
            if isinstance(_ep, FeatureGroupStep):
                if not need_to_upload_collector.isdisjoint(_ep.get_uuids()):
                    _ep.need_to_upload = True

        # A hop's SOURCE-side cfw is credited via owed_tokens, letting it drop once read. Multi-route rule: a consumer
        # reaching two or more hops out of one source framework is credited by none, since one hop finishing could drop
        # the cfw while another still reads it. Per-source guard: a hop is ineligible when its OWN source data - not
        # merely its framework class - is also the source or destination of another JoinStep. The identity check is
        # OWNING-STEP granularity (which FeatureGroupStep produced the data), not true physical-cfw granularity:
        # several FeatureGroupSteps in one same-framework chain under a root can share ONE physical cfw instance at
        # runtime (ComputeFrameworkExecutor.add_compute_framework reuses an existing cfw whenever CfwManager.get_cfw_uuid
        # finds the feature in some cfw's children_if_root), so two different owning steps can disagree with true cfw
        # sharing. That can only make the guard MORE conservative, never less: the transitive children_if_root
        # membership check the runtime drop path applies downstream (see run.py's _drop_tfs_source_if_possible /
        # _drop_join_source_if_possible) still gates the actual drop on every real reader of the shared cfw, whatever
        # this guard decided. Scope: a join hop credits only its destination-framework consumer; APPEND/UNION hops
        # stay finalize-only.
        joinsteps_by_uuid: dict[UUID, JoinStep] = {js.uuid: js for js in left_join_frameworks}

        def _owning_step(feature_uuid: UUID) -> UUID:
            """The uuid of the FeatureGroupStep that owns a feature uuid; a bare feature uuid
            owns itself when it has no FeatureGroupStep of its own (hand-built steps, tests)."""
            return owning_step_of.get(feature_uuid, feature_uuid)

        # Route tokens and from_framework are recorded for every hop, eligible or not: an ineligible hop
        # still reads its source cfw, so it still counts as a route for the multi-route rule below.
        route_tokens_by_hop: dict[UUID, set[UUID]] = {}
        hop_from_framework: dict[UUID, type[ComputeFramework]] = {}
        eligible_hops: dict[UUID, TransformFrameworkStep] = {}
        # A hop's own source, keyed by hop uuid; always resolved (see the invariant checks below),
        # read by the transitive reach walk further down.
        hop_source_owner_by_hop: dict[UUID, UUID] = {}
        join_uuids_by_owner: dict[UUID, set[UUID]] = defaultdict(set)
        for js in joinsteps_by_uuid.values():
            for side_uuid in js.source_framework_uuids | js.destination_framework_uuids:
                join_uuids_by_owner[_owning_step(side_uuid)].add(js.uuid)
        for _ep in new_execution_plan:
            if not isinstance(_ep, TransformFrameworkStep):
                continue

            if _ep.link_id is None:
                served_joinstep_uuids: set[UUID] = set()
                route_tokens = {_ep.uuid}
            else:
                served_joinstep_uuids = hop_serves.get(_ep.uuid, set())
                route_tokens = set(served_joinstep_uuids)

            route_tokens_by_hop[_ep.uuid] = route_tokens
            hop_from_framework[_ep.uuid] = _ep.from_framework

            served_joinsteps = [joinsteps_by_uuid[uuid] for uuid in served_joinstep_uuids]
            if any(js.link.jointype in (JoinType.APPEND, JoinType.UNION) for js in served_joinsteps):
                continue

            # The hop's own source identity, normalized to the owning FeatureGroupStep: a plain
            # hop's source_step_uuid is already that owner; a join hop's source_framework_uuid is
            # the raw feature uuid the served JoinStep reads from, so it needs the same normalizing.
            # Both are always resolvable given how hops are built: a plain hop's source_step_uuid is
            # set unconditionally above (owning_step_of.get(parent, parent) never returns None), and
            # _validate_join_step_uuids guarantees every JoinStep - hence fill_tfs_by_joinstep's hop -
            # has a non-empty source_framework_uuids, so a join hop's source_framework_uuid is never
            # None either.
            if _ep.link_id is None:
                if _ep.source_step_uuid is None:
                    raise ValueError(
                        internal_invariant_error(
                            "Plain hop has no source_step_uuid.",
                            f"hop uuid={_ep.uuid}, from_framework={_ep.from_framework.get_class_name()}",
                            "add_tfs always sets source_step_uuid when building a plain hop.",
                        )
                    )
                hop_source_owner: UUID = _ep.source_step_uuid
            else:
                if _ep.source_framework_uuid is None:
                    raise ValueError(
                        internal_invariant_error(
                            "Join hop has no source_framework_uuid.",
                            f"hop uuid={_ep.uuid}, link_id={_ep.link_id}",
                            "_validate_join_step_uuids guarantees every JoinStep has a non-empty "
                            "source_framework_uuids.",
                        )
                    )
                hop_source_owner = _owning_step(_ep.source_framework_uuid)

            hop_source_owner_by_hop[_ep.uuid] = hop_source_owner

            if join_uuids_by_owner.get(hop_source_owner, set()) - served_joinstep_uuids:
                continue

            eligible_hops[_ep.uuid] = _ep

        hop_uuid_by_route_token: dict[UUID, UUID] = {
            token: hop_uuid for hop_uuid, tokens in route_tokens_by_hop.items() for token in tokens
        }

        feature_group_steps_by_uuid: dict[UUID, FeatureGroupStep] = {
            _ep.uuid: _ep for _ep in new_execution_plan if isinstance(_ep, FeatureGroupStep)
        }

        # A hop's credit extends past its own direct consumer to that consumer's same-framework
        # descendants, but only along the part of a descendant's dependency
        # chain that never branches away back to the hop's source, or to another hop out of a source
        # framework the multi-route rule below already treats as ambiguous. `_reach` walks a
        # FeatureGroupStep's required_uuids once, memoized: a hop-route token is a hop boundary,
        # crossed unconditionally and tagged with the hop's own source owner, while a same-framework
        # producer token is crossed only when frameworks match (tagged `None`, a bypass marker) and
        # folds in whatever that dependency itself already reaches. A raw ancestor token whose owner's
        # framework does NOT match is the ancestor set's own leftover bookkeeping - the same
        # dependency is already captured, framework-correctly, by its own hop token elsewhere in
        # required_uuids - so it is skipped rather than read as a spurious bypass.
        #
        # Complexity: required_uuids still holds the full transitive set, so each step scans O(N) tokens,
        # but a dependency already folded through a larger reach is skipped: O(N^2 log N) per chain, not O(N^3).
        #
        # Recursion depth: an explicit worklist, not native recursion, walks the dependency DAG below,
        # so an arbitrarily long single-framework chain cannot raise RecursionError; this assumes the
        # step dependency graph is acyclic, an invariant the rest of add_tfs already relies on.
        reach_cache: dict[UUID, dict[UUID, frozenset[UUID | None]]] = {}
        all_hops_cache: dict[UUID, frozenset[UUID]] = {}

        def _reach(start_uuid: UUID) -> dict[UUID, frozenset[UUID | None]]:
            cached = reach_cache.get(start_uuid)
            if cached is not None:
                return cached

            work: list[tuple[UUID, bool]] = [(start_uuid, False)]
            while work:
                step_uuid, dependencies_ready = work.pop()
                if step_uuid in reach_cache:
                    continue

                step = feature_group_steps_by_uuid.get(step_uuid)
                if step is None:
                    reach_cache[step_uuid] = {}
                    all_hops_cache[step_uuid] = frozenset()
                    continue

                if not dependencies_ready:
                    pending: list[UUID] = []
                    for token in step.required_uuids:
                        hop_uuid = hop_uuid_by_route_token.get(token)
                        if hop_uuid is not None:
                            owner = hop_source_owner_by_hop.get(hop_uuid)
                            if owner is not None and owner not in reach_cache:
                                pending.append(owner)
                            continue

                        dep_uuid = owning_step_of.get(token)
                        if dep_uuid is None or dep_uuid == step_uuid:
                            continue
                        dep_step = feature_group_steps_by_uuid.get(dep_uuid)
                        if dep_step is None or dep_step.compute_framework != step.compute_framework:
                            continue
                        if dep_uuid not in reach_cache:
                            pending.append(dep_uuid)

                    if pending:
                        work.append((step_uuid, True))
                        work.extend((dep_uuid, False) for dep_uuid in pending)
                        continue

                by_owner: dict[UUID, set[UUID | None]] = defaultdict(set)
                hops: set[UUID] = set()
                contributions: list[tuple[UUID, UUID | None]] = []
                for token in step.required_uuids:
                    hop_uuid = hop_uuid_by_route_token.get(token)
                    if hop_uuid is not None:
                        hops.add(hop_uuid)
                        owner = hop_source_owner_by_hop.get(hop_uuid)
                        if owner is not None:
                            contributions.append((owner, hop_uuid))
                        continue

                    dep_uuid = owning_step_of.get(token)
                    if dep_uuid is None or dep_uuid == step_uuid:
                        continue
                    dep_step = feature_group_steps_by_uuid.get(dep_uuid)
                    if dep_step is None or dep_step.compute_framework != step.compute_framework:
                        continue
                    contributions.append((dep_uuid, None))

                # A marker already at a key came from a fold that merged that dependency's whole reach and
                # hops, so skipping loses nothing; folding the largest reach first makes a chain fold one
                # dependency per step.
                contributions.sort(key=lambda c: len(reach_cache[c[0]]), reverse=True)
                for dep_uuid, marker in contributions:
                    if marker in by_owner.get(dep_uuid, ()):
                        continue
                    by_owner[dep_uuid].add(marker)
                    for other_owner, markers in reach_cache[dep_uuid].items():
                        by_owner[other_owner] |= markers
                    hops |= all_hops_cache[dep_uuid]

                reach_cache[step_uuid] = {owner: frozenset(markers) for owner, markers in by_owner.items()}
                all_hops_cache[step_uuid] = frozenset(hops)

            return reach_cache[start_uuid]

        owed_by_hop: dict[UUID, set[UUID]] = {hop_uuid: set() for hop_uuid in eligible_hops}
        for _consumer in new_execution_plan:
            if not isinstance(_consumer, FeatureGroupStep):
                continue

            owner_reach = _reach(_consumer.uuid)
            reached_hop_uuids = all_hops_cache[_consumer.uuid]
            frameworks_reached: dict[type[ComputeFramework], int] = defaultdict(int)
            for hop_uuid in reached_hop_uuids:
                frameworks_reached[hop_from_framework[hop_uuid]] += 1

            for markers in owner_reach.values():
                if len(markers) != 1:
                    continue
                (sole_marker,) = markers
                if sole_marker is None:
                    continue
                if frameworks_reached[hop_from_framework[sole_marker]] > 1:
                    continue
                hop = eligible_hops.get(sole_marker)
                if hop is None or (hop.link_id is not None and _consumer.compute_framework != hop.to_framework):
                    continue
                owed_by_hop[sole_marker].update(_consumer.get_uuids())

        for hop_uuid, owed in owed_by_hop.items():
            eligible_hops[hop_uuid].owed_tokens = frozenset(owed)

        return new_execution_plan

    def set_store_value_to_left_most_index_and_update_feature_group(
        self, inner_ep: FeatureGroupStep, store_val: UUID
    ) -> None:
        """
        Sets the `store_val` to the left-most index and updates the given feature group step.

        This is during runtime used to identify correct compute framework.

        Args:
            inner_ep (FeatureGroupStep): The step to update.
            store_val (UUID): The value to set as the latest UUID.
        """
        joinsteps = self.joinstep_collection.collection

        # Step 1: Identify all left-most and right-most indexes
        left_indexes: set[Index] = set()
        right_indexes: set[Index] = set()

        for js, _ in joinsteps.items():
            # Skip if the index does not belong to the FeatureGroupStep.
            if js.link.left_feature_group != inner_ep.feature_group:
                continue

            if not left_indexes:
                # Initialize with the first left and right indexes
                left_indexes.add(js.link.left_index)
                right_indexes.add(js.link.right_index)
                continue

            elif js.link.left_index in right_indexes:
                # If the left index is already in the right set, update both
                right_indexes.add(js.link.left_index)
                right_indexes.add(js.link.right_index)
                continue
            else:
                # Otherwise, add new left and right indexes
                left_indexes.add(js.link.left_index)
                right_indexes.add(js.link.right_index)

        # Step 2: Reduce to a single left-most index (Should be the only one left)
        for js, _ in joinsteps.items():
            _right = js.link.right_index
            # Use a copy of left_indexes to safely modify the set
            for left_index in list(left_indexes):
                if left_index == _right:
                    left_indexes.remove(left_index)

        if len(left_indexes) == 0:
            return

        if len(left_indexes) > 1:
            raise ValueError("Expected exactly one left-most index, but found multiple or none.")

        left_most_index = next(iter(left_indexes))  # Extract the single left-most index

        # Step 3: Update the relevant fields in `inner_ep` based on conditions
        right_memory_index: set[Index] = set()

        for js, _ in joinsteps.items():
            # Skip if the left index is already in the memory index
            if right_memory_index:
                if js.link.left_index in (right_memory_index):
                    continue

            # Initialize the memory index with the first right index
            if not right_memory_index:
                right_memory_index.add(js.link.right_index)

            # Only update when this is the left-most index and belongs to the join step's destination framework.
            if store_val == next(iter(js.destination_framework_uuids)) and left_most_index == js.link.left_index:
                inner_ep.tfs_ids = {store_val}
                inner_ep.features.any_uuid = store_val

    @staticmethod
    def _reject_mixed_member_bucket(
        link: Link,
        children_uuids: set[UUID],
        required_uuids: set[UUID],
        split: DeclaredSideSplit,
        frameworks: set[type[ComputeFramework]],
        graph: Graph,
    ) -> None:
        """One link side must not hold two members on one join framework."""
        if link.jointype in (JoinType.APPEND, JoinType.UNION):
            return
        nodes = graph.get_nodes()
        sides = (
            split.left_uuids_any_distance - split.right_uuids_any_distance,
            split.right_uuids_any_distance - split.left_uuids_any_distance,
        )
        for position, side in enumerate(sides):
            for framework in sorted(frameworks, key=lambda fw: fw.get_class_name()):
                bucket = {u for u in side & required_uuids if nodes[u].feature.get_compute_framework() == framework}
                if position == 1:
                    bucket = set(narrow_by_right_index(link, bucket, lambda u: [nodes[u].feature])) or bucket
                classes = sorted({nodes[u].feature_group_class for u in bucket}, key=lambda cls: cls.__name__)
                if len(classes) < 2:
                    continue
                first, second = classes[0], classes[1]
                for consumer in sorted(children_uuids):
                    read = graph.parent_to_children_mapping.get(consumer, set())
                    if len({nodes[u].feature_group_class for u in bucket & read}) > 1:
                        name = nodes[consumer].feature_group_class.__name__
                        raise ValueError(one_framework_members_reason(name, link, first, second) + ".")
                consumers = ", ".join(sorted({nodes[c].feature_group_class.__name__ for c in children_uuids}))
                raise ValueError(several_consumers_members_reason(consumers, link, first, second) + ".")

    @staticmethod
    def _validate_join_step_uuids(
        link: Link,
        destination_framework_uuids: set[UUID],
        source_framework_uuids: set[UUID],
    ) -> None:
        """Both JoinStep sides must name a parent; the runtime reads only the destination with next(iter(...))."""
        if not destination_framework_uuids or not source_framework_uuids:
            raise ValueError(
                internal_invariant_error(
                    "_build_join resolved an empty destination_framework_uuids or source_framework_uuids.",
                    f"link={link}, destination_framework_uuids={destination_framework_uuids}, "
                    f"source_framework_uuids={source_framework_uuids}",
                )
            )

    def _build_decisions(self, decisions: list[JoinDecision]) -> list[JoinStep]:
        join_steps: list[JoinStep] = []
        for decision in decisions:
            js = self._build_join(decision)
            if decision.fanned_out:
                js.split_consumers = decision.consumers
            join_steps.append(js)
        return join_steps

    def decide_link_joins(
        self,
        keys: list[LinkFrameworkTrekker],
        link_trekker: LinkTrekker,
        graph: Graph,
        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep],
        child_links: dict[UUID, set[LinkFrameworkTrekker]] | None = None,
        owning_steps: Mapping[UUID, UUID] | None = None,
    ) -> dict[LinkFrameworkTrekker, list[JoinDecision]]:
        """Phase 1: decide every part of each key of one link; writes nothing to the plan."""
        if child_links is None:
            child_links = self.invert_link_trekker(link_trekker)
        decided = {key: self._decide_key(key, link_trekker, graph, pre_execution_plan, child_links) for key in keys}
        return self._order_link_joins(decided, pre_execution_plan, owning_steps)

    @staticmethod
    def _owning_steps(pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep]) -> dict[UUID, UUID]:
        """Feature uuid to the uuid of the FeatureGroupStep owning it."""
        return {
            feature_uuid: step.uuid
            for step in pre_execution_plan
            if isinstance(step, FeatureGroupStep)
            for feature_uuid in step.get_uuids()
        }

    def _order_link_joins(
        self,
        decided: dict[LinkFrameworkTrekker, list[JoinDecision]],
        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep],
        owning_steps: Mapping[UUID, UUID] | None = None,
    ) -> dict[LinkFrameworkTrekker, list[JoinDecision]]:
        """Name each decision's destination owner and the earlier joins of its link it runs after."""
        accepted = [d for decisions in decided.values() for d in decisions]
        owning_step_of = owning_steps if owning_steps is not None else self._owning_steps(pre_execution_plan)
        open_by_framework: dict[type[ComputeFramework], set[UUID]] = defaultdict(set)
        ordered: list[JoinDecision] = []
        replaced: dict[UUID, JoinDecision] = {}
        for decision in accepted:
            destination_uuids = self._join_side_uuids(decision)[2]
            owner = frozenset(owning_step_of.get(u, u) for u in destination_uuids)
            destination, source = decision.destination_framework, decision.source_framework
            if destination != source:
                runs_after = open_by_framework[destination] | open_by_framework[source]
                open_by_framework[destination] = {decision.token}
                open_by_framework[source] = {decision.token}
            else:
                runs_after = {e.token for e in ordered if e.destination_owner & owner}
                open_by_framework[destination].add(decision.token)
            placed = replace(decision, destination_owner=owner, runs_after=frozenset(runs_after))
            ordered.append(placed)
            replaced[decision.token] = placed
        return {key: [replaced[d.token] for d in decisions] for key, decisions in decided.items()}

    def _decide_key(
        self,
        link_fw: LinkFrameworkTrekker,
        link_trekker: LinkTrekker,
        graph: Graph,
        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep],
        child_links: dict[UUID, set[LinkFrameworkTrekker]],
    ) -> list[JoinDecision]:
        link = link_fw[0]
        destination_framework = link_fw[1]
        source_framework = link_fw[2]

        if link.jointype == JoinType.RIGHT:
            destination_framework = link_fw[2]
            source_framework = link_fw[1]

        # This gets the id of the children which needs the link to be calculated.
        children_uuids: set[UUID] = set()

        children_uuids.update(link_trekker.data.get(link_fw, set()))

        if link.jointype == JoinType.RIGHT and link_fw[1] != link_fw[2] and children_uuids:
            child_frameworks = {graph.get_nodes()[u].feature.get_compute_framework() for u in children_uuids}
            if child_frameworks == {link_fw[1]}:
                # Consumers sit on the left side's framework only: the join runs there, like INNER.
                destination_framework = link_fw[1]
                source_framework = link_fw[2]

        swap_merge_sides = False

        if len(children_uuids) == 0:
            # No child needs the declared orientation, so destination and source are the other way around.
            destination_framework = link_fw[2]
            source_framework = link_fw[1]
            # The join then executes in the right feature group's framework, so the merge arguments are inverted.
            swap_merge_sides = True

            children_uuids.update(link_trekker.data.get((link, destination_framework, source_framework), set()))

            if len(children_uuids) == 0:
                raise ValueError(f"Link {link} has no matching uuids.")

        children_uuids = self.reduce_children_to_one_level(children_uuids, graph)

        parts: list[tuple[set[UUID], JoinSide | None, bool, bool]] = []
        for star_children in self._split_by_star(link, children_uuids, child_links):
            for component, varying_side in self._independent_link_children(link, star_children, graph):
                pieces = self._split_by_carrier_frame(
                    link, component, varying_side, {destination_framework, source_framework}, graph
                )
                parts.extend((members, side, beside, len(pieces) > 1) for members, side, beside in pieces)
        decisions = (
            self._decide_part(
                link_fw,
                link_trekker,
                graph,
                pre_execution_plan,
                component,
                destination_framework,
                source_framework,
                swap_merge_sides,
                varying_side,
                beside_carried,
                is_split,
            )
            for component, varying_side, beside_carried, is_split in parts
        )
        return [decision for decision in decisions if decision is not None]

    def _split_by_star(
        self, link: Link, children: set[UUID], child_links: Mapping[UUID, set[LinkFrameworkTrekker]]
    ) -> list[set[UUID]]:
        """Group children by the links of their star; children computed by one step stay in one part."""
        step_index = self._feature_set_index()
        stars: dict[UUID, set[UUID]] = {}
        for child in sorted(children):
            by_group: dict[type[FeatureGroup], list[Link]] = defaultdict(list)
            for other in (link, *(t[0] for t in child_links.get(child, ()))):
                if other is link or other.left_feature_group is not other.right_feature_group:
                    by_group[other.left_feature_group].append(other)
                    by_group[other.right_feature_group].append(other)
            star: set[UUID] = {link.uuid}
            seen = {link.left_feature_group, link.right_feature_group}
            queue = list(seen)
            while queue:
                for other in by_group[queue.pop()]:
                    star.add(other.uuid)
                    for group in (other.left_feature_group, other.right_feature_group):
                        if group not in seen:
                            seen.add(group)
                            queue.append(group)
            stars[child] = star
        by_step: dict[int, set[UUID]] = {}
        for child in sorted(children):
            by_step.setdefault(step_index[child][-1], set()).update(stars[child])
        by_star: dict[frozenset[UUID], set[UUID]] = {}
        for child in sorted(children):
            by_star.setdefault(frozenset(by_step[step_index[child][-1]]), set()).add(child)
        return list(by_star.values())

    def _split_by_carrier_frame(
        self,
        link: Link,
        component: set[UUID],
        varying_side: JoinSide | None,
        frameworks: set[type[ComputeFramework]],
        graph: Graph,
    ) -> list[tuple[set[UUID], JoinSide | None, bool]]:
        """Split consumers reading a side through one carrier step and directly; the direct part is flagged."""
        unsplit = [(component, varying_side, False)]
        if link.jointype in (JoinType.APPEND, JoinType.UNION) or len(component) < 2:
            return unsplit
        # Same framework scope _decide_part uses for same-framework joins; the scan here stays per child.
        side_frameworks = frameworks if len(frameworks) == 1 else None
        by_carriers: dict[frozenset[UUID], set[UUID]] = {}
        for child in sorted(component):
            split = split_by_declared_side(link, set(graph.parent_to_children_mapping[child]), graph)
            carriers, sides, _ = self._carrier_scan({child}, split, graph, frameworks, side_frameworks)
            if len(sides) > 1:
                return unsplit
            by_carriers.setdefault(carriers, set()).add(child)
        carried_keys = [key for key in by_carriers if key]
        if len(by_carriers) < 2 or len(carried_keys) != 1:
            return unsplit
        carried_children = by_carriers[carried_keys[0]]
        carried_split = split_by_declared_side(
            link, {p for c in carried_children for p in graph.parent_to_children_mapping[c]}, graph
        )
        _, carriers_on_left = self._join_carriers(carried_children, carried_split, frameworks, graph, side_frameworks)
        side = JoinSide.LEFT if carriers_on_left else JoinSide.RIGHT
        return [(members, side, not key) for key, members in by_carriers.items()]

    def _independent_link_children(
        self, link: Link, children_uuids: set[UUID], graph: Graph
    ) -> list[tuple[set[UUID], JoinSide | None]]:
        """Split children reading disjoint side steps (e.g. option variants), each getting a join, with the varying side."""
        step_index = self._feature_set_index()
        components: list[tuple[set[UUID], set[int]]] = []
        side_steps: dict[UUID, tuple[frozenset[int], frozenset[int]]] = {}
        for child in sorted(children_uuids):
            split = split_by_declared_side(link, set(graph.parent_to_children_mapping[child]), graph)
            left = frozenset(step_index[uuid][-1] for uuid in split.left_uuids_any_distance if uuid in step_index)
            right = frozenset(step_index[uuid][-1] for uuid in split.right_uuids_any_distance if uuid in step_index)
            steps = set(left | right)
            if not steps:
                return [(children_uuids, None)]
            side_steps[child] = (left, right)
            linked = [component for component in components if component[1] & steps]
            merged = (
                {child}.union(*(component[0] for component in linked)),
                steps.union(*(component[1] for component in linked)),
            )
            components = [component for component in components if component not in linked] + [merged]
        nodes = graph.get_nodes()
        result: list[tuple[set[UUID], JoinSide | None]] = []
        for members, _ in components:
            by_variant: dict[tuple[type[FeatureGroup], str], list[UUID]] = {}
            for member in sorted(members):
                key = (nodes[member].feature_group_class, str(nodes[member].name))
                by_variant.setdefault(key, []).append(member)
            conflicting = any(
                len({side_steps[v][0] for v in variants}) > 1 or len({side_steps[v][1] for v in variants}) > 1
                for variants in by_variant.values()
            )
            if not conflicting:
                result.append((members, None))
                continue
            fan_out = self._split_by_varying_side(members, side_steps)
            result.extend(fan_out)
        return result

    @staticmethod
    def _split_by_varying_side(
        members: set[UUID], side_steps: dict[UUID, tuple[frozenset[int], frozenset[int]]]
    ) -> list[tuple[set[UUID], JoinSide]]:
        """One part per group of members sharing a varying-side step."""
        if len({side_steps[m][0] for m in members}) == 1:
            index, varying = 1, JoinSide.RIGHT
        elif len({side_steps[m][1] for m in members}) == 1:
            index, varying = 0, JoinSide.LEFT
        else:
            raise ValueError(
                internal_invariant_error(
                    "option variants read differing variants of both join sides in one component.",
                    f"members={sorted(members)}",
                )
            )
        parts: list[tuple[set[UUID], set[int]]] = []
        for member in sorted(members):
            steps = set(side_steps[member][index])
            linked = [part for part in parts if part[1] & steps]
            merged = ({member}.union(*(p[0] for p in linked)), steps.union(*(p[1] for p in linked)))
            parts = [part for part in parts if part not in linked] + [merged]
        return [(part[0], varying) for part in parts]

    @staticmethod
    def _named(graph: Graph, uuids: set[UUID] | frozenset[UUID]) -> str:
        nodes = graph.get_nodes()
        return ", ".join(
            sorted(
                f"{format_feature_group_class(nodes[u].feature_group_class)} "
                f"({nodes[u].feature.get_compute_framework().get_class_name()})"
                for u in uuids
            )
        )

    @staticmethod
    def _polymorphic_member(
        split: DeclaredSideSplit, graph: Graph, frameworks: set[type[ComputeFramework]]
    ) -> UUID | None:
        """First side member beyond the nearest split that runs on one of `frameworks`."""
        nodes = graph.get_nodes()
        beyond = (split.left_uuids_any_distance | split.right_uuids_any_distance) - split.left_uuids - split.right_uuids
        return next((u for u in sorted(beyond) if nodes[u].feature.get_compute_framework() in frameworks), None)

    def _decide_part(
        self,
        link_fw: LinkFrameworkTrekker,
        link_trekker: LinkTrekker,
        graph: Graph,
        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep],
        children_uuids: set[UUID],
        destination_framework: type[ComputeFramework],
        source_framework: type[ComputeFramework],
        swap_merge_sides: bool,
        varying_side: JoinSide | None,
        beside_carried: bool,
        fanned_out: bool,
    ) -> JoinDecision | None:
        """The decision for one part, or None when a consumer does not accept the orientation."""
        link = link_fw[0]
        entered_same_framework = destination_framework == source_framework

        # This gets the parent ids of the joinstep, which needs to be calculated before the link.
        parent_uuids: set[UUID] = set()
        for uuid in children_uuids:
            parent_uuids.update(graph.parent_to_children_mapping[uuid])

        split = split_by_declared_side(link, parent_uuids, graph)

        declared_left_frameworks = {graph.get_nodes()[u].feature.get_compute_framework() for u in split.left_uuids}
        declared_right_frameworks = {graph.get_nodes()[u].feature.get_compute_framework() for u in split.right_uuids}

        carried_left: bool | None = None
        if link.jointype not in (JoinType.APPEND, JoinType.UNION) and destination_framework != source_framework:
            scanned, scanned_sides, _ = self._carrier_scan(
                children_uuids, split, graph, {destination_framework, source_framework}
            )
            if scanned and len(scanned_sides) == 1:
                # The join runs on the consumers' framework; the carrier frame hops in there.
                consumer_frameworks = {graph.get_nodes()[c].feature.get_compute_framework() for c in children_uuids}
                scanned_left = next(iter(scanned_sides))
                carried_fws, other_fws = (
                    (declared_left_frameworks, declared_right_frameworks)
                    if scanned_left
                    else (declared_right_frameworks, declared_left_frameworks)
                )
                if len(consumer_frameworks) == 1 and consumer_frameworks <= {destination_framework, source_framework}:
                    consumer_framework = next(iter(consumer_frameworks))
                    if consumer_framework in other_fws and consumer_framework not in carried_fws:
                        destination_framework = source_framework = consumer_framework
                        carried_left = scanned_left
                    elif consumer_framework in carried_fws:
                        if consumer_framework == source_framework:
                            source_framework = destination_framework
                        destination_framework = consumer_framework
                    else:
                        member = self._polymorphic_member(split, graph, {consumer_framework})
                        name = (
                            format_feature_group_class(graph.get_nodes()[member].feature_group_class)
                            if member is not None
                            else "A side member"
                        )
                        raise ValueError(
                            f"The consumers {self._named(graph, children_uuids)} of {link} read a link side through "
                            f"the carriers {self._named(graph, scanned)}, but {name} is a member of that side on "
                            f"{consumer_framework.get_class_name()}, and one consumer cannot join members of one link "
                            "side on different compute frameworks. Read one member of the link side per consumer."
                        )
                else:
                    member = self._polymorphic_member(split, graph, {destination_framework, source_framework})
                    message = (
                        f"The consumers {self._named(graph, children_uuids)} of {link} read through the carriers "
                        f"{self._named(graph, scanned)}, but the join runs on "
                        f"{destination_framework.get_class_name()} and {source_framework.get_class_name()}."
                    )
                    if member is not None:
                        name = format_feature_group_class(graph.get_nodes()[member].feature_group_class)
                        message += (
                            f" {name} is a polymorphic member of a link side and sets one of those frameworks."
                            " Read one member of the link side per consumer."
                        )
                    else:
                        message += " Compute the consumer on one of the join's frameworks."
                    raise ValueError(message)

        widened_right_frameworks = {
            graph.get_nodes()[u].feature.get_compute_framework()
            for u in split.right_uuids_any_distance - split.left_uuids
        }

        # The order shows which items should be added first.
        # Thus, we need to make sure that higher ordered links are calculated first.
        order_uuids: set[UUID] = set()
        for k, v in link_trekker.order.items():
            if link.uuid in v:
                order_uuids.add(k)
        required_uuids = parent_uuids | order_uuids

        # Hoisted above the case-override loop: a case helper's result is in declared left/right
        # order, so orienting it needs swap_sides.
        swap_sides = self.swap_merge_sides_by_declared_side(
            destination_framework=destination_framework,
            source_framework=source_framework,
            trekker_left_framework=link_fw[1],
            declared_left_frameworks=declared_left_frameworks,
            declared_right_frameworks=declared_right_frameworks,
            widened_right_frameworks=widened_right_frameworks,
            fallback=swap_merge_sides,
            jointype=link.jointype,
        )
        if carried_left is not None:
            swap_sides = not carried_left

        # This part is for handling specific join cases. Currently, we only deal with equal feature groups.
        bound_buckets: tuple[frozenset[UUID], frozenset[UUID]] | None = None
        for children_uuid in children_uuids:
            children_fw = graph.get_nodes()[children_uuid].feature.get_compute_framework()

            # This runs with the assumption that children_uuids is exactly 1.
            result = self.is_valid_join_step(link_fw, children_fw, children_uuid, graph)
            if result is False:
                return None
            elif result is True:
                pass
            elif carried_left is None:
                # case_link_fw_is_equal_to_children_fw and case_link_equal_feature_groups both
                # guarantee, by construction, that result[0] runs on link_fw[1] and result[1] runs
                # on link_fw[2]; unlike the nearest-split-derived swap_sides, that framework
                # identity cannot disagree with which side the case helper actually bound. Only
                # fall back to swap_sides when the frameworks coincide and identity cannot decide.
                # The destination side follows the same identity, so the record and the merge
                # argument order agree with the parents actually bound.
                first, second = frozenset(result[0]), frozenset(result[1])
                if destination_framework != source_framework:
                    if destination_framework == link_fw[1]:
                        bound_buckets = (first, second)
                        swap_sides = False
                    else:
                        bound_buckets = (second, first)
                        swap_sides = True
                elif swap_sides:
                    bound_buckets = (second, first)
                else:
                    bound_buckets = (first, second)

        carriers: frozenset[UUID] = frozenset()
        shared_source = False
        shared_destination = False
        append_sides: AppendOrUnionSides | None = None
        side = JoinSide.RIGHT if swap_sides else JoinSide.LEFT
        if link.jointype in (JoinType.APPEND, JoinType.UNION):
            append_sides = self.resolve_append_or_union_sides(
                link, link_fw, required_uuids, graph, pre_execution_plan, children_uuids
            )
            destination_framework = append_sides.destination_framework
            source_framework = append_sides.source_framework
            side = JoinSide.LEFT
        else:
            carriers, carriers_on_left = self._join_carriers(
                children_uuids,
                split,
                {destination_framework, source_framework},
                graph,
                {destination_framework} if entered_same_framework else None,
            )
            if carriers and (side is JoinSide.LEFT) != carriers_on_left:
                side = JoinSide.LEFT if carriers_on_left else JoinSide.RIGHT

            # Joins fanned out over one shared side must not all merge into that side's frame.
            if beside_carried and not carriers:
                shared_destination = True
            elif varying_side is not None and not carriers and side is not varying_side:
                if destination_framework == source_framework:
                    side = varying_side
                else:
                    shared_destination = True
            shared_source = varying_side is not None and destination_framework == source_framework

        self._reject_mixed_member_bucket(
            link, children_uuids, required_uuids, split, {destination_framework, source_framework}, graph
        )

        buckets: tuple[frozenset[UUID], frozenset[UUID]] | None = None
        if append_sides is None:
            if carried_left is not None:
                buckets = (
                    (split.left_uuids, split.right_uuids) if carried_left else (split.right_uuids, split.left_uuids)
                )
            elif bound_buckets is not None:
                buckets = bound_buckets
            else:
                # This filters the parents to only the one with the final compute framework.
                nodes = graph.get_nodes()
                buckets = (
                    frozenset(
                        u for u in parent_uuids if nodes[u].feature.get_compute_framework() == destination_framework
                    ),
                    frozenset(u for u in parent_uuids if nodes[u].feature.get_compute_framework() == source_framework),
                )

        return JoinDecision(
            link_fw=link_fw,
            consumers=frozenset(children_uuids),
            parent_uuids=frozenset(parent_uuids),
            order_uuids=frozenset(order_uuids),
            split=split,
            destination_framework=destination_framework,
            source_framework=source_framework,
            buckets_inverted=swap_sides,
            destination_side=side,
            carriers=carriers,
            shared_source=shared_source,
            shared_destination=shared_destination,
            buckets=buckets,
            append_sides=append_sides,
            fanned_out=fanned_out,
            token=uuid4(),
        )

    @staticmethod
    def _join_side_uuids(
        decision: JoinDecision,
    ) -> tuple[frozenset[UUID], frozenset[UUID], frozenset[UUID], frozenset[UUID]]:
        """The (left, right, destination, source) feature uuids a decision joins."""
        split = decision.split
        sides = decision.append_sides
        if sides is not None:
            left_uuids = frozenset({sides.left_uuid})
            right_uuids = frozenset({sides.right_uuid})
            join_uuids_left, join_uuids_right = left_uuids, right_uuids
        else:
            if decision.buckets is None:
                raise ValueError(
                    internal_invariant_error(
                        "A join decision without append sides must carry its destination and source buckets.",
                        f"link={decision.link_fw[0]}, token={decision.token}",
                    )
                )
            destination, source = decision.buckets
            resolved_left, resolved_right = (
                (source, destination) if decision.buckets_inverted else (destination, source)
            )
            left_from_split = split.left_uuids & resolved_left
            right_from_split = split.right_uuids & resolved_right
            if (
                split.left_uuids <= resolved_left
                and split.right_uuids <= resolved_right
                and split.left_uuids != split.right_uuids
            ):
                left_uuids, right_uuids = split.left_uuids, split.right_uuids
            elif left_from_split and right_from_split and left_from_split != right_from_split:
                # The full containment check failed (the declared side spans more than one framework), but
                # intersecting the declared split with the framework-resolved buckets still recovers the
                # declared-side members that fall in this step's own framework bucket, and drops any
                # unrelated parent that only shares a framework with one side. A declared-side member
                # sitting in the *other* bucket is not recovered here; it belongs to a different join
                # step/framework hop and is dropped by design.
                left_uuids, right_uuids = left_from_split, right_from_split
            else:
                # Kept to declared members; a same-framework self link lands here too.
                left_uuids = resolved_left & split.left_uuids_any_distance
                right_uuids = resolved_right & split.right_uuids_any_distance

            # Any-distance widening keeps a nearer wrong-framework sibling from hiding a farther, correct one.
            join_uuids_left = resolved_left & split.left_uuids_any_distance
            join_uuids_right = resolved_right & split.right_uuids_any_distance

        destination_uuids, source_uuids = (
            (join_uuids_right, join_uuids_left)
            if decision.destination_side is JoinSide.RIGHT
            else (join_uuids_left, join_uuids_right)
        )
        return left_uuids, right_uuids, frozenset(destination_uuids), frozenset(source_uuids)

    def _build_join(self, decision: JoinDecision) -> JoinStep:
        """Phase 2: build the record and JoinStep a decision describes; no side or framework choice here."""
        link = decision.link_fw[0]
        side = decision.destination_side
        join_step_required_uuids = set(decision.parent_uuids)
        if decision.append_sides is None:
            join_step_required_uuids |= decision.order_uuids
        left_uuids, right_uuids, destination_uuids, source_uuids = self._join_side_uuids(decision)
        self._validate_join_step_uuids(link, set(destination_uuids), set(source_uuids))

        record = ResolvedJoin(
            link_uuid=link.uuid,
            jointype=link.jointype,
            left=build_resolved_join_side(
                link.left_feature_group, link.left_index, left_uuids, self.declared_frameworks
            ),
            right=build_resolved_join_side(
                link.right_feature_group, link.right_index, right_uuids, self.declared_frameworks
            ),
            destination_side=side,
            destination_uuids=frozenset(destination_uuids),
            source_uuids=frozenset(source_uuids),
            destination_framework=decision.destination_framework,
            source_framework=decision.source_framework,
            consumers=decision.consumers,
            depends_on=frozenset(),
            token=decision.token,
        )
        js = JoinStep(
            link=link,
            destination_framework=record.destination_framework,
            source_framework=record.source_framework,
            required_uuids=join_step_required_uuids,
            destination_framework_uuids=set(record.destination_uuids),
            source_framework_uuids=set(record.source_uuids),
            swap_merge_sides=record.inverted,
            token=record.token,
            carriers=decision.carriers,
            shared_source=decision.shared_source,
            shared_destination=decision.shared_destination,
        )
        js.runs_after_joins = decision.runs_after
        self.planned_records.append(record)

        # This makes sure that we do not write on the same datasets due to overlapping joins at once.
        self.joinstep_collection.add(js)
        return js

    @staticmethod
    def swap_merge_sides_by_declared_side(
        destination_framework: type[ComputeFramework],
        source_framework: type[ComputeFramework],
        trekker_left_framework: type[ComputeFramework],
        declared_left_frameworks: set[type[ComputeFramework]],
        declared_right_frameworks: set[type[ComputeFramework]],
        widened_right_frameworks: set[type[ComputeFramework]],
        fallback: bool,
        jointype: JoinType,
    ) -> bool:
        """The declared left group's data must stay the merge engine's left argument, wherever the join runs.

        Declared-side membership decides first, whenever exactly one side names the destination framework.
        For a key in declared order, `_decide_key` sets destination_framework to link_fw[2] for JoinType.RIGHT
        (unless it moved the join onto link_fw[1] because the consumers only run there), and link_fw[2] is
        the declared right framework, so membership settles on right. For a key
        reversed upstream by `LinkTrekker.invert_link`, link_fw[2] instead holds the declared left framework,
        and membership settles on left just the same, before the jointype check below ever runs; that is why
        the jointype check is ordered after the membership checks, not before it. See
        `test_a_right_join_reached_through_a_reversed_key_keeps_the_declared_merge_sides` for that reversed
        case. Only when membership is genuinely ambiguous (both sides silent, or both claiming the
        destination framework, which happens when left and right share one framework) does a RIGHT join fall
        through to jointype, which then always resolves to the declared right side. For other jointypes the
        trekker key breaks the tie instead: destination is always one of the key's two framework positions.
        ``trekker_left_framework`` is that key's first position (``link_fw[1]``): it is the destination
        exactly when `_decide_key` kept the queued (non-flipped) orientation, and the source when it flipped.
        It does not reliably mean "declared left", for the same reversed-key reason above. Links keyed on one
        single framework make the tie-break tautological, so the trekker-flip fallback stays for that case:
        it is a common path in practice, not a rare or unreachable one, hit by ordinary same-framework
        INNER/LEFT/APPEND/UNION/ASOF joins and self-joins throughout the test suite. When destination and
        source frameworks differ, a single-sided membership answer is trusted only after checking the other
        side's full (any-distance) candidates for a competing claim on the destination framework."""
        holds_left = destination_framework in declared_left_frameworks
        holds_right = destination_framework in declared_right_frameworks

        moved_left = destination_framework == trekker_left_framework
        if jointype == JoinType.RIGHT and destination_framework != source_framework and not moved_left:
            if holds_left and not holds_right and destination_framework in widened_right_frameworks:
                # A farther, non-canonical right parent also sits on the destination framework, so the
                # nearest-only split's silence on the right side is not real ambiguity-free evidence.
                holds_right = True

        if holds_left and not holds_right:
            return False
        if holds_right and not holds_left:
            return True
        if jointype == JoinType.RIGHT:
            return True
        if destination_framework != source_framework:
            return destination_framework != trekker_left_framework
        return fallback

    def find_fg_per_uuid(
        self, pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep], uuid: UUID
    ) -> type[FeatureGroup]:
        """
        This function finds the feature group per UUID in the pre_execution_plan.

        This can certainly be optimized, but for now, this is the easiest.
        """
        for element in pre_execution_plan:
            if isinstance(element, FeatureGroupStep):
                if uuid in element.get_uuids():
                    return element.feature_group
        raise ValueError(f"Feature group for UUID {uuid} not found.")

    @staticmethod
    def _append_or_union_orientation_error(
        link: Link,
        side: str,
        queued_framework: type[ComputeFramework],
        resolved_framework: type[ComputeFramework],
    ) -> str:
        return (
            f"{link.jointype.value} link {link} cannot run: the {side} side was queued on "
            f"{queued_framework.get_class_name()}, but the link's declared {side} index feature resolves to "
            f"{resolved_framework.get_class_name()}.\n"
            "One possible cause is that the link got scheduled in an inverted orientation; unlike INNER/LEFT/RIGHT "
            "links, APPEND and UNION links do not support inversion.\n"
            "Resolution: keep the link's declared left/right sides aligned with the compute frameworks its "
            "features resolve to."
        )

    def resolve_append_or_union_sides(
        self,
        link: Link,
        link_fw: LinkFrameworkTrekker,
        required_uuids: set[UUID],
        graph: Graph,
        pre_execution_plan: list[LinkFrameworkTrekker | FeatureGroupStep],
        readers: Collection[UUID],
    ) -> AppendOrUnionSides:
        """Resolve the left/right feature uuids and frameworks for an APPEND or UNION link; neither
        inverts, so the resolved sides stay in declared order."""

        # Unpack link-related data
        left_index, right_index = link.left_index, link.right_index
        left_feature_group, right_feature_group = link.left_feature_group, link.right_feature_group

        # Initialize variables for feature UUIDs and frameworks
        left_feature_uuid = None
        right_feature_uuid = None
        destination_framework, source_framework = link_fw[1], link_fw[2]
        below: set[UUID] = set().union(*(graph.parent_to_children_mapping.get(r, set()) for r in readers))

        # Identify the left and right feature UUIDs
        for uuid in required_uuids:
            # Skip non-feature UUIDs
            if uuid not in graph.get_nodes():
                continue

            # Get the feature, its index and feature groups
            feature = graph.get_nodes()[uuid].feature
            feature_feature_group = self.find_fg_per_uuid(pre_execution_plan, uuid)
            feature_indexes = self._stacking_indexes(uuid, (readers, below), graph)

            # Match the left index and feature group
            if left_index in feature_indexes and feature_feature_group == left_feature_group:
                if left_feature_uuid is not None:
                    raise ValueError(f"Are the indexes for append or union set double? {left_index}")
                destination_framework = feature.get_compute_framework()
                left_feature_uuid = uuid

            # Match the right index and feature group
            if right_index in feature_indexes and feature_feature_group == right_feature_group:
                if right_feature_uuid is not None:
                    raise ValueError(f"Are the indexes for append or union set double? {right_index}")
                right_feature_uuid = uuid
                source_framework = feature.get_compute_framework()

        # Validate that both feature UUIDs are identified
        if left_feature_uuid is None or right_feature_uuid is None:
            raise ValueError(
                f"Are the indexes for the append or union set correctly? {left_index.index, right_index.index}"
            )

        if link_fw[1] != destination_framework:
            raise ValueError(self._append_or_union_orientation_error(link, "left", link_fw[1], destination_framework))

        if link_fw[2] != source_framework:
            raise ValueError(self._append_or_union_orientation_error(link, "right", link_fw[2], source_framework))

        return AppendOrUnionSides(destination_framework, source_framework, left_feature_uuid, right_feature_uuid)

    def _stacking_indexes(self, uuid: UUID, tiers: tuple[Collection[UUID], ...], graph: Graph) -> set[Index]:
        """The index= the first tier of readers wrote on a feature, else the one the feature holds."""
        # An input that several readers share holds the index= of the first one only.
        for readers in tiers:
            written = {self.reader_indexes[r][uuid] for r in readers if uuid in self.reader_indexes.get(r, {})}
            if written:
                return written
        index = graph.get_nodes()[uuid].feature.index
        return set() if index is None else {index}

    def reduce_children_to_one_level(self, children_uuids: set[UUID], graph: Graph) -> set[UUID]:
        """
        We reduce the children to one level. This is needed for the joinstep creation.
        """

        new_children_uuids: set[UUID] = copy(children_uuids)
        for child in children_uuids:
            child_of_child = graph.adjacency_list[child]

            for c_o_c in child_of_child:
                if c_o_c in children_uuids:
                    new_children_uuids.discard(c_o_c)

        return new_children_uuids

    def is_valid_join_step(
        self,
        link_fw: LinkFrameworkTrekker,
        children_fw: type[ComputeFramework],
        children_uuid: UUID,
        graph: Graph,
    ) -> bool | tuple[set[UUID], set[UUID]]:
        """Identify if the join is valid. If not, this marks it as invalid and returns False."""

        # Check that we handle links with equal feature groups specifically!
        if link_fw[0].left_feature_group == link_fw[0].right_feature_group:
            result = self.case_link_equal_feature_groups(link_fw, children_fw, children_uuid, graph)
            if result is False:
                return False
            return result

        # Check that we handle links where left cfw == children cfw
        if link_fw[1] == children_fw:
            result = self.case_link_fw_is_equal_to_children_fw(link_fw, children_uuid, graph)
            if result is False:
                return False
            return result
        return True

    def case_link_fw_is_equal_to_children_fw(
        self, link_fw: LinkFrameworkTrekker, children_uuid: UUID, graph: Graph
    ) -> bool | tuple[set[UUID], set[UUID]]:
        # get feature which could be left
        parents = graph.parent_to_children_mapping[children_uuid]
        feature_set_collection_per_uuid = self.find_feature_uuids(parents)
        feature_set_collection_per_uuid = self._calls_sharing_a_source(
            feature_set_collection_per_uuid, link_fw[0], graph
        )

        if len(feature_set_collection_per_uuid) == 0:
            raise ValueError(
                internal_invariant_error(
                    "feature_set_collection_per_uuid is empty in case_link_fw_is_equal_to_children_fw.",
                    f"parents={parents}, link={link_fw[0]}, children_uuid={children_uuid}",
                    "The feature set collections do not contain any of the parent UUIDs.",
                )
            )

        valid_pairs: list[tuple[set[UUID], set[UUID]]] = []

        for uuid, uuid_complete in feature_set_collection_per_uuid.items():
            # get the feature set collection, where feature cfw = left link cfw
            if link_fw[1] != graph.nodes[uuid].feature.get_compute_framework():
                continue

            # Use polymorphic matching: concrete class should be subclass of link's base class
            if not is_nominal_subclass(graph.nodes[uuid].feature_group_class, link_fw[0].left_feature_group):
                continue

            if link_fw[0].left_discriminator is not None:
                if not self._matches_discriminator(link_fw[0].left_discriminator, graph, uuid):
                    continue

            # loop over all other feature set collections
            for _uuid, _uuid_complete in feature_set_collection_per_uuid.items():
                if uuid == _uuid:
                    continue

                # get the feature set collection, where feature cfw = right link cfw
                if link_fw[2] != graph.nodes[_uuid].feature.get_compute_framework():
                    continue

                # Use polymorphic matching: concrete class should be subclass of link's base class
                if not is_nominal_subclass(graph.nodes[_uuid].feature_group_class, link_fw[0].right_feature_group):
                    continue

                if link_fw[0].right_discriminator is not None:
                    if not self._matches_discriminator(link_fw[0].right_discriminator, graph, _uuid):
                        continue

                # Deduplicate using set equality
                if not any(left == uuid_complete and r == _uuid_complete for left, r in valid_pairs):
                    valid_pairs.append((uuid_complete, _uuid_complete))

        if len(valid_pairs) == 1:
            return valid_pairs[0]
        elif len(valid_pairs) == 0:
            return False

        # Secondary disambiguation: use right_index to pick the correct right batch
        right_index = link_fw[0].right_index
        if right_index is not None:
            # First pass: match by feature.index == link.right_index
            filtered = [
                (left, r)
                for left, r in valid_pairs
                if any(
                    graph.nodes[u].feature.index is not None and graph.nodes[u].feature.index == right_index
                    for u in r
                    if u in graph.nodes
                )
            ]
            if len(filtered) == 1:
                return filtered[0]

            # Second pass: match by feature name appearing in right_index columns
            if not filtered:
                filtered = [
                    (left, r)
                    for left, r in valid_pairs
                    if any(graph.nodes[u].feature.name in right_index.index for u in r if u in graph.nodes)
                ]
                if len(filtered) == 1:
                    return filtered[0]

        left_sets = [left for left, _ in valid_pairs]
        right_sets = [right for _, right in valid_pairs]
        if right_index is not None:
            right_sets = (
                narrow_by_right_index(
                    link_fw[0], right_sets, lambda uuids: [graph.nodes[u].feature for u in uuids if u in graph.nodes]
                )
                or right_sets
            )
        for side_sets in (left_sets, right_sets):
            member_classes = sorted(
                {graph.nodes[u].feature_group_class for uuids in side_sets for u in uuids if u in graph.nodes},
                key=lambda cls: cls.__name__,
            )
            if len(member_classes) > 1:
                raise ValueError(
                    one_framework_members_reason(
                        graph.nodes[children_uuid].feature_group_class.__name__,
                        link_fw[0],
                        member_classes[0],
                        member_classes[1],
                    )
                    + "."
                )

        # check that we only support non-right joins for equal/polymorphic feature groups
        if link_fw[0].jointype == JoinType.RIGHT:
            raise Exception(
                f"Right joins are not supported for equal or polymorphic feature groups. link: {link_fw[0]}"
            )

        consumer = graph.nodes[children_uuid]
        inputs = sorted({str(graph.nodes[u].feature.name) for u in self._edge_parents.get(children_uuid) or parents})
        raise ValueError(
            "There are more than one solution for the join. "
            "If you encounter this, check your links and feature group configuration, "
            "or contact the mloda developers.\n"
            f"Consumer: feature '{consumer.feature.name}' of "
            f"'{format_feature_group_class(consumer.feature_group_class)}'\n"
            f"Link: {link_fw[0]}\n"
            f"Inputs: {inputs}"
        )

    def _accepted_by_naming_sides(self, link: Link, graph: Graph, uuid: UUID) -> bool:
        """Whether the discriminators of the link sides that name the feature's group accept it."""
        group = graph.nodes[uuid].feature_group_class
        return all(
            self._matches_discriminator(wanted, graph, uuid)
            for side, wanted in (
                (link.left_feature_group, link.left_discriminator),
                (link.right_feature_group, link.right_discriminator),
            )
            if wanted is not None and is_nominal_subclass(group, side)
        )

    def _calls_sharing_a_source(self, found: dict[UUID, set[UUID]], link: Link, graph: Graph) -> dict[UUID, set[UUID]]:
        """Make calls of one group on one framework that share a source one join side."""
        if link.left_discriminator is not None or link.right_discriminator is not None:
            # A group named by both sides keeps its calls apart: the discriminators choose among them.
            both = (link.left_feature_group, link.right_feature_group)
            if any(all(is_nominal_subclass(graph.nodes[u].feature_group_class, g) for g in both) for u in found):
                return found
        sides: dict[Any, list[tuple[UUID, set[UUID], frozenset[Any]]]] = defaultdict(list)
        for uuid, held in found.items():
            node = graph.nodes[uuid]
            rows = self._row_sources([u for u in held if self._edge_parents.get(u)], graph.nodes)
            same_kind = sides[(node.feature_group_class, node.feature.get_compute_framework())]
            touching = [side for side in same_kind if side[2] & rows]
            for side in touching:
                same_kind.remove(side)
                held = held | side[1]
                rows = rows | side[2]
                if not self._accepted_by_naming_sides(link, graph, uuid):
                    uuid = side[0]
            same_kind.append((uuid, held, rows))
        return {uuid: held for same_kind in sides.values() for uuid, held, _ in same_kind}

    def case_link_equal_feature_groups(
        self,
        link_fw: LinkFrameworkTrekker,
        children_fw: type[ComputeFramework],
        children_uuid: UUID,
        graph: Graph,
    ) -> bool | tuple[set[UUID], set[UUID]]:
        """
        If we have equal feature groups in the link object, this creates an interesting scenario.

        The algorithm does not know in which order it should join these features.
        We handle this case with some assumptions:

        1) We only support non-right joins for equal feature groups.
        2) Left join cfw should be the child cfw and the left feature cfw.
        3) We only support one solution for the join.

        I have for now not thought if this is algorithmically enough for all cases.
        If that is the case, we might need to adjust the graph algorithm part.

        To date, my first concern is that people use this framework.
        If you find a use case needing different support here, please contact mloda developers.
        """

        # check that we only support non-right joins for equal/polymorphic feature groups
        if link_fw[0].jointype == JoinType.RIGHT:
            raise Exception(
                f"Right joins are not supported for equal or polymorphic feature groups. link: {link_fw[0]}"
            )

        # check that the compute framework of the child_fw is similar to the left cfw as this is the target cfw
        if link_fw[1] != children_fw:
            return False

        # get feature which could be left
        parents = graph.parent_to_children_mapping[children_uuid]
        feature_set_collection_per_uuid = self.find_feature_uuids(parents)

        if len(feature_set_collection_per_uuid) == 0:
            raise ValueError(
                internal_invariant_error(
                    "feature_set_collection_per_uuid is empty in case_link_equal_feature_groups.",
                    f"parents={parents}, link={link_fw[0]}, children_uuid={children_uuid}",
                    "The feature set collections do not contain any of the parent UUIDs.",
                )
            )

        unique_solution_counter = 0
        left_uuids = None
        right_uuids = None

        for uuid, uuid_complete in feature_set_collection_per_uuid.items():
            # get the feature set collection, where feature cfw = left link cfw
            if link_fw[1] != graph.nodes[uuid].feature.get_compute_framework():
                continue

            if link_fw[0].left_discriminator is not None:
                if not self.check_pointer(link_fw[0].left_discriminator, link_fw, graph, uuid):
                    continue

            # loop over all other feature set collections
            for _uuid, _uuid_complete in feature_set_collection_per_uuid.items():
                if uuid == _uuid:
                    continue

                # get the feature set collection, where feature cfw = right link cfw
                if link_fw[2] != graph.nodes[_uuid].feature.get_compute_framework():
                    continue

                if link_fw[0].right_discriminator is not None:
                    if not self.check_pointer(
                        link_fw[0].right_discriminator,
                        link_fw,
                        graph,
                        _uuid,
                    ):
                        continue
                # This should be the only solution
                left_uuids = uuid_complete
                right_uuids = _uuid_complete
                unique_solution_counter += 1

        # handle append, union
        if link_fw[0].jointype in (JoinType.APPEND, JoinType.UNION):
            if left_uuids is None or right_uuids is None:
                raise ValueError(
                    f"Could not resolve left/right UUIDs for APPEND/UNION join.\n"
                    f"link={link_fw[0]}, left_uuids={left_uuids}, right_uuids={right_uuids}\n"
                    + "".join(f"{line}\n" for line in self._discriminator_miss_lines(link_fw[0], graph))
                    + "Possible causes:\n"
                    "  - The index was not set for the append or union Link.\n"
                    "  - The features are not unique (Link hash alone does not distinguish them).\n"
                    "Resolution: Set distinct options on each feature to make them unique, "
                    "or ensure each side of the Link has an explicit index.\n"
                    "Please report this issue at https://github.com/mloda-ai/mloda/issues "
                    "if the problem persists."
                )
            if unique_solution_counter > 0:
                return (left_uuids, right_uuids)
            else:
                return False

        if unique_solution_counter == 1:
            if left_uuids is None or right_uuids is None:
                raise ValueError(
                    internal_invariant_error(
                        "unique_solution_counter is 1 but left_uuids or right_uuids is None.",
                        f"left_uuids={left_uuids}, right_uuids={right_uuids}, link={link_fw[0]}",
                    )
                )
            return (left_uuids, right_uuids)
        elif unique_solution_counter == 0:
            return False
        else:
            raise ValueError(
                "Multiple same-class FeatureGroup nodes found with no discriminator set. "
                "When linking two nodes of the same FeatureGroup class (e.g. the same CsvFG "
                "loading different files), use left_discriminator and right_discriminator on your Link "
                "to identify which node is left and which is right. "
                "Example: Link.inner(JoinSpec(MyFG, 'id'), JoinSpec(MyFG, 'id'), "
                "left_discriminator={'CsvFG': 'file_a.csv'}, "
                "right_discriminator={'CsvFG': 'file_b.csv'}). "
                "The discriminator values must match the corresponding feature's options."
            )

    def _matches_discriminator(self, discriminator: dict[str, Any], graph: Graph, uuid: UUID) -> bool:
        return Link.matches_discriminator(discriminator, graph.nodes[uuid].feature.options)

    def check_pointer(
        self, pointer_dict: dict[str, Any], link_fw: LinkFrameworkTrekker, graph: Graph, uuid: UUID
    ) -> bool:
        if link_fw[0].right_discriminator is None:
            raise ValueError(
                internal_invariant_error(
                    "right_discriminator is None while left_discriminator is set in check_pointer.",
                    f"left_discriminator={link_fw[0].left_discriminator}, "
                    f"right_discriminator={link_fw[0].right_discriminator}",
                    "When using discriminators for same-class FeatureGroup links, both "
                    "left_discriminator and right_discriminator must be provided.",
                )
            )

        if link_fw[0].left_discriminator is None:
            raise ValueError(
                internal_invariant_error(
                    "left_discriminator is None while right_discriminator is set in check_pointer.",
                    f"left_discriminator={link_fw[0].left_discriminator}, "
                    f"right_discriminator={link_fw[0].right_discriminator}",
                    "When using discriminators for same-class FeatureGroup links, both "
                    "left_discriminator and right_discriminator must be provided.",
                )
            )

        return self._matches_discriminator(pointer_dict, graph, uuid)

    def _feature_set_index(self) -> dict[UUID, list[int]]:
        """Feature uuid to the ascending indices of the feature sets holding it, rebuilt when the list changed.
        In-place replacement of an element or mutation of a member set is not detected."""
        collections = self.feature_set_collections
        if self._feature_set_index_source is not collections or self._feature_set_index_length != len(collections):
            index: dict[UUID, list[int]] = {}
            for position, uuids in enumerate(collections):
                for uuid in uuids:
                    index.setdefault(uuid, []).append(position)
            self._feature_set_index_cache = index
            self._feature_set_index_source = collections
            self._feature_set_index_length = len(collections)
        return self._feature_set_index_cache

    def _append_feature_set(self, uuids: set[UUID]) -> None:
        index = self._feature_set_index()
        position = len(self.feature_set_collections)
        self.feature_set_collections.append(uuids)
        for uuid in uuids:
            index.setdefault(uuid, []).append(position)
        self._feature_set_index_length = len(self.feature_set_collections)

    def find_feature_uuids(self, parents: set[UUID]) -> dict[UUID, set[UUID]]:
        """
        We group the feature_uuids by the feature_set_collection, which represent features of one concrete feature group (step).
        """
        index = self._feature_set_index()
        collections = self.feature_set_collections
        feature_set_collection_per_uuid = defaultdict(set)
        already_used_parents = set()
        for parent in parents:
            if parent in already_used_parents:
                continue
            for position in index.get(parent, ()):
                feature_uuids = collections[position]
                feature_set_collection_per_uuid[parent].update(feature_uuids)
                already_used_parents.update(feature_uuids)
        return feature_set_collection_per_uuid

    def _split_features_by_dependency_levels(
        self,
        features: set[Feature],
        parent_to_children_mapping: dict[UUID, set[UUID]],
        group_uuids: set[UUID] | None = None,
    ) -> list[set[Feature]]:
        feature_uuids = {f.uuid for f in features}
        # A replaces_rows() member reading another bucket of its group must not share a step with members
        # reading the source; parentless members (injected link keys) stay with it otherwise.
        if group_uuids:
            outside = group_uuids - feature_uuids
            late = {f for f in features if parent_to_children_mapping.get(f.uuid, set()) & outside}
            early = features - late
            if late and any(parent_to_children_mapping.get(f.uuid) for f in early):
                return self._split_features_by_dependency_levels(
                    early, parent_to_children_mapping
                ) + self._split_features_by_dependency_levels(late, parent_to_children_mapping)
        uuid_to_feature = {f.uuid: f for f in features}

        intra_deps: dict[UUID, set[UUID]] = {}
        for feature in features:
            ancestors = parent_to_children_mapping.get(feature.uuid, set())
            intra_deps[feature.uuid] = ancestors & feature_uuids

        if not any(deps for deps in intra_deps.values()):
            return [features]

        levels: list[set[Feature]] = []
        remaining = set(feature_uuids)
        placed: set[UUID] = set()

        while remaining:
            ready = {uuid for uuid in remaining if intra_deps[uuid].issubset(placed)}
            if not ready:
                ready = remaining

            levels.append({uuid_to_feature[uuid] for uuid in ready})
            placed.update(ready)
            remaining -= ready

        return levels

    def run_feature_group(
        self,
        feature_group_features: tuple[type[FeatureGroup], set[Feature]],
        parent_to_children_mapping: dict[UUID, set[UUID]],
        child_links: dict[UUID, set[LinkFrameworkTrekker]],
        nodes: dict[UUID, NodeProperties] | None = None,
        root_parent_children_mapping: dict[UUID, set[UUID]] | None = None,
    ) -> dict[Any, FeatureGroupStep]:
        feature_group, features = feature_group_features[0], feature_group_features[1]
        group_uuids = {f.uuid for f in features} if feature_group.replaces_rows() else None
        features_grouped_by_framework_and_options: dict[Any, set[Feature]] = (
            self.group_features_by_compute_framework_and_options(features, declared_split_keys(feature_group))
        )

        namesakes: list[list[UUID]] = []
        # Only a repeated name can end up shared by a merge.
        if nodes is not None and len({f.name for f in features}) < len(features):
            by_name: dict[FeatureName, list[UUID]] = defaultdict(list)
            for uuid, node in nodes.items():
                by_name[node.feature.name].append(uuid)
            namesakes = [uuids for uuids in by_name.values() if len(uuids) > 1]

        def readers_agree(members: set[Feature]) -> bool:
            if len({f.name for f in members}) == len(members):
                return True
            read = {f.uuid for f in members}
            return all(
                len({frozenset(parent_to_children_mapping.get(u, set()) & read) for u in uuids} - {frozenset()}) < 2
                for uuids in namesakes
            )

        features_grouped_by_framework_and_options = self._merge_same_framework_groups(
            feature_group,
            features_grouped_by_framework_and_options,
            self.global_filter,
            None if nodes is None else readers_agree,
        )
        is_root = not any(parent_to_children_mapping.get(feature.uuid) for feature in features)
        split_keys = declared_split_keys(feature_group) | frozenset(
            key for feature in features for key in feature.options.split_context_keys
        )
        self._option_split_keys[feature_group] = self._option_split_keys.get(feature_group, frozenset()) | split_keys
        if root_parent_children_mapping is None:
            root_parent_children_mapping = self.get_parent_children_mapping(parent_to_children_mapping)
        if nodes is not None and self._filter_columns:
            features_grouped_by_framework_and_options = self._place_filter_columns(
                feature_group,
                features_grouped_by_framework_and_options,
                split_keys,
                nodes,
                root_parent_children_mapping,
            )
        # Only a root can cause a missing-Links error; a split with ancestors is never the source read directly.
        if is_root:
            split_buckets = self._option_split_buckets.setdefault(feature_group, {})
            for f_hash, grouped_features in features_grouped_by_framework_and_options.items():
                representative = next(iter(grouped_features))
                bucket = split_buckets.setdefault(f_hash, (representative, set()))
                bucket[1].update(feature.uuid for feature in grouped_features)

        fg_steps: dict[Any, FeatureGroupStep] = {}

        split_groups: list[tuple[Any, int, set[Feature]]] = []
        for f_hash, features in features_grouped_by_framework_and_options.items():
            if nodes is None:
                split_groups.append((f_hash, 0, features))
                continue
            for bucket_idx, members in enumerate(self._split_by_sources(features, parent_to_children_mapping, nodes)):
                split_groups.append((f_hash, bucket_idx, members))

        for f_hash, bucket_idx, features in split_groups:
            sub_groups = self._split_features_by_dependency_levels(features, parent_to_children_mapping, group_uuids)
            for level_idx, sub_features in enumerate(sub_groups):
                pre_calculated = self.retrieve_nodes_which_must_be_calculated_before(
                    sub_features, parent_to_children_mapping
                )
                pre_calculated.update(self.retrieve_links_which_must_be_calculated_before(sub_features, child_links))
                # A copy waits for the inputs of the feature it copies.
                origin_of = {f.uuid: self._copy_origin.get(f.uuid, f.uuid) for f in sub_features}
                for uuid, origin in origin_of.items():
                    if uuid != origin:
                        inputs = parent_to_children_mapping.get(origin, set())
                        pre_calculated.update(inputs - origin_of.keys() - set(origin_of.values()))

                chosen = {f.get_compute_framework() for f in sub_features}
                if len(chosen) != 1:
                    names = sorted(c.get_class_name() for c in chosen)
                    raise ValueError(f"Step of {feature_group.get_class_name()} mixes compute frameworks {names}.")
                cf = next(iter(chosen))

                children_if_root = set()
                for feature in sub_features:
                    if feature.uuid in root_parent_children_mapping:
                        children_if_root.update(root_parent_children_mapping[feature.uuid])

                feature_set = FeatureSet()
                feature_set.grouping_split_keys = split_keys
                feature_set.handed_out_ids = frozenset(origin_of.keys() & self._handed_out)
                for feature in sub_features:
                    feature_set.add(feature)

                self._append_feature_set(feature_set.get_all_feature_ids())

                if self.resolved_input_feature_names is not None:
                    # An injected filter or index feature is batched with its host and takes the host's
                    # inputs, so the union over the resolved members is what the engine wired for the step.
                    union: set[str] = set()
                    edge_pairs: list[tuple[str, frozenset[str]]] = []
                    for feature in sub_features:
                        resolved_names = self.resolved_input_feature_names.get(origin_of[feature.uuid]) or frozenset()
                        union.update(resolved_names)
                        edge_pairs.append((str(feature.name), resolved_names))
                    feature_set.declared_input_feature_names = frozenset(union) or None
                    feature_set.declared_input_feature_edges = merge_input_feature_edges(edge_pairs)
                    feature_set.declared_input_features_resolved = True

                if self.input_feature_columns is not None:
                    feature_set.declared_input_columns = merge_input_feature_edges(
                        (str(f.name), self.input_feature_columns.get(origin_of[f.uuid], ())) for f in sub_features
                    )

                if self.specialized_from is not None:
                    feature_set.specialized_from = tuple(
                        sorted({name for u in origin_of.values() for name in self.specialized_from.get(u, ())})
                    )

                self.add_artifact_to_feature_set(feature_group, feature_set)
                self.add_single_filters_to_feature_set(feature_group, feature_set)

                input_data_match = feature_set.input_data_match
                if is_nominal_subclass(feature_group, SourceFeatureGroup) and input_data_match is not None:
                    feature_set.implementation = feature_group.select_implementation(
                        cf, input_data_match[1], self.implementations
                    )
                elif is_nominal_subclass(feature_group, OperationFeatureGroup):
                    feature_set.implementation = feature_group.select_implementation(cf, self.implementations)
                feature_set.divergences = step_divergences(feature_group, feature_set.implementation, feature_set, cf)
                feature_set.allowed_variants = step_allowed_variants(feature_set)

                feature_group_step = FeatureGroupStep(
                    feature_group,
                    feature_set,
                    pre_calculated,
                    cf,
                    children_if_root,
                )

                if any(parent_to_children_mapping.get(f.uuid) for f in sub_features):
                    if feature_group.replaces_rows():
                        feature_group_step.own_frame_reason = "replaces_rows"
                    elif eliminates_rows(feature_group, cf.filter_engine, feature_set):
                        feature_group_step.own_frame_reason = "filter"
                    feature_group_step.own_frame = feature_group_step.own_frame_reason is not None

                fg_steps[(f_hash, bucket_idx, level_idx)] = feature_group_step
        return fg_steps

    def _place_filter_columns(
        self,
        feature_group: type[FeatureGroup],
        groups: dict[Any, set[Feature]],
        split_keys: frozenset[str],
        nodes: dict[UUID, NodeProperties],
        root_parent_children_mapping: dict[UUID, set[UUID]],
    ) -> dict[Any, set[Feature]]:
        """Give every group of a host its filter column, unless the column is requested or read itself."""
        columns = set().union(*self._filter_columns.values())
        signatures = {key: _group_signature(members, split_keys) for key, members in groups.items()}
        placed = {key: set(members) for key, members in groups.items()}
        found = [
            (key, f)
            for key, members in groups.items()
            for f in sorted(members, key=_member_order)
            if f.uuid in columns and signatures[key] is not None
        ]
        for key, column in found:
            if column.initial_requested_data or column.uuid in root_parent_children_mapping:
                continue  # It has a result of its own and stays where it is.
            original_stays = any(
                column.uuid in self._filter_columns.get(m.uuid, set()) | self._link_keys.get(m.uuid, set())
                for m in placed[key]
            )
            for other in placed:
                if signatures[other] != signatures[key] or any(_holds_column(m, column) for m in placed[other]):
                    continue
                hosts = [m for m in placed[other] if column.uuid in self._filter_columns.get(m.uuid, set())]
                if not hosts:
                    continue
                if original_stays:
                    made = self._copy_member(column, nodes)
                    for host in hosts:
                        self._filter_columns[host.uuid].remove(column.uuid)
                        self._filter_columns[host.uuid].add(made.uuid)
                else:
                    made, original_stays = column, True
                    placed[key].remove(column)
                placed[other].add(made)
                self._handed_out.add(made.uuid)

        # A host whose group holds the column is tied to that member, which a split by sources can hand out.
        outside = {f.uuid: f for members in groups.values() for f in members if f.uuid in columns}
        for members in placed.values():
            ordered = sorted(members, key=_member_order)
            for host in ordered:
                tied = self._filter_columns.get(host.uuid, set())
                for uuid in tied & outside.keys() - {m.uuid for m in members}:
                    holder = next((m for m in ordered if _holds_column(m, outside[uuid])), None)
                    if holder is not None:
                        tied.remove(uuid)
                        tied.add(holder.uuid)
        return {key: members for key, members in placed.items() if members}

    def add_artifact_to_feature_set(self, feature_group: type[FeatureGroup], feature_set: FeatureSet) -> None:
        if feature_group.artifact() is None:
            return

        feature_set.add_artifact_name()

    def add_single_filters_to_feature_set(self, feature_group: type[FeatureGroup], feature_set: FeatureSet) -> None:
        if self.global_filter is None:
            return

        if len(self.global_filter.collection.keys()) == 0:
            return

        feature_names = {feature.name for feature in feature_set.features}
        probed_union = self._probed_filters_for_set(feature_group, feature_set)

        # One representative per declared filter: enrichment variants of one declaration share
        # its uuid; the resolved column name stays in the key because renames change the predicate.
        representatives: dict[tuple[UUID, str], tuple[tuple[int, str, str], SingleFilter]] = {}
        for (
            filtered_feature_group,
            filtered_feature_name,
        ), single_filters in self.global_filter.collection.items():
            if filtered_feature_group != feature_group or filtered_feature_name not in feature_names:
                continue
            for single_filter in single_filters:
                key = (single_filter.uuid, str(single_filter.filter_feature.name))
                # A variant this run's features probed outranks stale ones a reused GlobalFilter kept.
                rank = (0 if single_filter in probed_union else 1, *_filter_options_sort_key(single_filter))
                current = representatives.get(key)
                if current is None or rank < current[0]:
                    representatives[key] = (rank, single_filter)

        # Fresh set; the elements remain the collection's live objects.
        relevant_filters = {single_filter for _, single_filter in representatives.values()}

        self._warn_on_unmatched_features(feature_group, feature_set, relevant_filters)
        feature_set.add_filters(relevant_filters)
        self._warn_on_inapplicable_filters(feature_group, feature_set)

    def _warn_on_inapplicable_filters(self, feature_group: type[FeatureGroup], feature_set: FeatureSet) -> None:
        """Name the attached filters whose column this step does not carry, so they cannot apply."""
        if feature_group.final_filters() is False:
            return
        applicable = BaseFilterEngine.applicable_filters(feature_set)
        skipped = sorted({str(f.name) for f in set(feature_set.filters or ()) - set(applicable)})
        if not skipped:
            return
        logger.warning(
            "The filter(s) on %s do not filter the step with feature(s) %s of %s: the filter column runs in another "
            "step, because it is requested or read itself with another data type, or its options differ.",
            ", ".join(f"'{name}'" for name in skipped),
            ", ".join(f"'{name}'" for name in sorted({_column_name(f) for f in feature_set.features})),
            format_feature_group_class(feature_group),
        )

    def _probed_filters_for_set(self, feature_group: type[FeatureGroup], feature_set: FeatureSet) -> set[SingleFilter]:
        """Union of the filters this set's features probed; unprobed features contribute nothing."""
        probed_union: set[SingleFilter] = set()
        if self.global_filter is None:
            return probed_union
        for feature in feature_set.features:
            probed = self.global_filter.probes.get((feature_group, feature.name, feature.uuid))
            if probed is not None:
                probed_union |= probed
        return probed_union

    def _warn_on_unmatched_features(
        self, feature_group: type[FeatureGroup], feature_set: FeatureSet, relevant_filters: set[SingleFilter]
    ) -> None:
        """Warn about features that declined a filter their feature set gets anyway."""
        if self.global_filter is None or not relevant_filters:
            return

        for feature in feature_set.features:
            probed = self.global_filter.probes.get((feature_group, feature.name, feature.uuid))
            # Filter and index features enter the collection without being probed.
            if probed is None:
                continue
            # Diff by declared-filter identity so a match under another enrichment still counts.
            probed_keys = {(f.uuid, str(f.filter_feature.name)) for f in probed}
            unmatched = sorted(
                {
                    str(f.filter_feature.name)
                    for f in relevant_filters
                    if (f.uuid, str(f.filter_feature.name)) not in probed_keys
                }
            )
            if not unmatched:
                continue
            key = (feature_group, str(feature.name), tuple(unmatched))
            first = key not in self.reported_unmatched
            self.reported_unmatched.add(key)
            logger.log(
                logging.WARNING if first else logging.DEBUG,
                "The filter feature(s) %s were not matched for feature '%s' of %s, but the filter still applies "
                "because the filter scope is the FeatureSet.",
                ", ".join(f"'{name}'" for name in unmatched),
                feature.name,
                format_feature_group_class(feature_group),
            )

    def get_parent_children_mapping(self, parent_to_children_mapping: dict[UUID, set[UUID]]) -> dict[UUID, set[UUID]]:
        inverted_dict: dict[UUID, set[UUID]] = {}
        for key, values in parent_to_children_mapping.items():
            for value in values:
                if value not in inverted_dict:
                    inverted_dict[value] = set()
                inverted_dict[value].add(key)

        return inverted_dict

    def invert_link_trekker(self, link_trekker: LinkTrekker) -> dict[UUID, set[LinkFrameworkTrekker]]:
        new_dict: dict[UUID, set[LinkFrameworkTrekker]] = defaultdict(set)

        for link, uuids in link_trekker.data.items():
            for uuid in uuids:
                new_dict[uuid].add(link)

        return new_dict

    def retrieve_links_which_must_be_calculated_before(
        self, features: set[Feature], child_links: dict[UUID, set[LinkFrameworkTrekker]]
    ) -> set[UUID]:
        new_set: set[UUID] = set()

        for feature in features:
            if feature.uuid in child_links:
                new_set.update({link[0].uuid for link in child_links[feature.uuid]})
        return new_set

    def retrieve_nodes_which_must_be_calculated_before(
        self, features: set[Feature], parent_to_children_mapping: dict[UUID, set[UUID]]
    ) -> set[UUID]:
        new_set: set[UUID] = set()
        for feature in features:
            if feature.uuid in parent_to_children_mapping:
                new_set.update(parent_to_children_mapping[feature.uuid])
        return new_set

    @staticmethod
    def _merge_same_framework_groups(
        feature_group: type[FeatureGroup],
        groups: dict[Any, set[Feature]],
        global_filter: GlobalFilter | None,
        can_merge: Callable[[set[Feature]], bool] | None = None,
    ) -> dict[Any, set[Feature]]:
        """Greedily merge groups on one chosen framework that differ only in data type or allowed frameworks.

        Keeps the first group's key; artifact groups are only sorted, not merged (artifact is keyed by the set).
        Same-named features block a merge when they write overlapping columns (a name, or a shared part),
        differ in context options or are targeted by a global filter.
        """
        if len(groups) < 2:
            return groups
        split_keys = declared_split_keys(feature_group) | frozenset(
            key for group in groups.values() for f in group for key in f.options.split_context_keys
        )
        collection = global_filter.collection if global_filter is not None else {}
        filters_by_name = {
            name: single_filters for (fg, name), single_filters in collection.items() if fg == feature_group
        }

        def sort_key(group: set[Feature]) -> tuple[tuple[Any, ...], ...]:
            return tuple(
                sorted(
                    (
                        str(f.name),
                        str(f.data_type),
                        stable_text(f.options),
                        tuple(sorted(c.get_class_name() for c in f.compute_frameworks or ())),
                        str(f.uuid),
                    )
                    for f in group
                )
            )

        def signature(group: set[Feature]) -> Any:
            # Matches of one declaration share its uuid and differ only in what they took from their host;
            # same key as add_single_filters_to_feature_set.
            filters = frozenset(
                (single_filter.uuid, str(single_filter.filter_feature.name))
                for f in group
                for single_filter in filters_by_name.get(f.name, ())
            )
            return _group_signature(group, split_keys, filters)

        has_artifact = feature_group.artifact() is not None
        merged: list[tuple[Any, set[Feature], Any]] = []
        for key, group in sorted(groups.items(), key=lambda item: sort_key(item[1])):
            sig = None if has_artifact else signature(group)
            names = {f.name for f in group}
            for index, (first_key, members, member_sig) in enumerate(merged):
                union = members | group
                shared = names & {f.name for f in members}
                if (
                    sig is not None
                    and sig == member_sig
                    and not any(name in filters_by_name or writes_overlap(group, members, str(name)) for name in shared)
                    and all(
                        _deep_equal(a.options.context, b.options.context)
                        for a in group
                        for b in members
                        if a.name == b.name
                    )
                    and (can_merge is None or can_merge(union))
                ):
                    merged[index] = (first_key, union, member_sig)
                    break
            else:
                merged.append((key, set(group), sig))
        return {key: members for key, members, _ in merged}

    @staticmethod
    def group_features_by_compute_framework_and_options(
        features: set[Feature], declared: frozenset[str] = frozenset()
    ) -> dict[tuple[Any, ...], set[Feature]]:
        """Group features by compute framework, options, and data type.

        When building steps, run_feature_group then merges groups on one chosen framework that differ only in
        data type or allowed frameworks (_merge_same_framework_groups), except artifact groups, overlapping
        written columns (a name, or a shared part of it), same-named features differing in context, filtered or read
        by differing same-named features (in that merge only), or differing filters. It then splits each group by the
        sources and links its features read (_split_by_sources). choose_compute_frameworks uses the groups as returned.

        Features with data_type=None are "lenient" - they join existing groups
        with matching base properties (options + compute_frameworks).
        This allows index columns (which have no explicit type) to stay grouped
        with typed features from the same FeatureGroup.
        """
        hash_collector: dict[tuple[Any, ...], set[Feature]] = defaultdict(set)
        none_typed_features: list[Feature] = []

        # Any key inherited by some feature in scope, or declared by the group with split_key=True, splits all
        # features by value, so equal effective config groups together and differing values stay isolated
        # regardless of provenance (consistent with the provenance-blind Feature dedup).
        split_keys: frozenset[str] = declared | frozenset(
            key for feature in features for key in feature.options.split_context_keys
        )

        # First pass: group features with explicit data_type
        for feature in features:
            if feature.data_type is None:
                none_typed_features.append(feature)
            else:
                key = feature.grouping_key(split_keys, include_data_type=True)
                hash_collector[key].add(feature)

        # Second pass: assign None-typed features to existing groups with an equal base key.
        # Each group representative's base key is computed once.
        # Of several typed matches, the lowest data type name wins.
        base_key_to_group: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        for existing_key, group in sorted(hash_collector.items(), key=lambda item: item[0][-1].name):
            representative_base_key = next(iter(group)).grouping_key(split_keys, include_data_type=False)
            base_key_to_group.setdefault(representative_base_key, existing_key)

        for feature in none_typed_features:
            base_key = feature.grouping_key(split_keys, include_data_type=False)
            matched_group = base_key_to_group.get(base_key)
            if matched_group is not None:
                hash_collector[matched_group].add(feature)
            else:
                # No matching typed group found; create a new group for this None-typed feature
                # and register it so later None-typed features with the same base key reuse it.
                hash_collector[base_key].add(feature)
                base_key_to_group[base_key] = base_key

        return hash_collector

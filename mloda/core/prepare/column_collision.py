"""Plan-time handling of steps that would write one column into one frame: fork the tested shape, refuse the rest."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, cast
from uuid import UUID

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal
from mloda.core.abstract_plugins.components.link import JoinType
from mloda.core.abstract_plugins.components.property_spec import declared_split_keys
from mloda.core.abstract_plugins.components.read_only_dict import _frozen_dict
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.prepare.frame_map import Collision, Frame, FrameMap, build_frame_map, edge_parents
from mloda.core.prepare.graph.graph import Graph

_FORKABLE_SHAPES = frozenset({"direct", "consumer", "hop", "join"})
_REMEDY = "Let the key forward to the input, or request the two option sets in separate runs."

_CONTEXT_REMEDY = (
    "Push the key to the input with cascade_context_keys, or request the two option sets in separate runs."
)
_FRAMEWORK_REMEDY = "Request the feature on one compute framework, or in separate runs."
_GROUPS_REMEDY = "Request them in separate runs."


def _twin_features(twins: Sequence[FeatureGroupStep], name: str) -> list[Feature]:
    return [next(f for f in t.features.get_sorted_features() if str(f.name) == name) for t in twins]


def _differing_keys(features: Sequence[Feature]) -> tuple[list[str], list[str]]:
    def differing(kind: str) -> list[str]:
        maps = [getattr(f.options, kind) for f in features]
        keys = {k for m in maps for k in m}
        return sorted(str(k) for k in keys if not all(k in m and _deep_equal(m[k], maps[0].get(k)) for m in maps))

    return differing("group"), differing("context")


def _keys_text(group: list[str], context: list[str]) -> str:
    parts = []
    if group:
        parts.append(f"group option key(s) {group}")
    if context:
        parts.append(f"context key(s) {context}")
    return " and ".join(parts) or "options"


def _does_not_forward(keys: list[str], inputs: list[str]) -> str:
    verb = "does" if len(keys) == 1 else "do"
    return f"{keys} {verb} not forward to the input(s) {inputs}"


def _listing(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _error(
    twins: Sequence[FeatureGroupStep],
    name: str,
    column: str,
    graph: Graph,
    fmap: FrameMap,
    reason: str,
    detail: str,
    features: Sequence[Feature],
) -> ColumnCollisionError:
    group, context = _differing_keys(features)
    classes = sorted(g.get_class_name() for g in {t.feature_group for t in twins})
    group_class = ", ".join(classes)
    frameworks = sorted({t.compute_framework.get_class_name() for t in twins})
    nodes = graph.get_nodes()
    inputs = sorted({str(nodes[p].feature.name) for f in features for p in fmap.direct_parents(f.uuid) if p in nodes})
    if reason == "options" and not group and not context:
        message = (
            f"Feature '{name}' of {group_class} is requested on the compute frameworks {_listing(frameworks)}, "
            f"and the steps would write the column '{column}' into one frame. {detail}"
        )
    elif reason == "options":
        where = (
            f" on {frameworks[0]},"
            if len(frameworks) == 1
            else f", with twins on the compute frameworks {_listing(frameworks)},"
        )
        message = (
            f"Feature '{name}' of {group_class} is requested under option sets that differ in "
            f"{_keys_text(group, context)}. The steps would write the column '{column}' into one frame"
            f"{where} because {_does_not_forward(group + context, inputs)}. {detail}"
        )
    elif reason == "feature_groups":
        message = (
            f"Feature '{name}' is served by the feature groups {_listing(classes)}, and their steps would write the "
            f"column '{column}' into one frame on {_listing(frameworks)}. {detail}"
        )
    else:
        message = f"Feature '{name}' of {group_class} {detail}"
    return ColumnCollisionError(
        message,
        feature=name,
        feature_group=group_class,
        option_keys=tuple(group + context),
        compute_framework=", ".join(frameworks),
        inputs=tuple(inputs),
        resolving_paths=tuple(f.resolving_path for f in features),
        planned_names=tuple(sorted({str(f.name) for t in twins for f in t.features.features})),
        reason=reason,
    )


def _context_detail(context: list[str], column: str, framework: str) -> str:
    return (
        f"is reached twice with differing values for context key(s) {context}, and both copies would write the "
        f"column '{column}' into one frame on {framework}. Give every request the same values, make the keys "
        "group options, or request them in separate runs."
    )


def _raise_on_twins_in_one_step(steps: Sequence[FeatureGroupStep], graph: Graph, fmap: FrameMap) -> None:
    """Refuse same-name copies in one step that read different inputs."""
    for step in steps:
        seen: dict[str, Feature] = {}
        for feature in step.features.get_sorted_features():
            name = str(feature.name)
            first = seen.setdefault(name, feature)
            if first is feature or set(fmap.direct_parents(first.uuid)) == set(fmap.direct_parents(feature.uuid)):
                continue
            copies = [first, feature]
            context = _differing_keys(copies)[1]
            if not context:
                continue
            framework = step.compute_framework.get_class_name()
            detail = _context_detail(context, name, framework)
            raise _error([step], name, name, graph, fmap, "context", detail, copies)


def _raise_on_artifact_twins(steps: Sequence[FeatureGroupStep], graph: Graph, fmap: FrameMap) -> None:
    saving: dict[tuple[Any, str, str], list[FeatureGroupStep]] = defaultdict(list)
    for step in steps:
        artifact = step.features.artifact_to_save
        if artifact is not None and any(graph.parent_to_children_mapping.get(u) for u in step.get_uuids()):
            for name in sorted({str(f.name) for f in step.features.features}):
                saving[(step.feature_group, name, artifact)].append(step)
    for (_, name, artifact), twins in saving.items():
        if len(twins) > 1 and any(_differing_keys(_twin_features(twins, name))):
            detail = (
                f"is requested under two option sets that both would save artifact '{artifact}'. "
                "Pass the artifact through the options of each request, or request the option sets in separate runs."
            )
            raise _error(twins, name, name, graph, fmap, "artifact", detail, _twin_features(twins, name))


def _writers(twins: Sequence[FeatureGroupStep], collision: Collision) -> list[Feature]:
    """The features named collision.feature that write the colliding column."""
    return [
        f
        for t in twins
        for f in t.features.get_sorted_features()
        if str(f.name) == collision.feature
        and (
            collision.name == collision.feature
            or not f.parts_only
            or any(collision.name == f"{collision.feature}~{p}" for p in f.requested_parts)
        )
    ]


def _raise_on_data_types(collision: Collision, twins: Sequence[FeatureGroupStep], graph: Graph, fmap: FrameMap) -> None:
    copies = _writers(twins, collision)
    types = sorted({str(f.data_type) for f in copies if f.data_type is not None})
    if len(types) > 1:
        detail = f"is requested as two data types {types}; request one type."
        raise _error(twins, collision.feature, collision.name, graph, fmap, "data_types", detail, copies)


def _twin_frames(twins: Sequence[FeatureGroupStep], fmap: FrameMap) -> set[Frame]:
    return set().union(*(fmap.frames_of(t) for t in twins))


def _names(step: FeatureGroupStep) -> str:
    return ", ".join(sorted({str(f.name) for f in step.features.features}))


def _nearest_writers(
    reader: FeatureGroupStep, index_of: dict[UUID, int], edges: dict[UUID, set[UUID]], fmap: FrameMap
) -> set[int]:
    """The writing steps reached from the reader without passing through another one."""
    found: set[int] = set()
    todo = list(reader.get_uuids())
    seen: set[UUID] = set()
    while todo:
        node = todo.pop()
        # The reduction misses a direct edge to a writer that is also behind another one.
        for parent in edges.get(node, set()) | fmap.direct_parents(node):
            if parent in index_of:
                found.add(index_of[parent])
            elif parent not in seen:
                seen.add(parent)
                todo.append(parent)
    return found


def _several_groups(twins: Sequence[FeatureGroupStep]) -> bool:
    return len({t.feature_group for t in twins}) > 1


def _colliding_uuids(twins: Sequence[FeatureGroupStep], column: str) -> dict[UUID, int]:
    """The uuids standing for the colliding column, each with its step's index."""
    # Across groups a step's other columns are not the colliding one; one group's twins are told apart as a whole.
    several = _several_groups(twins)
    return {f.uuid: i for i, t in enumerate(twins) for f in t.features.features if not several or str(f.name) == column}


def _readers(twins: Sequence[FeatureGroupStep], steps: Sequence[Any], graph: Graph) -> list[FeatureGroupStep]:
    own = {u for t in twins for u in t.get_uuids()}
    ancestors = graph.parent_to_children_mapping
    return sorted(
        (
            s
            for s in steps
            if isinstance(s, FeatureGroupStep)
            and s not in twins
            and any(own & ancestors.get(u, set()) for u in s.get_uuids())
        ),
        key=_names,
    )


def _reads_two(
    twins: Sequence[FeatureGroupStep], column: str, steps: Sequence[Any], graph: Graph, fmap: FrameMap, remedy: str
) -> str | None:
    """The refusal detail when one step reads the column of two of the twins."""
    index_of = _colliding_uuids(twins, column)
    edges = edge_parents(graph)
    for reader in _readers(twins, steps, graph):
        if len(_nearest_writers(reader, index_of, edges, fmap)) > 1:
            both = "the column of two of these steps" if _several_groups(twins) else "both twins"
            return f"The feature '{_names(reader)}' reads {both}, but one step reads one frame. {remedy}"
    return None


def _shape(
    twins: Sequence[FeatureGroupStep], column: str, steps: Sequence[Any], graph: Graph, fmap: FrameMap, remedy: str
) -> str:
    """A label from _FORKABLE_SHAPES, or the refusal detail."""
    several = _several_groups(twins)
    # frames_of is cached before any fork; visible_uuids reads own_frame live, as add_tfs does.
    cannot = f"The plan cannot fork this consumer shape yet. {remedy}"
    frames = _twin_frames(twins, fmap)
    if any(f[0] == "join" for f in frames):
        return cannot
    own = {u for t in twins for u in t.get_uuids()}
    ancestors = graph.parent_to_children_mapping
    readers = _readers(twins, steps, graph)
    two = _reads_two(twins, column, steps, graph, fmap, remedy)
    if two is not None:
        return two
    colliding = _colliding_uuids(twins, column)
    joins = [j for j in steps if isinstance(j, JoinStep)]
    lineage = set().union(*(ancestors.get(u, set()) for u in own))
    owner_of = {u: st.compute_framework for st in steps if isinstance(st, FeatureGroupStep) for u in st.get_uuids()}
    step_of = {u: st for st in steps if isinstance(st, FeatureGroupStep) for u in st.get_uuids()}
    forking = frozenset(t.uuid for t in twins)
    reader_uuids = {u for r in readers for u in r.get_uuids()}
    visible = {r.uuid: fmap.visible_uuids(r) for r in readers}
    for reader in readers:
        joined_in = any(j.reads_join_frame(visible[reader.uuid]) for j in joins)
        parents = {p for u in reader.get_uuids() for p in fmap.direct_parents(u)}
        read_twins = {step_of[p].uuid for p in parents if p in step_of} & forking
        foreign = {
            p
            for p in parents
            if p not in colliding
            # A reader of one twin only sits on its frame, which holds all its columns.
            and not (p in own and len(read_twins) == 1)
            and p not in reader_uuids
            and not any(p in step_of and fmap.seeds_frame(step_of[p], t, forking) for t in twins)
        }
        if foreign and not joined_in and any(owner_of.get(p) is reader.compute_framework for p in foreign):
            shared = "frame of the writing steps" if several else "twins' frame"
            return f"The feature '{_names(reader)}' reads a column from outside the {shared}. {remedy}"
    hop_only = all(f[0] == "hop" for f in frames)
    own_joined = False
    for join in joins:
        if (join.source_framework_uuids | join.carriers) & own:
            return cannot
        if hop_only:
            continue
        if not join.destination_framework_uuids & own and any(join.reads_join_frame(visible[r.uuid]) for r in readers):
            if fmap.own_join_frame(join, forking) is not None:
                own_joined = True
                continue
            if not join.destination_framework_uuids & lineage:
                return cannot
            if several or any(join.reads_join_frame(fmap.visible_uuids(t)) for t in twins):
                return cannot
            group = twins[0].feature_group.get_class_name()
            return f"The join over the twins' consumer needs the Link to name {group} so the join runs on each twin's frame."
    joined = own_joined or any(j.destination_framework_uuids & own for j in joins)
    framework = twins[0].compute_framework
    across = len({t.compute_framework for t in twins}) > 1 or any(r.compute_framework is not framework for r in readers)
    if joined:
        return "join" if readers and not across and len(frames) == 1 else cannot
    if across:
        return "hop"
    if len(frames) != 1:
        return cannot
    return "consumer" if readers else "direct"


def _has_seed(framework: type[ComputeFramework]) -> bool:
    return bool(framework.seed_frame.__func__ is not ComputeFramework.seed_frame.__func__)  # type: ignore[attr-defined]


def _only_injected_key(step: FeatureGroupStep, name: str, graph: Graph, fmap: FrameMap) -> bool:
    """Whether a derived step holds `name` only as a link key nobody requests, feeds or computes from."""
    return not fmap.is_root(step) and all(
        not f.initial_requested_data
        and not graph.parent_to_children_mapping.get(f.uuid)
        and not graph.adjacency_list.get(f.uuid)
        for f in step.features.features
        if str(f.name) == name
    )


def _safely_ordered(writing: Sequence[FeatureGroupStep], name: str, steps: Sequence[Any], graph: Graph) -> bool:
    """Whether the writers form one chain and each replaces `name` only after all its direct readers ran."""
    ancestors = graph.parent_to_children_mapping

    def before(a: FeatureGroupStep, b: FeatureGroupStep) -> bool:
        return any(a.get_uuids() & ancestors.get(u, set()) for u in b.get_uuids())

    chain = sorted(writing, key=lambda w: sum(before(other, w) for other in writing))
    edges = edge_parents(graph)
    for earlier, later in pairwise(chain):
        column = {f.uuid for f in earlier.features.features if str(f.name) == name}
        readers = [
            s
            for s in steps
            if isinstance(s, FeatureGroupStep) and any(column & edges.get(u, set()) for u in s.get_uuids())
        ]
        if not before(earlier, later) or not all(r is later or before(r, later) for r in readers):
            return False
    return True


def _fork_writers(shape: str, forks: Sequence[FeatureGroupStep]) -> str | None:
    """Put each of forks on its own frame, or return why that cannot be done."""
    if shape not in _FORKABLE_SHAPES:
        return shape
    if not all(_has_seed(t.compute_framework) for t in forks):
        return "Implement ComputeFramework.seed_frame to let the framework fork the frame."
    for step in forks:
        step.own_frame = True
        step.own_frame_reason = step.own_frame_reason or "twin"
    return None


def _quoted_groups(steps: set[FeatureGroupStep]) -> str:
    return _listing(sorted({f"'{s.feature_group.get_class_name()}'" for s in steps}))


def _stamp_upstream_writers(steps: Sequence[FeatureGroupStep], graph: Graph, fmap: FrameMap) -> None:
    """Tell each derived step where its input got its names from, for the run-time held column refusal."""
    ancestors = graph.parent_to_children_mapping
    step_of = {u: s for s in steps for u in s.get_uuids()}
    names = {s: {str(f.name) for f in s.features.features} for s in steps}
    above = {s: {step_of[p] for u in s.get_uuids() for p in ancestors.get(u, ()) if p in step_of} - {s} for s in steps}
    edges = edge_parents(graph)
    for step in steps:
        if fmap.is_root(step):
            continue
        parents = {step_of[p] for u in step.get_uuids() for p in edges.get(u, ()) if p in step_of} - {step}
        clauses: dict[str, str] = {}
        for name in names[step]:
            writers = {s for s in above[step] if name in names[s]}
            writers -= set().union(*(above[w] for w in writers))
            if writers:
                clauses[name] = f"written by {_quoted_groups(writers)}"
            elif parents:
                clauses[name] = f"its input comes from {_quoted_groups(parents)}"
        step.upstream_writers = _frozen_dict(clauses)


def resolve_column_collisions(steps: Sequence[Any], graph: Graph) -> None:
    """Refuse artifact and data type collisions, fork forkable writers onto own frames, refuse the other ones."""
    fmap = build_frame_map(steps, graph)
    passed_over = False
    fg_steps = [s for s in steps if isinstance(s, FeatureGroupStep)]
    _stamp_upstream_writers(fg_steps, graph, fmap)
    _raise_on_artifact_twins(fg_steps, graph, fmap)
    _raise_on_twins_in_one_step(fg_steps, graph, fmap)
    for collision in fmap.collisions():
        by_group: dict[Any, list[FeatureGroupStep]] = defaultdict(list)
        for twin in collision.steps:
            by_group[twin.feature_group].append(twin)
        pairs = [twins for twins in by_group.values() if len(twins) > 1]
        writing = [s for s in collision.steps if not _only_injected_key(s, collision.feature, graph, fmap)]
        if len({s.feature_group for s in writing}) < 2 or _safely_ordered(writing, collision.feature, steps, graph):
            for twins in pairs:
                passed_over |= _resolve_twins(collision, twins, steps, graph, fmap)
        else:
            for twins in pairs:
                _raise_on_data_types(collision, twins, graph, fmap)
            _separate_groups(collision, writing, steps, graph, fmap)
    if passed_over:
        _raise_on_shared_context_twins(steps, graph)


def _raise_on_shared_context_twins(steps: Sequence[Any], graph: Graph) -> None:
    """Refuse copies of one feature that differ in context, read different inputs and share a frame after the forks."""
    fmap = build_frame_map(steps, graph)
    for collision in fmap.collisions():
        by_group: dict[Any, list[FeatureGroupStep]] = defaultdict(list)
        for step in collision.steps:
            if not step.own_frame:
                by_group[(step.feature_group, step.compute_framework)].append(step)
        for twins in by_group.values():
            features = _writers(twins, collision)
            group_keys, context_keys = _differing_keys(features)
            inputs = {frozenset(fmap.direct_parents(f.uuid)) for f in features}
            if not any(f.initial_requested_data or graph.adjacency_list.get(f.uuid) for f in features):
                continue
            if len(twins) > 1 and context_keys and not group_keys and len(inputs) > 1:
                detail = _context_detail(context_keys, collision.name, twins[0].compute_framework.get_class_name())
                raise _error(twins, collision.feature, collision.name, graph, fmap, "context", detail, features)


def _separate_groups(
    collision: Collision, writing: list[FeatureGroupStep], steps: Sequence[Any], graph: Graph, fmap: FrameMap
) -> None:
    writing = sorted(writing, key=lambda s: s.feature_group.get_class_name())
    # A root step has no frame to seed from.
    forks = [s for s in writing if not fmap.is_root(s)]
    if all(s.own_frame for s in forks):
        detail = _reads_two(writing, collision.feature, steps, graph, fmap, _GROUPS_REMEDY)
    else:
        shape = _shape(writing, collision.feature, steps, graph, fmap, _GROUPS_REMEDY)
        detail = _fork_writers(shape, forks)
    if detail is not None:
        if not detail.endswith(_GROUPS_REMEDY):
            detail = f"{detail} {_GROUPS_REMEDY}"
        features = _writers(writing, collision)
        raise _error(writing, collision.feature, collision.name, graph, fmap, "feature_groups", detail, features)


def _resolve_twins(
    collision: Collision, twins: list[FeatureGroupStep], steps: Sequence[Any], graph: Graph, fmap: FrameMap
) -> bool:
    """Fork or refuse the twins; True when they are left to the check after every fork."""
    _raise_on_data_types(collision, twins, graph, fmap)
    features = _writers(twins, collision)
    group_keys, context_keys = _differing_keys(features)
    if not group_keys:
        split = declared_split_keys(twins[0].feature_group).union(
            *(t.features.grouping_split_keys for t in twins), *(f.options.split_context_keys for f in features)
        )
        if not split.intersection(context_keys) and len({t.compute_framework for t in twins}) == 1:
            # _raise_on_shared_context_twins refuses the ones that still share a frame once every fork is made.
            return True
    remedy = _REMEDY if group_keys else _CONTEXT_REMEDY if context_keys else _FRAMEWORK_REMEDY
    detail = _fork_writers(_shape(twins, collision.feature, steps, graph, fmap, remedy), twins)
    if detail is not None:
        raise _error(twins, collision.feature, collision.name, graph, fmap, "options", detail, features)
    return False


class _Stamper:
    """Predicts the frame each stamped step resolves to, for an own-frame twin the frame it seeds from."""

    def __init__(self, pre_tfs: Sequence[Any], final: Sequence[Any], graph: Graph) -> None:
        self.fmap = build_frame_map(pre_tfs, graph)
        self.steps = [s for s in final if isinstance(s, FeatureGroupStep)]
        self.hops = [s for s in final if isinstance(s, TransformFrameworkStep)]
        self.joins = [s for s in final if isinstance(s, JoinStep)]
        self.owner = {u: s for s in self.steps for u in s.get_uuids()}
        self.steps_by_uuid: dict[UUID | None, FeatureGroupStep] = {s.uuid: s for s in self.steps}

    def _frames(self, step: FeatureGroupStep) -> frozenset[Frame]:
        return frozenset({("step", step.uuid)}) if step.own_frame else self.fmap.frames_of(step)

    def _hop_uuid(self, step: FeatureGroupStep, inner: Frame) -> UUID | None:
        if step.reads_join_result:
            return None
        found = [
            t
            for t in self.hops
            if t.uuid in step.tfs_ids
            and t.to_framework is step.compute_framework
            and not t.link_id
            and not t.private_copy
            and (source := self.steps_by_uuid.get(t.source_step_uuid)) is not None
            and inner in self._frames(source)
        ]
        return found[0].uuid if len(found) == 1 else None

    def _destination_uuid(self, join: JoinStep) -> UUID | None:
        if join.destination_hop_uuid is not None:
            return join.destination_hop_uuid
        owners = {self.owner[u] for u in join.destination_framework_uuids if u in self.owner}
        found = {self._owner_uuid(o) for o in owners}
        return next(iter(found)) if len(found) == 1 else None

    def _owner_uuid(self, owner: FeatureGroupStep) -> UUID | None:
        if owner.own_frame:
            return owner.uuid
        return self._single_uuid(owner)

    def _join_uuid(self, step: FeatureGroupStep, serving: frozenset[UUID]) -> UUID | None:
        joins = [j for j in self.joins if j.uuid in serving]
        if len(joins) != len(serving) or not joins:
            return None
        if any(
            j.destination_framework is not step.compute_framework
            or j.link.jointype in (JoinType.APPEND, JoinType.UNION)
            for j in joins
        ):
            return None
        found = {self._destination_uuid(j) for j in joins}
        return next(iter(found)) if len(found) == 1 else None

    def _single_uuid(self, step: FeatureGroupStep) -> UUID | None:
        frames = self.fmap.frames_of(step)
        if len(frames) != 1:
            return None
        (frame,) = frames
        if frame[0] == "step":
            return cast(UUID, frame[1])
        if frame[0] == "hop":
            return self._hop_uuid(step, frame[1])
        return self._join_uuid(step, frame[1])

    def stamp(self) -> None:
        for step in self.steps:
            planned = self._single_uuid(step)
            if planned is not None and planned != step.uuid:
                step.planned_frame = planned
                self._look_up_through_listed_member(step)

    def _look_up_through_listed_member(self, step: FeatureGroupStep) -> None:
        """An own-frame step without hops finds its planned frame only through a member that frame lists."""
        owner = self.steps_by_uuid.get(step.planned_frame)
        if not step.own_frame or step.tfs_ids or owner is None or step.features.any_uuid in owner.children_if_root:
            return
        if listed := step.get_uuids() & owner.children_if_root:
            step.features.any_uuid = min(listed)


def stamp_planned_frames(pre_tfs: Sequence[Any], final: Sequence[Any], graph: Graph) -> None:
    """Stamp every step whose frame the planner can predict."""
    _Stamper(pre_tfs, final, graph).stamp()

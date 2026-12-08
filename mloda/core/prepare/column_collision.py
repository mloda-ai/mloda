"""Plan-time handling of twin steps that would write one column into one frame: fork the tested shape, refuse the rest."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal
from mloda.core.abstract_plugins.components.link import JoinType
from mloda.core.abstract_plugins.components.property_spec import declared_split_keys
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.prepare.frame_map import Collision, Frame, FrameMap, build_frame_map
from mloda.core.prepare.graph.graph import Graph

_FORKABLE_SHAPES = frozenset({"direct", "consumer", "hop", "join"})
_REMEDY = "Let the key forward to the input, or request the two option sets in separate runs."

_CONTEXT_REMEDY = (
    "Push the key to the input with cascade_context_keys, or request the two option sets in separate runs."
)
_FRAMEWORK_REMEDY = "Request the feature on one compute framework, or in separate runs."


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
    copies: Sequence[Feature] | None = None,
) -> ColumnCollisionError:
    features = list(copies) if copies is not None else _twin_features(twins, name)
    group, context = _differing_keys(features)
    group_class = twins[0].feature_group.get_class_name()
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
            raise _error(twins, name, name, graph, fmap, "artifact", detail)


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


def _data_types_error(
    collision: Collision, twins: Sequence[FeatureGroupStep], graph: Graph, fmap: FrameMap
) -> ColumnCollisionError | None:
    copies = _writers(twins, collision)
    types = sorted({str(f.data_type) for f in copies if f.data_type is not None})
    if len(types) < 2:
        return None
    detail = f"is requested as two data types {types}; request one type."
    return _error(twins, collision.feature, collision.name, graph, fmap, "data_types", detail, copies)


def _twin_frames(twins: Sequence[FeatureGroupStep], fmap: FrameMap) -> set[Frame]:
    return set().union(*(fmap.frames_of(t) for t in twins))


def _names(step: FeatureGroupStep) -> str:
    return ", ".join(sorted({str(f.name) for f in step.features.features}))


def _shape(twins: Sequence[FeatureGroupStep], steps: Sequence[Any], graph: Graph, fmap: FrameMap, remedy: str) -> str:
    """A label from _FORKABLE_SHAPES, or the refusal detail."""
    # frames_of is cached before any fork; visible_uuids reads own_frame live, as add_tfs does.
    cannot = f"The plan cannot fork this consumer shape yet. {remedy}"
    frames = _twin_frames(twins, fmap)
    if any(f[0] == "join" for f in frames):
        return cannot
    own = {u for t in twins for u in t.get_uuids()}
    ancestors = graph.parent_to_children_mapping
    readers = sorted(
        (
            s
            for s in steps
            if isinstance(s, FeatureGroupStep)
            and s not in twins
            and any(own & ancestors.get(u, set()) for u in s.get_uuids())
        ),
        key=_names,
    )
    for reader in readers:
        read = {
            i
            for i, t in enumerate(twins)
            if any({*t.get_uuids()} & ancestors.get(u, set()) for u in reader.get_uuids())
        }
        if len(read) > 1:
            return f"The feature '{_names(reader)}' reads both twins, but one step reads one frame. {remedy}"
    joins = [j for j in steps if isinstance(j, JoinStep)]
    lineage = set().union(*(ancestors.get(u, set()) for u in own))
    owner_of = {u: st.compute_framework for st in steps if isinstance(st, FeatureGroupStep) for u in st.get_uuids()}
    step_of = {u: st for st in steps if isinstance(st, FeatureGroupStep) for u in st.get_uuids()}
    forking = frozenset(t.uuid for t in twins)
    reader_uuids = {u for r in readers for u in r.get_uuids()}
    visible = {r.uuid: fmap.visible_uuids(r) for r in readers}
    for reader in readers:
        joined_in = any(j.reads_join_frame(visible[reader.uuid]) for j in joins)
        foreign = {
            p
            for u in reader.get_uuids()
            for p in fmap.direct_parents(u)
            if p not in own
            and p not in reader_uuids
            and not any(p in step_of and fmap.seeds_frame(step_of[p], t, forking) for t in twins)
        }
        if foreign and not joined_in and any(owner_of.get(p) is reader.compute_framework for p in foreign):
            return f"The feature '{_names(reader)}' reads a column from outside the twins' frame. {remedy}"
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
            if any(join.reads_join_frame(fmap.visible_uuids(t)) for t in twins):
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


def resolve_column_collisions(steps: Sequence[Any], graph: Graph) -> None:
    """Refuse artifact and data type twins, fork forkable twins onto own frames, refuse the other collisions."""
    fmap = build_frame_map(steps, graph)
    fg_steps = [s for s in steps if isinstance(s, FeatureGroupStep)]
    _raise_on_artifact_twins(fg_steps, graph, fmap)
    _raise_on_twins_in_one_step(fg_steps, graph, fmap)
    for collision in fmap.collisions():
        by_group: dict[Any, list[FeatureGroupStep]] = defaultdict(list)
        for twin in collision.steps:
            by_group[twin.feature_group].append(twin)
        for twins in by_group.values():
            if len(twins) > 1:
                _resolve_twins(collision, twins, steps, graph, fmap)


def _resolve_twins(
    collision: Collision, twins: list[FeatureGroupStep], steps: Sequence[Any], graph: Graph, fmap: FrameMap
) -> None:
    typed = _data_types_error(collision, twins, graph, fmap)
    if typed is not None:
        raise typed
    group_keys, context_keys = _differing_keys(_twin_features(twins, collision.feature))
    if not group_keys:
        features = _twin_features(twins, collision.feature)
        split = declared_split_keys(twins[0].feature_group).union(
            *(t.features.grouping_split_keys for t in twins), *(f.options.split_context_keys for f in features)
        )
        if not split.intersection(context_keys) and len({t.compute_framework for t in twins}) == 1:
            return  # the engine refuses same-framework plain context twins (_reject_twins_sharing_a_frame)
    remedy = _REMEDY if group_keys else _CONTEXT_REMEDY if context_keys else _FRAMEWORK_REMEDY
    shape = _shape(twins, steps, graph, fmap, remedy)
    if shape not in _FORKABLE_SHAPES:
        detail = shape
    elif not all(_has_seed(t.compute_framework) for t in twins):
        detail = "Implement ComputeFramework.seed_frame to let the framework fork the frame."
    else:
        for twin in twins:
            twin.own_frame = True
            twin.own_frame_reason = twin.own_frame_reason or "twin"
        return
    raise _error(twins, collision.feature, collision.name, graph, fmap, "options", detail)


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


def stamp_planned_frames(pre_tfs: Sequence[Any], final: Sequence[Any], graph: Graph) -> None:
    """Stamp every step whose frame the planner can predict."""
    _Stamper(pre_tfs, final, graph).stamp()

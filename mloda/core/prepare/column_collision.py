"""Plan-time handling of twin steps that would write one column into one frame: fork the tested shape, refuse the rest."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.prepare.frame_map import Collision, FrameMap, build_frame_map
from mloda.core.prepare.graph.graph import Graph

_FORKABLE_SHAPES = frozenset({"direct"})
_REMEDY = "Let the key forward to the input, or request the two option sets in separate runs."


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


def _error(
    twins: Sequence[FeatureGroupStep], name: str, column: str, graph: Graph, fmap: FrameMap, reason: str, detail: str
) -> ColumnCollisionError:
    features = _twin_features(twins, name)
    group, context = _differing_keys(features)
    group_class = twins[0].feature_group.get_class_name()
    framework = twins[0].compute_framework.get_class_name()
    nodes = graph.get_nodes()
    inputs = sorted({str(nodes[p].feature.name) for f in features for p in fmap.direct_parents(f.uuid) if p in nodes})
    if reason == "options":
        message = (
            f"Feature '{name}' of {group_class} is requested under two option sets that differ in "
            f"{_keys_text(group, context)}. Both steps would write the column '{column}' into one frame on "
            f"{framework}, because {_does_not_forward(group + context, inputs)}. {detail}"
        )
    else:
        message = f"Feature '{name}' of {group_class} {detail}"
    return ColumnCollisionError(
        message,
        feature=name,
        feature_group=group_class,
        option_keys=tuple(group + context),
        compute_framework=framework,
        inputs=tuple(inputs),
        resolving_paths=tuple(f.resolving_path for f in features),
        planned_names=tuple(sorted({str(f.name) for t in twins for f in t.features.features})),
        reason=reason,
    )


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


def _data_types_error(collision: Collision, graph: Graph, fmap: FrameMap) -> ColumnCollisionError | None:
    twins = list(collision.steps)
    types = sorted({str(f.data_type) for f in _twin_features(twins, collision.feature) if f.data_type is not None})
    if len(types) < 2:
        return None
    detail = f"is requested as two data types {types}; request one type."
    return _error(twins, collision.feature, collision.name, graph, fmap, "data_types", detail)


def _is_direct(twins: Sequence[FeatureGroupStep], steps: Sequence[Any], graph: Graph, fmap: FrameMap) -> bool:
    """Every twin is a leaf, and all twins sit on one root frame that no JoinStep touches."""
    if any(graph.adjacency_list.get(u) for t in twins for u in t.get_uuids()):
        return False
    frames = set().union(*(fmap.frames_of(t) for t in twins))
    if len(frames) != 1:
        return False
    (frame,) = frames
    if frame[0] != "step":
        return False
    frame_uuid = frame[1]
    root = {u for s in steps if isinstance(s, FeatureGroupStep) and s.uuid == frame_uuid for u in s.get_uuids()}
    return not any(
        (j.destination_framework_uuids | j.source_framework_uuids) & root for j in steps if isinstance(j, JoinStep)
    )


def _has_seed(framework: type[ComputeFramework]) -> bool:
    return bool(framework.seed_frame.__func__ is not ComputeFramework.seed_frame.__func__)  # type: ignore[attr-defined]


def resolve_column_collisions(steps: Sequence[Any], graph: Graph) -> None:
    """Refuse artifact and data type twins, fork forkable twins onto own frames, refuse the other collisions."""
    fmap = build_frame_map(steps, graph)
    fg_steps = [s for s in steps if isinstance(s, FeatureGroupStep)]
    _raise_on_artifact_twins(fg_steps, graph, fmap)
    for collision in fmap.collisions():
        twins = list(collision.steps)
        if len({t.feature_group for t in twins}) > 1:
            continue
        typed = _data_types_error(collision, graph, fmap)
        if typed is not None:
            raise typed
        if not _differing_keys(_twin_features(twins, collision.feature))[0]:
            continue  # context-only twins are the engine's concern (_reject_twins_sharing_a_frame)
        if not _is_direct(twins, steps, graph, fmap):
            detail = f"The plan cannot fork this consumer shape yet. {_REMEDY}"
        elif not _has_seed(twins[0].compute_framework):
            detail = "Implement ComputeFramework.seed_frame to let the framework fork the frame."
        else:
            for twin in twins:
                twin.own_frame = True
            continue
        raise _error(twins, collision.feature, collision.name, graph, fmap, "options", detail)


def stamp_planned_frames(pre_tfs: Sequence[Any], final: Sequence[Any], graph: Graph) -> None:
    """Record the frame-making step on each appending step with one same-framework frame; skip plans with joins or hops."""
    if any(isinstance(s, JoinStep) or not isinstance(s, FeatureGroupStep) for s in final):
        return
    fmap = build_frame_map(pre_tfs, graph)
    for step in final:
        if step.own_frame:
            continue
        frames = fmap.frames_of(step)
        if len(frames) == 1:
            (frame,) = frames
            if frame[0] == "step" and frame[1] != step.uuid:
                step.planned_frame = frame[1]

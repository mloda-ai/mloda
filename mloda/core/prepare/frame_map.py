"""Which working frame each FeatureGroupStep writes into, and which steps write one column name into one frame.

A frame is ("step", uuid) for a root or own-frame step, or ("hop", frame, framework) for a framework change.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.prepare.graph.graph import Graph

Frame = tuple[Any, ...]


def root_frames_of(
    uuids: Iterable[UUID],
    owning_step_of: dict[UUID, UUID],
    root_steps: set[UUID],
    lineage_of: Callable[[UUID], set[UUID]],
) -> set[UUID]:
    """The root steps whose frame holds each uuid, or the uuid's own step when no root step is in its lineage."""
    found: set[UUID] = set()
    for uuid in uuids:
        lineage = {owning_step_of.get(u, u) for u in lineage_of(uuid)}
        found |= (lineage & root_steps) or {owning_step_of.get(uuid, uuid)}
    return found


def direct_ancestors(uuid: UUID, ancestors_of: dict[UUID, set[UUID]]) -> set[UUID]:
    """Transitive reduction of uuid's ancestors; assumes a transitively closed mapping."""
    ancestors = ancestors_of.get(uuid, set())
    covered: set[UUID] = set()
    direct: set[UUID] = set()
    for ancestor in sorted(ancestors, key=lambda a: len(ancestors_of.get(a, ())), reverse=True):
        if ancestor not in covered:
            direct.add(ancestor)
            covered |= ancestors_of.get(ancestor, set())
    return direct


@dataclass(frozen=True)
class Collision:
    name: str
    steps: tuple[FeatureGroupStep, ...]
    feature: str = ""


def _closure(frame: Frame) -> set[Frame]:
    found = {frame}
    while frame[0] == "hop":
        frame = frame[1]
        found.add(frame)
    return found


def _parts(features: Iterable[Feature], name: str) -> frozenset[str] | None:
    """The parts of `name` the features write, or None when one writes the whole feature."""
    parts: set[str] = set()
    for feature in features:
        if str(feature.name) == name:
            if not feature.parts_only:
                return None
            parts |= feature.requested_parts
    return frozenset(parts)


def writes_overlap(a: Iterable[Feature], b: Iterable[Feature], name: str) -> bool:
    """Whether two writers of `name` overlap: unless both write only disjoint parts."""
    parts_a, parts_b = _parts(a, name), _parts(b, name)
    return parts_a is None or parts_b is None or bool(parts_a & parts_b)


class FrameMap:
    def __init__(self, steps: Iterable[Any], graph: Graph) -> None:
        steps = list(steps)
        self._steps = [s for s in steps if isinstance(s, FeatureGroupStep)]
        self._joins = [s for s in steps if isinstance(s, JoinStep)]
        self._ancestors = graph.parent_to_children_mapping
        self._owner = {uuid: step for step in self._steps for uuid in step.get_uuids()}
        self._frames: dict[UUID, frozenset[Frame]] = {}

    def direct_parents(self, uuid: UUID) -> set[UUID]:
        return direct_ancestors(uuid, self._ancestors)

    def _is_root(self, step: FeatureGroupStep) -> bool:
        return not any(self._ancestors.get(uuid) for uuid in step.get_uuids())

    def frames_of(self, step: FeatureGroupStep) -> frozenset[Frame]:
        cached = self._frames.get(step.uuid)
        if cached is not None:
            return cached
        frames: set[Frame] = set()
        # A forked appending step keeps its planned frame; its children sit on its own frame (("step", uuid)).
        if not (step.own_frame and step.feature_group.replaces_rows() or self._is_root(step)):
            serving = frozenset(j.uuid for j in self._joins if j.reads_join_frame(step.required_uuids))
            if serving:
                frames.add(("join", serving))
            parents = {p for uuid in step.get_uuids() for p in self.direct_parents(uuid)}
            if not serving:
                for parent in {self._owner[p] for p in parents if p in self._owner} - {step}:
                    inner = {("step", parent.uuid)} if parent.own_frame else self.frames_of(parent)
                    if parent.compute_framework is step.compute_framework:
                        frames |= inner
                    else:
                        frames |= {("hop", f, step.compute_framework) for f in inner}
        result = frozenset(frames) or frozenset({("step", step.uuid)})
        self._frames[step.uuid] = result
        return result

    def _meet(self, a: FeatureGroupStep, b: FeatureGroupStep) -> bool:
        for fa in self.frames_of(a):
            for fb in self.frames_of(b):
                if fa in _closure(fb) or fb in _closure(fa):
                    return True
        return False

    def collisions(self) -> list[Collision]:
        by_name: dict[str, list[FeatureGroupStep]] = defaultdict(list)
        for step in self._steps:
            for name in {str(f.name) for f in step.features.features}:
                by_name[name].append(step)
        found: list[Collision] = []
        for name, group in by_name.items():
            involved = [
                s
                for s in group
                if any(
                    o is not s and self._meet(s, o) and writes_overlap(s.features.features, o.features.features, name)
                    for o in group
                )
            ]
            if len(involved) < 2:
                continue
            written = [_parts(s.features.features, name) for s in involved]
            shared = sorted(
                p for p in {p for w in written for p in w or ()} if sum(w is None or p in w for w in written) > 1
            )
            found.append(Collision(f"{name}~{shared[0]}" if shared else name, tuple(involved), name))
        return sorted(found, key=lambda c: c.name)


def build_frame_map(steps: Iterable[Any], graph: Graph) -> FrameMap:
    return FrameMap(steps, graph)

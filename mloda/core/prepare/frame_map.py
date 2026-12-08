"""Which working frame each FeatureGroupStep writes into, and which steps write one column name into one frame.

A frame is ("step", uuid) for a root or own-frame step, ("join", joins) for a step served by joins, or
("hop", frame, framework) for a framework change; a join reader fed by its own hop sits on that hop's frame.
"""

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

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


def edge_parents(graph: Graph) -> dict[UUID, set[UUID]]:
    """The graph's direct edges reversed: each node to its direct parents."""
    parents: dict[UUID, set[UUID]] = defaultdict(set)
    for parent, children in graph.adjacency_list.items():
        for child in children:
            parents[child].add(parent)
    return parents


def own_frame_blind(
    uuids: Iterable[UUID], parents_of: dict[UUID, set[UUID]], behind_own_frame: Callable[[UUID], bool]
) -> set[UUID]:
    """Nodes reached from uuids only through an own-frame parent, whose frame hides them."""
    direct: set[UUID] = set()
    hidden: set[UUID] = set()
    seen: set[tuple[UUID, bool]] = set()
    todo = [(p, False) for m in uuids for p in parents_of.get(m, ())]
    while todo:
        node, behind = todo.pop()
        if (node, behind) in seen:
            continue
        seen.add((node, behind))
        (hidden if behind else direct).add(node)
        through = behind or behind_own_frame(node)
        todo.extend((p, through) for p in parents_of.get(node, ()))
    return hidden - direct


def parents_on_one_hop(
    step: FeatureGroupStep,
    inputs: set[UUID],
    owner: dict[UUID, FeatureGroupStep],
    joins: Sequence[JoinStep],
    hop_of: Callable[[FeatureGroupStep], Hashable | None],
    reads_join: bool = False,
) -> dict[FeatureGroupStep, Hashable]:
    """The same-framework parents carrying a hop the step sits on, or {} unless they all sit on exactly one hop.

    A step reading no join side directly follows them (unless `reads_join`, for a redirected join reader); a parent
    without a hop must itself read a join.
    """
    if not reads_join and any(j.reads_join_frame(inputs) for j in joins):
        return {}
    parents = {owner[p] for p in inputs if p in owner and owner[p].compute_framework is step.compute_framework}
    parents.discard(step)
    if not parents or any(p.own_frame for p in parents):
        return {}
    hops = {p: hop_of(p) for p in parents}
    if len({h for h in hops.values() if h is not None}) != 1:
        return {}
    if any(h is None and not any(j.reads_join_frame(p.required_uuids) for j in joins) for p, h in hops.items()):
        return {}
    return {p: h for p, h in hops.items() if h is not None}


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


class FrameMap:
    def __init__(self, steps: Iterable[Any], graph: Graph) -> None:
        steps = list(steps)
        self._steps = [s for s in steps if isinstance(s, FeatureGroupStep)]
        self._joins = [s for s in steps if isinstance(s, JoinStep)]
        self._ancestors = graph.parent_to_children_mapping
        self._owner = {uuid: step for step in self._steps for uuid in step.get_uuids()}
        self._frames: dict[UUID, frozenset[Frame]] = {}
        self._graph = graph
        self._parents_of: dict[UUID, set[UUID]] | None = None

    def visible_uuids(self, step: FeatureGroupStep) -> set[UUID]:
        """The step's required uuids minus those reached only through an own-frame parent."""
        if not any(s.own_frame for s in self._steps):
            return step.required_uuids
        if self._parents_of is None:
            self._parents_of = edge_parents(self._graph)
        owner = self._owner
        blind = own_frame_blind(step.get_uuids(), self._parents_of, lambda n: n in owner and owner[n].own_frame)
        return step.required_uuids - blind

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
            visible = self.visible_uuids(step)
            serving = frozenset(j.uuid for j in self._joins if j.reads_join_frame(visible))
            parents = {p for uuid in step.get_uuids() for p in self.direct_parents(uuid)}
            if serving:
                frames.add(("join", serving))
                if all(j.destination_framework is step.compute_framework for j in self._joins if j.uuid in serving):
                    # The run puts a reader fed by its own hop on that hop's frame, unless it reads a join side
                    # through its direct inputs: that join consumer stays on the join frame.
                    inputs = self._input_uuids(step)
                    hop_fed = {
                        p
                        for p in parents
                        if p in self._owner
                        and self._owner[p].compute_framework != step.compute_framework
                        and not any(j.serves(step.compute_framework, p, step.required_uuids) for j in self._joins)
                    }
                    joins_serving = [j for j in self._joins if j.uuid in serving]
                    on_hop = parents_on_one_hop(step, inputs, self._owner, self._joins, self._hop_frame_of)
                    on_hop_uuids = {u for p in on_hop for u in p.get_uuids()}
                    if (hop_fed or on_hop) and not any(j.reads_join_frame(inputs) for j in joins_serving):
                        frames = self._parent_frames(step, hop_fed | on_hop_uuids)

                else:
                    redirected = parents_on_one_hop(
                        step, self._input_uuids(step), self._owner, self._joins, self._hop_frame_of, reads_join=True
                    )
                    if redirected:
                        frames = self._parent_frames(step, {u for p in redirected for u in p.get_uuids()})
            else:
                frames |= self._parent_frames(step, parents)
        result = frozenset(frames) or frozenset({("step", step.uuid)})
        self._frames[step.uuid] = result
        return result

    def _input_uuids(self, step: FeatureGroupStep) -> set[UUID]:
        if self._parents_of is None:
            self._parents_of = edge_parents(self._graph)
        return {p for u in step.get_uuids() for p in self._parents_of.get(u, ())}

    def _hop_frame_of(self, step: FeatureGroupStep) -> frozenset[Frame] | None:
        frames = self.frames_of(step)
        return frames if all(f[0] == "hop" for f in frames) else None

    def _parent_frames(self, step: FeatureGroupStep, parents: set[UUID]) -> set[Frame]:
        frames: set[Frame] = set()
        for parent in {self._owner[p] for p in parents if p in self._owner} - {step}:
            inner = {("step", parent.uuid)} if parent.own_frame else self.frames_of(parent)
            if parent.compute_framework is step.compute_framework:
                frames |= inner
            else:
                frames |= {("hop", f, step.compute_framework) for f in inner}
        return frames

    def _join_bases(self, frame: Frame) -> set[Frame]:
        """Frames a join frame is merged into: the run merges into each destination owner, a later hop copies it."""
        bases: set[Frame] = set()
        for member in _closure(frame):
            if member[0] != "join":
                continue
            for join in self._joins:
                if join.uuid not in member[1]:
                    continue
                for uuid in join.destination_framework_uuids:
                    owner = self._owner.get(uuid)
                    if owner is not None:
                        bases |= {("step", owner.uuid)} if owner.own_frame else self.frames_of(owner)
        return bases

    def _meet(self, a: FeatureGroupStep, b: FeatureGroupStep) -> bool:
        for fa in self.frames_of(a):
            for fb in self.frames_of(b):
                if fa in _closure(fb) or fb in _closure(fa):
                    return True
                if self._join_bases(fa) & _closure(fb) or self._join_bases(fb) & _closure(fa):
                    return True
        return False

    @staticmethod
    def _parts(step: FeatureGroupStep, name: str) -> frozenset[str] | None:
        """The parts of `name` the step writes, or None when it writes the whole feature."""
        parts: set[str] = set()
        for feature in step.features.features:
            if str(feature.name) == name:
                if not feature.parts_only:
                    return None
                parts |= feature.requested_parts
        return frozenset(parts)

    def _overlap(self, a: FeatureGroupStep, b: FeatureGroupStep, name: str) -> bool:
        parts_a, parts_b = self._parts(a, name), self._parts(b, name)
        return parts_a is None or parts_b is None or bool(parts_a & parts_b)

    def collisions(self) -> list[Collision]:
        by_name: dict[str, list[FeatureGroupStep]] = defaultdict(list)
        for step in self._steps:
            for name in {str(f.name) for f in step.features.features}:
                by_name[name].append(step)
        found: list[Collision] = []
        for name, group in by_name.items():
            involved = [
                s for s in group if any(o is not s and self._meet(s, o) and self._overlap(s, o, name) for o in group)
            ]
            if len(involved) < 2:
                continue
            parts = sorted({p for s in involved for p in (self._parts(s, name) or ())})
            found.append(Collision(f"{name}~{parts[0]}" if parts else name, tuple(involved), name))
        return sorted(found, key=lambda c: c.name)


def build_frame_map(steps: Iterable[Any], graph: Graph) -> FrameMap:
    return FrameMap(steps, graph)

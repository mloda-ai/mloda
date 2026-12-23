"""Which working frame each FeatureGroupStep writes into, and which steps write one column name into one frame.

A frame is ("step", uuid) for a root or own-frame step, ("join", joins) for a step served by joins, or
("hop", frame, framework) for a framework change; a join reader fed by its own hop sits on that hop's frame.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar
from uuid import UUID

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.link import JoinType
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.prepare.graph.graph import Graph

Frame = tuple[Any, ...]
Hop = TypeVar("Hop", bound=Hashable)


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


def same_framework_lineage(
    uuid: UUID, graph: Graph, edge_parents_of: dict[UUID, set[UUID]], direct_cache: dict[UUID, set[UUID]]
) -> set[UUID]:
    """`uuid` plus its ancestors reachable without crossing a compute-framework change."""
    nodes = graph.get_nodes()

    def framework(node: UUID) -> Any:
        props = nodes.get(node)
        return props.feature.get_compute_framework() if props is not None else None

    ancestors = graph.parent_to_children_mapping

    def direct_parents(node: UUID) -> set[UUID]:
        cached = direct_cache.get(node)
        if cached is None:
            above = ancestors.get(node, set())
            cached = edge_parents_of.get(node, set()) | (above - set().union(*(ancestors.get(a, set()) for a in above)))
            direct_cache[node] = cached
        return cached

    own_framework = framework(uuid)
    lineage = {uuid}
    stack = [uuid]
    while stack:
        for parent in direct_parents(stack.pop()) - lineage:
            if framework(parent) == own_framework:
                lineage.add(parent)
                stack.append(parent)
    return lineage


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


def seeds_frame(
    parent: UUID,
    step: UUID,
    lineage_of: Callable[[UUID], set[UUID]],
    is_own: Callable[[UUID], bool],
    appending: Callable[[UUID], bool],
) -> bool:
    """Whether step's frame is a seeded copy holding the columns of the parent step, through appending own frames only."""
    lineage = lineage_of(step)
    if parent == step or parent not in lineage:
        return False
    key_parent = {s for s in lineage_of(parent) if is_own(s)}
    key_step = {s for s in lineage if is_own(s)}
    return key_parent < key_step and all(appending(s) for s in key_step - key_parent)


def parents_on_one_hop(
    step: FeatureGroupStep,
    inputs: set[UUID],
    owner: dict[UUID, FeatureGroupStep],
    joins: Sequence[JoinStep],
    hop_of: Callable[[FeatureGroupStep], Hop | None],
    reads_join: bool = False,
) -> dict[FeatureGroupStep, Hop]:
    """The same-framework parents carrying a hop the step sits on, or {} unless they all sit on exactly one hop."""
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
        self._by_uuid = {step.uuid: step for step in self._steps}
        self._has_own = any(step.own_frame for step in self._steps)
        self._joins_of_consumer: dict[UUID, list[JoinStep]] = defaultdict(list)
        self._sides_count: Counter[tuple[UUID, frozenset[UUID], frozenset[UUID]]] = Counter(
            self._sides(j) for j in self._joins
        )
        for join in self._joins:
            for consumer in join.consumers:
                self._joins_of_consumer[consumer].append(join)
        self._lineages: dict[UUID, set[UUID]] = {}
        self._direct_cache: dict[UUID, set[UUID]] = {}
        self._frames: dict[UUID, frozenset[Frame]] = {}
        self._graph = graph
        self._parents_of: dict[UUID, set[UUID]] | None = None
        self._own_joins: dict[tuple[UUID, frozenset[UUID]], FeatureGroupStep | None] = {}

    def visible_uuids(self, step: FeatureGroupStep) -> set[UUID]:
        """The step's required uuids minus those reached only through an own-frame parent."""
        if not any(s.own_frame for s in self._steps):
            return step.required_uuids
        if self._parents_of is None:
            self._parents_of = edge_parents(self._graph)
        owner = self._owner
        blind = own_frame_blind(step.get_uuids(), self._parents_of, lambda n: n in owner and owner[n].own_frame)
        return step.required_uuids - blind

    def lineage_steps(self, step_uuid: UUID) -> set[UUID]:
        """The owning steps of the step's same-framework lineage (shared with add_tfs)."""
        cached = self._lineages.get(step_uuid)
        if cached is not None:
            return cached
        if self._parents_of is None:
            self._parents_of = edge_parents(self._graph)
        found: set[UUID] = {step_uuid}
        for member in self._by_uuid[step_uuid].get_uuids():
            for uuid in same_framework_lineage(member, self._graph, self._parents_of, self._direct_cache):
                found.add(self._owner[uuid].uuid if uuid in self._owner else uuid)
        self._lineages[step_uuid] = found
        return found

    def seeds_frame(
        self, parent: FeatureGroupStep, step: FeatureGroupStep, also_own: frozenset[UUID] = frozenset()
    ) -> bool:
        """seeds_frame over this map's steps; also_own names steps about to fork."""
        return seeds_frame(
            parent.uuid,
            step.uuid,
            self.lineage_steps,
            lambda s: s in also_own or self._by_uuid[s].own_frame,
            lambda s: not self._by_uuid[s].feature_group.replaces_rows(),
        )

    def direct_parents(self, uuid: UUID) -> set[UUID]:
        return direct_ancestors(uuid, self._ancestors)

    @staticmethod
    def _sides(j: JoinStep) -> tuple[UUID, frozenset[UUID], frozenset[UUID]]:
        return j.link.uuid, frozenset(j.destination_framework_uuids), frozenset(j.source_framework_uuids)

    def own_join_frame(self, join: JoinStep, also_own: frozenset[UUID] = frozenset()) -> FeatureGroupStep | None:
        """The own-frame step the join merges into, if every consumer reads the dest side through it."""
        if not (self._has_own or also_own):
            return None
        cache_key = (join.uuid, also_own)
        if cache_key not in self._own_joins:
            self._own_joins[cache_key] = self._own_join_frame(join, also_own)
        return self._own_joins[cache_key]

    def _own_join_frame(self, join: JoinStep, also_own: frozenset[UUID]) -> FeatureGroupStep | None:
        if join.carriers or join.split_consumers is not None or join.link.jointype in (JoinType.APPEND, JoinType.UNION):
            return None

        if self._sides_count[self._sides(join)] > 1:
            return None
        consumers = join.consumers
        readers = [self._owner[u] for u in consumers if u in self._owner]
        owners = {self._own_side_owner(join, reader, also_own) for reader in readers}
        found = next(iter(owners)) if len(owners) == 1 else None
        return self._by_uuid[found] if found is not None else None

    def _own_side_owner(self, join: JoinStep, reader: FeatureGroupStep, also_own: frozenset[UUID]) -> UUID | None:
        dest = {self._owner[u].uuid for u in join.destination_framework_uuids if u in self._owner}
        source = {self._owner[u].uuid for u in join.source_framework_uuids if u in self._owner}
        parents = {self._owner[p] for p in self._input_uuids(reader) if p in self._owner} - {reader}
        reaching = [p for p in parents if self.lineage_steps(p.uuid) & dest]
        if len(reaching) != 1 or not any(self.lineage_steps(p.uuid) & source for p in parents):
            return None
        own = reaching[0]
        if (
            own.uuid in dest
            or self.lineage_steps(own.uuid) & source
            or own.compute_framework is not join.destination_framework
            or not (own.own_frame or own.uuid in also_own)
        ):
            return None
        if own.feature_group.replaces_rows():
            index = join.link.right_index if join.swap_merge_sides else join.link.left_index
            key = set(index.index)
            if join.link.asof_config is not None:
                asof = join.link.asof_config
                key.add(asof.right_time_column if join.swap_merge_sides else asof.left_time_column)
            declared = own.feature_group.index_columns() or []
            names = {str(f.name) for f in own.features.features}
            return own.uuid if key <= names or any(key <= set(i.index) for i in declared) else None
        return own.uuid if all(self.seeds_frame(self._by_uuid[d], own, also_own) for d in dest) else None

    def is_root(self, step: FeatureGroupStep) -> bool:
        return not any(self._ancestors.get(uuid) for uuid in step.get_uuids())

    def frames_of(self, step: FeatureGroupStep) -> frozenset[Frame]:
        cached = self._frames.get(step.uuid)
        if cached is not None:
            return cached
        frames: set[Frame] = set()
        joined_on = next(
            (
                owner
                for uuid in (step.get_uuids() if self._has_own else ())
                for join in self._joins_of_consumer.get(uuid, ())
                if (owner := self.own_join_frame(join)) is not None
            ),
            None,
        )
        # A forked appending step keeps its planned frame; its children sit on its own frame (("step", uuid)).
        if joined_on is not None:
            frames.add(("step", joined_on.uuid))
        elif not (step.own_frame and step.feature_group.replaces_rows() or self.is_root(step)):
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
        owners = {self._owner[p] for p in parents if p in self._owner} - {step}
        seeded = {
            p for p in owners for q in owners if p.compute_framework is q.compute_framework and self.seeds_frame(p, q)
        }
        for parent in owners - seeded:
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
                joined_on = self.own_join_frame(join)
                if joined_on is not None:
                    bases.add(("step", joined_on.uuid))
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

    def _clusters(self, group: list[FeatureGroupStep], name: str) -> Iterator[list[FeatureGroupStep]]:
        """The connected components of the writers of `name` that meet and overlap, in step order."""
        remaining = list(group)
        while remaining:
            cluster = [remaining.pop(0)]
            for member in cluster:  # grows while iterating
                near = [
                    s
                    for s in remaining
                    if self._meet(member, s) and writes_overlap(member.features.features, s.features.features, name)
                ]
                remaining = [s for s in remaining if s not in near]
                cluster += near
            yield [s for s in group if s in cluster]

    def collisions(self) -> list[Collision]:
        by_name: dict[str, list[FeatureGroupStep]] = defaultdict(list)
        for step in self._steps:
            for name in {str(f.name) for f in step.features.features}:
                by_name[name].append(step)
        found: list[Collision] = []
        for name, group in by_name.items():
            for involved in self._clusters(group, name):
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

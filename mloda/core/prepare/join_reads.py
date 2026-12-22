"""Stamps on each equi and as-of JoinStep which side's columns its readers read, and refuses reads of both.

Nodes are FeatureGroupStep uuids; a read is a column name plus the step owning it.
"""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import COLUMN_SEPARATOR
from mloda.core.abstract_plugins.components.link import JoinType
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep, covers
from mloda.core.prepare.frame_map import FrameMap, build_frame_map, edge_parents
from mloda.core.prepare.graph.graph import Graph

LEFT, RIGHT, BOTH = "left", "right", "both"

Read = tuple[str, UUID]
Sides = tuple[frozenset[UUID], frozenset[UUID]]


class _JoinReads:
    def __init__(self, steps: Sequence[Any], graph: Graph, joins: Sequence[JoinStep]) -> None:
        self.graph = graph
        self.fmap: FrameMap = build_frame_map(steps, graph)
        self.steps = {s.uuid: s for s in steps if isinstance(s, FeatureGroupStep)}
        self.owner = {u: s.uuid for s in self.steps.values() for u in s.get_uuids()}
        self.parents = edge_parents(graph)
        self.joins = joins
        self.sides = {j.uuid: self._sides(j) for j in joins}
        consumers = frozenset().union(*(j.consumers for j in steps if isinstance(j, JoinStep)))
        outside = [s for s in self.steps.values() if not s.get_uuids() & consumers]
        visible = {s.uuid: self.fmap.visible_uuids(s) for s in outside}
        self.readers: dict[UUID, list[FeatureGroupStep]] = {
            j.uuid: [s for s in self.steps.values() if s.get_uuids() & j.consumers]
            + [s for s in outside if j.reads_join_frame(visible[s.uuid])]
            for j in joins
        }
        self.reader_joins: dict[UUID, list[JoinStep]] = defaultdict(list)
        for j in joins:
            for reader in self.readers[j.uuid]:
                self.reader_joins[reader.uuid].append(j)
        self._touching: dict[tuple[UUID, UUID], bool] = {}
        self._activated: dict[UUID, list[tuple[UUID, frozenset[UUID]]]] = {}
        self._expanded: dict[tuple[UUID, frozenset[UUID], UUID], tuple[set[UUID], set[UUID]]] = {}
        self._reads: dict[UUID, set[Read]] = {}

    def _sides(self, join: JoinStep) -> Sides:
        destination = frozenset(self.owner[u] for u in join.destination_framework_uuids if u in self.owner)
        source = frozenset(self.owner[u] for u in join.source_framework_uuids if u in self.owner)
        return (source, destination) if join.swap_merge_sides else (destination, source)

    def _descends(self, step: UUID, ancestor: UUID) -> bool:
        above = self.graph.parent_to_children_mapping
        held = self.steps[ancestor].get_uuids()
        return any(above.get(u, set()) & held for u in self.steps[step].get_uuids())

    def _touches(self, step: UUID, other: UUID) -> bool:
        key = step, other
        if key not in self._touching:
            self._touching[key] = step == other or step in self.fmap.lineage_steps(other) or self._descends(step, other)
        return self._touching[key]

    def _relates(self, step: UUID, others: set[UUID] | frozenset[UUID]) -> bool:
        return any(self._touches(step, other) for other in others)

    def _activates(self, found: UUID) -> list[tuple[UUID, frozenset[UUID]]]:
        """(join, side) pairs that `found` connects: the other side of that join relates to it."""
        if found not in self._activated:
            self._activated[found] = [
                (join.uuid, there)
                for join in self.joins
                for here, there in (self.sides[join.uuid], self.sides[join.uuid][::-1])
                if any(self._touches(s, found) for s in here)
            ]
        return self._activated[found]

    def _expand(self, start: frozenset[UUID], avoid: frozenset[UUID], allowed: set[UUID]) -> set[UUID]:
        found = set(start)
        todo = list(start)
        while todo:
            for join, there in self._activates(todo.pop()):
                if join in allowed:
                    new = there - found - avoid
                    found |= new
                    todo.extend(new)
        return found

    def _one_column(self, step: UUID, join: JoinStep) -> bool:
        """Whether step is a shared ancestor of both sides, which sit on one frame and join on same-named keys."""
        left, right = self.sides[join.uuid]
        if not all(any(step in self.fmap.lineage_steps(s) for s in side) for side in (left, right)):
            return False
        frames = {self.fmap.frames_of(self.steps[s]) for s in left | right}
        keys = zip(join.link.left_index.index, join.link.right_index.index)
        return len(frames) == 1 and len(next(iter(frames))) == 1 and all(a == b for a, b in keys)

    def _side(self, step: UUID, join: JoinStep, reader: UUID, out: frozenset[UUID]) -> str | None:
        left, right = self.sides[join.uuid]
        if step in left or step in right:
            return BOTH if step in left and step in right else LEFT if step in left else RIGHT
        found = self._relates(step, left), self._relates(step, right)
        if not any(found):
            key = join.uuid, out, reader
            if key not in self._expanded:
                allowed = {
                    k.uuid
                    for k in self.reader_joins[reader]
                    if k.uuid not in out and set(self.sides[k.uuid]) != {left, right}
                }
                self._expanded[key] = self._expand(left, right, allowed), self._expand(right, left, allowed)
            connected_left, connected_right = self._expanded[key]
            found = self._relates(step, connected_left), self._relates(step, connected_right)
        if all(found):
            return LEFT if self._one_column(step, join) else BOTH
        return LEFT if found[0] else RIGHT if found[1] else None

    def _kept_reads(self, reader: FeatureGroupStep) -> set[Read]:
        """keep_index columns, taken by name from the reader's frame, sided by the root they were injected into."""
        above = self.graph.parent_to_children_mapping
        found: set[Read] = set()
        for feature in reader.features.features:
            if not feature.initial_requested_data or not feature.result_index_columns:
                continue
            ancestors = {self.owner[u] for u in above.get(feature.uuid, set()) if u in self.owner}
            sources = dict(feature.result_index_sources)
            for column in feature.result_index_columns:
                found |= {
                    (column, s)
                    for s in ancestors
                    if any(str(f.name) == column for f in self.steps[s].features.features)
                    and sources.get(column, self.steps[s].feature_group) is self.steps[s].feature_group
                }
        return found

    def _direct_reads(self, reader: FeatureGroupStep) -> set[Read]:
        if reader.uuid in self._reads:
            return self._reads[reader.uuid]
        nodes = self.graph.get_nodes()
        found: set[Read] = set()
        for u in reader.get_uuids():
            for p in self.parents.get(u, ()):
                if p not in self.owner or self.owner[p] == reader.uuid:
                    continue
                feature = nodes[p].feature
                name = str(feature.name)
                # parts_only holds only while every request merged into this node asked for a part
                parts = feature.requested_parts if feature.parts_only else ()
                names = [f"{name}{COLUMN_SEPARATOR}{part}" for part in parts] or [name]
                found |= {(n, self.owner[p]) for n in names}
        self._reads[reader.uuid] = found
        return found

    def stamp(self, join: JoinStep) -> None:
        readers = self.readers[join.uuid]
        sided: dict[str, set[Read]] = {LEFT: set(), RIGHT: set(), BOTH: set()}
        for reader in readers:
            own = frozenset({join.uuid})
            reads = [(read, own) for read in self._direct_reads(reader) | self._kept_reads(reader)]
            for other in self.reader_joins[reader.uuid]:
                if other.uuid == join.uuid:
                    continue
                asof = other.link.asof_config
                left_columns = other.link.left_index.index + ((asof.left_time_column,) if asof else ())
                right_columns = other.link.right_index.index + ((asof.right_time_column,) if asof else ())
                for columns, side_steps in zip((left_columns, right_columns), self.sides[other.uuid]):
                    reads += [((c, s), own | {other.uuid}) for c in columns for s in side_steps]
            for read, out in reads:
                side = self._side(read[1], join, reader.uuid, out)
                if side is not None:
                    sided[side].add(read)

        join.left_reads, join.right_reads, join.undecided_reads = (
            frozenset(name for name, _ in sided[side]) for side in (LEFT, RIGHT, BOTH)
        )
        if not readers:
            return
        features: list[Feature] = [f for r in readers for f in r.features.get_sorted_features()]
        join.reader_names = tuple(sorted({str(f.name) for f in features}))
        join.reader_inputs = tuple(sorted({name for r in readers for name, _ in self._direct_reads(r)}))
        join.reader_paths = tuple(f.resolving_path or (str(f.name),) for f in features)
        self._refuse_reads_of_both(join, sided[LEFT], sided[RIGHT])

    def _refuse_reads_of_both(self, join: JoinStep, left: set[Read], right: set[Read]) -> None:
        keys = {a for a, b in zip(join.link.left_index.index, join.link.right_index.index) if a == b}
        for left_name, left_step in sorted(left, key=str):
            for right_name, right_step in sorted(right, key=str):
                column = max(left_name, right_name, key=len)
                if column in keys or not (covers(left_name, column) and covers(right_name, column)):
                    continue
                groups = (self.steps[s].feature_group.get_class_name() for s in (left_step, right_step))
                raise join.collision_error(min(left_name, right_name, key=len), tuple(dict.fromkeys(groups)))


def stamp_join_reads(steps: Sequence[Any], graph: Graph) -> None:
    """Stamp left, right and undecided reads on the equi and as-of joins."""
    joins = [s for s in steps if isinstance(s, JoinStep) and s.link.jointype not in (JoinType.APPEND, JoinType.UNION)]
    if not joins:
        return
    planned = _JoinReads(steps, graph, joins)
    for join in joins:
        planned.stamp(join)

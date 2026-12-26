"""After add_tfs, puts each reader on the frame that holds its parents' columns, and refuses one no frame can serve."""

from collections import defaultdict
from collections.abc import Iterable
from functools import cached_property
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.feature_group import format_feature_group_class
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.prepare.frame_map import edge_parents, parents_on_one_hop
from mloda.core.prepare.graph.graph import Graph

# Frames that hold rows made by a join.
_JOINED_FRAMES = ("hop", "joined")


class ReaderFrames:
    """The frames the feature group steps of a finished plan read from."""

    def __init__(self, plan: list[TransformFrameworkStep | JoinStep | FeatureGroupStep], graph: Graph) -> None:
        self.plan = plan
        self.graph = graph
        self.hops = {s.uuid: s for s in plan if isinstance(s, TransformFrameworkStep)}
        self.joins = [s for s in plan if isinstance(s, JoinStep)]
        self.steps = [s for s in plan if isinstance(s, FeatureGroupStep)]
        self.owner = {u: s for s in self.steps for u in s.get_uuids()}
        self.position = {s.uuid: i for i, s in enumerate(plan)}
        self.parents_of = edge_parents(graph)
        self.has_private_copy = any(h.private_copy for h in self.hops.values())
        self._hop_of: dict[UUID, UUID | None] = {}
        self._frame_of: dict[UUID, tuple[str, Any] | None] = {}

    def place(self) -> None:
        """Merge the transfers a reader gets from one framework, then seat every reader on its parents' frame."""
        for step in self.steps:
            for transfers in self._transfers_by_framework(step):
                self._merge_transfers(step, transfers)
        for step in self.steps:
            self.hop_of(step)
        if self.has_private_copy:
            self._raise_on_readers_across_frames()

    # Lookups

    @cached_property
    def _root_of(self) -> dict[UUID, FeatureGroupStep]:
        """The uuids of the steps without inputs."""
        return {
            u: s for s in self.steps for u in s.get_uuids() if not any(self.parents_of.get(m) for m in s.get_uuids())
        }

    @cached_property
    def _join_sides(self) -> set[UUID]:
        return set().union(*(j.destination_framework_uuids | j.source_framework_uuids | j.carriers for j in self.joins))

    def _inputs(self, step: FeatureGroupStep) -> set[UUID]:
        return {p for u in step.get_uuids() for p in self.parents_of.get(u, ())}

    def _ancestors(self, uuids: Iterable[UUID]) -> set[UUID]:
        return {a for u in uuids for a in self.graph.parent_to_children_mapping.get(u, ())}

    def _roots_among(self, uuids: Iterable[UUID]) -> set[FeatureGroupStep]:
        return {self._root_of[u] for u in uuids if u in self._root_of}

    def _own_framework_roots(self, step: FeatureGroupStep) -> set[FeatureGroupStep]:
        uuids = step.get_uuids()
        roots = self._roots_among(uuids | self._ancestors(uuids))
        return {r for r in roots if r.compute_framework is step.compute_framework}

    def _private_copies(self, tfs_ids: Iterable[UUID]) -> set[UUID]:
        return {u for u in tfs_ids if u in self.hops and self.hops[u].private_copy}

    def _feeding(self, copies: Iterable[UUID]) -> set[UUID]:
        """The private copies whose rows reach the given ones through joins, those included."""
        found: set[UUID] = set()
        todo = list(copies)
        while todo:
            copy_uuid = todo.pop()
            if copy_uuid in found:
                continue
            found.add(copy_uuid)
            into = {j.uuid for j in self.joins if j.destination_hop_uuid == copy_uuid}
            todo += [u for u, hop in self.hops.items() if hop.private_copy and hop.copy_readers & into]
        return found

    def _write_first(self, copies: Iterable[UUID], writer: FeatureGroupStep, written: set[UUID]) -> None:
        """Take the copies of a frame holding what `written` names only after the writer added its columns."""
        for copy_uuid in copies:
            if self.hops[copy_uuid].required_uuids & written:
                self.hops[copy_uuid].order_after_uuids |= writer.get_uuids()
                writer.need_to_upload = True

    # The private copy a step reads

    def hop_of(self, step: FeatureGroupStep) -> UUID | None:
        """The hop whose frame the step computes on, moving a hop-less reader onto its parents' one."""
        if step.uuid not in self._hop_of:
            self._hop_of[step.uuid] = None
            self._hop_of[step.uuid] = self._find_hop(step)
        return self._hop_of[step.uuid]

    def _find_hop(self, step: FeatureGroupStep) -> UUID | None:
        private = self._private_copies(step.tfs_ids)
        if step.own_frame:
            if not step.reads_join_result and (private or not step.tfs_ids):
                self._move_to_parents_copy(step)  # moves what seeds the own frame, which stays no hop
            return None
        if step.reads_join_result:
            return next(iter(private)) if len(private) == 1 else None

        own = [
            u
            for u in step.tfs_ids
            if u in self.hops
            and self.hops[u].to_framework is step.compute_framework
            and not self.hops[u].link_id
            and not self.hops[u].private_copy
        ]
        if not own and private:
            return self._move_to_parents_copy(step)
        if own or any(u in self.hops for u in step.tfs_ids):
            return own[0] if len(own) == 1 else None
        moved = self._move_to_parents_copy(step)
        if moved is not None:
            return moved

        on_hop = parents_on_one_hop(step, self._inputs(step), self.owner, self.joins, self.hop_of)
        found = {h for h in on_hop.values() if h is not None}
        if len(found) != 1:
            return None
        hop = next(iter(found))
        step.tfs_ids = {hop}
        step.features.any_uuid = hop
        return hop

    def _move_to_parents_copy(self, step: FeatureGroupStep) -> UUID | None:
        """Move the step onto the private copy a parent writes into, if all else it reads gets there in time."""
        if not self.has_private_copy:
            return None
        parents = {self.owner[p] for p in self._inputs(step) if p in self.owner} - {step}
        on = {p: self.hop_of(p) for p in sorted(parents, key=lambda s: self.position[s.uuid])}
        private = self._private_copies(h for h in on.values() if h is not None)
        if len(private) != 1 or any(p.own_frame or p.compute_framework is not step.compute_framework for p in parents):
            return None
        hop = next(iter(private))
        if any(h not in (None, hop) for h in on.values()):
            return None

        feeding = self._feeding({hop})
        into = [j for j in self.joins if j.destination_hop_uuid in feeding]
        sides = {u for j in into for u in j.destination_framework_uuids | j.source_framework_uuids}
        held = {self.owner[u] for u in sides if u in self.owner}
        late = [p for p, h in on.items() if h is None and p not in held]
        if any(p.reads_join_result or not self._roots_among(self._ancestors(p.get_uuids())) <= held for p in late):
            return None
        for parent in late:
            self.hops[hop].order_after_uuids |= parent.get_uuids()
            for join in into:
                join.required_uuids |= parent.get_uuids()

        for old in step.tfs_ids & self.hops.keys():
            self.hops[old].copy_readers -= step.get_uuids()
        self.hops[hop].copy_readers |= step.get_uuids()
        for parent in parents:
            parent.need_to_upload = True
        step.tfs_ids = {hop}
        step.features.any_uuid = hop
        return hop

    # Several transfers from one framework

    def _transfers_by_framework(self, step: FeatureGroupStep) -> list[list[TransformFrameworkStep]]:
        """The plain transfers bringing the step its inputs, where one framework sends several; in plan order."""
        by_source: dict[Any, list[TransformFrameworkStep]] = defaultdict(list)
        for uuid in sorted((step.tfs_ids | step.required_uuids) & self.hops.keys(), key=self.position.__getitem__):
            hop = self.hops[uuid]
            if (
                hop.to_framework is step.compute_framework
                and hop.from_framework is not step.compute_framework
                and not hop.link_id
                and not hop.private_copy
            ):
                by_source[hop.from_framework].append(hop)
        return [transfers for transfers in by_source.values() if len(transfers) > 1]

    def _maker(self, transfer: TransformFrameworkStep) -> FeatureGroupStep | None:
        makers = [self.owner[u] for u in transfer.required_uuids if u in self.owner]
        return min(makers, key=lambda s: self.position[s.uuid], default=None)

    def _frame(self, step: FeatureGroupStep) -> tuple[str, Any] | None:
        """The private copy, joined roots or single root whose table holds the step's columns; None when unclear."""
        if step.uuid not in self._frame_of:
            self._frame_of[step.uuid] = self._find_frame(step)
        return self._frame_of[step.uuid]

    def _find_frame(self, step: FeatureGroupStep) -> tuple[str, Any] | None:
        if step.own_frame:
            return ("own", step.uuid)
        hop = self.hop_of(step)
        if hop is not None:
            return ("hop", hop)
        if step.reads_join_result:
            return ("joined", frozenset(self.owner[u].uuid for u in step.tfs_ids if u in self.owner))
        above = {self.owner[p] for p in self._inputs(step) if p in self.owner} - {step}
        above = {p for p in above if p.compute_framework is step.compute_framework}
        if not above:
            return ("root", step.uuid)
        frames = {self._frame(p) for p in sorted(above, key=lambda s: self.position[s.uuid])}
        joined = {f for f in frames if f is not None and f[0] in _JOINED_FRAMES}
        if len(joined) == 1:
            return next(iter(joined))
        return next(iter(frames)) if len(frames) == 1 else None

    def _merge_transfers(self, step: FeatureGroupStep, transfers: list[TransformFrameworkStep]) -> None:
        """Bring the step one frame: the transfer of a joined one also carries what the other makers wrote."""
        found = {t.uuid: self._maker(t) for t in transfers}
        makers = {u: m for u, m in found.items() if m is not None and not m.own_frame}
        if len(makers) != len(found):
            return
        frames = {u: self._frame(m) for u, m in makers.items()}
        joined = {f for f in frames.values() if f is not None and f[0] in _JOINED_FRAMES}
        if not joined:
            return
        keep = next(t for t in transfers if frames[t.uuid] in joined)
        kept_frame = frames[keep.uuid]
        held = self._own_framework_roots(makers[keep.uuid])

        for transfer in transfers:
            if transfer is keep:
                continue
            maker, frame = makers[transfer.uuid], frames[transfer.uuid]
            elsewhere = frame not in joined
            if len(joined) > 1 or frame is None or (elsewhere and not self._own_framework_roots(maker) <= held):
                raise self._refusal(step, self._brought_input(step, keep), self._brought_input(step, transfer))
            keep.order_after_uuids |= maker.get_uuids()
            if elsewhere and kept_frame is not None and kept_frame[0] == "hop":
                self._write_first(self._feeding({kept_frame[1]}), maker, self._ancestors(maker.get_uuids()))
            self._replace_transfer(step, transfer, keep)

    def _replace_transfer(
        self, step: FeatureGroupStep, old: TransformFrameworkStep, new: TransformFrameworkStep
    ) -> None:
        """Point the step at the new transfer and drop the old one once no step waits for it."""
        step.tfs_ids.discard(old.uuid)
        step.required_uuids.discard(old.uuid)
        step.tfs_ids.add(new.uuid)
        if step.features.any_uuid == old.uuid:
            step.features.any_uuid = new.uuid
        if not any(old.uuid in s.required_uuids or old.uuid in getattr(s, "tfs_ids", ()) for s in self.plan):
            self.plan.remove(old)
            del self.hops[old.uuid]

    # Refusals

    def _raise_on_readers_across_frames(self) -> None:
        """Refuse a reader of a parent whose frame is another join's, and copy a shared frame only after writes."""
        for step in self.steps:
            copies = self._private_copies(self._seating(step))
            sides = self._join_sides if step.reads_join_result else set()
            for parent in sorted(self._inputs(step), key=self._name_key):
                made = self.owner.get(parent)
                if made is None or made is step or made.own_frame or parent in sides:
                    continue
                if made.compute_framework is not step.compute_framework:
                    continue
                on = self._private_copies(made.tfs_ids)
                if not on and not made.reads_join_result:
                    self._write_first(self._feeding(copies), made, self._ancestors({parent}))
                if (on and not on & copies) or (not on and made.reads_join_result and copies):
                    raise self._refusal(step, parent, self._other_input(step, parent))

    def _seating(self, step: FeatureGroupStep) -> set[UUID]:
        """The hops the step computes on; an own frame without one seeds from the frame of its inputs."""
        mine = step.tfs_ids & self.hops.keys()
        if mine or not step.own_frame:
            return mine
        parents = (self.owner[p] for p in self._inputs(step) if p in self.owner)
        seeds = set().union(*(p.tfs_ids & self.hops.keys() for p in parents))
        return seeds if len(seeds) == 1 else mine

    def _name_key(self, uuid: UUID) -> tuple[str, str]:
        node = self.graph.nodes[uuid]
        return str(node.feature.name), format_feature_group_class(node.feature_group_class)

    def _text_key(self, uuid: UUID) -> tuple[str, str, str]:
        """Orders inputs by all the refusal says about them."""
        return (*self._name_key(uuid), self._join_names(uuid))

    def _brought_input(self, step: FeatureGroupStep, transfer: TransformFrameworkStep) -> UUID:
        """The input of the step the transfer brings."""
        return min(self._inputs(step) & transfer.required_uuids or transfer.required_uuids, key=self._name_key)

    def _other_input(self, step: FeatureGroupStep, first: UUID) -> UUID:
        """An input computed on other joins than the first, preferably one of the same reader."""
        reader = self._reader(step, first)
        others = sorted(
            self._inputs(step) - {first},
            key=lambda u: (u not in self.parents_of.get(reader, ()), self._text_key(u)),
        )
        joins = self._join_names(first)
        differing = (u for u in others if self._join_names(u) != joins)
        return next(differing, others[0] if others else first)

    def _reader(self, step: FeatureGroupStep, *inputs: UUID) -> UUID:
        """The member of the step reading the most of the inputs."""
        return min(
            step.get_uuids(),
            key=lambda u: (-len(self.parents_of.get(u, set()) & set(inputs)), self._name_key(u)),
        )

    def _join_names(self, uuid: UUID) -> str:
        """The joins behind the frame that holds the feature."""
        found: set[str] = set()
        seen: set[UUID] = set()
        todo = [self.owner[uuid]] if uuid in self.owner else []
        while todo:
            step = todo.pop()
            if step.uuid in seen:
                continue
            seen.add(step.uuid)
            copies = self._private_copies(step.tfs_ids)
            if copies:
                feeding = self._feeding(copies)
                joins = [j for j in self.joins if j.destination_hop_uuid in feeding]
            elif step.reads_join_result:
                joins = [j for j in self.joins if j.consumers & step.get_uuids()]
            else:
                joins = []
                todo += [self.owner[p] for p in self._inputs(step) if p in self.owner]
            found |= {
                f"{format_feature_group_class(j.link.left_feature_group)} - "
                f"{format_feature_group_class(j.link.right_feature_group)}"
                for j in joins
            }
        return ", ".join(sorted(found)) or "none"

    def _refusal(self, step: FeatureGroupStep, x: UUID, y: UUID) -> ValueError:
        x, y = sorted((x, y), key=self._text_key)
        (reader, group), (x_name, x_group), (y_name, y_group) = (
            self._name_key(u) for u in (self._reader(step, x, y), x, y)
        )
        return ValueError(
            f"'{reader}' of '{group}' reads '{x_name}' of '{x_group}' and '{y_name}' of '{y_group}', "
            f"which are computed on different joins.\n"
            f"Joins of '{x_name}': {self._join_names(x)}\n"
            f"Joins of '{y_name}': {self._join_names(y)}\n"
            f"Resolution: declare the same inputs on both features, so they share one call."
        )

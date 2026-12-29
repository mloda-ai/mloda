from copy import deepcopy
from typing import Any
from collections import defaultdict
from uuid import UUID
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.prepare.resolve_links import LinkFrameworkTrekker, LinkTrekker
from mloda.core.abstract_plugins.components.link import JoinType, Link


class ResolveComputeFrameworks:
    def __init__(self) -> None:
        self.to_invert_trekker_collection: list[LinkFrameworkTrekker] = []
        self.declared_frameworks: dict[UUID, frozenset[type[ComputeFramework]]] = {}

    def get_declared_frameworks(self) -> dict[UUID, frozenset[type[ComputeFramework]]]:
        return self.declared_frameworks

    def links(self, planned_queue: Any, link_trekker: LinkTrekker) -> Any:
        groups = [p for p in planned_queue if isinstance(p, tuple) and not isinstance(p[0], Link)]

        for p in groups:
            for f in p[1]:
                self.declared_frameworks[f.uuid] = frozenset(f.compute_frameworks or ())

        trekker_members: dict[LinkFrameworkTrekker, list[Any]] = defaultdict(list)
        for p in groups:
            for f in p[1]:
                for trekker in self.access_link_by_child_uuid(f.uuid, link_trekker):
                    trekker_members[trekker].append(f)

        # Snapshot before resolving: invert_link mutates data_ordered while the loop runs.
        trekked_uuids = {trekker: set(uuids) for trekker, uuids in link_trekker.data_ordered.items()}

        for trekker, members in trekker_members.items():
            if trekker not in trekked_uuids:
                raise ValueError(f"Trekker bookkeeping is inconsistent: no uuids recorded for link {trekker[0]}.")
            resolved_cfw = self.resolve_trekker(trekker, members)
            for member in members:
                if resolved_cfw is not None and member.get_compute_framework() is not resolved_cfw:
                    raise ValueError(
                        f"Feature {member.name} runs on {member.get_compute_framework().get_class_name()}, "
                        f"but its link {trekker[0]} resolves to {resolved_cfw.get_class_name()}."
                    )
            # Invert every uuid of the trekker at once, so a link keeps a single orientation across all groups.
            self.trekker_right_left_adjuster(link_trekker, trekked_uuids[trekker])

        new_planned_queue = list(planned_queue)

        link_trekker.order_links_by_frameworks()

        new_planned_queue = self.order_queue_by_trekker_order(new_planned_queue, link_trekker)
        return new_planned_queue

    def order_queue_by_trekker_order(self, planned_queue: Any, link_trekker: LinkTrekker) -> Any:
        orders = link_trekker.order

        new_planned_queue = []
        link_already_added: set[UUID] = set()
        deferred: dict[UUID, list[Any]] = defaultdict(list)
        waiting_on: dict[UUID, set[UUID]] = defaultdict(set)

        def unmet_dependencies(link_uuid: UUID) -> set[UUID]:
            return {
                dep
                for dep, after in orders.items()
                if link_uuid in after and dep != link_uuid and dep not in link_already_added
            }

        def release_ready(placed_uuid: UUID) -> None:
            pending = [placed_uuid]
            while pending:
                current = pending.pop(0)
                for dep_uuid in sorted(waiting_on.pop(current, ()), key=str):
                    if dep_uuid in link_already_added or dep_uuid not in deferred:
                        continue
                    remaining_deps = unmet_dependencies(dep_uuid)
                    if remaining_deps:
                        for req in remaining_deps:
                            waiting_on[req].add(dep_uuid)
                        continue
                    new_planned_queue.extend(deferred.pop(dep_uuid))
                    link_already_added.add(dep_uuid)
                    pending.append(dep_uuid)

        for p in planned_queue:
            if isinstance(p, tuple) and isinstance(p[0], Link):
                uuid = p[0].uuid
                remaining_deps = unmet_dependencies(uuid)
                if remaining_deps:
                    deferred[uuid].append(p)
                    for req in remaining_deps:
                        waiting_on[req].add(uuid)
                    continue
                link_already_added.add(uuid)
                new_planned_queue.append(p)
                release_ready(uuid)
                continue
            new_planned_queue.append(p)

        if deferred:
            self._raise_on_unplaced_links(deferred, orders, link_already_added)

        return new_planned_queue

    @staticmethod
    def _find_link_cycle(waits_for: dict[UUID, set[UUID]]) -> list[UUID] | None:
        """Return one cycle of link UUIDs from waits_for, or None when acyclic."""
        state: dict[UUID, int] = {}
        stack: list[UUID] = []
        index_in_stack: dict[UUID, int] = {}
        for start in sorted(waits_for, key=str):
            if state.get(start, 0) != 0:
                continue
            dfs: list[tuple[UUID, list[UUID]]] = [(start, sorted(waits_for.get(start, ()), key=str))]
            state[start] = 1
            index_in_stack[start] = len(stack)
            stack.append(start)
            while dfs:
                node, neighbors = dfs[-1]
                if not neighbors:
                    dfs.pop()
                    stack.pop()
                    index_in_stack.pop(node, None)
                    state[node] = 2
                    continue
                nxt = neighbors.pop(0)
                if nxt not in waits_for:
                    continue
                nxt_state = state.get(nxt, 0)
                if nxt_state == 1:
                    return stack[index_in_stack[nxt] :]
                if nxt_state == 0:
                    state[nxt] = 1
                    index_in_stack[nxt] = len(stack)
                    stack.append(nxt)
                    dfs.append((nxt, sorted(waits_for.get(nxt, ()), key=str)))
        return None

    @staticmethod
    def _raise_on_unplaced_links(
        deferred: dict[UUID, list[Any]],
        orders: dict[UUID, set[UUID]],
        placed: set[UUID],
    ) -> None:
        links_by_uuid = {uid: entries[0][0] for uid, entries in deferred.items()}
        waits_for = {
            uid: {dep for dep, after in orders.items() if uid in after and dep != uid and dep not in placed}
            for uid in deferred
        }
        cycle = ResolveComputeFrameworks._find_link_cycle(waits_for)
        if cycle is not None:
            names = [str(links_by_uuid[uid]) for uid in cycle]
            chain_text = " -> ".join([*names, names[0]])
            raise ValueError(f"Links form a circular ordering dependency and cannot be planned: {chain_text}.")
        details = sorted(
            f"{links_by_uuid[uid]} waits for {', '.join(sorted(str(links_by_uuid.get(dep, dep)) for dep in deps))}"
            for uid, deps in waits_for.items()
        )
        raise ValueError(
            "Links could not be placed in the execution plan because their ordering dependencies were not met: "
            + "; ".join(details)
            + "."
        )

    @classmethod
    def access_link_by_child_uuid(cls, child_uuid: UUID, link_trekker: LinkTrekker) -> list[LinkFrameworkTrekker]:
        link_framework_trekker = []
        for trekker, uuids in link_trekker.data_ordered.items():
            if child_uuid in uuids:
                link_framework_trekker.append(trekker)
        return link_framework_trekker

    def trekker_right_left_adjuster(self, link_trekker: LinkTrekker, feature_uuids: set[UUID]) -> None:
        if not self.to_invert_trekker_collection:
            return

        for link, left_cfw, right_cfw in self.to_invert_trekker_collection:
            for trekker, uuids in deepcopy(link_trekker.data_ordered).items():
                if trekker == (link, left_cfw, right_cfw):
                    for uuid in deepcopy(uuids):
                        if uuid in feature_uuids:
                            link_trekker.invert_link(link, left_cfw, right_cfw, uuid)

        self.to_invert_trekker_collection = []

    def resolve_trekker(self, trekker: LinkFrameworkTrekker, members: list[Any]) -> type[ComputeFramework] | None:
        """The framework the link joins in, or None when its members run on neither side (a chained hop)."""
        link, left_cfw, right_cfw = trekker
        running = {m.get_compute_framework() for m in members}

        if left_cfw is not right_cfw and {left_cfw, right_cfw} <= running:
            names = sorted(str(m.name) for m in members)
            raise ValueError(
                f"No compute framework agreement for {names}: they run on both sides of link {link}, "
                f"{left_cfw.get_class_name()} and {right_cfw.get_class_name()}. "
                "Request them separately or restrict their compute frameworks to one side of the link."
            )

        if link.jointype == JoinType.RIGHT:
            if running == {right_cfw}:
                return right_cfw
            return left_cfw if running == {left_cfw} else None

        if link.jointype in (JoinType.APPEND, JoinType.UNION):
            return left_cfw if running == {left_cfw} else None

        if running == {left_cfw}:
            return left_cfw
        if running == {right_cfw}:
            self.to_invert_trekker_collection.append(trekker)
            return right_cfw
        return None

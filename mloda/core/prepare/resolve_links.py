import logging
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.prepare.graph.graph import Graph
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import JoinType, Link
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass
from mloda.core.prepare.stable_text import stable_text
from mloda.core.prepare.validators.resolve_link_validator import ResolveLinkValidator


logger = logging.getLogger(__name__)

LinkFrameworkTrekker = tuple[Link, type[ComputeFramework], type[ComputeFramework]]


def inheritance_distance(child: type, parent: type) -> int:
    """Steps from child to parent in the MRO, or 9999 if parent is not in child's hierarchy."""
    mro: tuple[type, ...] = getattr(child, "__mro__", ())
    return mro.index(parent) if parent in mro else 9999


def trekker_content_key(trekker: LinkFrameworkTrekker) -> tuple[str, ...]:
    """Sort key built from what a link declares, so it is equal across interpreters."""
    link, left_framework, right_framework = trekker
    stack = link.jointype in (JoinType.APPEND, JoinType.UNION)  # runs before a keyed join of the same reader
    return (
        "0" if stack else "1",
        link.jointype.value,
        f"{link.left_feature_group.__module__}:{link.left_feature_group.__qualname__}",
        f"{link.right_feature_group.__module__}:{link.right_feature_group.__qualname__}",
        stable_text(link.left_index.index),
        stable_text(link.right_index.index),
        stable_text(link.asof_config),
        stable_text(link.left_discriminator),
        stable_text(link.right_discriminator),
        left_framework.get_class_name(),
        right_framework.get_class_name(),
    )


class LinkTrekker:
    """This class is used to keep track of Links and which children depend on this link."""

    def __init__(self) -> None:
        self.data: dict[LinkFrameworkTrekker, set[UUID]] = defaultdict(set)
        self.data_ordered: OrderedDict[LinkFrameworkTrekker, set[UUID]] = OrderedDict()

        self.order: OrderedDict[UUID, set[UUID]] = OrderedDict()

        self.ancestors_of: dict[UUID, set[UUID]] = {}

    def _feeds(self, uuids: set[UUID], other_uuids: set[UUID]) -> bool:
        """Whether a consumer in `uuids` is an ancestor of one in `other_uuids`, so the other link reads its result."""
        return any(uuids & self.ancestors_of.get(other, set()) for other in other_uuids)

    def update(self, key: LinkFrameworkTrekker, value: UUID) -> None:
        self.data[key].add(value)

    def _sorted_data(self) -> list[tuple[LinkFrameworkTrekker, set[UUID]]]:
        return sorted(self.data.items(), key=lambda item: trekker_content_key(item[0]))

    def invert_link(
        self, link: Link, left_cfw: type[ComputeFramework], right_cfw: type[ComputeFramework], uuid: UUID
    ) -> None:
        """
        The purpose of this function is to invert left and right of an index during a run.
        """

        # if data is not there, we plug it behind the existing link
        if (link, right_cfw, left_cfw) not in self.data_ordered:
            position = self.get_position(link, left_cfw, right_cfw)
            self.insert_at_position(key=(link, right_cfw, left_cfw), value={uuid}, position=position + 1)
        else:
            self.data_ordered[(link, right_cfw, left_cfw)].add(uuid)

        # adjust self.data
        self.data[(link, right_cfw, left_cfw)].add(uuid)

        # drop the old link. however, as they are one object, we only need to drop it in one of data or data_ordered
        self.data[(link, left_cfw, right_cfw)].remove(uuid)
        if len(self.data[(link, left_cfw, right_cfw)]) == 0:
            del self.data[(link, left_cfw, right_cfw)]
            del self.data_ordered[(link, left_cfw, right_cfw)]

    def get_position(self, link: Link, left_cfw: type[ComputeFramework], right_cfw: type[ComputeFramework]) -> int:
        for i, (k, _) in enumerate(self.data_ordered.items()):
            if k == (link, left_cfw, right_cfw):
                return i

        raise ValueError("Link not found in data ordered!")

    def insert_at_position(self, key: LinkFrameworkTrekker, value: set[UUID], position: int) -> None:
        items = list(self.data_ordered.items())
        items.insert(position, (key, value))
        self.data_ordered = OrderedDict(items)

    def get_ordered_data(self) -> OrderedDict[LinkFrameworkTrekker, set[UUID]]:
        """
        We ensure that the data is ordered by the order of the links.
        If we would have:

        links = {Link("inner", left, right_1), Link("inner", right_1, right_2)}

        This would result in the following order in creating the queue:
             1.   (Link("inner", right_1, right_2): {uuid2}
             2.   (Link("inner", left, right_1), left, right_1): {uuid1},
        """

        self.order_links_by_frameworks()
        self.order_ordered_ids_by_relation()
        self.create_data_ordered()
        return self.data_ordered

    def drop_dependency_in_case_of_circular_dependencies(self) -> None:
        def adjust_order(data: dict[LinkFrameworkTrekker, set[UUID]], k_out: UUID, k_int: UUID) -> None:
            found_out = None
            found_in = None

            for link_fw, dependant_features in data.items():
                if link_fw[0].uuid == k_out:
                    found_out = (k_out, dependant_features)

                if link_fw[0].uuid == k_int:
                    found_in = (k_in, dependant_features)

            if found_out is None or found_in is None:
                raise ValueError("Link not found in data!")

            if len(found_out[1]) >= len(found_in[1]):
                k_to_drop = found_out[0]
                k_not_to_drop = found_in[0]
            else:
                k_to_drop = found_in[0]
                k_not_to_drop = found_out[0]

            for k_order, v_order in self.order.items():
                if k_not_to_drop != k_order:
                    continue

                if k_to_drop in v_order:
                    v_order.remove(k_to_drop)
                    break

        for k_out, v_out in self.order.items():
            for k_in, v_in in self.order.items():
                if k_out == k_in:
                    continue

                if k_out in v_in:
                    if k_in in v_out:
                        adjust_order(self.data, k_out, k_in)

    def order_ordered_ids_by_relation(self) -> None:
        """Stable topological sort (Kahn's algorithm), one id at a time: self.order[k] = {v, ...} means k must
        precede each v; among all currently-ready ids, the one earliest in the original insertion order is always
        placed next, a self-edge is a no-op, and any leftover cycle falls back to the original insertion order."""

        ids: list[UUID] = list(self.order.keys())
        id_set: set[UUID] = set(ids)

        edges: dict[UUID, set[UUID]] = {
            node: {v for v in self.order[node] if v in id_set and v != node} for node in ids
        }

        in_degree: dict[UUID, int] = dict.fromkeys(ids, 0)
        for node in ids:
            for v in edges[node]:
                in_degree[v] += 1

        placed: set[UUID] = set()
        result: list[UUID] = []

        while len(placed) < len(ids):
            for node in ids:
                if node in placed or in_degree[node] > 0:
                    continue
                result.append(node)
                placed.add(node)
                for v in edges[node]:
                    in_degree[v] -= 1
                break
            else:
                result.extend(node for node in ids if node not in placed)
                break

        self.order = OrderedDict((node, self.order[node]) for node in result)

    def order_links_by_frameworks(self) -> None:
        # A call after an inversion must not keep edges of the old orientation.
        self.order = OrderedDict()
        sorted_data = self._sorted_data()
        for trekker, uuids in sorted_data:
            link = trekker[0]
            left_framework = trekker[1]
            right_framework = trekker[2]

            for other_trekker, other_uuids in sorted_data:
                other_link = other_trekker[0]
                other_left_framework = other_trekker[1]
                _ = other_trekker[2]

                if link.uuid == other_link.uuid:
                    continue

                # A link whose consumers the other link reads goes first: the other join would wait on itself.
                if self._feeds(uuids, other_uuids):
                    self.order.setdefault(link.uuid, set()).add(other_link.uuid)
                    continue

                if right_framework == other_left_framework == left_framework:
                    continue

                if right_framework == other_left_framework:
                    if other_link.uuid not in self.order:
                        self.order[other_link.uuid] = {link.uuid}
                    else:
                        self.order[other_link.uuid].add(link.uuid)

        self.drop_dependency_in_case_of_circular_dependencies()

    def create_data_ordered(self) -> None:
        # fill ordered dict by priority

        for o_id in self.order:
            for k, v in self._sorted_data():
                if k[0].uuid == o_id:
                    self.data_ordered[k] = v

        # fill rest independent of order
        for k, v in self._sorted_data():
            if k not in self.data_ordered:
                self.data_ordered[k] = v

        ResolveLinkValidator.validate_data_consistency(self.data, self.data_ordered)


@dataclass(frozen=True)
class ReaderJoins:
    """The links and indexes one consumer wrote on its own inputs."""

    links: list[Link] = field(default_factory=list)
    indexes: dict[UUID, Index] = field(default_factory=dict)


class ResolveLinks:
    def __init__(
        self,
        graph: Graph,
        links: set[Link] | None = None,
        reader_joins: Mapping[UUID, ReaderJoins] | None = None,
    ) -> None:
        self.graph = graph
        self.reader_joins = reader_joins or {}
        self.links = links
        self.link_trekker = LinkTrekker()
        self.occurrences: list[tuple[Link, UUID, UUID, UUID]] = []

    def add_links_to_queue(self) -> list[UUID | LinkFrameworkTrekker]:
        queue = self.graph.queue

        queue_with_link: list[UUID | LinkFrameworkTrekker] = []
        already_joined: set[LinkFrameworkTrekker] = set()

        ordered = self.link_trekker.get_ordered_data()

        for uuid in queue:
            for link, link_uuids in ordered.items():
                if link in already_joined:
                    continue

                # Schedule before the first consumer or descendant of one, so a hop binding is not overwritten later.
                if uuid in link_uuids or self.graph.parent_to_children_mapping.get(uuid, set()) & set(link_uuids):
                    queue_with_link.append(link)
                    already_joined.add(link)

            queue_with_link.append(uuid)

        return queue_with_link

    def match_links(self) -> None:
        self.graph.set_direct_parents_for_each_child()
        self.graph.set_all_parents_for_each_child()
        self.graph.set_root_parents_by_direct_()
        self.link_trekker.ancestors_of = self.graph.parent_to_children_mapping

        self.go_through_each_child_and_its_parents_and_look_for_links()

    def resolve_links(self) -> None:
        """Build trekker keys from the chosen frameworks of each recorded occurrence."""
        nodes = self.graph.get_nodes()
        for link, left_uuid, right_uuid, child in self.occurrences:
            key = self.create_link_trekker_key(
                link,
                nodes[left_uuid].feature.get_compute_framework(),
                nodes[right_uuid].feature.get_compute_framework(),
            )
            self.set_link_trekker(key, child)
        ResolveLinkValidator.validate_no_conflicting_join_types(self.link_trekker.data)

    def get_link_trekker(self) -> LinkTrekker:
        return self.link_trekker

    def _side_nodes(
        self, nodes_by_class: dict[type, list[UUID]], feature_group: type, discriminator: dict[str, Any] | None
    ) -> set[UUID]:
        nodes = self.graph.get_nodes()
        return {
            uuid
            for uuid in nodes_by_class.get(feature_group, [])
            if discriminator is None or Link.matches_discriminator(discriminator, nodes[uuid].feature.options)
        }

    def warn_on_unjoined_links(self) -> None:
        """Warn once per declared link whose two sides are both planned but never joined."""
        if not self.links:
            return

        nodes = self.graph.get_nodes()
        nodes_by_class: dict[type, list[UUID]] = defaultdict(list)
        for uuid, node in nodes.items():
            for cls in node.feature_group_class.__mro__:
                nodes_by_class[cls].append(uuid)

        messages: set[str] = set()
        for link in self.links:
            discriminated = link.left_discriminator is not None or link.right_discriminator is not None
            if link.left_feature_group is link.right_feature_group and not discriminated:
                continue

            lefts = self._side_nodes(nodes_by_class, link.left_feature_group, link.left_discriminator)
            rights = self._side_nodes(nodes_by_class, link.right_feature_group, link.right_discriminator)
            if not lefts or not rights:
                continue
            # Same-class nodes only pair up when discriminators separate them.
            identities: set[Any]
            if discriminated:
                identities = lefts | rights
            else:
                identities = {nodes[uuid].feature_group_class for uuid in lefts | rights}
            if len(identities) < 2:
                continue

            def separates(left: UUID, right: UUID) -> bool:
                return left != right and (
                    discriminated or nodes[left].feature_group_class is not nodes[right].feature_group_class
                )

            if any(
                (left in lefts and right in rights and separates(left, right))
                or (right in lefts and left in rights and separates(right, left))
                for _, left, right, _ in self.occurrences
            ):
                continue

            left_name = link.left_feature_group.__name__
            right_name = link.right_feature_group.__name__
            messages.add(
                f"Link between {left_name} and {right_name} planned no join: no requested feature reads both "
                f"sides. A join needs a feature group whose input_features() read both {left_name} and "
                f"{right_name}; otherwise their features come back as separate frames."
            )

        for message in sorted(messages):
            logger.warning(message)

    def go_through_each_child_and_its_parents_and_look_for_links(self) -> None:
        if not self.links:
            return

        nodes = self.graph.get_nodes()
        key_columns = {c for link in self.links for index in (link.left_index, link.right_index) for c in index.index}
        for child, parents in self.graph.parent_to_children_mapping.items():
            pairs = self._link_candidate_pairs(child, parents)
            if not pairs:
                continue

            joins = self.reader_joins.get(child, ReaderJoins())
            inherited = [link for p in parents for link in self.reader_joins.get(p, ReaderJoins()).links]
            tiers = [set(joins.links), set(inherited), self.links]
            chosen = {p: self._chosen_index(child, p, parents) for p in parents}
            key_inputs = {p for p in parents if str(nodes[p].feature.name) in key_columns}
            for parent_in, parent_out in pairs:
                left, right = nodes[parent_in], nodes[parent_out]

                def fits(link: Link, a: UUID = parent_in, b: UUID = parent_out) -> bool:
                    return self._fits(link, a, b, key_inputs)

                # The first tier with a link that fits the pair in either direction decides it.
                claiming = (tier for tier in tiers if any(fits(x) or fits(x, parent_out, parent_in) for x in tier))
                matched_links = self._find_matching_links(
                    left.feature_group_class,
                    right.feature_group_class,
                    links=next(claiming, self.links),
                    left_index=chosen[parent_in],
                    right_index=chosen[parent_out],
                    fits=fits,
                    reader=nodes[child].feature_group_class.__name__,
                )

                for matched_link in matched_links:
                    self.occurrences.append((matched_link, parent_in, parent_out, child))

    def _chosen_index(self, reader: UUID, uuid: UUID, inputs: set[UUID]) -> Index | None:
        """The one index= written on an input, else on its group's other inputs, by the reader or one it builds on."""
        nodes = self.graph.get_nodes()
        group = nodes[uuid].feature_group_class
        for readers in ({reader}, inputs):
            written = [
                (u, i) for r in readers if r in self.reader_joins for u, i in self.reader_joins[r].indexes.items()
            ]
            for members in ({uuid}, {u for u in inputs if nodes[u].feature_group_class is group}):
                found = {index.index: index for u, index in written if u in members}
                if found:
                    return next(iter(found.values())) if len(found) == 1 else None
        return None

    def _fits(self, link: Link, left: UUID, right: UUID, inputs: set[UUID]) -> bool:
        """Whether the link can join the pair: no discriminator excludes a side, and no key names another member of it."""
        nodes = self.graph.get_nodes()
        left_fg, right_fg = nodes[left].feature_group_class, nodes[right].feature_group_class
        if not link.matches(left_fg, right_fg) or not self._select_most_specific_links([link], left_fg, right_fg):
            return False
        for uuid, group, index, discriminator in (
            (left, link.left_feature_group, link.left_index, link.left_discriminator),
            (right, link.right_feature_group, link.right_index, link.right_discriminator),
        ):
            node = nodes[uuid]
            if discriminator is not None and not Link.matches_discriminator(discriminator, node.feature.options):
                return False
            for other in (nodes[u] for u in inputs):
                if (
                    is_nominal_subclass(other.feature_group_class, group)
                    and (
                        other.feature_group_class is not node.feature_group_class
                        or other.feature.options != node.feature.options
                    )
                    and other.feature.name in index.index
                    and node.feature.name not in index.index  # a key both request singles out neither
                ):
                    return False
        return True

    def _link_candidate_pairs(self, child: UUID, parents: set[UUID]) -> list[tuple[UUID, UUID]]:
        """Ordered parent pairs that may carry a link: direct parent pairs plus pairs sharing no closure."""
        # Edge parents, not the reduced ancestor set: reads_both must see a parent also reachable through another.
        direct_parents = self.graph.parents_by_direct_.get(child, set())
        # Ancestors are the union of the direct parents' closures, so a single closure holds every pair.
        if len(direct_parents) < 2:
            return []

        # Every ancestor is a direct parent: all distinct pairs survive, skip the mask grouping.
        if len(parents) == len(direct_parents):
            ordered = sorted(parents, key=self._parent_sort_key)
            return [(a, b) for a in ordered for b in ordered if a != b]

        masks: dict[UUID, int] = {}
        for i, d in enumerate(direct_parents):
            for p in {d} | self.graph.parent_to_children_mapping.get(d, set()):
                masks[p] = masks.get(p, 0) | (1 << i)

        groups: dict[int, list[UUID]] = {}
        for node_id, mask in masks.items():
            groups.setdefault(mask, []).append(node_id)

        pair_set: set[tuple[UUID, UUID]] = {(a, b) for a in direct_parents for b in direct_parents if a != b}
        for m1, g1 in groups.items():
            for m2, g2 in groups.items():
                if m1 & m2 == 0:
                    pair_set.update((x, y) for x in g1 for y in g2)

        members = {n for pair in pair_set for n in pair}
        # Walk parents, not members: the stable sort then breaks key ties as the old sort over parents did.
        involved = [p for p in parents if p in members]
        rank = {p: i for i, p in enumerate(sorted(involved, key=self._parent_sort_key))}
        return sorted(pair_set, key=lambda pair: (rank[pair[0]], rank[pair[1]]))

    def _parent_sort_key(self, parent: UUID) -> tuple[str, str, str]:
        node = self.graph.get_nodes()[parent]
        fg = node.feature_group_class
        return (f"{fg.__module__}:{fg.__qualname__}", str(node.feature.name), stable_text(node.feature.options))

    def _find_matching_links(
        self,
        left_fg: type,
        right_fg: type,
        links: Collection[Link] | None = None,
        left_index: Index | None = None,
        right_index: Index | None = None,
        fits: Callable[[Link], bool] = lambda link: True,
        reader: str = "the feature group that reads both",
    ) -> list[Link]:
        """Exact matches, else the closest polymorphic ones; several that fit one pair of groups are refused."""
        links = self.links if links is None else links
        if not links:
            return []
        matches = [link for link in links if link.matches_exact(left_fg, right_fg)]
        if not matches:
            polymorphic = [link for link in links if link.matches_polymorphic(left_fg, right_fg)]
            matches = self._select_most_specific_links(polymorphic, left_fg, right_fg)
        if right_index is not None:
            matches = [link for link in matches if link.right_index == right_index] or matches
        if left_index is not None:
            matches = [link for link in matches if link.left_index == left_index] or matches

        # Fitting only settles rivals: a pair that no link fits keeps what matched.
        rivals = [link for link in matches if fits(link)]
        if left_fg is right_fg:  # stacks and self-joins may chain several links over one class
            rivals = [link for link in rivals if link.jointype == JoinType.ASOF]
        else:
            matches = rivals or matches
        if len(rivals) > 1:
            names = "; ".join(
                sorted(f"{x.jointype.value} on {x.left_index.index} = {x.right_index.index}" for x in rivals)
            )
            raise ValueError(
                f"Ambiguous links for ({left_fg.__name__}, {right_fg.__name__}): {names}. Declare the intended one on "
                f"one input of {reader}: Feature(..., link=<the Link>)."
            )
        return matches

    def _inheritance_distance(self, child: type, parent: type) -> int:
        return inheritance_distance(child, parent)

    def _select_most_specific_links(self, links: list[Link], left_fg: type, right_fg: type) -> list[Link]:
        """Select links that are most specific (closest in inheritance hierarchy).

        For self-joins, requires balanced inheritance distance to prevent sibling mismatches.
        For non-self-joins with unrelated classes, accepts asymmetric polymorphic+exact matches.
        """
        if not links:
            return []

        link_distances: list[tuple[Link, int]] = []
        for link in links:
            left_dist = self._inheritance_distance(left_fg, link.left_feature_group)
            right_dist = self._inheritance_distance(right_fg, link.right_feature_group)

            link_is_self_join = link.left_feature_group == link.right_feature_group

            if link_is_self_join:
                # For self-joins: require same concrete class and balanced inheritance
                if left_fg == right_fg and left_dist == right_dist:
                    link_distances.append((link, left_dist))
            elif left_dist == right_dist:
                # Balanced match (both exact or both polymorphic at same level)
                link_distances.append((link, left_dist))
            else:
                # Check if asymmetric match is allowed
                # Only allow when one side is exact (distance 0) AND
                # the Link's classes are not related by inheritance
                # (to prevent sibling class mismatches)
                link_classes_related = is_nominal_subclass(
                    link.left_feature_group, link.right_feature_group
                ) or is_nominal_subclass(link.right_feature_group, link.left_feature_group)
                if not link_classes_related and (left_dist == 0 or right_dist == 0):
                    max_dist = max(left_dist, right_dist)
                    link_distances.append((link, max_dist))

        if not link_distances:
            return []

        # Find minimum distance
        min_dist = min(dist for _, dist in link_distances)

        # Return all links with minimum distance
        return [link for link, dist in link_distances if dist == min_dist]

    def set_link_trekker(self, link_trekker_key: LinkFrameworkTrekker, uuid: UUID) -> None:
        self.link_trekker.update(link_trekker_key, uuid)

    @staticmethod
    def create_link_trekker_key(
        link: Link, left_framework: type[ComputeFramework], right_framework: type[ComputeFramework]
    ) -> LinkFrameworkTrekker:
        return (link, left_framework, right_framework)

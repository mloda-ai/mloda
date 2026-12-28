from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from uuid import UUID
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.implementation import Implementation
from mloda.core.prepare.choose_compute_frameworks import ChooseComputeFrameworks
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.resolve_compute_frameworks import ResolveComputeFrameworks
from mloda.core.prepare.resolve_links import LinkFrameworkTrekker, ReaderJoins, ResolveLinks
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.link import Link


LinkFeatureQueue = list[LinkFrameworkTrekker | tuple[Feature, type[FeatureGroup]]]

PlannedQueue = list[LinkFrameworkTrekker | tuple[type[FeatureGroup], set[Feature]]]


class ResolveGraph:
    def __init__(
        self,
        graph: Graph,
        links: set[Link] | None = None,
        filter_ties: list[tuple[UUID, UUID]] | None = None,
        positions: Mapping[type[ComputeFramework], int] | None = None,
        output_framework: type[ComputeFramework] | None = None,
        connection_dropped: Mapping[UUID, frozenset[type[ComputeFramework]]] | None = None,
        pin_frameworks: Mapping[UUID, frozenset[type[ComputeFramework]]] | None = None,
        pinned: set[UUID] | None = None,
        implementations: Iterable[type[Implementation[Any]]] | None = None,
        handle_of: Callable[[type[ComputeFramework], Any], tuple[str | None, bool]] | None = None,
        connection_reasons: Mapping[UUID, Mapping[type[ComputeFramework], str]] | None = None,
        reader_joins: Mapping[UUID, ReaderJoins] | None = None,
    ):
        self.implementations = implementations
        self.pin_frameworks = pin_frameworks or {}
        self.pinned = pinned or set()
        self.output_framework = output_framework
        self.connection_dropped = connection_dropped or {}
        self.handle_of = handle_of
        self.connection_reasons = connection_reasons or {}
        self.graph = graph
        self.filter_ties = filter_ties or []
        self.positions: Mapping[type[ComputeFramework], int] = positions or {}
        self.nodes_per_feature_group: dict[type[FeatureGroup], set[Feature]] = {}
        self.resolver_compute_framework = ResolveComputeFrameworks()
        self.resolver_links = ResolveLinks(self.graph, links, reader_joins)

    def create_initial_queue(self) -> None:
        self.graph.iterate_nodes_and_edges()

    def set_nodes_per_feature_group(self) -> None:
        self.nodes_per_feature_group = self.get_nodes_with_same_feature_group_class()

    def resolve_links(self) -> PlannedQueue:
        # we create feature link relation
        self.resolver_links.match_links()
        ChooseComputeFrameworks(
            self.graph,
            self.nodes_per_feature_group,
            self.resolver_links.occurrences,
            self.filter_ties,
            self.positions,
            output_framework=self.output_framework,
            dropped=self.connection_dropped,
            pin_frameworks=self.pin_frameworks,
            pinned=self.pinned,
            implementations=self.implementations,
            handle_of=self.handle_of,
            dropped_reasons=self.connection_reasons,
        ).choose()
        self.resolver_links.resolve_links()
        # we put link into queue depending on feature link relation
        self.links_with_queue = self.resolver_links.add_links_to_queue()

        # we convert uuids of graph to features
        queue_feature_links = self.convert_links_with_queue_to_features(self.links_with_queue)
        # we group features according to feature groups together
        return self.combine_features_of_feature_group(queue_feature_links)

    def combine_features_of_feature_group(self, queue: LinkFeatureQueue) -> PlannedQueue:
        visited_features: set[UUID] = set()
        planned_queue: PlannedQueue = []

        for item in queue:
            if isinstance(item[0], Link):
                planned_queue.append(item)
                continue

            if len(item) == 2:
                feature, feature_group = item
                if feature.uuid in visited_features:
                    continue

                features = self.nodes_per_feature_group[feature_group]

                planned_queue.append((feature_group, self.nodes_per_feature_group[feature_group]))
                visited_features.update([e.uuid for e in features])

        return planned_queue

    def convert_links_with_queue_to_features(
        self, links_with_queue: list[UUID | LinkFrameworkTrekker]
    ) -> LinkFeatureQueue:
        feature_link_queue: LinkFeatureQueue = []

        for link_or_uuid in links_with_queue:
            if isinstance(link_or_uuid, UUID):
                node = self.graph.get_nodes()[link_or_uuid]
                feature_link_queue.append((node.feature, node.feature_group_class))
            else:
                feature_link_queue.append(link_or_uuid)

        return feature_link_queue

    def get_nodes_with_same_feature_group_class(self) -> dict[type[FeatureGroup], set[Feature]]:
        collection: dict[type[FeatureGroup], set[Feature]] = defaultdict(set)

        for node in self.graph.queue:
            node_properties = self.graph.get_nodes()[node]
            collection[node_properties.feature_group_class].add(node_properties.feature)

        return collection

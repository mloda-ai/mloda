from uuid import UUID
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.graph.properties import NodeProperties
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.feature import Feature


class BuildGraph:
    def __init__(
        self,
        feature_link_parents: dict[UUID, set[UUID]],
        feature_group_collection: dict[type[FeatureGroup], set[Feature]],
    ) -> None:
        self._graph = Graph()
        self.feature_link_parents = feature_link_parents
        self.property_mapping = self._create_property_mapping(feature_group_collection)

    @property
    def graph(self) -> Graph:
        return self._graph

    def build_graph_from_feature_links(self) -> None:
        for child, parents in self.feature_link_parents.items():
            self.graph.add_node(child, self.property_mapping[child])

            for parent in parents:
                self.graph.add_node(parent, self.property_mapping[parent])
                self.graph.add_edge(parent, child)

    def _create_property_mapping(
        self, feature_group_collection: dict[type[FeatureGroup], set[Feature]]
    ) -> dict[UUID, NodeProperties]:
        """
        Creates a flattened mapping of feature UUIDs to NodeProperties.
        """
        flattened_mapping = {}
        for feature_group_class, feature_set in feature_group_collection.items():
            for feature in feature_set:
                flattened_mapping[feature.uuid] = NodeProperties(feature, feature_group_class)
        return flattened_mapping

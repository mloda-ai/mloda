from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.feature import Feature


class NodeProperties:
    def __init__(self, feature: Feature, feature_group_class: type[FeatureGroup]) -> None:
        self.feature = feature
        self.feature_group_class = feature_group_class
        self.name = feature.name

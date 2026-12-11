"""Feature groups whose declared input is dropped at runtime by a dict that repeats another root column."""

from typing import Any

from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Feature, Options


class SiblingDictRoot(DataCreatorFeatureGroup):
    """Root producing the shared three-row ``sd_a`` and ``sd_b`` columns."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"sd_a", "sd_b"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"sd_a": [1, 2, 3], "sd_b": [4, 5, 6]}


class SiblingDictDropper(FeatureGroup):
    """Consumer of ``sd_b`` returning a same-length dict that repeats ``sd_b`` and omits ``sd_a``."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("sd_b")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"sd_b": [4, 5, 6], cls.get_class_name(): [7, 8, 9]}


class SiblingDictLostInputConsumer(FeatureGroup):
    """Consumes ``sd_a`` and the dropper whose dict replaces the frame, so ``sd_a`` is gone."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("sd_a"), Feature("SiblingDictDropper")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [1, 1, 1]}

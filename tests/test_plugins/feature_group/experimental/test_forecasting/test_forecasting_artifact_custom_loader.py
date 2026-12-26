"""Pin ForecastingArtifact.custom_loader to key off artifact_to_load, not name_of_one_feature.
Same bug pattern as BaseArtifact.custom_loader."""

import pytest

from mloda.provider import FeatureSet
from mloda.user import Feature, Options
from mloda_plugins.feature_group.experimental.forecasting.forecasting_artifact import ForecastingArtifact


class TestForecastingArtifactCustomLoaderUsesArtifactToLoad:
    @pytest.mark.parametrize("entry_point", ["custom_loader", "load"])
    def test_loads_stored_value_when_artifact_key_is_not_alphabetically_smallest(self, entry_point: str) -> None:
        serialized = ForecastingArtifact._serialize_artifact({"feature_names": ["sales"]})
        shared_options = Options({"z_col": serialized})
        features = FeatureSet()
        features.add(Feature("a_col", shared_options))
        features.add(Feature("z_col", shared_options))

        features.add_artifact_name()

        # Sanity on the two attributes the bug conflates.
        assert features.artifact_to_load == "z_col"
        assert features.name_of_one_feature == "a_col"

        result = getattr(ForecastingArtifact, entry_point)(features)

        assert result is not None
        assert result["feature_names"] == ["sales"]

    def test_loads_runtime_artifact_value_from_the_run_view(self) -> None:
        serialized = ForecastingArtifact._serialize_artifact({"feature_names": ["sales"]})
        features = FeatureSet()
        features.add(Feature("a_col", Options({})))
        features.add(Feature("z_col", Options({})))

        view = features.for_run(features.runtime_artifact_binding({"z_col": serialized}))
        result = ForecastingArtifact.custom_loader(view)

        assert result is not None
        assert result["feature_names"] == ["sales"]

    def test_none_artifact_value_loads_none(self) -> None:
        features = FeatureSet()
        features.add(Feature("z_col", Options({})))
        features.artifact_to_load = "z_col"

        assert ForecastingArtifact.custom_loader(features) is None

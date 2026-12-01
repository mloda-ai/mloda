"""
Integration tests for the ForecastingFeatureGroup artifacts with mloda.

This test demonstrates how the ForecastingFeatureGroup artifacts can be saved and loaded,
allowing trained models to be reused for future forecasts.
"""

import json
from typing import Any
from datetime import datetime, timedelta

import pytest

from mloda.user import ColumnCollisionError
from mloda.user import Feature
from mloda.user import Options
from mloda.user import PluginCollector
from mloda.user import mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.feature_group.experimental.sklearn.encoding.base import EncodingFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.encoding.pandas import PandasEncoding as PandasEncoding
from mloda_plugins.feature_group.experimental.forecasting.base import ForecastingFeatureGroup
from mloda_plugins.feature_group.experimental.forecasting.pandas import PandasForecasting
from mloda.provider import DefaultOptionKeys
from mloda_plugins.feature_group.experimental.forecasting.forecasting_artifact import ForecastingArtifact

from tests.test_plugins.integration_plugins.test_data_creator import ATestDataCreator


class ForecastingArtifactTestDataCreator(ATestDataCreator):
    """Test data creator for forecasting artifact tests."""

    compute_framework = PandasDataFrame

    @classmethod
    def get_raw_data(cls) -> dict[str, Any]:
        """Return the raw data as a dictionary."""
        # Create time series data for 30 days
        dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(30)]
        values = [10 + i + (i % 7) * 2 for i in range(30)]  # Simple pattern with weekly seasonality

        return {
            "time_filter": dates,
            "sales": values,
        }


class ForecastingCategoryTestDataCreator(ATestDataCreator):
    """Test data creator with a time column and a string category."""

    compute_framework = PandasDataFrame

    @classmethod
    def get_raw_data(cls) -> dict[str, Any]:
        """Return the raw data as a dictionary."""
        return {
            "time_filter": [datetime(2025, 1, 1) + timedelta(days=i) for i in range(30)],
            "category": [["a", "b", "c"][i % 3] for i in range(30)],
        }


class TestForecastingArtifactIntegration:
    def test_forecast_chained_onehot_source_per_category(self) -> None:
        """A chained one-hot source yields one forecast column per category."""
        plugin_collector = PluginCollector.enabled_feature_groups(
            {ForecastingCategoryTestDataCreator, EncodingFeatureGroup, ForecastingFeatureGroup}
        )
        feature_name = "category__onehot_encoded__linear_forecast_7day"
        options = Options({DefaultOptionKeys.reference_time: "time_filter"})
        feature = Feature(feature_name, options)

        api = mloda([feature], compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector)
        results = api.run()

        columns = [c for r in results for c in r.columns]
        assert feature_name not in columns
        for suffix in ("0", "1", "2"):
            assert f"{feature_name}~{suffix}" in columns

        artifacts = results.artifacts
        assert feature_name in artifacts

        feature2 = Feature(feature_name, options=options)
        feature2.options.add_to_group(feature_name, artifacts[feature_name])
        api2 = mloda([feature2], compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector)
        results2 = api2.run()

        columns2 = [c for r in results2 for c in r.columns]
        assert feature_name not in columns2
        for suffix in ("0", "1", "2"):
            assert f"{feature_name}~{suffix}" in columns2

    def test_forecast_chained_onehot_source_selects_one_category(self) -> None:
        """Requesting `name~1` on a chained one-hot source returns only the `~1` forecast."""
        plugin_collector = PluginCollector.enabled_feature_groups(
            {ForecastingCategoryTestDataCreator, EncodingFeatureGroup, ForecastingFeatureGroup}
        )
        base_name = "category__onehot_encoded__linear_forecast_7day"
        options = Options({DefaultOptionKeys.reference_time: "time_filter"})
        feature = Feature(f"{base_name}~1", options)

        results = mloda([feature], compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector).run()

        columns = [c for r in results for c in r.columns]
        assert f"{base_name}~1" in columns
        assert f"{base_name}~0" not in columns
        assert f"{base_name}~2" not in columns

    def test_forecast_multi_and_selected_together_artifact_reload(self) -> None:
        """Requesting `name` and `name~1` together saves the nested artifact under `name` and reloads."""
        plugin_collector = PluginCollector.enabled_feature_groups(
            {ForecastingCategoryTestDataCreator, EncodingFeatureGroup, ForecastingFeatureGroup}
        )
        base_name = "category__onehot_encoded__linear_forecast_7day"
        options = Options({DefaultOptionKeys.reference_time: "time_filter"})
        features: list[Feature | str] = [Feature(base_name, options), Feature(f"{base_name}~1", options)]

        api = mloda(features, compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector)
        artifact = api.run().artifacts[base_name]

        options2 = Options({DefaultOptionKeys.reference_time: "time_filter"})
        options2.add_to_group(base_name, artifact)
        features2: list[Feature | str] = [Feature(base_name, options2), Feature(f"{base_name}~1", options2)]
        api2 = mloda(features2, compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector)
        results2 = api2.run()

        columns2 = [c for r in results2 for c in r.columns]
        for suffix in ("0", "1", "2"):
            assert f"{base_name}~{suffix}" in columns2
        assert f"{base_name}~1" in columns2

    BASE = "category__onehot_encoded__linear_forecast_7day"
    SINGLE = "sales__linear_forecast_7day"

    def _collector(self, creator: type[ATestDataCreator]) -> PluginCollector:
        return PluginCollector.enabled_feature_groups({creator, EncodingFeatureGroup, ForecastingFeatureGroup})

    def _options(self, confidence_intervals: bool = False) -> Options:
        options = Options({DefaultOptionKeys.reference_time: "time_filter"})
        if confidence_intervals:
            options.add_to_group(ForecastingFeatureGroup.OUTPUT_CONFIDENCE_INTERVALS, True)
        return options

    def _run(self, name: str, creator: type[ATestDataCreator], options: Options) -> tuple[dict[str, Any], set[str]]:
        api = mloda(
            [Feature(name, options)], compute_frameworks=[PandasDataFrame], plugin_collector=self._collector(creator)
        )
        results = api.run()
        return results.artifacts, {c for r in results for c in r.columns}

    def test_part_only_request_saves_nested_artifact_with_only_that_column_and_reloads(self) -> None:
        artifacts, columns = self._run(f"{self.BASE}~1", ForecastingCategoryTestDataCreator, self._options())

        assert columns == {f"{self.BASE}~1"}
        artifact = artifacts[self.BASE]
        assert json.loads(artifact)["columns"].keys() == {"1"}

        options2 = self._options()
        options2.add_to_group(self.BASE, artifact)
        _, columns2 = self._run(f"{self.BASE}~1", ForecastingCategoryTestDataCreator, options2)
        assert columns2 == {f"{self.BASE}~1"}

        options3 = self._options()
        options3.add_to_group(self.BASE, artifact)
        with pytest.raises(ValueError) as excinfo:
            self._run(self.BASE, ForecastingCategoryTestDataCreator, options3)
        message = str(excinfo.value)
        assert "['1']" in message
        assert "part request" in message

    def test_part_not_in_the_source_raises(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            self._run(f"{self.BASE}~7", ForecastingCategoryTestDataCreator, self._options())
        assert f"{self.BASE}~7" in str(excinfo.value) or "7" in str(excinfo.value)
        assert "No feature groups" not in str(excinfo.value)

    def test_numbered_part_requests_its_bounds_along(self) -> None:
        _, columns = self._run(f"{self.BASE}~0", ForecastingCategoryTestDataCreator, self._options(True))

        assert columns == {f"{self.BASE}~0", f"{self.BASE}~0~lower", f"{self.BASE}~0~upper"}

    def test_exact_bound_part_returns_only_that_column(self) -> None:
        _, columns = self._run(f"{self.BASE}~0~lower", ForecastingCategoryTestDataCreator, self._options(True))

        assert columns == {f"{self.BASE}~0~lower"}

    def test_bound_part_on_single_source_with_intervals_returns_only_that_column(self) -> None:
        """Changed intent: `name~lower` used to be no forecast name; with intervals it is now a valid bound part."""
        _, columns = self._run(f"{self.SINGLE}~lower", ForecastingArtifactTestDataCreator, self._options(True))

        assert columns == {f"{self.SINGLE}~lower"}

    @pytest.mark.parametrize("tail", ["lower", "upper", "0_x"])
    def test_part_not_produced_by_a_single_source_raises_after_resolution(self, tail: str) -> None:
        """Changed intent: these tails resolve now (wildcard) and fail because the column is not produced."""
        name = f"{self.SINGLE}~{tail}"
        with pytest.raises(ValueError) as excinfo:
            self._run(name, ForecastingArtifactTestDataCreator, self._options())
        assert name in str(excinfo.value)
        assert "No feature groups" not in str(excinfo.value)

    def test_trailing_newline_tail_is_not_a_part_and_fails_resolution(self) -> None:
        with pytest.raises(ValueError):
            self._run(f"{self.SINGLE}~a\n", ForecastingArtifactTestDataCreator, self._options())

    def test_artifact_owned_by_group_not_implementation(self) -> None:
        """The group owns the artifact; the implementation defines none."""
        assert ForecastingFeatureGroup.artifact() is ForecastingArtifact
        assert "artifact" not in PandasForecasting.__dict__

    def test_artifact_save_and_load(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test saving and loading forecasting artifacts; run 2 must load, not refit."""
        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {ForecastingArtifactTestDataCreator, ForecastingFeatureGroup}
        )

        # Create a feature for linear forecasting with 7-day horizon
        feature_name = "sales__linear_forecast_7day"
        feature = Feature(feature_name)

        # Set reference time option
        options = Options({DefaultOptionKeys.reference_time: "time_filter"})
        feature.options = options

        # First run: Train and save the model artifact
        api = mloda(
            [feature],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        # Run the mloda to generate forecasts and save the artifact
        results1 = api.run()

        # Get the saved artifacts
        artifacts = results1.artifacts

        # Verify that an artifact was saved for our feature
        assert feature_name in artifacts, f"No artifact saved for {feature_name}"

        # Create a new mloda instance for loading the artifact
        feature2 = Feature(feature_name, options=options)

        # Add the artifact to the feature's options
        feature2.options.add_to_group(feature_name, artifacts[feature_name])

        # Create a new mloda with the artifact
        api2 = mloda(
            [feature2],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        def _no_refit(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("run 2 refit instead of loading the artifact")

        monkeypatch.setattr(PandasForecasting, "_train_model", classmethod(_no_refit))

        # Run the mloda to generate forecasts using the loaded artifact
        results2 = api2.run()

        # Verify that both runs produced results with the same feature
        assert feature_name in results1[0].columns, f"{feature_name} not found in first run results"
        assert feature_name in results2[0].columns, f"{feature_name} not found in second run results"

        # The forecasts might not be identical due to randomness in the data,
        # but they should have the same length
        assert len(results1[0]) == len(results2[0]), "Results have different lengths"


_TWIN_NAME = "sales__linear_forecast_7day"
_TWIN_RULES = ("fixed_length", "wall_clock")


def _twin_feature(rule: str, artifact: str | None = None) -> Feature:
    options = Options(group={DefaultOptionKeys.reference_time: "time_filter", "time_rule": {"calendar_units": rule}})
    if artifact is not None:
        options.add_to_group(_TWIN_NAME, artifact)
    return Feature(_TWIN_NAME, options)


def _twin_plugins() -> PluginCollector:
    return PluginCollector.enabled_feature_groups({ForecastingArtifactTestDataCreator, ForecastingFeatureGroup})


def _saved_artifact(rule: str) -> str:
    results = mloda.run_all(
        [_twin_feature(rule)], compute_frameworks=[PandasDataFrame], plugin_collector=_twin_plugins()
    )
    artifact = results.artifacts[_TWIN_NAME]
    assert isinstance(artifact, str)
    return artifact


class TestForecastingTwinsUnderTwoTimeRules:
    def test_two_requests_that_both_save_are_refused_at_plan_time(self) -> None:
        features = [_twin_feature(rule) for rule in _TWIN_RULES]

        with pytest.raises(ColumnCollisionError, match="artifact") as raised:
            mloda.prepare(features, compute_frameworks=[PandasDataFrame], plugin_collector=_twin_plugins())

        assert raised.value.reason == "artifact"
        assert raised.value.feature == _TWIN_NAME

    def test_run_all_refuses_the_same_pair(self) -> None:
        features = [_twin_feature(rule) for rule in _TWIN_RULES]

        with pytest.raises(ColumnCollisionError):
            mloda.run_all(features, compute_frameworks=[PandasDataFrame], plugin_collector=_twin_plugins())

    def test_prepare_then_run_with_artifacts_is_refused_at_prepare(self) -> None:
        features = [_twin_feature(rule) for rule in _TWIN_RULES]
        saved = {_TWIN_NAME: _saved_artifact(_TWIN_RULES[0])}

        with pytest.raises(ColumnCollisionError, match="artifact"):
            session = mloda.prepare(features, compute_frameworks=[PandasDataFrame], plugin_collector=_twin_plugins())
            session.run(artifacts=saved)

    def test_a_pair_that_loads_through_options_is_not_refused(self) -> None:
        features = [_twin_feature(rule, _saved_artifact(rule)) for rule in _TWIN_RULES]

        session = mloda.prepare(features, compute_frameworks=[PandasDataFrame], plugin_collector=_twin_plugins())

        assert session.engine is not None

    def test_a_pair_where_only_one_saves_is_not_refused(self) -> None:
        features = [_twin_feature(_TWIN_RULES[0], _saved_artifact(_TWIN_RULES[0])), _twin_feature(_TWIN_RULES[1])]

        session = mloda.prepare(features, compute_frameworks=[PandasDataFrame], plugin_collector=_twin_plugins())

        assert session.engine is not None

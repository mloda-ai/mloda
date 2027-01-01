"""
Tests for the ForecastingFeatureGroup.
"""

import json
import re
from decimal import Decimal

import pandas as pd
import numpy as np
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo
from unittest.mock import Mock
import pytest
import sklearn
from sklearn.preprocessing import StandardScaler

from mloda._testing.time_rule import SHIFT_CASES, ShiftCase, assert_time_rule
from mloda.provider import DEFAULT_TIME_RULE, TimeRule, TimeValueError
from mloda_plugins.compute_framework.base_implementations.pandas import pandas_type_semantics
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

from tests.test_plugins.feature_group.experimental.core_input_check import assert_core_rejects_missing_input
from mloda.core.abstract_plugins.components.match_rejection import MatchRejection
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.provider import ANY_OUTPUT_PART, FeatureGroup, FeatureSet
from mloda.user import Options
from mloda_plugins.feature_group.experimental.forecasting.base import ForecastingFeatureGroup
from mloda_plugins.feature_group.experimental.forecasting.pandas import PandasForecasting
from mloda.provider import DefaultOptionKeys
from mloda_plugins.feature_group.experimental.forecasting.forecasting_artifact import ForecastingArtifact


# The stepwise walk equals the single shift only when no earlier step raises; keep it short too.
FORWARD_CASES = tuple(
    c for c in SHIFT_CASES if 0 < c.amount <= 1440 and (c.amount == 1 or "raise" not in c.rule.as_option().values())
)


def _last_horizon_step(value: datetime, amount: int, unit: str, rule: TimeRule) -> datetime:
    """The last of `amount` forecast steps after value."""
    steps: list[datetime] = PandasForecasting._generate_future_timestamps(pd.Timestamp(value), amount, unit, rule)
    return steps[-1]


def _spy_horizon(monkeypatch: pytest.MonkeyPatch) -> list[list[Any]]:
    """Record the steps every _generate_future_timestamps call returns, calling through."""
    recorded: list[list[Any]] = []
    original = PandasForecasting._generate_future_timestamps

    def spy(cls: Any, *args: Any, **kwargs: Any) -> list[Any]:
        steps: list[Any] = original(*args, **kwargs)
        recorded.append(steps)
        return steps

    monkeypatch.setattr(PandasForecasting, "_generate_future_timestamps", classmethod(spy))
    return recorded


def _history(times: Any) -> pd.DataFrame:
    return pd.DataFrame({"time_filter": times, "sales": [10.0 + i + np.sin(i * 0.5) * 5 for i in range(len(times))]})


def _forecast_once(df: pd.DataFrame, unit: str = "day", confidence: bool = False) -> Any:
    if confidence:
        result = PandasForecasting._perform_forecasting_with_confidence(
            df, "linear", 7, unit, "sales", "time_filter", None
        )
        return result[0], result[3]
    return PandasForecasting._perform_forecasting(df, "linear", 7, unit, "sales", "time_filter", None)


def _noisy_history(rows: int = 40) -> pd.DataFrame:
    """Daily AR(1) series around 100."""
    noise = np.random.default_rng(0).normal(0.0, 5.0, rows)
    values = [100.0]
    for i in range(1, rows):
        values.append(100.0 + 0.7 * (values[-1] - 100.0) + float(noise[i]))
    times = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(rows)]
    return pd.DataFrame({"time_filter": times, "sales": values})


_LINEAR = ("linear", "ridge", "lasso")
# (id, rows, freq, unit, end, shape, algorithms)
_LEVEL_CASES: tuple[tuple[str, int, str, str, str, str, tuple[str, ...]], ...] = (
    ("daily_year_end_200", 200, "D", "day", "2024-12-29", "flat", ("linear", "ridge")),
    ("daily_year_end_360", 360, "D", "day", "2024-12-29", "flat", ("linear", "ridge")),
    ("hourly_year_end", 200, "h", "hour", "2024-12-31 20:00", "trend", _LINEAR),
    ("hourly_month_end", 200, "h", "hour", "2024-06-30 20:00", "trend", _LINEAR),
    ("daily_month_end", 200, "D", "day", "2024-06-28", "trend", _LINEAR),
    ("minute_midnight", 200, "min", "minute", "2024-06-10 23:58", "trend", _LINEAR),
    ("daily_flat_month_end", 200, "D", "day", "2024-06-28", "flat", ("linear",)),
    ("minute_flat_midnight", 200, "min", "minute", "2024-06-10 23:58", "flat", ("linear",)),
    ("hourly_week_end", 100, "h", "hour", "2024-06-16 21:00", "trend", ("linear",)),
    ("daily_yearly_sine", 800, "D", "day", "2024-06-28", "sine", ("linear",)),
    ("hourly_daily_sine", 500, "h", "hour", "2024-06-28 20:00", "day_cycle", ("linear",)),
)


class _ColumnModel:
    def predict(self, inputs: Any) -> Any:
        return np.asarray(inputs, dtype=float)[:, 0]


class _HalvingModel:
    def predict(self, inputs: Any) -> Any:
        return 0.5 * np.asarray(inputs, dtype=float)[:, 0]


def _lag_one_artifact(df: pd.DataFrame, model: Any) -> dict[str, Any]:
    return {
        "model": model,
        "scaler": None,
        "last_trained_timestamp": df["time_filter"].iloc[-1],
        "feature_names": ["sales_lag_1"],
        "lag_features": [1],
        "held_out_error": 1.0,
    }


class TestForecastingFeatureGroup:
    """Test cases for the ForecastingFeatureGroup."""

    def setup_method(self) -> None:
        """Set up test data."""
        # Create a sample DataFrame with time series data
        dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(30)]
        values = [10 + i + np.sin(i * 0.5) * 5 for i in range(30)]

        self.df = pd.DataFrame({"time_filter": dates, "sales": values})

        # Create a feature set
        self.feature_set = FeatureSet()
        self.feature_set.add(Feature("sales__linear_forecast_7day"))

        # Create options
        self.options = Options({DefaultOptionKeys.reference_time: "time_filter"})
        self.feature_set.options = self.options

    def test_match_feature_group_criteria(self) -> None:
        """Test matching of feature names to the feature group criteria."""
        # Valid feature names
        assert ForecastingFeatureGroup.match_feature_group_criteria("sales__linear_forecast_7day", Options())

        # This test is failing because the feature name doesn't match the expected pattern
        # Let's modify it to use a valid feature name
        assert ForecastingFeatureGroup.match_feature_group_criteria("sales__randomforest_forecast_3day", Options())
        base, _part = FeatureGroup.split_output_part("sales__linear_forecast_7day~0") or ("", "")
        assert ForecastingFeatureGroup.match_feature_group_criteria(base, Options())
        chained = "x__linear_forecast_7day~0__linear_forecast_3day"
        assert ForecastingFeatureGroup.match_feature_group_criteria(chained, Options())
        assert ForecastingFeatureGroup.match_feature_group_criteria("price__ridge_forecast_30week", Options())
        assert ForecastingFeatureGroup.match_feature_group_criteria("demand__randomforest_forecast_3month", Options())
        assert ForecastingFeatureGroup.match_feature_group_criteria("temp__gbr_forecast_12hour", Options())
        onehot_chain = "category__onehot_encoded__linear_forecast_7day"
        assert ForecastingFeatureGroup.match_feature_group_criteria(onehot_chain, Options())

        # Invalid feature names
        assert not ForecastingFeatureGroup.match_feature_group_criteria("invalid_feature_name", Options())
        assert not ForecastingFeatureGroup.match_feature_group_criteria("sales__linear_7day", Options())
        assert not ForecastingFeatureGroup.match_feature_group_criteria("sales__unknown_forecast_7day", Options())
        assert not ForecastingFeatureGroup.match_feature_group_criteria("sales__linear_forecast_day", Options())
        assert not ForecastingFeatureGroup.match_feature_group_criteria("sales__linear_forecast_7invalid", Options())
        assert not ForecastingFeatureGroup.match_feature_group_criteria("a__b__linear_forecast_7day__foo", Options())

    def test_input_features(self) -> None:
        """Test extraction of input features."""
        feature_name = "sales__linear_forecast_7day"
        feature_group = ForecastingFeatureGroup()

        input_features = feature_group.input_features(self.options, Feature(feature_name).name)

        assert len(input_features) == 2  # type: ignore
        assert any(f.name == "sales" for f in input_features)  # type: ignore
        assert any(f.name == "time_filter" for f in input_features)  # type: ignore

        source = Feature(
            "sales_max", Options(group={"aggregation_type": "max", DefaultOptionKeys.in_features: "sales"})
        )
        chained = Options(
            group={DefaultOptionKeys.reference_time: "time_filter"},
            context={
                ForecastingFeatureGroup.ALGORITHM: "linear",
                ForecastingFeatureGroup.HORIZON: 7,
                ForecastingFeatureGroup.TIME_UNIT: "day",
                DefaultOptionKeys.in_features: frozenset([source]),
            },
        )
        result = feature_group.input_features(chained, FeatureName("fc"))
        assert result is not None
        time_feature = next(f for f in result if f.name == "time_filter")
        assert dict(time_feature.options.group) == {"aggregation_type": "max"}
        assert DefaultOptionKeys.in_features not in time_feature.options.group

        scoped = Options(
            group={DefaultOptionKeys.reference_time: "time_filter"},
            context={
                ForecastingFeatureGroup.ALGORITHM: "linear",
                ForecastingFeatureGroup.HORIZON: 7,
                ForecastingFeatureGroup.TIME_UNIT: "day",
                DefaultOptionKeys.in_features: frozenset([Feature("sales", Options(group={"scope": "a"}))]),
            },
        )
        result = feature_group.input_features(scoped, FeatureName("fc"))
        assert result is not None
        time_feature = next(f for f in result if f.name == "time_filter")
        assert dict(time_feature.options.group) == {"scope": "a"}

    def test_zero_horizon_is_a_recorded_non_match_naming_the_horizon(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        assert not ForecastingFeatureGroup.match_feature_group_criteria("x__linear_forecast_0day", Options())
        assert "horizon" in rejection_window["ForecastingFeatureGroup"].reason

    def test_unknown_name_algorithm_is_a_recorded_non_match_even_with_a_valid_option(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        options = Options(context={ForecastingFeatureGroup.ALGORITHM: "linear"})
        assert not ForecastingFeatureGroup.match_feature_group_criteria("x__bogus_forecast_7day", options)
        assert "bogus" in rejection_window["ForecastingFeatureGroup"].reason

    def test_trailing_suffix_after_time_unit_is_a_recorded_non_match(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        """time_unit would bind `day__mean_imputed`, so forecasting does not claim a missing_value name."""
        name = "s__linear_forecast_7day__mean_imputed"
        assert not ForecastingFeatureGroup.match_feature_group_criteria(name, Options())
        assert "time_unit" in rejection_window["ForecastingFeatureGroup"].reason

    def test_chained_source_name_matches_and_extracts_the_chained_source(self) -> None:
        name = "s__mean_imputed__linear_forecast_7day"
        assert ForecastingFeatureGroup.match_feature_group_criteria(name, Options())
        assert ForecastingFeatureGroup._extract_source_features(Feature(name)) == ["s__mean_imputed"]

    def test_part_name_splits_to_a_base_that_matches_and_extracts_parameters_and_source(self) -> None:
        name = "sales__linear_forecast_7day~10"
        assert FeatureGroup.split_output_part(name) == ("sales__linear_forecast_7day", "10")
        base = "sales__linear_forecast_7day"
        assert ForecastingFeatureGroup.match_feature_group_criteria(base, Options())
        assert ForecastingFeatureGroup._extract_forecast_params(Feature(base)) == ("linear", 7, "day")
        assert ForecastingFeatureGroup._extract_source_features(Feature(base)) == ["sales"]
        assert not ForecastingFeatureGroup.match_feature_group_criteria(name, Options())

    def test_declares_any_output_part(self) -> None:
        assert ForecastingFeatureGroup.output_parts("sales__linear_forecast_7day", Options()) == (ANY_OUTPUT_PART,)

    def test_valid_name_records_no_rejection(self, rejection_window: dict[str, MatchRejection]) -> None:
        assert ForecastingFeatureGroup.match_feature_group_criteria("x__linear_forecast_7day", Options())
        assert rejection_window == {}

    def test_name_path_source_count_above_max_is_a_recorded_non_match(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        """The name path validates the source count via the mixin (MAX_IN_FEATURES = 1)."""
        name = "a&b__linear_forecast_7day"
        assert not ForecastingFeatureGroup.match_feature_group_criteria(name, Options())
        reason = rejection_window["ForecastingFeatureGroup"].reason
        assert "at most 1" in reason
        assert "found 2" in reason

        with pytest.raises(ValueError) as exc_info:
            ForecastingFeatureGroup().input_features(self.options, FeatureName(name))
        assert str(exc_info.value) == reason

    @pytest.mark.parametrize("case", FORWARD_CASES, ids=[c.id for c in FORWARD_CASES])
    def test_generate_future_timestamps_follow_the_zone_rule(self, case: ShiftCase) -> None:
        assert_time_rule(shift=_last_horizon_step, cases=[case])
        if case.expected is not None:
            steps = PandasForecasting._generate_future_timestamps(
                pd.Timestamp(case.value), case.amount, case.unit, case.rule
            )
            assert len(steps) == case.amount

    def test_month_end_raise_fails_on_a_later_missing_step(self) -> None:
        rule = TimeRule(month_end="raise")
        with pytest.raises(TimeValueError):
            PandasForecasting._generate_future_timestamps(pd.Timestamp(datetime(2023, 12, 31)), 2, "month", rule)

    @pytest.mark.parametrize(
        ("option", "rule"),
        [(None, DEFAULT_TIME_RULE), ({"calendar_units": "fixed_length"}, TimeRule(calendar_units="fixed_length"))],
        ids=["default", "fixed_length"],
    )
    @pytest.mark.parametrize("confidence", [False, True], ids=["perform", "perform_with_confidence"])
    def test_forecast_passes_the_rule_to_perform(
        self, option: dict[str, str] | None, rule: TimeRule, confidence: bool
    ) -> None:
        group: dict[str, Any] = {DefaultOptionKeys.reference_time: "time_filter"}
        if option is not None:
            group["time_rule"] = option
        if confidence:
            group[ForecastingFeatureGroup.OUTPUT_CONFIDENCE_INTERVALS] = True
        feature_set = FeatureSet()
        feature_set.add(Feature("sales__linear_forecast_7day", Options(group=group)))
        series = pd.Series([1.0])
        perform = Mock(return_value=(series, None))
        perform_with_confidence = Mock(return_value=(series, series, series, None))

        ForecastingFeatureGroup.forecast(
            self.df,
            feature_set,
            perform=perform,
            perform_with_confidence=perform_with_confidence,
            add_column=Mock(return_value="done"),
            columns=PandasDataFrame.extract_column_names,
            column_semantics=pandas_type_semantics.column_semantics,
        )

        called = perform_with_confidence if confidence else perform
        called.assert_called_once_with(self.df, "linear", 7, "day", "sales", "time_filter", None, rule)
        assert (perform if confidence else perform_with_confidence).call_count == 0

    def test_different_algorithms(self) -> None:
        """Test different forecasting algorithms."""
        algorithms = ["linear", "ridge", "lasso", "randomforest", "gbr", "svr", "knn"]

        for algorithm in algorithms:
            # Perform forecasting
            result, artifact = PandasForecasting._perform_forecasting(
                self.df,
                algorithm,
                3,  # Use a smaller horizon for faster tests
                "day",
                "sales",
                "time_filter",
                None,
            )

            # Check that the result is a pandas Series
            assert isinstance(result, pd.Series)

            # Check that the artifact contains the expected keys
            assert artifact is not None
            assert "model" in artifact
            assert "scaler" in artifact
            assert "last_trained_timestamp" in artifact
            assert "feature_names" in artifact
            assert (artifact["held_out_error"] is None) == (algorithm in ("randomforest", "gbr"))
            counters = {"hour", "dayofweek", "dayofmonth", "year", "month", "quarter", "dayofyear", "weekofyear"}
            linear = algorithm in ("linear", "ridge", "lasso")
            names = set(artifact["feature_names"])
            assert counters & names == (set() if linear else counters), algorithm
            assert ("seconds_since_epoch" in names) == linear, algorithm

            # Check that the result contains forecasts for the future
            assert len(result) == 33  # 30 original points + 3 forecast points

    def test_calculate_feature(self) -> None:
        """Test the calculate_feature method."""
        feature_name = "sales__linear_forecast_7day"

        # Create a feature set with artifact saving enabled
        feature_set = FeatureSet()
        feature_set.add(Feature(feature_name, self.options))
        feature_set.artifact_to_save = feature_name

        # Calculate the feature
        result_df = PandasForecasting.calculate(ForecastingFeatureGroup, self.df.copy(), feature_set, None)

        # Check that the result contains the forecast feature
        assert feature_name in result_df.columns

        # Check that an artifact was saved
        assert feature_set.save_artifact is not None

        # Get the saved artifact
        saved_artifact = feature_set.save_artifact

        # Create a new feature set with artifact loading enabled
        feature_set2 = FeatureSet()
        feature_set2.add(Feature(feature_name))

        # Create new options with the saved artifact
        options2 = Options(group=self.options.group.copy(), context=self.options.context.copy())

        # We need to serialize the artifact before setting it in the options
        serialized_artifact = ForecastingArtifact._serialize_artifact(saved_artifact)

        # Set the serialized artifact in the options using the feature name as the key
        options2.add_to_group(feature_name, serialized_artifact)

        for feature in feature_set2.features:
            feature.options = options2

        # Set the artifact to load
        feature_set2.artifact_to_load = feature_name
        feature_set2.artifact_value = serialized_artifact

        # Calculate the feature using the saved artifact
        result_df2 = PandasForecasting.calculate(ForecastingFeatureGroup, self.df.copy(), feature_set2, None)

        # Check that the result contains the forecast feature
        assert feature_name in result_df2.columns
        assert np.allclose(result_df2[feature_name].to_numpy(), result_df[feature_name].to_numpy())

    @pytest.mark.parametrize("confidence", [False, True])
    def test_calculate_feature_accepts_object_date_reference_column(
        self, monkeypatch: pytest.MonkeyPatch, confidence: bool
    ) -> None:
        """An object column of python dates is a DATE reference column; the horizon steps are dates."""
        recorded = _spy_horizon(monkeypatch)
        dated = self.df.copy()
        dated["time_filter"] = pd.Series([ts.date() for ts in self.df["time_filter"]], dtype=object)
        feature_set = FeatureSet()
        feature_set.add(Feature("sales__linear_forecast_7day", self._confidence_options(confidence)))

        result = PandasForecasting.calculate(ForecastingFeatureGroup, dated, feature_set, None)

        assert "sales__linear_forecast_7day" in result.columns
        assert len(result) == 37
        expected = [date(2025, 1, 30) + timedelta(days=i) for i in range(1, 8)]
        assert recorded[0] == expected
        assert all(type(step) is date for step in recorded[0])

    def _confidence_options(self, confidence: bool) -> Options:
        options = Options(group=self.options.group.copy(), context=self.options.context.copy())
        if confidence:
            options.add_to_group(ForecastingFeatureGroup.OUTPUT_CONFIDENCE_INTERVALS, True)
        return options

    @pytest.mark.parametrize("unit", ["hour", "minute", "second"])
    def test_hour_unit_on_a_date_column_raises_naming_the_column(self, unit: str) -> None:
        dated = self.df.copy()
        dated["time_filter"] = pd.Series([ts.date() for ts in self.df["time_filter"]], dtype=object)
        feature_set = FeatureSet()
        feature_set.add(Feature(f"sales__linear_forecast_7{unit}", self.options))

        with pytest.raises(TimeValueError, match="time_filter"):
            PandasForecasting.calculate(ForecastingFeatureGroup, dated, feature_set, None)

    @pytest.mark.parametrize("confidence", [False, True])
    def test_null_reference_time_raises_the_shared_error(self, confidence: bool) -> None:
        df = self.df.copy()
        df.loc[3, "time_filter"] = pd.NaT
        feature_set = FeatureSet()
        feature_set.add(Feature("sales__linear_forecast_7day", self._confidence_options(confidence)))
        message = (
            "Reference time column 'time_filter' contains null values; "
            "time-based operations require non-null reference times."
        )

        with pytest.raises(ValueError, match=re.escape(message)):
            PandasForecasting.calculate(ForecastingFeatureGroup, df, feature_set, None)

    def test_history_in_year_one_trains_and_predicts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded = _spy_horizon(monkeypatch)
        times = pd.Series([datetime(1, 1, 1) + timedelta(days=i) for i in range(30)], dtype="datetime64[us]")

        result, artifact = _forecast_once(_history(times))

        assert len(result) == 37
        assert artifact is not None
        assert recorded[0] == [datetime(1, 1, 30) + timedelta(days=i) for i in range(1, 8)]

    def test_a_day_step_past_9999_raises_a_time_value_error(self) -> None:
        times = pd.Series([datetime(9999, 12, 1) + timedelta(days=i) for i in range(30)], dtype="datetime64[us]")
        with pytest.raises(TimeValueError):
            _forecast_once(_history(times))

    def test_an_hour_step_past_9999_on_an_aware_column_raises_a_time_value_error(self) -> None:
        times = pd.Series(
            [datetime(9999, 12, 30, 12, tzinfo=UTC) + timedelta(hours=i) for i in range(30)],
            dtype="datetime64[us, UTC]",
        )
        with pytest.raises(TimeValueError):
            _forecast_once(_history(times), "hour")

    @pytest.mark.parametrize("confidence", [False, True])
    def test_a_named_zone_column_keeps_its_wall_time_across_a_dst_change(
        self, monkeypatch: pytest.MonkeyPatch, confidence: bool
    ) -> None:
        recorded = _spy_horizon(monkeypatch)
        times = pd.date_range(end="2023-03-11 12:00", periods=30, freq="D", tz="America/New_York")

        result, _ = _forecast_once(_history(times), confidence=confidence)

        assert len(result) == 37
        steps = recorded[0]
        assert [(s.year, s.month, s.day, s.hour, s.minute) for s in steps] == [
            (2023, 3, d, 12, 0) for d in range(12, 19)
        ]
        assert steps[0].utcoffset() == timedelta(hours=-4)
        assert all(s.tzinfo is not None and s.tzinfo is steps[0].tzinfo for s in steps)

    @pytest.mark.parametrize("confidence", [False, True])
    def test_a_named_zone_history_ending_in_a_repeated_hour_forecasts(self, confidence: bool) -> None:
        times = pd.date_range(
            end=pd.Timestamp(datetime(2023, 11, 5, 1, 30, tzinfo=ZoneInfo("America/New_York"), fold=0)),
            periods=30,
            freq="h",
        )
        assert times[-1].utcoffset() == timedelta(hours=-4)

        result, artifact = _forecast_once(_history(times), "hour", confidence)

        assert len(result) == 37
        assert artifact is not None

    @pytest.mark.parametrize("confidence", [False, True])
    def test_pandas_transform_output_does_not_change_the_forecast(self, confidence: bool) -> None:
        expected, _ = _forecast_once(self.df, confidence=confidence)

        with sklearn.config_context(transform_output="pandas"):
            result, _ = _forecast_once(self.df, confidence=confidence)

        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize(
        ("zone", "local", "expected_hour"),
        [
            ("America/New_York", datetime(2150, 7, 1, 12), 12),
            ("Europe/Berlin", datetime(1500, 6, 1, 12), 12),
        ],
    )
    def test_future_time_features_read_the_zoneinfo_wall_hour(
        self, zone: str, local: datetime, expected_hour: int
    ) -> None:
        step = local.replace(tzinfo=ZoneInfo(zone))

        features = PandasForecasting._create_future_features([step], "time_filter")

        assert features["hour"].tolist() == [expected_hour]

    @pytest.mark.parametrize(
        ("times", "first", "step"),
        [
            pytest.param(
                pd.date_range("2024-03-31 00:00:00.250", periods=8, freq="h", tz="Europe/Berlin"),
                datetime(2024, 3, 30, 23),
                3600,
                id="aware_across_dst",
            ),
            pytest.param(
                pd.Series([datetime(1, 1, 1) + timedelta(days=i) for i in range(8)], dtype="datetime64[us]"),
                datetime(1, 1, 1),
                86400,
                id="naive_year_one",
            ),
        ],
    )
    def test_seconds_since_epoch_grows_by_equal_steps(self, times: Any, first: datetime, step: int) -> None:
        features = PandasForecasting._create_time_features(pd.DataFrame({"time_filter": times}), "time_filter")

        start = (first - datetime(1970, 1, 1)) // timedelta(seconds=1)
        expected = [start + step * i for i in range(8)]
        assert features["seconds_since_epoch"].tolist() == expected
        future = PandasForecasting._create_future_features([t.to_pydatetime() for t in times], "time_filter")
        assert future["seconds_since_epoch"].tolist() == expected

    def test_a_nanosecond_column_with_sub_microsecond_digits_forecasts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded = _spy_horizon(monkeypatch)
        times = (pd.date_range("2025-01-01", periods=30, freq="D") + pd.Timedelta(nanoseconds=123)).as_unit("ns")
        assert str(times.dtype) == "datetime64[ns]"

        result, artifact = _forecast_once(_history(times))

        assert len(result) == 37
        assert artifact is not None
        assert recorded[0][0] == datetime(2025, 1, 31)

    def test_calculate_feature_unsorted_input_preserves_row_alignment(self) -> None:
        """Unsorted input must keep each row's historical forecast value aligned to its own source value."""
        df_unsorted = self.df.iloc[::-1].reset_index(drop=True)  # reverse-chronological, default RangeIndex
        feature_name = "sales__linear_forecast_7day"

        feature_set = FeatureSet()
        feature_set.add(Feature(feature_name, self.options))
        feature_set.artifact_to_save = feature_name

        result_df = PandasForecasting.calculate(ForecastingFeatureGroup, df_unsorted.copy(), feature_set, None)

        assert len(result_df) == 37
        assert feature_name in result_df.columns

        forecast_values = result_df[feature_name].to_numpy()
        assert np.allclose(forecast_values[:30], df_unsorted["sales"].to_numpy())
        assert np.isfinite(forecast_values[30:]).all()
        sorted_values = self._calculate(self.df)[feature_name].to_numpy()
        np.testing.assert_allclose(forecast_values[30:], sorted_values[30:])

    def test_calculate_feature_multiple_horizons_not_truncated(self) -> None:
        """Requesting two horizons together must not truncate the longer forecast; the shorter is NaN-padded."""
        feature_set = FeatureSet()
        feature_set.add(Feature("sales__linear_forecast_7day", self.options))
        feature_set.add(Feature("sales__linear_forecast_14day", self.options))

        result_df = PandasForecasting.calculate(ForecastingFeatureGroup, self.df.copy(), feature_set, None)

        assert len(result_df) == 44
        assert "sales__linear_forecast_7day" in result_df.columns
        assert "sales__linear_forecast_14day" in result_df.columns

        assert result_df["sales__linear_forecast_14day"].notna().all()
        assert len(result_df["sales__linear_forecast_14day"]) == 44

        assert result_df["sales__linear_forecast_7day"].iloc[:37].notna().all()
        assert result_df["sales__linear_forecast_7day"].iloc[37:].isna().all()

        assert np.allclose(result_df["sales__linear_forecast_14day"].to_numpy()[:30], self.df["sales"].to_numpy())
        assert np.allclose(result_df["sales__linear_forecast_7day"].to_numpy()[:30], self.df["sales"].to_numpy())
        assert np.allclose(
            result_df["sales__linear_forecast_14day"].to_numpy()[:37],
            result_df["sales__linear_forecast_7day"].to_numpy()[:37],
        )

    @pytest.mark.parametrize("confidence", [False, True], ids=["point", "bounds"])
    @pytest.mark.parametrize("algorithm", ["linear", "randomforest"])
    def test_a_weekly_series_keeps_its_week_over_the_horizon(self, algorithm: str, confidence: bool) -> None:
        week = [10.0, 80.0, 30.0, 95.0, 20.0, 60.0, 45.0]
        times = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(84)]
        df = pd.DataFrame({"time_filter": times, "sales": np.array(week * 12) + np.sin(np.arange(84))})

        if confidence:
            result, lower, upper, artifact = PandasForecasting._perform_forecasting_with_confidence(
                df, algorithm, 14, "day", "sales", "time_filter", None
            )
        else:
            result, _ = PandasForecasting._perform_forecasting(df, algorithm, 14, "day", "sales", "time_filter", None)

        forecasts = result.to_numpy()[84:]
        np.testing.assert_allclose(forecasts, week * 2, atol=5.0)
        if confidence:
            low, high = lower.to_numpy()[84:], upper.to_numpy()[84:]
            np.testing.assert_allclose((low + high) / 2, forecasts)
            if algorithm == "randomforest":
                assert artifact is not None
                future = [times[-1] + timedelta(days=i) for i in range(1, 15)]
                _, inputs = PandasForecasting._forecast_steps(artifact, df, future, "sales", "time_filter")
                np.testing.assert_allclose(artifact["model"].predict(inputs), forecasts)

    @pytest.mark.parametrize(
        ("algorithm", "rows", "freq", "unit", "end", "shape"),
        [
            pytest.param(algorithm, rows, freq, unit, end, shape, id=f"{name}-{algorithm}")
            for name, rows, freq, unit, end, shape, algorithms in _LEVEL_CASES
            for algorithm in algorithms
        ],
    )
    def test_forecasts_across_a_calendar_boundary_follow_the_signal(
        self, algorithm: str, rows: int, freq: str, unit: str, end: str, shape: str
    ) -> None:
        steps = np.arange(rows + 6)
        signal = {
            "flat": np.full(rows + 6, 100.0),
            "trend": 100.0 + 0.3 * steps,
            "sine": 100.0 + 20.0 * np.sin(2 * np.pi * steps / 365.25),
            "day_cycle": 100.0 + 20.0 * np.sin(2 * np.pi * steps / 24),
        }[shape]
        noise = np.random.default_rng(0).normal(0.0, 5.0, rows)
        times = pd.date_range(end=end, periods=rows, freq=freq)
        df = pd.DataFrame({"time_filter": times, "sales": signal[:rows] + noise})

        result, _ = PandasForecasting._perform_forecasting(df, algorithm, 6, unit, "sales", "time_filter", None)

        np.testing.assert_allclose(result.to_numpy()[rows:], signal[rows:], atol=10)

    @pytest.mark.parametrize(
        ("times", "unit", "pair", "count", "confidence"),
        [
            pytest.param(
                pd.date_range("2025-01-01", periods=30, freq="D"),
                "week",
                ("2025-01-01", "2025-01-02"),
                29,
                False,
                id="daily_rows_week_unit",
            ),
            pytest.param(
                pd.date_range("2025-01-01", periods=30, freq="D").delete(10),
                "day",
                ("2025-01-10", "2025-01-12"),
                1,
                False,
                id="missing_row",
            ),
            pytest.param(
                pd.date_range("2025-01-01", periods=30, freq="D").delete(10),
                "day",
                ("2025-01-10", "2025-01-12"),
                1,
                True,
                id="missing_row_with_confidence",
            ),
            pytest.param(
                pd.date_range("2025-01-01", periods=30, freq="D").insert(10, pd.Timestamp("2025-01-11")),
                "day",
                ("2025-01-11", "2025-01-11"),
                1,
                False,
                id="duplicate_row",
            ),
            pytest.param(
                pd.bdate_range("2025-01-01", periods=30),
                "day",
                ("2025-01-03", "2025-01-06"),
                6,
                False,
                id="business_days",
            ),
            pytest.param(
                pd.date_range("2023-03-11 12:00", periods=30, freq="h", tz="America/New_York").tz_localize(None),
                "hour",
                ("2023-03-12 01:00", "2023-03-12 03:00"),
                1,
                False,
                id="naive_local_hours_spring_forward",
            ),
            pytest.param(
                pd.date_range("2023-11-04 12:00", periods=30, freq="h", tz="America/New_York").tz_localize(None),
                "hour",
                ("2023-11-05 01:00", "2023-11-05 01:00"),
                1,
                False,
                id="naive_local_hours_fall_back",
            ),
            pytest.param(
                pd.date_range("2025-01-01", periods=30, freq="7D").delete(10).insert(10, pd.Timestamp("2025-03-14")),
                "week",
                ("2025-03-05", "2025-03-14"),
                2,
                False,
                id="one_week_moved_by_two_days",
            ),
            pytest.param(
                pd.date_range("1700-01-01", periods=15, freq="D")
                .as_unit("ns")
                .append(pd.date_range("2100-01-01", periods=15, freq="D").as_unit("ns")),
                "day",
                ("1700-01-15", "2100-01-01"),
                1,
                False,
                id="gap_beyond_the_nanosecond_range",
            ),
        ],
    )
    def test_rows_not_one_time_unit_apart_raise(
        self, times: pd.DatetimeIndex, unit: str, pair: tuple[str, str], count: int, confidence: bool
    ) -> None:
        with pytest.raises(TimeValueError) as error:
            _forecast_once(_history(times), unit, confidence)

        message = str(error.value).replace("T", " ")
        assert "time_filter" in message
        assert re.search(rf"\b{unit}\b", message)
        first, second = pair
        assert first in message
        assert message.count(second) >= pair.count(second)
        assert f"{count} gap(s)" in message

    @pytest.mark.parametrize(
        ("times", "unit"),
        [
            pytest.param(pd.date_range("2023-01-01", periods=30, freq="MS"), "month", id="month_starts"),
            pytest.param(pd.date_range("2023-01-31", periods=30, freq="ME"), "month", id="month_ends"),
            pytest.param(pd.date_range("2023-01-01", periods=30, freq="WOM-3FRI"), "month", id="third_fridays"),
            pytest.param(pd.date_range("2015-01-01", periods=12, freq="YS"), "year", id="years_over_leap_years"),
            pytest.param(
                pd.date_range("2025-01-01", periods=30, freq="7D").delete(10).insert(10, pd.Timestamp("2025-03-13")),
                "week",
                id="one_week_moved_by_a_day",
            ),
            pytest.param(
                pd.date_range("2023-03-11 12:00", periods=30, freq="h", tz="America/New_York"),
                "hour",
                id="aware_hours_spring_forward",
            ),
            pytest.param(
                pd.date_range("2023-11-04 12:00", periods=30, freq="h", tz="America/New_York"),
                "hour",
                id="aware_hours_fall_back",
            ),
            pytest.param(
                pd.date_range("2023-03-01", periods=30, freq="D", tz="America/New_York")
                .tz_convert("UTC")
                .tz_localize(None),
                "day",
                id="local_midnights_as_naive_utc_spring_forward",
            ),
            pytest.param(
                pd.date_range("2023-10-20", periods=30, freq="D", tz="America/New_York")
                .tz_convert("UTC")
                .tz_localize(None),
                "day",
                id="local_midnights_as_naive_utc_fall_back",
            ),
        ],
    )
    def test_calendar_and_clock_jitter_is_one_time_unit(self, times: Any, unit: str) -> None:
        result, _ = _forecast_once(_history(times), unit)

        assert len(result) == len(times) + 7

    def test_a_loaded_model_refuses_a_history_with_a_missing_row(self) -> None:
        _, artifact = _forecast_once(self.df)

        with pytest.raises(TimeValueError, match="time_filter"):
            PandasForecasting._perform_forecasting(
                self.df.drop(index=10), "linear", 7, "day", "sales", "time_filter", artifact
            )

    def test_one_step_noise_accumulates_through_the_lag(self) -> None:
        df = self.df.copy()
        artifact = _lag_one_artifact(df, _ColumnModel())

        _, lower, upper, _ = PandasForecasting._perform_forecasting_with_confidence(
            df, "linear", 5, "day", "sales", "time_filter", artifact
        )

        margin = (upper - lower).to_numpy()[len(df) :] / 2
        np.testing.assert_allclose(margin[0], 1.96)
        np.testing.assert_allclose(margin, 1.96 * np.sqrt(np.arange(1, 6)), rtol=0.15)

    def test_bounds_never_narrow_while_the_one_step_error_shrinks(self) -> None:
        df = self.df.copy()
        artifact = _lag_one_artifact(df, _HalvingModel())
        del artifact["held_out_error"]

        result, lower, upper, _ = PandasForecasting._perform_forecasting_with_confidence(
            df, "gbr", 5, "day", "sales", "time_filter", artifact
        )

        assert np.all(np.diff(result.to_numpy()[len(df) :]) < 0)
        assert np.all(np.diff((upper - lower).to_numpy()[len(df) :]) >= -1e-9)

    @pytest.mark.parametrize("algorithm", ["linear", "ridge", "lasso", "randomforest", "gbr", "svr", "knn"])
    def test_bounds_widen_with_the_step(self, algorithm: str) -> None:
        df = _noisy_history()

        result, lower, upper, artifact = PandasForecasting._perform_forecasting_with_confidence(
            df, algorithm, 5, "day", "sales", "time_filter", None
        )

        assert artifact is not None
        assert set(artifact) == {
            "model",
            "scaler",
            "last_trained_timestamp",
            "feature_names",
            "lag_features",
            "held_out_error",
        }
        forecasts = result.to_numpy()[len(df) :]
        width = (upper - lower).to_numpy()[len(df) :]
        if algorithm == "randomforest":
            future = [df["time_filter"].iloc[-1] + timedelta(days=i) for i in range(1, 6)]
            _, inputs = PandasForecasting._forecast_steps(artifact, df, future, "sales", "time_filter")
            one_step = 1.96 * np.std([tree.predict(inputs[:1])[0] for tree in artifact["model"].estimators_])
            assert artifact["held_out_error"] is None
        elif algorithm == "gbr":
            one_step = 0.1 * abs(forecasts[0])
            assert artifact["held_out_error"] is None
        else:
            one_step = 1.96 * artifact["held_out_error"]
        assert one_step > 0
        np.testing.assert_allclose(width[0], 2 * one_step)
        assert np.all(np.diff(width) >= -1e-9)
        assert width[-1] > width[0]

    @pytest.mark.parametrize("algorithm", ["linear", "ridge", "lasso", "svr", "knn"])
    def test_one_step_error_comes_from_rows_not_trained_on(self, algorithm: str) -> None:
        df = _noisy_history(15)

        _, lower, upper, artifact = PandasForecasting._perform_forecasting_with_confidence(
            df, algorithm, 1, "day", "sales", "time_filter", None
        )

        assert artifact is not None
        X, y = PandasForecasting._create_features(df, "sales", "time_filter", artifact["lag_features"])
        X = X[artifact["feature_names"]]
        training_error = np.std(y.to_numpy() - artifact["model"].predict(artifact["scaler"].transform(X)))
        assert artifact["held_out_error"] > training_error
        assert artifact["held_out_error"] > 1
        np.testing.assert_allclose((upper - lower).to_numpy()[len(df)] / 2, 1.96 * artifact["held_out_error"])

    @pytest.mark.parametrize(
        ("algorithm", "stored"),
        [
            ("linear", {}),
            ("linear", {"std_error": 1.0}),
            ("linear", {"held_out_error": None}),
            ("ridge", {}),
            ("lasso", {}),
            ("svr", {}),
            ("knn", {}),
        ],
        ids=["linear", "linear_old_std_error", "linear_none", "ridge", "lasso", "svr", "knn"],
    )
    def test_bounds_refuse_an_artifact_without_the_one_step_error(
        self, algorithm: str, stored: dict[str, float | None]
    ) -> None:
        artifact = _lag_one_artifact(self.df, _ColumnModel())
        del artifact["held_out_error"]
        artifact.update(stored)

        with pytest.raises(ValueError) as exc_info:
            PandasForecasting._perform_forecasting_with_confidence(
                self.df, algorithm, 3, "day", "sales", "time_filter", artifact
            )
        message = str(exc_info.value)
        assert algorithm in message
        assert "sales" in message
        assert re.search(r"[Tt]rain\b.*\bagain", message)

        result, _ = PandasForecasting._perform_forecasting(
            self.df, algorithm, 3, "day", "sales", "time_filter", artifact
        )
        assert np.isfinite(result.to_numpy()).all()

    @pytest.mark.parametrize("confidence", [False, True], ids=["point", "bounds"])
    @pytest.mark.parametrize(
        ("algorithm", "counter"), [("linear", "weekofyear"), ("ridge", "dayofmonth"), ("lasso", "hour")]
    )
    def test_a_linear_artifact_with_calendar_counters_is_refused(
        self, algorithm: str, counter: str, confidence: bool
    ) -> None:
        artifact = _lag_one_artifact(self.df, _ColumnModel())
        artifact["feature_names"] = ["sales_lag_1", counter]
        perform: Any = (
            PandasForecasting._perform_forecasting_with_confidence
            if confidence
            else PandasForecasting._perform_forecasting
        )

        with pytest.raises(ValueError) as exc_info:
            perform(self.df, algorithm, 3, "day", "sales", "time_filter", artifact)

        message = str(exc_info.value)
        assert algorithm in message
        assert "sales" in message
        assert counter in message
        assert re.search(r"[Tt]rain\b.*\bagain", message)

    def test_a_non_linear_artifact_with_calendar_counters_still_forecasts(self) -> None:
        artifact = _lag_one_artifact(self.df, _ColumnModel())
        artifact["feature_names"] = ["sales_lag_1", "weekofyear"]

        result, _ = PandasForecasting._perform_forecasting(
            self.df, "randomforest", 3, "day", "sales", "time_filter", artifact
        )

        np.testing.assert_allclose(result.to_numpy()[len(self.df) :], self.df["sales"].iloc[-1])

    @pytest.mark.parametrize(("algorithm", "rows"), [("linear", 2), ("knn", 2), ("knn", 3), ("knn", 6)])
    def test_short_histories_need_two_training_rows_for_bounds(self, algorithm: str, rows: int) -> None:
        df = _noisy_history(rows)

        result, artifact = PandasForecasting._perform_forecasting(df, algorithm, 3, "day", "sales", "time_filter", None)

        assert np.isfinite(result.to_numpy()).all()
        assert artifact is not None
        if rows > 2:
            assert artifact["held_out_error"] is not None
            return
        assert artifact["held_out_error"] is None
        with pytest.raises(ValueError, match=r"[Tt]rain\b.*\bagain") as exc_info:
            PandasForecasting._perform_forecasting_with_confidence(
                df, algorithm, 3, "day", "sales", "time_filter", None
            )
        assert algorithm in str(exc_info.value)
        assert "sales" in str(exc_info.value)

    def test_held_out_error_of_a_history_with_an_outlier_stays_near_the_noise(self) -> None:
        df = _noisy_history(200)
        df.loc[50, "sales"] = 300.0

        _, artifact = PandasForecasting._perform_forecasting(df, "linear", 3, "day", "sales", "time_filter", None)

        assert artifact is not None
        assert artifact["held_out_error"] < 10

    def test_knn_forecasts_a_decimal_column(self) -> None:
        df = _noisy_history()
        df["sales"] = pd.Series([Decimal(f"{value:.2f}") for value in df["sales"]], dtype=object)

        result, artifact = PandasForecasting._perform_forecasting(df, "knn", 3, "day", "sales", "time_filter", None)

        assert np.isfinite(result.to_numpy()).all()
        assert artifact is not None
        assert artifact["held_out_error"] is not None

    def test_constant_history_has_a_zero_error_and_bounds_on_the_forecast(self) -> None:
        df = self.df.assign(sales=100.0)

        result, lower, upper, artifact = PandasForecasting._perform_forecasting_with_confidence(
            df, "linear", 3, "day", "sales", "time_filter", None
        )

        assert artifact is not None
        np.testing.assert_allclose(artifact["held_out_error"], 0.0, atol=1e-6)
        np.testing.assert_allclose(lower.to_numpy(), result.to_numpy(), atol=1e-6)
        np.testing.assert_allclose(upper.to_numpy(), result.to_numpy(), atol=1e-6)

    def test_bounds_of_a_shorter_horizon_match_the_longer_one(self) -> None:
        df = _noisy_history()

        short = PandasForecasting._perform_forecasting_with_confidence(
            df, "linear", 7, "day", "sales", "time_filter", None
        )
        long = PandasForecasting._perform_forecasting_with_confidence(
            df, "linear", 14, "day", "sales", "time_filter", None
        )

        for shorter, longer in zip(short[:3], long[:3]):
            np.testing.assert_allclose(longer.to_numpy()[: len(shorter)], shorter.to_numpy())

    @pytest.mark.parametrize(
        ("history", "lag", "scaled", "expected"),
        [
            ([1.0, 2.0, 3.0, 4.0, 5.0], 2, True, [4.0, 5.0, 4.0, 5.0]),
            ([1.0, 2.0], 3, True, [1.0, 1.0, 2.0, 1.0]),
            ([1.0, 2.0, 3.0, 4.0, 5.0], 2, False, [4.0, 5.0, 4.0, 5.0]),
        ],
        ids=["within_history", "before_first_row", "without_scaler"],
    )
    def test_each_step_reads_its_lag_from_history_then_forecasts(
        self, history: list[float], lag: int, scaled: bool, expected: list[float]
    ) -> None:
        names = [f"sales_lag_{lag}"]
        identity = StandardScaler(with_mean=False, with_std=False).fit(pd.DataFrame([[0.0]], columns=names))
        scaler = identity if scaled else None
        artifact = {"model": _ColumnModel(), "scaler": scaler, "feature_names": names, "lag_features": [lag]}
        times = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(len(history))]
        df = pd.DataFrame({"time_filter": times, "sales": history})

        result, _ = PandasForecasting._perform_forecasting(df, "linear", 4, "day", "sales", "time_filter", artifact)

        assert result.tolist()[len(history) :] == expected

    @pytest.mark.parametrize(
        ("time_unit", "data_size", "expected"),
        [
            ("hour", 47, [1, 2, 3]),
            ("hour", 48, [1, 2, 3, 24]),
            ("day", 30, [1, 2, 3, 7]),
            ("week", 56, [1, 2, 3]),
            ("week", 57, [1, 2, 3, 52]),
            ("month", 16, [1, 2, 3]),
            ("month", 17, [1, 2, 3, 12]),
        ],
    )
    def test_lag_features_follow_the_cycle_of_the_time_unit(
        self, time_unit: str, data_size: int, expected: list[int]
    ) -> None:
        assert PandasForecasting._determine_lag_features(time_unit, data_size) == expected

    @pytest.mark.parametrize(("dtype", "null"), [("float64", np.nan), ("Float64", pd.NA)])
    def test_a_null_at_a_lag_a_later_step_reads_raises(self, dtype: str, null: Any) -> None:
        df = self.df.copy()
        df["sales"] = df["sales"].astype(dtype)
        df.loc[len(df) - 5, "sales"] = null

        with pytest.raises(ValueError, match="NaN"):
            _forecast_once(df)

    def test_a_null_no_step_reads_gives_finite_forecasts(self) -> None:
        df = self.df.copy()
        df.loc[5, "sales"] = np.nan

        result, _ = _forecast_once(df)

        assert np.isfinite(result.to_numpy()[len(df) :]).all()

    def test_replaces_rows_is_declared(self) -> None:
        assert ForecastingFeatureGroup.replaces_rows() is True

    @pytest.mark.parametrize("confidence_intervals", [False, True])
    def test_zero_rows_give_zero_rows_with_float_forecast_columns_and_no_artifact(
        self, confidence_intervals: bool
    ) -> None:
        name = "sales__linear_forecast_7day"
        options = Options(group=self.options.group.copy(), context=self.options.context.copy())
        if confidence_intervals:
            options.add_to_group(ForecastingFeatureGroup.OUTPUT_CONFIDENCE_INTERVALS, True)
        feature_set = FeatureSet()
        feature_set.add(Feature(name, options))
        feature_set.artifact_to_save = name
        empty = self.df.iloc[:0].copy()

        result = PandasForecasting.calculate(ForecastingFeatureGroup, empty, feature_set, None)

        columns = [name, f"{name}~lower", f"{name}~upper"] if confidence_intervals else [name]
        assert len(result) == 0
        for column in columns:
            assert pd.api.types.is_float_dtype(result[column].dtype), column
        assert not feature_set.save_artifact

    def test_calculate_does_not_mutate_its_input_frame_on_zero_rows(self) -> None:
        empty = self.df.iloc[:0].copy()
        before = empty.copy()
        feature_set = FeatureSet()
        feature_set.add(Feature("sales__linear_forecast_7day", self.options))

        PandasForecasting.calculate(ForecastingFeatureGroup, empty, feature_set, None)

        assert list(empty.columns) == list(before.columns)
        pd.testing.assert_frame_equal(empty, before)

    def test_get_reference_time_column_default(self) -> None:
        """Test get_reference_time_column method returns default column name when no options provided."""
        # Test with no options - should return default column name
        assert ForecastingFeatureGroup.get_reference_time_column() == DefaultOptionKeys.reference_time

    def test_get_reference_time_column_custom(self) -> None:
        """Test get_reference_time_column method returns custom column name when reference_time option is set."""
        # Test with custom options using DefaultOptionKeys.reference_time
        options = Options()
        options.add_to_group(DefaultOptionKeys.reference_time, "custom_time_column")
        assert ForecastingFeatureGroup.get_reference_time_column(options) == "custom_time_column"

    def test_get_reference_time_column_invalid_type(self) -> None:
        """Test get_reference_time_column method raises ValueError when option value is not a string."""
        # Test with invalid options (non-string value)
        options = Options()
        options.add_to_group(DefaultOptionKeys.reference_time, 123)  # Not a string
        with pytest.raises(ValueError):
            ForecastingFeatureGroup.get_reference_time_column(options)

    @pytest.mark.parametrize(
        "name",
        [
            "a__lin_ear_forecast_7day",
            "x__mean_imputed__linear_forecast_0day",
            "x__linear_forecast_7day_extra",
            "x__mean_imputed__linear_forecast_7day_extra",
        ],
    )
    def test_malformed_names_are_rejected(self, name: str) -> None:
        assert not ForecastingFeatureGroup.match_feature_group_criteria(name, Options())

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("x__linear_forecast_7day~0", "0"),
            ("x__linear_forecast_7day~10", "10"),
            ("x__mean_imputed__linear_forecast_7day~2", "2"),
            ("x__linear_forecast_7day", None),
            ("x__linear_forecast_7day~0__linear_forecast_3day", None),
        ],
    )
    def test_part_of_a_forecast_name(self, name: str, expected: str | None) -> None:
        """Converted from _extract_selector: the core splitter finds the part, the base must still be a forecast."""
        split = FeatureGroup.split_output_part(name)
        assert (split[1] if split else None) == expected
        if split:
            assert ForecastingFeatureGroup.match_feature_group_criteria(split[0], Options())

    @pytest.mark.parametrize("name", ["x__bogus_forecast_7day~0", "x__linear_forecast_0day~0"])
    def test_part_of_a_non_forecast_base_is_not_claimed(self, name: str) -> None:
        """Converted from _extract_selector: the part splits off but the base is no forecast."""
        split = FeatureGroup.split_output_part(name)
        assert split is not None
        assert not ForecastingFeatureGroup.match_feature_group_criteria(split[0], Options())
        assert not ForecastingFeatureGroup.match_feature_group_criteria(name, Options())

    def test_empty_source_is_rejected(self) -> None:
        assert not ForecastingFeatureGroup.match_feature_group_criteria("__linear_forecast_7day", Options())

    @pytest.mark.parametrize(
        ("name", "expected"),
        [("x__linear_fcst_7day", ("linear", 7, "day")), ("x__mean_imputed__ridge_fcst_3hour", ("ridge", 3, "hour"))],
    )
    def test_extract_forecast_params_follows_an_overridden_prefix_pattern(
        self, name: str, expected: tuple[str, int, str]
    ) -> None:
        """Parts are read from PREFIX_PATTERN."""

        class FcstPatternGroup(ForecastingFeatureGroup):
            PREFIX_PATTERN = r".*__(?P<algorithm>[\w]+)_fcst_(?P<horizon>\d+)(?P<time_unit>[\w]+)$"

        assert FcstPatternGroup._extract_forecast_params(Feature(name)) == expected
        assert FcstPatternGroup.match_feature_group_criteria(name, Options())
        assert not FcstPatternGroup.match_feature_group_criteria("x__linear_forecast_7day", Options())

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("sales__linear_forecast_7day", ("linear", 7, "day")),
            ("category__onehot_encoded__linear_forecast_7day", ("linear", 7, "day")),
            ("x__linear_forecast_7day~0__linear_forecast_3day", ("linear", 3, "day")),
        ],
    )
    def test_extract_forecast_params_string_based(self, name: str, expected: tuple[str, int, str]) -> None:
        """Test that _extract_forecast_params extracts parameters from a string-based feature name."""
        assert ForecastingFeatureGroup._extract_forecast_params(Feature(name)) == expected

    def test_extract_forecast_params_config_fallback(self) -> None:
        """Test that _extract_forecast_params falls back to configuration-based options."""
        options = Options()
        options.add_to_group(ForecastingFeatureGroup.ALGORITHM, "ridge")
        options.add_to_group(ForecastingFeatureGroup.HORIZON, "14")
        options.add_to_group(ForecastingFeatureGroup.TIME_UNIT, "day")
        feature = Feature("some_feature", options)
        algorithm, horizon, time_unit = ForecastingFeatureGroup._extract_forecast_params(feature)
        assert algorithm == "ridge"
        assert horizon == 14
        assert time_unit == "day"

    FEATURE_NAME = "sales__linear_forecast_7day"

    def _expanded_df(self, suffixes: list[str]) -> pd.DataFrame:
        """Build a frame whose source column is expanded into `sales~<suffix>` columns."""
        df = self.df[["time_filter"]].copy()
        for i, suffix in enumerate(suffixes):
            df[f"sales~{suffix}"] = self.df["sales"] * (i + 1) + i * 3
        return df

    def _calculate(self, df: pd.DataFrame, feature_set: FeatureSet | None = None) -> pd.DataFrame:
        if feature_set is None:
            feature_set = FeatureSet()
            feature_set.add(Feature(self.FEATURE_NAME, self.options))
        result: pd.DataFrame = PandasForecasting.calculate(ForecastingFeatureGroup, df.copy(), feature_set, None)
        return result

    def _options(self, confidence_intervals: bool = False) -> Options:
        options = Options(group=self.options.group.copy(), context=self.options.context.copy())
        if confidence_intervals:
            options.add_to_group(ForecastingFeatureGroup.OUTPUT_CONFIDENCE_INTERVALS, True)
        return options

    def _save_artifact(
        self, df: pd.DataFrame, confidence_intervals: bool = False, name: str | None = None
    ) -> tuple[pd.DataFrame, str]:
        name = name or self.FEATURE_NAME
        feature_set = FeatureSet()
        feature_set.add(Feature(name, self._options(confidence_intervals)))
        feature_set.artifact_to_save = name
        result = self._calculate(df, feature_set)

        assert feature_set.save_artifact is not None
        return result, ForecastingArtifact._serialize_artifact(feature_set.save_artifact)

    def _load_feature_set(
        self, serialized: str, confidence_intervals: bool = False, name: str | None = None
    ) -> FeatureSet:
        name = name or self.FEATURE_NAME
        options = self._options(confidence_intervals)
        options.add_to_group(name, serialized)
        feature_set = FeatureSet()
        feature_set.add(Feature(name, options))
        feature_set.artifact_to_load = name
        feature_set.artifact_value = serialized
        return feature_set

    def test_expanded_source_forecasts_each_column(self) -> None:
        """Each `sales~<s>` column gets its own `name~<s>` forecast equal to a plain single-source forecast."""
        df = self._expanded_df(["2", "10"])
        result = self._calculate(df)

        assert self.FEATURE_NAME not in result.columns
        for suffix in ("2", "10"):
            plain = self._calculate(pd.DataFrame({"time_filter": df["time_filter"], "sales": df[f"sales~{suffix}"]}))
            assert np.allclose(result[f"{self.FEATURE_NAME}~{suffix}"].to_numpy(), plain[self.FEATURE_NAME].to_numpy())

    def test_single_expanded_column_is_suffixed(self) -> None:
        """A lone `sales~0` column still yields `name~0`, not `name`."""
        result = self._calculate(self._expanded_df(["0"]))

        assert f"{self.FEATURE_NAME}~0" in result.columns
        assert self.FEATURE_NAME not in result.columns

    @pytest.mark.parametrize(("saved_with", "loaded_with"), [(False, False), (True, True), (False, True)])
    def test_expanded_source_artifact_round_trip(self, saved_with: bool, loaded_with: bool) -> None:
        """A nested multi-column artifact serializes, loads and reproduces the forecasts."""
        self.df = _noisy_history(30)
        df = self._expanded_df(["2", "10"])
        trained, serialized = self._save_artifact(df, saved_with)
        if loaded_with != saved_with:
            trained, _ = self._save_artifact(df, loaded_with)

        loaded = self._calculate(df, self._load_feature_set(serialized, loaded_with))

        for suffix in ("2", "10"):
            column = f"{self.FEATURE_NAME}~{suffix}"
            columns = [column]
            if loaded_with:
                columns += [f"{column}~lower", f"{column}~upper"]
            for name in columns:
                assert np.allclose(trained[name].to_numpy(), loaded[name].to_numpy())

    def test_flat_artifact_with_expanded_source_raises(self) -> None:
        """Loading a flat artifact against an expanded source raises ValueError."""
        _, serialized = self._save_artifact(self.df)

        with pytest.raises(ValueError, match="artifact"):
            self._calculate(self._expanded_df(["2", "10"]), self._load_feature_set(serialized))

    def test_nested_artifact_with_literal_source_raises(self) -> None:
        """Loading a nested artifact against a literal source raises ValueError."""
        _, serialized = self._save_artifact(self._expanded_df(["2", "10"]))

        with pytest.raises(ValueError, match="artifact"):
            self._calculate(self.df, self._load_feature_set(serialized))

    def test_nested_artifact_with_different_suffix_set_raises(self) -> None:
        """Loading a nested artifact whose suffix set differs from the resolved columns raises ValueError."""
        _, serialized = self._save_artifact(self._expanded_df(["2", "10"]))

        with pytest.raises(ValueError, match="artifact"):
            self._calculate(self._expanded_df(["2", "3"]), self._load_feature_set(serialized))

    SELECTED_NAME = "sales__linear_forecast_7day~10"

    def _part_feature_set(self, parts: set[str], confidence_intervals: bool = False) -> FeatureSet:
        """A feature set whose base feature was asked only for `parts`, as core records it."""
        feature = Feature(self.FEATURE_NAME, self._options(confidence_intervals))
        feature.requested_parts = frozenset(parts)
        feature.result_parts = frozenset(parts)
        feature.parts_only = True
        feature_set = FeatureSet()
        feature_set.add(feature)
        return feature_set

    def _save_part_artifact(
        self, df: pd.DataFrame, parts: set[str], confidence_intervals: bool = False
    ) -> tuple[pd.DataFrame, str]:
        feature_set = self._part_feature_set(parts, confidence_intervals)
        feature_set.artifact_to_save = self.FEATURE_NAME
        result = self._calculate(df, feature_set)

        assert feature_set.save_artifact is not None
        return result, ForecastingArtifact._serialize_artifact(feature_set.save_artifact)

    def _load_part_feature_set(
        self, serialized: str, parts: set[str], confidence_intervals: bool = False
    ) -> FeatureSet:
        feature_set = self._part_feature_set(parts, confidence_intervals)
        assert feature_set.options is not None
        feature_set.options.add_to_group(self.FEATURE_NAME, serialized)
        feature_set.artifact_to_load = self.FEATURE_NAME
        feature_set.artifact_value = serialized
        return feature_set

    def test_part_request_forecasts_only_the_requested_column(self) -> None:
        """Parts {10} forecast only `sales~10`, matching that column of the full run."""
        df = self._expanded_df(["2", "10"])
        full = self._calculate(df)
        result = self._calculate(df, self._part_feature_set({"10"}))

        assert self.SELECTED_NAME in result.columns
        assert f"{self.FEATURE_NAME}~2" not in result.columns
        assert self.FEATURE_NAME not in result.columns
        assert np.allclose(result[self.SELECTED_NAME].to_numpy(), full[f"{self.FEATURE_NAME}~10"].to_numpy())

    def test_result_parts_without_parts_only_trains_all_columns(self) -> None:
        """Asked by part in one place and whole in another: every source column is trained."""
        feature_set = self._part_feature_set({"1"})
        [feature] = list(feature_set.features)
        feature.parts_only = False
        result = self._calculate(self._expanded_df(["1", "2"]), feature_set)

        assert f"{self.FEATURE_NAME}~1" in result.columns
        assert f"{self.FEATURE_NAME}~2" in result.columns

    def test_parts_only_without_result_parts_trains_only_requested_parts(self) -> None:
        """A dependency-only feature asked only by part trains just the requested column."""
        feature_set = self._part_feature_set({"1"})
        [feature] = list(feature_set.features)
        feature.result_parts = None
        result = self._calculate(self._expanded_df(["1", "2"]), feature_set)

        assert f"{self.FEATURE_NAME}~1" in result.columns
        assert f"{self.FEATURE_NAME}~2" not in result.columns

    def test_part_request_with_confidence_intervals(self) -> None:
        """A requested column gets `~lower/~upper` bounds and no other column is forecast."""
        result = self._calculate(self._expanded_df(["2", "10"]), self._part_feature_set({"10"}, True))

        for name in (self.SELECTED_NAME, f"{self.SELECTED_NAME}~lower", f"{self.SELECTED_NAME}~upper"):
            assert name in result.columns
        assert not [c for c in result.columns if c.startswith(f"{self.FEATURE_NAME}~2")]

    def test_bound_part_request_trains_only_its_source_column(self) -> None:
        """Parts {10~lower} forecast the `sales~10` column (with its bound) and nothing for `sales~2`."""
        df = self._expanded_df(["2", "10"])
        full = self._calculate(df, self._part_feature_set({"10"}, True))
        result = self._calculate(df, self._part_feature_set({"10~lower"}, True))

        assert f"{self.SELECTED_NAME}~lower" in result.columns
        assert not [c for c in result.columns if c.startswith(f"{self.FEATURE_NAME}~2")]
        assert np.allclose(
            result[f"{self.SELECTED_NAME}~lower"].to_numpy(), full[f"{self.SELECTED_NAME}~lower"].to_numpy()
        )

    def test_part_request_artifact_round_trip_is_nested_with_only_the_trained_column(self) -> None:
        """Parts {10} save `{"columns": {"10": model}}` and the artifact reproduces the forecast."""
        df = self._expanded_df(["2", "10"])
        trained, serialized = self._save_part_artifact(df, {"10"})

        assert json.loads(serialized)["columns"].keys() == {"10"}
        loaded = self._calculate(df, self._load_part_feature_set(serialized, {"10"}))

        assert np.allclose(trained[self.SELECTED_NAME].to_numpy(), loaded[self.SELECTED_NAME].to_numpy())

    def test_part_request_with_confidence_intervals_artifact_round_trip(self) -> None:
        df = self._expanded_df(["2", "10"])
        trained, serialized = self._save_part_artifact(df, {"10"}, True)

        loaded = self._calculate(df, self._load_part_feature_set(serialized, {"10"}, True))

        for name in (self.SELECTED_NAME, f"{self.SELECTED_NAME}~lower", f"{self.SELECTED_NAME}~upper"):
            assert np.allclose(trained[name].to_numpy(), loaded[name].to_numpy())

    def test_part_request_uses_nested_artifact_column(self) -> None:
        """A nested artifact saved from `name` serves part {10} with the `~10` model."""
        df = self._expanded_df(["2", "10"])
        trained, serialized = self._save_artifact(df)

        loaded = self._calculate(df, self._load_part_feature_set(serialized, {"10"}))

        expected = trained[f"{self.FEATURE_NAME}~10"].to_numpy()
        assert np.allclose(loaded[self.SELECTED_NAME].to_numpy(), expected)

    def test_part_missing_from_nested_artifact_raises(self) -> None:
        """A part absent from a nested artifact raises ValueError mentioning the artifact."""
        df = self._expanded_df(["2", "10"])
        _, serialized = self._save_artifact(df)

        with pytest.raises(ValueError, match="artifact"):
            self._calculate(self._expanded_df(["2", "3"]), self._load_part_feature_set(serialized, {"3"}))

    def test_part_artifact_does_not_serve_another_part(self) -> None:
        """An artifact trained for part {10} cannot serve part {2}."""
        df = self._expanded_df(["2", "10"])
        _, serialized = self._save_part_artifact(df, {"10"})

        with pytest.raises(ValueError, match="artifact"):
            self._calculate(df, self._load_part_feature_set(serialized, {"2"}))

    def test_part_artifact_does_not_serve_the_whole_feature(self) -> None:
        """An artifact trained for part {10} cannot serve the whole expanded feature."""
        df = self._expanded_df(["2", "10"])
        _, serialized = self._save_part_artifact(df, {"10"})

        with pytest.raises(ValueError, match="artifact"):
            self._calculate(df, self._load_feature_set(serialized))

    @pytest.mark.parametrize(
        "name",
        [
            "sales__linear_forecast_7day~lower",
            "sales__linear_forecast_7day~upper",
            "sales__linear_forecast_7day~0_x",
            "sales__linear_forecast_7day~a\n",
        ],
    )
    def test_invalid_selector_tails_do_not_match(self, name: str) -> None:
        """The matcher stays name-only: none of these tails is a forecasting feature name."""
        assert not ForecastingFeatureGroup.match_feature_group_criteria(name, Options())

    def test_unknown_part_raises(self) -> None:
        """A part matching no resolved column raises ValueError naming the part."""
        with pytest.raises(ValueError) as excinfo:
            self._calculate(self._expanded_df(["2", "10"]), self._part_feature_set({"3"}))
        assert "3" in str(excinfo.value)

    def test_part_on_literal_source_raises(self) -> None:
        """A numbered part on a literal single-column source raises ValueError naming the part."""
        with pytest.raises(ValueError) as excinfo:
            self._calculate(self.df, self._part_feature_set({"0"}))
        assert "0" in str(excinfo.value)

    def test_chaining_skips_bound_columns(self) -> None:
        """Chaining on a multi-column forecast forecasts `~0`, `~1` but not the `~lower/~upper` bounds."""
        df = self._expanded_df(["0", "1"])
        df["sales~0~lower"] = df["sales~0"] - 1.0
        df["sales~0~upper"] = df["sales~0"] + 1.0

        result = self._calculate(df)

        forecast_columns = [c for c in result.columns if c.startswith(self.FEATURE_NAME)]
        assert sorted(forecast_columns) == [f"{self.FEATURE_NAME}~0", f"{self.FEATURE_NAME}~1"]

    def test_chaining_keeps_deeper_sub_columns(self) -> None:
        """A deeper non-bound sub-column such as `sales~a~b` is still forecast."""
        df = self._expanded_df(["a~b"])

        result = self._calculate(df)

        assert f"{self.FEATURE_NAME}~a~b" in result.columns

    @pytest.mark.parametrize("extra", [np.arange(30, dtype=float) * 3.0, ["x"] * 30])
    def test_unrelated_columns_are_not_regressors(self, extra: Any) -> None:
        """Unrelated numeric or string columns in the frame do not affect single-column forecasting."""
        df = self.df.copy()
        df["other"] = extra

        result = self._calculate(df)
        expected = self._calculate(self.df)

        assert np.allclose(result[self.FEATURE_NAME].to_numpy(), expected[self.FEATURE_NAME].to_numpy())

    @pytest.mark.parametrize(
        ("algorithm", "column", "name"),
        [
            ("linear", "sales", "year"),
            ("knn", "sales", "month"),
            ("knn", "sales", "seconds_since_epoch"),
            ("linear", "time_filter", "year"),
            ("linear", "time_filter", "month"),
            ("knn", "time_filter", "seconds_since_epoch"),
        ],
    )
    def test_a_column_named_like_a_time_feature_forecasts_the_same(
        self, algorithm: str, column: str, name: str
    ) -> None:
        df = _noisy_history()
        names = {"sales": "sales", "time_filter": "time_filter", column: name}

        expected, _ = PandasForecasting._perform_forecasting(df, algorithm, 7, "day", "sales", "time_filter", None)
        result, _ = PandasForecasting._perform_forecasting(
            df.rename(columns=names), algorithm, 7, "day", names["sales"], names["time_filter"], None
        )

        np.testing.assert_allclose(result.to_numpy(), expected.to_numpy())

    def test_all_sources_missing_raises_with_available_columns(self) -> None:
        error = assert_core_rejects_missing_input(
            PandasForecasting,
            self.df.copy(),
            Feature("nonexistent__linear_forecast_7day", self.options),
            ("nonexistent",),
        )
        assert "sales" in error.available_columns
        assert "time_filter" in error.available_columns

    def test_missing_reference_time_raises(self) -> None:
        assert_core_rejects_missing_input(
            PandasForecasting,
            self.df.drop(columns=["time_filter"]),
            Feature(self.FEATURE_NAME, self.options),
            ("time_filter",),
            ("sales",),
        )

    def test_only_bound_columns_raises_no_usable_source_column(self) -> None:
        df = self.df[["time_filter"]].copy()
        df["sales~0~lower"] = self.df["sales"] - 1.0
        df["sales~0~upper"] = self.df["sales"] + 1.0

        with pytest.raises(ValueError, match="No usable source column") as excinfo:
            self._calculate(df)
        assert "~lower/~upper" in str(excinfo.value)
        assert "sales~0~lower" in str(excinfo.value)

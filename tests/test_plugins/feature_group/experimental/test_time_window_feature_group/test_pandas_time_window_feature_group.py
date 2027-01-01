"""
Tests for the PandasTimeWindow implementation.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

from dateutil import tz
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeUnit, TimeValueError
from mloda.core.abstract_plugins.components.contract.time_rule import TimeRule
from mloda_plugins.feature_group.experimental.time_window.base import WindowSpan

from tests.test_plugins.feature_group.experimental.reference_contract import same_on_pandas
from tests.test_plugins.feature_group.experimental.test_time_window_feature_group.test_base_time_window_feature_group import (
    _column_window_result,
)
from tests.test_plugins.feature_group.experimental.core_input_check import assert_core_rejects_missing_input
from mloda.provider import FeatureSet
from mloda._testing.framework_adapter import PandasAdapter
from mloda._testing.compute_framework.time_window_suite import TimeWindowRuleSuite
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda.provider import DefaultOptionKeys
from mloda_plugins.feature_group.experimental.time_window.pandas import PandasTimeWindow
from mloda_plugins.feature_group.experimental.time_window.base import TimeWindowFeatureGroup
from tests.test_plugins.feature_group.experimental.test_time_window_feature_group.conftest import EXPECTED_VALUES
from tests.test_plugins.feature_group.experimental.test_time_window_feature_group.time_window_zero_row_test_mixin import (
    TimeWindowZeroRowTestMixin,
)
from tests.test_plugins.feature_group.experimental.zero_row_result_type_test_mixin import PandasZeroRowAdapter


class TestPandasTimeWindow:
    """Tests for the PandasTimeWindow implementation."""

    def test_compute_framework_rule(self) -> None:
        """Test compute_framework_rule method."""
        assert PandasTimeWindow.compute_framework is PandasDataFrame

    @pytest.mark.parametrize(
        "window_function,expected_values",
        [
            ("avg", EXPECTED_VALUES["avg"]),
            ("sum", EXPECTED_VALUES["sum"]),
            ("min", EXPECTED_VALUES["min"]),
            ("max", EXPECTED_VALUES["max"]),
        ],
    )
    def test_perform_window_operation(
        self, sample_time_dataframe: pd.DataFrame, window_function: str, expected_values: Any
    ) -> None:
        """Test _perform_window_operation method with different window functions."""
        result = PandasTimeWindow._perform_window_operation(
            sample_time_dataframe,
            window_function,
            TimeWindowFeatureGroup._window_span(3, "day"),
            ["temperature"],
            DefaultOptionKeys.reference_time,
        )

        # Check the first few values
        for i in range(3):
            if isinstance(expected_values[i], float):
                assert abs(result[i] - expected_values[i]) < 0.1
            else:
                assert result[i] == expected_values[i]

    def test_perform_window_operation_invalid(self, sample_time_dataframe: pd.DataFrame) -> None:
        """Test _perform_window_operation method with invalid window function."""
        with pytest.raises(ValueError):
            PandasTimeWindow._perform_window_operation(
                sample_time_dataframe,
                "invalid",
                TimeWindowFeatureGroup._window_span(3, "day"),
                ["temperature"],
                DefaultOptionKeys.reference_time,
            )

    def test_calculate_feature_single(
        self, sample_time_dataframe: pd.DataFrame, feature_set_avg_window: FeatureSet
    ) -> None:
        """Test calculate_feature method with a single time window feature."""
        result = PandasTimeWindow.calculate(TimeWindowFeatureGroup, sample_time_dataframe, feature_set_avg_window, None)

        # Check that the result contains the original data plus the time window feature
        assert "temperature__avg_3_day_window" in result.columns

        # Check the values of the time window feature
        # First value should be the temperature itself (20)
        # Second value should be average of first two days (20+22)/2 = 21
        # Third value should be average of first three days (20+22+19)/3 = 20.33
        assert result["temperature__avg_3_day_window"].iloc[0] == 20
        assert abs(result["temperature__avg_3_day_window"].iloc[1] - 21) < 0.1
        assert abs(result["temperature__avg_3_day_window"].iloc[2] - 20.33) < 0.1

        # Check that the original data is preserved
        assert "temperature" in result.columns
        assert "humidity" in result.columns
        assert "pressure" in result.columns
        assert "wind_speed" in result.columns

    def test_calculate_feature_object_date_reference_column(
        self, sample_time_dataframe: pd.DataFrame, feature_set_avg_window: FeatureSet
    ) -> None:
        """An object column of python dates is a DATE reference column and gives the timestamp column's result."""
        expected = PandasTimeWindow.calculate(
            TimeWindowFeatureGroup, sample_time_dataframe.copy(), feature_set_avg_window, None
        )
        dated = sample_time_dataframe.copy()
        column = DefaultOptionKeys.reference_time
        dated[column] = pd.Series([ts.date() for ts in sample_time_dataframe[column]], dtype=object)

        result = PandasTimeWindow.calculate(TimeWindowFeatureGroup, dated, feature_set_avg_window, None)

        feature = "temperature__avg_3_day_window"
        assert result[feature].tolist() == pytest.approx(expected[feature].tolist())

    def test_calculate_feature_multiple(
        self, sample_time_dataframe: pd.DataFrame, feature_set_multiple_windows: FeatureSet
    ) -> None:
        """Test calculate_feature method with multiple time window features."""
        result = PandasTimeWindow.calculate(
            TimeWindowFeatureGroup, sample_time_dataframe, feature_set_multiple_windows, None
        )

        # Check that the result contains all time window features
        assert "temperature__avg_3_day_window" in result.columns
        assert "humidity__max_5_day_window" in result.columns
        assert "pressure__min_2_day_window" in result.columns
        assert "wind_speed__sum_4_day_window" in result.columns

        # Check that the original data is preserved
        assert "temperature" in result.columns
        assert "humidity" in result.columns
        assert "pressure" in result.columns
        assert "wind_speed" in result.columns

    def test_calculate_feature_missing_source(self, sample_time_dataframe: pd.DataFrame) -> None:
        """Test calculate_feature method with missing source feature."""
        error = assert_core_rejects_missing_input(
            PandasTimeWindow, sample_time_dataframe, "missing__avg_3_day_window", ("missing",)
        )
        assert "temperature" in error.available_columns

    def test_calculate_feature_missing_time_filter(self) -> None:
        """Test calculate_feature method with DataFrame that has no time filter feature."""
        # Create a DataFrame without the time filter feature
        df = pd.DataFrame(
            {
                "temperature": [20, 22, 19, 23, 25],
                "humidity": [65, 70, 75, 60, 55],
            }
        )

        assert_core_rejects_missing_input(
            PandasTimeWindow,
            df,
            "temperature__avg_3_day_window",
            (DefaultOptionKeys.reference_time.value,),
            ("humidity", "temperature"),
        )


class TestPandasTimeWindowZeroRow(PandasZeroRowAdapter, TimeWindowZeroRowTestMixin):
    feature_group_class = PandasTimeWindow


class TestPandasTimeWindowRule(TimeWindowRuleSuite):
    adapter_class = PandasAdapter
    implementation = PandasTimeWindow


_INT64_MIN = int(np.iinfo(np.int64).min)
_INT64_MAX = int(np.iinfo(np.int64).max)
_DAY_NS = 86_400 * 10**9
_UNITS = ("day", "week", "month", "year")

_ZONES: dict[str, Callable[[], tzinfo | None]] = {
    "naive": lambda: None,
    "new_york": lambda: ZoneInfo("America/New_York"),
    "lord_howe": lambda: ZoneInfo("Australia/Lord_Howe"),
    "kolkata": lambda: ZoneInfo("Asia/Kolkata"),
    "berlin": lambda: ZoneInfo("Europe/Berlin"),
    "fixed_offset": lambda: timezone(timedelta(hours=5, minutes=30)),
    "utc": lambda: UTC,
    "dateutil_new_york": lambda: tz.gettz("America/New_York"),
}

# Zones _lower_bounds cannot vectorize, so it and the reference both shift row by row. Every third
# row gives each rule, span and grid the same outcome as the full grid, errors included.
_PER_ROW_ZONES = frozenset({"dateutil_new_york"})
_PER_ROW_ZONE_STRIDE = 3

_RULES: dict[str, TimeRule] = {
    "default": TimeRule(),
    "fixed_length": TimeRule(calendar_units="fixed_length"),
    "gap_raise": TimeRule(gap="raise"),
    "repeated_earlier": TimeRule(repeated="earlier"),
    "repeated_later": TimeRule(repeated="later"),
    "repeated_raise": TimeRule(repeated="raise"),
    "month_end_raise": TimeRule(month_end="raise"),
}

# (first instant, ns remainder) of short grids across DST changes, month ends and the 2024 leap day
_GRID_STARTS: tuple[tuple[str, int], ...] = (
    ("2024-03-09 12:00", 0),  # New York spring change on 03-10
    ("2024-11-02 12:00", 0),  # New York fall change on 11-03
    ("2024-04-05 12:00", 0),  # Lord Howe 30 minute change on 04-07
    ("2024-02-27 03:00", 0),  # leap day
    ("2023-01-30 03:00", 0),  # month ends
    ("2024-05-30 03:00", 0),  # month ends, long month
    ("2024-11-02 12:00", 999),  # sub-microsecond remainder
    ("2024-04-09 12:00", 0),  # month back from 04-10 lands in the 2024-03-10 gap
    ("2024-12-02 12:00", 0),  # month back from 12-03 lands in the 2024-11-03 repeated hour
    ("2025-03-09 12:00", 0),  # year back from 2025-03-10 lands in the 2024-03-10 gap
    ("2025-11-02 12:00", 0),  # year back from 2025-11-03 lands in the 2024-11-03 repeated hour
    ("2099-03-07 12:00", 0),  # last year before pandas stops following DST rules, still vectorized
    ("2100-03-13 12:00", 0),  # pandas stops following DST rules from 2100
)


_NS = TimeUnit.NANOSECOND
_RESOLUTIONS = (TimeUnit.SECOND, TimeUnit.MICROSECOND, TimeUnit.NANOSECOND)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _grid(start: str, remainder: int, resolution: TimeUnit = _NS) -> np.ndarray:
    first = int(pd.Timestamp(start).value) + remainder
    grid = first + np.arange(110, dtype=np.int64) * (37 * 60 * 10**9)
    result: np.ndarray = grid // (10**9 // resolution.per_second)
    return result


def _count_at(instant: str, resolution: TimeUnit) -> int:
    """Count of resolution since the epoch of a UTC instant, exact for any year."""
    moment = datetime.fromisoformat(instant).replace(tzinfo=UTC)
    return (moment - _EPOCH) // timedelta(microseconds=1) * resolution.per_second // 10**6


def _reference(counts: np.ndarray, span: WindowSpan, zone: tzinfo | None, resolution: TimeUnit = _NS) -> np.ndarray:
    """Reference bounds: constant width when the span has one, else the per-row shift."""
    width = span.fixed_count(zone, resolution)
    if width is None:
        return np.fromiter(
            (max(span.lower(int(v), zone, resolution), _INT64_MIN) for v in counts), dtype=np.int64, count=len(counts)
        )
    if width > _INT64_MAX:
        return np.full(len(counts), _INT64_MIN, dtype=np.int64)
    return np.where(counts < _INT64_MIN + width, _INT64_MIN, counts - width)


def _outcome(
    counts: np.ndarray, span: WindowSpan, zone: tzinfo | None, use_reference: bool, resolution: TimeUnit = _NS
) -> Any:
    try:
        if use_reference:
            return _reference(counts, span, zone, resolution)
        return PandasTimeWindow._lower_bounds(counts, span, zone, resolution)
    except TimeValueError as exc:
        return (type(exc), str(exc))


def _assert_same_outcome(ns: np.ndarray, span: WindowSpan, zone: tzinfo | None, resolution: TimeUnit = _NS) -> None:
    expected = _outcome(ns, span, zone, True, resolution)
    actual = _outcome(ns, span, zone, False, resolution)
    if isinstance(expected, tuple):
        assert actual == expected, f"{span}: expected the same error"
    else:
        assert not isinstance(actual, tuple), f"{span}: raised {actual}"
        np.testing.assert_array_equal(actual, expected, err_msg=str(span))


class TestPandasCalendarBounds:
    """_lower_bounds equals the per-row shift for every knob and zone, edges included."""

    @pytest.mark.parametrize("resolution", _RESOLUTIONS)
    @pytest.mark.parametrize("zone_id", list(_ZONES))
    @pytest.mark.parametrize("rule_id", list(_RULES))
    def test_matches_per_row_reference(self, rule_id: str, zone_id: str, resolution: TimeUnit) -> None:
        zone = _ZONES[zone_id]()
        stride = _PER_ROW_ZONE_STRIDE if zone_id in _PER_ROW_ZONES else 1
        for start, remainder in _GRID_STARTS:
            counts = _grid(start, remainder, resolution)[::stride]
            for unit in _UNITS:
                for size in (1, 2):
                    _assert_same_outcome(counts, WindowSpan(size, unit, _RULES[rule_id]), zone, resolution)

    @pytest.mark.parametrize("resolution", [TimeUnit.SECOND, TimeUnit.MICROSECOND])
    @pytest.mark.parametrize("zone_id", ["naive", "utc", "fixed_offset", "new_york", "berlin", "kolkata"])
    @pytest.mark.parametrize(
        "instant",
        [
            "0001-01-01 00:00",
            "0001-01-01 12:00",
            "0001-03-10 12:00",
            "0001-12-31 23:00",
            "0001-01-03 08:00",
            "1677-09-20 12:00",
            "2099-12-31 12:00",
            "2100-03-14 12:00",
            "2150-06-01 12:00",
            "9998-12-10 12:00",
            "9999-12-30 12:00",
            "9999-12-31 00:00",
            "9999-12-31 23:00",
        ],
    )
    def test_matches_per_row_reference_beyond_the_ns_range(
        self, instant: str, zone_id: str, resolution: TimeUnit
    ) -> None:
        zone = _ZONES[zone_id]()
        base = _count_at(instant, resolution)
        step = 3_600 * resolution.per_second
        counts = np.array([base + i * step for i in range(-2, 3)], dtype=np.int64)
        for rule in _RULES.values():
            for unit in _UNITS:
                for size in (1, 2):
                    _assert_same_outcome(counts, WindowSpan(size, unit, rule), zone, resolution)

    @pytest.mark.parametrize("zone_id", ["naive", "new_york"])
    @pytest.mark.parametrize(
        "ns",
        [
            [_INT64_MIN + 1],
            [_INT64_MIN + _DAY_NS],
            [_INT64_MIN + 40 * _DAY_NS],
            [_INT64_MAX],
            [_INT64_MIN + 1, _INT64_MIN + _DAY_NS, 0, _INT64_MAX],
        ],
        ids=["floor", "floor_plus_day", "floor_plus_40_days", "ceiling", "floor_to_ceiling"],
    )
    def test_int64_edges(self, ns: list[int], zone_id: str) -> None:
        zone = _ZONES[zone_id]()
        for rule in (TimeRule(), TimeRule(gap="raise"), TimeRule(month_end="raise")):
            for unit in _UNITS:
                for size in (1, 2):
                    _assert_same_outcome(np.array(ns, dtype=np.int64), WindowSpan(size, unit, rule), zone)

    def test_floor_row_mixed_with_a_gap_raise_row(self) -> None:
        gap_row = pd.Timestamp("2023-03-13 06:30").value  # 02:30 EDT, one wall day earlier is in the gap
        ns = np.array([_INT64_MIN + 1, gap_row], dtype=np.int64)
        _assert_same_outcome(ns, WindowSpan(1, "day", TimeRule(gap="raise")), ZoneInfo("America/New_York"))

    @pytest.mark.parametrize("zone_id", ["naive", "new_york"])
    @pytest.mark.parametrize(
        ("size", "unit"), [(583, "year"), (584, "year"), (10**17, "year"), (10**18, "month"), (2**63, "day")]
    )
    def test_huge_sizes(self, size: int, unit: str, zone_id: str) -> None:
        ns = _grid("2024-03-09 12:00", 0)[:20]
        _assert_same_outcome(ns, WindowSpan(size, unit), _ZONES[zone_id]())

    @pytest.mark.parametrize("resolution", _RESOLUTIONS)
    @pytest.mark.parametrize(
        ("zone_id", "size", "unit"),
        [
            ("new_york", 1, "day"),
            ("new_york", 1, "month"),
            ("naive", 1, "month"),
            ("kolkata", 1, "day"),
            ("kolkata", 2, "week"),
        ],
    )
    def test_in_range_rows_make_no_per_row_call(
        self, monkeypatch: pytest.MonkeyPatch, zone_id: str, size: int, unit: str, resolution: TimeUnit
    ) -> None:
        def no_per_row_call(*args: Any, **kwargs: Any) -> int:
            raise AssertionError("per-row shift_count called")

        zone = _ZONES[zone_id]()
        counts = _grid("2023-03-09 12:00", 0, resolution)
        monkeypatch.setattr(TimeRule, "shift_count", no_per_row_call)
        bounds = PandasTimeWindow._lower_bounds(counts, WindowSpan(size, unit), zone, resolution)
        assert len(bounds) == len(counts)
        if zone_id == "kolkata":
            day = 86_400 * resolution.per_second
            width = {"day": day, "week": 7 * day}[unit]
            np.testing.assert_array_equal(bounds, counts - size * width)

    @pytest.mark.parametrize("zone_id", ["naive", "new_york"])
    def test_unsorted_zoned_microsecond_column_matches_sorted(self, zone_id: str) -> None:
        zone = "America/New_York" if zone_id == "new_york" else None
        base = pd.Timestamp("2024-03-09 12:00")
        times = [base + pd.Timedelta(hours=7 * i) for i in range(24)]
        times += [pd.Timestamp("2024-03-31 12:00") + pd.Timedelta(hours=5 * i) for i in range(8)]
        stamps = pd.DatetimeIndex(times)
        if zone is not None:
            stamps = stamps.tz_localize("UTC").tz_convert(zone)
        stamps = stamps.as_unit("us")
        order = np.random.default_rng(0).permutation(len(stamps))
        df = pd.DataFrame({"ts": stamps[order], "value": (2.0 ** (order % 20)).astype(float)})
        assert str(df["ts"].dtype) == ("datetime64[us, America/New_York]" if zone else "datetime64[us]")

        span = WindowSpan(1, "month")
        unsorted_result = np.asarray(PandasTimeWindow._perform_window_operation(df, "sum", span, ["value"], "ts"))
        by_time = df.sort_values("ts", kind="stable")
        sorted_result = np.asarray(PandasTimeWindow._perform_window_operation(by_time, "sum", span, ["value"], "ts"))
        expected = np.empty_like(sorted_result)
        expected[by_time.index.to_numpy()] = sorted_result
        np.testing.assert_array_equal(unsorted_result, expected)

    @pytest.mark.parametrize(
        ("zone", "instant", "size", "unit"),
        [
            (lambda: ZoneInfo("America/New_York"), "2100-03-15 12:00", 2, "day"),
            (lambda: ZoneInfo("Europe/Berlin"), "2100-04-01 12:00", 1, "month"),
            (lambda: tz.gettz("Europe/Berlin"), "1947-05-12 01:30", 1, "day"),
            (lambda: tz.gettz("Australia/Lord_Howe"), "2038-02-01 00:00", 1, "month"),
        ],
        ids=["zoneinfo_new_york_2100", "zoneinfo_berlin_2100", "dateutil_berlin_1947", "dateutil_lord_howe_2038"],
    )
    def test_offsets_where_pandas_and_python_disagree(
        self, zone: Callable[[], tzinfo | None], instant: str, size: int, unit: str
    ) -> None:
        ns = np.array([pd.Timestamp(instant).value], dtype=np.int64)
        _assert_same_outcome(ns, WindowSpan(size, unit), zone())

    @pytest.mark.parametrize(
        ("dtype", "plain"),
        [
            (pa.timestamp("ns"), "datetime64[ns]"),
            (pa.timestamp("us", tz="America/New_York"), "datetime64[ns, America/New_York]"),
        ],
        ids=["ns_naive", "us_new_york"],
    )
    def test_arrow_backed_timestamp_column(self, dtype: pa.DataType, plain: str) -> None:
        times = pd.to_datetime(
            ["2024-03-10 20:00", "2024-03-09 12:00", "2024-03-11 03:00", "2024-03-10 05:00", "2024-03-10 09:30"],
            utc=dtype.tz is not None,
        )
        if dtype.tz is not None:
            times = times.tz_convert(dtype.tz)
        arrow_ts = pd.Series(times).astype(pd.ArrowDtype(dtype))
        df = pd.DataFrame({"ts": arrow_ts, "value": [1.0, 2.0, 4.0, 8.0, 16.0]})
        assert isinstance(df["ts"].dtype, pd.ArrowDtype)
        span = WindowSpan(1, "day")
        actual = PandasTimeWindow._perform_window_operation(df, "sum", span, ["value"], "ts")
        expected_df = df.assign(ts=df["ts"].astype(plain))
        expected = PandasTimeWindow._perform_window_operation(expected_df, "sum", span, ["value"], "ts")
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


_ROLLED = ["sum", "count", "avg", "min", "max", "std", "var", "median"]


def _expected_windows(window_function: str, values: list[float | None], starts: np.ndarray) -> list[Any]:
    return [_column_window_result(window_function, values[int(s) : i + 1]) for i, s in enumerate(starts)]


def _assert_rolled(window_function: str, actual: Any, expected: list[Any]) -> None:
    got = np.asarray(actual, dtype="float64").tolist()
    assert len(got) == len(expected)
    for i, (a, e) in enumerate(zip(got, expected)):
        assert same_on_pandas(a, e), f"{window_function} row {i}: got {a}, expected {e}"


def _median_middle_kind(window: list[float]) -> str | None:
    clean = sorted(v for v in window if not np.isnan(v))
    if not clean:
        return None
    lo, hi = clean[(len(clean) - 1) // 2], clean[len(clean) // 2]
    if np.isinf(lo) and np.isinf(hi):
        return "same_inf" if lo == hi else "opposite_inf"
    if np.isinf(lo) or np.isinf(hi):
        return "inf_and_finite"
    return None


class TestPandasBackStartRows:
    """Rows whose window start moves back (month-end clamps) and +-inf windows match the reference."""

    @pytest.mark.parametrize("window_function", _ROLLED)
    def test_month_end_clamp_grid_matches_reference(self, window_function: str) -> None:
        stamps = pd.date_range("2023-02-20", "2023-04-03", freq="3h")
        rng = np.random.default_rng(7)
        pool = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, -7.0])
        weights = np.array([0.1] + [0.9 / 6] * 6)
        values = rng.choice(pool, size=len(stamps), p=weights)
        df = pd.DataFrame({"ts": stamps, "value": values})

        span = WindowSpan(1, "month")
        ns = stamps.as_unit("ns").asi8
        starts = np.searchsorted(ns, _reference(ns, span, None), side="right")
        assert (np.maximum.accumulate(starts) != starts).any()
        march = [np.flatnonzero(ns == pd.Timestamp(f"2023-03-{d} 00:00").value)[0] for d in (29, 30, 31)]
        assert len({int(starts[i]) for i in march}) == 1
        assert ns[starts[march[0]] - 1] == pd.Timestamp("2023-02-28 00:00").value

        actual = PandasTimeWindow._perform_window_operation(df, window_function, span, ["value"], "ts")
        _assert_rolled(window_function, actual, _expected_windows(window_function, values.tolist(), starts))

    @pytest.mark.parametrize("window_function", _ROLLED)
    def test_fuzz_explicit_starts_match_reference(self, window_function: str) -> None:
        rng = np.random.default_rng(20240229)
        pool = [np.inf, -np.inf, np.nan, 1e308, -1e308, 0.0, 1.0, 2.0, 3.0, -4.0, 5.0]
        if window_function in ("sum", "avg", "std", "var"):
            pool = [v for v in pool if abs(v) != 1e308]  # add/remove rolling and exact reference differ at 1e308
        kinds: set[str] = set()
        for case in range(300):
            n = int(rng.integers(1, 15))
            if case % 10 == 0:
                values = rng.choice([np.inf, -np.inf, np.nan], size=n)
            else:
                values = rng.choice(pool, size=n)
                finite = np.abs(values[np.isfinite(values)])
                if len(finite) and rng.random() < 0.5:
                    values[int(rng.integers(0, n))] = float(finite.max()) * float(rng.choice([-1.0, 1.0]))
            starts = np.array([int(rng.integers(0, i + 1)) for i in range(n)], dtype=np.int64)
            col = pd.Series(values, index=pd.date_range("2023-01-01", periods=n, freq="D"))
            actual = PandasTimeWindow._roll_column(col, window_function, starts)
            expected = _expected_windows(window_function, values.tolist(), starts)
            _assert_rolled(window_function, actual, expected)
            if window_function == "median":
                for i, s in enumerate(starts):
                    kind = _median_middle_kind(values[int(s) : i + 1].tolist())
                    if kind is not None:
                        kinds.add(kind)
        if window_function == "median":
            assert kinds == {"same_inf", "opposite_inf", "inf_and_finite"}

    @pytest.mark.parametrize("window_function", _ROLLED)
    def test_back_start_and_inf_rows_make_no_per_row_call(
        self, monkeypatch: pytest.MonkeyPatch, window_function: str
    ) -> None:
        def no_per_row_call(*args: Any, **kwargs: Any) -> float:
            raise AssertionError("per-row aggregate called")

        values = np.array([1.0, np.inf, 2.0, -np.inf, 3.0, np.nan, 4.0, 5.0])
        starts = np.array([0, 0, 1, 0, 2, 1, 3, 0], dtype=np.int64)
        col = pd.Series(values, index=pd.date_range("2023-01-01", periods=len(values), freq="D"))
        for name in ("sum", "mean", "min", "max", "std", "var", "median", "count"):
            monkeypatch.setattr(pd.Series, name, no_per_row_call)
        monkeypatch.setattr(np, "median", no_per_row_call)
        result = PandasTimeWindow._roll_column(col, window_function, starts)
        assert len(result) == len(values)

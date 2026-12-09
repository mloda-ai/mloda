"""Conformance suite for BaseFilterEngine implementations, run through a framework adapter."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda._testing.compute_framework.host import ComputeFrameworkSuite
from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.optional_dependency import require
from mloda.user import Feature, FilterType, SingleFilter

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = [
    "DATE_DATA",
    "DECIMAL_DATA",
    "EXPECTED_IDS_MAX",
    "EXPECTED_IDS_MIN",
    "EXPECTED_IDS_RANGE_EXCLUSIVE",
    "FilterEngineSuite",
    "GAP_KINDS",
    "MAX_BOUND",
    "MIN_BOUND",
    "NAIVE_TIME_DATA",
    "NON_COLLECTION_VALUES",
    "NULLABLE_DATA",
    "RANGE_MAX",
    "RANGE_MIN",
    "SAMPLE_DATA",
    "TEXT_DATE_DATA",
    "TIME_DATA",
    "gap_value",
]

# Zero-arg factories so a fresh generator is produced per test run.
NON_COLLECTION_VALUES: list[Any] = [
    pytest.param(lambda: "active", id="str"),
    pytest.param(lambda: b"active", id="bytes"),
    pytest.param(lambda: None, id="none"),
    pytest.param(lambda: 5, id="int"),
    pytest.param(lambda: range(2), id="range"),
    pytest.param(lambda: (v for v in ["active"]), id="generator"),
    pytest.param(lambda: {"active": 1}.keys(), id="dict_keys"),
    pytest.param(lambda: {"active": 1}, id="dict"),
]

SAMPLE_DATA = TypedTestData(
    {
        "id": (DataType.INT64, [1, 2, 3, 4, 5]),
        "age": (DataType.INT64, [25, 30, 35, 40, 45]),
        "name": (DataType.STRING, ["Alice", "Bob", "Charlie", "David", "Eve"]),
        "category": (DataType.STRING, ["A", "B", "A", "C", "B"]),
    }
)

NULLABLE_DATA = TypedTestData(
    {
        "id": (DataType.INT64, [1, 2, 3, 4, 5]),
        "category": (DataType.STRING, ["A", None, "B", None, "C"]),
        "score": (DataType.INT64, [1, None, 2, None, 3]),
        "ratio": (DataType.DOUBLE, [1.0, float("nan"), 2.0, None, 3.0]),
    }
)

DECIMAL_DATA = TypedTestData({"d": (DataType.DECIMAL, [Decimal("12.34"), Decimal("5.50"), Decimal("99.99"), None])})

TIME_DATA = TypedTestData(
    {
        "id": (DataType.INT64, [1, 2, 3, 4, 5, 6]),
        "ts": (DataType.TIMESTAMP_MICROS_TZ, [datetime(2023, 1, day, tzinfo=UTC) for day in range(1, 7)]),
    }
)

NAIVE_TIME_DATA = TypedTestData(
    {
        "id": (DataType.INT64, [1, 2, 3, 4, 5, 6]),
        "ts": (DataType.TIMESTAMP_MICROS, [datetime(2023, 1, day) for day in range(1, 7)]),
    }
)

DATE_DATA = TypedTestData(
    {
        "id": (DataType.INT64, [1, 2, 3, 4, 5, 6]),
        "d": (DataType.DATE, [date(2023, 1, day) for day in range(1, 7)]),
    }
)

TEXT_DATE_DATA = TypedTestData(
    {
        "id": (DataType.INT64, [1, 2, 3, 4, 5, 6]),
        "d": (DataType.STRING, [f"2023-01-0{day}" for day in range(1, 7)]),
    }
)

GAP_KINDS = ["none", "nan", "pd_na", "pandas_nat", "numpy_nat", "numpy_nat_day"]


def gap_value(kind: str) -> Any:
    """A gap bound by name: None, NaN, pd.NA, pandas NaT, numpy NaT or day-unit numpy NaT, built lazily so optional imports stay optional."""
    if kind == "none":
        return None
    if kind == "nan":
        return float("nan")
    if kind == "pd_na":
        return pytest.importorskip("pandas").NA
    if kind == "pandas_nat":
        return pytest.importorskip("pandas").NaT
    if kind == "numpy_nat_day":
        return pytest.importorskip("numpy").datetime64("NaT", "D")
    return pytest.importorskip("numpy").datetime64("NaT")


RANGE_MIN = datetime(2023, 1, 2, tzinfo=UTC)
RANGE_MAX = datetime(2023, 1, 5, tzinfo=UTC)
EXPECTED_IDS_RANGE_EXCLUSIVE: list[int] = [2, 3, 4]

MIN_BOUND = datetime(2023, 1, 4, tzinfo=UTC)
EXPECTED_IDS_MIN: list[int] = [4, 5, 6]

MAX_BOUND = datetime(2023, 1, 3, tzinfo=UTC)
EXPECTED_IDS_MAX: list[int] = [1, 2, 3]


_BERLIN = ZoneInfo("Europe/Berlin")
_PLUS2 = timezone(timedelta(hours=2))
_ZONED_FILTER_CASES: list[tuple[str, str, str, tzinfo | None]] = [
    ("filter_berlin_utc_bound", "us", "Europe/Berlin", None),
    ("filter_berlin_same_zone_bound", "us", "Europe/Berlin", _BERLIN),
    ("filter_plus2_utc_bound", "us", "+02:00", None),
    ("filter_plus2_same_zone_bound", "us", "+02:00", _PLUS2),
    ("filter_ms_utc_bound", "ms", "UTC", None),
    ("filter_ns_utc_bound", "ns", "UTC", None),
]
_FILTER_KINDS = ["range", "min", "max", "equal", "categorical_inclusion"]
# 02:30 on 2025-10-26 in Berlin happens twice; a fold-0 bound is 00:30Z, the column holds the later 01:30Z.
_DST_BOUND = datetime(2025, 10, 26, 2, 30, tzinfo=_BERLIN)
_DST_INSTANT = datetime(2025, 10, 26, 1, 30, tzinfo=UTC)


class FilterEngineSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of the filter engine of the host's compute framework."""

    aspect = "filter"
    case_ids = frozenset(c[0] for c in _ZONED_FILTER_CASES) | {"filter_dst"}
    temporal_case_limits = {
        "filter_berlin_same_zone_bound": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "filter_berlin_utc_bound": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "filter_plus2_same_zone_bound": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "filter_plus2_utc_bound": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "filter_dst": frozenset({TemporalLimit.NON_UTC_ZONES}),
        "filter_ms_utc_bound": frozenset({TemporalLimit.TIMESTAMP_UNITS}),
        "filter_ns_utc_bound": frozenset({TemporalLimit.NANOSECOND_TIMESTAMPS}),
    }

    @pytest.fixture
    def filter_engine(self, framework: type[ComputeFramework]) -> Any:
        return framework.filter_engine()

    @pytest.fixture
    def sample_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "sample", SAMPLE_DATA)

    @pytest.fixture
    def nullable_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "nullable", NULLABLE_DATA)

    @pytest.fixture
    def decimal_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "decimal", DECIMAL_DATA)

    @pytest.fixture
    def time_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "time", TIME_DATA)

    @pytest.fixture
    def naive_time_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "naive_time", NAIVE_TIME_DATA)

    @pytest.fixture
    def text_date_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "text_date", TEXT_DATE_DATA)

    @pytest.fixture
    def date_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "date", DATE_DATA)

    @pytest.fixture
    def dict_text_date_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "dict_text_date", TEXT_DATE_DATA)

    def arrow_types(self, name: str) -> Mapping[str, pa.DataType] | None:
        pa = require("pyarrow", "building test tables")
        if name == "decimal":
            return {"d": pa.decimal128(10, 2)}
        if name == "dict_text_date":
            return {"d": pa.dictionary(pa.int32(), pa.string())}
        return None

    def per_filter_frame(self, adapter: FrameworkAdapter, frame: Any) -> Any:
        """The frame the do_* methods receive; identity unless the engine runs them on another frame."""
        return frame

    def apply_filters_names(self) -> list[str]:
        return ["age", "category"]

    def decimal_dtype(self, adapter: FrameworkAdapter, result: Any) -> Any:
        return adapter.column_type(result, "d")

    def _assert_values_equal(self, actual: list[Any], expected: list[Any]) -> None:
        """Assert values are equal regardless of order."""
        assert sorted(actual) == sorted(expected)

    def test_do_range_filter(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test range filter with min and max values."""
        feature = Feature("age")
        filter_type = FilterType.RANGE
        parameter = {"min": 30, "max": 40, "max_exclusive": False}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_range_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 3
        self._assert_values_equal(self.column_values(adapter, result, "age"), [30, 35, 40])
        self._assert_values_equal(self.column_values(adapter, result, "id"), [2, 3, 4])

    def test_do_range_filter_exclusive(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test range filter with exclusive max value."""
        feature = Feature("age")
        filter_type = FilterType.RANGE
        parameter = {"min": 30, "max": 40, "max_exclusive": True}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_range_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 2
        self._assert_values_equal(self.column_values(adapter, result, "age"), [30, 35])
        self._assert_values_equal(self.column_values(adapter, result, "id"), [2, 3])

    def test_do_min_filter(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test min filter."""
        feature = Feature("age")
        filter_type = FilterType.MIN
        parameter = {"value": 40}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_min_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 2
        self._assert_values_equal(self.column_values(adapter, result, "age"), [40, 45])
        self._assert_values_equal(self.column_values(adapter, result, "id"), [4, 5])

    def test_do_min_filter_drops_null_or_nan_rows(
        self, filter_engine: Any, adapter: FrameworkAdapter, nullable_data: Any
    ) -> None:
        single_filter = SingleFilter(Feature("ratio"), FilterType.MIN, {"value": 2.0})

        result = filter_engine.do_min_filter(self.per_filter_frame(adapter, nullable_data), single_filter)

        assert self.row_count(adapter, result) == 2
        self._assert_values_equal(self.column_values(adapter, result, "id"), [3, 5])

    def test_do_max_filter(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test max filter."""
        feature = Feature("age")
        filter_type = FilterType.MAX
        parameter = {"value": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_max_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 2
        self._assert_values_equal(self.column_values(adapter, result, "age"), [25, 30])
        self._assert_values_equal(self.column_values(adapter, result, "id"), [1, 2])

    @pytest.mark.parametrize(
        ("max_exclusive", "expected_ages", "expected_ids"),
        [
            pytest.param(True, [25, 30], [1, 2], id="exclusive"),
            pytest.param(False, [25, 30, 35], [1, 2, 3], id="inclusive"),
        ],
    )
    def test_do_max_filter_with_tuple(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        sample_data: Any,
        max_exclusive: bool,
        expected_ages: list[int],
        expected_ids: list[int],
    ) -> None:
        """Test max filter with tuple parameter."""
        feature = Feature("age")
        filter_type = FilterType.MAX
        parameter = {"max": 35, "max_exclusive": max_exclusive}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_max_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == len(expected_ages)
        self._assert_values_equal(self.column_values(adapter, result, "age"), expected_ages)
        self._assert_values_equal(self.column_values(adapter, result, "id"), expected_ids)

    def test_do_equal_filter(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test equal filter."""
        feature = Feature("age")
        filter_type = FilterType.EQUAL
        parameter = {"value": 35}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_equal_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 1
        assert self.column_values(adapter, result, "age")[0] == 35
        assert self.column_values(adapter, result, "id")[0] == 3

    def test_do_regex_filter(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test regex filter."""
        feature = Feature("name")
        filter_type = FilterType.REGEX
        parameter = {"value": "^A"}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_regex_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 1
        assert self.column_values(adapter, result, "name")[0] == "Alice"
        assert self.column_values(adapter, result, "id")[0] == 1

    def test_do_regex_filter_is_unanchored(
        self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any
    ) -> None:
        """REGEX filter must use unanchored (substring / re.search) semantics.

        The pattern ``"li"`` appears inside ``"Alice"`` and ``"Charlie"`` but neither
        name STARTS with ``"li"``. With unanchored matching (the contract shared by all
        compute frameworks) exactly those two rows survive. Anchored matching
        (``Series.str.match`` / ``re.match``) would return 0 rows.
        """
        feature = Feature("name")
        filter_type = FilterType.REGEX
        parameter = {"value": "li"}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_regex_filter(self.per_filter_frame(adapter, sample_data), single_filter)

        assert self.row_count(adapter, result) == 2
        self._assert_values_equal(self.column_values(adapter, result, "name"), ["Alice", "Charlie"])
        self._assert_values_equal(self.column_values(adapter, result, "id"), [1, 3])

    def test_do_categorical_inclusion_filter(
        self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any
    ) -> None:
        """Test categorical inclusion filter."""
        feature = Feature("category")
        filter_type = FilterType.CATEGORICAL_INCLUSION
        parameter = {"values": ["A", "B"]}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, sample_data), single_filter
        )

        assert self.row_count(adapter, result) == 4
        assert set(self.column_values(adapter, result, "category")) == {"A", "B"}
        assert set(self.column_values(adapter, result, "id")) == {1, 2, 3, 5}

    @pytest.mark.parametrize("make_values", NON_COLLECTION_VALUES)
    def test_do_categorical_inclusion_rejects_non_collection_values(
        self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any, make_values: Any
    ) -> None:
        """Building the SingleFilter raises, so no engine ever filters on a non-collection values."""
        with pytest.raises(TypeError, match="list, tuple, set or frozenset"):
            single_filter = SingleFilter(
                Feature("category"), FilterType.CATEGORICAL_INCLUSION, {"values": make_values()}
            )
            filter_engine.do_categorical_inclusion_filter(self.per_filter_frame(adapter, sample_data), single_filter)

    def test_do_categorical_inclusion_empty_values(
        self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any
    ) -> None:
        """An empty allowed-values list must yield an empty result across all frameworks."""
        feature = Feature("category")
        filter_type = FilterType.CATEGORICAL_INCLUSION
        parameter: dict[str, Any] = {"values": []}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, sample_data), single_filter
        )

        assert self.row_count(adapter, result) == 0

    @pytest.mark.parametrize(
        ("column", "values"),
        [
            pytest.param("category", ["A", None], id="string_category"),
            pytest.param("score", [1, None], id="numeric_score"),
            pytest.param("ratio", [1.0, None], id="float_ratio"),
            pytest.param("ratio", [1.0, float("nan")], id="float_ratio_nan"),
            pytest.param("score", lambda: [1, gap_value("pd_na")], id="numeric_score_pd_na"),
            pytest.param("score", lambda: [1, gap_value("pandas_nat")], id="numeric_score_pandas_nat"),
            pytest.param("ratio", lambda: [1.0, gap_value("pd_na")], id="float_ratio_pd_na"),
        ],
    )
    def test_do_categorical_inclusion_keeps_null_when_none_present(
        self, filter_engine: Any, adapter: FrameworkAdapter, nullable_data: Any, column: str, values: Any
    ) -> None:
        """When a gap (None, NaN, pd.NA, NaT) is in the allowed-values list, null rows must be KEPT."""
        values = values() if callable(values) else values
        feature = Feature(column)
        filter_type = FilterType.CATEGORICAL_INCLUSION
        parameter = {"values": values}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, nullable_data), single_filter
        )

        assert self.row_count(adapter, result) == 3
        self._assert_values_equal(self.column_values(adapter, result, "id"), [1, 2, 4])

    @pytest.mark.parametrize(
        ("column", "values"),
        [
            pytest.param("category", ["A"], id="string_category"),
            pytest.param("score", [1], id="numeric_score"),
        ],
    )
    def test_do_categorical_inclusion_drops_null_when_none_absent(
        self, filter_engine: Any, adapter: FrameworkAdapter, nullable_data: Any, column: str, values: list[Any]
    ) -> None:
        """When None is absent from the allowed-values list, null rows must be DROPPED."""
        feature = Feature(column)
        filter_type = FilterType.CATEGORICAL_INCLUSION
        parameter = {"values": values}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, nullable_data), single_filter
        )

        assert self.row_count(adapter, result) == 1
        self._assert_values_equal(self.column_values(adapter, result, "id"), [1])

    @pytest.mark.parametrize(
        ("column", "values"),
        [
            pytest.param("category", [None], id="string_category"),
            pytest.param("score", [None], id="numeric_score"),
            pytest.param("ratio", [None], id="float_ratio"),
            pytest.param("score", lambda: [gap_value("pd_na")], id="numeric_score_pd_na"),
            pytest.param("score", lambda: [gap_value("pandas_nat")], id="numeric_score_pandas_nat"),
            pytest.param("score", lambda: [gap_value("numpy_nat")], id="numeric_score_numpy_nat"),
            pytest.param("ratio", lambda: [gap_value("pd_na")], id="float_ratio_pd_na"),
        ],
    )
    def test_do_categorical_inclusion_only_none_keeps_only_nulls(
        self, filter_engine: Any, adapter: FrameworkAdapter, nullable_data: Any, column: str, values: Any
    ) -> None:
        """An allowed-values list of only gaps (None, pd.NA, NaT) keeps exactly the null rows."""
        values = values() if callable(values) else values
        feature = Feature(column)
        filter_type = FilterType.CATEGORICAL_INCLUSION
        parameter = {"values": values}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, nullable_data), single_filter
        )

        assert self.row_count(adapter, result) == 2
        self._assert_values_equal(self.column_values(adapter, result, "id"), [2, 4])

    def test_apply_filters(self, filter_engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        """Test applying multiple filters."""
        feature = Feature("age")
        filters = [
            SingleFilter(feature, FilterType.MIN, {"value": 30}),
            SingleFilter(Feature("category"), FilterType.EQUAL, {"value": "A"}),
        ]

        names = self.apply_filters_names()

        class MockFeatureSet:
            def __init__(self, filters: Any) -> None:
                self.filters = filters
                self.link_index_columns: frozenset[str] = frozenset()

            def get_all_names(self) -> Any:
                return names

        feature_set = MockFeatureSet(filters)

        result = filter_engine.apply_filters(sample_data, feature_set)

        assert self.row_count(adapter, result) == 1
        assert self.column_values(adapter, result, "age")[0] == 35
        assert self.column_values(adapter, result, "category")[0] == "A"
        assert self.column_values(adapter, result, "id")[0] == 3

    def test_final_filters(self, filter_engine: Any) -> None:
        """Test that final_filters returns True."""
        assert filter_engine.final_filters() is True

    @pytest.mark.parametrize(
        ("filter_type", "column", "parameter", "match"),
        [
            pytest.param(
                FilterType.RANGE, "age", {"min": 30}, "Filter parameter .* not supported", id="range_missing_max"
            ),
            pytest.param(
                FilterType.MIN, "age", {"invalid": 30}, "Filter parameter 'value' not found", id="min_missing_value"
            ),
            pytest.param(
                FilterType.MIN, "age", {"min": 30}, "Filter parameter 'value' not found", id="min_rejects_min_key"
            ),
            pytest.param(
                FilterType.EQUAL, "age", {"invalid": 30}, "Filter parameter 'value' not found", id="equal_missing_value"
            ),
            pytest.param(
                FilterType.REGEX,
                "name",
                {"invalid": "^A"},
                "Filter parameter 'value' not found",
                id="regex_missing_value",
            ),
            pytest.param(
                FilterType.CATEGORICAL_INCLUSION,
                "category",
                {"invalid": ["A", "B"]},
                "Filter parameter 'values' not found",
                id="categorical_inclusion_missing_values",
            ),
            pytest.param(
                FilterType.MAX, "age", {"invalid": 30}, "No valid filter parameter found", id="max_invalid_parameters"
            ),
            pytest.param(
                FilterType.MAX,
                "age",
                {"min": 20, "max": 30},
                "Filter parameter .* not supported as max filter",
                id="max_with_min_parameter",
            ),
        ],
    )
    def test_do_filter_rejects_invalid_parameters(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        sample_data: Any,
        filter_type: FilterType,
        column: str,
        parameter: dict[str, Any],
        match: str,
    ) -> None:
        single_filter = SingleFilter(Feature(column), filter_type, parameter)

        with pytest.raises(ValueError, match=match):
            filter_engine.do_filter(self.per_filter_frame(adapter, sample_data), single_filter)

    def test_min_filter_decimal(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        decimal_data: Any,
    ) -> None:
        single_filter = SingleFilter(Feature("d"), FilterType.MIN, {"value": Decimal("12.34")})

        result = filter_engine.do_min_filter(self.per_filter_frame(adapter, decimal_data), single_filter)

        values = self.column_values(adapter, result, "d")
        assert values == [Decimal("12.34"), Decimal("99.99")]
        assert all(isinstance(value, Decimal) for value in values)
        assert self.decimal_dtype(adapter, result) == self.decimal_dtype(adapter, decimal_data)

    def test_categorical_inclusion_decimal(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        decimal_data: Any,
    ) -> None:
        single_filter = SingleFilter(
            Feature("d"), FilterType.CATEGORICAL_INCLUSION, {"values": [Decimal("12.34"), Decimal("5.50")]}
        )

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, decimal_data), single_filter
        )

        values = self.column_values(adapter, result, "d")
        assert values == [Decimal("12.34"), Decimal("5.50")]
        assert all(isinstance(value, Decimal) for value in values)
        assert self.decimal_dtype(adapter, result) == self.decimal_dtype(adapter, decimal_data)

    def test_categorical_inclusion_decimal_unrepresentable_values_match_nothing(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        decimal_data: Any,
    ) -> None:
        """Values that do not survive a round-trip cast to the column's precision/scale must match nothing."""
        single_filter = SingleFilter(
            Feature("d"),
            FilterType.CATEGORICAL_INCLUSION,
            {"values": [Decimal("12.345"), Decimal("99999999999.99")]},
        )

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, decimal_data), single_filter
        )

        assert self.column_values(adapter, result, "d") == []
        assert self.decimal_dtype(adapter, result) == self.decimal_dtype(adapter, decimal_data)

    def test_categorical_inclusion_decimal_with_null(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        decimal_data: Any,
    ) -> None:
        single_filter = SingleFilter(
            Feature("d"), FilterType.CATEGORICAL_INCLUSION, {"values": [Decimal("12.34"), None]}
        )

        result = filter_engine.do_categorical_inclusion_filter(
            self.per_filter_frame(adapter, decimal_data), single_filter
        )

        values = self.column_values(adapter, result, "d")
        assert values == [Decimal("12.34"), None]
        assert self.decimal_dtype(adapter, result) == self.decimal_dtype(adapter, decimal_data)

    @staticmethod
    def _temporal_filter(kind: str, aware: bool, zone: tzinfo | None = None, as_text: bool = False) -> SingleFilter:
        def bound(value: datetime) -> Any:
            moved = value.astimezone(zone) if zone is not None else value if aware else value.replace(tzinfo=None)
            return moved.isoformat() if as_text else moved

        day3 = datetime(2023, 1, 3, tzinfo=UTC)
        parameters: dict[str, tuple[FilterType, dict[str, Any]]] = {
            "range": (FilterType.RANGE, {"min": bound(RANGE_MIN), "max": bound(RANGE_MAX), "max_exclusive": True}),
            "min": (FilterType.MIN, {"value": bound(MIN_BOUND)}),
            "max": (FilterType.MAX, {"value": bound(MAX_BOUND)}),
            "equal": (FilterType.EQUAL, {"value": bound(day3)}),
            "categorical_inclusion": (
                FilterType.CATEGORICAL_INCLUSION,
                {"values": [bound(datetime(2023, 1, 2, tzinfo=UTC)), bound(datetime(2023, 1, 4, tzinfo=UTC))]},
            ),
        }
        filter_type, parameter = parameters[kind]
        return SingleFilter(Feature("ts"), filter_type, parameter)

    @pytest.mark.parametrize("as_text", [False, True], ids=["datetime", "text"])
    @pytest.mark.parametrize("kind", ["range", "min", "max", "equal", "categorical_inclusion"])
    @pytest.mark.parametrize(
        "column_aware", [True, False], ids=["aware_column_naive_bound", "naive_column_aware_bound"]
    )
    def test_do_filter_rejects_mismatched_timezone_awareness(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        time_data: Any,
        naive_time_data: Any,
        kind: str,
        column_aware: bool,
        as_text: bool,
    ) -> None:
        frame = time_data if column_aware else naive_time_data
        single_filter = self._temporal_filter(kind, aware=not column_aware, as_text=as_text)

        with pytest.raises(ValueError, match="incompatible timezone awareness"):
            filter_engine.do_filter(self.per_filter_frame(adapter, frame), single_filter)

    def test_do_filter_rejects_mismatched_datetime_after_matching_and_none(
        self, filter_engine: Any, adapter: FrameworkAdapter, time_data: Any
    ) -> None:
        values = [datetime(2023, 1, 2, tzinfo=UTC), None, datetime(2023, 1, 4)]
        single_filter = SingleFilter(Feature("ts"), FilterType.CATEGORICAL_INCLUSION, {"values": values})

        with pytest.raises(ValueError, match="incompatible timezone awareness"):
            filter_engine.do_filter(self.per_filter_frame(adapter, time_data), single_filter)

    @pytest.mark.parametrize("kind", ["range", "min", "max", "equal", "categorical_inclusion"])
    @pytest.mark.parametrize("unit", ["us", "D"])
    def test_do_filter_rejects_naive_numpy_bound_on_aware_column(
        self, filter_engine: Any, adapter: FrameworkAdapter, time_data: Any, kind: str, unit: str
    ) -> None:
        np = pytest.importorskip("numpy")
        suffix = "T00:00:00" if unit == "us" else ""
        day2, day3, day4 = (np.datetime64(f"2023-01-0{day}{suffix}", unit) for day in (2, 3, 4))
        assert day3.dtype == np.dtype(f"datetime64[{unit}]")
        parameters: dict[str, tuple[FilterType, dict[str, Any]]] = {
            "range": (FilterType.RANGE, {"min": day2, "max": day4, "max_exclusive": True}),
            "min": (FilterType.MIN, {"value": day3}),
            "max": (FilterType.MAX, {"value": day3}),
            "equal": (FilterType.EQUAL, {"value": day3}),
            "categorical_inclusion": (FilterType.CATEGORICAL_INCLUSION, {"values": [day2, day4]}),
        }
        filter_type, parameter = parameters[kind]

        with pytest.raises(ValueError, match="incompatible timezone awareness"):
            filter_engine.do_filter(
                self.per_filter_frame(adapter, time_data), SingleFilter(Feature("ts"), filter_type, parameter)
            )

    @pytest.mark.parametrize(
        ("filter_type", "days", "expected_ids"),
        [
            (FilterType.MIN, ["2023-01-03"], [3, 4, 5, 6]),
            (FilterType.EQUAL, ["2023-01-03"], [3]),
            (FilterType.CATEGORICAL_INCLUSION, ["2023-01-02", "2023-01-04"], [2, 4]),
            (FilterType.CATEGORICAL_INCLUSION, ["NaT", "2023-01-02"], [2]),
        ],
        ids=["min", "equal", "categorical_inclusion", "categorical_inclusion_nat"],
    )
    def test_do_filter_day_unit_numpy_bound_on_naive_timestamp_is_midnight(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        naive_time_data: Any,
        filter_type: FilterType,
        days: list[str],
        expected_ids: list[int],
    ) -> None:
        """A day-unit numpy bound on a naive timestamp column is a wall time at midnight, not a date."""
        np = pytest.importorskip("numpy")
        bounds = [np.datetime64(day, "D") for day in days]
        parameter = {"values": bounds} if filter_type == FilterType.CATEGORICAL_INCLUSION else {"value": bounds[0]}
        single_filter = SingleFilter(Feature("ts"), filter_type, parameter)

        result = filter_engine.do_filter(self.per_filter_frame(adapter, naive_time_data), single_filter)

        assert sorted(self.column_values(adapter, result, "id")) == expected_ids

    @pytest.mark.parametrize(
        ("filter_type", "days", "expected_ids"),
        [
            (FilterType.MIN, ["2023-01-03"], [3, 4, 5, 6]),
            (FilterType.EQUAL, ["2023-01-03"], [3]),
            (FilterType.CATEGORICAL_INCLUSION, ["2023-01-02", "2023-01-04"], [2, 4]),
        ],
        ids=["min", "equal", "categorical_inclusion"],
    )
    def test_do_filter_day_unit_numpy_bound_on_date_column(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        date_data: Any,
        filter_type: FilterType,
        days: list[str],
        expected_ids: list[int],
    ) -> None:
        """A day-unit numpy bound on a date column is a date."""
        np = pytest.importorskip("numpy")
        bounds = [np.datetime64(day) for day in days]
        parameter = {"values": bounds} if filter_type == FilterType.CATEGORICAL_INCLUSION else {"value": bounds[0]}
        single_filter = SingleFilter(Feature("d"), filter_type, parameter)

        result = filter_engine.do_filter(self.per_filter_frame(adapter, date_data), single_filter)

        assert sorted(self.column_values(adapter, result, "id")) == expected_ids

    @pytest.mark.parametrize(
        ("kind", "expected_ids"),
        [
            ("range", EXPECTED_IDS_RANGE_EXCLUSIVE),
            ("min", EXPECTED_IDS_MIN),
            ("max", EXPECTED_IDS_MAX),
            ("equal", [3]),
            ("categorical_inclusion", [2, 4]),
        ],
    )
    @pytest.mark.parametrize("column_aware", [True, False], ids=["both_aware", "both_naive"])
    @pytest.mark.parametrize("as_text", [False, True], ids=["datetime", "text"])
    def test_do_filter_matching_timezone_awareness_returns_rows(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        time_data: Any,
        naive_time_data: Any,
        kind: str,
        expected_ids: list[int],
        column_aware: bool,
        as_text: bool,
    ) -> None:
        frame = time_data if column_aware else naive_time_data
        single_filter = self._temporal_filter(kind, aware=column_aware, as_text=as_text)

        result = filter_engine.do_filter(self.per_filter_frame(adapter, frame), single_filter)

        assert sorted(self.column_values(adapter, result, "id")) == expected_ids

    @pytest.mark.parametrize(
        ("filter_type", "parameter", "expected_ids"),
        [
            pytest.param(FilterType.MIN, {"value": date(2023, 1, 4)}, [4, 5, 6], id="min"),
            pytest.param(FilterType.EQUAL, {"value": date(2023, 1, 3)}, [3], id="equal"),
            pytest.param(FilterType.MIN, {"value": "2023-01-04"}, [4, 5, 6], id="min_text"),
            pytest.param(FilterType.EQUAL, {"value": "2023-01-03"}, [3], id="equal_text"),
            pytest.param(
                FilterType.CATEGORICAL_INCLUSION,
                {"values": [date(2023, 1, 2), date(2023, 1, 4)]},
                [2, 4],
                id="categorical_inclusion",
            ),
        ],
    )
    def test_do_filter_date_bound(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        date_data: Any,
        filter_type: FilterType,
        parameter: dict[str, Any],
        expected_ids: list[int],
    ) -> None:
        single_filter = SingleFilter(Feature("d"), filter_type, parameter)

        result = filter_engine.do_filter(self.per_filter_frame(adapter, date_data), single_filter)

        assert sorted(self.column_values(adapter, result, "id")) == expected_ids

    @pytest.mark.parametrize("as_text", [False, True], ids=["datetime", "text"])
    @pytest.mark.parametrize("kind", _FILTER_KINDS)
    @pytest.mark.parametrize(
        ("case_id", "unit", "zone_name", "bound_zone"), _ZONED_FILTER_CASES, ids=[c[0] for c in _ZONED_FILTER_CASES]
    )
    def test_do_filter_compares_aware_instants_across_zones(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        case_id: str,
        unit: str,
        zone_name: str,
        bound_zone: tzinfo | None,
        kind: str,
        as_text: bool,
    ) -> None:
        """An aware column in any zone or unit filters by instant; a declared case raises at the build."""
        pa = require("pyarrow", "building zoned filter columns")
        days = [datetime(2023, 1, day, tzinfo=UTC) for day in range(1, 7)]
        table = pa.table({"id": [1, 2, 3, 4, 5, 6], "ts": pa.array(days, pa.timestamp(unit, tz=zone_name))})
        if self.is_unsupported(case_id):
            with pytest.raises(self.unsupported_error_types()) as raised:
                adapter.from_arrow(table)
            assert "'ts'" in str(raised.value)
            return
        frame = adapter.from_arrow(table)
        expected = {
            "range": EXPECTED_IDS_RANGE_EXCLUSIVE,
            "min": EXPECTED_IDS_MIN,
            "max": EXPECTED_IDS_MAX,
            "equal": [3],
            "categorical_inclusion": [2, 4],
        }[kind]

        result = filter_engine.do_filter(
            self.per_filter_frame(adapter, frame),
            self._temporal_filter(kind, aware=True, zone=bound_zone, as_text=as_text),
        )

        assert sorted(self.column_values(adapter, result, "id")) == expected

    @pytest.mark.parametrize(
        ("kind", "expected_ids"), [("equal", []), ("categorical_inclusion", []), ("max", []), ("min", [1])]
    )
    def test_do_filter_compares_the_repeated_dst_hour_by_instant(
        self, filter_engine: Any, adapter: FrameworkAdapter, kind: str, expected_ids: list[int]
    ) -> None:
        """A Berlin 02:30 CET column value is not the fold-0 02:30 CEST bound; a declared case raises at the build."""
        pa = require("pyarrow", "building zoned filter columns")
        table = pa.table({"id": [1], "ts": pa.array([_DST_INSTANT], pa.timestamp("us", tz="Europe/Berlin"))})
        if self.is_unsupported("filter_dst"):
            with pytest.raises(self.unsupported_error_types()) as raised:
                adapter.from_arrow(table)
            assert "'ts'" in str(raised.value)
            return
        frame = adapter.from_arrow(table)
        parameters: dict[str, tuple[FilterType, dict[str, Any]]] = {
            "equal": (FilterType.EQUAL, {"value": _DST_BOUND}),
            "categorical_inclusion": (FilterType.CATEGORICAL_INCLUSION, {"values": [_DST_BOUND]}),
            "max": (FilterType.MAX, {"value": _DST_BOUND}),
            "min": (FilterType.MIN, {"value": _DST_BOUND}),
        }
        filter_type, parameter = parameters[kind]

        result = filter_engine.do_filter(
            self.per_filter_frame(adapter, frame), SingleFilter(Feature("ts"), filter_type, parameter)
        )

        assert sorted(self.column_values(adapter, result, "id")) == expected_ids

    @pytest.mark.parametrize("as_text", [False, True], ids=["object", "text"])
    @pytest.mark.parametrize("kind", _FILTER_KINDS)
    @pytest.mark.parametrize("column", ["date_column_datetime_bound", "timestamp_column_date_bound"])
    def test_do_filter_rejects_date_vs_timestamp(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        date_data: Any,
        naive_time_data: Any,
        kind: str,
        column: str,
        as_text: bool,
    ) -> None:
        """A date column never compares with a datetime bound, nor a timestamp column with a date bound."""
        bound: Any
        frame, name, bound = (
            (date_data, "d", datetime(2023, 1, 3))
            if column == "date_column_datetime_bound"
            else (naive_time_data, "ts", date(2023, 1, 3))
        )
        if as_text:
            bound = bound.isoformat()
        parameters: dict[str, tuple[FilterType, dict[str, Any]]] = {
            "range": (FilterType.RANGE, {"min": bound, "max": bound, "max_exclusive": False}),
            "min": (FilterType.MIN, {"value": bound}),
            "max": (FilterType.MAX, {"value": bound}),
            "equal": (FilterType.EQUAL, {"value": bound}),
            "categorical_inclusion": (FilterType.CATEGORICAL_INCLUSION, {"values": [bound]}),
        }
        filter_type, parameter = parameters[kind]

        with pytest.raises(TimeValueError, match="date with a timestamp"):
            filter_engine.do_filter(
                self.per_filter_frame(adapter, frame), SingleFilter(Feature(name), filter_type, parameter)
            )

    @pytest.mark.parametrize(
        ("text", "reason"),
        [("2025/06/01", ""), ("yesterday", ""), ("", ""), ("2025-02-30", "date out of range")],
    )
    @pytest.mark.parametrize("column", ["timestamp", "date"])
    def test_do_filter_rejects_malformed_time_text(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        date_data: Any,
        naive_time_data: Any,
        column: str,
        text: str,
        reason: str,
    ) -> None:
        """A bound that is not ISO-8601 time text raises TimeValueError naming the column and parse reason."""
        frame, name = (naive_time_data, "ts") if column == "timestamp" else (date_data, "d")

        with pytest.raises(TimeValueError, match=f"Column '{name}'") as exc_info:
            filter_engine.do_filter(
                self.per_filter_frame(adapter, frame), SingleFilter(Feature(name), FilterType.MIN, {"value": text})
            )
        assert reason in str(exc_info.value)

    def test_do_filter_mixed_text_datetime_and_none_inclusion_filters(
        self, filter_engine: Any, adapter: FrameworkAdapter, naive_time_data: Any
    ) -> None:
        """Text, datetime and None members of one inclusion list match together."""
        values = ["2023-01-02T00:00:00", datetime(2023, 1, 4), None]
        single_filter = SingleFilter(Feature("ts"), FilterType.CATEGORICAL_INCLUSION, {"values": values})

        result = filter_engine.do_filter(self.per_filter_frame(adapter, naive_time_data), single_filter)

        assert sorted(self.column_values(adapter, result, "id")) == [2, 4]

    @staticmethod
    def _text_filter(kind: str, bound: Any, upper: Any = None) -> SingleFilter:
        parameters: dict[str, tuple[FilterType, dict[str, Any]]] = {
            "range": (
                FilterType.RANGE,
                {"min": bound, "max": bound if upper is None else upper, "max_exclusive": False},
            ),
            "min": (FilterType.MIN, {"value": bound}),
            "max": (FilterType.MAX, {"value": bound}),
            "equal": (FilterType.EQUAL, {"value": bound}),
            "categorical_inclusion": (FilterType.CATEGORICAL_INCLUSION, {"values": [bound]}),
        }
        filter_type, parameter = parameters[kind]
        return SingleFilter(Feature("d"), filter_type, parameter)

    @pytest.mark.parametrize("column_kind", ["plain_text", "dictionary_text"])
    @pytest.mark.parametrize("kind", _FILTER_KINDS)
    @pytest.mark.parametrize(
        "bound",
        [date(2023, 1, 3), datetime(2023, 1, 3), "pandas_nat", "numpy_nat", "numpy_nat_day"],
        ids=["date_bound", "datetime_bound", "pandas_nat", "numpy_nat", "numpy_nat_day"],
    )
    def test_do_filter_rejects_temporal_bound_on_text_column(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        text_date_data: Any,
        dict_text_date_data: Any,
        kind: str,
        bound: Any,
        column_kind: str,
    ) -> None:
        """A date, datetime or NaT bound on a plain or dictionary-encoded text column raises TimeValueError."""
        frame = text_date_data if column_kind == "plain_text" else dict_text_date_data
        if bound == "pandas_nat":
            bound = pytest.importorskip("pandas").NaT
        elif bound == "numpy_nat":
            bound = pytest.importorskip("numpy").datetime64("NaT")
        elif bound == "numpy_nat_day":
            bound = pytest.importorskip("numpy").datetime64("NaT", "D")
        single_filter = self._text_filter(kind, bound)

        with pytest.raises(TimeValueError, match="'d'"):
            filter_engine.do_filter(self.per_filter_frame(adapter, frame), single_filter)

    def test_do_filter_rejects_mixed_string_and_date_bound_on_text_column(
        self, filter_engine: Any, adapter: FrameworkAdapter, text_date_data: Any
    ) -> None:
        """A string min does not hide a date max on a text column."""
        single_filter = self._text_filter("range", "2023-01-02", date(2023, 1, 5))

        with pytest.raises(TimeValueError, match="'d'"):
            filter_engine.do_filter(self.per_filter_frame(adapter, text_date_data), single_filter)

    @pytest.mark.parametrize(
        ("filter_type", "parameter", "expected_ids"),
        [
            (FilterType.MIN, {"value": "2023-01-04"}, [4, 5, 6]),
            (FilterType.EQUAL, {"value": "2023-01-03"}, [3]),
            (FilterType.RANGE, {"min": "2023-01-02", "max": "2023-01-05", "max_exclusive": True}, [2, 3, 4]),
        ],
        ids=["min", "equal", "range"],
    )
    def test_do_filter_iso_string_bound_on_text_column_stays_a_text_comparison(
        self,
        filter_engine: Any,
        adapter: FrameworkAdapter,
        text_date_data: Any,
        filter_type: FilterType,
        parameter: dict[str, Any],
        expected_ids: list[int],
    ) -> None:
        result = filter_engine.do_filter(
            self.per_filter_frame(adapter, text_date_data), SingleFilter(Feature("d"), filter_type, parameter)
        )

        assert sorted(self.column_values(adapter, result, "id")) == expected_ids

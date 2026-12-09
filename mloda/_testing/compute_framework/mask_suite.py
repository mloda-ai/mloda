"""Conformance suites for BaseMaskEngine and SqlBaseMaskEngine implementations, run through a framework adapter."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any, ClassVar
from zoneinfo import ZoneInfo

import pytest

from mloda._testing.compute_framework.filter_suite import GAP_KINDS, NON_COLLECTION_VALUES, gap_value
from mloda._testing.compute_framework.host import ComputeFrameworkSuite
from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.optional_dependency import require

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = [
    "DATE_DATA",
    "DECIMAL_DATA",
    "EMPTY_DATA",
    "MaskEngineSuite",
    "NULL_DATA",
    "NULL_TIME_DATA",
    "REPEATED_DST_CASES",
    "SAMPLE_DATA",
    "SqlMaskEngineSuite",
]

SAMPLE_DATA = TypedTestData(
    {
        "status": (DataType.STRING, ["active", "inactive", "active", "inactive"]),
        "value": (DataType.INT64, [10, 20, 30, 40]),
    }
)

EMPTY_DATA = TypedTestData({"status": (DataType.STRING, []), "value": (DataType.INT64, [])})

NULL_DATA = TypedTestData(
    {
        "status": (DataType.STRING, ["active", None, "inactive", None]),
        "value": (DataType.INT64, [10, 20, 30, 40]),
        "score": (DataType.INT64, [1, None, 3, None]),
        "ratio": (DataType.DOUBLE, [1.0, float("nan"), 3.0, None]),
    }
)

NULL_TIME_DATA = TypedTestData(
    {
        "value": (DataType.INT64, [10, 20, 30, 40]),
        "ts": (DataType.TIMESTAMP_MICROS, [datetime(2023, 1, 1), None, datetime(2023, 1, 3), None]),
        "ts_utc": (
            DataType.TIMESTAMP_MICROS_TZ,
            [datetime(2023, 1, 1, tzinfo=UTC), None, datetime(2023, 1, 3, tzinfo=UTC), None],
        ),
        "d": (DataType.DATE, [date(2023, 1, 1), None, date(2023, 1, 3), None]),
    }
)

DECIMAL_DATA = TypedTestData({"d": (DataType.DECIMAL, [Decimal("12.34"), Decimal("5.50"), None])})

DATE_DATA = TypedTestData({"d": (DataType.DATE, [date(2023, 1, 1), date(2023, 1, 2), date(2023, 1, 3)])})


REPEATED_DST_CASES = [
    pytest.param("equal", [False, True, False], id="equal"),
    pytest.param("less_than", [True, False, False], id="less_than"),
    pytest.param("less_equal", [True, True, False], id="less_equal"),
    pytest.param("greater_equal", [False, True, False], id="greater_equal"),
    pytest.param("greater_than", [False, False, False], id="greater_than"),
    pytest.param("is_in", [False, True, False], id="is_in"),
]


def _float32_nan() -> Any:
    return pytest.importorskip("numpy").float32("nan")


def _gap_bound(op: str, gap: str, present: Any, mixed: bool) -> Any:
    def make() -> Any:
        value = gap_value(gap)
        if op == "equal":
            return value
        return [present, value] if mixed else [value]

    return make


_NULL_GAP_CASES: list[Any] = [
    pytest.param(
        op,
        column,
        _gap_bound(op, gap, present, mixed),
        [True, True, False, True] if mixed else [False, True, False, True],
        id=f"{op}-{column}-{gap}{'-mixed' if mixed else ''}",
    )
    for column, present in (
        ("score", 1),
        ("ts", datetime(2023, 1, 1)),
        ("ts_utc", datetime(2023, 1, 1, tzinfo=UTC)),
        ("d", date(2023, 1, 1)),
    )
    for gap in ("pd_na", "pandas_nat", "numpy_nat", "numpy_nat_day")
    for op, mixed in (("equal", False), ("is_in", False), ("is_in", True))
]


class MaskEngineSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of the mask engine of the host's compute framework."""

    aspect = "mask"
    required_hooks: ClassVar[tuple[str, ...]] = ("evaluate_mask", "is_boolean_mask", "select_rows")

    @pytest.fixture
    def engine(self, framework: type[ComputeFramework]) -> Any:
        return framework.mask_engine()

    @pytest.fixture
    def sample_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "sample", SAMPLE_DATA)

    @pytest.fixture
    def empty_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "empty", EMPTY_DATA)

    @pytest.fixture
    def null_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "null", NULL_DATA)

    @pytest.fixture
    def null_time_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "null_time", NULL_TIME_DATA)

    @pytest.fixture
    def decimal_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "decimal", DECIMAL_DATA)

    @pytest.fixture
    def date_data(self, adapter: FrameworkAdapter) -> Any:
        return self.frame(adapter, "date", DATE_DATA)

    def arrow_types(self, name: str) -> Mapping[str, pa.DataType] | None:
        if name == "decimal":
            return {"d": require("pyarrow", "building decimal test tables").decimal128(10, 2)}
        return None

    def evaluate_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> list[bool]:
        raise NotImplementedError

    def is_boolean_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> bool:
        """List-based engines can only check element types, so test_all_true_is_boolean covers them on sample_data."""
        raise NotImplementedError

    def select_rows(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> Any:
        """The native frame of the rows the mask keeps."""
        raise NotImplementedError

    def _selected(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> dict[str, list[Any]]:
        result = self.select_rows(adapter, mask, data)
        return {name: self.column_values(adapter, result, name) for name in adapter.column_names(result)}

    def test_equal(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.equal(sample_data, "status", "active")
        assert self.evaluate_mask(adapter, mask, sample_data) == [True, False, True, False]

    def test_greater_equal(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.greater_equal(sample_data, "value", 20)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, True]

    def test_less_equal(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.less_equal(sample_data, "value", 30)
        assert self.evaluate_mask(adapter, mask, sample_data) == [True, True, True, False]

    def test_less_than(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.less_than(sample_data, "value", 30)
        assert self.evaluate_mask(adapter, mask, sample_data) == [True, True, False, False]

    def test_greater_than(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.greater_than(sample_data, "value", 20)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, False, True, True]

    @pytest.mark.parametrize(
        "values",
        [["active"], ("active",), {"active"}, frozenset({"active"})],
        ids=["list", "tuple", "set", "frozenset"],
    )
    def test_is_in(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        sample_data: Any,
        values: list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any],
    ) -> None:
        mask = engine.is_in(sample_data, "status", values)
        assert self.evaluate_mask(adapter, mask, sample_data) == [True, False, True, False]

    @pytest.mark.parametrize("make_values", NON_COLLECTION_VALUES)
    def test_is_in_rejects_non_collection_values(self, engine: Any, sample_data: Any, make_values: Any) -> None:
        with pytest.raises(TypeError, match="list, tuple, set or frozenset"):
            engine.is_in(sample_data, "status", make_values())

    def test_all_true(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.all_true(sample_data)
        assert self.evaluate_mask(adapter, mask, sample_data) == [True, True, True, True]

    def test_combine_and(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask_min = engine.greater_equal(sample_data, "value", 20)
        mask_max = engine.less_equal(sample_data, "value", 30)
        mask = engine.combine(mask_min, mask_max)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, False]

    def test_range_via_combine(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask_min = engine.greater_equal(sample_data, "value", 15)
        mask_max = engine.less_equal(sample_data, "value", 35)
        mask = engine.combine(mask_min, mask_max)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, False]

    def test_range_exclusive_via_combine(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask_min = engine.greater_equal(sample_data, "value", 15)
        mask_max = engine.less_than(sample_data, "value", 35)
        mask = engine.combine(mask_min, mask_max)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, False]

    def test_between_inclusive(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.between(sample_data, "value", 20, 30)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, False]

    def test_between_min_exclusive(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.between(sample_data, "value", 20, 30, min_exclusive=True)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, False, True, False]

    def test_between_max_exclusive(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.between(sample_data, "value", 20, 30, max_exclusive=True)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, False, False]

    def test_between_both_exclusive(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.between(sample_data, "value", 20, 40, min_exclusive=True, max_exclusive=True)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, False, True, False]

    def test_all_of_empty(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.all_of(sample_data, [])
        assert self.evaluate_mask(adapter, mask, sample_data) == [True, True, True, True]

    def test_all_of_single(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        m = engine.greater_equal(sample_data, "value", 20)
        mask = engine.all_of(sample_data, [m])
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, True]

    def test_all_of_multi(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        m1 = engine.greater_equal(sample_data, "value", 20)
        m2 = engine.less_equal(sample_data, "value", 30)
        mask = engine.all_of(sample_data, [m1, m2])
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, True, True, False]

    @pytest.mark.parametrize("values", [[], (), set(), frozenset()], ids=["list", "tuple", "set", "frozenset"])
    def test_is_in_empty_values_is_all_false(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        sample_data: Any,
        values: list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any],
    ) -> None:
        mask = engine.is_in(sample_data, "status", values)
        assert self.evaluate_mask(adapter, mask, sample_data) == [False, False, False, False]

    @pytest.mark.parametrize("values", [[], (), set(), frozenset()], ids=["list", "tuple", "set", "frozenset"])
    def test_is_in_empty_values_on_empty_data(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        empty_data: Any,
        values: list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any],
    ) -> None:
        mask = engine.is_in(empty_data, "status", values)
        assert self.evaluate_mask(adapter, mask, empty_data) == []

    def test_all_true_is_boolean(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        assert self.is_boolean_mask(adapter, engine.all_true(sample_data), sample_data)

    def test_all_true_on_empty_data_is_boolean(self, engine: Any, adapter: FrameworkAdapter, empty_data: Any) -> None:
        mask = engine.all_true(empty_data)
        assert self.is_boolean_mask(adapter, mask, empty_data)
        assert self.evaluate_mask(adapter, mask, empty_data) == []

    def test_combine_on_empty_data(self, engine: Any, adapter: FrameworkAdapter, empty_data: Any) -> None:
        mask = engine.combine(engine.all_true(empty_data), engine.equal(empty_data, "status", "x"))
        assert self.evaluate_mask(adapter, mask, empty_data) == []

    def test_apply_mask_selects_rows(self, engine: Any, adapter: FrameworkAdapter, sample_data: Any) -> None:
        mask = engine.equal(sample_data, "status", "active")
        assert self._selected(adapter, mask, sample_data) == {"status": ["active", "active"], "value": [10, 30]}

    def test_apply_all_true_on_empty_data_keeps_columns(
        self, engine: Any, adapter: FrameworkAdapter, empty_data: Any
    ) -> None:
        """Selecting with all_true on zero rows must keep every column."""
        assert self._selected(adapter, engine.all_true(empty_data), empty_data) == {"status": [], "value": []}

    @pytest.mark.parametrize("values", [[Decimal("12.34")], {Decimal("12.34")}], ids=["list", "set"])
    def test_is_in_decimal(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        decimal_data: Any,
        values: list[Decimal] | set[Decimal],
    ) -> None:
        mask = engine.is_in(decimal_data, "d", values)
        assert self.evaluate_mask(adapter, mask, decimal_data) == [True, False, False]

    def test_is_in_decimal_unrepresentable_values_match_nothing(
        self, engine: Any, adapter: FrameworkAdapter, decimal_data: Any
    ) -> None:
        mask = engine.is_in(decimal_data, "d", [Decimal("12.345"), Decimal("99999999999.99")])
        assert self.evaluate_mask(adapter, mask, decimal_data) == [False, False, False]

    @pytest.mark.parametrize(
        "method,column,arg,expected_mask",
        [
            pytest.param("equal", "status", None, [False, True, False, True], id="equal-status-none"),
            pytest.param("equal", "score", None, [False, True, False, True], id="equal-score-none"),
            pytest.param("equal", "status", "active", [True, False, False, False], id="equal-status-active"),
            pytest.param("is_in", "status", ["active"], [True, False, False, False], id="is_in-status-active"),
            pytest.param("greater_equal", "score", 1, [True, False, True, False], id="greater_equal-score-1"),
            pytest.param("less_equal", "score", 3, [True, False, True, False], id="less_equal-score-3"),
            pytest.param("less_than", "score", 3, [True, False, False, False], id="less_than-score-3"),
            pytest.param("greater_than", "score", 1, [False, False, True, False], id="greater_than-score-1"),
            pytest.param("equal", "ratio", None, [False, True, False, True], id="equal-ratio-none"),
            pytest.param("equal", "ratio", float("nan"), [False, True, False, True], id="equal-ratio-nan"),
            pytest.param("equal", "ratio", _float32_nan, [False, True, False, True], id="equal-ratio-float32-nan"),
            pytest.param("greater_equal", "ratio", 1.0, [True, False, True, False], id="greater_equal-ratio-1"),
            pytest.param("greater_than", "ratio", 1.0, [False, False, True, False], id="greater_than-ratio-1"),
            pytest.param("is_in", "ratio", [None], [False, True, False, True], id="is_in-ratio-none"),
            pytest.param("is_in", "ratio", [float("nan")], [False, True, False, True], id="is_in-ratio-nan"),
            pytest.param("is_in", "status", ["active", None], [True, True, False, True], id="is_in-status-active-none"),
            *_NULL_GAP_CASES,
        ],
    )
    def test_null_row_matches_only_none(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        null_data: Any,
        null_time_data: Any,
        method: str,
        column: str,
        arg: Any,
        expected_mask: list[bool],
    ) -> None:
        if callable(arg):
            arg = arg()
        null_data = null_time_data if column in ("ts", "ts_utc", "d") else null_data
        mask = getattr(engine, method)(null_data, column, arg)
        assert self.is_boolean_mask(adapter, mask, null_data)
        assert self.evaluate_mask(adapter, mask, null_data) == expected_mask
        expected_values = [v for v, keep in zip([10, 20, 30, 40], expected_mask) if keep]
        assert self._selected(adapter, mask, null_data)["value"] == expected_values

    @pytest.mark.parametrize(
        "method,expected_mask",
        [
            ("equal", [False, True, False]),
            ("greater_equal", [True, True, False]),
            ("less_equal", [False, True, False]),
            ("less_than", [False, False, False]),
            ("greater_than", [True, False, False]),
        ],
        ids=["equal", "greater_equal", "less_equal", "less_than", "greater_than"],
    )
    def test_decimal_comparison_null_row_is_false(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        decimal_data: Any,
        method: str,
        expected_mask: list[bool],
    ) -> None:
        mask = getattr(engine, method)(decimal_data, "d", Decimal("5.50"))
        assert self.is_boolean_mask(adapter, mask, decimal_data)
        assert self.evaluate_mask(adapter, mask, decimal_data) == expected_mask

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            pytest.param("greater_equal", [False, True, True], id="greater_equal"),
            pytest.param("equal", [False, True, False], id="equal"),
            pytest.param("is_in", [False, True, False], id="is_in"),
        ],
    )
    @pytest.mark.parametrize("bound_kind", ["date", "numpy_day"])
    def test_date_bound(
        self, engine: Any, adapter: FrameworkAdapter, date_data: Any, op: str, expected: list[bool], bound_kind: str
    ) -> None:
        bound: Any = date(2023, 1, 2)
        if bound_kind == "numpy_day":
            np = pytest.importorskip("numpy")
            bound = np.datetime64("2023-01-02", "D")
        mask = getattr(engine, op)(date_data, "d", [bound] if op == "is_in" else bound)
        assert self.is_boolean_mask(adapter, mask, date_data)
        assert self.evaluate_mask(adapter, mask, date_data) == expected

    @pytest.mark.parametrize(
        "op", ["equal", "greater_equal", "greater_than", "less_equal", "less_than", "is_in", "is_in_mixed"]
    )
    @pytest.mark.parametrize(
        ("column_kind", "match"),
        [
            pytest.param("date_naive_datetime", "date with a timestamp", id="date_column_naive_datetime_bound"),
            pytest.param("naive_ts_date", "date with a timestamp", id="naive_timestamp_column_date_bound"),
            pytest.param("date_aware_datetime", "'d'", id="date_column_aware_datetime_bound"),
            pytest.param("utc_ts_date", "'ts'", id="utc_timestamp_column_date_bound"),
        ],
    )
    def test_date_vs_timestamp_bound_raises(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        date_data: Any,
        op: str,
        column_kind: str,
        match: str,
    ) -> None:
        """A date column never compares with a datetime bound, nor a timestamp column with a date bound."""
        pa = require("pyarrow", "building timestamp mask columns")
        naive = datetime(2023, 1, 2, 12)
        aware = datetime(2023, 1, 2, 12, tzinfo=UTC)
        frame: Any
        if column_kind.startswith("date_"):
            frame, name, valid = date_data, "d", date(2023, 1, 2)
            bad: Any = naive if column_kind == "date_naive_datetime" else aware
        else:
            tz = "UTC" if column_kind == "utc_ts_date" else None
            valid = aware if tz else naive
            frame = adapter.from_arrow(pa.table({"ts": pa.array([valid, None], pa.timestamp("us", tz=tz))}))
            name, bad = "ts", date(2023, 1, 2)
        bound: Any
        if op == "is_in_mixed":
            bound = [valid, bad]
        elif op == "is_in":
            bound = [bad]
        else:
            bound = bad

        with pytest.raises(TimeValueError, match=match):
            getattr(engine, "is_in" if op == "is_in_mixed" else op)(frame, name, bound)

    @pytest.mark.parametrize("dictionary", [False, True], ids=["plain_text", "dictionary_text"])
    @pytest.mark.parametrize(
        "bound_kind", ["date", "datetime", "aware_datetime", "numpy_day", "pandas_nat", "numpy_nat"]
    )
    @pytest.mark.parametrize("op", ["greater_equal", "less_than", "equal", "is_in", "is_in_mixed"])
    def test_temporal_bound_on_text_column_raises(
        self, engine: Any, adapter: FrameworkAdapter, op: str, bound_kind: str, dictionary: bool
    ) -> None:
        """A date, datetime or NaT bound on a plain or dictionary-encoded text column raises TimeValueError."""
        pa = require("pyarrow", "building text mask columns")
        bound: Any = {
            "date": date(2023, 1, 2),
            "datetime": datetime(2023, 1, 2),
            "aware_datetime": datetime(2023, 1, 3, tzinfo=UTC),
        }.get(bound_kind)
        if bound_kind == "numpy_day":
            bound = pytest.importorskip("numpy").datetime64("2023-01-02", "D")
        elif bound_kind.endswith("_nat"):
            bound = gap_value(bound_kind)
        frame = adapter.from_arrow(pa.table({"t": self._text_column(dictionary)}))

        with pytest.raises(TimeValueError, match="'t'"):
            getattr(engine, "is_in" if op.startswith("is_in") else op)(
                frame, "t", ["x", bound] if op == "is_in_mixed" else [bound] if op == "is_in" else bound
            )

    @pytest.mark.parametrize("dictionary", [False, True], ids=["plain_text", "dictionary_text"])
    @pytest.mark.parametrize("gap", ["none", "pd_na", "numpy_timedelta_nat"])
    @pytest.mark.parametrize("op", ["equal", "is_in"])
    def test_gap_bound_on_text_column_match_null_rows(
        self, engine: Any, adapter: FrameworkAdapter, op: str, gap: str, dictionary: bool
    ) -> None:
        pa = require("pyarrow", "building text mask columns")
        frame = adapter.from_arrow(pa.table({"t": self._text_column(dictionary)}))
        bound = pytest.importorskip("numpy").timedelta64("NaT") if gap == "numpy_timedelta_nat" else gap_value(gap)

        mask = getattr(engine, op)(frame, "t", [bound] if op == "is_in" else bound)

        assert self.evaluate_mask(adapter, mask, frame) == [False, False, True]

    @staticmethod
    def _text_column(dictionary: bool) -> Any:
        column = require("pyarrow", "building text mask columns").array(["2023-01-01", "2023-01-02", None])
        return column.dictionary_encode() if dictionary else column

    @pytest.mark.parametrize("column", ["score", "ts", "ts_utc", "d"])
    @pytest.mark.parametrize("gap", GAP_KINDS)
    @pytest.mark.parametrize(
        "op", ["greater_equal", "greater_than", "less_equal", "less_than", "between_min", "between_max"]
    )
    def test_ordered_comparison_with_gap_bound_raises(
        self,
        engine: Any,
        adapter: FrameworkAdapter,
        null_data: Any,
        null_time_data: Any,
        op: str,
        gap: str,
        column: str,
    ) -> None:
        """A gap (None, NaN, pd.NA, NaT) is no ordered bound: it raises ValueError naming the column."""
        frame = null_time_data if column in ("ts", "ts_utc", "d") else null_data
        present = {
            "score": 2,
            "ts": datetime(2023, 1, 2),
            "ts_utc": datetime(2023, 1, 2, tzinfo=UTC),
            "d": date(2023, 1, 2),
        }[column]
        bound = gap_value(gap)

        with pytest.raises(ValueError, match=f"'{column}'"):
            if op == "between_min":
                engine.between(frame, column, bound, present)
            elif op == "between_max":
                engine.between(frame, column, present, bound)
            else:
                getattr(engine, op)(frame, column, bound)

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            pytest.param("equal", [False, True, False, False], id="equal"),
            pytest.param("greater_equal", [False, True, True, False], id="greater_equal"),
            pytest.param("greater_than", [False, False, True, False], id="greater_than"),
            pytest.param("less_equal", [True, True, False, False], id="less_equal"),
            pytest.param("less_than", [True, False, False, False], id="less_than"),
            pytest.param("is_in", [False, True, False, False], id="is_in"),
        ],
    )
    def test_aware_bound_compares_by_instant_across_zones(
        self, engine: Any, adapter: FrameworkAdapter, op: str, expected: list[bool]
    ) -> None:
        """A UTC bound compares by instant against a Europe/Berlin column; the null row is False."""
        pa = require("pyarrow", "building zoned mask columns")
        bound = datetime(2023, 1, 2, 12, tzinfo=UTC)
        values = [bound - timedelta(hours=1), bound, bound + timedelta(hours=1), None]
        frame = adapter.from_arrow(pa.table({"ts": pa.array(values, pa.timestamp("us", tz="Europe/Berlin"))}))

        mask = getattr(engine, op)(frame, "ts", [bound] if op == "is_in" else bound)

        assert self.is_boolean_mask(adapter, mask, frame)
        assert self.evaluate_mask(adapter, mask, frame) == expected

    @pytest.mark.parametrize(
        ("op", "column_tz", "bound_kind"),
        [
            pytest.param(op, tz, kind, id=f"{op}-{name}-{kind}")
            for op in ["equal", "greater_equal", "greater_than", "less_equal", "less_than", "is_in", "is_in_mixed"]
            for tz, name in [("UTC", "aware_column"), (None, "naive_column")]
            for kind in (["datetime", "numpy_day"] if tz and op != "is_in_mixed" else ["datetime"])
        ],
    )
    def test_mismatched_bound_awareness_raises(
        self, engine: Any, adapter: FrameworkAdapter, op: str, column_tz: str | None, bound_kind: str
    ) -> None:
        """A bound whose awareness differs from the column's (a day-unit numpy bound is naive) raises TimeValueError."""
        pa = require("pyarrow", "building zoned mask columns")
        naive: Any = datetime(2023, 1, 2, 12)
        aware = datetime(2023, 1, 2, 12, tzinfo=UTC)
        if bound_kind == "numpy_day":
            naive = pytest.importorskip("numpy").datetime64("2023-01-02", "D")
        values = [datetime(2023, 1, 2, 12) if column_tz is None else aware, None]
        frame = adapter.from_arrow(pa.table({"ts": pa.array(values, pa.timestamp("us", tz=column_tz))}))
        bound: Any
        if op == "is_in_mixed":
            bound = [naive, aware]
        elif op == "is_in":
            bound = [aware if column_tz is None else naive]
        else:
            bound = aware if column_tz is None else naive

        with pytest.raises(TimeValueError, match="'ts'"):
            getattr(engine, "is_in" if op == "is_in_mixed" else op)(frame, "ts", bound)

    @pytest.mark.parametrize(
        ("op", "expected"),
        [
            pytest.param("equal", [False, True, False, False], id="equal"),
            pytest.param("greater_equal", [False, True, True, False], id="greater_equal"),
            pytest.param("greater_than", [False, False, True, False], id="greater_than"),
            pytest.param("less_equal", [True, True, False, False], id="less_equal"),
            pytest.param("less_than", [True, False, False, False], id="less_than"),
            pytest.param("is_in", [False, True, False, False], id="is_in"),
        ],
    )
    @pytest.mark.parametrize("bound_kind", ["datetime", "numpy_day"])
    def test_naive_bound_on_naive_column_compares(
        self, engine: Any, adapter: FrameworkAdapter, op: str, expected: list[bool], bound_kind: str
    ) -> None:
        """A naive bound (or a day-unit numpy bound, as midnight) compares against a naive column."""
        pa = require("pyarrow", "building naive mask columns")
        bound: Any = datetime(2023, 1, 2, 12)
        base = bound
        if bound_kind == "numpy_day":
            np = pytest.importorskip("numpy")
            base = datetime(2023, 1, 2)
            bound = np.datetime64("2023-01-02", "D")
        values = [base - timedelta(hours=1), base, base + timedelta(hours=1), None]
        frame = adapter.from_arrow(pa.table({"ts": pa.array(values, pa.timestamp("us"))}))

        mask = getattr(engine, op)(frame, "ts", [bound] if op == "is_in" else bound)

        assert self.is_boolean_mask(adapter, mask, frame)
        assert self.evaluate_mask(adapter, mask, frame) == expected

    @pytest.mark.parametrize(("op", "expected"), REPEATED_DST_CASES)
    def test_aware_bound_in_repeated_dst_hour_compares_by_instant(
        self, engine: Any, adapter: FrameworkAdapter, op: str, expected: list[bool]
    ) -> None:
        """A bound in the second pass of the repeated Berlin hour matches only its own instant."""
        pa = require("pyarrow", "building zoned mask columns")
        bound = datetime(2025, 10, 26, 1, 30, tzinfo=UTC).astimezone(ZoneInfo("Europe/Berlin"))
        values = [datetime(2025, 10, 26, 0, 30, tzinfo=UTC), datetime(2025, 10, 26, 1, 30, tzinfo=UTC), None]
        frame = adapter.from_arrow(pa.table({"ts": pa.array(values, pa.timestamp("us", tz="Europe/Berlin"))}))

        mask = getattr(engine, op)(frame, "ts", [bound] if op == "is_in" else bound)

        assert self.is_boolean_mask(adapter, mask, frame)
        assert self.evaluate_mask(adapter, mask, frame) == expected


class SqlMaskEngineSuite(MaskEngineSuite, suite_base=True):
    """SQL-specific tests on top of the shared mask engine tests: condition strings and their structure."""

    required_hooks = ("evaluate_mask", "select_rows")

    def is_boolean_mask(self, adapter: FrameworkAdapter, mask: Any, data: Any) -> bool:
        """SQL masks are condition strings, so this only checks the string form; override for a real type check."""
        return isinstance(mask, str)

    def test_all_true_returns_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.all_true(sample_data)
        assert isinstance(result, str), f"all_true should return a string, got {type(result).__name__}"

    def test_all_true_condition_value(self, engine: Any, sample_data: Any) -> None:
        result = engine.all_true(sample_data)
        assert result == "1 = 1"

    def test_equal_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.equal(sample_data, "status", "active")
        assert isinstance(result, str), f"equal should return a string, got {type(result).__name__}"
        assert '"status"' in result, "Condition should contain quoted column name"
        assert "'active'" in result, "Condition should contain quoted string value"

    def test_equal_numeric_value(self, engine: Any, sample_data: Any) -> None:
        result = engine.equal(sample_data, "value", 10)
        assert isinstance(result, str)
        assert '"value"' in result
        assert "10" in result

    def test_equal_decimal_value(self, engine: Any, sample_data: Any) -> None:
        result = engine.equal(sample_data, "value", Decimal("12.34"))
        assert result == '"value" = 12.34'

    def test_greater_equal_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.greater_equal(sample_data, "value", 20)
        assert isinstance(result, str)
        assert '"value"' in result
        assert ">=" in result
        assert "20" in result

    def test_less_equal_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.less_equal(sample_data, "value", 30)
        assert isinstance(result, str)
        assert '"value"' in result
        assert "<=" in result
        assert "30" in result

    def test_less_than_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.less_than(sample_data, "value", 30)
        assert isinstance(result, str)
        assert '"value"' in result
        assert "<" in result
        assert "30" in result

    def test_greater_than_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.greater_than(sample_data, "value", 20)
        assert isinstance(result, str)
        assert '"value"' in result
        assert ">" in result
        assert "20" in result

    def test_is_in_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.is_in(sample_data, "status", ("active", "inactive"))
        assert isinstance(result, str)
        assert '"status"' in result
        assert "IN" in result
        assert "'active'" in result
        assert "'inactive'" in result

    def test_is_in_decimal_values(self, engine: Any, sample_data: Any) -> None:
        result = engine.is_in(sample_data, "value", [Decimal("12.34"), Decimal("5.50")])
        assert result == '"value" IN (12.34, 5.50)'

    @pytest.mark.parametrize("bad_column", ["STATUS", "missing"], ids=["case_mismatch", "missing"])
    @pytest.mark.parametrize(
        "primitive, value",
        [
            ("equal", "active"),
            ("greater_equal", 20),
            ("less_equal", 30),
            ("less_than", 30),
            ("greater_than", 20),
            ("is_in", ["active"]),
            ("is_in", []),
        ],
        ids=["equal", "greater_equal", "less_equal", "less_than", "greater_than", "is_in", "is_in_empty"],
    )
    def test_primitive_inexact_column_raises(
        self, engine: Any, sample_data: Any, primitive: str, value: Any, bad_column: str
    ) -> None:
        with pytest.raises(ValueError, match=bad_column):
            getattr(engine, primitive)(sample_data, bad_column, value)

    def test_combine_and_joins_conditions(self, engine: Any, sample_data: Any) -> None:
        cond1 = engine.greater_equal(sample_data, "value", 20)
        cond2 = engine.less_equal(sample_data, "value", 30)
        combined = engine.combine(cond1, cond2)
        assert isinstance(combined, str)
        assert "AND" in combined
        assert cond1 in combined or "20" in combined
        assert cond2 in combined or "30" in combined

    def test_between_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        result = engine.between(sample_data, "value", 20, 30)
        assert isinstance(result, str)
        assert "AND" in result
        assert ">=" in result
        assert "<=" in result
        assert "20" in result
        assert "30" in result

    def test_all_of_returns_condition_string(self, engine: Any, sample_data: Any) -> None:
        m1 = engine.greater_equal(sample_data, "value", 20)
        m2 = engine.less_equal(sample_data, "value", 30)
        result = engine.all_of(sample_data, [m1, m2])
        assert isinstance(result, str)
        assert "AND" in result

    def test_all_of_empty_returns_all_true(self, engine: Any, sample_data: Any) -> None:
        result = engine.all_of(sample_data, [])
        assert result == "1 = 1"

    @pytest.mark.parametrize("values", [[], (), set(), frozenset()], ids=["list", "tuple", "set", "frozenset"])
    def test_is_in_empty_values_condition(
        self,
        engine: Any,
        sample_data: Any,
        values: list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any],
    ) -> None:
        result = engine.is_in(sample_data, "status", values)
        assert result == "1 = 0"

    @pytest.mark.parametrize("gap", GAP_KINDS)
    def test_condition_string_mode_rejects_gap_bound(self, engine: Any, gap: str) -> None:
        with pytest.raises(ValueError, match="'t'"):
            engine.greater_equal(None, "t", gap_value(gap))

    @pytest.mark.parametrize("with_data", [True, False], ids=["frame", "condition_string"])
    @pytest.mark.parametrize("op", ["equal", "greater_equal", "is_in"])
    def test_unrenderable_bound_raises_naming_column(
        self, engine: Any, sample_data: Any, op: str, with_data: bool
    ) -> None:
        bound: Any = object()
        with pytest.raises(TypeError, match="'value'"):
            getattr(engine, op)(sample_data if with_data else None, "value", [bound] if op == "is_in" else bound)

    @pytest.mark.parametrize("with_data", [True, False], ids=["frame", "condition_string"])
    @pytest.mark.parametrize("op", ["equal", "greater_equal"])
    def test_infinite_bound_raises_naming_column(self, engine: Any, sample_data: Any, op: str, with_data: bool) -> None:
        with pytest.raises(ValueError, match="'value'"):
            getattr(engine, op)(sample_data if with_data else None, "value", float("inf"))

    def test_is_in_set_values_deterministic_order(self, engine: Any, sample_data: Any) -> None:
        """A mixed-type set has no inherent order; pin that rendering sorts by repr for deterministic SQL."""
        result = engine.is_in(sample_data, "status", {"b", 1, Decimal("2.5"), "a", 3.0})
        assert result == "\"status\" IN ('a', 'b', 1, 3.0, 2.5)"

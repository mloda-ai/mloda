import datetime
import sqlite3
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from zoneinfo import ZoneInfo

from mloda._testing.compute_framework.filter_suite import FilterEngineSuite
from mloda._testing.framework_adapter import SqliteAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.provider import Cause
from mloda.user import Feature, FilterType, SingleFilter
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_filter_engine import SqliteFilterEngine
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation


class TestSqliteFilterEngine(FilterEngineSuite):
    adapter_class = SqliteAdapter
    switched_off = {
        "test_min_filter_decimal": Cause.BACKEND,
        "test_categorical_inclusion_decimal": Cause.BACKEND,
        "test_categorical_inclusion_decimal_unrepresentable_values_match_nothing": Cause.BACKEND,
        "test_categorical_inclusion_decimal_with_null": Cause.BACKEND,
    }

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_min_filter_decimal(self, filter_engine: Any, decimal_data: Any) -> None: ...

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_categorical_inclusion_decimal(self, filter_engine: Any, decimal_data: Any) -> None: ...

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_categorical_inclusion_decimal_unrepresentable_values_match_nothing(
        self, filter_engine: Any, decimal_data: Any
    ) -> None: ...

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_categorical_inclusion_decimal_with_null(self, filter_engine: Any, decimal_data: Any) -> None: ...

    def test_filter_with_null_values(self, connection: sqlite3.Connection) -> None:
        arrow_table = pa.Table.from_pydict(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "age": [25, 30, 35, 40, 45, None],
                "name": ["Alice", "Bob", "Charlie", "David", "Eve", "Frank"],
                "category": ["A", "B", "A", "C", "B", "A"],
            }
        )
        data = SqliteRelation.from_arrow(connection, arrow_table)

        feature = Feature("age")
        filter_type = FilterType.MIN
        parameter = {"value": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = SqliteFilterEngine.do_min_filter(data, single_filter)
        result_df = result.df()
        assert len(result_df) == 4
        ages = sorted(result_df["age"].tolist())
        assert ages == [30, 35, 40, 45]

    def test_filter_with_empty_data(self, connection: sqlite3.Connection) -> None:
        arrow_table = pa.Table.from_pydict(
            {
                "id": pa.array([], type=pa.int64()),
                "age": pa.array([], type=pa.int64()),
                "name": pa.array([], type=pa.string()),
                "category": pa.array([], type=pa.string()),
            }
        )
        empty_data = SqliteRelation.from_arrow(connection, arrow_table)

        feature = Feature("age")
        filter_type = FilterType.MIN
        parameter = {"value": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = SqliteFilterEngine.do_min_filter(empty_data, single_filter)
        assert len(result) == 0

    def test_filter_with_string_data(self, connection: sqlite3.Connection) -> None:
        arrow_table = pa.Table.from_pydict(
            {
                "id": [1, 2, 3, 4],
                "status": ["active", "inactive", "pending", "active"],
                "priority": ["high", "low", "medium", "high"],
            }
        )
        data = SqliteRelation.from_arrow(connection, arrow_table)

        feature = Feature("status")
        filter_type = FilterType.EQUAL
        parameter = {"value": "active"}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = SqliteFilterEngine.do_equal_filter(data, single_filter)
        result_df = result.df()
        assert len(result_df) == 2
        statuses = result_df["status"].tolist()
        assert all(status == "active" for status in statuses)

    def test_equal_filter_with_numpy_int(self, connection: sqlite3.Connection) -> None:
        data = SqliteRelation.from_dict(connection, {"x": [1, 2, 3]})
        result = SqliteFilterEngine.do_equal_filter(
            data, SingleFilter(Feature("x"), FilterType.EQUAL, {"value": np.int64(2)})
        )
        assert result.to_arrow_table().to_pylist() == [{"x": 2}]

    def test_complex_regex_patterns(self, connection: sqlite3.Connection) -> None:
        arrow_table = pa.Table.from_pydict(
            {
                "id": [1, 2, 3, 4, 5],
                "email": [
                    "alice@test.com",
                    "bob@example.org",
                    "charlie@test.com",
                    "david@company.net",
                    "eve@test.org",
                ],
            }
        )
        data = SqliteRelation.from_arrow(connection, arrow_table)

        feature = Feature("email")
        filter_type = FilterType.REGEX
        parameter = {"value": r"\.com$"}
        single_filter = SingleFilter(feature, filter_type, parameter)

        result = SqliteFilterEngine.do_regex_filter(data, single_filter)
        result_df = result.df()
        assert len(result_df) == 2
        emails = result_df["email"].tolist()
        assert all(email.endswith(".com") for email in emails)


class TestAdversarialInputs:
    """Verify that adversarial column names and filter values do not cause SQL injection."""

    @pytest.fixture
    def base_data(self, connection: sqlite3.Connection) -> SqliteRelation:
        arrow_table = pa.Table.from_pydict(
            {
                "id": [1, 2, 3],
                "value": [10, 20, 30],
                "name": ["alice", "bob", "charlie"],
                "category": ["A", "B", "A"],
            }
        )
        return SqliteRelation.from_arrow(connection, arrow_table)

    def test_filter_value_with_sql_injection_attempt(
        self, base_data: SqliteRelation, connection: sqlite3.Connection
    ) -> None:
        """Filter value containing SQL injection payload must not execute injected SQL."""
        feature = Feature("name")
        single_filter = SingleFilter(feature, FilterType.EQUAL, {"value": "'; DROP TABLE users; --"})
        result = SqliteFilterEngine.do_equal_filter(base_data, single_filter)
        # Should return 0 rows (no row has that exact value), not crash
        assert len(result) == 0

    def test_filter_value_with_or_injection(self, base_data: SqliteRelation, connection: sqlite3.Connection) -> None:
        """Filter value '1 OR 1=1' must be treated as a literal string, not SQL."""
        feature = Feature("name")
        single_filter = SingleFilter(feature, FilterType.EQUAL, {"value": "1 OR 1=1"})
        result = SqliteFilterEngine.do_equal_filter(base_data, single_filter)
        # Should return 0 rows, not all rows
        assert len(result) == 0

    def test_categorical_inclusion_with_single_quote_value(
        self, base_data: SqliteRelation, connection: sqlite3.Connection
    ) -> None:
        """Categorical values containing single quotes must be handled safely."""
        feature = Feature("name")
        single_filter = SingleFilter(
            feature, FilterType.CATEGORICAL_INCLUSION, {"values": ["alice", "bob's value", "'; DROP TABLE --"]}
        )
        result = SqliteFilterEngine.do_categorical_inclusion_filter(base_data, single_filter)
        # Only 'alice' matches; the others are literal strings with no match
        assert len(result) == 1
        assert result.df()["name"].tolist() == ["alice"]

    def test_min_filter_with_injection_in_numeric_context(
        self, base_data: SqliteRelation, connection: sqlite3.Connection
    ) -> None:
        """Numeric filter with a legitimate numeric value should work correctly."""
        feature = Feature("value")
        single_filter = SingleFilter(feature, FilterType.MIN, {"value": 20})
        result = SqliteFilterEngine.do_min_filter(base_data, single_filter)
        assert len(result) == 2
        values = sorted(result.df()["value"].tolist())
        assert values == [20, 30]


def _utc(month: int, day: int, hour: int, minute: int = 0) -> datetime.datetime:
    return datetime.datetime(2025, month, day, hour, minute, tzinfo=datetime.UTC)


_BERLIN_INSTANTS = [_utc(1, 15, 23, 30), _utc(6, 1, 8), _utc(6, 1, 9, 30), _utc(6, 1, 9)]


def _ids(result: SqliteRelation) -> list[int]:
    return sorted(result.to_arrow_table().column("id").to_pylist())


def _naive_datetime_bound(hour: int) -> datetime.datetime:
    return datetime.datetime(2025, 6, 1, hour)


def _numpy_datetime_bound(hour: int) -> Any:
    return np.datetime64(f"2025-06-01T{hour:02d}:00:00", "us")


def _date_bound(day: int) -> datetime.date:
    return datetime.date(2025, 6, day)


def _numpy_date_bound(day: int) -> Any:
    return np.datetime64(f"2025-06-{day:02d}", "D")


def _numpy_nat_bound(_: int) -> Any:
    return np.datetime64("NaT")


def _pandas_nat_bound(_: int) -> Any:
    return pytest.importorskip("pandas").NaT


def _pandas_na_bound(_: int) -> Any:
    return pytest.importorskip("pandas").NA


def _bound_parameters(filter_type: FilterType, make_bound: Callable[[int], Any], low: int, high: int) -> dict[str, Any]:
    if filter_type == FilterType.RANGE:
        return {"min": make_bound(low), "max": make_bound(high), "max_exclusive": True}
    if filter_type == FilterType.CATEGORICAL_INCLUSION:
        return {"values": [make_bound(low), make_bound(high)]}
    return {"value": make_bound(low)}


class TestSqliteTemporalFilters:
    @staticmethod
    def _berlin(connection: sqlite3.Connection) -> SqliteRelation:
        t = pa.array(_BERLIN_INSTANTS, pa.timestamp("us", tz="Europe/Berlin"))
        return SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2, 3, 4], "t": t}))

    def test_min_filter_utc_bound_on_plus2_column_drops_earlier_instant(self, connection: sqlite3.Connection) -> None:
        plus2 = SqliteRelation.from_arrow(
            connection, pa.table({"t": pa.array([_utc(6, 1, 8)], pa.timestamp("us", tz="+02:00")), "lv": [1]})
        )
        f = SingleFilter(Feature("t"), FilterType.MIN, {"value": _utc(6, 1, 9)})
        assert SqliteFilterEngine.do_min_filter(plus2, f).to_arrow_table().to_pylist() == []

    def test_min_filter_aware_bound_on_second_offset_zone_column_filters_by_instant(
        self, connection: sqlite3.Connection
    ) -> None:
        monrovia = ZoneInfo("Africa/Monrovia")
        stamps = [datetime.datetime(1959, 6, 1, tzinfo=monrovia), datetime.datetime(1961, 6, 1, tzinfo=monrovia)]
        rel = SqliteRelation.from_arrow(
            connection, pa.table({"id": [1, 2], "t": pa.array(stamps, pa.timestamp("us", tz="Africa/Monrovia"))})
        )
        bound = datetime.datetime(1960, 1, 1, tzinfo=monrovia)
        assert _ids(_apply(rel, SingleFilter(Feature("t"), FilterType.MIN, {"value": bound}))) == [2]

    @pytest.mark.parametrize(
        ("filter_type", "parameter", "expected"),
        [
            (FilterType.MIN, {"value": _utc(6, 1, 9)}, [3, 4]),
            (FilterType.MIN, {"value": "2025-06-01T09:00:00+00:00"}, [3, 4]),
            (FilterType.MAX, {"value": _utc(6, 1, 9)}, [1, 2, 4]),
            (FilterType.MAX, {"max": _utc(6, 1, 9), "max_exclusive": True}, [1, 2]),
            (FilterType.RANGE, {"min": _utc(6, 1, 8, 30), "max": _utc(6, 1, 9, 30), "max_exclusive": False}, [3, 4]),
            (FilterType.RANGE, {"min": _utc(6, 1, 8, 30), "max": _utc(6, 1, 9, 30), "max_exclusive": True}, [4]),
            (FilterType.EQUAL, {"value": _utc(6, 1, 9)}, [4]),
            (FilterType.CATEGORICAL_INCLUSION, {"values": [_utc(6, 1, 9), _utc(1, 15, 23, 30)]}, [1, 4]),
        ],
        ids=[
            "min",
            "min_iso_text",
            "max_value",
            "max_exclusive",
            "range_inclusive",
            "range_exclusive",
            "equal",
            "categorical",
        ],
    )
    def test_berlin_column_filters_by_instant(
        self, connection: sqlite3.Connection, filter_type: FilterType, parameter: dict[str, Any], expected: list[int]
    ) -> None:
        rel = self._berlin(connection)
        f = SingleFilter(Feature("t"), filter_type, parameter)
        assert _ids(_apply(rel, f)) == expected

    @pytest.mark.parametrize(
        "make_bound", [_naive_datetime_bound, _numpy_datetime_bound], ids=["datetime", "datetime64"]
    )
    @pytest.mark.parametrize(
        ("filter_type", "expected"),
        [
            (FilterType.MIN, [2, 3]),
            (FilterType.MAX, [1, 2]),
            (FilterType.RANGE, [2]),
            (FilterType.EQUAL, [2]),
            (FilterType.CATEGORICAL_INCLUSION, [2, 3]),
        ],
        ids=["min", "max", "range", "equal", "categorical"],
    )
    def test_naive_timestamp_column_with_naive_bound(
        self,
        connection: sqlite3.Connection,
        filter_type: FilterType,
        expected: list[int],
        make_bound: Callable[[int], Any],
    ) -> None:
        stamps = [datetime.datetime(2025, 6, 1, 8), datetime.datetime(2025, 6, 1, 9), datetime.datetime(2025, 6, 1, 10)]
        rel = SqliteRelation.from_arrow(
            connection, pa.table({"id": [1, 2, 3], "t": pa.array(stamps, pa.timestamp("us"))})
        )
        parameters = _bound_parameters(filter_type, make_bound, 9, 10)
        assert _ids(_apply(rel, SingleFilter(Feature("t"), filter_type, parameters))) == expected

    @pytest.mark.parametrize("make_bound", [_date_bound, _numpy_date_bound], ids=["date", "datetime64"])
    @pytest.mark.parametrize(
        ("filter_type", "expected"),
        [
            (FilterType.MIN, [2, 3]),
            (FilterType.MAX, [1, 2]),
            (FilterType.RANGE, [2]),
            (FilterType.EQUAL, [2]),
            (FilterType.CATEGORICAL_INCLUSION, [2, 3]),
        ],
        ids=["min", "max", "range", "equal", "categorical"],
    )
    def test_date_column_with_date_bound(
        self,
        connection: sqlite3.Connection,
        filter_type: FilterType,
        expected: list[int],
        make_bound: Callable[[int], Any],
    ) -> None:
        days = pa.array([datetime.date(2025, 6, 1), datetime.date(2025, 6, 2), datetime.date(2025, 6, 3)], pa.date32())
        rel = SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2, 3], "t": days}))
        parameters = _bound_parameters(filter_type, make_bound, 2, 3)
        assert _ids(_apply(rel, SingleFilter(Feature("t"), filter_type, parameters))) == expected

    @pytest.mark.parametrize(
        "make_bound", [_numpy_nat_bound, _pandas_nat_bound, _pandas_na_bound], ids=["np_nat", "pd_nat", "pd_na"]
    )
    @pytest.mark.parametrize("filter_type", [FilterType.MIN, FilterType.MAX, FilterType.EQUAL])
    def test_nat_bound_binds_null_and_matches_no_row(
        self, connection: sqlite3.Connection, filter_type: FilterType, make_bound: Callable[[int], Any]
    ) -> None:
        rel = self._berlin(connection)
        f = SingleFilter(Feature("t"), filter_type, {"value": make_bound(0)})
        assert _ids(_apply(rel, f)) == []

    def test_null_rows_min_excludes_and_categorical_keeps(self, connection: sqlite3.Connection) -> None:
        t = pa.array([_utc(6, 1, 9), None, _utc(6, 1, 7)], pa.timestamp("us", tz="Europe/Berlin"))
        rel = SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2, 3], "t": t}))
        assert _ids(_apply(rel, SingleFilter(Feature("t"), FilterType.MIN, {"value": _utc(6, 1, 8)}))) == [1]
        cat = SingleFilter(Feature("t"), FilterType.CATEGORICAL_INCLUSION, {"values": [_utc(6, 1, 9), None]})
        assert _ids(_apply(rel, cat)) == [1, 2]

    def test_rebuild_with_active_cursor_does_not_reregister(self, connection: sqlite3.Connection) -> None:
        rel = self._berlin(connection)
        f = SingleFilter(Feature("t"), FilterType.EQUAL, {"value": _utc(6, 1, 9)})
        _apply(rel, f)
        cursor = connection.execute("VALUES (1), (2), (3)")
        cursor.fetchone()
        assert _ids(_apply(rel, f)) == [4]
        assert cursor.fetchall() == [(2,), (3,)]

    @pytest.mark.parametrize("column", ["timestamp", "naive_timestamp", "date"])
    @pytest.mark.parametrize(
        "bad",
        [
            5,
            "yesterday",
            "20250601T090000+0000",
            np.datetime64("2025-06-01T09:00:00.000000001", "ns"),
            np.datetime64("10000-01-01", "D"),
            datetime.timedelta(hours=1),
            np.timedelta64(1, "h"),
            datetime.time(9, 0),
        ],
        ids=[
            "int",
            "non_iso_text",
            "basic_form_text",
            "np_sub_microsecond",
            "np_out_of_range",
            "timedelta",
            "np_timedelta",
            "naive_time",
        ],
    )
    @pytest.mark.parametrize(
        "filter_type",
        [FilterType.MIN, FilterType.MAX, FilterType.RANGE, FilterType.EQUAL, FilterType.CATEGORICAL_INCLUSION],
    )
    def test_non_instant_bound_on_temporal_column_raises(
        self, connection: sqlite3.Connection, filter_type: FilterType, bad: Any, column: str
    ) -> None:
        if column == "timestamp":
            rel = self._berlin(connection)
        elif column == "naive_timestamp":
            stamps = pa.array([datetime.datetime(2025, 6, 1, 8), datetime.datetime(2025, 6, 1, 9)], pa.timestamp("us"))
            rel = SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2], "t": stamps}))
        else:
            days = pa.array([datetime.date(2025, 6, 1), datetime.date(2025, 6, 2)], pa.date32())
            rel = SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2], "t": days}))
        parameters: dict[FilterType, dict[str, Any]] = {
            FilterType.MIN: {"value": bad},
            FilterType.MAX: {"value": bad},
            FilterType.RANGE: {"min": bad, "max": _utc(6, 1, 9)},
            FilterType.EQUAL: {"value": bad},
            FilterType.CATEGORICAL_INCLUSION: {"values": [_utc(6, 1, 9), bad]},
        }
        f = SingleFilter(Feature("t"), filter_type, parameters[filter_type])
        with pytest.raises(TimeValueError) as error:
            _apply(rel, f)  # raised when the filter is built, before any row is read
        assert "'t'" in str(error.value)


def _apply(rel: SqliteRelation, f: SingleFilter) -> SqliteRelation:
    methods = {
        FilterType.MIN.value: SqliteFilterEngine.do_min_filter,
        FilterType.MAX.value: SqliteFilterEngine.do_max_filter,
        FilterType.RANGE.value: SqliteFilterEngine.do_range_filter,
        FilterType.EQUAL.value: SqliteFilterEngine.do_equal_filter,
        FilterType.CATEGORICAL_INCLUSION.value: SqliteFilterEngine.do_categorical_inclusion_filter,
    }
    result: SqliteRelation = methods[f.filter_type](rel, f)
    return result

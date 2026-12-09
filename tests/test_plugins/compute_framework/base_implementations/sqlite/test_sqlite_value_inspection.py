"""Tests for sqlite untyped TEXT columns: text is text, and a date or datetime bound or key against it raises."""

import logging
import sqlite3
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeValueError,
)
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.user import Feature, FilterType, Index, JoinType, SingleFilter
from mloda._testing.compute_framework.merge_suite import make_merge_link
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_filter_engine import SqliteFilterEngine
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_framework import SqliteFramework
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_merge_engine import SqliteMergeEngine
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]

NAIVE = ["2024-01-01T00:00:00", "2024-06-01T12:30:00"]
OFFSET = ["2024-01-01T00:00:00+00:00", "2024-06-01T12:30:00+00:00"]
Z_SUFFIX = ["2024-01-01T00:00:00Z", "2024-06-01T12:30:00Z"]

ISO_COLUMNS = [
    pytest.param(NAIVE, id="naive"),
    pytest.param(OFFSET, id="offset"),
    pytest.param(Z_SUFFIX, id="z_suffix"),
]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqliteIsoTextClassification:
    @pytest.mark.parametrize("values", ISO_COLUMNS)
    def test_iso_text_column_is_text(self, connection: sqlite3.Connection, values: list[str]) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": values})
        assert SqliteFramework.column_semantics(rel, "ts") == ColumnSemantics(ColumnKind.TEXT)

    def test_plain_text_column_is_text(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(connection, {"name": ["Alice", "Bob"]})
        assert SqliteFramework.column_semantics(rel, "name") == ColumnSemantics(ColumnKind.TEXT)

    def test_dictionary_string_column_is_text(self, connection: sqlite3.Connection) -> None:
        column = pa.array(["Alice", "Bob"], pa.string()).dictionary_encode()
        rel = SqliteRelation.from_arrow(connection, pa.table({"name": column}))
        assert SqliteFramework.column_semantics(rel, "name") == ColumnSemantics(ColumnKind.TEXT)


def _typed(connection: sqlite3.Connection, name: str, values: list[Any], arrow_type: Any) -> SqliteRelation:
    return SqliteRelation.from_arrow(connection, pa.table({name: pa.array(values, arrow_type)}))


_TYPED_KEYS = [
    pytest.param([datetime(2024, 1, 1)], "timestamp", id="naive_timestamp"),
    pytest.param([datetime(2024, 1, 1, tzinfo=UTC)], "timestamp_utc", id="aware_timestamp"),
    pytest.param([date(2024, 1, 1)], "date32", id="date"),
]


def _arrow_type(kind: str) -> Any:
    return {"timestamp": pa.timestamp("us"), "timestamp_utc": pa.timestamp("us", tz="UTC"), "date32": pa.date32()}[kind]


def _join(connection: sqlite3.Connection, left: Any, right: Any) -> Any:
    link = make_merge_link(JoinType.INNER, Index(("lk",)), Index(("rk",)))
    return SqliteMergeEngine(connection).merge(left, right, link)


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqliteIsoTextEquiJoinGuard:
    def test_dictionary_text_key_vs_typed_timestamp_raises(self, connection: sqlite3.Connection) -> None:
        text = pa.array(NAIVE[:1], pa.string()).dictionary_encode()
        left = SqliteRelation.from_arrow(connection, pa.table({"lk": text}))
        right = _typed(connection, "rk", [datetime(2024, 1, 1)], pa.timestamp("us"))
        with pytest.raises(TimeValueError, match="'lk'.*'rk'"):
            _join(connection, left, right)

    @pytest.mark.parametrize("dictionary", [False, True], ids=["plain", "dictionary"])
    @pytest.mark.parametrize("text_side", ["left", "right"])
    @pytest.mark.parametrize(("values", "kind"), _TYPED_KEYS)
    def test_text_vs_typed_time_key_raises(
        self, connection: sqlite3.Connection, text_side: str, values: list[Any], kind: str, dictionary: bool
    ) -> None:
        text = pa.array(NAIVE[:1], pa.string())
        text = text.dictionary_encode() if dictionary else text
        if text_side == "left":
            left = SqliteRelation.from_arrow(connection, pa.table({"lk": text}))
            right = _typed(connection, "rk", values, _arrow_type(kind))
        else:
            left = _typed(connection, "lk", values, _arrow_type(kind))
            right = SqliteRelation.from_arrow(connection, pa.table({"rk": text}))
        with pytest.raises(TimeValueError, match="'lk'.*'rk'"):
            _join(connection, left, right)

    def test_multi_key_text_vs_typed_timestamp_raises(self, connection: sqlite3.Connection) -> None:
        left = SqliteRelation.from_dict(connection, {"a": [1], "lk": NAIVE[:1]})
        right = SqliteRelation.from_arrow(
            connection, pa.table({"a": [1], "rk": pa.array([datetime(2024, 1, 1)], pa.timestamp("us"))})
        )
        link = make_merge_link(JoinType.INNER, Index(("a", "lk")), Index(("a", "rk")))
        with pytest.raises(TimeValueError, match="'lk'.*'rk'"):
            SqliteMergeEngine(connection).merge(left, right, link)

    def test_text_vs_integer_key_does_not_raise(self, connection: sqlite3.Connection) -> None:
        left = SqliteRelation.from_dict(connection, {"lk": ["1"]})
        right = SqliteRelation.from_dict(connection, {"rk": [1]})
        assert _join(connection, left, right).to_arrow_table().num_rows == 1

    def test_text_vs_text_keys_join_as_text(self, connection: sqlite3.Connection) -> None:
        left = SqliteRelation.from_dict(connection, {"lk": ["2025-06-02"]})
        right = SqliteRelation.from_dict(connection, {"rk": ["2025-06-02T00:00:00"]})
        assert _join(connection, left, right).to_arrow_table().num_rows == 0

    def test_equal_text_keys_match(self, connection: sqlite3.Connection) -> None:
        left = SqliteRelation.from_dict(connection, {"lk": NAIVE})
        right = SqliteRelation.from_dict(connection, {"rk": NAIVE})
        assert _join(connection, left, right).to_arrow_table().num_rows == len(NAIVE)

    def test_asof_text_by_key_vs_typed_timestamp_by_key_raises(self, connection: sqlite3.Connection) -> None:
        ts = pa.array([datetime(2024, 1, 1)], pa.timestamp("us"))
        left = SqliteRelation.from_arrow(connection, pa.table({"lk": NAIVE[:1], "lt": ts}))
        right = SqliteRelation.from_arrow(connection, pa.table({"rk": ts, "rt": ts}))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        link = make_merge_link(JoinType.ASOF, Index(("lk",)), Index(("rk",)), cfg)
        with pytest.raises(TimeValueError, match="'lk'.*'rk'"):
            SqliteMergeEngine(connection).merge(left, right, link)


_REPRO = ["2025-06-02 09:00:00"]
_TEXT_COLUMNS = [
    pytest.param(NAIVE, id="naive"),
    pytest.param(OFFSET, id="offset"),
    pytest.param(["2024-01-01", "2024-06-01"], id="date_only"),
    pytest.param(["2024-06-02", "2024-06-01T09:00:00"], id="mixed"),
    pytest.param(_REPRO, id="space_separated"),
    pytest.param(["not a date", "also not"], id="non_iso"),
    pytest.param([None, None], id="all_null"),
]
_BOUNDS = {
    "date": date(2024, 3, 1),
    "naive_datetime": datetime(2024, 3, 1),
    "repro_datetime": datetime(2025, 6, 2, 8, 30),
    "aware_datetime": datetime(2024, 3, 1, tzinfo=UTC),
    "numpy_us": np.datetime64("2024-03-01T00:00:00", "us"),
    "numpy_day": np.datetime64("2024-03-01", "D"),
    "pandas_timestamp": "pandas",
}
_STRING_CASES = (
    [pytest.param(NAIVE, k, FilterType.MIN, id=f"naive-{k}-min") for k in _BOUNDS if k != "repro_datetime"]
    + [
        pytest.param(
            c.values[0],
            "repro_datetime" if c.id == "space_separated" else "naive_datetime",
            FilterType.MIN,
            id=f"{c.id}-{'repro_datetime' if c.id == 'space_separated' else 'naive_datetime'}-min",
        )
        for c in _TEXT_COLUMNS
        if c.id != "naive"
    ]
    + [
        pytest.param(NAIVE, "naive_datetime", FilterType.RANGE, id="naive-naive_datetime-range"),
        pytest.param(NAIVE, "naive_datetime", FilterType.CATEGORICAL_INCLUSION, id="naive-naive_datetime-inclusion"),
    ]
)
_CASES = [pytest.param(*c.values, "string", id=c.id) for c in _STRING_CASES] + [
    pytest.param(NAIVE, "naive_datetime", FilterType.MIN, "large_string", id="large_string-naive_datetime-min"),
    pytest.param(NAIVE, "naive_datetime", FilterType.MIN, "dictionary", id="dictionary-naive_datetime-min"),
]


def _filter(filter_type: FilterType, bound: Any) -> SingleFilter:
    if filter_type is FilterType.MIN:
        params: dict[str, Any] = {"value": bound}
    elif filter_type is FilterType.RANGE:
        params = {"min": bound, "max": bound, "max_exclusive": False}
    else:
        params = {"values": [bound]}
    return SingleFilter(Feature("ts"), filter_type, params)


def _do_filter(rel: SqliteRelation, single: SingleFilter) -> Any:
    return SqliteFilterEngine.do_filter(rel, single)


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqliteIsoTextFilterGuard:
    @pytest.mark.parametrize(("values", "bound_kind", "filter_type", "arrow_type"), _CASES)
    def test_time_bound_on_text_raises(
        self,
        connection: sqlite3.Connection,
        values: list[str | None],
        bound_kind: str,
        filter_type: FilterType,
        arrow_type: str,
    ) -> None:
        if bound_kind == "pandas_timestamp":
            bound = pytest.importorskip("pandas").Timestamp("2024-03-01")
        else:
            bound = _BOUNDS[bound_kind]
        column = pa.array(values, pa.large_string() if arrow_type == "large_string" else pa.string())
        if arrow_type == "dictionary":
            column = column.dictionary_encode()
        rel = SqliteRelation.from_arrow(connection, pa.table({"ts": column}))
        with pytest.raises(TimeValueError, match="'ts'"):
            _do_filter(rel, _filter(filter_type, bound))

    def test_none_in_categorical_inclusion_on_text_does_not_raise(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"ts": pa.array(NAIVE + [None], pa.string())}))
        single = SingleFilter(Feature("ts"), FilterType.CATEGORICAL_INCLUSION, {"values": [None, NAIVE[0]]})
        assert _do_filter(rel, single).to_arrow_table().num_rows == 2

    def test_datetime_declared_table_raises(self, connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE declared (ts DATETIME)")
        connection.execute("INSERT INTO declared VALUES ('2025-06-02 09:00:00')")
        rel = SqliteRelation(connection, "declared")
        with pytest.raises(TimeValueError, match="'ts'"):
            _do_filter(rel, _filter(FilterType.MIN, datetime(2025, 6, 2, 8, 30)))

    def test_text_bound_on_text_compares_as_text(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": ["2024-01-01", "2024-06-01"]})
        result = _do_filter(rel, _filter(FilterType.MIN, "2024-03-01"))
        assert result.to_arrow_table().column("ts").to_pylist() == ["2024-06-01"]

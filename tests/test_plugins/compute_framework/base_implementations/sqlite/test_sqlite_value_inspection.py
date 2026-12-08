"""Tests for sqlite ISO-TEXT columns: classified as TEXT, with a private awareness guard.

The framework and both engines classify from the declared type only (ISO-8601 text is TEXT). The sqlite
equi-join and filter guards additionally check the awareness of ISO text against the other side.
"""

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

_TZ_MISMATCH = r"(?i)time[ -]?zone|awareness"


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqliteIsoTextClassification:
    @pytest.mark.parametrize("values", ISO_COLUMNS)
    def test_iso_text_column_is_text(self, connection: sqlite3.Connection, values: list[str]) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": values})
        assert SqliteFramework.column_semantics(rel, "ts") == ColumnSemantics(ColumnKind.TEXT)

    def test_plain_text_column_is_text(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(connection, {"name": ["Alice", "Bob"]})
        assert SqliteFramework.column_semantics(rel, "name") == ColumnSemantics(ColumnKind.TEXT)


def _typed(connection: sqlite3.Connection, values: list[datetime], aware: bool) -> SqliteRelation:
    arrow_type = pa.timestamp("us", tz="UTC") if aware else pa.timestamp("us")
    return SqliteRelation.from_arrow(connection, pa.table({"k": pa.array(values, arrow_type)}))


def _join(connection: sqlite3.Connection, left: Any, right: Any) -> Any:
    link = make_merge_link(JoinType.INNER, Index(("k",)), Index(("k",)))
    return SqliteMergeEngine(connection).merge(left, right, link)


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqliteIsoTextEquiJoinGuard:
    @pytest.mark.parametrize(
        "left_values, right_values",
        [(NAIVE, OFFSET), (OFFSET, NAIVE), (NAIVE, Z_SUFFIX), (Z_SUFFIX, NAIVE)],
        ids=["naive_vs_offset", "offset_vs_naive", "naive_vs_z", "z_vs_naive"],
    )
    def test_text_vs_text_awareness_mismatch_raises(
        self, connection: sqlite3.Connection, left_values: list[str], right_values: list[str]
    ) -> None:
        left = SqliteRelation.from_dict(connection, {"k": left_values})
        right = SqliteRelation.from_dict(connection, {"k": right_values})
        with pytest.raises(ValueError, match=_TZ_MISMATCH):
            _join(connection, left, right)

    @pytest.mark.parametrize("values", [NAIVE, OFFSET], ids=["naive", "offset"])
    def test_text_vs_text_same_awareness_joins(self, connection: sqlite3.Connection, values: list[str]) -> None:
        left = SqliteRelation.from_dict(connection, {"k": values})
        right = SqliteRelation.from_dict(connection, {"k": values})
        assert _join(connection, left, right) is not None

    @pytest.mark.parametrize("text_side", ["left", "right"])
    def test_naive_text_vs_aware_timestamp_raises(self, connection: sqlite3.Connection, text_side: str) -> None:
        text = SqliteRelation.from_dict(connection, {"k": NAIVE})
        typed = _typed(connection, [datetime(2024, 1, 1, tzinfo=UTC)], aware=True)
        left, right = (text, typed) if text_side == "left" else (typed, text)
        with pytest.raises(ValueError, match=_TZ_MISMATCH):
            _join(connection, left, right)

    @pytest.mark.parametrize("text_side", ["left", "right"])
    def test_aware_text_vs_naive_timestamp_raises(self, connection: sqlite3.Connection, text_side: str) -> None:
        text = SqliteRelation.from_dict(connection, {"k": OFFSET})
        typed = _typed(connection, [datetime(2024, 1, 1)], aware=False)
        left, right = (text, typed) if text_side == "left" else (typed, text)
        with pytest.raises(ValueError, match=_TZ_MISMATCH):
            _join(connection, left, right)

    def test_matching_text_and_timestamp_joins(self, connection: sqlite3.Connection) -> None:
        text = SqliteRelation.from_dict(connection, {"k": NAIVE})
        typed = _typed(connection, [datetime(2024, 1, 1)], aware=False)
        assert _join(connection, text, typed) is not None


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqliteIsoTextFilterGuard:
    @staticmethod
    def _min(bound: Any) -> SingleFilter:
        return SingleFilter(Feature("ts"), FilterType.MIN, {"value": bound})

    @pytest.mark.parametrize(
        "values, bound",
        [
            (NAIVE, datetime(2024, 3, 1, tzinfo=UTC)),
            (OFFSET, datetime(2024, 3, 1)),
            (Z_SUFFIX, datetime(2024, 3, 1)),
            (OFFSET, np.datetime64("2024-03-01T00:00:00")),
        ],
        ids=[
            "naive_text_aware_bound",
            "offset_text_naive_bound",
            "z_text_naive_bound",
            "offset_text_naive_numpy_bound",
        ],
    )
    def test_datetime_bound_against_other_awareness_raises(
        self, connection: sqlite3.Connection, values: list[str], bound: Any
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": values})
        with pytest.raises(ValueError, match=_TZ_MISMATCH):
            SqliteFilterEngine.do_filter(rel, self._min(bound))

    @pytest.mark.parametrize(
        "values, bound",
        [
            (["2024-01-01", "2024-06-01"], datetime(2024, 3, 1)),
            (NAIVE, date(2024, 3, 1)),
            (["2024-01-01", "2024-06-01"], np.datetime64("2024-03-01", "D")),
            (["2024-06-02", "2024-06-01T09:00:00"], datetime(2024, 3, 1)),
            (["2024-06-02", "2024-06-01T09:00:00"], date(2024, 3, 1)),
        ],
        ids=[
            "date_text_datetime_bound",
            "datetime_text_date_bound",
            "date_text_numpy_day_bound",
            "mixed_text_datetime_bound",
            "mixed_text_date_bound",
        ],
    )
    def test_date_datetime_mismatch_raises(self, connection: sqlite3.Connection, values: list[str], bound: Any) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": values})
        with pytest.raises(TimeValueError, match="'ts'"):
            SqliteFilterEngine.do_filter(rel, self._min(bound))

    def test_date_bound_on_date_text_selects_rows(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": ["2024-01-01", "2024-06-01"]})
        result = SqliteFilterEngine.do_filter(rel, self._min(date(2024, 3, 1)))
        assert result.to_arrow_table().column("ts").to_pylist() == ["2024-06-01"]

    @pytest.mark.parametrize(
        "values, bound",
        [
            (NAIVE, datetime(2024, 3, 1)),
            (OFFSET, datetime(2024, 3, 1, tzinfo=UTC)),
            (NAIVE, np.datetime64("2024-03-01T00:00:00")),
        ],
        ids=["naive", "aware", "naive_text_naive_numpy_bound"],
    )
    def test_datetime_bound_with_matching_awareness_passes(
        self, connection: sqlite3.Connection, values: list[str], bound: Any
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": values})
        assert SqliteFilterEngine.do_filter(rel, self._min(bound)) is not None

    @pytest.mark.parametrize("bound", [datetime(2024, 3, 1), datetime(2024, 3, 1, tzinfo=UTC)], ids=["naive", "aware"])
    def test_non_iso_text_column_with_datetime_bound_is_not_checked(
        self, connection: sqlite3.Connection, bound: datetime
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"ts": ["not a date", "also not"]})
        assert SqliteFilterEngine.do_filter(rel, self._min(bound)) is not None

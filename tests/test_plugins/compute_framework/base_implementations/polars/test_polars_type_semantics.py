"""Tests for the polars ``column_semantics`` introspector.

Covers DataFrame and LazyFrame inputs, naive/aware datetimes, numeric and string
columns, and timezone reporting.
"""

import pytest
from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.polars.polars_type_semantics import column_semantics

import logging

logger = logging.getLogger(__name__)

try:
    import polars as pl
except ImportError:
    logger.warning("Polars is not installed. Some tests will be skipped.")
    pl = None  # type: ignore


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsColumnSemantics:
    @pytest.fixture
    def df(self) -> Any:
        base = pl.DataFrame(
            {
                "ts_naive": [datetime(2021, 1, 1), datetime(2021, 1, 2)],
                "num": [1, 2],
                "s": ["a", "b"],
            }
        )
        return base.with_columns(pl.col("ts_naive").dt.replace_time_zone("UTC").alias("ts_aware"))

    def test_ts_naive(self, df: Any) -> None:
        sem = column_semantics(df, "ts_naive")
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_ts_aware(self, df: Any) -> None:
        sem = column_semantics(df, "ts_aware")
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_num(self, df: Any) -> None:
        sem = column_semantics(df, "num")
        assert sem.is_ordered is True
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_s(self, df: Any) -> None:
        sem = column_semantics(df, "s")
        assert sem.is_ordered is False
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_lazyframe_ts_aware(self, df: Any) -> None:
        sem = column_semantics(df.lazy(), "ts_aware")
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_lazyframe_num(self, df: Any) -> None:
        sem = column_semantics(df.lazy(), "num")
        assert sem.is_temporal is False
        assert sem.is_ordered is True


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsColumnSemanticsZone:
    def test_zoned_column_reports_tz(self) -> None:
        df = pl.DataFrame({"ts": [datetime(2021, 1, 1, 12)]}).with_columns(
            pl.col("ts").dt.replace_time_zone("America/New_York")
        )
        sem = column_semantics(df, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz == "America/New_York"

    def test_lazyframe_reports_tz(self) -> None:
        df = pl.DataFrame({"ts": [datetime(2021, 1, 1, 12)]}).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))
        assert column_semantics(df.lazy(), "ts").tz == "UTC"

    def test_naive_column_has_no_tz(self) -> None:
        df = pl.DataFrame({"ts": [datetime(2021, 1, 1, 12)]})
        assert column_semantics(df, "ts").tz is None


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsColumnKind:
    @pytest.mark.parametrize(
        "dtype, kind",
        [
            pytest.param(lambda: pl.Int64, "numeric", id="int"),
            pytest.param(lambda: pl.Float64, "numeric", id="float"),
            pytest.param(lambda: pl.Date, "date", id="date"),
            pytest.param(lambda: pl.Datetime("us"), "timestamp", id="naive"),
            pytest.param(lambda: pl.Datetime("us", "UTC"), "timestamp", id="aware"),
            pytest.param(lambda: pl.Duration("us"), "duration", id="duration"),
            pytest.param(lambda: pl.String, None, id="text"),
            pytest.param(lambda: pl.Boolean, None, id="bool"),
            pytest.param(lambda: pl.Time, "time", id="time_of_day"),
        ],
    )
    @pytest.mark.parametrize("lazy", [False, True])
    def test_kind(self, dtype: Any, kind: str | None, lazy: bool) -> None:
        df = pl.DataFrame({"c": pl.Series("c", [], dtype=dtype())})
        assert column_semantics(df.lazy() if lazy else df, "c").kind == kind

    @pytest.mark.parametrize(
        "dtype, expected",
        [
            pytest.param(lambda: pl.Int64, True, id="int"),
            pytest.param(lambda: pl.UInt8, True, id="uint"),
            pytest.param(lambda: pl.Float64, False, id="float"),
            pytest.param(lambda: pl.Boolean, False, id="bool"),
        ],
    )
    @pytest.mark.parametrize("lazy", [False, True])
    def test_is_integer(self, dtype: Any, expected: bool, lazy: bool) -> None:
        df = pl.DataFrame({"c": pl.Series("c", [], dtype=dtype())})
        assert column_semantics(df.lazy() if lazy else df, "c").is_integer is expected

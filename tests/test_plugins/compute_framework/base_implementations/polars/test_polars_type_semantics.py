"""Tests for the polars ``column_semantics`` introspector.

Covers DataFrame and LazyFrame inputs, naive/aware datetimes, numeric and string
columns, the Null dtype, and zone reporting.
"""

import pytest
from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda_plugins.compute_framework.base_implementations.polars.polars_type_semantics import column_semantics

import logging

logger = logging.getLogger(__name__)

try:
    import polars as pl
except ImportError:
    logger.warning("Polars is not installed. Some tests will be skipped.")
    pl = None  # type: ignore


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsColumnSemanticsZone:
    def test_zoned_column_reports_zone(self) -> None:
        df = pl.DataFrame({"ts": [datetime(2021, 1, 1, 12)]}).with_columns(
            pl.col("ts").dt.replace_time_zone("America/New_York")
        )
        sem = column_semantics(df, "ts")
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.zone == "America/New_York"

    def test_lazyframe_reports_zone(self) -> None:
        df = pl.DataFrame({"ts": [datetime(2021, 1, 1, 12)]}).with_columns(pl.col("ts").dt.replace_time_zone("UTC"))
        sem = column_semantics(df.lazy(), "ts")
        assert sem is not None
        assert sem.zone == "UTC"


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsColumnKind:
    @pytest.mark.parametrize(
        "dtype, expected",
        [
            pytest.param(lambda: pl.Int64, ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int"),
            pytest.param(lambda: pl.UInt8, ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="uint"),
            pytest.param(lambda: pl.Float64, ColumnSemantics(ColumnKind.NUMBER), id="float"),
            pytest.param(lambda: pl.Date, ColumnSemantics(ColumnKind.DATE), id="date"),
            pytest.param(
                lambda: pl.Datetime("us"), ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND), id="naive"
            ),
            pytest.param(
                lambda: pl.Datetime("ms"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MILLISECOND),
                id="naive_ms",
            ),
            pytest.param(
                lambda: pl.Datetime("ns"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.NANOSECOND),
                id="naive_ns",
            ),
            pytest.param(
                lambda: pl.Datetime("us", "UTC"),
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
                id="aware",
            ),
            pytest.param(
                lambda: pl.Duration("us"),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
                id="duration",
            ),
            pytest.param(
                lambda: pl.Duration("ns"),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.NANOSECOND),
                id="duration_ns",
            ),
            pytest.param(lambda: pl.String, ColumnSemantics(ColumnKind.TEXT), id="text"),
            pytest.param(lambda: pl.Categorical, ColumnSemantics(ColumnKind.TEXT), id="categorical"),
            pytest.param(lambda: pl.Enum(["a", "b"]), ColumnSemantics(ColumnKind.TEXT), id="enum"),
            pytest.param(lambda: pl.Boolean, ColumnSemantics(ColumnKind.BOOLEAN), id="bool"),
            pytest.param(
                lambda: pl.Time, ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.NANOSECOND), id="time_of_day"
            ),
            pytest.param(lambda: pl.Binary, ColumnSemantics(ColumnKind.OTHER), id="binary"),
            pytest.param(lambda: pl.List(pl.Int64), ColumnSemantics(ColumnKind.OTHER), id="list"),
            pytest.param(lambda: pl.Null, None, id="null"),
        ],
    )
    @pytest.mark.parametrize("lazy", [False, True])
    def test_kind(self, dtype: Any, expected: ColumnSemantics | None, lazy: bool) -> None:
        df = pl.DataFrame({"c": pl.Series("c", [], dtype=dtype())})
        assert column_semantics(df.lazy() if lazy else df, "c") == expected

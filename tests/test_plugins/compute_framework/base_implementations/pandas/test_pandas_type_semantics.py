"""Tests for the pandas ``column_semantics`` introspector.

Covers naive/aware datetime, numeric and string columns, ArrowDtype-backed columns,
object columns classified through ``infer_dtype``, and zone reporting through ``ColumnSemantics``.
"""

import logging
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_type_semantics import column_semantics

logger = logging.getLogger(__name__)

try:
    import pandas as pd
    import pyarrow as pa
except ImportError:
    logger.warning("Pandas or PyArrow is not installed. Some tests will be skipped.")
    pd = None
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasArrowDtypeColumnSemantics:
    """ArrowDtype columns are introspected via their pyarrow type."""

    def test_arrow_timestamp_aware(self) -> None:
        df = pd.DataFrame({"ts": pd.array([0, 1], dtype=pd.ArrowDtype(pa.timestamp("us", tz="UTC")))})
        assert column_semantics(df, "ts") == ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC")

    def test_arrow_timestamp_naive(self) -> None:
        df = pd.DataFrame({"ts": pd.array([0, 1], dtype=pd.ArrowDtype(pa.timestamp("us")))})
        assert column_semantics(df, "ts") == ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)

    def test_arrow_int64_is_an_integer_number(self) -> None:
        df = pd.DataFrame({"n": pd.array([1, 2], dtype=pd.ArrowDtype(pa.int64()))})
        assert column_semantics(df, "n") == ColumnSemantics(ColumnKind.NUMBER, is_integer=True)

    def test_arrow_null_type_is_none(self) -> None:
        df = pd.DataFrame({"n": pd.array([None, None], dtype=pd.ArrowDtype(pa.null()))})
        assert column_semantics(df, "n") is None


@pytest.mark.skipif(pd is None, reason="Pandas is not installed. Skipping this test.")
class TestPandasColumnSemanticsZone:
    @pytest.mark.parametrize(
        "zone, expected",
        [("America/New_York", "America/New_York"), ("UTC", "UTC"), ("+05:30", "+05:30")],
    )
    def test_zoned_column_reports_zone(self, zone: str, expected: str) -> None:
        if zone.startswith("+"):
            from datetime import timezone

            tz: Any = timezone(timedelta(hours=5, minutes=30))
        else:
            tz = zone
        df = pd.DataFrame({"ts": pd.to_datetime(["2021-01-01 12:00:00"]).tz_localize("UTC").tz_convert(tz)})
        sem = column_semantics(df, "ts")
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.zone == expected

    def test_unnameable_tz_is_instant_with_unknown_zone(self) -> None:
        from tests.helpers.time_zones import MyZone

        df = pd.DataFrame({"ts": pd.to_datetime(["2021-01-01 12:00:00"]).tz_localize("UTC").tz_convert(MyZone())})
        sem = column_semantics(df, "ts")
        assert sem is not None
        assert sem.kind is ColumnKind.INSTANT
        assert sem.zone is None


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasColumnKind:
    @pytest.mark.parametrize(
        "series, expected",
        [
            pytest.param(lambda: pd.Series([1, 2]), ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int"),
            pytest.param(lambda: pd.Series([1.5, 2.5]), ColumnSemantics(ColumnKind.NUMBER), id="float"),
            pytest.param(
                lambda: pd.Series(pd.to_datetime(["2021-01-01"])).astype("datetime64[ns]"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.NANOSECOND),
                id="naive_ns",
            ),
            pytest.param(
                lambda: pd.Series(pd.to_datetime(["2021-01-01"])).astype("datetime64[us]"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
                id="naive_us",
            ),
            pytest.param(
                lambda: pd.Series(pd.to_datetime(["2021-01-01"]).tz_localize("UTC")).astype("datetime64[ns, UTC]"),
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.NANOSECOND, zone="UTC"),
                id="aware",
            ),
            pytest.param(
                lambda: pd.Series(pd.to_timedelta([1, 2], unit="s")).astype("timedelta64[us]"),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
                id="timedelta",
            ),
            pytest.param(lambda: pd.Series(["a", "b"]), ColumnSemantics(ColumnKind.TEXT), id="text"),
            pytest.param(
                lambda: pd.Series(pd.array(["a", "b"], dtype="string")),
                ColumnSemantics(ColumnKind.TEXT),
                id="string_dtype",
            ),
            pytest.param(lambda: pd.Series([True, False]), ColumnSemantics(ColumnKind.BOOLEAN), id="bool"),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.date32()))),
                ColumnSemantics(ColumnKind.DATE),
                id="arrow_date32",
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.int64()))),
                ColumnSemantics(ColumnKind.NUMBER, is_integer=True),
                id="arrow_int",
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.timestamp("us")))),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
                id="arrow_ts",
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.duration("us")))),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
                id="arrow_dur",
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.time64("us")))),
                ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND),
                id="arrow_time_of_day",
            ),
            pytest.param(
                lambda: pd.Series(pd.array([1, None], dtype="Int64")),
                ColumnSemantics(ColumnKind.NUMBER, is_integer=True),
                id="nullable_int",
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0.5], dtype=pd.ArrowDtype(pa.float64()))),
                ColumnSemantics(ColumnKind.NUMBER),
                id="arrow_float",
            ),
            pytest.param(
                lambda: pd.Series(["a", "b"], dtype="category"), ColumnSemantics(ColumnKind.TEXT), id="category_text"
            ),
            pytest.param(
                lambda: pd.Series([1, 2], dtype="category"), ColumnSemantics(ColumnKind.OTHER), id="category_int"
            ),
        ],
    )
    def test_kind(self, series: Any, expected: ColumnSemantics) -> None:
        df = pd.DataFrame({"c": series()})
        assert column_semantics(df, "c") == expected


@pytest.mark.skipif(pd is None, reason="Pandas is not installed. Skipping this test.")
class TestPandasObjectColumnKind:
    """Object columns are classified by value through ``pd.api.types.infer_dtype``."""

    @pytest.mark.parametrize(
        "values, expected",
        [
            pytest.param([date(2024, 1, 1), date(2024, 1, 2)], ColumnSemantics(ColumnKind.DATE), id="date"),
            pytest.param([date(2024, 1, 1), None], ColumnSemantics(ColumnKind.DATE), id="date_with_null"),
            pytest.param([date(2024, 1, 1), pd.NaT], ColumnSemantics(ColumnKind.DATE), id="date_with_nat"),
            pytest.param([date(2024, 1, 1), "2024-01-02"], ColumnSemantics(ColumnKind.OTHER), id="date_and_str"),
            pytest.param([time(12, 30)], ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND), id="time"),
            pytest.param(
                [timedelta(seconds=5)], ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND), id="timedelta"
            ),
            pytest.param(["a", "b"], ColumnSemantics(ColumnKind.TEXT), id="string"),
            pytest.param(["2024-01-01"], ColumnSemantics(ColumnKind.TEXT), id="iso_text"),
            pytest.param([True, False], ColumnSemantics(ColumnKind.BOOLEAN), id="bool"),
            pytest.param([1, 2], ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int"),
            pytest.param([1, 2.5], ColumnSemantics(ColumnKind.NUMBER), id="int_and_float"),
            pytest.param([1.5, 2.5], ColumnSemantics(ColumnKind.NUMBER), id="float"),
            pytest.param([Decimal("1.5")], ColumnSemantics(ColumnKind.NUMBER), id="decimal"),
            pytest.param(
                [datetime(2024, 1, 1)],
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
                id="naive_datetime",
            ),
            pytest.param(
                [datetime(2024, 1, 1, tzinfo=UTC)],
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
                id="aware_datetime",
            ),
            pytest.param(
                [datetime(2024, 1, 1), datetime(2024, 1, 1, tzinfo=UTC)],
                ColumnSemantics(ColumnKind.OTHER),
                id="naive_and_aware",
            ),
            pytest.param(
                [datetime(2024, 1, 1, tzinfo=UTC), date(2024, 1, 1)],
                ColumnSemantics(ColumnKind.OTHER),
                id="aware_datetime_and_date",
            ),
            pytest.param(
                [date(2024, 1, 1), datetime(2024, 1, 1)],
                ColumnSemantics(ColumnKind.OTHER),
                id="date_and_naive_datetime",
            ),
            pytest.param([time(12, 30, tzinfo=UTC)], ColumnSemantics(ColumnKind.OTHER), id="aware_time"),
            pytest.param(["a", 1], ColumnSemantics(ColumnKind.OTHER), id="mixed"),
            pytest.param([b"x"], ColumnSemantics(ColumnKind.OTHER), id="bytes"),
            pytest.param([], None, id="empty"),
            pytest.param([None, None], None, id="all_null"),
        ],
    )
    def test_object_column(self, values: list[Any], expected: ColumnSemantics | None) -> None:
        df = pd.DataFrame({"c": pd.Series(values, dtype=object)})
        assert column_semantics(df, "c") == expected

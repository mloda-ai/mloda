"""Tests for the pandas ``column_semantics`` introspector.

Covers naive/aware datetime, numeric and string columns, ArrowDtype-backed columns,
and timezone reporting through ``ColumnSemantics``.
"""

import logging
from datetime import date, datetime
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_type_semantics import column_semantics

logger = logging.getLogger(__name__)

try:
    import pandas as pd
    import pyarrow as pa
except ImportError:
    logger.warning("Pandas or PyArrow is not installed. Some tests will be skipped.")
    pd = None
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pd is None, reason="Pandas is not installed. Skipping this test.")
class TestPandasColumnSemantics:
    @pytest.fixture
    def df(self) -> Any:
        naive = pd.to_datetime(["2021-01-01 00:00:00", "2021-01-02 00:00:00"])
        return pd.DataFrame(
            {
                "ts_naive": naive,
                "ts_aware": naive.tz_localize("UTC"),
                "num": [1, 2],
                "s": ["a", "b"],
                "d": [date(2021, 1, 1), date(2021, 1, 2)],
            }
        )

    def test_d(self, df: Any) -> None:
        sem = column_semantics(df, "d")
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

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


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasArrowDtypeColumnSemantics:
    """ArrowDtype columns are introspected via their pyarrow type."""

    def test_arrow_timestamp_aware(self) -> None:
        df = pd.DataFrame({"ts": pd.array([0, 1], dtype=pd.ArrowDtype(pa.timestamp("us", tz="UTC")))})
        sem = column_semantics(df, "ts")
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_temporal is True
        assert sem.is_ordered is True
        assert sem.is_tz_aware is True

    def test_arrow_timestamp_naive(self) -> None:
        df = pd.DataFrame({"ts": pd.array([0, 1], dtype=pd.ArrowDtype(pa.timestamp("us")))})
        sem = column_semantics(df, "ts")
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_arrow_int64_is_ordered_not_temporal(self) -> None:
        df = pd.DataFrame({"n": pd.array([1, 2], dtype=pd.ArrowDtype(pa.int64()))})
        sem = column_semantics(df, "n")
        assert sem.is_temporal is False
        assert sem.is_ordered is True


@pytest.mark.skipif(pd is None, reason="Pandas is not installed. Skipping this test.")
class TestPandasColumnSemanticsZone:
    @pytest.mark.parametrize(
        "zone, expected",
        [("America/New_York", "America/New_York"), ("UTC", "UTC"), ("+05:30", "+05:30")],
    )
    def test_zoned_column_reports_tz(self, zone: str, expected: str) -> None:
        if zone.startswith("+"):
            from datetime import timedelta, timezone

            tz: Any = timezone(timedelta(hours=5, minutes=30))
        else:
            tz = zone
        df = pd.DataFrame({"ts": pd.to_datetime(["2021-01-01 12:00:00"]).tz_localize("UTC").tz_convert(tz)})
        sem = column_semantics(df, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz == expected

    def test_unnameable_tz_is_aware_with_unknown_zone(self) -> None:
        from tests.helpers.time_zones import MyZone

        df = pd.DataFrame({"ts": pd.to_datetime(["2021-01-01 12:00:00"]).tz_localize("UTC").tz_convert(MyZone())})
        sem = column_semantics(df, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz is None

    def test_naive_column_has_no_tz(self) -> None:
        df = pd.DataFrame({"ts": pd.to_datetime(["2021-01-01 12:00:00"])})
        assert column_semantics(df, "ts").tz is None


@pytest.mark.skipif(pd is None or pa is None, reason="Pandas or PyArrow is not installed. Skipping this test.")
class TestPandasColumnKind:
    @pytest.mark.parametrize(
        "series, kind",
        [
            pytest.param(lambda: pd.Series([1, 2]), "numeric", id="int"),
            pytest.param(lambda: pd.Series([1.5, 2.5]), "numeric", id="float"),
            pytest.param(lambda: pd.Series(pd.to_datetime(["2021-01-01"])), "timestamp", id="naive"),
            pytest.param(lambda: pd.Series(pd.to_datetime(["2021-01-01"]).tz_localize("UTC")), "timestamp", id="aware"),
            pytest.param(lambda: pd.Series(pd.to_timedelta([1, 2], unit="s")), "duration", id="timedelta"),
            pytest.param(lambda: pd.Series(["a", "b"]), None, id="text"),
            pytest.param(lambda: pd.Series([True, False]), None, id="bool"),
            pytest.param(lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.date32()))), "date", id="arrow_date32"),
            pytest.param(lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.int64()))), "numeric", id="arrow_int"),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.timestamp("us")))), "timestamp", id="arrow_ts"
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.duration("us")))), "duration", id="arrow_dur"
            ),
            pytest.param(
                lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.time64("us")))), "time", id="arrow_time_of_day"
            ),
            pytest.param(lambda: pd.Series([date(2021, 1, 1), date(2021, 1, 2)]), "date", id="object_date"),
            pytest.param(lambda: pd.Series([date(2021, 1, 1), None]), "date", id="object_date_none"),
            pytest.param(lambda: pd.Series([date(2021, 1, 1), pd.NaT]), "date", id="object_date_nat"),
            pytest.param(lambda: pd.Series([date(2021, 1, 1), datetime(2021, 1, 2)]), None, id="object_date_datetime"),
            pytest.param(lambda: pd.Series([date(2021, 1, 1), "2021-01-02"]), None, id="object_date_str"),
            pytest.param(lambda: pd.Series([None, None], dtype=object), None, id="object_all_none"),
            pytest.param(lambda: pd.Series([], dtype=object), None, id="object_zero_rows"),
        ],
    )
    def test_kind(self, series: Any, kind: str | None) -> None:
        df = pd.DataFrame({"c": series()})
        assert column_semantics(df, "c").kind == kind

    @pytest.mark.parametrize(
        ("values", "ordered"),
        [([], True), ([None, None], False)],
        ids=["object_zero_rows", "object_all_none_with_rows"],
    )
    def test_object_column_ordered_only_when_empty(self, values: list[Any], ordered: bool) -> None:
        """A zero-row object column reports ordered, not temporal; all-None rows stay non-ordered."""
        sem = column_semantics(pd.DataFrame({"c": pd.Series(values, dtype=object)}), "c")
        assert sem.is_ordered is ordered
        assert sem.is_temporal is False

    @pytest.mark.parametrize(
        "series, expected",
        [
            pytest.param(lambda: pd.Series([1, 2]), True, id="int"),
            pytest.param(lambda: pd.Series(pd.array([1, None], dtype="Int64")), True, id="nullable_int"),
            pytest.param(lambda: pd.Series([1.5, 2.5]), False, id="float"),
            pytest.param(lambda: pd.Series([True, False]), False, id="bool"),
            pytest.param(lambda: pd.Series(pd.array([0], dtype=pd.ArrowDtype(pa.int64()))), True, id="arrow_int"),
            pytest.param(
                lambda: pd.Series(pd.array([0.5], dtype=pd.ArrowDtype(pa.float64()))), False, id="arrow_float"
            ),
        ],
    )
    def test_is_integer(self, series: Any, expected: bool) -> None:
        assert column_semantics(pd.DataFrame({"c": series()}), "c").is_integer is expected

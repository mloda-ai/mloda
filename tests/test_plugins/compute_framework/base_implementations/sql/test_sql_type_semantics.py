"""Tests for the SQL-family ``column_semantics_from_arrow`` helper.

Covers the kind, unit, zone and is_integer read off each Arrow type, including null types
(nothing to classify) and types outside the kinds (OTHER).
"""

from typing import Any

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda_plugins.compute_framework.base_implementations.sql.sql_type_semantics import column_semantics_from_arrow

import logging

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqlColumnSemanticsFromArrow:
    @pytest.mark.parametrize(
        "arrow_type, expected",
        [
            pytest.param(
                lambda: pa.timestamp("us"), ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND), id="naive"
            ),
            pytest.param(
                lambda: pa.timestamp("s"), ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.SECOND), id="naive_s"
            ),
            pytest.param(
                lambda: pa.timestamp("ms"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MILLISECOND),
                id="naive_ms",
            ),
            pytest.param(
                lambda: pa.timestamp("ns"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.NANOSECOND),
                id="naive_ns",
            ),
            pytest.param(
                lambda: pa.timestamp("us", "UTC"),
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
                id="aware",
            ),
            pytest.param(lambda: pa.date32(), ColumnSemantics(ColumnKind.DATE), id="date32"),
            pytest.param(lambda: pa.date64(), ColumnSemantics(ColumnKind.DATE), id="date64"),
            pytest.param(
                lambda: pa.time64("us"), ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND), id="time64"
            ),
            pytest.param(
                lambda: pa.time32("s"), ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.SECOND), id="time32"
            ),
            pytest.param(
                lambda: pa.duration("us"),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
                id="duration",
            ),
            pytest.param(
                lambda: pa.duration("ns"),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.NANOSECOND),
                id="duration_ns",
            ),
            pytest.param(lambda: pa.int64(), ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int"),
            pytest.param(lambda: pa.uint8(), ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="uint"),
            pytest.param(lambda: pa.float64(), ColumnSemantics(ColumnKind.NUMBER), id="float"),
            pytest.param(lambda: pa.decimal128(5, 2), ColumnSemantics(ColumnKind.NUMBER), id="decimal"),
            pytest.param(lambda: pa.bool_(), ColumnSemantics(ColumnKind.BOOLEAN), id="bool"),
            pytest.param(lambda: pa.string(), ColumnSemantics(ColumnKind.TEXT), id="string"),
            pytest.param(lambda: pa.large_string(), ColumnSemantics(ColumnKind.TEXT), id="large_string"),
            pytest.param(lambda: pa.string_view(), ColumnSemantics(ColumnKind.TEXT), id="string_view"),
            pytest.param(lambda: pa.month_day_nano_interval(), ColumnSemantics(ColumnKind.OTHER), id="interval"),
            pytest.param(lambda: pa.binary(), ColumnSemantics(ColumnKind.OTHER), id="binary"),
            pytest.param(lambda: pa.list_(pa.int64()), ColumnSemantics(ColumnKind.OTHER), id="list"),
            pytest.param(lambda: pa.struct([("a", pa.int64())]), ColumnSemantics(ColumnKind.OTHER), id="struct"),
            pytest.param(
                lambda: pa.dictionary(pa.int32(), pa.string()), ColumnSemantics(ColumnKind.TEXT), id="dict_string"
            ),
            pytest.param(
                lambda: pa.dictionary(pa.int32(), pa.large_string()),
                ColumnSemantics(ColumnKind.TEXT),
                id="dict_large_string",
            ),
            pytest.param(
                lambda: pa.dictionary(pa.int32(), pa.int64()), ColumnSemantics(ColumnKind.OTHER), id="dict_int64"
            ),
            pytest.param(
                lambda: pa.dictionary(pa.int32(), pa.timestamp("us")),
                ColumnSemantics(ColumnKind.OTHER),
                id="dict_timestamp",
            ),
            pytest.param(lambda: pa.null(), None, id="null"),
        ],
    )
    def test_semantics(self, arrow_type: Any, expected: ColumnSemantics | None) -> None:
        assert column_semantics_from_arrow(arrow_type()) == expected

    def test_iso_text_is_text(self) -> None:
        assert column_semantics_from_arrow(pa.large_string()) == ColumnSemantics(ColumnKind.TEXT)


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqlColumnSemanticsZone:
    @pytest.mark.parametrize("zone", ["UTC", "America/New_York", "+05:30"])
    def test_zoned_timestamp_reports_zone(self, zone: str) -> None:
        sem = column_semantics_from_arrow(pa.timestamp("us", tz=zone))
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.zone == zone

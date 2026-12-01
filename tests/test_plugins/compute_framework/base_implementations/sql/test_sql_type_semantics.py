"""Tests for the SQL-family ``column_semantics_from_arrow`` helper.

Covers timestamp/int/string Arrow types, the zone read off an Arrow timestamp type, and
ISO-TEXT value samples on string-like types (large_string).
"""

from typing import Any

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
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
    def test_timestamp_naive(self) -> None:
        sem = column_semantics_from_arrow(pa.timestamp("us"))
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_timestamp_aware(self) -> None:
        sem = column_semantics_from_arrow(pa.timestamp("us", "UTC"))
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_int(self) -> None:
        sem = column_semantics_from_arrow(pa.int64())
        assert sem.is_ordered is True
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_string(self) -> None:
        sem = column_semantics_from_arrow(pa.string())
        assert sem.is_ordered is False
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_interval_is_not_ordered(self) -> None:
        sem = column_semantics_from_arrow(pa.month_day_nano_interval())
        assert sem.is_ordered is False

    def test_large_string_value_sample_classifies_temporal(self) -> None:
        # pa.types.is_string() is False for large_string, so value-inspection must also
        # cover large_string (and string_view) column types.
        sem = column_semantics_from_arrow(pa.large_string(), value_sample=["2024-01-01T00:00:00"])
        assert sem.is_temporal is True
        assert sem.is_ordered is False


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqlColumnSemanticsZone:
    @pytest.mark.parametrize("zone", ["UTC", "America/New_York", "+05:30"])
    def test_zoned_timestamp_reports_tz(self, zone: str) -> None:
        sem = column_semantics_from_arrow(pa.timestamp("us", tz=zone))
        assert sem.is_tz_aware is True
        assert sem.tz == zone

    def test_naive_timestamp_has_no_tz(self) -> None:
        sem = column_semantics_from_arrow(pa.timestamp("us"))
        assert sem.tz is None


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestSqlColumnKind:
    @pytest.mark.parametrize(
        "arrow_type, kind",
        [
            pytest.param(lambda: pa.int32(), "numeric", id="int"),
            pytest.param(lambda: pa.float64(), "numeric", id="float"),
            pytest.param(lambda: pa.date32(), "date", id="date32"),
            pytest.param(lambda: pa.timestamp("us"), "timestamp", id="naive"),
            pytest.param(lambda: pa.timestamp("us", "UTC"), "timestamp", id="aware"),
            pytest.param(lambda: pa.duration("us"), "duration", id="duration"),
            pytest.param(lambda: pa.string(), None, id="text"),
            pytest.param(lambda: pa.bool_(), None, id="bool"),
            pytest.param(lambda: pa.time64("us"), "time", id="time_of_day"),
            pytest.param(lambda: pa.time32("s"), "time", id="time32"),
        ],
    )
    def test_kind(self, arrow_type: Any, kind: str | None) -> None:
        assert column_semantics_from_arrow(arrow_type()).kind == kind

    @pytest.mark.parametrize(
        "arrow_type, expected",
        [
            pytest.param(lambda: pa.int32(), True, id="int"),
            pytest.param(lambda: pa.uint8(), True, id="uint"),
            pytest.param(lambda: pa.float64(), False, id="float"),
            pytest.param(lambda: pa.bool_(), False, id="bool"),
            pytest.param(lambda: pa.duration("us"), False, id="duration"),
        ],
    )
    def test_is_integer(self, arrow_type: Any, expected: bool) -> None:
        assert column_semantics_from_arrow(arrow_type()).is_integer is expected

    def test_iso_text_value_sample_has_no_kind(self) -> None:
        assert column_semantics_from_arrow(pa.large_string(), value_sample=["2024-01-01T00:00:00"]).kind is None

"""Tests for the pyarrow ``column_semantics`` introspector.

Covers the kind, unit, zone and is_integer of each column type through ``ColumnSemantics``.
"""

import pytest
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_type_semantics import column_semantics

import logging

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestPyArrowColumnKind:
    @pytest.mark.parametrize(
        "arrow_type, expected",
        [
            pytest.param(lambda: pa.int64(), ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int"),
            pytest.param(lambda: pa.float64(), ColumnSemantics(ColumnKind.NUMBER), id="float"),
            pytest.param(lambda: pa.decimal128(5, 2), ColumnSemantics(ColumnKind.NUMBER), id="decimal"),
            pytest.param(lambda: pa.date32(), ColumnSemantics(ColumnKind.DATE), id="date32"),
            pytest.param(lambda: pa.date64(), ColumnSemantics(ColumnKind.DATE), id="date64"),
            pytest.param(
                lambda: pa.timestamp("us"), ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND), id="naive"
            ),
            pytest.param(
                lambda: pa.timestamp("ms", "UTC"),
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MILLISECOND, zone="UTC"),
                id="aware",
            ),
            pytest.param(
                lambda: pa.duration("us"),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
                id="duration",
            ),
            pytest.param(lambda: pa.string(), ColumnSemantics(ColumnKind.TEXT), id="text"),
            pytest.param(lambda: pa.bool_(), ColumnSemantics(ColumnKind.BOOLEAN), id="bool"),
            pytest.param(
                lambda: pa.time64("us"),
                ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND),
                id="time_of_day",
            ),
            pytest.param(lambda: pa.month_day_nano_interval(), ColumnSemantics(ColumnKind.OTHER), id="interval"),
            pytest.param(lambda: pa.binary(), ColumnSemantics(ColumnKind.OTHER), id="binary"),
            pytest.param(lambda: pa.null(), None, id="null"),
        ],
    )
    def test_kind(self, arrow_type: Any, expected: ColumnSemantics | None) -> None:
        table = pa.table({"c": pa.array([], arrow_type())})
        assert column_semantics(table, "c") == expected

"""Tests for the pyarrow ``column_semantics`` introspector.

Covers naive/aware timestamp, integer and string columns through ``ColumnSemantics``.
"""

import pytest
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_type_semantics import column_semantics

import logging

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestPyArrowColumnSemantics:
    @pytest.fixture
    def table(self) -> Any:
        return pa.table(
            {
                "ts_naive": pa.array([0, 1], pa.timestamp("us")),
                "ts_aware": pa.array([0, 1], pa.timestamp("us", "UTC")),
                "num": pa.array([1, 2], pa.int64()),
                "s": pa.array(["a", "b"], pa.string()),
            }
        )

    def test_ts_naive(self, table: Any) -> None:
        sem = column_semantics(table, "ts_naive")
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_ts_aware(self, table: Any) -> None:
        sem = column_semantics(table, "ts_aware")
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_num(self, table: Any) -> None:
        sem = column_semantics(table, "num")
        assert sem.is_ordered is True
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_s(self, table: Any) -> None:
        sem = column_semantics(table, "s")
        assert sem.is_ordered is False
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False


@pytest.mark.skipif(pa is None, reason="PyArrow is not installed. Skipping this test.")
class TestPyArrowColumnKind:
    @pytest.mark.parametrize(
        "arrow_type, kind",
        [
            pytest.param(lambda: pa.int64(), "numeric", id="int"),
            pytest.param(lambda: pa.float64(), "numeric", id="float"),
            pytest.param(lambda: pa.decimal128(5, 2), "numeric", id="decimal"),
            pytest.param(lambda: pa.date32(), "date", id="date32"),
            pytest.param(lambda: pa.date64(), "date", id="date64"),
            pytest.param(lambda: pa.timestamp("us"), "timestamp", id="naive"),
            pytest.param(lambda: pa.timestamp("ms", "UTC"), "timestamp", id="aware"),
            pytest.param(lambda: pa.duration("us"), "duration", id="duration"),
            pytest.param(lambda: pa.string(), None, id="text"),
            pytest.param(lambda: pa.bool_(), None, id="bool"),
            pytest.param(lambda: pa.time64("us"), "time", id="time_of_day"),
        ],
    )
    def test_kind(self, arrow_type: Any, kind: str | None) -> None:
        table = pa.table({"c": pa.array([], arrow_type())})
        assert column_semantics(table, "c").kind == kind

    @pytest.mark.parametrize(
        "arrow_type, expected",
        [
            pytest.param(lambda: pa.int64(), True, id="int"),
            pytest.param(lambda: pa.float64(), False, id="float"),
            pytest.param(lambda: pa.decimal128(5, 2), False, id="decimal"),
            pytest.param(lambda: pa.bool_(), False, id="bool"),
        ],
    )
    def test_is_integer(self, arrow_type: Any, expected: bool) -> None:
        table = pa.table({"c": pa.array([], arrow_type())})
        assert column_semantics(table, "c").is_integer is expected

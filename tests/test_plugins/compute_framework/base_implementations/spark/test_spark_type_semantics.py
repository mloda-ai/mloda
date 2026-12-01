"""Tests for the spark ``column_semantics`` introspector.

Covers timestamp/numeric/string columns. A TimestampType column is aware only when its
field metadata records a zone under ``TIME_ZONE_METADATA_KEY``; TimestampNTZType stays naive.
"""

import pytest
from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.spark.spark_type_semantics import column_semantics

# Import shared fixtures and availability flags from conftest.py
from tests.test_plugins.compute_framework.base_implementations.spark.conftest import (
    PYSPARK_AVAILABLE,
    SKIP_REASON,
)

if PYSPARK_AVAILABLE:
    from pyspark.sql.types import (
        StructType,
        StructField,
        StringType,
        LongType,
        TimestampType,
        TimestampNTZType,
    )
else:
    StructType = None
    StructField = None
    StringType = None
    LongType = None
    TimestampType = None
    TimestampNTZType = None


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason=SKIP_REASON or "PySpark is not available")
class TestSparkColumnSemantics:
    @pytest.fixture
    def sdf(self, spark_session: Any) -> Any:
        schema = StructType(
            [
                StructField("ts_naive", TimestampNTZType()),
                StructField("ts_aware", TimestampType()),
                StructField("num", LongType()),
                StructField("s", StringType()),
            ]
        )
        rows = [
            (datetime(2021, 1, 1), datetime(2021, 1, 1), 1, "a"),
            (datetime(2021, 1, 2), datetime(2021, 1, 2), 2, "b"),
        ]
        return spark_session.createDataFrame(rows, schema=schema)

    def test_ts_naive(self, sdf: Any) -> None:
        sem = column_semantics(sdf, "ts_naive")
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_ts_aware(self, sdf: Any) -> None:
        # Without zone metadata a TimestampType column is reported naive; is_temporal stays True.
        sem = column_semantics(sdf, "ts_aware")
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_num(self, sdf: Any) -> None:
        sem = column_semantics(sdf, "num")
        assert sem.is_ordered is True
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_s(self, sdf: Any) -> None:
        sem = column_semantics(sdf, "s")
        assert sem.is_ordered is False
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False


def _stub_frame(**fields: Any) -> Any:
    """A JVM-free stand-in for a Spark DataFrame: ``.schema`` and ``.columns`` only."""
    from types import SimpleNamespace

    types = pytest.importorskip("pyspark.sql.types")
    schema = types.StructType(
        [types.StructField(name, make(types), metadata=meta) for name, (make, meta) in fields.items()]
    )
    return SimpleNamespace(schema=schema, columns=list(fields))


class TestSparkZoneMetadata:
    def test_recorded_zone_is_aware_with_tz(self) -> None:
        frame = _stub_frame(ts=(lambda t: t.TimestampType(), {"mloda.time_zone": "America/New_York"}))
        sem = column_semantics(frame, "ts")
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True
        assert sem.tz == "America/New_York"

    def test_no_metadata_is_unchanged(self) -> None:
        frame = _stub_frame(ts=(lambda t: t.TimestampType(), {}))
        sem = column_semantics(frame, "ts")
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False
        assert sem.tz is None

    def test_ntz_column_stays_naive(self) -> None:
        frame = _stub_frame(ts=(lambda t: t.TimestampNTZType(), {}))
        assert column_semantics(frame, "ts").is_tz_aware is False

    def test_time_zone_reads_the_metadata_key(self) -> None:
        from mloda_plugins.compute_framework.base_implementations.spark import spark_type_semantics as mod

        frame = _stub_frame(
            a=(lambda t: t.TimestampType(), {mod.TIME_ZONE_METADATA_KEY: "Asia/Kolkata"}),
            b=(lambda t: t.TimestampType(), {}),
            c=(lambda t: t.LongType(), {}),
        )
        assert mod.TIME_ZONE_METADATA_KEY == "mloda.time_zone"
        assert mod.time_zone(frame, "a") == "Asia/Kolkata"
        assert mod.time_zone(frame, "b") is None
        assert mod.time_zone(frame, "c") is None


class TestSparkColumnKind:
    @pytest.mark.parametrize(
        "make_type, kind",
        [
            pytest.param(lambda t: t.LongType(), "numeric", id="long"),
            pytest.param(lambda t: t.IntegerType(), "numeric", id="int"),
            pytest.param(lambda t: t.DoubleType(), "numeric", id="double"),
            pytest.param(lambda t: t.DecimalType(10, 2), "numeric", id="decimal"),
            pytest.param(lambda t: t.DateType(), "date", id="date"),
            pytest.param(lambda t: t.TimestampType(), "timestamp", id="timestamp_ltz"),
            pytest.param(lambda t: t.TimestampNTZType(), "timestamp", id="timestamp_ntz"),
            pytest.param(lambda t: t.StringType(), None, id="text"),
            pytest.param(lambda t: t.BooleanType(), None, id="bool"),
        ],
    )
    def test_kind(self, make_type: Any, kind: str | None) -> None:
        assert column_semantics(_stub_frame(c=(make_type, {})), "c").kind == kind

    @pytest.mark.parametrize(
        "make_type, expected",
        [
            pytest.param(lambda t: t.LongType(), True, id="long"),
            pytest.param(lambda t: t.IntegerType(), True, id="int"),
            pytest.param(lambda t: t.DoubleType(), False, id="double"),
            pytest.param(lambda t: t.DecimalType(10, 2), False, id="decimal"),
            pytest.param(lambda t: t.BooleanType(), False, id="bool"),
        ],
    )
    def test_is_integer(self, make_type: Any, expected: bool) -> None:
        assert column_semantics(_stub_frame(c=(make_type, {})), "c").is_integer is expected

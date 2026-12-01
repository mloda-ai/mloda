"""Tests for the spark ``column_semantics`` introspector.

Covers timestamp/numeric/string columns. A TimestampType column is an INSTANT whose zone is the one
recorded under ``TIME_ZONE_METADATA_KEY``, else unknown; TimestampNTZType is a WALL_TIME.
"""

import pytest
from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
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
        assert column_semantics(sdf, "ts_naive") == ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)

    def test_ts_aware(self, sdf: Any) -> None:
        # Without zone metadata a TimestampType column is an INSTANT with an unknown zone.
        assert column_semantics(sdf, "ts_aware") == ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND)

    def test_num(self, sdf: Any) -> None:
        assert column_semantics(sdf, "num") == ColumnSemantics(ColumnKind.NUMBER, is_integer=True)

    def test_s(self, sdf: Any) -> None:
        assert column_semantics(sdf, "s") == ColumnSemantics(ColumnKind.TEXT)


def _stub_frame(**fields: Any) -> Any:
    """A JVM-free stand-in for a Spark DataFrame: ``.schema`` and ``.columns`` only."""
    from types import SimpleNamespace

    types = pytest.importorskip("pyspark.sql.types")
    schema = types.StructType(
        [types.StructField(name, make(types), metadata=meta) for name, (make, meta) in fields.items()]
    )
    return SimpleNamespace(schema=schema, columns=list(fields))


class TestSparkZoneMetadata:
    def test_recorded_zone_is_instant_with_zone(self) -> None:
        frame = _stub_frame(ts=(lambda t: t.TimestampType(), {"mloda.time_zone": "America/New_York"}))
        assert column_semantics(frame, "ts") == ColumnSemantics(
            ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="America/New_York"
        )

    def test_no_metadata_is_instant_with_unknown_zone(self) -> None:
        frame = _stub_frame(ts=(lambda t: t.TimestampType(), {}))
        sem = column_semantics(frame, "ts")
        assert sem == ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND)
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.zone is None

    def test_ntz_column_is_wall_time(self) -> None:
        frame = _stub_frame(ts=(lambda t: t.TimestampNTZType(), {}))
        assert column_semantics(frame, "ts") == ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)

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
        "make_type, expected",
        [
            pytest.param(lambda t: t.LongType(), ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="long"),
            pytest.param(lambda t: t.IntegerType(), ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int"),
            pytest.param(lambda t: t.DoubleType(), ColumnSemantics(ColumnKind.NUMBER), id="double"),
            pytest.param(lambda t: t.DecimalType(10, 2), ColumnSemantics(ColumnKind.NUMBER), id="decimal"),
            pytest.param(lambda t: t.DateType(), ColumnSemantics(ColumnKind.DATE), id="date"),
            pytest.param(
                lambda t: t.TimestampType(),
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND),
                id="timestamp_unrecorded",
            ),
            pytest.param(
                lambda t: t.TimestampNTZType(),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
                id="timestamp_ntz",
            ),
            pytest.param(lambda t: t.StringType(), ColumnSemantics(ColumnKind.TEXT), id="text"),
            pytest.param(lambda t: t.BooleanType(), ColumnSemantics(ColumnKind.BOOLEAN), id="bool"),
            pytest.param(lambda t: t.BinaryType(), ColumnSemantics(ColumnKind.OTHER), id="binary"),
            pytest.param(lambda t: t.NullType(), None, id="null"),
        ],
    )
    def test_semantics(self, make_type: Any, expected: ColumnSemantics | None) -> None:
        assert column_semantics(_stub_frame(c=(make_type, {})), "c") == expected

    def test_day_time_interval_is_a_duration(self) -> None:
        sem = column_semantics(_stub_frame(c=(lambda t: t.DayTimeIntervalType(), {})), "c")
        assert sem is not None
        assert sem.kind is ColumnKind.DURATION

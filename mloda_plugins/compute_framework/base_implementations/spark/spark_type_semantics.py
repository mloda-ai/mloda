"""Column-semantics introspector for pyspark DataFrames.

A ``TimestampType`` column is an instant whose zone is the one a transfer recorded in the field
metadata, else unknown; ``TimestampNTZType`` is a wall time.
"""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit

try:
    from pyspark.sql.types import (
        ByteType,
        IntegralType,
        ShortType,
        IntegerType,
        LongType,
        FloatType,
        DoubleType,
        DecimalType,
        TimestampType,
        TimestampNTZType,
        DateType,
        DayTimeIntervalType,
        BooleanType,
        StringType,
        NullType,
    )

    _NUMERIC_TYPES: tuple[type, ...] = (
        ByteType,
        ShortType,
        IntegerType,
        LongType,
        FloatType,
        DoubleType,
        DecimalType,
    )
except ImportError:
    TimestampType = None
    _NUMERIC_TYPES = ()


TIME_ZONE_METADATA_KEY = "mloda.time_zone"


def time_zone(sdf: Any, column: str) -> str | None:
    """Zone recorded in the field metadata of ``column``, else None."""
    zone = sdf.schema[column].metadata.get(TIME_ZONE_METADATA_KEY)
    return None if zone is None else str(zone)


def is_float_column(sdf: Any, column: str) -> bool:
    """Return True if column is FloatType or DoubleType (the Spark types that can hold NaN)."""
    return isinstance(sdf.schema[column].dataType, (FloatType, DoubleType))


def column_semantics(sdf: Any, column: str) -> ColumnSemantics | None:
    """Return the observed semantics of ``column`` in a pyspark DataFrame; None for a NullType column."""
    data_type = sdf.schema[column].dataType

    if isinstance(data_type, TimestampType):
        return ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone=time_zone(sdf, column))
    if isinstance(data_type, TimestampNTZType):
        return ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)
    if isinstance(data_type, DateType):
        return ColumnSemantics(ColumnKind.DATE)
    if isinstance(data_type, DayTimeIntervalType):
        return ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND)
    if isinstance(data_type, _NUMERIC_TYPES):
        return ColumnSemantics(ColumnKind.NUMBER, is_integer=isinstance(data_type, IntegralType))
    if isinstance(data_type, BooleanType):
        return ColumnSemantics(ColumnKind.BOOLEAN)
    if isinstance(data_type, StringType):
        return ColumnSemantics(ColumnKind.TEXT)
    if isinstance(data_type, NullType):
        return None
    return ColumnSemantics(ColumnKind.OTHER)

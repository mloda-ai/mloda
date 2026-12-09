"""Column-semantics introspector for duckdb relations.

Reads the duckdb ``LogicalType`` of a column (via ``data.types`` / ``data.columns``)
and derives :class:`ColumnSemantics` from its lowercased string/id.
"""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit

_INTEGER_IDS = frozenset(
    {
        "tinyint",
        "smallint",
        "integer",
        "bigint",
        "hugeint",
        "utinyint",
        "usmallint",
        "uinteger",
        "ubigint",
        "uhugeint",
        "bignum",
        "varint",
    }
)
_NUMBER_IDS = frozenset({"float", "double", "decimal"})
_WALL_TIME_UNITS = {
    "timestamp_s": TimeUnit.SECOND,
    "timestamp_ms": TimeUnit.MILLISECOND,
    "timestamp": TimeUnit.MICROSECOND,
    "timestamp_ns": TimeUnit.NANOSECOND,
}
_INSTANT_UNITS = {"timestamp with time zone": TimeUnit.MICROSECOND, "timestamptz_ns": TimeUnit.NANOSECOND}
_TIME_UNITS = {"time": TimeUnit.MICROSECOND, "time_ns": TimeUnit.NANOSECOND}


def is_tz_aware_type(logical_type: Any) -> bool:
    """Return True if the duckdb type is a timestamp with time zone."""
    type_id = getattr(logical_type, "id", str(logical_type)).lower()
    return "with time zone" in type_id or "timestamp_tz" in type_id or "timestamptz" in type_id


def column_semantics(data: Any, column: str) -> ColumnSemantics | None:
    """Return the observed semantics of ``column`` in a duckdb relation; None for a NULL-typed column."""
    logical_type = data.types[data.columns.index(column)]
    type_id = getattr(logical_type, "id", str(logical_type)).lower()

    if type_id == "null":
        return None
    if type_id in _INSTANT_UNITS:
        time_zone = getattr(type(data), "time_zone", None)
        zone = time_zone(data, column) if time_zone is not None else None
        return ColumnSemantics(ColumnKind.INSTANT, unit=_INSTANT_UNITS[type_id], zone=zone)
    if type_id in _WALL_TIME_UNITS:
        return ColumnSemantics(ColumnKind.WALL_TIME, unit=_WALL_TIME_UNITS[type_id])
    if type_id == "date":
        return ColumnSemantics(ColumnKind.DATE)
    if type_id in _TIME_UNITS:
        return ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=_TIME_UNITS[type_id])
    if type_id == "interval":
        return ColumnSemantics(ColumnKind.DURATION)
    if type_id in _INTEGER_IDS:
        return ColumnSemantics(ColumnKind.NUMBER, is_integer=True)
    if type_id in _NUMBER_IDS:
        return ColumnSemantics(ColumnKind.NUMBER)
    if type_id == "boolean":
        return ColumnSemantics(ColumnKind.BOOLEAN)
    if type_id in ("varchar", "enum"):
        return ColumnSemantics(ColumnKind.TEXT)
    return ColumnSemantics(ColumnKind.OTHER)


def nan_condition(data: Any, column: str) -> str | None:
    """Return an isnan() condition for a FLOAT/DOUBLE column, else None (isnan fails to bind on VARCHAR).

    The column is looked up by exact name; a missing or differently-cased name raises ``ValueError``.
    """
    from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident, require_exact_columns

    require_exact_columns(data.columns, [column])
    type_str = str(data.types[data.columns.index(column)])
    if type_str in ("FLOAT", "DOUBLE"):
        return f"isnan({quote_ident(column)})"
    return None

"""Column-semantics introspector for duckdb relations (epic #518, Phase 3b).

Reads the duckdb ``LogicalType`` of a column (via ``data.types`` / ``data.columns``)
and derives :class:`ColumnSemantics` from its lowercased string/id.
"""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics

_NUMERIC_TOKENS = ("int", "decimal", "float", "double", "real", "numeric", "hugeint", "bigint", "tinyint", "smallint")
_TEMPORAL_TOKENS = ("date", "time", "timestamp", "interval")


def is_tz_aware_type(logical_type: Any) -> bool:
    """Return True if the duckdb type is a timestamp with time zone."""
    type_id = getattr(logical_type, "id", str(logical_type)).lower()
    return "with time zone" in type_id or "timestamp_tz" in type_id or "timestamptz" in type_id


def column_semantics(data: Any, column: str) -> ColumnSemantics:
    """Return the observed semantics of ``column`` in a duckdb relation."""
    logical_type = data.types[data.columns.index(column)]
    type_id = getattr(logical_type, "id", str(logical_type)).lower()

    is_temporal = any(token in type_id for token in _TEMPORAL_TOKENS)
    is_ordered = is_temporal or any(token in type_id for token in _NUMERIC_TOKENS)

    is_tz_aware = is_tz_aware_type(logical_type)
    time_zone = getattr(type(data), "time_zone", None)
    tz = time_zone(data, column) if is_tz_aware and time_zone is not None else None

    kind: ColumnKind | None = None
    if "interval" in type_id:
        kind = "duration"
    elif "timestamp" in type_id:
        kind = "timestamp"
    elif type_id.startswith("time"):
        kind = "time"
    elif type_id == "date":
        kind = "date"
    elif not is_temporal and is_ordered:
        kind = "numeric"

    return ColumnSemantics(
        is_ordered=is_ordered,
        is_temporal=is_temporal,
        is_tz_aware=is_tz_aware,
        tz=tz,
        kind=kind,
        is_integer=kind == "numeric" and "int" in type_id,
    )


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

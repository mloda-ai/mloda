"""Column-semantics helper for arrow-typed SQL-family frameworks.

Single source of truth for deriving :class:`ColumnSemantics` from a pyarrow
``DataType``. Backs pyarrow, pandas ArrowDtype, sqlite and iceberg; ISO text is TEXT.
"""

from typing import TYPE_CHECKING, Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit

if TYPE_CHECKING:
    import pyarrow as pa


def is_string_like_arrow_type(arrow_type: "pa.DataType") -> bool:
    """True for string, large_string and (where available) string_view arrow types.

    ``pa.types.is_string`` is False for large_string/string_view, so value-inspection
    would otherwise skip those column types. ``is_string_view`` is guarded because older
    pyarrow releases may lack it.
    """
    import pyarrow as pa

    is_string_view = getattr(pa.types, "is_string_view", None)
    return bool(
        pa.types.is_string(arrow_type)
        or pa.types.is_large_string(arrow_type)
        or (is_string_view is not None and is_string_view(arrow_type))
    )


def column_semantics_from_arrow(arrow_type: "pa.DataType") -> ColumnSemantics | None:
    """Derive :class:`ColumnSemantics` from a pyarrow ``DataType``; None for a null type."""
    import pyarrow as pa

    types = pa.types
    if types.is_null(arrow_type):
        return None
    if types.is_timestamp(arrow_type):
        if arrow_type.tz is None:
            return ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit(arrow_type.unit))
        return ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit(arrow_type.unit), zone=arrow_type.tz)
    if types.is_date(arrow_type):
        return ColumnSemantics(ColumnKind.DATE)
    if types.is_time(arrow_type):
        return ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit(arrow_type.unit))
    if types.is_duration(arrow_type):
        return ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit(arrow_type.unit))
    if types.is_integer(arrow_type):
        return ColumnSemantics(ColumnKind.NUMBER, is_integer=True)
    if types.is_floating(arrow_type) or types.is_decimal(arrow_type):
        return ColumnSemantics(ColumnKind.NUMBER)
    if types.is_boolean(arrow_type):
        return ColumnSemantics(ColumnKind.BOOLEAN)
    if is_string_like_arrow_type(arrow_type):
        return ColumnSemantics(ColumnKind.TEXT)
    return ColumnSemantics(ColumnKind.OTHER)


def column_semantics(data: Any, column: str) -> ColumnSemantics | None:
    """Classify a column of a relation exposing ``columns`` and arrow ``types`` (sqlite)."""
    import pyarrow as pa

    arrow_type = data.types[data.columns.index(column)]
    # SQLite stores the decoded text of a dictionary column
    if pa.types.is_dictionary(arrow_type) and is_string_like_arrow_type(arrow_type.value_type):
        return ColumnSemantics(ColumnKind.TEXT)
    return column_semantics_from_arrow(arrow_type)

"""Column-semantics helper for arrow-typed SQL-family frameworks (epic #518, Phase 1).

Single source of truth for deriving :class:`ColumnSemantics` from a pyarrow
``DataType``. Backs both duckdb and sqlite; sqlite stores datetimes as ISO TEXT.
When a ``value_sample`` is provided for a string-typed column, its ISO-8601 values
are classified as temporal via ``iso8601_string_semantics``.
"""

from typing import TYPE_CHECKING, Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics
from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_string_semantics
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import is_ordered_arrow_type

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


def column_semantics_from_arrow(
    arrow_type: "pa.DataType",
    value_sample: list[Any] | None = None,
) -> ColumnSemantics:
    """Derive :class:`ColumnSemantics` from a pyarrow ``DataType``.

    When the arrow type is a string type and ``value_sample`` is provided,
    ISO-8601 datetime/date strings are classified as temporal via value-inspection.
    """
    import pyarrow as pa

    if is_string_like_arrow_type(arrow_type) and value_sample is not None:
        inspected = iso8601_string_semantics(value_sample)
        if inspected is not None:
            return inspected

    is_temporal = bool(pa.types.is_temporal(arrow_type))
    is_ordered = is_ordered_arrow_type(arrow_type)

    tz: str | None = None
    if pa.types.is_timestamp(arrow_type):
        tz = arrow_type.tz

    kind: ColumnKind | None = None
    if pa.types.is_timestamp(arrow_type):
        kind = "timestamp"
    elif pa.types.is_date(arrow_type):
        kind = "date"
    elif pa.types.is_duration(arrow_type):
        kind = "duration"
    elif pa.types.is_time(arrow_type):
        kind = "time"
    elif pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        kind = "numeric"

    return ColumnSemantics(
        is_ordered=is_ordered,
        is_temporal=is_temporal,
        tz=tz,
        kind=kind,
        is_integer=bool(pa.types.is_integer(arrow_type)),
    )

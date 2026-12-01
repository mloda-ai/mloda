"""Column-semantics introspector for python_dict data (epic #518, Phase 1).

python_dict carries no schema: ordered is inferred from all values, temporal and timezone from
the first non-null value. The native representation is columnar: column name to a list of values.
"""

from datetime import date, datetime, timedelta
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    zone_name_or_none,
)
from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_string_semantics


def column_semantics(data: dict[str, list[Any]], column: str) -> ColumnSemantics:
    """Return the observed semantics of ``column``: ordered from all values, the rest from the first non-null."""
    values = data.get(column, [])
    value = None
    is_ordered = True
    is_integer = False
    all_int = True
    for candidate in values:
        if candidate is None:
            continue
        if value is None:
            value = candidate
        if isinstance(candidate, bool) or not isinstance(candidate, (int, float, datetime, date, timedelta)):
            is_ordered = False
            break
        all_int = all_int and isinstance(candidate, int)
        is_integer = all_int and value is not None
    is_integer = is_integer and is_ordered

    if isinstance(value, str):
        inspected = iso8601_string_semantics(values)
        if inspected is not None:
            return inspected

    is_temporal = False
    tz: str | None = None
    aware = False

    if isinstance(value, datetime):
        is_temporal = True
        aware = value.tzinfo is not None
        tz = zone_name_or_none(value.tzinfo) if value.tzinfo is not None else None
    elif isinstance(value, date):
        is_temporal = True

    kind: ColumnKind | None = None
    if is_ordered and value is not None:
        if isinstance(value, datetime):
            kind = "timestamp"
        elif isinstance(value, date):
            kind = "date"
        elif isinstance(value, timedelta):
            kind = "duration"
        else:
            kind = "numeric"

    return ColumnSemantics(
        is_ordered=is_ordered,
        is_temporal=is_temporal,
        is_tz_aware=aware,
        tz=tz,
        kind=kind,
        is_integer=is_integer,
    )

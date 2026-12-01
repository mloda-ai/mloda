"""Value-inspection helpers for dynamically typed backends.

Classify Python values into a ColumnSemantics, and read the timezone awareness of
ISO-8601 text samples (used by the SQLite guards).
"""

import math
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeUnit,
    zone_name_or_none,
)
from mloda.core.abstract_plugins.components.contract.time_value import parse_iso_or_none, time_kind


def is_iso8601_string(value: Any) -> bool:
    """True iff ``value`` is a str parseable as an ISO-8601 date/datetime via ``parse_iso_or_none``.

    Uses the strict ISO profile of ``time_value`` (extended form only), so a single non-str or non-ISO
    probe value can fast-reject a column.
    """
    return isinstance(value, str) and parse_iso_or_none(value) is not None


def iso8601_text_awareness(values: Iterable[Any], sample_size: int = 100) -> bool | None:
    """Awareness of ISO-8601 strings: True aware, False naive or date-only, None if empty, non-ISO or mixed."""
    parsed: list[date | datetime] = []
    for value in values:
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        result = parse_iso_or_none(value)
        if result is None:
            return None
        parsed.append(result)
        if len(parsed) >= sample_size:
            break

    if not parsed:
        return None

    aware = [isinstance(p, datetime) and p.tzinfo is not None for p in parsed]
    if any(aware) and not all(aware):
        return None
    return all(aware)


def _value_kind(value: Any) -> ColumnKind | None:
    """Kind of one value; None marks a gap to skip (None, NaN, pandas NaT)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return ColumnKind.BOOLEAN
    if isinstance(value, (int, float, Decimal)):
        return ColumnKind.NUMBER
    if isinstance(value, (datetime, date, time, timedelta)):
        kind = time_kind(value)
        if kind is not None:
            return ColumnKind.from_time_kind(kind)
        # The only datetime without a kind is pandas NaT, a gap.
        return None if isinstance(value, datetime) else ColumnKind.OTHER
    if isinstance(value, str):
        return ColumnKind.TEXT
    return ColumnKind.OTHER


def values_semantics(values: Iterable[Any]) -> ColumnSemantics | None:
    """Classify Python values, skipping None, NaN and pandas NaT; None if none is left, OTHER on any mix."""
    kind: ColumnKind | None = None
    first: Any = None
    all_int = True
    for value in values:
        value_kind = _value_kind(value)
        if value_kind is None:
            continue
        if kind is None:
            kind, first = value_kind, value
        if value_kind is not kind or kind is ColumnKind.OTHER:
            return ColumnSemantics(ColumnKind.OTHER)
        all_int = all_int and isinstance(value, int)
    if kind is None:
        return None
    if kind is ColumnKind.NUMBER:
        return ColumnSemantics(kind, is_integer=all_int)
    if kind is ColumnKind.INSTANT:
        return ColumnSemantics(kind, unit=TimeUnit.MICROSECOND, zone=zone_name_or_none(first.tzinfo))
    if kind in (ColumnKind.WALL_TIME, ColumnKind.TIME_OF_DAY, ColumnKind.DURATION):
        return ColumnSemantics(kind, unit=TimeUnit.MICROSECOND)
    return ColumnSemantics(kind)

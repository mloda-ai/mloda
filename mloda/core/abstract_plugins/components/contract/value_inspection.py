"""Value-inspection helpers for dynamically typed backends.

Classify Python values into a ColumnSemantics, and read the timezone awareness of
ISO-8601 text samples (used by the SQLite guards).
"""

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
from mloda.core.abstract_plugins.components.contract.time_value import _is_gap, parse_iso_or_none, time_kind


def is_iso8601_string(value: Any) -> bool:
    """True iff ``value`` is a str parseable as an ISO-8601 date/datetime via ``parse_iso_or_none``.

    Uses the strict ISO profile of ``time_value`` (extended form only), so a single non-str or non-ISO
    probe value can fast-reject a column.
    """
    return isinstance(value, str) and parse_iso_or_none(value) is not None


def iso8601_text_awareness(values: Iterable[Any], sample_size: int = 100) -> bool | None:
    """Awareness of ISO-8601 strings: True aware, False naive or date-only, None if empty, non-ISO or mixed."""
    kind = iso8601_text_kind(values, sample_size)
    return None if kind is None else kind is ColumnKind.INSTANT


def iso8601_text_kind(values: Iterable[Any], sample_size: int = 100) -> ColumnKind | None:
    """Kind of ISO-8601 strings; OTHER when dates mix with datetimes, None if empty, non-ISO or aware mixed."""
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
    if all(aware):
        return ColumnKind.INSTANT
    dates = [not isinstance(p, datetime) for p in parsed]
    if all(dates):
        return ColumnKind.DATE
    if any(dates):
        return ColumnKind.OTHER
    return ColumnKind.WALL_TIME


def _value_kind(value: Any) -> ColumnKind | None:
    """Kind of one value; None for a gap (see _is_gap)."""
    if _is_gap(value):
        return None
    if isinstance(value, bool):
        return ColumnKind.BOOLEAN
    if isinstance(value, (int, float, Decimal)):
        return ColumnKind.NUMBER
    if isinstance(value, (datetime, date, time, timedelta)):
        kind = time_kind(value)
        if kind is not None:
            return ColumnKind.from_time_kind(kind)
        return ColumnKind.OTHER
    if isinstance(value, str):
        return ColumnKind.TEXT
    return ColumnKind.OTHER


def values_semantics(values: Iterable[Any]) -> ColumnSemantics | None:
    """Classify Python values, skipping gaps (_is_gap); None if none is left, OTHER on any mix."""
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

"""Cross-engine comparison contract (epic #518, Phase 0)."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from enum import Enum
from functools import cache
from typing import Literal
from zoneinfo import ZoneInfo, available_timezones


class SemanticDimension(Enum):
    """Semantic dimensions a column may need to satisfy for comparison."""

    ORDERED = "ordered"
    TEMPORAL = "temporal"


ColumnKind = Literal["numeric", "date", "timestamp", "duration", "time"]


@dataclass(frozen=True)
class ColumnSemantics:
    """Observed semantics of a single column.

    ``is_ordered``: the column's type (for python_dict, the Python type of every non-null value) is a
    quantity type such as a number, a date, a datetime or a duration; bool does not count. An engine may
    report a zero-row column of unknown type as ordered. Text is never ordered, also when every value
    parses as ISO-8601; such a column can still be ``is_temporal``. It does not promise that the engine's as-of join accepts every ordered column.
    ``kind``: numeric, date, timestamp, duration or time (time of day); None when unknown or not one of these.
    ``is_integer``: the column's type is an integer type (never bool, never an interval).
    """

    is_ordered: bool
    is_temporal: bool
    is_tz_aware: bool = False
    tz: str | None = None
    kind: ColumnKind | None = None
    is_integer: bool = False

    def __post_init__(self) -> None:
        if self.tz is not None:
            object.__setattr__(self, "tz", _text_zone_name(self.tz) or self.tz)
            object.__setattr__(self, "is_tz_aware", True)


_OFFSET_TEXT = re.compile(r"([+-])(\d{2}):?(\d{2})")


class TimeValueError(ValueError):
    """A temporal rule violation; the message names the column (where known) and what to change."""


@cache
def _known_zones() -> frozenset[str]:
    return frozenset(available_timezones())


def _offset_name(offset: timedelta) -> str | None:
    """UTC for a zero offset, +HH:MM for whole minutes, None for a sub-minute offset."""
    seconds = offset.days * 86400 + offset.seconds
    if offset.microseconds or seconds % 60:
        return None
    if seconds == 0:
        return "UTC"
    hours, mins = divmod(abs(seconds) // 60, 60)
    return f"{'+' if seconds > 0 else '-'}{hours:02d}:{mins:02d}"


def _text_zone_name(text: str) -> str | None:
    """Canonical name of zone text, None when the text is unknown."""
    if text == "UTC":
        return "UTC"
    match = _OFFSET_TEXT.fullmatch(text)
    if match:
        sign, hours, mins = match.groups()
        if int(hours) > 23 or int(mins) > 59:
            return None
        total = int(hours) * 60 + int(mins)
        return _offset_name(timedelta(minutes=-total if sign == "-" else total))
    if text not in _known_zones():
        return None
    offset = ZoneInfo(text).utcoffset(None)
    return text if offset is None else _offset_name(offset)


def _overrides(tz: tzinfo, method: str) -> bool:
    return getattr(type(tz), method) is not getattr(tzinfo, method)


def unnameable_zone(tz: object, where: str, name: str | None = None) -> TimeValueError:
    """TimeValueError for a zone without a canonical name; ``name`` is the rejected candidate, if any."""
    label = tz.tzname(datetime(2000, 1, 1)) if isinstance(tz, tzinfo) and _overrides(tz, "tzname") else None
    extras = [text for text in (str(tz), label, name) if text and text != repr(tz)]
    detail = f"{tz!r} ({', '.join(extras)})" if extras else f"{tz!r}"
    return TimeValueError(
        f"Cannot name the time zone {detail}{where}; use a ZoneInfo zone or a whole-minute fixed offset."
    )


def zone_name_or_none(tz: tzinfo | str) -> str | None:
    """Canonical zone name, or None when the zone cannot be named."""
    if isinstance(tz, str):
        return _text_zone_name(tz)
    if isinstance(tz, timezone):
        return _offset_name(tz.utcoffset(None))
    fixed = getattr(tz, "_offset", None)
    key = getattr(tz, "key", None) or getattr(tz, "zone", None)
    filename = getattr(tz, "_filename", None)
    if isinstance(fixed, timedelta) and _overrides(tz, "utcoffset") and tz.utcoffset(None) == fixed:
        return _offset_name(fixed)
    if isinstance(key, str):
        return _text_zone_name(key)
    pytz_fixed = getattr(tz, "_utcoffset", None)
    if isinstance(pytz_fixed, timedelta) and _overrides(tz, "utcoffset") and tz.utcoffset(None) == pytz_fixed:
        return _offset_name(pytz_fixed)
    if isinstance(filename, str):
        return _text_zone_name(filename.rpartition("zoneinfo/")[2])
    if _overrides(tz, "utcoffset") and _overrides(tz, "tzname"):
        if tz.utcoffset(None) == timedelta(0) and tz.tzname(None) == "UTC":
            return "UTC"
    return None


def zone_name(tz: tzinfo | str, where: str = "") -> str:
    """Canonical zone name: "UTC", a whole-minute fixed offset as +HH:MM, or an IANA key; else raises."""
    name = zone_name_or_none(tz)
    if name is None:
        raise unnameable_zone(tz, where)
    return name


@dataclass(frozen=True)
class ComparisonContract:
    """Contract that columns must satisfy to be compared or joined."""

    required: frozenset[SemanticDimension]

    def validate(self, semantics: ColumnSemantics, column: str, side: str = "") -> None:
        label = f"{side} " if side else ""

        if SemanticDimension.ORDERED in self.required and not semantics.is_ordered:
            raise ValueError(f"Column '{column}' {label}must be ordered.")
        if SemanticDimension.TEMPORAL in self.required and not semantics.is_temporal:
            raise TimeValueError(f"Column '{column}' {label}must be temporal.")

    def require_compatible(
        self, left: ColumnSemantics, right: ColumnSemantics, left_column: str, right_column: str
    ) -> None:
        if not (left.is_temporal and right.is_temporal):
            return

        if left.is_tz_aware != right.is_tz_aware:
            raise TimeValueError(
                f"Columns '{left_column}' and '{right_column}' have incompatible timezone awareness; "
                "make both naive or both aware."
            )

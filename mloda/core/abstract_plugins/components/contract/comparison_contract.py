"""Cross-engine comparison contract."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from enum import Enum, StrEnum
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo, available_timezones


class SemanticDimension(Enum):
    """Semantic dimensions a column may need to satisfy for comparison."""

    ORDERED = "ordered"
    TEMPORAL = "temporal"


_PER_SECOND = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}


class TimeUnit(StrEnum):
    """A fixed sub-day unit; the value is its short name."""

    SECOND = "s"
    MILLISECOND = "ms"
    MICROSECOND = "us"
    NANOSECOND = "ns"

    @property
    def per_second(self) -> int:
        return _PER_SECOND[self.value]


class TimeKind(Enum):
    """The kind of a temporal scalar."""

    INSTANT = "instant"
    WALL_TIME = "wall_time"
    DATE = "date"
    TIME_OF_DAY = "time_of_day"
    DURATION = "duration"


class ColumnKind(Enum):
    """What a column holds; the values read well in error messages."""

    INSTANT = "instant"
    WALL_TIME = "wall time"
    DATE = "date"
    TIME_OF_DAY = "time of day"
    DURATION = "duration"
    NUMBER = "number"
    TEXT = "text"
    BOOLEAN = "boolean"
    OTHER = "other"

    @classmethod
    def from_time_kind(cls, kind: TimeKind) -> "ColumnKind":
        return cls[kind.name]


_UNIT_KINDS = frozenset({ColumnKind.INSTANT, ColumnKind.WALL_TIME, ColumnKind.TIME_OF_DAY, ColumnKind.DURATION})
_POINT_KINDS = frozenset({ColumnKind.INSTANT, ColumnKind.WALL_TIME, ColumnKind.DATE})


@dataclass(frozen=True)
class ColumnSemantics:
    """Observed semantics of a column (unit, zone of an INSTANT or None if unknown, is_integer for NUMBER)."""

    kind: ColumnKind
    unit: TimeUnit | None = None
    zone: str | None = None
    is_integer: bool = False

    def __post_init__(self) -> None:
        if self.zone is not None:
            if self.kind is not ColumnKind.INSTANT:
                raise ValueError(f"A zone is only valid on an instant, not on a {self.kind.value} column.")
            object.__setattr__(self, "zone", _text_zone_name(self.zone) or self.zone)
        if self.is_integer and self.kind is not ColumnKind.NUMBER:
            raise ValueError(f"is_integer is only valid on a number, not on a {self.kind.value} column.")
        if self.unit is not None:
            # Look up _PER_SECOND: `in TimeUnit` raises TypeError for a non-member on Python 3.11.
            if self.kind not in _UNIT_KINDS or not (isinstance(self.unit, str) and self.unit in _PER_SECOND):
                raise ValueError(
                    f"Invalid unit {getattr(self.unit, 'value', self.unit)!r} for a {self.kind.value} column."
                )
            object.__setattr__(self, "unit", TimeUnit(self.unit))

    @property
    def is_tz_aware(self) -> bool:
        return self.kind is ColumnKind.INSTANT

    @property
    def is_temporal(self) -> bool:
        return self.kind in _POINT_KINDS or self.kind in (ColumnKind.TIME_OF_DAY, ColumnKind.DURATION)

    @property
    def is_point_in_time(self) -> bool:
        return self.kind in _POINT_KINDS

    @property
    def is_asof_key(self) -> bool:
        return self.is_point_in_time or self.kind in (ColumnKind.DURATION, ColumnKind.NUMBER)

    @property
    def is_ordered(self) -> bool:
        return self.is_asof_key or self.kind is ColumnKind.TIME_OF_DAY


ColumnClassifier = Callable[[Any, str], ColumnSemantics | None]


_OFFSET_TEXT = re.compile(r"([+-])(\d{2}):?(\d{2})")


class TimeValueError(ValueError):
    """A temporal rule violation; the message names the column (where known) and what to change."""


_REMOVED_HOOKS = ("_column_semantics", "_schema_maybe_temporal", "provides_column_semantics")


def classify(classifier: ColumnClassifier | None, owner: str, data: Any, column: str) -> ColumnSemantics | None:
    """Classify a column; raises TimeValueError when the owner has no classifier."""
    if classifier is None:
        raise TimeValueError(f"{owner} has no column_classifier; it cannot classify '{column}'.")
    return classifier(data, column)


@cache
def _known_zones() -> frozenset[str]:
    return frozenset(available_timezones())


def _no_database_hint(text: object) -> str:
    """Install hint when ``text`` is an IANA key and Python finds no time zone database."""
    if not isinstance(text, str) or text[:1] in "+-" or _known_zones():
        return ""
    return " No time zone database was found; run pip install tzdata, then restart Python."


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
    key = name
    if key is None:
        key = tz if isinstance(tz, str) else getattr(tz, "key", None) or getattr(tz, "zone", None)
    return TimeValueError(
        f"Cannot name the time zone {detail}{where}; use a ZoneInfo zone or a whole-minute fixed offset."
        f"{_no_database_hint(key)}"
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
        point_kinds = {left.kind, right.kind}
        if ColumnKind.DATE in point_kinds and point_kinds & {ColumnKind.INSTANT, ColumnKind.WALL_TIME}:
            raise TimeValueError(
                f"Columns '{left_column}' and '{right_column}' compare a date with a timestamp; "
                "cast one to the other's kind."
            )

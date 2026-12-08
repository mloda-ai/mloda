"""The time zone computation rule: shift a timestamp by elapsed or calendar units, with fixed knobs for the edges."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import ClassVar, overload

from .time_value import (
    MICROS_PER_SECOND,
    TimeUnit,
    TimeValueError,
    date_from_epoch_days,
    epoch_days,
    instant_from_micros,
    instant_micros,
    localize,
)

_SECONDS = {
    "second": 1,
    "minute": 60,
    "hour": 3600,
    "day": 86_400,
    "week": 604_800,
    "month": 30 * 86_400,
    "year": 365 * 86_400,
}
_ELAPSED = ("second", "minute", "hour")
_DAYS = {"day": 1, "week": 7}
_FIXED_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_MIN_ZONE_DAY = date.min + timedelta(days=1)
_MAX_ZONE_DAY = date.max - timedelta(days=1)
_MIN_TARGET_DAY = date.min + timedelta(days=2)
_MAX_TARGET_DAY = date.max - timedelta(days=2)
_MICRO = timedelta(microseconds=1)
_MIN_MICROS = (datetime.min.replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)) // _MICRO
_MAX_MICROS = (datetime.max.replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)) // _MICRO
_MIN_ZONE_MICROS = (
    datetime.min.replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=1)
) // timedelta(microseconds=1)
_MAX_ZONE_MICROS = (
    datetime.max.replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC) - timedelta(days=1)
) // timedelta(microseconds=1)


def _is_fixed_zone(zone: tzinfo | None) -> bool:
    return zone is None or zone.utcoffset(None) is not None


def _zone_range_error(value: datetime) -> TimeValueError:
    return TimeValueError(
        f"{value.isoformat()} is outside the supported range for zone computation (0001-01-02 to 9999-12-30)."
    )


def _month_length(year: int, month: int) -> int:
    if month == 2:
        return 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28
    return 30 if month in (4, 6, 9, 11) else 31


def _days_from_civil(year: int, month: int, day: int) -> int:
    year -= month <= 2
    era, yoe = divmod(year, 400)
    doy = (153 * (month - 3 if month > 2 else month + 9) + 2) // 5 + day - 1
    return era * 146_097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719_468


def _civil_from_days(days: int) -> tuple[int, int, int]:
    era, doe = divmod(days + 719_468, 146_097)
    yoe = (doe - doe // 1460 + doe // 36_524 - doe // 146_096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    month = mp + 3 if mp < 10 else mp - 9
    return yoe + era * 400 + (month <= 2), month, doy - (153 * mp + 2) // 5 + 1


@dataclass(frozen=True)
class TimeRule:
    """How a time shift behaves: calendar or fixed-length units, a missing or repeated wall time, a missing day."""

    UNITS: ClassVar[dict[str, str]] = {
        "second": "Seconds",
        "minute": "Minutes",
        "hour": "Hours",
        "day": "Days",
        "week": "Weeks",
        "month": "Months",
        "year": "Years",
    }
    KNOBS: ClassVar[dict[str, tuple[str, ...]]] = {
        "calendar_units": ("wall_clock", "fixed_length"),
        "gap": ("forward", "raise"),
        "repeated": ("source", "earlier", "later", "raise"),
        "month_end": ("clamp", "raise"),
    }
    OPTION_KEY: ClassVar[str] = "time_rule"

    calendar_units: str = "wall_clock"
    gap: str = "forward"
    repeated: str = "source"
    month_end: str = "clamp"

    def __post_init__(self) -> None:
        for knob, allowed in self.KNOBS.items():
            if getattr(self, knob) not in allowed:
                raise ValueError(f"Invalid {knob}: {getattr(self, knob)!r}. Allowed: {', '.join(allowed)}")

    def clock(self, unit: str) -> str:
        """The clock a unit runs on under this rule: elapsed or calendar."""
        if unit not in self.UNITS:
            raise ValueError(f"Unsupported time unit: {unit}")
        if unit in _ELAPSED or self.calendar_units == "fixed_length":
            return "elapsed"
        return "calendar"

    def fixed_count(self, size: int, unit: str, zone: tzinfo | None, resolution: TimeUnit) -> int | None:
        """The span as a constant count of resolution, or None when it depends on the calendar."""
        if self.clock(unit) == "elapsed" or (unit in _DAYS and _is_fixed_zone(zone)):
            return size * _SECONDS[unit] * resolution.per_second
        return None

    def fixed_ns(self, size: int, unit: str, zone: tzinfo | None) -> int | None:
        """fixed_count in nanoseconds."""
        return self.fixed_count(size, unit, zone, TimeUnit.NANOSECOND)

    def _step_days(self, days: int, amount: int, unit: str) -> int:
        """Move an epoch day number by amount calendar units on the proleptic Gregorian calendar."""
        if unit in _DAYS:
            return days + amount * _DAYS[unit]
        year, month, day = _civil_from_days(days)
        year, month0 = divmod(year * 12 + month - 1 + amount * (12 if unit == "year" else 1), 12)
        last = _month_length(year, month0 + 1)
        if day > last and self.month_end == "raise":
            raise TimeValueError(
                f"The date {year:04d}-{month0 + 1:02d}-{day:02d} does not exist; "
                "set month_end to 'clamp' to take the month's last day."
            )
        return _days_from_civil(year, month0 + 1, min(day, last))

    @overload
    def shift(self, value: datetime, amount: int, unit: str) -> datetime: ...

    @overload
    def shift(self, value: date, amount: int, unit: str) -> date: ...

    def shift(self, value: date, amount: int, unit: str) -> date:
        """Return value plus amount units on the value's own zone; a date moves in days, weeks, months, years."""
        if not isinstance(value, datetime):
            if unit in _ELAPSED:
                raise TimeValueError(f"A date cannot be shifted by {unit}s; use day, week, month or year.")
            if self.clock(unit) == "elapsed":
                return date_from_epoch_days(epoch_days(value) + amount * _FIXED_DAYS[unit])
            return date_from_epoch_days(self._step_days(epoch_days(value), amount, unit))
        if self.clock(unit) == "elapsed":
            delta = timedelta(seconds=amount * _SECONDS[unit])
            offset = value.utcoffset()
            if offset is None:
                floor, ceiling = datetime.min, datetime.max
                if not floor - value <= delta <= ceiling - value:
                    raise _zone_range_error(value)
                return value + delta
            micros = instant_micros(value) + delta // _MICRO
            if _is_fixed_zone(value.tzinfo):
                local = micros + offset // _MICRO
                inside = _MIN_MICROS <= min(micros, local) and max(micros, local) <= _MAX_MICROS
            else:
                inside = _MIN_ZONE_MICROS <= micros <= _MAX_ZONE_MICROS
            if not inside:
                raise _zone_range_error(value)
            return instant_from_micros(micros).astimezone(value.tzinfo)
        wall = value.replace(tzinfo=None)
        target = date_from_epoch_days(self._step_days(epoch_days(wall.date()), amount, unit))
        wall = datetime.combine(target, wall.time())
        zone, offset = value.tzinfo, value.utcoffset()
        if zone is None or offset is None:
            return wall.replace(tzinfo=zone)
        if _is_fixed_zone(zone):
            return wall.replace(tzinfo=zone)
        if not _MIN_ZONE_DAY <= value.date() <= _MAX_ZONE_DAY or not _MIN_TARGET_DAY <= target <= _MAX_TARGET_DAY:
            raise _zone_range_error(value)
        return localize(wall, zone, self, source_offset=offset)

    def shift_count(self, count: int, amount: int, unit: str, zone: tzinfo | None, resolution: TimeUnit) -> int:
        """shift on integer counts of resolution since the epoch; UTC instants for a zone, wall clock for None.

        Only named-zone results are range-checked; naive and fixed-offset results are not.
        """
        per = resolution.per_second
        if self.clock(unit) == "elapsed":
            return count + amount * _SECONDS[unit] * per
        if _is_fixed_zone(zone):
            offset = 0 if zone is None else int((zone.utcoffset(None) or timedelta()).total_seconds()) * per
            days, rest = divmod(count + offset, 86_400 * per)
            return self._step_days(days, amount, unit) * 86_400 * per + rest - offset
        micros, remainder = divmod(count * MICROS_PER_SECOND, per)
        if not _MIN_ZONE_MICROS <= micros <= _MAX_ZONE_MICROS:
            raise _zone_range_error(instant_from_micros(micros))
        shifted = instant_micros(self.shift(instant_from_micros(micros).astimezone(zone), amount, unit))
        return (shifted * per + remainder) // MICROS_PER_SECOND

    def shift_ns(self, instant_ns: int, amount: int, unit: str, zone: tzinfo | None) -> int:
        """shift_count in nanoseconds."""
        return self.shift_count(instant_ns, amount, unit, zone, TimeUnit.NANOSECOND)

    def as_option(self) -> dict[str, str]:
        """The non-default knobs as a plain dict."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != self.KNOBS[f.name][0]}

    @classmethod
    def from_option(cls, value: object) -> TimeRule:
        """Build a rule from an option value: None or a mapping of knob names to values."""
        if value is None:
            return DEFAULT_TIME_RULE
        if not isinstance(value, Mapping) or not set(value) <= set(cls.KNOBS):
            raise ValueError(f"The {cls.OPTION_KEY} option must be a mapping of the knobs {', '.join(cls.KNOBS)}")
        return cls(**value)


DEFAULT_TIME_RULE = TimeRule()

"""Core time-value primitives: kinds, normal forms, coordinates, the strict ISO profile, zones, localize, elapsed.

Standard library only; numpy and pandas scalars are recognised by type name and module.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Collection, Iterable
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from .comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeKind,
    TimeUnit,
    TimeValueError,
    _no_database_hint,
    _text_zone_name,
    unnameable_zone,
    zone_name,
    zone_name_or_none,
)

if TYPE_CHECKING:
    from .time_rule import TimeRule

__all__ = [
    "EPOCH_DATE",
    "EPOCH_UTC",
    "EPOCH_WALL",
    "ISO_OFFSET_PATTERN",
    "ISO_RANGE_PATTERN",
    "ISO_TIME_PATTERN",
    "MICROS_PER_SECOND",
    "TimeKind",
    "TimeUnit",
    "TimeValueError",
    "bound_semantics",
    "check_time_column",
    "date_from_epoch_days",
    "datetime_bounds",
    "day_bound_for",
    "duration_from_micros",
    "duration_micros",
    "elapsed",
    "epoch_days",
    "format_iso",
    "instant_from_micros",
    "instant_micros",
    "is_numpy_day",
    "localize",
    "normalize_time_value",
    "parse_iso",
    "parse_iso_or_none",
    "time_kind",
    "wall_from_micros",
    "wall_micros",
    "zone_info",
    "zone_name",
    "zone_name_or_none",
]

MICROS_PER_SECOND = 1_000_000
EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
EPOCH_WALL = datetime(1970, 1, 1)
EPOCH_DATE = date(1970, 1, 1)
_MICRO = timedelta(microseconds=1)


def _is_foreign(value: object, module: str, *names: str) -> bool:
    cls = type(value)
    return cls.__module__.split(".")[0] == module and cls.__name__ in names


def _is_nat(value: object) -> bool:
    if _is_foreign(value, "numpy", "datetime64", "timedelta64"):
        return int(value.astype("int64")) == _NAT_COUNT  # type: ignore[attr-defined]
    return _is_foreign(value, "pandas", "NaTType")


def time_kind(value: object) -> TimeKind | None:
    """The kind of a temporal scalar, or None for anything else."""
    if _is_nat(value):
        return None
    if isinstance(value, datetime):
        return TimeKind.WALL_TIME if value.utcoffset() is None else TimeKind.INSTANT
    if isinstance(value, date):
        return TimeKind.DATE
    if isinstance(value, time):
        return TimeKind.TIME_OF_DAY if value.utcoffset() is None else None
    if isinstance(value, timedelta) or _is_foreign(value, "numpy", "timedelta64"):
        return TimeKind.DURATION
    if _is_foreign(value, "numpy", "datetime64"):
        return TimeKind.WALL_TIME
    return None


def datetime_bounds(values: Iterable[Any]) -> list[Any]:
    """The values that are instants or wall times; NaT is skipped as it never equals itself."""
    return [b for b in values if time_kind(b) in (TimeKind.INSTANT, TimeKind.WALL_TIME) and b == b]


def is_numpy_day(value: object) -> bool:
    """Whether the value is a numpy datetime64 with day unit."""
    return _is_foreign(value, "numpy", "datetime64") and value.dtype.str.endswith("[D]")  # type: ignore[attr-defined]


def bound_semantics(bound: Any, column_kind: ColumnKind | None = None) -> ColumnSemantics:
    """The column semantics of a temporal bound; a day-unit numpy bound is a date on a date column."""
    if column_kind is ColumnKind.DATE and is_numpy_day(bound):
        return ColumnSemantics(ColumnKind.DATE)
    kind = time_kind(bound)
    assert kind is not None
    return ColumnSemantics(ColumnKind.from_time_kind(kind))


def day_bound_for(bound: Any, column_kind: ColumnKind | None) -> Any:
    """A non-NaT day-unit numpy bound as a date on a date column or a naive midnight on a timestamp column."""
    if not is_numpy_day(bound) or _is_nat(bound):
        return bound
    if column_kind not in (ColumnKind.DATE, ColumnKind.WALL_TIME):
        return bound
    wall = normalize_time_value(bound)
    assert isinstance(wall, datetime)
    return wall.date() if column_kind is ColumnKind.DATE else wall


_MIN_WALL_MICROS = (datetime.min - EPOCH_WALL) // _MICRO
_MAX_WALL_MICROS = (datetime.max - EPOCH_WALL) // _MICRO
_ATTOS = {
    "W": 604_800 * 10**18,
    "D": 86_400 * 10**18,
    "h": 3_600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}
_NUMPY_UNIT = re.compile(r"[a-z0-9]+\[([0-9]*)([A-Za-z]+)\]")
_NAT_COUNT = -(2**63)
_MIN_EPOCH_DAYS = (date.min - EPOCH_DATE).days
_MAX_EPOCH_DAYS = (date.max - EPOCH_DATE).days
_MIN_DURATION_MICROS = timedelta.min // _MICRO
_MAX_DURATION_MICROS = timedelta.max // _MICRO


def _subject(where: str) -> str:
    return where or "the value"


def _not_temporal(value: object, where: str) -> TimeValueError:
    return TimeValueError(f"{_subject(where)} {value!r} is not a temporal value.")


def _sub_microsecond(value: object, where: str) -> TimeValueError:
    return TimeValueError(f"{_subject(where)} {value!r} has sub-microsecond precision; round it to microseconds first.")


def _out_of_range(value: object, where: str) -> TimeValueError:
    return TimeValueError(f"{_subject(where)} {value!r} is outside the supported datetime range (years 1 to 9999).")


def _numpy_count(value: Any, where: str) -> tuple[int, str]:
    """The raw integer count and unit of a numpy datetime64 or timedelta64; NaT raises."""
    match = _NUMPY_UNIT.fullmatch(str(value.dtype))
    count = int(value.astype("int64"))
    if match is None and count != _NAT_COUNT:
        raise TimeValueError(f"{_subject(where)} {value!r} has no unit; give it one such as 's' or 'us'.")
    if match is None or count == _NAT_COUNT:
        raise TimeValueError(f"{_subject(where)} {value!r} is NaT, not a time value.")
    return count * int(match.group(1) or 1), match.group(2)


def _numpy_micros(value: Any, where: str) -> int:
    count, unit = _numpy_count(value, where)
    if unit in ("Y", "M"):
        raise TimeValueError(f"{_subject(where)} {value!r} counts years or months, which have no fixed length.")
    micros, rest = divmod(count * _ATTOS[unit], 10**12)
    if rest:
        raise _sub_microsecond(value, where)
    return micros


_TARGET = {True: "nanosecond", False: "microsecond"}


def _epoch_count(value: Any, nanoseconds: bool, where: str) -> int | None:
    """Exact integer epoch count of one cell: UTC for aware, wall for naive; None for a gap."""
    if _is_gap(value):
        return None
    if getattr(value, "nanosecond", None) is not None:
        value = value.asm8
    if _is_foreign(value, "numpy", "datetime64"):
        count, unit = _numpy_count(value, where)
        if unit in ("Y", "M"):
            count, unit = _numpy_count(value.astype("datetime64[D]"), where)
        result, rest = divmod(count * _ATTOS[unit], 10**9 if nanoseconds else 10**12)
        if rest:
            raise TimeValueError(f"{where or 'A'} value {value!r} has digits below the {_TARGET[nanoseconds]}.")
    else:
        micros = wall_micros(value) if value.utcoffset() is None else instant_micros(value)
        result = micros * 1000 if nanoseconds else micros
    if not -(2**63) < result < 2**63:
        raise TimeValueError(
            f"{where or 'A'} value {value!r} is outside the {_TARGET[nanoseconds]} range"
            + (" (years 1677 to 2262)." if nanoseconds else ".")
        )
    return result


def _numpy_wall(value: Any, where: str) -> datetime:
    count, unit = _numpy_count(value, where)
    if unit in ("Y", "M"):
        year, month = (1970 + count, 1) if unit == "Y" else (1970 + count // 12, count % 12 + 1)
        if not 1 <= year <= 9999:
            raise _out_of_range(value, where)
        return datetime(year, month, 1)
    micros = _numpy_micros(value, where)
    if not _MIN_WALL_MICROS <= micros <= _MAX_WALL_MICROS:
        raise _out_of_range(value, where)
    return wall_from_micros(micros)


def _plain_datetime(value: datetime, where: str) -> datetime:
    if _is_foreign(value, "pandas", "Timestamp") and bool(getattr(value, "nanosecond", 0)):
        raise _sub_microsecond(value, where)
    return datetime(
        value.year, value.month, value.day, value.hour, value.minute, value.second, value.microsecond,
        tzinfo=value.tzinfo, fold=value.fold,
    )  # fmt: skip


def normalize_time_value(value: object, where: str = "") -> datetime | date | time | timedelta:
    """The normal form of a temporal scalar: UTC datetime, naive datetime, date, time or timedelta."""
    if isinstance(value, time) and value.utcoffset() is not None:
        raise TimeValueError(f"{_subject(where)} {value!r} is a time with a zone, which has no normal form.")
    kind = time_kind(value)
    if kind is None and not (isinstance(value, time) or _is_foreign(value, "numpy", "datetime64", "timedelta64")):
        raise _not_temporal(value, where)
    if _is_foreign(value, "numpy", "datetime64"):
        return _numpy_wall(value, where)
    if _is_foreign(value, "numpy", "timedelta64"):
        return duration_from_micros(_numpy_micros(value, where))
    if kind is TimeKind.DURATION:
        assert isinstance(value, timedelta)
        if _is_foreign(value, "pandas", "Timedelta") and bool(getattr(value, "nanoseconds", 0)):
            raise _sub_microsecond(value, where)
        return timedelta(days=value.days, seconds=value.seconds, microseconds=value.microseconds)
    if kind is TimeKind.DATE:
        assert isinstance(value, date)
        return date(value.year, value.month, value.day)
    if kind is TimeKind.TIME_OF_DAY:
        assert isinstance(value, time)
        return time(value.hour, value.minute, value.second, value.microsecond, fold=value.fold)
    assert isinstance(value, datetime)
    plain = _plain_datetime(value, where)
    offset = plain.utcoffset()
    if offset is None:
        return plain.replace(tzinfo=None)
    micros = wall_micros(plain.replace(tzinfo=None)) - duration_micros(offset)
    if not _MIN_WALL_MICROS <= micros <= _MAX_WALL_MICROS:
        raise _out_of_range(value, where)
    return instant_from_micros(micros)


def _wrong_kind(value: object, expected: str) -> TimeValueError:
    return TimeValueError(f"Expected {expected}, got {value!r}.")


def _reject_nanoseconds(value: datetime) -> None:
    if _is_foreign(value, "pandas", "Timestamp") and bool(getattr(value, "nanosecond", 0)):
        raise _sub_microsecond(value, "")


def instant_micros(value: datetime) -> int:
    """Microseconds since the UTC epoch of an aware datetime."""
    if not isinstance(value, datetime) or (offset := value.utcoffset()) is None:
        raise _wrong_kind(value, "an aware datetime")
    _reject_nanoseconds(value)
    return (value.replace(tzinfo=None) - EPOCH_WALL - offset) // _MICRO


def wall_micros(value: datetime) -> int:
    """Microseconds since the wall-clock epoch of a naive datetime."""
    if not isinstance(value, datetime) or value.utcoffset() is not None:
        raise _wrong_kind(value, "a naive datetime")
    _reject_nanoseconds(value)
    return (value - EPOCH_WALL) // _MICRO


def epoch_days(value: date) -> int:
    """Days since 1970-01-01 of a date."""
    if not isinstance(value, date) or isinstance(value, datetime):
        raise _wrong_kind(value, "a date")
    return (value - EPOCH_DATE).days


def duration_micros(value: timedelta) -> int:
    """Whole microseconds of a timedelta."""
    if not isinstance(value, timedelta):
        raise _wrong_kind(value, "a timedelta")
    return value // _MICRO


def instant_from_micros(micros: int) -> datetime:
    """The UTC datetime at micros since the epoch."""
    if not _MIN_WALL_MICROS <= micros <= _MAX_WALL_MICROS:
        raise _out_of_range(micros, "")
    return EPOCH_UTC + timedelta(microseconds=micros)


def wall_from_micros(micros: int) -> datetime:
    """The naive datetime at micros since the wall-clock epoch."""
    if not _MIN_WALL_MICROS <= micros <= _MAX_WALL_MICROS:
        raise _out_of_range(micros, "")
    return EPOCH_WALL + timedelta(microseconds=micros)


def date_from_epoch_days(days: int) -> date:
    """The date days after 1970-01-01."""
    if not _MIN_EPOCH_DAYS <= days <= _MAX_EPOCH_DAYS:
        raise _out_of_range(days, "")
    return EPOCH_DATE + timedelta(days=days)


def duration_from_micros(micros: int) -> timedelta:
    """The timedelta of micros microseconds."""
    if not _MIN_DURATION_MICROS <= micros <= _MAX_DURATION_MICROS:
        raise TimeValueError(f"The value {micros!r} is outside the supported timedelta range.")
    return timedelta(microseconds=micros)


_ISO_BODY = (
    r"([0-9]{4})-([0-9]{2})-([0-9]{2})"
    r"(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]{1,9}))?)?(Z|[+-][0-9]{2}:[0-9]{2})?)?"
)
ISO_TIME_PATTERN = f"^{_ISO_BODY}$"
_ISO_RE = re.compile(_ISO_BODY, re.ASCII)
_HOUR, _SIXTY = "(?:[01][0-9]|2[0-3])", "[0-5][0-9]"
ISO_OFFSET_PATTERN = r"(?:Z|[+-][0-9]{2}:[0-9]{2})$"
_YEAR = "(?:[0-9]{3}[1-9]|[0-9]{2}[1-9][0-9]|[0-9][1-9][0-9]{2}|[1-9][0-9]{3})"
ISO_RANGE_PATTERN = (
    rf"^{_YEAR}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"
    rf"(?:[T ]{_HOUR}:{_SIXTY}(?::{_SIXTY}(?:\.[0-9]{{1,6}}0{{0,3}})?)?(?:Z|[+-]{_HOUR}:{_SIXTY})?)?$"
)


def time_text_error(column: str, text: object) -> TimeValueError:
    """The error for a cell of a text time column that is outside the strict ISO profile."""
    return TimeValueError(
        f"Column {column!r} holds {text!r}, which is not ISO-8601 time text; use YYYY-MM-DD[THH:MM[:SS[.f]][Z|+HH:MM]]."
    )


def mixed_time_text_error(column: str) -> TimeValueError:
    """The error for a text time column that mixes dates, naive and offset time text."""
    return TimeValueError(f"Column {column!r} mixes dates, naive and offset time text; make them all one kind.")


def _iso_error(text: object, reason: str) -> TimeValueError:
    return TimeValueError(
        f"Cannot read {text!r} as ISO-8601 time text ({reason}); use YYYY-MM-DD[THH:MM[:SS[.f]][Z|+HH:MM]]."
    )


def _read_iso(text: object) -> datetime | date | TimeValueError:
    if not isinstance(text, str):
        return _iso_error(text, "not text")
    match = _ISO_RE.fullmatch(text)
    if match is None:
        return _iso_error(text, "unsupported shape")
    year, month, day = int(match[1]), int(match[2]), int(match[3])
    if year < 1 or not 1 <= month <= 12 or not 1 <= day <= calendar.monthrange(year, month)[1]:
        return _iso_error(text, "date out of range")
    if match[4] is None:
        return date(year, month, day)
    hour, minute, second = int(match[4]), int(match[5]), int(match[6] or 0)
    if hour > 23 or minute > 59 or second > 59:
        return _iso_error(text, "time out of range")
    fraction = (match[7] or "").ljust(9, "0")
    if fraction[6:] != "000":
        return _iso_error(text, "digits below the microsecond")
    zone: tzinfo | None = None
    if match[8] is not None:
        zone = UTC
        if match[8] != "Z":
            offset_hour, offset_minute = int(match[8][1:3]), int(match[8][4:6])
            if offset_hour > 23 or offset_minute > 59:
                return _iso_error(text, "offset out of range")
            delta = timedelta(hours=offset_hour, minutes=offset_minute)
            zone = timezone(-delta if match[8][0] == "-" else delta) if delta else UTC
    return datetime(year, month, day, hour, minute, second, int(fraction[:6]), tzinfo=zone)


def parse_iso(text: str) -> datetime | date:
    """Parse the strict ISO profile: a date, or a naive or aware datetime; raises TimeValueError otherwise."""
    result = _read_iso(text)
    if isinstance(result, TimeValueError):
        raise result
    return result


def parse_iso_or_none(text: str) -> datetime | date | None:
    """parse_iso, or None when the text is outside the profile."""
    result = _read_iso(text)
    return None if isinstance(result, TimeValueError) else result


_DATE_DIRECTIVES = frozenset("YymdbBjaAwuUWGV")
_DIRECTIVE = re.compile(r"%(.)", re.DOTALL)


def is_date_only_format(fmt: object) -> bool:
    """A strptime format of date directives only (plus %%), with at least one directive."""
    if not isinstance(fmt, str):
        return False
    directives = [m[1] for m in _DIRECTIVE.finditer(fmt) if m[1] != "%"]
    return bool(directives) and _DATE_DIRECTIVES.issuperset(directives)


def _read_time_text(text: object, fmt: str | None) -> datetime | date | TimeValueError:
    if fmt is None:
        return _read_iso(text)
    if not is_date_only_format(fmt):
        raise TimeValueError(f"The date format {fmt!r} must be a date-only strptime format such as '%m/%d/%Y'.")
    if not isinstance(text, str):
        return _iso_error(text, "not text")
    try:
        return datetime.strptime(text, fmt).date()
    except ValueError:
        return TimeValueError(f"Cannot read {text!r} with the date format {fmt!r}.")


def parse_time_text(text: str, fmt: str | None = None) -> datetime | date:
    """Parse ISO text (fmt None) or text in a date-only strptime format; raises TimeValueError otherwise."""
    result = _read_time_text(text, fmt)
    if isinstance(result, TimeValueError):
        raise result
    return result


def try_parse_time_text(text: str, fmt: str) -> datetime | date | None:
    """The value of text in a date-only strptime format, None when it does not match."""
    result = _read_time_text(text, fmt)
    return None if isinstance(result, TimeValueError) else result


def parse_time_column(values: Iterable[object], column: str, fmt: str | None = None) -> list[Any]:
    """Parse the cells of a text time column (None stays None); one kind only, instants in UTC."""
    result: list[Any] = []
    kinds: set[str] = set()
    for cell in values:
        if cell is None or cell == "":
            result.append(None)
            continue
        parsed = _read_time_text(cell, fmt)
        if isinstance(parsed, TimeValueError):
            raise TimeValueError(f"Column {column!r}: {parsed}")
        if not isinstance(parsed, datetime):
            kinds.add("date")
        elif parsed.utcoffset() is None:
            kinds.add("naive")
        else:
            kinds.add("aware")
            parsed = parsed.astimezone(UTC)
        if len(kinds) > 1:
            raise mixed_time_text_error(column)
        result.append(parsed)
    return result


def format_iso(value: object) -> str:
    """ISO text of the normal form of a temporal scalar."""
    normal = normalize_time_value(value)
    if isinstance(normal, timedelta | time):
        raise TimeValueError(f"A duration or time of day {value!r} has no ISO time text.")
    return normal.isoformat()


def _mix_subject(column: str | None, field: str | None) -> str:
    if field is None:
        return "Values mix" if column is None else f"Column {column!r} mixes"
    return f"Field {field!r} mixes" if column is None else f"Column {column!r} field {field!r} mixes"


def _naive_aware_mix(column: str | None, field: str | None) -> TimeValueError:
    return TimeValueError(f"{_mix_subject(column, field)} naive and aware datetimes; make them all naive or all aware.")


def _date_datetime_mix(column: str | None, field: str | None) -> TimeValueError:
    return TimeValueError(f"{_mix_subject(column, field)} dates and datetimes; make them all dates or all datetimes.")


def _mixed_zones(names: list[str], column: str | None, field: str | None) -> TimeValueError:
    return TimeValueError(
        f"{_mix_subject(column, field)} time zones {names}; convert the values to one zone (astimezone)."
    )


_NEVER_GAP = frozenset({int, str, bool, bytes, datetime, date})


def _is_gap(value: object) -> bool:
    if type(value) in _NEVER_GAP:
        return False
    if value is None or _is_nat(value) or _is_foreign(value, "pandas", "NAType"):
        return True
    if isinstance(value, Decimal):
        return value.is_nan()
    return isinstance(value, float) and value != value


def _has_sub_microsecond(value: object) -> bool:
    if _is_foreign(value, "numpy", "datetime64"):
        count, unit = _numpy_count(value, "")
        return unit in _ATTOS and bool(count * _ATTOS[unit] % 10**12)
    return _is_foreign(value, "pandas", "Timestamp") and bool(getattr(value, "nanosecond", 0))


_PLAIN_LEAVES = frozenset({int, str, bool, bytes})


def _add_leaf(
    value: object,
    temporal: bool,
    path: tuple[str, ...],
    groups: dict[tuple[str, ...], list[Any]],
    dead: set[tuple[str, ...]],
) -> None:
    if temporal or path in groups:
        groups.setdefault(path, []).append(value)
    else:
        dead.add(path)


def _collect_leaves(
    values: Iterable[object],
    path: tuple[str, ...],
    groups: dict[tuple[str, ...], list[Any]],
    dead: set[tuple[str, ...]],
) -> None:
    for value in values:
        if path in dead:
            return
        cls = type(value)
        if cls is datetime or cls is date:
            groups.setdefault(path, []).append(value)
        elif cls in _PLAIN_LEAVES or (cls is float and value == value):
            _add_leaf(value, False, path, groups, dead)
        elif isinstance(value, list | tuple):
            _collect_leaves(value, path, groups, dead)
        elif isinstance(value, dict):
            for key, item in value.items():
                _collect_leaves((item,), (*path, str(key)), groups, dead)
        elif not _is_gap(value):
            _add_leaf(value, isinstance(value, date) or _is_foreign(value, "numpy", "datetime64"), path, groups, dead)


def time_leaves(values: Iterable[object]) -> dict[tuple[str, ...], list[Any]]:
    """Leaves of nested list, tuple and dict cells per path, led by a temporal leaf; dict keys extend the path."""
    groups: dict[tuple[str, ...], list[Any]] = {}
    _collect_leaves(values, (), groups, set())
    return groups


def _check_nested(values: Collection[object], column: str | None) -> None:
    for path, group in time_leaves(values).items():
        check_time_column(group, column, ".".join(path) if path else None)


def check_time_column(
    values: Collection[object], column: str | None = None, field: str | None = None
) -> TimeUnit | None:
    """Raise TimeValueError on a date/datetime, naive/aware or two-zone mix; return the unit needed, else None."""
    dtype = getattr(values, "dtype", None)
    if dtype is not None and str(dtype) != "object":
        return None
    has_date = has_datetime = has_naive = has_aware = nanoseconds = False
    zones: dict[int, tzinfo] = {}
    first = True
    for value in values:
        cls = type(value)
        is_numpy = False
        if cls is not datetime and cls is not date:
            if _is_gap(value):
                continue
            if first and isinstance(value, list | tuple | dict):
                _check_nested(values, column)
                return None
            is_numpy = _is_foreign(value, "numpy", "datetime64")
            if first and not (isinstance(value, date) or is_numpy):
                return None
        first = False
        if cls is datetime or is_numpy or isinstance(value, datetime):
            has_datetime = True
            if is_numpy or value.utcoffset() is None:  # type: ignore[attr-defined]
                has_naive = True
            else:
                tz = value.tzinfo  # type: ignore[attr-defined]
                has_aware = True
                zones.setdefault(id(tz), tz)
            if cls is not datetime:
                nanoseconds = nanoseconds or _has_sub_microsecond(value)
        elif isinstance(value, date):
            has_date = True
    if has_date and has_datetime:
        raise _date_datetime_mix(column, field)
    if has_naive and has_aware:
        raise _naive_aware_mix(column, field)
    if len(zones) > 1:
        names = set()
        for tz in zones.values():
            if (name := zone_name_or_none(tz)) is None:
                raise unnameable_zone(tz, _where(column, field))
            names.add(name)
        if len(names) > 1:
            raise _mixed_zones(sorted(names), column, field)
    return TimeUnit.NANOSECOND if nanoseconds else None if first else TimeUnit.MICROSECOND


def _where(column: str | None, field: str | None) -> str:
    where = "" if column is None else f" in column {column!r}"
    if field is not None:
        where += f" field {field!r}" if column is not None else f" in field {field!r}"
    return where


_OFFSET_NAME = re.compile(r"([+-])([0-9]{2}):([0-9]{2})")


def zone_info(name: str) -> tzinfo:
    """The zone of a canonical name: UTC, a +HH:MM offset or an IANA key; the inverse of zone_name."""
    if not isinstance(name, str):
        raise _wrong_kind(name, "a zone name")
    if name == "UTC":
        return UTC
    shape = _OFFSET_NAME.fullmatch(name)
    canonical = _text_zone_name(name) if shape or name[:1] not in "+-" else None
    if canonical is None:
        raise TimeValueError(
            f"Unknown time zone {name!r}; use UTC, a +HH:MM offset or an IANA zone key.{_no_database_hint(name)}"
        )
    if canonical == "UTC":
        return UTC
    offset = _OFFSET_NAME.fullmatch(canonical)
    if offset is None:
        return ZoneInfo(canonical)
    delta = timedelta(hours=int(offset[2]), minutes=int(offset[3]))
    return timezone(-delta if offset[1] == "-" else delta)


def localize(wall: datetime, zone: tzinfo | str, rule: TimeRule, *, source_offset: timedelta | None = None) -> datetime:
    """Turn a naive wall time in zone into an instant under the rule's gap and repeated knobs."""
    if wall.utcoffset() is not None:
        raise _wrong_kind(wall, "a naive wall time")
    tz = zone_info(zone) if isinstance(zone, str) else zone
    guess = wall.replace(tzinfo=UTC)
    day = timedelta(days=1)
    before_offset = (guess - day).astimezone(tz).utcoffset()
    after_offset = (guess + day).astimezone(tz).utcoffset()
    assert before_offset is not None and after_offset is not None
    before = guess - before_offset
    after = guess - after_offset
    before_valid = before.astimezone(tz).utcoffset() == before_offset
    after_valid = after.astimezone(tz).utcoffset() == after_offset
    if not before_valid and not after_valid and rule.gap == "raise":
        raise TimeValueError(
            f"The wall time {wall.isoformat()} does not exist in {tz}; "
            "set gap to 'forward' to move it forward by the gap."
        )
    if before_valid and after_valid and before_offset != after_offset:
        if rule.repeated == "raise":
            raise TimeValueError(
                f"The wall time {wall.isoformat()} occurs twice in {tz}; "
                "set repeated to 'source', 'earlier' or 'later' to pick one instant."
            )
        use_after = rule.repeated == "later" or (rule.repeated == "source" and source_offset == after_offset)
    else:
        use_after = after_valid and not before_valid
    return (after if use_after else before).astimezone(tz)


def elapsed(later: datetime, earlier: datetime) -> timedelta:
    """The true elapsed time between two aware datetimes, or the wall difference of two naive ones."""
    if not isinstance(later, datetime) or not isinstance(earlier, datetime):
        raise _wrong_kind((later, earlier), "two datetimes")
    if later.utcoffset() is not None and earlier.utcoffset() is not None:
        return duration_from_micros(instant_micros(later) - instant_micros(earlier))
    if later.utcoffset() is None and earlier.utcoffset() is None:
        return duration_from_micros(wall_micros(later) - wall_micros(earlier))
    raise TimeValueError(f"Cannot subtract {earlier!r} from {later!r}: one is aware and the other is naive.")

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta, timezone
from functools import cache
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.contract.time_value import (
    TimeKind,
    _is_foreign,
    instant_micros,
    normalize_time_value,
    parse_iso,
    parse_iso_or_none,
    time_kind,
    zone_info,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import is_gap
from mloda_plugins.compute_framework.base_implementations.sql import sql_type_semantics

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


INSTANT_FN = "_mloda_instant_us"
IN_ZONE_FN = "_mloda_in_zone"


_SECOND_OFFSET = re.compile(r"([+-])([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]{1,6}))?", re.ASCII)
_zone = cache(zone_info)


def _read_stored_text(text: str) -> datetime | date:
    """Parse text SQLite stored from isoformat(), including an offset with seconds."""
    match = re.search(r"[+-][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?$", text, re.ASCII)
    if match is None:
        return parse_iso(text)
    naive = parse_iso(text[: match.start()])
    offset = _SECOND_OFFSET.fullmatch(match.group())
    if not isinstance(naive, datetime) or naive.tzinfo is not None or offset is None:
        return parse_iso(text)
    delta = timedelta(
        hours=int(offset[2]),
        minutes=int(offset[3]),
        seconds=int(offset[4]),
        microseconds=int((offset[5] or "").ljust(6, "0")),
    )
    return naive.replace(tzinfo=timezone(-delta if offset[1] == "-" else delta))


def _read_instant(value: str) -> datetime:
    """The datetime of ISO text; a date is its midnight and a naive datetime is read as UTC."""
    parsed = _read_stored_text(value)
    if not isinstance(parsed, datetime):
        parsed = datetime.combine(parsed, time())
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _instant_us(value: str | None) -> int | None:
    """Integer microseconds since the epoch of an ISO-8601 date/datetime text (naive read as UTC)."""
    if value is None:
        return None
    return instant_micros(_read_instant(value))


def _in_zone(value: str | None, zone: str) -> str | None:
    """ISO text of the instant in ``zone``, as ``from_arrow`` writes it (naive read as UTC)."""
    if value is None:
        return None
    return _read_instant(value).astimezone(_zone(zone)).isoformat()


def is_function_registered(conn: sqlite3.Connection, name: str) -> bool:
    """True when the connection already has ``name`` (always False below SQLite 3.30, which lacks the pragma)."""
    # pragma_function_list stores names lowercased.
    return (
        sqlite3.sqlite_version_info >= (3, 30, 0)
        and conn.execute("SELECT 1 FROM pragma_function_list WHERE name = ?", (name.lower(),)).fetchone() is not None
    )


def register_instant_function(conn: sqlite3.Connection) -> None:
    """Register the instant functions once per connection (SQLite below 3.30 lacks the pragma and re-registers)."""
    # Re-registering fails while a statement is active.
    if is_function_registered(conn, IN_ZONE_FN):
        return
    conn.create_function(INSTANT_FN, 1, _instant_us, deterministic=True)
    conn.create_function(IN_ZONE_FN, 2, _in_zone, deterministic=True)


def _is_numpy_nat(value: Any) -> bool:
    return is_gap(value) and type(value).__module__.split(".")[0] == "numpy"


def is_date_or_timestamp(data: Any, column: str) -> bool:
    arrow_type = data.types[data.columns.index(column)]
    return bool(pa.types.is_date(arrow_type) or pa.types.is_timestamp(arrow_type))


def require_instant_bounds(column: str, bounds: tuple[Any, ...], inline: bool = False) -> None:
    """Raise TimeValueError unless every bound is a temporal scalar or text ``_instant_us`` parses.

    ``inline`` bounds are written into the SQL text, so only date and datetime objects qualify.
    """
    for bound in bounds:
        if is_gap(bound) and not (inline and (_is_numpy_nat(bound) or _is_foreign(bound, "pandas", "NAType"))):
            continue
        kind = time_kind(bound)
        if kind in (TimeKind.INSTANT, TimeKind.WALL_TIME, TimeKind.DATE) and (not inline or isinstance(bound, date)):
            normalize_time_value(bound, f"Column {column!r} bound")
        elif parse_iso_or_none(bound) is None:
            raise TimeValueError(
                f"Column {column!r} is a date or timestamp column; "
                f"the bound {bound!r} must be a date, a datetime or ISO-8601 text."
            )


def is_text_type(arrow_type: Any) -> bool:
    """True for a string-like Arrow type or a dictionary of one."""
    if pa.types.is_dictionary(arrow_type):
        arrow_type = arrow_type.value_type
    return bool(sql_type_semantics.is_string_like_arrow_type(arrow_type))


def _is_time_bound(bound: Any) -> bool:
    if time_kind(bound) in (TimeKind.INSTANT, TimeKind.WALL_TIME, TimeKind.DATE):
        return True
    return is_gap(bound) and (_is_numpy_nat(bound) or type(bound).__name__ == "NaTType")


def reject_text_time_bounds(data: Any, column: str, bounds: Iterable[Any], label: str) -> None:
    """Raise TimeValueError when a date or datetime bound meets an untyped text column."""
    if column not in data.columns or not any(_is_time_bound(b) for b in bounds):
        return
    if is_text_type(data.types[data.columns.index(column)]):
        raise TimeValueError(
            f"Column {column!r} holds text, which does not compare with a date or datetime {label}. "
            "Give it a date or timestamp type, or parse it to one first."
        )

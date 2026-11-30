from __future__ import annotations

import sqlite3
from functools import lru_cache
from datetime import date, datetime, timedelta, UTC
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
INSTANT_FN = "_mloda_instant_us"
IN_ZONE_FN = "_mloda_in_zone"


def _instant_us(value: str | None) -> int | None:
    """Integer microseconds since the epoch of an ISO-8601 date/datetime text (naive read as UTC)."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return (parsed - _EPOCH) // timedelta(microseconds=1)


@lru_cache(maxsize=None)
def _zone_tzinfo(zone: str) -> Any:
    return pa.scalar(0, pa.timestamp("us", tz=zone)).as_py().tzinfo


def _in_zone(value: str | None, zone: str) -> str | None:
    """ISO text of the instant in ``zone``, as ``from_arrow`` writes it (naive read as UTC)."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(_zone_tzinfo(zone)).isoformat()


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


def is_date_or_timestamp(data: Any, column: str) -> bool:
    arrow_type = data.types[data.columns.index(column)]
    return bool(pa.types.is_date(arrow_type) or pa.types.is_timestamp(arrow_type))


def _is_instant_text(bound: Any) -> bool:
    """True for text that ``_instant_us`` parses."""
    if not isinstance(bound, str):
        return False
    # fromisoformat has no non-raising API
    try:
        datetime.fromisoformat(bound)
    except ValueError:
        return False
    return True


def require_instant_bounds(column: str, bounds: tuple[Any, ...]) -> None:
    """Raise TimeValueError unless every bound is a date, a datetime or text ``_instant_us`` parses."""
    for bound in bounds:
        if not isinstance(bound, (date, datetime)) and not _is_instant_text(bound):
            raise TimeValueError(
                f"Column {column!r} is a date or timestamp column; "
                f"the bound {bound!r} must be a date, a datetime or ISO-8601 text."
            )

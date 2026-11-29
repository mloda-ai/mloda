from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, UTC
from typing import Any

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
INSTANT_FN = "_mloda_instant_us"


def _instant_us(value: str | None) -> int | None:
    """Integer microseconds since the epoch of an ISO-8601 date/datetime text (naive read as UTC)."""
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return (parsed - _EPOCH) // timedelta(microseconds=1)


def register_instant_function(conn: sqlite3.Connection) -> None:
    conn.create_function(INSTANT_FN, 1, _instant_us, deterministic=True)


def is_date_or_timestamp(data: Any, column: str) -> bool:
    arrow_type = data.types[data.columns.index(column)]
    return bool(pa.types.is_date(arrow_type) or pa.types.is_timestamp(arrow_type))

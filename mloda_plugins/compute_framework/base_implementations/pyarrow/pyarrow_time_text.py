"""Parse a pyarrow text column of ISO-8601 time text into date32, timestamp[us] or timestamp[us, UTC]."""

from __future__ import annotations

from typing import Any

try:
    import pyarrow as pa
    import pyarrow.compute as pc
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]
    pc = None

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind
from mloda.core.abstract_plugins.components.contract.time_value import (
    ISO_OFFSET_PATTERN,
    ISO_RANGE_PATTERN,
    mixed_time_text_error,
    time_text_error,
    try_parse_time_text,
)


def _empty_type(kind: ColumnKind) -> Any:
    return {
        ColumnKind.DATE: pa.date32(),
        ColumnKind.WALL_TIME: pa.timestamp("us"),
        ColumnKind.INSTANT: pa.timestamp("us", "UTC"),
    }[kind]


def _count(mask: Any) -> int:
    return int(pc.sum(pc.fill_null(mask, False)).as_py() or 0)


def _first(values: Any, mask: Any) -> Any:
    return values.filter(pc.fill_null(mask, False))[0].as_py()


def _fraction(text: Any) -> Any:
    """The fractional seconds of each cell as a microsecond duration; null becomes zero."""
    digits = pc.struct_field(pc.extract_regex(text, r"\.(?P<f>[0-9]+)"), "f")
    micros = pc.cast(pc.utf8_rpad(pc.utf8_slice_codeunits(digits, 0, 6), 6, "0"), pa.int64())
    return pc.cast(pc.fill_null(micros, 0), pa.duration("us"))


def _offset(text: Any) -> Any:
    """The UTC offset of each cell as a duration; Z and null become zero."""
    parts = pc.extract_regex(text, r"(?P<sign>[+-])(?P<h>[0-9]{2}):(?P<m>[0-9]{2})$")
    hours, minutes = (pc.cast(pc.struct_field(parts, name), pa.int64()) for name in ("h", "m"))
    seconds = pc.add(pc.multiply(hours, 3600), pc.multiply(minutes, 60))
    signed = pc.if_else(pc.equal(pc.struct_field(parts, "sign"), "-"), pc.negate(seconds), seconds)
    return pc.cast(pc.fill_null(signed, 0), pa.duration("s"))


def _read(text: Any, aware: bool) -> Any:
    base = pc.replace_substring(pc.replace_substring_regex(text, r"\.[0-9]+", ""), " ", "T", max_replacements=1)
    if aware:
        base = pc.replace_substring_regex(base, ISO_OFFSET_PATTERN, "")
    parsed = pc.coalesce(
        *(pc.strptime(base, f"%Y-%m-%dT%H:%M{seconds}", "us", error_is_null=True) for seconds in (":%S", ""))
    )
    if aware:
        # strptime's %z depends on the operating system: macOS rejects Z, Windows every offset.
        parsed = pc.cast(pc.subtract(parsed, _offset(text)), pa.timestamp("us", "UTC"))
    return pc.add(parsed, _fraction(text))


def parse_iso_time_text(values: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
    """Parse ISO text cells; raises TimeValueError naming the column on a cell outside the profile or a mix.

    A column without a value comes back as it is, or as an all-null column of empty_kind.
    """
    text = pc.cast(values, pa.string())
    text = pc.if_else(pc.equal(text, ""), pa.scalar(None, pa.string()), text)
    present = pc.is_valid(text)
    if _count(present) == 0:
        return values if empty_kind is None else pa.nulls(len(values), _empty_type(empty_kind))
    valid = pc.fill_null(pc.match_substring_regex(text, ISO_RANGE_PATTERN), False)
    days = pc.strptime(pc.utf8_slice_codeunits(text, 0, 10), "%Y-%m-%d", "s", error_is_null=True)
    day = pc.cast(pc.if_else(valid, pc.utf8_slice_codeunits(text, 8, 10), "01"), pa.int64())
    unread = pc.and_(present, pc.invert(pc.and_(valid, pc.fill_null(pc.equal(pc.day(days), day), False))))
    if _count(unread):
        raise time_text_error(column, _first(text, unread))
    is_date = pc.equal(pc.utf8_length(text), 10)
    is_aware = pc.match_substring_regex(text, ISO_OFFSET_PATTERN)
    dates, aware = _count(is_date), _count(is_aware)
    wall = _count(present) - dates - aware
    if sum(bool(n) for n in (dates, aware, wall)) > 1:
        raise mixed_time_text_error(column)
    if dates:
        return pc.cast(days, pa.date32())
    parsed = _read(text, bool(aware))
    failed = pc.and_(present, pc.is_null(parsed))
    if _count(failed):
        raise time_text_error(column, _first(text, failed))
    return parsed


def parse_declared_date_column(values: Any, fmt: str) -> Any:
    """A text column read in a date-only strptime format as date32, None when a present cell does not match.

    Empty cells and CSV null tokens count as null.
    """
    from pyarrow import csv as pyarrow_csv

    text = pc.cast(values, pa.string())
    absent = pc.or_(pc.is_null(text), pc.is_in(text, value_set=pa.array(pyarrow_csv.ConvertOptions().null_values)))
    cells = pc.if_else(absent, pa.scalar(None, pa.string()), text)
    distinct = pc.drop_null(pc.unique(cells))
    dates = [try_parse_time_text(cell, fmt) for cell in distinct.to_pylist()]
    if None in dates:
        return None
    return pc.take(pa.array(dates, pa.date32()), pc.index_in(cells, value_set=distinct))

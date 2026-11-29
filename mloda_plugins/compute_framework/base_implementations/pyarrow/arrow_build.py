"""Arrow builders that keep the instants and zone of aware datetimes.

With PYARROW_IGNORE_TIMEZONE=1 plain pyarrow reads the wall time of an aware datetime as UTC.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from functools import cache
from typing import Any
from zoneinfo import ZoneInfo, available_timezones

from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_utils import (
    _PLAIN_TYPES,
    is_nat,
)

_FAST_TYPES = _PLAIN_TYPES | {float}

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


def _zone_name(tz: tzinfo, values: list[datetime], where: str) -> str:
    if pa is None:
        return _zone_name_without_pyarrow(tz, values, where)
    name = None
    resolved = None
    # pyarrow has no validating API, so its errors are translated into the rule's ValueError.
    try:
        name = pa.lib.tzinfo_to_string(tz)
        resolved = pa.lib.string_to_tzinfo(name)
    except (TypeError, NotImplementedError, KeyError, ValueError, AttributeError) as error:
        raise ValueError(_unnameable(tz, name, where)) from error
    if any(v.astimezone(resolved).utcoffset() != v.utcoffset() for v in values if v.tzinfo == tz):
        raise ValueError(_unnameable(tz, name, where))
    return str(name)


@cache
def _known_zones() -> frozenset[str]:
    return frozenset(available_timezones())


def _zone_name_without_pyarrow(tz: tzinfo, values: list[datetime], where: str) -> str:
    if tz is UTC:
        return "UTC"
    if isinstance(tz, ZoneInfo) and tz.key is not None:
        return tz.key
    if isinstance(tz, timezone):
        offset = tz.utcoffset(None)
        minutes, seconds = divmod(int(offset.total_seconds()), 60)
        if seconds == 0 and not offset.microseconds:
            hours, mins = divmod(abs(minutes), 60)
            return f"{'-' if minutes < 0 else '+'}{hours:02d}:{mins:02d}"
    elif tz.utcoffset(None) == timedelta(0) and tz.tzname(None) == "UTC":
        return "UTC"
    zone = getattr(tz, "zone", None)
    if isinstance(zone, str) and zone in _known_zones():
        resolved = ZoneInfo(zone)
        if all(v.astimezone(resolved).utcoffset() == v.utcoffset() for v in values if v.tzinfo == tz):
            return zone
    raise ValueError(_unnameable(tz, None, where))


def _unnameable(tz: tzinfo, name: str | None, where: str) -> str:
    detail = f"{tz!r}" if name is None else f"{tz!r} (name {name!r})"
    return f"Cannot name the time zone {detail}{where}; use a zone with a readable name."


def is_gap(v: Any) -> bool:
    """True for None, pd.NaT and NumPy NaT."""
    return v is None or (type(v) not in _FAST_TYPES and is_nat(v))


def has_gap(values: Any) -> bool:
    """True if a non-None gap sits at any list or tuple depth or in a dict value."""
    if isinstance(values, dict):
        values = values.values()
    return any(has_gap(v) if isinstance(v, (list, tuple, dict)) else v is not None and is_gap(v) for v in values)


def null_gaps(values: Any) -> Any:
    """Copy with every gap at any list depth and in dict values as None; tuples stay tuples."""
    if isinstance(values, dict):
        return {
            k: null_gaps(v) if isinstance(v, (list, tuple, dict)) else None if is_gap(v) else v
            for k, v in values.items()
        }
    items = [null_gaps(v) if isinstance(v, (list, tuple, dict)) else None if is_gap(v) else v for v in values]
    return tuple(items) if isinstance(values, tuple) else items


def _child_type(dtype: Any, key: Any = None) -> Any:
    """The Arrow type of a list item (key None) or struct field, None when unknown."""
    if dtype is None:
        return None
    if key is not None:
        index = dtype.get_field_index(key) if pa.types.is_struct(dtype) and isinstance(key, str) else -1
        return dtype.field(index).type if index >= 0 else None
    is_list_like = pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype)
    return dtype.value_type if is_list_like else None


def _walk(values: Any, path: tuple[Any, ...], dtype: Any, groups: dict[Any, list[datetime]], dead: set[Any]) -> None:
    is_map = dtype is not None and pa.types.is_map(dtype)
    for v in values:
        if path in dead:
            return
        if is_map and isinstance(v, (list, tuple, dict)):
            for key, item in v.items() if isinstance(v, dict) else v:
                _walk([key], (*path, "key"), dtype.key_type, groups, dead)
                _walk([item], (*path, "value"), dtype.item_type, groups, dead)
        elif isinstance(v, tuple) and dtype is not None and pa.types.is_struct(dtype):
            for field, item in zip(dtype, v):
                _walk([item], (*path, field.name), field.type, groups, dead)
        elif isinstance(v, (list, tuple)):
            _walk(v, path, _child_type(dtype), groups, dead)
        elif isinstance(v, dict):
            for key, item in v.items():
                _walk([item], (*path, key), _child_type(dtype, key), groups, dead)
        elif not is_gap(v):
            if isinstance(v, datetime):
                groups.setdefault(path, []).append(v)
            else:
                dead.add(path)
                groups.pop(path, None)


def datetime_fields(values: Any, dtype: Any = None) -> dict[tuple[Any, ...], tuple[str | None, list[datetime]]]:
    """Datetime leaves per struct-field path with the path's display name; paths with other leaves are dropped."""
    groups: dict[tuple[Any, ...], list[datetime]] = {}
    _walk(values, (), dtype, groups, set())
    return {path: (".".join(map(str, path)) if path else None, group) for path, group in groups.items()}


def utc_copy(values: Any) -> Any:
    if isinstance(values, (list, tuple)):
        items = [utc_copy(v) for v in values]
        return tuple(items) if isinstance(values, tuple) else items
    if isinstance(values, dict):
        return {utc_copy(k): utc_copy(v) for k, v in values.items()}
    if is_gap(values):
        return None
    return values.astimezone(UTC) if isinstance(values, datetime) and values.tzinfo is not None else values


def _with_zone(
    dtype: pa.DataType, zones: dict[tuple[str, ...], str], path: tuple[str, ...] = (), *, aware_only: bool = False
) -> pa.DataType:
    """Stamp ``zones`` on timestamp leaves; with ``aware_only`` naive leaves stay naive."""
    if pa.types.is_timestamp(dtype):
        return pa.timestamp(dtype.unit, tz=zones[path]) if path in zones and (dtype.tz or not aware_only) else dtype
    if pa.types.is_list(dtype):
        return pa.list_(_with_zone(dtype.value_type, zones, path, aware_only=aware_only))
    if pa.types.is_large_list(dtype):
        return pa.large_list(_with_zone(dtype.value_type, zones, path, aware_only=aware_only))
    if pa.types.is_struct(dtype):
        return pa.struct(
            [pa.field(f.name, _with_zone(f.type, zones, (*path, f.name), aware_only=aware_only)) for f in dtype]
        )
    if pa.types.is_map(dtype):
        key = _with_zone(dtype.key_type, zones, (*path, "key"), aware_only=aware_only)
        item = _with_zone(dtype.item_type, zones, (*path, "value"), aware_only=aware_only)
        return pa.map_(key, item, keys_sorted=dtype.keys_sorted)
    return dtype


def _aware_values(values: Any, column: str | None = None, field: str | None = None) -> list[datetime] | None:
    """The non-gap values if all are aware datetimes, None if not datetimes; raises on a naive/aware mix."""
    present = []
    has_naive = has_aware = False
    for v in values:
        if is_gap(v):
            continue
        if not isinstance(v, datetime):
            return None
        present.append(v)
        if v.tzinfo is None:
            has_naive = True
        else:
            has_aware = True
    if not has_aware:
        return None
    if has_naive:
        if field is None:
            subject = "Values mix" if column is None else f"Column {column!r} mixes"
        else:
            subject = f"Field {field!r} mixes" if column is None else f"Column {column!r} field {field!r} mixes"
        raise ValueError(f"{subject} naive and aware datetimes; make them all naive or all aware.")
    return present


def aware_zone(values: Any, column: str | None = None, field: str | None = None) -> str | None:
    """Return the single zone name of aware datetimes, else None; raise on mixed or unnameable zones."""
    present = _aware_values(values, column, field)
    if present is None:
        return None
    where = "" if column is None else f" in column {column!r}"
    if field is not None:
        where += f" field {field!r}" if column is not None else f" in field {field!r}"
    zones: list[tzinfo] = []
    for v in present:
        if v.tzinfo not in zones:
            zones.append(v.tzinfo)  # type: ignore[arg-type]
    names = sorted({_zone_name(tz, present, where) for tz in zones})
    if len(names) > 1:
        raise ValueError(f"Mixed time zones {names}{where}; convert the values to one zone (astimezone).")
    return names[0]


def arrow_array(values: Any, type: pa.DataType | None = None, column: str | None = None) -> pa.Array:
    """Build an array; aware datetimes, flat, in nested lists or in struct fields, keep their instants and zone."""
    if isinstance(values, (list, tuple)):
        if type is None:
            zone = aware_zone(values, column)
            aware = zone is not None
            if aware:
                type = pa.timestamp("us", tz=zone)
        else:
            aware = _aware_values(values, column) is not None
        if aware:
            utc_values = [None if is_gap(v) else v.astimezone(UTC) for v in values]
            return pa.array(utc_values, type=type)
        first = next((v for v in values if not is_gap(v)), None)
        if isinstance(first, (list, tuple, dict)):
            fields = datetime_fields(values, type)
            if type is not None:
                checked = [_aware_values(group, column, name) for name, group in fields.values()]
                if any(c is not None for c in checked):
                    return pa.array(utc_copy(values), type=type)
            else:
                zones = {p: z for p, (n, g) in fields.items() if (z := aware_zone(g, column, n)) is not None}
                if zones:
                    arr = pa.array(utc_copy(values))
                    return arr.cast(_with_zone(arr.type, zones))
        if has_gap(values):
            values = null_gaps(values)
    return pa.array(values, type=type)


def arrow_table(data: Mapping[str, Any]) -> pa.Table:
    """Build a table, converting list columns through ``arrow_array``; build errors name the column."""
    columns = {}
    for name, col in data.items():
        if not isinstance(col, (list, tuple)):
            columns[name] = col
            continue
        try:
            columns[name] = arrow_array(col, column=name)
        except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError) as error:
            raise ValueError(f"Column {name!r}: {error}") from error
    return pa.table(columns)

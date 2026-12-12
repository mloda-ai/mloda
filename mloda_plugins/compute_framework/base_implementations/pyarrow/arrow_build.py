"""Arrow builders that keep the instants and zone of aware datetimes.

With PYARROW_IGNORE_TIMEZONE=1 plain pyarrow reads the wall time of an aware datetime as UTC.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import Any
from mloda.core.optional_dependency import loaded
from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    TimeValueError,
    unnameable_zone,
    zone_name,
)
from mloda.core.abstract_plugins.components.contract.time_value import (
    TimeUnit,
    _ATTOS,
    _epoch_count,
    _has_sub_microsecond,
    _is_foreign,
    _is_gap,
    _numpy_count,
    _mixed_zones,
    _naive_aware_mix,
    check_time_column,
    normalize_time_value,
    time_leaves,
    zone_info,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_utils import (
    _PLAIN_TYPES,
    is_nat,
)

_FAST_TYPES = _PLAIN_TYPES | {float, datetime, date}
_NO_GAP_TYPES = _FAST_TYPES | {type(None)}

try:
    import pyarrow as pa
    import pyarrow.compute as pc
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]
    pc = None  # type: ignore[assignment, unused-ignore]


def sub_microsecond_error(
    column: str | None, holder: str, stores: str = "microseconds", field: str | None = None
) -> TimeValueError:
    subject = _has_subject(_wall_where(column, () if field is None else (field,)))
    return TimeValueError(
        f"{subject} timestamps with sub-microsecond digits; {holder} stores {stores}, round them to {stores} first."
    )


def _has_subject(where: str) -> str:
    return f"{where} has" if where else "Values have"


def assert_arrow_microsecond_precision(table: pa.Table, holder: str, *, aware_only: bool = False) -> None:
    """Reject ns timestamp columns, also inside nested and wrapped types, holding digits below the microsecond."""
    for column in table.column_names:
        for col in _ns_leaves(table.column(column), aware_only):
            truncated = pc.cast(pc.cast(col, pa.timestamp("us", col.type.tz), safe=False), col.type)
            if pc.any(pc.not_equal(truncated, col)).as_py():
                raise sub_microsecond_error(column, holder)


def _ns_leaves(col: Any, aware_only: bool) -> Iterator[Any]:
    """The timestamp[ns] arrays at the leaves of a column; with ``aware_only`` only the zoned ones."""
    dtype = col.type
    if pa.types.is_timestamp(dtype):
        if dtype.unit == "ns" and (dtype.tz or not aware_only):
            yield col
    elif pa.types.is_map(dtype):
        entries = pa.struct([dtype.key_field, dtype.item_field])
        yield from _ns_leaves(pc.list_flatten(col.cast(pa.list_(entries))), aware_only)
    elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        yield from _ns_leaves(pc.list_flatten(col), aware_only)
    elif pa.types.is_struct(dtype):
        for index in range(dtype.num_fields):
            yield from _ns_leaves(pc.struct_field(col, [index]), aware_only)
    elif _is_wrapped(dtype):
        yield from _ns_leaves(_peel_wrapped(col), aware_only)


def _is_wrapped(dtype: pa.DataType) -> bool:
    """Whether the type is a dictionary, extension or run-end-encoded wrapper."""
    return (
        pa.types.is_dictionary(dtype) or isinstance(dtype, pa.BaseExtensionType) or pa.types.is_run_end_encoded(dtype)
    )


def _unwrap_arrow_type(arrow_type: pa.DataType) -> pa.DataType:
    """Unwrap dictionary, extension, and run-end-encoded wrappers to the underlying Arrow type."""
    while _is_wrapped(arrow_type):
        if isinstance(arrow_type, pa.BaseExtensionType):
            arrow_type = arrow_type.storage_type
        else:
            arrow_type = arrow_type.value_type
    return arrow_type


def _peel_wrapped(col: pa.ChunkedArray) -> pa.ChunkedArray:
    """Peel each chunk to its plain values, reading the physical runs of run-end-encoded chunks."""
    peeled = []
    for chunk in col.chunks:
        while True:
            if isinstance(chunk, pa.ExtensionArray):
                chunk = chunk.storage
            elif pa.types.is_run_end_encoded(chunk.type):
                chunk = chunk.values.slice(chunk.find_physical_offset(), chunk.find_physical_length())
            elif pa.types.is_dictionary(chunk.type):
                chunk = chunk.dictionary_decode()
            else:
                break
        peeled.append(chunk)
    return pa.chunked_array(peeled, type=_unwrap_arrow_type(col.type))


def is_object_container(values: Any) -> bool:
    dtype = getattr(values, "dtype", None)
    return dtype is not None and str(dtype) == "object"


def nested_cells(values: Any) -> Any:
    """An object container holding list, tuple or dict cells, or a 1-D object ndarray, as a list; else unchanged."""
    if _is_foreign(values, "numpy", "ndarray") and values.ndim == 1 and is_object_container(values):
        return list(values)
    if is_object_container(values):
        first = next((v for v in values if not _is_gap(v)), None)
        if isinstance(first, (list, tuple, dict)):
            return list(values)
    return values


def _zone_name(tz: tzinfo, values: list[datetime], where: str) -> str:
    name = zone_name(tz, where)
    resolved = zone_info(name)
    if any(v.astimezone(resolved).utcoffset() != v.utcoffset() for v in values if v.tzinfo == tz):
        raise unnameable_zone(tz, where, name)
    return name


def is_gap(v: Any) -> bool:
    """True for None, pd.NaT, NumPy NaT and pd.NA."""
    return v is None or (type(v) not in _FAST_TYPES and (is_nat(v) or _is_foreign(v, "pandas", "NAType")))


def has_gap(values: Collection[Any]) -> bool:
    """True if a non-None gap sits at any list or tuple depth or in a dict value."""
    if isinstance(values, dict):
        values = values.values()
    if _NO_GAP_TYPES.issuperset(map(type, values)):
        return False  # plain cells and None only: is_gap is False for each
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
    if dtype is None:
        groups = {
            p: g for p, g in time_leaves(values).items() if all(isinstance(v, datetime) or _is_datetime64(v) for v in g)
        }
    else:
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


def _map_leaves(
    dtype: pa.DataType, leaf: Callable[[pa.DataType, tuple[str, ...]], pa.DataType], path: tuple[str, ...] = ()
) -> pa.DataType:
    """Rebuild ``dtype`` with every timestamp leaf replaced by ``leaf(type, path)``."""
    if pa.types.is_timestamp(dtype):
        return leaf(dtype, path)
    if pa.types.is_list(dtype):
        return pa.list_(_map_leaves(dtype.value_type, leaf, path))
    if pa.types.is_large_list(dtype):
        return pa.large_list(_map_leaves(dtype.value_type, leaf, path))
    if pa.types.is_struct(dtype):
        return pa.struct([pa.field(f.name, _map_leaves(f.type, leaf, (*path, f.name))) for f in dtype])
    if pa.types.is_map(dtype):
        key = _map_leaves(dtype.key_type, leaf, (*path, "key"))
        item = _map_leaves(dtype.item_type, leaf, (*path, "value"))
        return pa.map_(key, item, keys_sorted=dtype.keys_sorted)
    return dtype


def _with_zone(
    dtype: pa.DataType, zones: dict[tuple[str, ...], str], path: tuple[str, ...] = (), *, aware_only: bool = False
) -> pa.DataType:
    """Stamp ``zones`` on timestamp leaves; with ``aware_only`` naive leaves stay naive."""

    def leaf(stamp: pa.DataType, at: tuple[str, ...]) -> pa.DataType:
        return pa.timestamp(stamp.unit, tz=zones[at]) if at in zones and (stamp.tz or not aware_only) else stamp

    return _map_leaves(dtype, leaf, path)


def _with_unit(dtype: pa.DataType, nanosecond_paths: set[tuple[str, ...]]) -> pa.DataType:
    """Give the timestamp leaves at ``nanosecond_paths`` the ns unit, keeping their zone."""

    def leaf(stamp: pa.DataType, at: tuple[str, ...]) -> pa.DataType:
        return pa.timestamp("ns", tz=stamp.tz) if at in nanosecond_paths else stamp

    return _map_leaves(dtype, leaf)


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
        raise _naive_aware_mix(column, field)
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
        raise _mixed_zones(names, column, field)
    return names[0]


_UNIT_NAMES = {"s": "seconds", "ms": "milliseconds", "us": "microseconds"}
_COARSE_NUMPY_UNITS = ("D", "M", "Y", "W")


def _is_datetime64(value: Any) -> bool:
    return _is_foreign(value, "numpy", "datetime64")


def only_datetimes(values: Any) -> bool:
    """True when every non-gap cell is a datetime, pd.Timestamp or np.datetime64."""
    return all(is_gap(v) or isinstance(v, datetime) or _is_datetime64(v) for v in values)


def _wall_where(column: str | None, path: tuple[str, ...]) -> str:
    field = ".".join(path)
    if column is None:
        return f"Field {field!r}" if path else ""
    return f"Column {column!r} field {field!r}" if path else f"Column {column!r}"


_GAP_TYPE_NAMES = frozenset({"NaTType", "NAType"})
_PLAIN_CELL_TYPES = frozenset({int, str, bool, bytes})
_NON_TIME_CELL_TYPES = _PLAIN_CELL_TYPES | {float, type(None)}
_CONTAINER_TYPES = frozenset({list, tuple, dict})


def _plain_column(values: Iterable[Any]) -> bool:
    """True when every cell is exactly a plain scalar or None, so no time cell can hide in it."""
    return _NON_TIME_CELL_TYPES.issuperset(map(type, values))


def _cell_kind(t: type) -> str:
    """The time kind of a cell type: date-time, duration, time-of-day or other."""
    if timedelta in t.__mro__ or any(c.__name__ == "timedelta64" for c in t.__mro__):
        return "duration"
    if date in t.__mro__ or t.__name__ == "datetime64":
        return "date-time"
    return "time-of-day" if time in t.__mro__ else "other"


def _is_seq_type(t: type) -> bool:
    return (
        list in t.__mro__ or tuple in t.__mro__ or (t.__module__.split(".")[0] == "numpy" and t.__name__ == "ndarray")
    )


def _is_seq(v: Any) -> bool:
    return _is_seq_type(type(v))


def _scan_time_kinds(seq: Any, path: tuple[str, ...], kinds: dict[tuple[str, ...], set[str]]) -> None:
    types = {t for t in set(map(type, seq)) if t is not type(None) and t.__name__ not in _GAP_TYPE_NAMES}
    seen = kinds.setdefault(path, set())
    if types <= _PLAIN_CELL_TYPES:
        if types:
            seen.add("other")
        return
    if all(_cell_kind(t) != "other" for t in types):
        seen.update(_cell_kind(t) for t in types)
        return
    deep = any(
        bool(_CONTAINER_TYPES.intersection(t.__mro__)) or _cell_kind(t) != "other" or _is_seq_type(t) for t in types
    )
    if not deep:
        if "other" not in seen and any(not _is_gap(v) for v in seq):
            seen.add("other")
        return
    nested: list[Any] = []
    keyed: dict[str, list[Any]] = {}
    for v in seq:
        if _is_seq(v):
            nested.extend(v)
        elif isinstance(v, dict):
            for key, item in v.items():
                keyed.setdefault(str(key), []).append(item)
        elif not _is_gap(v):
            seen.add(_cell_kind(type(v)))
    if nested:
        _scan_time_kinds(nested, path, kinds)
    for key, items in keyed.items():
        _scan_time_kinds(items, (*path, key), kinds)


_MIX_ERROR = "Time cells cannot be mixed with other cell types."


def reject_time_cell_mix(values: Any, column: str | None = None) -> None:
    """Raise TimeValueError when a leaf path holds more than one cell kind (date-time, duration, time-of-day or other)."""
    kinds: dict[tuple[str, ...], set[str]] = {}
    _scan_time_kinds(values, (), kinds)
    for at, found in kinds.items():
        if len(found) > 1:
            where = _wall_where(column, at)
            raise TimeValueError(f"{where}: time cells cannot be mixed with other cell types." if where else _MIX_ERROR)


def _wall_copy(values: Any, paths: set[tuple[str, ...]], column: str | None, path: tuple[str, ...] = ()) -> Any:
    if isinstance(values, (list, tuple)):
        items = [_wall_copy(v, paths, column, path) for v in values]
        return tuple(items) if isinstance(values, tuple) else items
    if isinstance(values, dict):
        return {k: _wall_copy(v, paths, column, (*path, str(k))) for k, v in values.items()}
    if path in paths and _is_datetime64(values) and not is_gap(values):
        return normalize_time_value(values, _wall_where(column, path))
    return values


def _wall_cells(values: Any, column: str | None) -> Any:
    """Copy of nested cells with np.datetime64 leaves at coarse or mixed paths as naive datetimes."""
    paths = set()
    for path, group in time_leaves(values).items():
        stamps = [v for v in group if _is_datetime64(v)]
        if stamps and (len(stamps) < len(group) or any(_numpy_count(v, "")[1] in _COARSE_NUMPY_UNITS for v in stamps)):
            paths.add(path)
    return _wall_copy(values, paths, column) if paths else values


def _fraction_attos(value: Any) -> int:
    """The sub-second part of a datetime, pd.Timestamp or np.datetime64 cell in attoseconds."""
    if _is_datetime64(value):
        count, unit = _numpy_count(value, "")
        return count * _ATTOS[unit] % 10**18 if unit in _ATTOS else 0
    return int(value.microsecond * 10**12 + getattr(value, "nanosecond", 0) * 10**9)


def _is_list_like(dtype: Any) -> bool:
    return bool(pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype))


def _is_time_type(dtype: Any) -> bool:
    return bool(pa.types.is_timestamp(dtype) or pa.types.is_date32(dtype) or pa.types.is_date64(dtype))


def _map_entries(cell: Any) -> Iterator[tuple[Any, Any]]:
    if isinstance(cell, dict):
        yield from cell.items()
    elif isinstance(cell, (list, tuple)):
        for entry in cell:
            if isinstance(entry, dict) and "key" in entry and "value" in entry:
                yield entry["key"], entry["value"]
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                yield entry[0], entry[1]


def _can_drop_digits(dtype: Any) -> bool:
    """True if the type tree has a date leaf or a timestamp leaf whose unit is not ns."""
    if pa.types.is_timestamp(dtype):
        return bool(dtype.unit != "ns")
    if pa.types.is_date32(dtype) or pa.types.is_date64(dtype):
        return True
    if _is_list_like(dtype):
        return _can_drop_digits(dtype.value_type)
    if pa.types.is_struct(dtype):
        return any(_can_drop_digits(f.type) for f in dtype)
    if pa.types.is_map(dtype):
        return _can_drop_digits(dtype.key_type) or _can_drop_digits(dtype.item_type)
    return False


def _typed_leaves(values: Any, dtype: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any, Any]]:
    """Yield (path, type, value) of each non-gap date or non-ns timestamp leaf; mismatched cells are skipped."""
    if not _can_drop_digits(dtype):
        return
    if _is_time_type(dtype):
        for v in values:
            if not _is_gap(v):
                yield path, dtype, v
    elif _is_list_like(dtype):
        for cell in values:
            if isinstance(cell, (list, tuple)) or _is_foreign(cell, "numpy", "ndarray"):
                yield from _typed_leaves(cell, dtype.value_type, path)
    elif pa.types.is_struct(dtype):
        for cell in values:
            if isinstance(cell, dict):
                for key, item in cell.items():
                    if (child := _child_type(dtype, key)) is not None:
                        yield from _typed_leaves([item], child, (*path, key))
            elif isinstance(cell, tuple):
                for field, item in zip(dtype, cell):
                    yield from _typed_leaves([item], field.type, (*path, field.name))
    elif pa.types.is_map(dtype):
        for cell in values:
            for key, item in _map_entries(cell):
                yield from _typed_leaves([key], dtype.key_type, (*path, "key"))
                yield from _typed_leaves([item], dtype.item_type, (*path, "value"))


def _check_explicit_type(values: Any, type: pa.DataType, column: str | None) -> None:
    """Reject datetime cells whose digits the explicit timestamp unit or date type would drop, per nested leaf."""
    if not _can_drop_digits(type):
        return
    for path, leaf, v in _typed_leaves(values, type):
        if not (isinstance(v, datetime) or _is_datetime64(v)):
            continue
        subject = _has_subject(_wall_where(column, path))
        if not pa.types.is_timestamp(leaf):
            raise TimeValueError(f"{subject} datetimes; the requested {leaf} type stores dates, convert them to dates.")
        if _fraction_attos(v) % _ATTOS[leaf.unit]:
            if leaf.unit == "us":
                raise sub_microsecond_error(
                    column, f"the requested {leaf} type", _UNIT_NAMES[leaf.unit], ".".join(path) or None
                )
            name = _UNIT_NAMES[leaf.unit]
            raise TimeValueError(
                f"{subject} timestamps with digits finer than {name}; the requested {leaf} type stores {name}, "
                f"round them to {name} first."
            )


def _check_nanosecond_range(values: Any, where: str) -> None:
    for v in values:
        plain = isinstance(v, datetime) and not _is_foreign(v, "pandas", "Timestamp")
        if plain or (_is_datetime64(v) and _numpy_count(v, "")[1] != "ns"):
            _epoch_count(v, True, where)


def _needs_epoch_build(values: Any) -> bool:
    """True for datetime64 cells pa.array cannot build: a coarse unit, or a mix with other cells."""
    cells = [v for v in values if v is not None]
    stamps = [v for v in cells if _is_datetime64(v)]
    if not stamps or not only_datetimes(cells):
        return False
    return len(stamps) < len(cells) or any(_numpy_count(v, "")[1] in _COARSE_NUMPY_UNITS for v in stamps)


def _gaps_to_none(values: Any) -> list[Any]:
    """Copy as a list with every gap the core recognises (None, NaT, pd.NA, NaN) as None."""
    return [None if type(v) is not datetime and _is_gap(v) else v for v in values]


def reject_wide_decimal(dtype: Any, name: str, holder: str) -> None:
    """Raise when an Arrow type holds decimals wider than the 38 digits ``holder`` stores."""
    if pa.types.is_decimal256(dtype):
        raise ValueError(f"Column {name!r}: {holder} holds decimals of at most 38 digits, not decimal256.")
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        reject_wide_decimal(dtype.value_type, name, holder)
    elif pa.types.is_struct(dtype):
        for i in range(dtype.num_fields):
            reject_wide_decimal(dtype.field(i).type, name, holder)


def _build_errors() -> tuple[type[Exception], ...]:
    return (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, OverflowError, TypeError)


def arrow_array(values: Any, type: pa.DataType | None = None, column: str | None = None) -> pa.Array:
    """Build an array; aware datetimes, flat, in nested lists or in struct fields, keep their instants and zone.

    With ``column``, build errors are ValueErrors naming it.
    """
    values = nested_cells(values) if type is None else values
    timed = type is None and (isinstance(values, (list, tuple)) or is_object_container(values))
    try:
        if timed and _plain_column(values):
            return pa.array(values)
        unit = check_time_column(values, column) if timed else None
        if timed:
            reject_time_cell_mix(values, column)
        return _build_array(values, type, column, unit)
    except _build_errors() as error:
        if column is None:
            raise
        raise ValueError(f"Column {column!r}: {error}") from error


def _build_array(values: Any, type: pa.DataType | None, column: str | None, unit: TimeUnit | None) -> pa.Array:
    if unit is not None:
        values = _gaps_to_none(values)
    if type is not None and (isinstance(values, (list, tuple)) or is_object_container(values)):
        _check_explicit_type(values, type, column)
    if isinstance(values, (list, tuple)):
        if type is None and unit is not None and _needs_epoch_build(values):
            nanoseconds = unit is TimeUnit.NANOSECOND
            counts = [_epoch_count(v, nanoseconds, _wall_where(column, ())) for v in values]
            return pa.array(counts, pa.int64()).cast(pa.timestamp("ns" if nanoseconds else "us"))
        if type is None and unit is TimeUnit.NANOSECOND:
            _check_nanosecond_range(values, _wall_where(column, ()))
        if type is None:
            zone = aware_zone(values, column)
            aware = zone is not None
            if aware or unit is TimeUnit.NANOSECOND:
                type = pa.timestamp("ns" if unit is TimeUnit.NANOSECOND else "us", tz=zone)
        else:
            aware = _aware_values(values, column) is not None
        if aware:
            utc_values = [None if is_gap(v) else v.astimezone(UTC) for v in values]
            return pa.array(utc_values, type=type)
        first = next((v for v in values if not is_gap(v)), None)
        if isinstance(first, (list, tuple, dict)):
            if type is None:
                values = _wall_cells(values, column)
            fields = datetime_fields(values, type)
            if type is not None:
                checked = [_aware_values(group, column, name) for name, group in fields.values()]
                if any(c is not None for c in checked):
                    return pa.array(utc_copy(values), type=type)
            else:
                zones = {p: z for p, (n, g) in fields.items() if (z := aware_zone(g, column, n)) is not None}
                ns_paths = {p for p, (_, g) in fields.items() if any(_has_sub_microsecond(v) for v in g)}
                if zones or ns_paths:
                    utc_values = utc_copy(values)
                    if ns_paths:
                        for path in ns_paths:
                            _check_nanosecond_range(fields[path][1], _wall_where(column, path))
                        zoned = _with_zone(pa.infer_type(utc_values), zones)
                        return pa.array(utc_values, type=_with_unit(zoned, ns_paths))
                    arr = pa.array(utc_values)
                    return arr.cast(_with_zone(arr.type, zones))
        if any(_cell_kind(t) == "duration" for t in {v.__class__ for v in values}):
            values = _gaps_to_none(values)
        if has_gap(values):
            values = null_gaps(values)
    return pa.array(values, type=type)


def _holds_nested_zone(dtype: Any) -> bool:
    """True if a list, struct or map ``dtype`` holds a zoned timestamp below its top level."""
    if _is_list_like(dtype):
        return _holds_zone(dtype.value_type)
    if pa.types.is_struct(dtype):
        return any(_holds_zone(f.type) for f in dtype)
    if pa.types.is_map(dtype):
        return _holds_zone(dtype.key_type) or _holds_zone(dtype.item_type)
    return False


def _holds_zone(dtype: Any) -> bool:
    if pa.types.is_dictionary(dtype):
        return _holds_zone(dtype.value_type)
    return bool(pa.types.is_timestamp(dtype) and dtype.tz) or _holds_nested_zone(dtype)


def _holds(dtype: Any, leaf: Callable[[Any], bool]) -> bool:
    """Whether ``dtype`` or a list, struct, map or dictionary child at any depth satisfies ``leaf``."""
    if leaf(dtype):
        return True
    if pa.types.is_struct(dtype):
        return any(_holds(f.type, leaf) for f in dtype)
    if pa.types.is_map(dtype):
        return _holds(dtype.key_type, leaf) or _holds(dtype.item_type, leaf)
    if pa.types.is_dictionary(dtype) or _is_list_like(dtype) or _is_list_view(dtype):
        return _holds(dtype.value_type, leaf)
    return False


def _is_list_view(dtype: Any) -> bool:
    return bool(pa.types.is_list_view(dtype) or pa.types.is_large_list_view(dtype))


def _is_uint64(dtype: Any) -> bool:
    return bool(dtype == pa.uint64())


def _index_column_names(table: pa.Table) -> set[str]:
    metadata = table.schema.metadata or {}
    if b"pandas" not in metadata:
        return set()
    return {c for c in json.loads(metadata[b"pandas"]).get("index_columns", []) if isinstance(c, str)}


def arrow_to_pandas(
    table: pa.Table,
    types_mapper: Callable[[pa.DataType], Any] | None = None,
    integer_object_nulls: bool = False,
) -> Any:
    """Read to pandas: ints exact (nullable ``IntN``, nested as Python ints), nested zones and uint64 Arrow-backed."""
    pandas: Any = loaded("pandas")
    for index, field in enumerate(table.schema):
        if pa.types.is_dictionary(field.type) and _holds_zone(field.type.value_type):
            table = table.set_column(index, field.name, table.column(index).cast(field.type.value_type))

    def mapper(dtype: pa.DataType) -> Any:
        nested = pa.types.is_struct(dtype) or pa.types.is_map(dtype) or _is_list_like(dtype) or _is_list_view(dtype)
        if _holds_nested_zone(dtype) or (nested and _holds(dtype, _is_uint64)):
            return pandas.ArrowDtype(dtype)
        return None if types_mapper is None else types_mapper(dtype)

    def int_mapper(dtype: pa.DataType) -> Any:
        if not pa.types.is_integer(dtype):
            return None
        prefix = "U" if pa.types.is_unsigned_integer(dtype) else ""
        return getattr(pandas, f"{prefix}Int{dtype.bit_width}Dtype")()

    frame = table.to_pandas(types_mapper=mapper, integer_object_nulls=integer_object_nulls)
    if integer_object_nulls:
        return frame
    index_names = _index_column_names(table)
    position = 0
    for i, field in enumerate(table.schema):
        if field.name in index_names:
            continue
        frame_position = position
        position += 1
        is_ree = pa.types.is_run_end_encoded(field.type)
        arrow_type = field.type.value_type if is_ree else field.type
        if pandas.api.types.is_extension_array_dtype(frame.dtypes.iloc[frame_position]):
            continue
        column = table.column(i)
        if pa.types.is_integer(arrow_type):
            if is_ree:
                column = pc.run_end_decode(column)
            if column.null_count == 0:
                continue
            one_mapper, exact = int_mapper, False
        elif _holds(arrow_type, pa.types.is_integer):
            if is_ree:
                column = pc.run_end_decode(column)
            one_mapper, exact = mapper, True
        else:
            continue
        one = pa.Table.from_arrays([column], names=[field.name])
        frame.isetitem(
            frame_position, one.to_pandas(types_mapper=one_mapper, integer_object_nulls=exact).iloc[:, 0].array
        )
    return frame


def arrow_table(data: Mapping[str, Any]) -> pa.Table:
    """Build a table, converting list columns through ``arrow_array``; build and ragged errors name the column."""
    columns = {}
    for name, col in data.items():
        try:
            col = nested_cells(col)
            timed = is_object_container(col) and not _plain_column(col)
            unit = check_time_column(col, name) if timed else None
            if timed:
                reject_time_cell_mix(col, name)
            if isinstance(col, (list, tuple)):
                columns[name] = arrow_array(col, column=name)
            elif unit is not None:
                columns[name] = _build_array(col, None, name, unit)
            else:
                columns[name] = pa.table({name: col}).column(0)
        except _build_errors() as error:
            raise ValueError(f"Column {name!r}: {error}") from error
    lengths = {name: len(col) for name, col in columns.items()}
    if lengths:
        first, first_length = next(iter(lengths.items()))
        ragged = [f"{name!r} has length {n}" for name, n in lengths.items() if n != first_length]
        if ragged:
            raise ValueError(
                f"Columns differ in length: {first!r} has length {first_length}, " + ", ".join(ragged) + "."
            )
    return pa.table(columns)

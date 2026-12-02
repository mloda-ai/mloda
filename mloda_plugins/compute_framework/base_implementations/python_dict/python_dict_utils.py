"""Shared helpers for the PythonDict framework's columnar ``dict[str, list[Any]]`` data."""

import numbers
from datetime import datetime, UTC
from decimal import Decimal
from typing import Any

_PLAIN_TYPES = frozenset({str, int, bool, bytes})
_NAT_TYPES = frozenset({("pandas", "NaTType"), ("numpy", "datetime64"), ("numpy", "timedelta64")})


def instant_key(value: Any) -> Any:
    """An aware datetime as its UTC instant; NaT and anything else unchanged."""
    if isinstance(value, datetime) and not is_nat(value) and value.utcoffset() is not None:
        return value.astimezone(UTC)
    return value


def is_nat(v: Any) -> bool:
    """True for pd.NaT and NumPy datetime64/timedelta64 NaT."""
    t = type(v)
    return (t.__module__.split(".")[0], t.__name__) in _NAT_TYPES and bool(v != v)


def is_missing(v: Any) -> bool:
    """Type-based check that never calls a user-defined comparison."""
    t = type(v)
    if v is None:
        return True
    if t in _PLAIN_TYPES:
        return False
    if t is float:
        return bool(v != v)
    module = t.__module__.split(".")[0]
    if module == "pandas" and t.__name__ == "NAType":
        return True
    if is_nat(v):
        return True
    if isinstance(v, Decimal):
        return v.is_nan()
    return module in ("builtins", "numpy") and isinstance(v, numbers.Complex) and bool(v != v)


def row_count(data: dict[str, list[Any]]) -> int:
    """Number of rows in a columnar dict: length of the first column, 0 for the empty dict."""
    for column in data.values():
        return len(column)
    return 0


def rows_to_columnar(rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Pivot row-wise ``list[dict]`` to columnar. Keys must be homogeneous across rows."""
    if not rows:
        return {}

    for i, item in enumerate(rows):
        if not isinstance(item, dict):
            raise ValueError(f"Expected list of dictionaries, but item at index {i} is {type(item)}")

    first_keys = list(rows[0].keys())
    first_keys_set = set(first_keys)
    for i, item in enumerate(rows):
        if set(item.keys()) != first_keys_set:
            raise ValueError(f"Inconsistent row keys at index {i}: expected {first_keys_set}, got {set(item.keys())}.")

    return {key: [row[key] for row in rows] for key in first_keys}


def is_columnar(data: Any) -> bool:
    """True iff data is a dict whose values are all lists of one shared length."""
    if not isinstance(data, dict):
        return False
    if not all(isinstance(column, list) for column in data.values()):
        return False
    return len({len(column) for column in data.values()}) <= 1


def validate_columnar_dict(data: dict[str, Any]) -> None:
    """Raise ValueError unless every value is a list and all value-lists share one length."""
    for key, column in data.items():
        if not isinstance(column, list):
            raise ValueError(f"Expected list column values, but column {key!r} is {type(column)}")
    lengths = {len(column) for column in data.values()}
    if len(lengths) > 1:
        raise ValueError(f"Inconsistent column lengths: {sorted(lengths)}.")


def columnar_to_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Pivot a columnar dict to row-wise ``list[dict]``. Anything else raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError(f"Expected columnar dict (row-wise lists are no longer accepted), got {type(data)}")

    validate_columnar_dict(data)

    return [{key: data[key][i] for key in data} for i in range(row_count(data))]


def result_rows(result: Any) -> list[dict[str, Any]]:
    """Unwrap PythonDict ``run_all`` output to rows; an ``is_columnar`` dict is always a partition, never a row."""
    if result is None:
        return []

    if isinstance(result, dict):
        if is_columnar(result):
            return columnar_to_rows(result)
        raise ValueError(f"Ambiguous top-level dict is not columnar: {result!r}")

    if not isinstance(result, list):
        raise ValueError(
            f"result_rows only unwraps PythonDict-framework output (columnar dicts and row dicts), got {type(result)};"
            " convert other compute frameworks' results (e.g. DataFrame or Table objects) to rows first"
        )

    rows: list[dict[str, Any]] = []
    for i, element in enumerate(result):
        if element is None:
            continue
        if is_columnar(element):
            rows.extend(columnar_to_rows(element))
        elif isinstance(element, dict):
            rows.append(dict(element))
        elif isinstance(element, list):
            for j, item in enumerate(element):
                if not isinstance(item, dict):
                    raise ValueError(f"Nested row list at index {i} contains non-dict at index {j}: {type(item)}")
            rows.extend(dict(item) for item in element)
        else:
            raise ValueError(
                f"Unsupported result element at index {i}: {type(element)}; result_rows only unwraps"
                " PythonDict-framework output (columnar dicts and row dicts), convert other compute frameworks'"
                " results (e.g. DataFrame or Table objects) to rows first"
            )
    return rows


def homogenize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return new row dicts carrying the union of keys in first-occurrence order, missing keys as ``None``."""
    keys: list[str] = []
    for i, item in enumerate(rows):
        if not isinstance(item, dict):
            raise ValueError(f"Expected list of dictionaries, but item at index {i} is {type(item)}")
        for key in item:
            if key not in keys:
                keys.append(key)

    return [{key: row.get(key) for key in keys} for row in rows]

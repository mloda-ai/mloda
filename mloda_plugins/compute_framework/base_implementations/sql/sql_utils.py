"""SQL quoting utilities shared by all SQL-based compute frameworks.

SQL injection prevention follows two layers:

- Identifiers (column names, table names, aliases) go through ``quote_ident``
  which applies SQL-standard double-quote escaping.
- Literal values should use PEP 249 (DB-API 2.0) parameterized queries
  whenever the backend supports them. ``quote_value`` and ``inline_params``
  exist as a fallback for backends whose API lacks PEP 249 parameter binding.
  They accept primitive scalars (None, bool, int, float, str, Decimal) and
  datetime and date; unsupported types raise.
"""

import math
import string
from collections.abc import Callable, Iterable
from datetime import date
from decimal import Decimal
from typing import Any

from mloda.core.abstract_plugins.components.merge.base_merge_engine import (
    pick_helper_column_name as pick_helper_column_name,
)

_ASCII_FOLD = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def null_or_nan_condition(quoted_column: str, nan_condition: str | None) -> str:
    """Return a SQL condition true when the column is NULL, plus ``nan_condition`` when given."""
    cond = f"{quoted_column} IS NULL"
    if nan_condition is not None:
        return f"({cond} OR {nan_condition})"
    return cond


def quote_ident(name: str) -> str:
    """Quote a SQL identifier with double-quote escaping (SQL standard)."""
    return f'"{name.replace(chr(34), chr(34) + chr(34))}"'


def quote_value(value: Any, *, column: str | None = None) -> str:
    """Quote a SQL literal value, naming ``column`` in errors. Fallback for backends without PEP 249 parameters."""
    where = "" if column is None else f"Column {column!r}: "
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"{where}Cannot convert non-finite float to SQL: {value!r}")
        return str(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{where}Cannot convert non-finite Decimal to SQL: {value!r}")
        return format(value, "f")
    if isinstance(value, date):
        # ISO 8601 literal, auto-cast against a temporal column; isoformat() emits no quotes to escape.
        return f"'{value.isoformat()}'"
    if isinstance(value, str):
        escaped = value.replace("'", "''")
        return f"'{escaped}'"
    raise TypeError(f"{where}Unsupported type for SQL literal: {type(value).__name__}")


def fold_identifier(name: str) -> str:
    """Lowercase ASCII letters only, matching how DuckDB and SQLite compare identifiers."""
    return name.translate(_ASCII_FOLD)


def ensure_distinct_identifiers(
    columns: Iterable[str], operation: str, fold: Callable[[str], str] = fold_identifier
) -> None:
    """Raise ``ValueError`` on the first pair of columns equal under ``fold``."""
    seen: dict[str, str] = {}
    for column in columns:
        folded = fold(column)
        if folded in seen:
            raise ValueError(
                f"{operation}: columns {seen[folded]!r} and {column!r} resolve to the same column; rename one side"
            )
        seen[folded] = column


def pick_rename_prefix(
    stem: str, names: Iterable[str], reserved: Iterable[str], fold: Callable[[str], str] = fold_identifier
) -> str:
    """Return the lowest ``{stem}{n}_`` prefix whose prefixed names avoid every reserved name under ``fold``."""
    names = list(names)
    reserved_folded = {fold(r) for r in reserved}
    n = 0
    while any(fold(f"{stem}{n}_{name}") in reserved_folded for name in names):
        n += 1
    return f"{stem}{n}_"


class MissingRelationColumnError(ValueError):
    """A named column is not a column of the relation."""


def require_exact_columns(
    columns: Iterable[str], names: Iterable[str], pseudo_columns: frozenset[str] = frozenset()
) -> None:
    """Raise ``ValueError`` for the first name that is not an exact column and not a pseudo-column."""
    existing = set(columns)
    for name in names:
        if name not in existing and fold_identifier(name) not in pseudo_columns:
            raise MissingRelationColumnError(
                f"Column {name!r} is not a column of the relation; column names are case-sensitive"
            )


def inline_params(condition: str, params: tuple[Any, ...]) -> str:
    """Replace ``?`` placeholders with ``quote_value`` output.

    Fallback for backends whose API lacks PEP 249 parameter binding.
    Backends that support native parameterized queries should use those instead.
    """
    parts = condition.split("?")
    if len(parts) != len(params) + 1:
        raise ValueError(f"Placeholder count ({len(parts) - 1}) != param count ({len(params)})")
    result = parts[0]
    for part, p in zip(parts[1:], params):
        result += quote_value(p) + part
    return result


def ensure_append_lengths(columns: dict[str, list[Any]], rows: int) -> None:
    """Raise if a column to append does not hold exactly ``rows`` values; the positional join would drop rows."""
    for name, values in columns.items():
        if len(values) != rows:
            raise ValueError(f"Column {name!r} has length {len(values)}, but the relation has {rows} rows.")

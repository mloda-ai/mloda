"""Column-semantics introspector for polars frames.

Works for both ``pl.DataFrame`` and ``pl.LazyFrame`` via ``collect_schema``.
"""

from datetime import UTC, datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit


def column_semantics(df: Any, column: str) -> ColumnSemantics | None:
    """Return the observed semantics of ``column`` in a polars DataFrame or LazyFrame; None for a Null column."""
    import polars as pl

    dtype = df.collect_schema().get(column)

    if dtype is None:
        return None
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit(dtype.time_unit))
        return ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit(dtype.time_unit), zone=dtype.time_zone)
    if isinstance(dtype, pl.Date):
        return ColumnSemantics(ColumnKind.DATE)
    if isinstance(dtype, pl.Time):
        return ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.NANOSECOND)
    if isinstance(dtype, pl.Duration):
        return ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit(dtype.time_unit))
    if dtype.is_numeric():
        return ColumnSemantics(ColumnKind.NUMBER, is_integer=bool(dtype.is_integer()))
    if isinstance(dtype, pl.Boolean):
        return ColumnSemantics(ColumnKind.BOOLEAN)
    if isinstance(dtype, (pl.String, pl.Categorical, pl.Enum)):
        return ColumnSemantics(ColumnKind.TEXT)
    if isinstance(dtype, pl.Null):
        return None
    return ColumnSemantics(ColumnKind.OTHER)


def nan_as_null(col: Any, dtype: Any) -> Any:
    """Turn NaN into null on a float column/expr (fill_nan raises on str and Decimal).

    A ``None`` dtype means the column is missing; skip fill_nan so polars raises its own error.
    """
    if dtype is not None and dtype.is_float():
        return col.fill_nan(None)
    return col


def null_or_nan(col: Any, dtype: Any) -> Any:
    """Return a null-or-NaN boolean mask for a column/expr, given its dtype.

    A ``None`` dtype means the column is missing; skip is_nan so polars raises its own error.
    """
    if dtype is not None and dtype.is_float():
        return col.is_null() | col.is_nan()
    return col.is_null()


def utc_bound(bound: Any) -> Any:
    """Return the bound in UTC; a nanosecond pandas timestamp becomes a native ns Series."""
    import polars as pl

    utc = bound.astimezone(UTC)
    if getattr(utc, "nanosecond", 0):
        return pl.Series([utc.value], dtype=pl.Int64).cast(pl.Datetime("ns", "UTC"))
    return utc


def instant_operands(col: Any, dtype: Any, *bounds: Any) -> tuple[Any, ...]:
    """Return the column and bounds, compared in UTC when the column is an aware datetime."""
    import polars as pl

    if not (isinstance(dtype, pl.Datetime) and dtype.time_zone is not None):
        return (col, *bounds)
    utc_bounds = [utc_bound(b) if isinstance(b, datetime) and b.tzinfo else b for b in bounds]
    return (col.dt.convert_time_zone("UTC"), *utc_bounds)


def is_in_values(values: Any, dtype: Any) -> Any:
    """Wrap ``values`` for ``is_in`` against a ``pl.Decimal`` column; values the column cannot
    represent exactly never match. Pass through unchanged for every other dtype.
    """
    import polars as pl

    if isinstance(dtype, pl.Decimal):
        values = list(values)
        cast = pl.Series(values, dtype=dtype, strict=False)
        kept = [v for v, c in zip(values, cast.to_list()) if v is None or c == v]
        return pl.Series(kept, dtype=dtype).implode()
    return values

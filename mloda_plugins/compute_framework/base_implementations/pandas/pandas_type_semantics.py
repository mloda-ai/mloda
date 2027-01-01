"""Column-semantics introspector for pandas DataFrames."""

from typing import TYPE_CHECKING, Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeUnit,
    zone_name_or_none,
)
from mloda.core.abstract_plugins.components.contract.value_inspection import values_semantics

if TYPE_CHECKING:
    import pandas as pd


_OBJECT_KINDS = {
    "string": ColumnSemantics(ColumnKind.TEXT),
    "boolean": ColumnSemantics(ColumnKind.BOOLEAN),
    "integer": ColumnSemantics(ColumnKind.NUMBER, is_integer=True),
    "floating": ColumnSemantics(ColumnKind.NUMBER),
    "mixed-integer-float": ColumnSemantics(ColumnKind.NUMBER),
    "decimal": ColumnSemantics(ColumnKind.NUMBER),
    "date": ColumnSemantics(ColumnKind.DATE),
    "time": ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND),
    "timedelta": ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
}


def _object_column_semantics(series: "pd.Series[Any]") -> ColumnSemantics | None:
    import pandas as pd

    inferred = pd.api.types.infer_dtype(series, skipna=True)
    if inferred == "empty":
        return None
    if inferred in ("date", "time", "datetime", "datetime64"):
        return values_semantics(series.dropna().tolist())
    return _OBJECT_KINDS.get(inferred, ColumnSemantics(ColumnKind.OTHER))


def column_semantics(df: "pd.DataFrame", column: str) -> ColumnSemantics | None:
    """Return the observed semantics of ``column`` in a pandas DataFrame; None when it has nothing to classify."""
    import numpy as np
    import pandas as pd

    from mloda_plugins.compute_framework.base_implementations.sql.sql_type_semantics import column_semantics_from_arrow

    series = df[column]
    dtype = series.dtype

    if isinstance(dtype, pd.ArrowDtype):
        return column_semantics_from_arrow(dtype.pyarrow_dtype)
    if isinstance(dtype, pd.DatetimeTZDtype):
        return ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit(dtype.unit), zone=zone_name_or_none(dtype.tz))
    if pd.api.types.is_datetime64_dtype(dtype):
        return ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit(np.datetime_data(dtype)[0]))
    if pd.api.types.is_timedelta64_dtype(dtype):
        return ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit(np.datetime_data(dtype)[0]))
    if pd.api.types.is_bool_dtype(dtype):
        return ColumnSemantics(ColumnKind.BOOLEAN)
    if pd.api.types.is_numeric_dtype(dtype):
        return ColumnSemantics(ColumnKind.NUMBER, is_integer=bool(pd.api.types.is_integer_dtype(dtype)))
    if isinstance(dtype, pd.StringDtype):
        return ColumnSemantics(ColumnKind.TEXT)
    if pd.api.types.is_object_dtype(dtype):
        return _object_column_semantics(series)
    if isinstance(dtype, pd.CategoricalDtype) and pd.api.types.infer_dtype(dtype.categories) == "string":
        return ColumnSemantics(ColumnKind.TEXT)
    return ColumnSemantics(ColumnKind.OTHER)


def is_untyped(column: Any) -> bool:
    """True for an object Series with no non-null value; False for the frame a duplicated label yields."""
    return column.ndim == 1 and column.dtype == object and bool(column.isna().all())


def null_or_nan_mask(series: "pd.Series[Any]") -> Any:
    """Return a NumPy-bool Series flagging null or NaN rows; isna() misses NaN on
    ArrowDtype and nullable Float columns, so a float column's values are checked for NaN too.
    """
    import numpy as np
    import pandas as pd

    mask = series.isna().to_numpy(dtype=bool)
    if pd.api.types.is_float_dtype(series.dtype):
        values = series.to_numpy(dtype="float64", na_value=np.nan)
        mask = mask | np.isnan(values)
    return pd.Series(mask, index=series.index, dtype=bool)

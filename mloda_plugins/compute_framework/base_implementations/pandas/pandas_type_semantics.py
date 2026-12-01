"""Column-semantics introspector for pandas DataFrames (epic #518, Phase 1)."""

from typing import TYPE_CHECKING, Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    zone_name_or_none,
)

if TYPE_CHECKING:
    import pandas as pd


def column_semantics(df: "pd.DataFrame", column: str) -> ColumnSemantics:
    """Return the observed semantics of ``column`` in a pandas DataFrame."""
    import pandas as pd

    dtype = df[column].dtype

    from mloda_plugins.compute_framework.base_implementations.sql.sql_type_semantics import column_semantics_from_arrow

    if isinstance(dtype, pd.ArrowDtype):
        return column_semantics_from_arrow(dtype.pyarrow_dtype)

    if pd.api.types.is_object_dtype(dtype):
        if len(df) == 0:
            return ColumnSemantics(is_ordered=True, is_temporal=False)
        from datetime import datetime

        if pd.api.types.infer_dtype(df[column], skipna=True) == "date" and not any(
            isinstance(v, datetime) for v in df[column].dropna()
        ):
            return ColumnSemantics(is_ordered=True, is_temporal=True, kind="date")

    is_bool = pd.api.types.is_bool_dtype(dtype)
    is_numeric = bool(pd.api.types.is_numeric_dtype(dtype)) and not is_bool
    is_datetime = bool(pd.api.types.is_datetime64_any_dtype(dtype))
    is_timedelta = bool(pd.api.types.is_timedelta64_dtype(dtype))

    is_temporal = is_datetime
    is_ordered = (is_numeric or is_temporal or is_timedelta) and not is_bool
    tz = zone_name_or_none(dtype.tz) if isinstance(dtype, pd.DatetimeTZDtype) else None

    kind: ColumnKind | None = None
    if is_datetime:
        kind = "timestamp"
    elif is_timedelta:
        kind = "duration"
    elif is_numeric:
        kind = "numeric"

    return ColumnSemantics(
        is_ordered=is_ordered,
        is_temporal=is_temporal,
        is_tz_aware=isinstance(dtype, pd.DatetimeTZDtype),
        tz=tz,
        kind=kind,
        is_integer=bool(pd.api.types.is_integer_dtype(dtype)) and not is_bool,
    )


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

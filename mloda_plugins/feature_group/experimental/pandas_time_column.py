"""Datetime columns built without letting pandas 2 infer nanoseconds from Python objects."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.time_value import epoch_days, instant_micros, wall_micros

try:
    import numpy as np
    import pandas as pd
except ImportError:
    pd = None


def _is_gap(value: Any) -> bool:
    return value is None or value is pd.NaT or (isinstance(value, float) and value != value)


def datetime_series(values: Sequence[Any], index: Any = None) -> pd.Series:
    """Series of dates/datetimes in a non-nanosecond unit; aware values keep the zone of the first one."""
    present = [v for v in values if not _is_gap(v)]
    gaps = np.array([_is_gap(v) for v in values], dtype=bool)
    first = present[0] if present else None
    if first is not None and not isinstance(first, datetime):
        days = np.array([0 if g else epoch_days(v) for v, g in zip(values, gaps)], dtype="int64")
        array = days.astype("M8[D]").astype("M8[s]")
        array[gaps] = np.datetime64("NaT")
        return pd.Series(array, index=index)
    zone = first.tzinfo if first is not None else None
    if zone is None:
        micros = np.array([0 if g else wall_micros(v) for v, g in zip(values, gaps)], dtype="int64")
    else:
        micros = np.array([0 if g else instant_micros(v) for v, g in zip(values, gaps)], dtype="int64")
    array = micros.astype("M8[us]")
    array[gaps] = np.datetime64("NaT")
    result = pd.Series(array, index=index)
    if zone is not None:
        result = result.dt.tz_localize("UTC").dt.tz_convert(zone)
    return result


def to_datetime_series(column: pd.Series) -> pd.Series:
    """Datetime64 columns pass through; object columns of dates/datetimes convert explicitly."""
    if column.dtype == object:
        return datetime_series(column.tolist(), column.index)
    return pd.to_datetime(column)

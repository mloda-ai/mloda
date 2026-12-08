from typing import Any

from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.abstract_plugins.components.mask.null_or_nan import is_null_or_nan, split_null_or_nan
from mloda.core.abstract_plugins.components.utils import require_value_collection
from mloda_plugins.compute_framework.base_implementations.polars import polars_type_semantics
from mloda_plugins.compute_framework.base_implementations.polars.polars_type_semantics import (
    instant_operands,
    is_in_values,
    nan_as_null,
    null_or_nan,
)

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]


def _require_polars() -> Any:
    if pl is None:
        raise ImportError("polars is required for PolarsMaskEngine")
    return pl


class PolarsMaskEngine(BaseMaskEngine):
    column_classifier = polars_type_semantics.column_semantics

    @classmethod
    def supported_data_type(cls) -> type[Any]:
        return _require_polars().DataFrame  # type: ignore[no-any-return]

    @classmethod
    def all_true(cls, data: Any) -> Any:
        return _require_polars().Series([True] * data.height, dtype=_require_polars().Boolean)

    @classmethod
    def combine(cls, mask1: Any, mask2: Any) -> Any:
        return mask1 & mask2

    @classmethod
    def equal(cls, data: Any, column: str, value: Any) -> Any:
        if is_null_or_nan(value):
            return null_or_nan(data[column], data[column].dtype)
        dtype = data[column].dtype
        (value,) = cls._comparable_bounds(data, column, value)
        col, value = instant_operands(data[column], dtype, value)
        return col.eq_missing(value)

    @classmethod
    def greater_equal(cls, data: Any, column: str, value: Any) -> Any:
        dtype = data[column].dtype
        (value,) = cls._comparable_bounds(data, column, value)
        col, value = instant_operands(data[column], dtype, value)
        return (nan_as_null(col, dtype) >= value).fill_null(False)

    @classmethod
    def less_equal(cls, data: Any, column: str, value: Any) -> Any:
        dtype = data[column].dtype
        (value,) = cls._comparable_bounds(data, column, value)
        col, value = instant_operands(data[column], dtype, value)
        return (col <= value).fill_null(False)

    @classmethod
    def less_than(cls, data: Any, column: str, value: Any) -> Any:
        dtype = data[column].dtype
        (value,) = cls._comparable_bounds(data, column, value)
        col, value = instant_operands(data[column], dtype, value)
        return (col < value).fill_null(False)

    @classmethod
    def greater_than(cls, data: Any, column: str, value: Any) -> Any:
        dtype = data[column].dtype
        (value,) = cls._comparable_bounds(data, column, value)
        col, value = instant_operands(data[column], dtype, value)
        return (nan_as_null(col, dtype) > value).fill_null(False)

    @classmethod
    def is_in(cls, data: Any, column: str, values: Any) -> Any:
        require_value_collection(values, "is_in values")
        dtype = data[column].dtype
        present, has_null_or_nan = split_null_or_nan(values)
        present = list(cls._comparable_bounds(data, column, *present))
        mask = data[column].is_in(is_in_values(present, dtype)).fill_null(False)
        if has_null_or_nan:
            mask = mask | null_or_nan(data[column], dtype)
        return mask

from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.time_value import instant_from_micros
from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.abstract_plugins.components.mask.null_or_nan import is_null_or_nan, split_null_or_nan
from mloda.core.abstract_plugins.components.utils import require_value_collection
from mloda_plugins.compute_framework.base_implementations.spark import spark_type_semantics
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_utils import instant_key, is_nat

try:
    from pyspark.sql import DataFrame
    import pyspark.sql.functions as F
    from pyspark.sql.types import TimestampType
except ImportError:
    DataFrame = None
    F = None
    TimestampType = None


def _is_aware(value: Any) -> bool:
    return isinstance(value, datetime) and not is_nat(value) and value.utcoffset() is not None


class SparkMaskEngine(BaseMaskEngine):
    column_classifier = spark_type_semantics.column_semantics

    @classmethod
    def _values(cls, data: Any, column: str, *bounds: Any) -> list[Any]:
        if any(_is_aware(b) for b in bounds) and isinstance(data.schema[column].dataType, TimestampType):
            # The instant is read in Spark, so neither the driver zone nor datetime fold matter.
            rows = data.select(F.unix_micros(F.col(column))).collect()
            return [None if row[0] is None else instant_from_micros(row[0]) for row in rows]
        return [row[column] for row in data.collect()]

    @classmethod
    def supported_data_type(cls) -> type[Any]:
        return DataFrame  # type: ignore[no-any-return]

    @classmethod
    def all_true(cls, data: Any) -> list[Any]:
        return [True] * data.count()

    @classmethod
    def combine(cls, mask1: Any, mask2: Any) -> list[Any]:
        return [a and b for a, b in zip(mask1, mask2)]

    @classmethod
    def equal(cls, data: Any, column: str, value: Any) -> list[Any]:
        (value,) = cls._comparable_bounds(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        if is_null_or_nan(value):
            return [is_null_or_nan(v) for v in values]
        return [v == value for v in values]

    @classmethod
    def greater_equal(cls, data: Any, column: str, value: Any) -> list[Any]:
        (value,) = cls._comparable_bounds(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v >= value for v in values]

    @classmethod
    def less_equal(cls, data: Any, column: str, value: Any) -> list[Any]:
        (value,) = cls._comparable_bounds(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v <= value for v in values]

    @classmethod
    def less_than(cls, data: Any, column: str, value: Any) -> list[Any]:
        (value,) = cls._comparable_bounds(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v < value for v in values]

    @classmethod
    def greater_than(cls, data: Any, column: str, value: Any) -> list[Any]:
        (value,) = cls._comparable_bounds(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v > value for v in values]

    @classmethod
    def is_in(cls, data: Any, column: str, values: Any) -> list[Any]:
        require_value_collection(values, "is_in values")
        allowed = set(values)
        present, has_null_or_nan = split_null_or_nan(allowed)
        present = list(cls._comparable_bounds(data, column, *present))
        present_set = {instant_key(p) for p in present}
        col_values = cls._values(data, column, *present_set)
        if has_null_or_nan:
            return [v in present_set or is_null_or_nan(v) for v in col_values]
        return [v in present_set for v in col_values]

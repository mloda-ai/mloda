from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.time_value import TimeValueError, instant_from_micros
from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.abstract_plugins.components.mask.null_or_nan import is_null_or_nan, split_null_or_nan
from mloda.core.abstract_plugins.components.utils import require_value_collection
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_utils import instant_key, is_nat

try:
    from pyspark.sql import DataFrame
    import pyspark.sql.functions as F
    from pyspark.sql.types import TimestampType
except ImportError:
    DataFrame = None
    F = None
    TimestampType = None

try:
    from pyspark.sql.types import TimestampNTZType
except ImportError:
    TimestampNTZType = None


def _is_aware(value: Any) -> bool:
    return isinstance(value, datetime) and not is_nat(value) and value.utcoffset() is not None


def _check_awareness(data: Any, column: str, *bounds: Any) -> None:
    """Raise TimeValueError when a datetime bound's awareness does not match the column's type."""
    datetimes = [b for b in bounds if isinstance(b, datetime) and not is_nat(b)]
    if not datetimes:
        return
    data_type = data.schema[column].dataType
    if TimestampType is not None and isinstance(data_type, TimestampType):
        column_aware = True
    elif TimestampNTZType is not None and isinstance(data_type, TimestampNTZType):
        column_aware = False
    else:
        return
    for bound in datetimes:
        if _is_aware(bound) != column_aware:
            raise TimeValueError(
                f"Timezone awareness mismatch on column '{column}': bound is "
                f"{'aware' if _is_aware(bound) else 'naive'} but the column is "
                f"{'aware' if column_aware else 'naive'}."
            )


class SparkMaskEngine(BaseMaskEngine):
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
        _check_awareness(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        if is_null_or_nan(value):
            return [is_null_or_nan(v) for v in values]
        return [v == value for v in values]

    @classmethod
    def greater_equal(cls, data: Any, column: str, value: Any) -> list[Any]:
        _check_awareness(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v >= value for v in values]

    @classmethod
    def less_equal(cls, data: Any, column: str, value: Any) -> list[Any]:
        _check_awareness(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v <= value for v in values]

    @classmethod
    def less_than(cls, data: Any, column: str, value: Any) -> list[Any]:
        _check_awareness(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v < value for v in values]

    @classmethod
    def greater_than(cls, data: Any, column: str, value: Any) -> list[Any]:
        _check_awareness(data, column, value)
        values = cls._values(data, column, value)
        value = instant_key(value)
        return [v is not None and v > value for v in values]

    @classmethod
    def is_in(cls, data: Any, column: str, values: Any) -> list[Any]:
        require_value_collection(values, "is_in values")
        allowed = set(values)
        present, has_null_or_nan = split_null_or_nan(allowed)
        _check_awareness(data, column, *present)
        present_set = {instant_key(p) for p in present}
        col_values = cls._values(data, column, *present_set)
        if has_null_or_nan:
            return [v in present_set or is_null_or_nan(v) for v in col_values]
        return [v in present_set for v in col_values]

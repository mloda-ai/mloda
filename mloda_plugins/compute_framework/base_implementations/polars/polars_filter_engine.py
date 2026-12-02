from datetime import UTC, datetime
from typing import Any
from mloda.core.abstract_plugins.components.mask.null_or_nan import split_null_or_nan
from mloda.provider import BaseFilterEngine
from mloda.user import SingleFilter
from mloda_plugins.compute_framework.base_implementations.polars import polars_type_semantics

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]


class PolarsFilterEngine(BaseFilterEngine):
    column_classifier = polars_type_semantics.column_semantics

    @classmethod
    def final_filters(cls) -> bool:
        """Filters are applied after the feature calculation."""
        return True

    @classmethod
    def _utc_bound(cls, bound: datetime) -> Any:
        """The bound in UTC; a nanosecond pandas timestamp becomes a native ns literal."""
        utc = bound.astimezone(UTC)
        if getattr(utc, "nanosecond", 0):
            return pl.lit(utc.value, dtype=pl.Datetime("ns", "UTC"))  # type: ignore[attr-defined]
        return utc

    @classmethod
    def _instant_operands(cls, data: Any, column_name: str, *bounds: Any) -> tuple[Any, ...]:
        """The column and bounds, compared in UTC when the column is an aware datetime."""
        dtype = data.collect_schema().get(column_name)
        col = pl.col(column_name)
        if not (isinstance(dtype, pl.Datetime) and dtype.time_zone is not None):
            return (col, *bounds)
        utc_bounds = [cls._utc_bound(b) if isinstance(b, datetime) and b.tzinfo else b for b in bounds]
        return (col.dt.convert_time_zone("UTC"), *utc_bounds)

    @classmethod
    def do_range_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        min_parameter, max_parameter, max_operator = cls.get_min_max_operator(filter_feature)

        if min_parameter is None or max_parameter is None:
            raise ValueError(f"Filter parameter {filter_feature.parameter} not supported")

        filter_feature_name = filter_feature.name

        col, min_parameter, max_parameter = cls._instant_operands(
            data, filter_feature_name, min_parameter, max_parameter
        )

        if max_operator is True:
            return data.filter((col >= min_parameter) & (col < max_parameter))

        return data.filter((col >= min_parameter) & (col <= max_parameter))

    @classmethod
    def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name

        # Extract the value from the parameter
        value = filter_feature.parameter.value

        if value is None:
            raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")

        dtype = data.collect_schema().get(column_name)
        col, value = cls._instant_operands(data, column_name, value)
        return data.filter(polars_type_semantics.nan_as_null(col, dtype) >= value)

    @classmethod
    def _apply_max_exclusive_filter(cls, data: Any, column_name: str, threshold: Any) -> Any:
        col, threshold = cls._instant_operands(data, column_name, threshold)
        return data.filter(col < threshold)

    @classmethod
    def _apply_max_inclusive_filter(cls, data: Any, column_name: str, threshold: Any) -> Any:
        col, threshold = cls._instant_operands(data, column_name, threshold)
        return data.filter(col <= threshold)

    @classmethod
    def do_equal_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name

        # Extract the value from the parameter
        value = filter_feature.parameter.value

        if value is None:
            raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")

        col, value = cls._instant_operands(data, column_name, value)
        return data.filter(col == value)

    @classmethod
    def do_regex_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name

        # Extract the value from the parameter
        value = filter_feature.parameter.value

        if value is None:
            raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")

        return data.filter(pl.col(column_name).cast(pl.Utf8).str.contains(value))

    @classmethod
    def do_categorical_inclusion_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name

        # Extract the values from the parameter
        values = filter_feature.parameter.values

        if values is None:
            raise ValueError(f"Filter parameter 'values' not found in {filter_feature.parameter}")

        present, has_null_or_nan = split_null_or_nan(values)
        dtype = data.collect_schema().get(column_name)
        mask = pl.col(column_name).is_in(polars_type_semantics.is_in_values(present, dtype))
        if has_null_or_nan:
            mask = mask | polars_type_semantics.null_or_nan(pl.col(column_name), dtype)
        return data.filter(mask)

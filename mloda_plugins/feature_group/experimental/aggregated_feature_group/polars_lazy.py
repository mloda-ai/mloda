"""
Polars Lazy implementation for aggregated feature groups.
"""

from __future__ import annotations

from typing import Any

from mloda.provider import ColumnKind, ColumnSemantics, ComputeFramework, FeatureSet, Implementation
from mloda.user.polars import PolarsLazyDataFrame
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]


class PolarsLazyAggregation(Implementation[AggregatedFeatureGroup]):
    """
    Polars Lazy implementation of aggregated feature group.

    This implementation leverages Polars' lazy evaluation capabilities to optimize
    aggregation operations through query planning and deferred execution.
    """

    feature_group = AggregatedFeatureGroup
    compute_framework = PolarsLazyDataFrame

    @classmethod
    def calculate(
        cls, group: type[AggregatedFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.aggregate(
            data,
            features,
            perform=cls._perform_aggregation,
            add_column=cls._add_result_to_data,
            columns=cls.compute_framework.extract_column_names,
            column_semantics=cls._value_semantics,
        )

    @classmethod
    def _value_semantics(cls, data: Any, column: str) -> ColumnSemantics | None:
        """Classify a Categorical or Enum column as text."""
        if isinstance(data.collect_schema()[column], (pl.Categorical, pl.Enum)):
            return ColumnSemantics(ColumnKind.TEXT)
        return cls.compute_framework.column_semantics(data, column)

    @classmethod
    def _add_result_to_data(cls, data: Any, feature_name: str, result: Any) -> Any:
        """Add the result to the LazyFrame using with_columns."""
        # The result is already a Polars expression, so we can use it directly
        return data.with_columns(result.alias(feature_name))

    @classmethod
    def _row_wise_variance(cls, columns: list[Any]) -> Any:
        """Row-wise sample variance (ddof=1), skipping nulls; null when a row has fewer than 2 valid values."""
        valid_count = pl.sum_horizontal(*[col.is_not_null().cast(pl.Int64) for col in columns])
        mean_val = pl.mean_horizontal(*columns)
        sq_dev_sum = pl.sum_horizontal(*[(col - mean_val).pow(2) for col in columns])
        return pl.when(valid_count > 1).then(sq_dev_sum / (valid_count - 1)).otherwise(None)

    @classmethod
    def _perform_aggregation(cls, data: Any, aggregation_type: str, in_features: list[str]) -> Any:
        """
        Perform the aggregation using Polars lazy expressions.

        Supports both single-column and multi-column aggregation:
        - Single column: aggregates values within the column
        - Multi-column: aggregates across columns using horizontal operations

        Args:
            data: The Polars LazyFrame
            aggregation_type: The type of aggregation to perform
            in_features: List of source feature names (may be single or multiple columns)

        Returns:
            A Polars expression representing the aggregation
        """
        if pl is None:
            raise ImportError("Polars is not installed. To be able to use this framework, please install polars.")

        schema = data.collect_schema()
        floating = {name for name in in_features if schema[name].is_float()}

        def source(name: str) -> Any:
            return pl.col(name).fill_nan(None) if name in floating else pl.col(name)

        # For multi-column features, use horizontal aggregation (across columns)
        # For single-column features, use vertical aggregation (within column)
        if len(in_features) > 1:
            # Multi-column: aggregate across columns horizontally
            columns = [source(name) for name in in_features]
            if aggregation_type == "sum":
                return pl.sum_horizontal(*columns)
            elif aggregation_type == "min":
                return pl.min_horizontal(*columns)
            elif aggregation_type == "max":
                return pl.max_horizontal(*columns)
            elif aggregation_type in ["avg", "mean"]:
                return pl.mean_horizontal(*columns)
            elif aggregation_type == "count":
                # Count non-missing values across columns
                return pl.sum_horizontal(*[col.is_not_null().cast(pl.Int64) for col in columns])
            elif aggregation_type == "std":
                # Polars doesn't have horizontal std, compute manually (ddof=1, null-skipping)
                return cls._row_wise_variance(columns).sqrt()
            elif aggregation_type == "var":
                # Polars doesn't have horizontal var, compute manually (ddof=1, null-skipping)
                return cls._row_wise_variance(columns)
            elif aggregation_type == "median":
                # Polars doesn't have horizontal median, use concat and median
                raise ValueError("Median aggregation across multiple columns is not supported in Polars")
            else:
                raise ValueError(f"Unsupported aggregation type: {aggregation_type}")
        else:
            # Single column: vertical aggregation
            column = source(in_features[0])
            if aggregation_type == "sum":
                return column.sum()
            elif aggregation_type == "min":
                return column.min()
            elif aggregation_type == "max":
                return column.max()
            elif aggregation_type in ["avg", "mean"]:
                return column.mean()
            elif aggregation_type == "count":
                return column.count()
            elif aggregation_type == "std":
                return column.std()
            elif aggregation_type == "var":
                return column.var()
            elif aggregation_type == "median":
                return column.median()
            else:
                raise ValueError(f"Unsupported aggregation type: {aggregation_type}")

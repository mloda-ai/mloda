"""
Pandas implementation for aggregated feature groups.
"""

from __future__ import annotations

from typing import Any

from mloda.provider import ColumnSemantics, ComputeFramework, FeatureSet, Implementation
from mloda.user.pandas import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_type_semantics import null_or_nan_mask
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup


def _is_extension_float(dtype: Any) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_extension_array_dtype(dtype) and pd.api.types.is_float_dtype(dtype))


class PandasAggregation(Implementation[AggregatedFeatureGroup]):
    feature_group = AggregatedFeatureGroup
    compute_framework = PandasDataFrame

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
        """Classify a categorical or dictionary column by its value type."""
        import pandas as pd

        dtype = data[column].dtype
        if isinstance(dtype, pd.CategoricalDtype):
            return cls.compute_framework.column_semantics(pd.DataFrame({column: dtype.categories}), column)
        if isinstance(dtype, pd.ArrowDtype) and hasattr(dtype.pyarrow_dtype, "index_type"):
            values = pd.DataFrame({column: pd.Series(dtype=pd.ArrowDtype(dtype.pyarrow_dtype.value_type))})
            return cls.compute_framework.column_semantics(values, column)
        return cls.compute_framework.column_semantics(data, column)

    @classmethod
    def _add_result_to_data(cls, data: Any, feature_name: str, result: Any) -> Any:
        """Add the result to the DataFrame."""
        data[feature_name] = result
        return data

    @staticmethod
    def _mask_nan(series: Any) -> Any:
        """Return a copy with NaN turned into missing for non-numpy float columns."""
        if not _is_extension_float(series.dtype):
            return series
        return series.mask(null_or_nan_mask(series))

    @classmethod
    def _perform_aggregation(cls, data: Any, aggregation_type: str, in_features: list[str]) -> Any:
        """
        Perform the aggregation using Pandas.

        Supports both single-column and multi-column aggregation:
        - Single column: aggregates values within the column (returns scalar)
        - Multi-column: aggregates across columns row-wise (returns Series)

        Args:
            data: The Pandas DataFrame
            aggregation_type: The type of aggregation to perform
            in_features: List of source feature names (may be single or multiple columns)

        Returns:
            The result of the aggregation (Series for multi-column, scalar for single-column)
        """
        # Select the columns to aggregate
        # Note: data[[col]] returns DataFrame with 1 column, data[col] returns Series
        if len(in_features) == 1:
            # Single column: extract as Series for simpler aggregation
            selected_data = cls._mask_nan(data[in_features[0]])
        else:
            # Multiple columns: keep as DataFrame
            selected_data = data[in_features]
            if any(_is_extension_float(dtype) for dtype in selected_data.dtypes):
                selected_data = selected_data.apply(cls._mask_nan)

        # For multi-column features, aggregate across columns (axis=1)
        # For single-column features, aggregate within the Series
        if len(in_features) > 1:
            # Multi-column: selected_data is DataFrame, aggregate across columns
            if aggregation_type == "sum":
                return selected_data.sum(axis=1)
            elif aggregation_type == "min":
                return selected_data.min(axis=1)
            elif aggregation_type == "max":
                return selected_data.max(axis=1)
            elif aggregation_type in ["avg", "mean"]:
                return selected_data.mean(axis=1)
            elif aggregation_type == "count":
                return selected_data.count(axis=1)
            elif aggregation_type == "std":
                return selected_data.std(axis=1)
            elif aggregation_type == "var":
                return selected_data.var(axis=1)
            elif aggregation_type == "median":
                return selected_data.median(axis=1)
            else:
                raise ValueError(f"Unsupported aggregation type: {aggregation_type}")
        else:
            # Single column: selected_data is Series, aggregate within column
            if aggregation_type == "sum":
                return selected_data.sum()
            elif aggregation_type == "min":
                return cls._typed_scalar(data, selected_data.min(), selected_data.dtype, selected_data.dtype)
            elif aggregation_type == "max":
                return cls._typed_scalar(data, selected_data.max(), selected_data.dtype, selected_data.dtype)
            elif aggregation_type in ["avg", "mean"]:
                return cls._typed_scalar(data, selected_data.mean(), selected_data.dtype, "Float64")
            elif aggregation_type == "count":
                return selected_data.count()
            elif aggregation_type == "std":
                return cls._typed_scalar(data, selected_data.std(), selected_data.dtype, "Float64")
            elif aggregation_type == "var":
                return cls._typed_scalar(data, selected_data.var(), selected_data.dtype, "Float64")
            elif aggregation_type == "median":
                return cls._typed_scalar(data, selected_data.median(), selected_data.dtype, "Float64")
            else:
                raise ValueError(f"Unsupported aggregation type: {aggregation_type}")

    @staticmethod
    def _typed_scalar(data: Any, value: Any, source_dtype: Any, dtype: Any) -> Any:
        """Broadcast a scalar as a typed Series on the frame's index for masked integer/boolean sources only."""
        import pandas as pd

        is_masked = isinstance(source_dtype, pd.BooleanDtype) or (
            pd.api.types.is_extension_array_dtype(source_dtype)
            and pd.api.types.is_integer_dtype(source_dtype)
            and not isinstance(source_dtype, pd.ArrowDtype)
        )
        if not is_masked:
            return value
        return pd.Series(value, index=data.index, dtype=dtype)

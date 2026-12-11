"""Pandas missing value imputation."""

from __future__ import annotations

from typing import Any


from mloda.provider import ComputeFramework, FeatureSet, Implementation

from mloda.user.pandas import PandasDataFrame
from mloda_plugins.feature_group.experimental.data_quality.missing_value.base import MissingValueFeatureGroup

try:
    import pandas as pd
except ImportError:
    pd = None


class PandasMissingValueImputation(Implementation[MissingValueFeatureGroup]):
    feature_group = MissingValueFeatureGroup
    compute_framework = PandasDataFrame

    @classmethod
    def calculate(
        cls, group: type[MissingValueFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.impute(
            data,
            features,
            perform=cls._perform_imputation,
            add_column=cls._add_result_to_data,
            columns=cls.compute_framework.extract_column_names,
        )

    @classmethod
    def _add_result_to_data(cls, data: pd.DataFrame, feature_name: str, result: Any) -> pd.DataFrame:
        """Add the result to the DataFrame."""
        data[feature_name] = result
        return data

    @classmethod
    def _perform_imputation(
        cls,
        data: pd.DataFrame,
        imputation_method: str,
        in_features: list[str],
        constant_value: Any | None = None,
        group_by_features: list[str] | None = None,
    ) -> pd.Series:
        """
        Perform the imputation using Pandas.

        Supports both single-column and multi-column imputation:
        - Single column: [feature_name] - imputes values within the column
        - Multi-column: [feature~0, feature~1, ...] - imputes across columns

        Args:
            data: The Pandas DataFrame
            imputation_method: The type of imputation to perform
            in_features: List of resolved source feature names to impute
            constant_value: The constant value to use for imputation (if method is 'constant')
            group_by_features: Optional list of features to group by before imputation

        Returns:
            The result of the imputation as a Pandas Series
        """
        # Handle single column case (backward compatibility)
        if len(in_features) == 1:
            source_feature = in_features[0]
            # Create a copy of the source feature to avoid modifying the original
            result = data[source_feature].copy()

            # If there are no missing values, return the original series
            if not result.isna().any():
                return result

            # If group_by_features is provided, perform grouped imputation
            if group_by_features:
                return cls._perform_grouped_imputation(
                    data, imputation_method, source_feature, constant_value, group_by_features
                )

            # Perform non-grouped imputation
            if imputation_method == "mean":
                return cls._as_float(result).fillna(result.mean())
            elif imputation_method == "median":
                return cls._as_float(result).fillna(result.median())
            elif imputation_method == "mode":
                # Get the most frequent value (first mode if multiple)
                mode_value = result.mode().iloc[0] if not result.mode().empty else None
                return result.fillna(mode_value)
            elif imputation_method == "constant":
                return cls._fill_constant(result, constant_value)
            elif imputation_method == "ffill":
                return result.ffill()
            elif imputation_method == "bfill":
                return result.bfill()
            else:
                raise ValueError(f"Unsupported imputation method: {imputation_method}")
        else:
            # Multi-column case: impute across columns (row-wise)
            # For multi-column features, we compute imputation values across columns for each row
            # and return a single Series with one value per row
            df_subset = data[in_features]

            if imputation_method == "mean":
                return df_subset.mean(axis=1)
            elif imputation_method == "median":
                return df_subset.median(axis=1)
            elif imputation_method == "mode":
                # Get the most frequent value for each row
                return (
                    df_subset.mode(axis=1).iloc[:, 0]
                    if not df_subset.mode(axis=1).empty
                    else pd.Series([None] * len(df_subset))
                )
            elif imputation_method == "constant":
                # For constant, return the constant value for all rows
                return pd.Series([constant_value] * len(df_subset), index=df_subset.index)
            elif imputation_method == "sum":
                return df_subset.sum(axis=1)
            elif imputation_method == "min":
                return df_subset.min(axis=1)
            elif imputation_method == "max":
                return df_subset.max(axis=1)
            else:
                raise ValueError(f"Unsupported imputation method for multi-column: {imputation_method}")

    @classmethod
    def _fill_constant(cls, series: pd.Series, constant_value: Any) -> pd.Series:
        if isinstance(constant_value, float):
            series = cls._as_float(series)
        return series.fillna(constant_value)

    @staticmethod
    def _as_float(series: pd.Series) -> pd.Series:
        """Integer columns as float64, so a float statistic can fill their nulls."""
        return series.astype("float64") if pd.api.types.is_integer_dtype(series.dtype) else series

    @classmethod
    def _perform_grouped_imputation(
        cls,
        data: pd.DataFrame,
        imputation_method: str,
        in_features: str,
        constant_value: Any | None,
        group_by_features: list[str],
    ) -> pd.Series:
        """
        Perform imputation within groups.

        Args:
            data: The Pandas DataFrame
            imputation_method: The type of imputation to perform
            source_feature: The name of the source feature to impute
            constant_value: The constant value to use for imputation (if method is 'constant')
            group_by_features: List of features to group by before imputation

        Returns:
            The result of the grouped imputation as a Pandas Series
        """
        # Create a copy of the source feature to avoid modifying the original
        result = data[in_features].copy()

        if imputation_method == "constant":
            # Constant imputation is the same regardless of groups
            return cls._fill_constant(result, constant_value)

        if imputation_method in ("mean", "median"):
            result = cls._as_float(result)
            data = data.assign(**{in_features: result})

        # Group the data
        grouped = data.groupby(group_by_features)

        if imputation_method == "mean":
            # Calculate mean for each group
            group_means = grouped[in_features].transform("mean")
            # For groups with all NaN values, group_means will have NaN
            # Fall back to the overall mean for those groups
            overall_mean = data[in_features].mean()
            return result.fillna(group_means).fillna(overall_mean)
        elif imputation_method == "median":
            # Calculate median for each group
            group_medians = grouped[in_features].transform("median")
            # For groups with all NaN values, group_medians will have NaN
            # Fall back to the overall median for those groups
            overall_median = data[in_features].median()
            return result.fillna(group_medians).fillna(overall_median)
        elif imputation_method == "mode":
            group_modes = grouped[in_features].transform(lambda s: s.mode().iloc[0] if s.notna().any() else None)
            overall_mode = data[in_features].mode()
            result = result.fillna(group_modes)
            return result.fillna(overall_mode.iloc[0]) if not overall_mode.empty else result
        elif imputation_method == "ffill":
            # Forward fill within groups
            return result.fillna(grouped[in_features].ffill())
        elif imputation_method == "bfill":
            # Backward fill within groups
            return result.fillna(grouped[in_features].bfill())
        else:
            raise ValueError(f"Unsupported imputation method: {imputation_method}")

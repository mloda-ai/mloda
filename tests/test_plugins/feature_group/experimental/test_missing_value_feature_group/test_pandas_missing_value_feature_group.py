import pandas as pd
import pytest

from tests.test_plugins.feature_group.experimental.core_input_check import assert_core_rejects_missing_input
from mloda.user import mloda
from mloda.user import Feature
from mloda.provider import FeatureSet
from mloda.user import Options
from mloda.user import PluginCollector

from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.feature_group.experimental.data_quality.missing_value.base import MissingValueFeatureGroup
from mloda_plugins.feature_group.experimental.data_quality.missing_value.pandas import PandasMissingValueImputation

from tests.test_plugins.feature_group.experimental.test_missing_value_feature_group.missing_value_zero_row_test_mixin import (
    MissingValueZeroRowTestMixin,
)
from tests.test_plugins.feature_group.experimental.test_missing_value_feature_group.test_missing_value_utils import (
    PandasMissingValueTestDataCreator,
    validate_missing_value_features,
)
from tests.test_plugins.feature_group.experimental.zero_row_result_type_test_mixin import PandasZeroRowAdapter


with_numeric_dtypes = pytest.mark.parametrize("sample_dataframe_with_missing", ["float64", "Int64"], indirect=True)


@pytest.fixture
def sample_dataframe_with_missing(request: pytest.FixtureRequest) -> pd.DataFrame:
    """Sample DataFrame with missing values; numeric columns are float64 unless parametrized to Int64."""
    dtype = getattr(request, "param", "float64")
    return pd.DataFrame(
        {
            "income": pd.Series([50000, None, 75000, None, 60000], dtype=dtype),
            "age": pd.Series([30, 25, None, 45, None], dtype=dtype),
            "category": ["A", None, "B", "A", None],
            "temperature": [72.5, 68.3, None, None, 70.1],
            "group": ["X", "Y", "X", "Y", "X"],
        }
    )


@pytest.fixture
def feature_set_mean() -> FeatureSet:
    """Create a feature set with a mean imputation feature."""
    feature_set = FeatureSet()
    feature_set.add(Feature("income__mean_imputed"))
    return feature_set


@pytest.fixture
def feature_set_multiple() -> FeatureSet:
    """Create a feature set with multiple imputation features."""
    feature_set = FeatureSet()
    feature_set.add(Feature("income__mean_imputed"))
    feature_set.add(Feature("age__median_imputed"))
    feature_set.add(Feature("category__mode_imputed"))
    feature_set.add(Feature("temperature__ffill_imputed"))
    return feature_set


@pytest.fixture
def feature_set_constant() -> FeatureSet:
    """Create a feature set with a constant imputation feature and options."""
    feature_set = FeatureSet()
    feature_set.add(Feature("category__constant_imputed"))

    for feature in feature_set.features:
        feature.options = Options({"constant_value": "Unknown"})

    return feature_set


@pytest.fixture
def feature_set_grouped() -> FeatureSet:
    """Create a feature set with a grouped imputation feature and options."""
    feature_set = FeatureSet()
    feature_set.add(Feature("income__mean_imputed"))

    for feature in feature_set.features:
        feature.options = Options({"group_by_features": ["group"]})

    return feature_set


class TestPandasMissingValueImputation:
    """Tests for the PandasMissingValueImputation implementation."""

    def test_compute_framework_rule(self) -> None:
        """Test compute_framework_rule method."""
        assert PandasMissingValueImputation.compute_framework is PandasDataFrame

    @with_numeric_dtypes
    def test_perform_imputation_mean(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with mean imputation."""
        result = PandasMissingValueImputation._perform_imputation(sample_dataframe_with_missing, "mean", ["income"])
        # Mean of [50000, NaN, 75000, NaN, 60000] = 61666.67
        assert abs(result.iloc[1] - 61666.67) < 0.1
        assert abs(result.iloc[3] - 61666.67) < 0.1
        # Original values should be preserved
        assert result.iloc[0] == 50000
        assert result.iloc[2] == 75000
        assert result.iloc[4] == 60000

    @with_numeric_dtypes
    def test_perform_imputation_median(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with median imputation."""
        result = PandasMissingValueImputation._perform_imputation(sample_dataframe_with_missing, "median", ["income"])
        # Median of [50000, NaN, 75000, NaN, 60000] = 60000
        assert result.iloc[1] == 60000
        assert result.iloc[3] == 60000
        # Original values should be preserved
        assert result.iloc[0] == 50000
        assert result.iloc[2] == 75000
        assert result.iloc[4] == 60000

    def test_perform_imputation_mode(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with mode imputation."""
        result = PandasMissingValueImputation._perform_imputation(sample_dataframe_with_missing, "mode", ["category"])
        # Mode of ["A", None, "B", "A", None] = "A"
        assert result.iloc[1] == "A"
        assert result.iloc[4] == "A"
        # Original values should be preserved
        assert result.iloc[0] == "A"
        assert result.iloc[2] == "B"
        assert result.iloc[3] == "A"

    @with_numeric_dtypes
    def test_perform_imputation_constant_float_on_numeric(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        result = PandasMissingValueImputation._perform_imputation(
            sample_dataframe_with_missing, "constant", ["income"], constant_value=0.5
        )
        assert [float(v) for v in result] == [50000.0, 0.5, 75000.0, 0.5, 60000.0]

    @with_numeric_dtypes
    def test_perform_grouped_imputation_constant_float_on_numeric(
        self, sample_dataframe_with_missing: pd.DataFrame
    ) -> None:
        result = PandasMissingValueImputation._perform_grouped_imputation(
            sample_dataframe_with_missing, "constant", "income", 0.5, ["group"]
        )
        assert [float(v) for v in result] == [50000.0, 0.5, 75000.0, 0.5, 60000.0]

    def test_perform_imputation_constant(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with constant imputation."""
        result = PandasMissingValueImputation._perform_imputation(
            sample_dataframe_with_missing, "constant", ["category"], constant_value="Unknown"
        )
        # Constant imputation with "Unknown"
        assert result.iloc[1] == "Unknown"
        assert result.iloc[4] == "Unknown"
        # Original values should be preserved
        assert result.iloc[0] == "A"
        assert result.iloc[2] == "B"
        assert result.iloc[3] == "A"

    def test_perform_imputation_ffill(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with forward fill imputation."""
        # Sort by index to ensure consistent fill direction
        sorted_df = sample_dataframe_with_missing.sort_index()
        result = PandasMissingValueImputation._perform_imputation(sorted_df, "ffill", ["temperature"])
        # Forward fill ["A", None, "B", "A", None] -> ["A", "A", "B", "A", "A"]
        assert result.iloc[0] == 72.5
        assert result.iloc[1] == 68.3
        assert result.iloc[2] == 68.3  # Filled from previous value
        assert result.iloc[3] == 68.3  # Filled from previous value
        assert result.iloc[4] == 70.1

    def test_perform_imputation_bfill(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with backward fill imputation."""
        # Sort by index to ensure consistent fill direction
        sorted_df = sample_dataframe_with_missing.sort_index()
        result = PandasMissingValueImputation._perform_imputation(sorted_df, "bfill", ["temperature"])
        # Backward fill [72.5, 68.3, None, None, 70.1] -> [72.5, 68.3, 70.1, 70.1, 70.1]
        assert result.iloc[0] == 72.5
        assert result.iloc[1] == 68.3
        assert result.iloc[2] == 70.1  # Filled from next value
        assert result.iloc[3] == 70.1  # Filled from next value
        assert result.iloc[4] == 70.1

    def test_perform_imputation_invalid(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test _perform_imputation method with invalid imputation type."""
        with pytest.raises(ValueError):
            PandasMissingValueImputation._perform_imputation(sample_dataframe_with_missing, "invalid", ["income"])

    @with_numeric_dtypes
    @pytest.mark.parametrize(
        "method, group_y",
        [("mean", 61666.67), ("median", 60000)],
    )
    def test_perform_grouped_imputation(
        self, sample_dataframe_with_missing: pd.DataFrame, method: str, group_y: float
    ) -> None:
        """Group Y has no values, so it falls back to the overall statistic."""
        result = PandasMissingValueImputation._perform_grouped_imputation(
            sample_dataframe_with_missing, method, "income", None, ["group"]
        )
        for actual, expected in zip(result, [50000, group_y, 75000, group_y, 60000], strict=True):
            assert abs(actual - expected) < 0.1

    def test_calculate_feature_single(
        self, sample_dataframe_with_missing: pd.DataFrame, feature_set_mean: FeatureSet
    ) -> None:
        """Test calculate method with a single imputation."""
        result = PandasMissingValueImputation.calculate(
            MissingValueFeatureGroup, sample_dataframe_with_missing, feature_set_mean, None
        )

        # Check that the result contains the original data plus the imputed feature
        assert "income__mean_imputed" in result.columns
        assert abs(result["income__mean_imputed"].iloc[1] - 61666.67) < 0.1
        assert abs(result["income__mean_imputed"].iloc[3] - 61666.67) < 0.1

        # Check that the original data is preserved
        assert "income" in result.columns
        assert "age" in result.columns
        assert "category" in result.columns
        assert "temperature" in result.columns
        assert "group" in result.columns

    @with_numeric_dtypes
    def test_calculate_feature_multiple(
        self, sample_dataframe_with_missing: pd.DataFrame, feature_set_multiple: FeatureSet
    ) -> None:
        """Test calculate method with multiple imputations."""
        result = PandasMissingValueImputation.calculate(
            MissingValueFeatureGroup, sample_dataframe_with_missing, feature_set_multiple, None
        )

        # Check that the result contains all imputed features
        assert "income__mean_imputed" in result.columns
        assert abs(result["income__mean_imputed"].iloc[1] - 61666.67) < 0.1
        assert abs(result["income__mean_imputed"].iloc[3] - 61666.67) < 0.1

        assert "age__median_imputed" in result.columns
        assert result["age__median_imputed"].iloc[2] == 30
        assert result["age__median_imputed"].iloc[4] == 30

        assert "category__mode_imputed" in result.columns
        assert result["category__mode_imputed"].iloc[1] == "A"
        assert result["category__mode_imputed"].iloc[4] == "A"

        assert "temperature__ffill_imputed" in result.columns
        # Forward fill depends on the order, so we can't assert exact values

        # Check that the original data is preserved
        assert "income" in result.columns
        assert "age" in result.columns
        assert "category" in result.columns
        assert "temperature" in result.columns
        assert "group" in result.columns

    def test_calculate_feature_constant(
        self, sample_dataframe_with_missing: pd.DataFrame, feature_set_constant: FeatureSet
    ) -> None:
        """Test calculate method with constant imputation."""

        result = PandasMissingValueImputation.calculate(
            MissingValueFeatureGroup, sample_dataframe_with_missing, feature_set_constant, None
        )

        # Check that the result contains the imputed feature
        assert "category__constant_imputed" in result.columns
        assert result["category__constant_imputed"].iloc[1] == "Unknown"
        assert result["category__constant_imputed"].iloc[4] == "Unknown"

        # Check that the original data is preserved
        assert "income" in result.columns
        assert "age" in result.columns
        assert "category" in result.columns
        assert "temperature" in result.columns
        assert "group" in result.columns

    @with_numeric_dtypes
    def test_calculate_feature_grouped(
        self, sample_dataframe_with_missing: pd.DataFrame, feature_set_grouped: FeatureSet
    ) -> None:
        """Test calculate method with grouped imputation."""
        result = PandasMissingValueImputation.calculate(
            MissingValueFeatureGroup, sample_dataframe_with_missing, feature_set_grouped, None
        )

        # Check that the result contains the imputed feature
        assert "income__mean_imputed" in result.columns
        # Group X: [50000, 75000, 60000] -> mean = 61666.67
        # Group Y: [None, None] -> no mean, should remain None
        # But since we're imputing, we should get the overall mean for group Y
        assert abs(result["income__mean_imputed"].iloc[0] - 50000) < 0.1  # Original value
        assert abs(result["income__mean_imputed"].iloc[1] - 61666.67) < 0.1  # Imputed with overall mean
        assert abs(result["income__mean_imputed"].iloc[2] - 75000) < 0.1  # Original value
        assert abs(result["income__mean_imputed"].iloc[3] - 61666.67) < 0.1  # Imputed with overall mean
        assert abs(result["income__mean_imputed"].iloc[4] - 60000) < 0.1  # Original value

        # Check that the original data is preserved
        assert "income" in result.columns
        assert "age" in result.columns
        assert "category" in result.columns
        assert "temperature" in result.columns
        assert "group" in result.columns

    def test_calculate_feature_missing_source(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test calculate method with missing source feature."""
        assert_core_rejects_missing_input(
            PandasMissingValueImputation, sample_dataframe_with_missing, "missing__mean_imputed", ("missing",)
        )

    def test_calculate_feature_constant_without_value(self, sample_dataframe_with_missing: pd.DataFrame) -> None:
        """Test calculate method with constant imputation but no constant value."""
        feature_set = FeatureSet()
        feature_set.add(Feature("category__constant_imputed"))

        with pytest.raises(ValueError, match="Constant value must be provided for constant imputation method"):
            PandasMissingValueImputation.calculate(
                MissingValueFeatureGroup, sample_dataframe_with_missing, feature_set, None
            )


class TestPandasMissingValueZeroRow(PandasZeroRowAdapter, MissingValueZeroRowTestMixin):
    feature_group_class = PandasMissingValueImputation


class TestMissingValuePandasIntegration:
    """Integration tests for the missing value feature group."""

    def test_imputation_with_data_creator(self) -> None:
        """Test imputation features with mloda."""

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {PandasMissingValueTestDataCreator, MissingValueFeatureGroup}
        )

        # Create options with constant value for constant imputation
        options = Options({"constant_value": "Unknown"})

        feature_str = [
            "income",  # Source data with missing values
            "age",
            "category",
            "temperature",
            "group",
            "income__mean_imputed",  # Mean imputation
            "age__median_imputed",  # Median imputation
            "category__mode_imputed",  # Mode imputation
            "category__constant_imputed",  # Constant imputation
            "temperature__ffill_imputed",  # Forward fill imputation
            "temperature__bfill_imputed",  # Backward fill imputation
        ]

        feature_list: list[Feature | str] = [Feature(name=feature, options=options) for feature in feature_str]

        # Run the mloda with multiple imputation features
        result = mloda.run_all(
            feature_list,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        # Validate the missing value features
        validate_missing_value_features(result)

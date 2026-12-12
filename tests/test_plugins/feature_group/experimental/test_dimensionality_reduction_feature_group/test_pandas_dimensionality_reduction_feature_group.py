"""
Tests for the PandasDimensionalityReduction implementation.
"""

from unittest.mock import Mock

import pytest
import pandas as pd
import numpy as np

from tests.test_plugins.feature_group.experimental.core_input_check import assert_core_rejects_missing_input
from mloda.user import Feature
from mloda.provider import FeatureSet
from mloda.user import Options
from mloda_plugins.feature_group.experimental.dimensionality_reduction.base import DimensionalityReductionFeatureGroup
from mloda_plugins.feature_group.experimental.dimensionality_reduction.pandas import PandasDimensionalityReduction


class TestPandasDimensionalityReduction:
    """Tests for the PandasDimensionalityReduction implementation."""

    @pytest.fixture
    def sample_data(self) -> pd.DataFrame:
        """Create a sample DataFrame for testing."""
        # Create a DataFrame with multiple features and 100 samples
        np.random.seed(42)

        # Create data with some structure for dimensionality reduction
        n_samples = 100
        n_features = 10

        # Create a DataFrame with random data
        data = np.random.randn(n_samples, n_features)

        # Add some structure (correlations between features)
        data[:, 1] = data[:, 0] * 0.8 + np.random.randn(n_samples) * 0.2
        data[:, 2] = data[:, 0] * 0.6 + np.random.randn(n_samples) * 0.4

        # Create column names
        columns = [f"feature{i}" for i in range(n_features)]

        # Add a categorical column for LDA
        categories = ["A", "B", "C"]
        category_column = np.random.choice(categories, size=n_samples)

        # Create a DataFrame
        df = pd.DataFrame(data, columns=columns)
        df["category"] = category_column

        return df

    def _run_reduce(self, data: pd.DataFrame, feature_name: str) -> pd.DataFrame:
        """Run the group reduce loop with a stub perform and the real pandas add/columns callables."""
        feature_set = FeatureSet()
        feature_set.add(Feature(feature_name))
        result: pd.DataFrame = DimensionalityReductionFeatureGroup.reduce(
            data,
            feature_set,
            perform=Mock(return_value=np.zeros((len(data), 2))),
            add_column=PandasDimensionalityReduction._add_result_to_data,
        )
        return result

    def test_reduce_all_sources_present(self, sample_data: pd.DataFrame) -> None:
        """Present sources write the expanded ~dim columns."""
        result = self._run_reduce(sample_data, "feature0,feature1__pca_2d")
        assert "feature0,feature1__pca_2d~dim1" in result.columns
        assert "feature0,feature1__pca_2d~dim2" in result.columns

    def test_reduce_partial_source_presence_raises(self, sample_data: pd.DataFrame) -> None:
        """One missing source name raises even when another is present."""
        error = assert_core_rejects_missing_input(
            PandasDimensionalityReduction, sample_data, "feature0,invalid_feature__pca_2d", ("invalid_feature",)
        )
        assert "feature1" in error.available_columns

    def test_reduce_lists_every_missing_source(self, sample_data: pd.DataFrame) -> None:
        """Every missing source name appears in the message."""
        assert_core_rejects_missing_input(
            PandasDimensionalityReduction,
            sample_data,
            "missing_a,feature0,missing_b__pca_2d",
            ("missing_a", "missing_b"),
        )

    def test_add_result_to_data(self, sample_data: pd.DataFrame) -> None:
        """Test the _add_result_to_data method."""
        # Create a result array (2D reduction of 10 samples)
        result = np.random.randn(100, 2)

        # Add the result to the data
        updated_data = PandasDimensionalityReduction._add_result_to_data(
            sample_data, "feature0,feature1__pca_2d", result
        )

        # Check that the result was added
        assert "feature0,feature1__pca_2d~dim1" in updated_data.columns
        assert "feature0,feature1__pca_2d~dim2" in updated_data.columns
        assert len(updated_data["feature0,feature1__pca_2d~dim1"]) == len(sample_data)
        assert (updated_data["feature0,feature1__pca_2d~dim1"].values == result[:, 0]).all()
        assert (updated_data["feature0,feature1__pca_2d~dim2"].values == result[:, 1]).all()

    def test_perform_pca_reduction(self, sample_data: pd.DataFrame) -> None:
        """Test the _perform_pca_reduction method."""
        # Extract features
        X = sample_data[["feature0", "feature1", "feature2"]].values

        # Standardize the features
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Perform PCA reduction
        result = PandasDimensionalityReduction._perform_pca_reduction(X_scaled, 2)

        # Check that the result has the expected shape
        assert result.shape == (100, 2)

    def test_perform_tsne_reduction(self, sample_data: pd.DataFrame) -> None:
        """Test the _perform_tsne_reduction method."""
        # Extract features (use minimal samples for t-SNE - this is just a unit test)
        # Use only 10 samples to ensure fast execution even in parallel
        X = sample_data[["feature0", "feature1", "feature2"]].iloc[:10].values

        # Standardize the features
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Perform t-SNE reduction with minimal iterations for unit test
        result = PandasDimensionalityReduction._perform_tsne_reduction(
            X_scaled, 2, max_iter=250, n_iter_without_progress=30, method="barnes_hut"
        )

        # Check that the result has the expected shape
        assert result.shape == (10, 2)

    def test_perform_ica_reduction(self, sample_data: pd.DataFrame) -> None:
        """Test the _perform_ica_reduction method."""
        # Extract features
        X = sample_data[["feature0", "feature1", "feature2"]].values

        # Standardize the features
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Perform ICA reduction
        result = PandasDimensionalityReduction._perform_ica_reduction(X_scaled, 2)

        # Check that the result has the expected shape
        assert result.shape == (100, 2)

    def test_perform_lda_reduction(self, sample_data: pd.DataFrame) -> None:
        """Test the _perform_lda_reduction method."""

        sample_data["category"] = pd.array(sample_data["category"], dtype="string")

        # Extract features
        X = sample_data[["feature0", "feature1", "feature2"]].values

        # Standardize the features
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Perform LDA reduction
        result = PandasDimensionalityReduction._perform_lda_reduction(X_scaled, 2, sample_data)

        # Check that the result has the expected shape (LDA can produce at most n_classes-1 components)
        assert result.shape[0] == 100
        assert result.shape[1] <= 2

    def test_perform_isomap_reduction(self, sample_data: pd.DataFrame) -> None:
        """Test the _perform_isomap_reduction method."""
        # Extract features (use fewer samples for Isomap to speed up the test)
        X = sample_data[["feature0", "feature1", "feature2"]].iloc[:20].values

        # Standardize the features
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Perform Isomap reduction
        result = PandasDimensionalityReduction._perform_isomap_reduction(X_scaled, 2)

        # Check that the result has the expected shape
        assert result.shape == (20, 2)

    def test_calculate_feature_pca(self, sample_data: pd.DataFrame) -> None:
        """Test the calculate_feature method with PCA."""
        # Create a feature set
        feature_set = FeatureSet()
        feature_set.add(Feature("feature0,feature1,feature2__pca_2d"))

        # Direct call bypasses run_calculate_feature, so mirror its default materialization (#796)
        feature_set.materialize_option_defaults(DimensionalityReductionFeatureGroup)

        # Calculate the feature
        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, sample_data, feature_set, None
        )

        # Check that the result has the expected columns
        assert "feature0,feature1,feature2__pca_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__pca_2d~dim2" in result.columns

    def test_calculate_feature_pca_with_a_nullable_int_source_holding_a_null(self, sample_data: pd.DataFrame) -> None:
        sample_data["feature0"] = pd.Series(np.arange(100), dtype="Int64")
        sample_data.loc[3, "feature0"] = pd.NA
        feature_set = FeatureSet()
        feature_set.add(Feature("feature0,feature1,feature2__pca_2d"))
        feature_set.materialize_option_defaults(DimensionalityReductionFeatureGroup)

        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, sample_data, feature_set, None
        )

        assert "feature0,feature1,feature2__pca_2d~dim1" in result.columns

    def test_calculate_feature_multiple(self, sample_data: pd.DataFrame) -> None:
        """Test the calculate_feature method with multiple dimensionality reduction features."""
        # Create a feature set (use a small subset to speed up the test)
        small_sample = sample_data.iloc[:20].copy()
        feature_set = FeatureSet()
        feature_set.add(Feature("feature0,feature1,feature2__pca_2d"))
        feature_set.add(Feature("feature0,feature1,feature2__ica_2d"))

        # Direct call bypasses run_calculate_feature, so mirror its default materialization (#796)
        feature_set.materialize_option_defaults(DimensionalityReductionFeatureGroup)

        # Calculate the features
        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, small_sample, feature_set, None
        )

        # Check that the result has the expected columns
        assert "feature0,feature1,feature2__pca_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__pca_2d~dim2" in result.columns
        assert "feature0,feature1,feature2__ica_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__ica_2d~dim2" in result.columns

    def test_invalid_dimension(self, sample_data: pd.DataFrame) -> None:
        """Test with an invalid dimension (too large)."""
        # Create a feature set with a dimension that's too large
        feature_set = FeatureSet()
        feature_set.add(Feature("feature0,feature1,feature2__pca_20d"))  # Only 3 features, but asking for 20 dimensions

        # Calculate the feature (should raise an error)
        with pytest.raises(ValueError, match="Target dimension .* must be less than the number of source features"):
            PandasDimensionalityReduction.calculate(DimensionalityReductionFeatureGroup, sample_data, feature_set, None)

    def test_missing_source_feature(self, sample_data: pd.DataFrame) -> None:
        """Test with a missing source feature."""
        assert_core_rejects_missing_input(
            PandasDimensionalityReduction, sample_data, "missing_feature__pca_2d", ("missing_feature",)
        )

    def test_unsupported_algorithm(self, sample_data: pd.DataFrame) -> None:
        """Test with an unsupported algorithm."""
        # This test should pass because the base class validation should catch this before
        # it gets to the pandas implementation
        feature_set = FeatureSet()
        feature_set.add(Feature("feature0,feature1__unsupported_2d"))

        # The match_feature_group_criteria method should return False for this feature
        assert not DimensionalityReductionFeatureGroup.match_feature_group_criteria(
            "feature0,feature1__unsupported_2d", Options()
        )

    def test_tsne_with_custom_parameters(self, sample_data: pd.DataFrame) -> None:
        """Test t-SNE with custom configurable parameters."""
        # Create a feature set with custom t-SNE parameters
        # Use only 10 samples - this is just a unit test to verify parameters work
        small_sample = sample_data.iloc[:10].copy()
        feature = Feature(
            "feature0,feature1,feature2__tsne_2d",
            Options(
                {
                    DimensionalityReductionFeatureGroup.TSNE_MAX_ITER: 250,  # Minimal for unit test
                    DimensionalityReductionFeatureGroup.TSNE_N_ITER_WITHOUT_PROGRESS: 30,  # Minimal for unit test
                    DimensionalityReductionFeatureGroup.TSNE_METHOD: "barnes_hut",
                }
            ),
        )
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Calculate the feature
        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, small_sample, feature_set, None
        )

        # Check that the result has the expected columns
        assert "feature0,feature1,feature2__tsne_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__tsne_2d~dim2" in result.columns

    def test_pca_with_custom_svd_solver(self, sample_data: pd.DataFrame) -> None:
        """Test PCA with custom SVD solver parameter."""
        # Create a feature set with custom PCA parameters
        feature = Feature(
            "feature0,feature1,feature2__pca_2d",
            Options({DimensionalityReductionFeatureGroup.PCA_SVD_SOLVER: "full"}),
        )
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Calculate the feature
        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, sample_data, feature_set, None
        )

        # Check that the result has the expected columns
        assert "feature0,feature1,feature2__pca_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__pca_2d~dim2" in result.columns

    def test_ica_with_custom_max_iter(self, sample_data: pd.DataFrame) -> None:
        """Test ICA with custom max_iter parameter."""
        # Create a feature set with custom ICA parameters
        feature = Feature(
            "feature0,feature1,feature2__ica_2d",
            Options({DimensionalityReductionFeatureGroup.ICA_MAX_ITER: 300}),
        )
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Calculate the feature
        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, sample_data, feature_set, None
        )

        # Check that the result has the expected columns
        assert "feature0,feature1,feature2__ica_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__ica_2d~dim2" in result.columns

    def test_isomap_with_custom_n_neighbors(self, sample_data: pd.DataFrame) -> None:
        """Test Isomap with custom n_neighbors parameter."""
        # Create a feature set with custom Isomap parameters (use small sample)
        small_sample = sample_data.iloc[:20].copy()
        feature = Feature(
            "feature0,feature1,feature2__isomap_2d",
            Options({DimensionalityReductionFeatureGroup.ISOMAP_N_NEIGHBORS: 3}),
        )
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Calculate the feature
        result = PandasDimensionalityReduction.calculate(
            DimensionalityReductionFeatureGroup, small_sample, feature_set, None
        )

        # Check that the result has the expected columns
        assert "feature0,feature1,feature2__isomap_2d~dim1" in result.columns
        assert "feature0,feature1,feature2__isomap_2d~dim2" in result.columns


class TestPandasDimensionalityReductionOnZeroInputRows:
    """Zero input rows give empty columns of the non-empty dtype."""

    @staticmethod
    def _reduce(
        algorithm: str, source_dtype: str, rows: int, dimension: int = 2, categorical: bool = False
    ) -> pd.DataFrame:
        pytest.importorskip("sklearn")
        data = pd.DataFrame(
            {f"f{i}": (np.arange(rows) % (i + 3) + i * 0.5).astype(source_dtype) for i in range(3)},
        )
        if categorical:
            classes = np.arange(rows) % 3
            noise = np.random.default_rng(0).normal(size=(rows, 3))
            for i in range(3):
                data[f"f{i}"] = (classes * (i + 1) + noise[:, i]).astype(source_dtype)
            data["category"] = pd.Series(classes).astype(str).astype("string")
        features = FeatureSet()
        options = (
            Options({DimensionalityReductionFeatureGroup.TSNE_MAX_ITER: 250}) if algorithm == "tsne" else Options()
        )
        features.add(Feature(f"f0,f1,f2__{algorithm}_{dimension}d", options))
        features.materialize_option_defaults(DimensionalityReductionFeatureGroup)
        return PandasDimensionalityReduction.calculate(DimensionalityReductionFeatureGroup, data, features, None)

    @pytest.mark.parametrize("algorithm", ["pca", "tsne", "ica", "isomap"])
    @pytest.mark.parametrize("source_dtype", ["float32", "float64", "int64"])
    def test_zero_rows_give_empty_columns_of_the_non_empty_dtype(self, algorithm: str, source_dtype: str) -> None:
        non_empty = self._reduce(algorithm, source_dtype, 12)
        result = self._reduce(algorithm, source_dtype, 0)

        reduced = [c for c in non_empty.columns if "__" in c]
        assert len(reduced) == 2
        assert len(result) == 0
        assert [c for c in result.columns if "__" in c] == reduced
        for column in reduced:
            assert result[column].dtype == non_empty[column].dtype

    @pytest.mark.parametrize("algorithm", ["pca", "tsne"])
    def test_zero_rows_still_reject_a_dimension_not_below_the_source_count(self, algorithm: str) -> None:
        with pytest.raises(ValueError, match="Target dimension .* must be less than the number of source features"):
            self._reduce(algorithm, "float64", 0, dimension=3)

    @pytest.mark.parametrize("source_dtype", ["float32", "float64"])
    def test_lda_zero_rows_with_a_categorical_column_keep_the_non_empty_dtype(self, source_dtype: str) -> None:
        non_empty = self._reduce("lda", source_dtype, 12, categorical=True)
        result = self._reduce("lda", source_dtype, 0, categorical=True)

        reduced = [c for c in non_empty.columns if "__" in c]
        assert len(reduced) == 2
        assert len(result) == 0
        assert [c for c in result.columns if "__" in c] == reduced
        for column in reduced:
            assert result[column].dtype == non_empty[column].dtype

    def test_lda_zero_rows_without_a_categorical_column_raise_like_a_run_with_rows(self) -> None:
        match = "LDA requires a categorical target variable"
        with pytest.raises(ValueError, match=match):
            self._reduce("lda", "float64", 12)
        with pytest.raises(ValueError, match=match):
            self._reduce("lda", "float64", 0)

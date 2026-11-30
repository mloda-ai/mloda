"""
Integration tests for the SklearnPipelineFeatureGroup with mloda.
"""

import pytest
from typing import Any
from pathlib import Path

from mloda.user import Feature
from mloda.user import Options
from mloda.user import PluginCollector
from mloda.user import mloda
import mloda_plugins.feature_group.experimental.sklearn.sklearn_artifact as sklearn_artifact
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.feature_group.experimental.sklearn.pipeline.base import SklearnPipelineFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.pipeline.pandas import (
    PandasSklearnPipeline as PandasSklearnPipeline,
)
from mloda.provider import DefaultOptionKeys

from tests.test_plugins.integration_plugins.test_data_creator import ATestDataCreator


class SklearnPipelineTestDataCreator(ATestDataCreator):
    """Test data creator for sklearn pipeline tests."""

    compute_framework = PandasDataFrame

    @classmethod
    def get_raw_data(cls) -> dict[str, Any]:
        """Return the raw data as a dictionary."""
        return {
            "income": [50000.0, 60000.0, 75000.0, 45000.0, 80000.0],
            "age": [25.0, 35.0, 45.0, 30.0, 50.0],
            "experience": [2.0, 8.0, 15.0, 5.0, 20.0],
        }


class TestSklearnPipelineFeatureGroupIntegration:
    """Integration tests for sklearn pipeline feature groups."""

    def test_integration_with_scaling_pipeline(self) -> None:
        """Test integration with mloda using scaling pipeline."""
        # Skip test if sklearn not available
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Create a scaling pipeline feature
        feature = Feature("income__sklearn_pipeline_scaling")

        # Test with mloda API
        results = mloda.run_all(
            [feature],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results) == 1

        # Find the DataFrame with the scaled feature
        scaled_df = None
        for df in results:
            if "income__sklearn_pipeline_scaling" in df.columns:
                scaled_df = df
                break

        assert scaled_df is not None, "DataFrame with scaled features not found"

        # Verify that scaling was applied (mean should be close to 0, std close to 1)
        scaled_values = scaled_df["income__sklearn_pipeline_scaling"]
        assert abs(scaled_values.mean()) < 1e-10, "Scaled values should have mean close to 0"
        assert abs(scaled_values.std() - 1.0) < 0.2, "Scaled values should have std close to 1"

    def test_integration_with_preprocessing_pipeline(self) -> None:
        """Test integration with mloda using preprocessing pipeline."""
        # Skip test if sklearn not available
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Create a preprocessing pipeline feature
        feature = Feature("income__sklearn_pipeline_preprocessing")

        # Test with mloda API
        results = mloda.run_all(
            [feature],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results) == 1

        # Find the DataFrame with the preprocessed feature
        preprocessed_df = None
        for df in results:
            if "income__sklearn_pipeline_preprocessing" in df.columns:
                preprocessed_df = df
                break

        assert preprocessed_df is not None, "DataFrame with preprocessed features not found"

        # Verify that preprocessing was applied (should be scaled after imputation)
        preprocessed_values = preprocessed_df["income__sklearn_pipeline_preprocessing"]
        assert abs(preprocessed_values.mean()) < 1e-10, "Preprocessed values should have mean close to 0"
        assert abs(preprocessed_values.std() - 1.0) < 0.2, "Preprocessed values should have std close to 1"

    def test_integration_with_multiple_features(self) -> None:
        """Test integration with mloda using multiple source features."""
        # Skip test if sklearn not available
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Create a scaling pipeline feature with multiple source features
        feature = Feature("income,age__sklearn_pipeline_scaling")

        # Test with mloda API
        results = mloda.run_all(
            [feature],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results) == 1

        # Check for the result - it should be stored as multiple columns with ~ separator
        result_df = results[0]

        # Look for columns with ~ separator (multiple result columns pattern)
        found_columns = []
        for col in result_df.columns:
            if col.startswith("income,age__sklearn_pipeline_scaling~"):
                found_columns.append(col)

        assert len(found_columns) == 2, (
            f"Expected 2 scaled feature columns, found {len(found_columns)}: {found_columns}"
        )

        # Verify that we have the expected columns
        assert "income,age__sklearn_pipeline_scaling~0" in found_columns
        assert "income,age__sklearn_pipeline_scaling~1" in found_columns

        # Verify that the scaled features have reasonable values (mean close to 0)
        for col in found_columns:
            scaled_values = result_df[col]
            assert abs(scaled_values.mean()) < 1e-10, f"Scaled values in {col} should have mean close to 0"

    def test_integration_with_feature_parser(self) -> None:
        """Test integration with mloda using the feature parser."""
        # Skip test if sklearn not available
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Create a feature using configuration
        f1 = Feature(
            "x",
            Options(
                {
                    SklearnPipelineFeatureGroup.PIPELINE_NAME: "scaling",
                    DefaultOptionKeys.in_features: "income",
                }
            ),
        )

        if f1 is None:
            raise ValueError("Failed to create feature using the parser.")

        # Test with pre-parsed features
        results = mloda.run_all(
            [f1],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results) == 1

        # Find the DataFrame with the scaled feature
        scaled_df = None
        for df in results:
            if "x" in df.columns:
                scaled_df = df
                break

        assert scaled_df is not None, "DataFrame with scaled features not found"

        # Verify that scaling was applied
        scaled_values = scaled_df["x"]
        assert abs(scaled_values.mean()) < 1e-10, "Scaled values should have mean close to 0"

        # Test with mloda parsing the features
        results2 = mloda.run_all(
            [f1],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results2) == 1
        assert results[0].sort_index(axis=1).equals(results2[0].sort_index(axis=1))

    def test_integration_with_custom_pipeline_steps(self) -> None:
        """Test integration with mloda using custom pipeline steps."""
        # Skip test if sklearn not available
        try:
            from sklearn.preprocessing import StandardScaler, MinMaxScaler  # noqa: F401
            from sklearn.pipeline import Pipeline  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Create a feature with custom pipeline steps using frozenset to make it hashable
        # Convert the list of pipeline steps to a frozenset of tuples
        pipeline_steps_list = [
            ("scaler", StandardScaler()),
            ("minmax", MinMaxScaler()),
        ]

        # Convert to frozenset for hashability
        pipeline_steps_frozenset = frozenset(
            (name, type(transformer).__name__) for name, transformer in pipeline_steps_list
        )

        f1 = Feature(
            "x",
            Options(
                {
                    SklearnPipelineFeatureGroup.PIPELINE_STEPS: pipeline_steps_frozenset,
                    SklearnPipelineFeatureGroup.PIPELINE_PARAMS: frozenset(
                        [
                            ("scaler__with_mean", True),
                            ("minmax__feature_range", (0, 1)),
                        ]
                    ),
                    DefaultOptionKeys.in_features: "income",
                }
            ),
        )

        # Test with custom pipeline
        results = mloda.run_all(
            [f1],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results) == 1

        # Find the DataFrame with the transformed feature
        transformed_df = None
        for df in results:
            if "x" in df.columns:
                transformed_df = df
                break

        assert transformed_df is not None, "DataFrame with transformed features not found"

        # Verify that the custom pipeline was applied
        # Since we're using frozenset, the actual pipeline creation will use defaults
        # but we can verify that the feature was created and processed
        transformed_values = transformed_df["x"]
        assert transformed_values is not None, "Transformed values should exist"
        assert len(transformed_values) == 5, "Should have 5 transformed values"

    def test_list_pipeline_steps_option_is_not_fitted_in_place_across_runs(self) -> None:
        """Two runs on one prepared session agree and leave the caller's steps list untouched."""
        try:
            from sklearn.preprocessing import MinMaxScaler, StandardScaler
        except ImportError:
            pytest.skip("scikit-learn not available")

        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )
        scaler, minmax = StandardScaler(), MinMaxScaler()
        steps = [("scaler", scaler), ("minmax", minmax)]
        feature = Feature(
            "x",
            Options(
                {
                    SklearnPipelineFeatureGroup.PIPELINE_STEPS: steps,
                    DefaultOptionKeys.in_features: "income",
                }
            ),
        )

        session = mloda.prepare([feature], compute_frameworks=[PandasDataFrame], plugin_collector=plugin_collector)
        first = session.run()
        second = session.run()

        assert first[0]["x"].tolist() == second[0]["x"].tolist()
        assert len(steps) == 2
        assert steps[0][1] is scaler
        assert steps[1][1] is minmax
        assert not hasattr(scaler, "mean_")
        assert not hasattr(minmax, "scale_")
        assert session.engine is not None
        planned = [
            f.options.get(SklearnPipelineFeatureGroup.PIPELINE_STEPS)
            for step in session.engine.execution_planner
            for f in getattr(getattr(step, "features", None), "features", ())
        ]
        planned_steps = [value for value in planned if value]
        assert planned_steps
        for value in planned_steps:
            assert not any(hasattr(transformer, "n_features_in_") for _, transformer in value)

    def test_integration_artifact_persistence(self) -> None:
        """Test that artifacts are properly persisted and reused."""
        # Skip test if sklearn not available
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Create the same feature twice to test artifact reuse
        feature = Feature("income__sklearn_pipeline_scaling")

        # First run - should create and save artifact
        results1 = mloda.run_all(
            [feature],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        # Second run - should reuse artifact
        results2 = mloda.run_all(
            [feature],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(results1) == 1
        assert len(results2) == 1

        # Results should be identical (artifact was reused)
        df1 = results1[0]
        df2 = results2[0]

        assert "income__sklearn_pipeline_scaling" in df1.columns
        assert "income__sklearn_pipeline_scaling" in df2.columns

        # Values should be identical
        assert df1["income__sklearn_pipeline_scaling"].equals(df2["income__sklearn_pipeline_scaling"])

    @pytest.mark.parametrize(
        "use_custom_path",
        [False, True],
        ids=["default_dir", "custom_path"],
    )
    def test_artifact_persistence_with_storage_paths(self, use_custom_path: bool, tmp_path: Any) -> None:
        """Test artifact persistence with both fallback and custom storage paths following proper mloda lifecycle."""
        # Skip test if sklearn not available
        try:
            import sklearn  # noqa: F401
        except ImportError:
            pytest.skip("scikit-learn not available")

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SklearnPipelineTestDataCreator, SklearnPipelineFeatureGroup}
        )

        # Use tmp_path for isolation - each test gets unique directory
        storage_path = str(tmp_path / "sklearn_artifacts")

        feature_options: dict[str, Any] = {"artifact_storage_path": storage_path} if use_custom_path else {}

        # First run - create feature WITHOUT artifact options (mloda will set artifact_to_save)
        feature1 = Feature("income__sklearn_pipeline_scaling", Options(feature_options))

        api1 = mloda([feature1], [PandasDataFrame], plugin_collector=plugin_collector)
        results1 = api1.run()
        artifacts1 = results1.artifacts

        # Verify we got results and artifacts
        assert len(results1) == 1
        assert len(artifacts1) == 1  # Should be 1 pipeline artifact with unique key
        assert "income__sklearn_pipeline_scaling" in artifacts1

        # Verify artifact file was created in expected location
        from mloda_plugins.feature_group.experimental.sklearn.sklearn_artifact import SklearnArtifact
        from mloda.provider import FeatureSet

        mock_features = FeatureSet()
        mock_features.add(Feature("income__sklearn_pipeline_scaling", Options(feature_options)))

        # Use the new artifact key-based file path method
        artifact_key = "income__sklearn_pipeline_scaling"
        expected_file_path = SklearnArtifact._get_artifact_file_path_for_key(mock_features, artifact_key)

        # Verify the file exists
        assert expected_file_path.exists(), f"Artifact file should exist at {expected_file_path}"

        # Default dir is read at call time: the autouse fixture patches the module attribute
        expected_dir = Path(storage_path) if use_custom_path else sklearn_artifact.default_storage_dir()
        if not use_custom_path:
            assert not Path(storage_path).exists()
        assert list(expected_dir.glob("sklearn_artifact_*.joblib")), f"No artifact file under {expected_dir}"

        # Second run - create feature WITH artifact options (mloda will set artifact_to_load)
        combined_options = {**feature_options, **artifacts1}
        feature2 = Feature("income__sklearn_pipeline_scaling", Options(combined_options))

        api2 = mloda([feature2], [PandasDataFrame], plugin_collector=plugin_collector)
        results2 = api2.run()
        artifacts2 = results2.artifacts

        # Verify results are identical (indicating artifact reuse)
        assert len(results2) == 1
        assert not artifacts2  # No new artifacts should be created

        df1 = results1[0]
        df2 = results2[0]

        assert "income__sklearn_pipeline_scaling" in df1.columns
        assert "income__sklearn_pipeline_scaling" in df2.columns

        # Values should be identical (artifact was reused)
        assert df1["income__sklearn_pipeline_scaling"].equals(df2["income__sklearn_pipeline_scaling"])
        # tmp_path cleanup is handled automatically by pytest

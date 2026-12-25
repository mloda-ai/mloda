"""SklearnArtifact file names for keys that are not safe file names: slashes, very long names."""

from pathlib import Path
from typing import Any

import pytest

from mloda.provider import FeatureSet
from mloda.user import Feature, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.feature_group.experimental.sklearn.encoding.base import EncodingFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.encoding.pandas import PandasEncoding as PandasEncoding
from mloda_plugins.feature_group.experimental.sklearn.pipeline.base import SklearnPipelineFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.pipeline.pandas import (
    PandasSklearnPipeline as PandasSklearnPipeline,
)
from mloda_plugins.feature_group.experimental.sklearn.scaling.base import ScalingFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.scaling.pandas import PandasScaling as PandasScaling
from mloda_plugins.feature_group.experimental.sklearn.sklearn_artifact import SklearnArtifact

from tests.test_plugins.integration_plugins.test_data_creator import ATestDataCreator

LONG_NAME = "speed_" + "x" * 240
LONG_NAME_2 = "speed_" + "x" * 239 + "y"


def _features(tmp_path: Path) -> FeatureSet:
    features = FeatureSet()
    features.add(Feature("file_name_feature", Options({"artifact_storage_path": str(tmp_path)})))
    return features


class TestKeyFileNames:
    @pytest.mark.parametrize(
        "keys",
        [
            ["km/h__standard_scaled", "km_h__standard_scaled", "km%2Fh__standard_scaled"],
            [LONG_NAME + "__standard_scaled", LONG_NAME_2 + "__standard_scaled"],
            ["a\\b", "a b", "a:b", "..", "-", "%h" + "0" * 64],
        ],
        ids=["slash", "long", "other_characters"],
    )
    def test_keys_round_trip_in_distinct_files(self, tmp_path: Path, keys: list[str]) -> None:
        features = _features(tmp_path)
        artifact = {key: {"value": i} for i, key in enumerate(keys)}

        paths = SklearnArtifact.custom_saver(features, artifact)
        assert paths is not None
        assert len(set(paths.values())) == len(keys)
        assert all(Path(path).parent == tmp_path for path in paths.values())
        assert all(len(Path(path).name) <= 255 - 38 for path in paths.values())
        assert SklearnArtifact.custom_loader(features) == artifact
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(Path(path).name for path in paths.values())

    def test_plain_key_keeps_its_readable_file_name(self, tmp_path: Path) -> None:
        paths = SklearnArtifact.custom_saver(_features(tmp_path), {"Sales__standard_scaled": {"value": 1}})
        assert paths is not None
        assert Path(paths["Sales__standard_scaled"]).name == "sklearn_artifact_Sales__standard_scaled.joblib"

    def test_hashed_file_whose_key_does_not_match_its_name_is_skipped(self, tmp_path: Path) -> None:
        features = _features(tmp_path)
        paths = SklearnArtifact.custom_saver(features, {LONG_NAME: {"value": 1}})
        other = SklearnArtifact.custom_saver(features, {LONG_NAME_2: {"value": 2}})
        assert paths is not None and other is not None
        Path(other[LONG_NAME_2]).replace(paths[LONG_NAME])

        assert SklearnArtifact.custom_loader(features) is None


class SpeedDataCreator(ATestDataCreator):
    compute_framework = PandasDataFrame

    @classmethod
    def get_raw_data(cls) -> dict[str, Any]:
        return {
            "km/h": [0.0, 10.0, 20.0, 30.0],
            "km_h": [5.0, 5.0, 5.0, 25.0],
            LONG_NAME: [1.0, 2.0, 3.0, 4.0],
            "unit/kind": ["a", "b", "a", "c"],
        }


@pytest.mark.parametrize(
    "name",
    [
        "km/h__standard_scaled",
        "km_h__standard_scaled",
        LONG_NAME + "__standard_scaled",
        "unit/kind__label_encoded",
        "km/h__sklearn_pipeline_scaling",
    ],
)
def test_train_then_predict_with_the_saved_model(tmp_path: Path, name: str) -> None:
    pytest.importorskip("sklearn")
    plugin_collector = PluginCollector.enabled_feature_groups(
        {SpeedDataCreator, ScalingFeatureGroup, EncodingFeatureGroup, SklearnPipelineFeatureGroup}
    )
    options = {"artifact_storage_path": str(tmp_path)}

    trained = mloda([Feature(name, Options(dict(options)))], [PandasDataFrame], plugin_collector=plugin_collector)
    first = trained.run()
    assert name in first.artifacts

    reused = mloda(
        [Feature(name, Options({**first.artifacts, **options}))], [PandasDataFrame], plugin_collector=plugin_collector
    )
    second = reused.run()
    assert len(second.artifacts) == 0
    assert first[0][name].equals(second[0][name])


def test_two_columns_named_alike_keep_their_own_models(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    plugin_collector = PluginCollector.enabled_feature_groups({SpeedDataCreator, ScalingFeatureGroup})
    options = {"artifact_storage_path": str(tmp_path)}
    names = ["km/h__standard_scaled", "km_h__standard_scaled"]

    first = mloda.run_all(
        [Feature(n, Options(dict(options))) for n in names], [PandasDataFrame], plugin_collector=plugin_collector
    )
    loaded = SklearnArtifact.custom_loader(_features(tmp_path))

    assert loaded is not None
    assert set(names) <= set(loaded)
    means = {n: loaded[n]["fitted_transformer"].mean_[0] for n in names}
    assert means == {"km/h__standard_scaled": 15.0, "km_h__standard_scaled": 10.0}
    assert {c for df in first for c in df.columns} >= set(names)

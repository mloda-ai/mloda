from typing import Any

import pyarrow as pa
import pytest

from mloda.provider import BaseArtifact
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import DataType
from mloda.user import GlobalFilter
from mloda.user import ParallelizationMode
from mloda.user import PluginCollector
from mloda.user import Feature
from mloda.user import Features
from mloda.provider import FeatureSet
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.test_core.test_tooling import MlodaTestRunner, PARALLELIZATION_MODES_ALL


import logging

logger = logging.getLogger(__name__)


class BaseTestArtifactFeature(DataCreatorFeatureGroup):
    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if features.artifact_to_save:
            cls.save_artifact_for_test(features)

        if features.artifact_to_load:
            cls.load_artifact_for_test(features)

        return {cls.get_class_name(): [1, 2, 3]}

    @classmethod
    def save_artifact_for_test(
        cls,
        features: FeatureSet,
    ) -> None:
        if features.artifact_to_save != "BaseTestArtifactFeature":
            raise ValueError("Artifact to save is missing.")
        if features.artifact_to_load is not None:
            raise ValueError(f"Artifact to load is not None: {features.artifact_to_load}")
        if features.save_artifact is not None:
            raise ValueError(f"Saver is not None: {features.save_artifact}")
        features.save_artifact = "DummyArtifact"

    @classmethod
    def load_artifact_for_test(
        cls,
        features: FeatureSet,
    ) -> None:
        if features.artifact_to_load != "BaseTestArtifactFeature":
            raise ValueError("Artifact to load is missing.")
        if features.artifact_to_save is not None:
            raise ValueError(f"Artifact to save is not None: {features.artifact_to_save}")
        if features.save_artifact is not None:
            raise ValueError(f"Saver is not None: {features.save_artifact}")

        if cls.load_artifact(features) != "DummyArtifact":
            raise ValueError("Artifact loading failed.")


class ArtifactTypedFilterFG(DataCreatorFeatureGroup):
    """Artifact group whose filter column sorts before the requested column."""

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"artflt_a_column", "artflt_z_host"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if features.artifact_to_save:
            features.save_artifact = "DummyArtifact"
        return pa.table({"artflt_a_column": ["A", "B"], "artflt_z_host": [1, 2]})


def test_filter_column_of_another_type_does_not_name_the_artifact(flight_server: Any) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("artflt_a_column", data_type=DataType.STRING), "equal", {"value": "A"})

    result = MlodaTestRunner.run_api(
        Features([Feature("artflt_z_host", data_type=DataType.INT64)]),
        compute_frameworks=[PyArrowTable],
        parallelization_modes={ParallelizationMode.SYNC},
        flight_server=flight_server,
        global_filter=global_filter,
        plugin_collector=PluginCollector.enabled_feature_groups({ArtifactTypedFilterFG}),
    )

    assert result.artifacts == {"artflt_z_host": "DummyArtifact"}
    assert [table.to_pydict() for table in result.results] == [{"artflt_z_host": [1]}]


@pytest.mark.parametrize("reverse", [False, True], ids=["host_first", "column_first"])
def test_requested_host_and_filter_column_both_save_their_artifact(reverse: bool, flight_server: Any) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("artflt_a_column", data_type=DataType.STRING), "equal", {"value": "A"})
    requests = [
        Feature("artflt_z_host", data_type=DataType.INT64),
        Feature("artflt_a_column", data_type=DataType.STRING),
    ]

    result = MlodaTestRunner.run_api(
        Features(requests[::-1] if reverse else requests),
        compute_frameworks=[PyArrowTable],
        parallelization_modes={ParallelizationMode.SYNC},
        flight_server=flight_server,
        global_filter=global_filter,
        plugin_collector=PluginCollector.enabled_feature_groups({ArtifactTypedFilterFG}),
    )

    assert result.artifacts == {"artflt_z_host": "DummyArtifact", "artflt_a_column": "DummyArtifact"}
    tables = sorted((table.to_pydict() for table in result.results), key=str)
    assert tables == [{"artflt_a_column": ["A"]}, {"artflt_z_host": [1, 2]}]


@PARALLELIZATION_MODES_ALL
class TestBaseArtifacts:
    def get_features(self, feature_list: list[str], options: dict[str, Any] = {}) -> Features:
        return Features([Feature(name=f_name, options=options, initial_requested_data=True) for f_name in feature_list])

    def test_basic_artifact_feature_save(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        _features = "BaseTestArtifactFeature"

        features = self.get_features([_features])
        result = MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)
        assert result.artifacts == {"BaseTestArtifactFeature": "DummyArtifact"}

    def test_basic_artifact_feature_load(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        _features = "BaseTestArtifactFeature"

        features = self.get_features([_features], options={"BaseTestArtifactFeature": "DummyArtifact"})
        result = MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)
        assert not result.artifacts

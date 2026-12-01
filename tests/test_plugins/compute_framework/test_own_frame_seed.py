"""Own-frame steps start from an isolated seed of their source frame, end to end.

Twins are one replaces_rows() group under two group option sets over the same source.
"""

from typing import Any

import pytest

from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import DataAccessCollection, Feature, FeatureName, Features, Options, ParallelizationMode
from mloda.user import PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame
from tests.test_core.test_tooling.mloda_test_runner import PARALLELIZATION_MODES_SYNC_THREADING, MlodaTestRunner

duckdb = pytest.importorskip("duckdb")
pl = pytest.importorskip("polars")
pd = pytest.importorskip("pandas")


class SeedPandasSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_src"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"seed_src": [1, 2, 3]}


class _PandasTwin(FeatureGroup):
    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PandasDataFrame}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("seed_src", forward_group=False)}

    @staticmethod
    def shift(features: FeatureSet) -> int:
        return int(next(iter(features.features)).options.get("k"))


class SeedInPlaceTwin(_PandasTwin):
    """Changes its input column in place and returns the whole frame."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_twin"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["seed_src"] = data["seed_src"] + cls.shift(features)
        data["seed_twin"] = data["seed_src"]
        return data


class SeedSeriesTwin(_PandasTwin):
    """Returns a bare Series."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_series"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data["seed_src"] + cls.shift(features)


class SeedDuckDBSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_duck_src"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {DuckDBFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"seed_duck_src": [1, 2, 3]}


class SeedDuckDBBareColumn(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_duck_out"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {DuckDBFramework}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("seed_duck_src")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [10, 20, 30]


class SeedPolarsSource(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_lazy_src"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PolarsLazyDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"seed_lazy_src": [1, 2, 3]}


class SeedPolarsBareColumn(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"seed_lazy_out"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PolarsLazyDataFrame}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("seed_lazy_src")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pl.Series("seed_lazy_out", [10, 20, 30])


def _twin(name: str, k: int) -> Feature:
    return Feature(name, options=Options(group={"k": k}))


def _values(frame: Any, column: str) -> list[Any]:
    if hasattr(frame, "collect"):
        frame = frame.collect()
    if hasattr(frame, "to_pydict"):
        return list(frame.to_pydict()[column])
    return list(frame[column])


def _run_pandas(
    features: list[Feature], groups: set[type[FeatureGroup]], modes: set[ParallelizationMode], flight_server: Any
) -> list[Any]:
    return MlodaTestRunner.run_api(
        Features(features),
        compute_frameworks=[PandasDataFrame],
        parallelization_modes=modes,
        flight_server=flight_server,
        plugin_collector=PluginCollector.enabled_feature_groups({SeedPandasSource} | groups),
    ).results


@PARALLELIZATION_MODES_SYNC_THREADING
class TestPandasTwins:
    def test_in_place_changes_stay_in_their_twin(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        for k, expected in ((1, [2, 3, 4]), (2, [3, 4, 5])):
            alone = _run_pandas([_twin("seed_twin", k)], {SeedInPlaceTwin}, modes, flight_server)
            assert [_values(frame, "seed_twin") for frame in alone] == [expected]

        results = _run_pandas(
            [_twin("seed_twin", 1), _twin("seed_twin", 2), Feature("seed_src")],
            {SeedInPlaceTwin},
            modes,
            flight_server,
        )

        twins = [_values(frame, "seed_twin") for frame in results if "seed_twin" in frame.columns]
        assert sorted(twins) == [[2, 3, 4], [3, 4, 5]]
        sources = [_values(frame, "seed_src") for frame in results if "seed_twin" not in frame.columns]
        assert sources == [[1, 2, 3]]

    def test_bare_series_twins_both_succeed(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        results = _run_pandas(
            [_twin("seed_series", 1), _twin("seed_series", 2)], {SeedSeriesTwin}, modes, flight_server
        )

        assert sorted(_values(frame, "seed_series") for frame in results) == [[2, 3, 4], [3, 4, 5]]


class TestBareColumnOwnFrame:
    def test_duckdb_bare_column_succeeds(self) -> None:
        with duckdb.connect() as conn:
            result = mloda.run_all(
                [Feature("seed_duck_out")],
                compute_frameworks=[DuckDBFramework],
                plugin_collector=PluginCollector.enabled_feature_groups({SeedDuckDBSource, SeedDuckDBBareColumn}),
                data_access_collection=DataAccessCollection({"conn": conn}),
                parallelization_modes={ParallelizationMode.SYNC},
            )

            assert [_values(frame, "seed_duck_out") for frame in result] == [[10, 20, 30]]

    def test_lazy_polars_bare_column_succeeds(self) -> None:
        result = mloda.run_all(
            [Feature("seed_lazy_out")],
            compute_frameworks=[PolarsLazyDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({SeedPolarsSource, SeedPolarsBareColumn}),
            parallelization_modes={ParallelizationMode.SYNC},
        )

        assert [_values(frame, "seed_lazy_out") for frame in result] == [[10, 20, 30]]

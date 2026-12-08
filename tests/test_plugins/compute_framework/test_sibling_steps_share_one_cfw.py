"""Sibling feature groups on one parent resolve to a single compute framework instance.
Both outputs must survive when the two steps overlap in time.
"""

import threading
from typing import Any

import pyarrow as pa
import pytest

from mloda.provider import ComputeFramework
from mloda.provider import DataCreatorFeatureGroup
from mloda.provider import FeatureGroup
from mloda.provider import FeatureSet
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.user import GlobalFilter
from mloda.user import Options
from mloda.user import ParallelizationMode
from mloda.user import PluginCollector
from mloda.user import mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers.column_twin_groups import (
    FilterA,
    FilterB,
    FilterCofA,
    FilterEofSrcA,
    FilterSource,
    read_column,
)
from tests.test_core.test_runtime.forced_step_order import by_feature_name, force_step_order
from tests.test_core.test_tooling.mloda_test_runner import MlodaTestRunner

HANDSHAKE_TIMEOUT = 1.0

late_reader_took_input = threading.Event()
early_writer_stored_data = threading.Event()
late_writer_stored_data = threading.Event()


class SharedSiblingParent(DataCreatorFeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [1, 2, 3]}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class SiblingEarlyWriter(FeatureGroup):
    """Stores its frame first, then holds its step open until the sibling has stored too."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name=SharedSiblingParent.get_class_name())}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        late_reader_took_input.wait(HANDSHAKE_TIMEOUT)
        return data.assign(**{cls.get_class_name(): data[SharedSiblingParent.get_class_name()]})

    @classmethod
    def validate_output_features(cls, data: Any, features: FeatureSet) -> None:
        early_writer_stored_data.set()
        late_writer_stored_data.wait(HANDSHAKE_TIMEOUT)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class SiblingLateWriter(FeatureGroup):
    """Takes its input before the sibling writes, then stores its own frame last."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name=SharedSiblingParent.get_class_name())}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        late_reader_took_input.set()
        early_writer_stored_data.wait(HANDSHAKE_TIMEOUT)
        return data.assign(**{cls.get_class_name(): data[SharedSiblingParent.get_class_name()]})

    @classmethod
    def validate_output_features(cls, data: Any, features: FeatureSet) -> None:
        late_writer_stored_data.set()

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


@pytest.fixture(autouse=True)
def reset_handshake() -> None:
    late_reader_took_input.clear()
    early_writer_stored_data.clear()
    late_writer_stored_data.clear()


@pytest.mark.parametrize(
    "modes",
    [
        ({ParallelizationMode.SYNC}),
        ({ParallelizationMode.THREADING}),
    ],
)
class TestSiblingStepsShareOneCfw:
    def test_both_sibling_outputs_survive(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        result = mloda.run_all(
            [
                Feature(name=SiblingEarlyWriter.get_class_name()),
                Feature(name=SiblingLateWriter.get_class_name()),
            ],
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {SharedSiblingParent, SiblingEarlyWriter, SiblingLateWriter}
            ),
            flight_server=flight_server,
            parallelization_modes=modes,
        )

        seen: set[str] = set()
        for res in result:
            seen.update(res.columns)

        assert SiblingEarlyWriter.get_class_name() in seen
        assert SiblingLateWriter.get_class_name() in seen


class ForcedOrderSource(DataCreatorFeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({cls.get_class_name(): [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class ForcedOrderAppender(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name=ForcedOrderSource.get_class_name())}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(cls.get_class_name(), data[ForcedOrderSource.get_class_name()])

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class ForcedOrderGroupA(ForcedOrderAppender):
    pass


class ForcedOrderGroupB(ForcedOrderAppender):
    pass


def _run_forced_order_request(modes: set[ParallelizationMode], flight_server: Any, stream: bool) -> list[Any]:
    global_filter = GlobalFilter()
    global_filter.add_filter(ForcedOrderGroupB.get_class_name(), "min", {"value": 2})
    features = [Feature(name=ForcedOrderGroupA.get_class_name()), Feature(name=ForcedOrderGroupB.get_class_name())]
    plugins = PluginCollector.enabled_feature_groups({ForcedOrderSource, ForcedOrderGroupA, ForcedOrderGroupB})
    if stream:
        return [
            table
            for table in mloda.stream_all(
                features,
                compute_frameworks=["PyArrowTable"],
                plugin_collector=plugins,
                global_filter=global_filter,
                flight_server=flight_server,
                parallelization_modes=modes,
            )
        ]
    return list(
        mloda.run_all(
            features,
            compute_frameworks=["PyArrowTable"],
            plugin_collector=plugins,
            global_filter=global_filter,
            flight_server=flight_server,
            parallelization_modes=modes,
        )
    )


def _rows_by_column(tables: list[Any]) -> dict[str, list[Any]]:
    return {name: table.column(name).to_pylist() for table in tables for name in table.schema.names}


class TestForcedFinishOrderUnderMultiprocessing:
    @pytest.mark.parametrize("stream", [False, True], ids=["run_all", "stream_all"])
    def test_unfiltered_sibling_keeps_its_own_rows(
        self, stream: bool, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name_a = ForcedOrderGroupA.get_class_name()
        name_b = ForcedOrderGroupB.get_class_name()
        modes = {ParallelizationMode.MULTIPROCESSING}
        with force_step_order(monkeypatch, by_feature_name(name_a), by_feature_name(name_b)) as forced:
            actual = _rows_by_column(_run_forced_order_request(modes, flight_server, stream))

        assert actual[name_a] == [1, 2, 3]
        assert actual[name_b] == [2, 3]
        assert forced.held_x_passes > 0
        assert forced.released_without_y
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)


# shape -> (requested names, equal-filters by column, expected rows per requested name)
_FILTER_ORDER_SHAPES: dict[str, tuple[list[str], dict[str, int], list[list[int]]]] = {
    "s1a": (["fa", "fb"], {"fa": 2}, [[2], [1, 2, 3]]),
    "s7": (["fe", "fb"], {"fa": 2}, [[202], [1, 2, 3]]),
    "chain": (["fc_a", "fb"], {"fa": 2, "fc_a": 20}, [[20], [1, 2, 3]]),
}


class TestFilteredStepForcedFinishOrderUnderMultiprocessing:
    @pytest.mark.parametrize("shape", list(_FILTER_ORDER_SHAPES))
    def test_holding_the_filtered_step_keeps_the_sync_rows(
        self, shape: str, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Only fa-held is forceable: the own-frame fa occupies its source frame, so fb is dispatched after fa finishes.
        held, released = "fa", "fb"
        names, filters, expected = _FILTER_ORDER_SHAPES[shape]
        global_filter = GlobalFilter()
        for column, value in filters.items():
            global_filter.add_filter(column, "equal", {"value": value})
        features = [Feature(name=name) for name in names]
        modes = {ParallelizationMode.MULTIPROCESSING}

        with force_step_order(monkeypatch, by_feature_name(held), by_feature_name(released)) as forced:
            results = mloda.run_all(
                features,
                compute_frameworks=["PyArrowTable"],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {FilterSource, FilterA, FilterB, FilterCofA, FilterEofSrcA}
                ),
                global_filter=global_filter,
                flight_server=flight_server,
                parallelization_modes=modes,
            )

        for feature, name, rows in zip(features, names, expected):
            assert read_column(results.frame_for(feature), name) == rows
        assert forced.held_x_passes > 0
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)

"""Own-frame steps start from an isolated seed of their source frame, end to end.

Twins are one group under two group option sets over the same source: replaces_rows() twins already
sit on own frames, appending twins whose input does not take the option are forked onto own frames.
"""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import (
    DataAccessCollection,
    Feature,
    FeatureName,
    Features,
    GlobalFilter,
    Index,
    JoinSpec,
    Link,
    Options,
)
from mloda.user import ParallelizationMode
from mloda.user import PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_framework import IcebergFramework
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame
from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_framework import SqliteFramework, _regexp
from tests.helpers import column_twin_groups as twins
from tests.helpers.column_twin_groups import (
    FILTER_SHAPES,
    FilterA,
    FilterB,
    FilterCofA,
    FilterCofB,
    FilterCrossJoinConsumer,
    FilterDofAB,
    FilterEofSrcA,
    FilterGofAO,
    FilterHopConsumer,
    FilterHopConsumerAside,
    FilterInline,
    FilterJoinConsumer,
    FilterLeftA,
    FilterLeftB,
    FilterLeftKConsumer,
    FilterOfReplace,
    FilterReplace,
    FilterSource,
    TwinAppend,
    TwinAppendExclude,
    TwinAppendSpec,
    TwinArrowSource,
    TwinConsumer,
    TwinHop,
    TwinHopConsumer,
    TwinHopFedJoinReader,
    TwinHopFedJoinReaderConsumer,
    TwinJoinConsumer,
    TwinJoinedInput,
    TwinKeyedReplace,
    TwinKeyedReplaceJoin,
    TwinKeylessReplace,
    TwinKeylessReplaceJoin,
    TwinLeft,
    TwinLeftAppend,
    TwinMixConsumer,
    TwinPandasHop,
    TwinPandasHopConsumer,
    TwinPandasSource,
    TwinPartsGroup,
    TwinReplace,
    TwinReplaceExclude,
    TwinReplaceSpec,
    TwinRight,
    TwinSource,
    context_twin,
    equal_filter,
    filter_features,
    pushed_twin,
    read_column,
    expected as twin_values,
    twin,
    twin_steps,
)
from tests.helpers.frame_records import records_from_frame
from tests.helpers.shared_compute_frameworks import NoFilterEnginePyArrowTable, NoSeedPyArrowTable
from tests.test_core.test_prepare.link_side_paths_probe import HD_DIAMOND_LINK_GROUPS, HD_LINK, HdC
from tests.test_core.test_runtime.forced_step_order import by_feature_name, force_step_order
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

    def test_a_replaces_rows_step_seeded_from_a_filter_owned_frame_reads_the_filtered_rows(self) -> None:
        frames = _run_filtered(PyArrowTable, ["fr", "fb"], {"fa": 2}, {ParallelizationMode.SYNC})

        assert frames[0]["fr"] == [200]
        assert frames[1]["fb"] == [1, 2, 3]


_TWIN_GROUPS: set[type[FeatureGroup]] = {
    TwinSource,
    TwinAppend,
    TwinAppendExclude,
    TwinAppendSpec,
    TwinReplace,
    TwinReplaceExclude,
    TwinReplaceSpec,
    TwinPartsGroup,
    TwinConsumer,
    TwinMixConsumer,
}
_SYNC = ParallelizationMode.SYNC
# forward_group=False refuses pushed twins, so those names run as group twins only.
_NON_FORWARDING_CASES = [
    pytest.param(name, kind, id=f"{shape}_{directive}-{kind}")
    for shape, names in (
        (
            "append",
            (
                ("forward_group_false", "twin_x"),
                ("forward_group_exclude", "twin_xe"),
                ("forward_to_inputs_false", "twin_xs"),
            ),
        ),
        (
            "replace",
            (
                ("forward_group_false", "twin_r"),
                ("forward_group_exclude", "twin_re"),
                ("forward_to_inputs_false", "twin_rs"),
            ),
        ),
    )
    for directive, name in names
    for kind in ("group", "cascade", "propagate")
    if kind == "group" or directive != "forward_group_false"
]
_FORK_CASES = [
    pytest.param(framework, mode, id=f"{framework.__name__}-{mode.name}")
    for framework in (
        PyArrowTable,
        PandasDataFrame,
        PolarsDataFrame,
        PolarsLazyDataFrame,
        PythonDictFramework,
        IcebergFramework,
    )
    for mode in (_SYNC, ParallelizationMode.THREADING)
] + [
    pytest.param(DuckDBFramework, _SYNC, id="DuckDBFramework-SYNC"),
    pytest.param(SqliteFramework, _SYNC, id="SqliteFramework-SYNC"),
]
_JOIN_CASES = [case for case in _FORK_CASES if case.values[0] is not IcebergFramework]  # Iceberg has no merge engine
_FORK_FRAMEWORKS = [
    PyArrowTable,
    PandasDataFrame,
    PolarsDataFrame,
    PolarsLazyDataFrame,
    PythonDictFramework,
    DuckDBFramework,
    SqliteFramework,
    IcebergFramework,
]


@pytest.fixture(autouse=True)
def _reset_source_calls() -> None:
    twins.CALLS.clear()


@contextmanager
def _access(framework: type[ComputeFramework]) -> Iterator[DataAccessCollection | None]:
    if framework is DuckDBFramework:
        with duckdb.connect() as conn:
            yield DataAccessCollection({"conn": conn})
    elif framework is SqliteFramework:
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.create_function("REGEXP", 2, _regexp)
            yield DataAccessCollection({"conn": conn})
    else:
        yield None


def _columns(frame: Any) -> dict[str, list[Any]]:
    records = records_from_frame(frame)
    names = list(records[0]) if records else []
    return {name: [record[name] for record in records] for name in names}


def _run_twins(
    framework: type[ComputeFramework],
    features: list[Feature],
    modes: set[ParallelizationMode],
    flight_server: Any = None,
) -> tuple[int, list[dict[str, list[Any]]]]:
    """Run the features, return the result count and the columns of the frame of each request."""
    with _access(framework) as dac:
        results = mloda.run_all(
            features,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(_TWIN_GROUPS),
            data_access_collection=dac,
            parallelization_modes=modes,
            flight_server=flight_server,
        )
        return len(results), [_columns(results.frame_for(feature)) for feature in features]


def _twin_steps(
    framework: type[ComputeFramework], features: list[Feature], group: type[FeatureGroup]
) -> list[FeatureGroupStep]:
    with _access(framework) as dac:
        return twin_steps(
            features,
            group,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(_TWIN_GROUPS),
            data_access_collection=dac,
            parallelization_modes={_SYNC},
        )


def _mode_step(mode: str, name: str = "twin_x") -> Any:
    return lambda step: (
        name in step.features.get_all_names() and any(f.options.get("mode") == mode for f in step.features.features)
    )


def _forked_join_run(framework: type[ComputeFramework]) -> tuple[list[FeatureGroupStep], Any, list[Feature]]:
    index = Index(("idx",))
    features = [twin("twin_lx", "a"), twin("twin_lx", "b"), twin("twin_jx", "c")]
    arguments: dict[str, Any] = {
        "compute_frameworks": [framework],
        "plugin_collector": PluginCollector.enabled_feature_groups(
            {TwinLeft, TwinRight, TwinLeftAppend, TwinJoinedInput}
        ),
        "links": {Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index))},
        "parallelization_modes": {_SYNC},
    }
    steps = twin_steps(features, TwinLeftAppend, **arguments)
    return steps, mloda.run_all(features, **arguments), features


_KINDS = pytest.mark.parametrize("kind", ["group", "split_context"])


def _twin_of(kind: str, name: str, mode: str) -> Feature:
    """The twin as a group option ('group') or as a marked context key ('split_context')."""
    return twin(name, mode) if kind == "group" else context_twin(name, mode)


class TestForkedTwins:
    @_KINDS
    @pytest.mark.parametrize(("framework", "mode"), _FORK_CASES)
    def test_two_twins_return_the_frames_a_single_request_returns(
        self, framework: type[ComputeFramework], mode: ParallelizationMode, kind: str
    ) -> None:
        modes = {mode}
        _, (alone_a,) = _run_twins(framework, [_twin_of(kind, "twin_x", "a")], modes)
        _, (alone_b,) = _run_twins(framework, [_twin_of(kind, "twin_x", "b")], modes)
        twins.CALLS.clear()

        count, (frame_a, frame_b) = _run_twins(
            framework, [_twin_of(kind, "twin_x", "a"), _twin_of(kind, "twin_x", "b")], modes
        )

        assert count == 2
        assert frame_a == alone_a
        assert frame_b == alone_b
        assert frame_a["twin_x"] == twin_values("a")
        assert frame_b["twin_x"] == twin_values("b")
        assert len(twins.CALLS) == 1

    @pytest.mark.parametrize("framework", _FORK_FRAMEWORKS)
    def test_twin_steps_are_own_frame_steps(self, framework: type[ComputeFramework]) -> None:
        steps = _twin_steps(framework, [twin("twin_x", "a"), twin("twin_x", "b")], TwinAppend)

        assert len(steps) == 2
        assert all(step.own_frame for step in steps)
        assert all(step.own_frame_reason == "twin" for step in steps)

    @_KINDS
    @pytest.mark.parametrize(
        "framework", [PyArrowTable, PandasDataFrame, PolarsDataFrame, PythonDictFramework], ids=lambda f: f.__name__
    )
    def test_forced_failing_order_keeps_the_values_under_multiprocessing(
        self, framework: type[ComputeFramework], kind: str, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}

        with force_step_order(monkeypatch, _mode_step("b"), _mode_step("a")):
            count, (frame_a, frame_b) = _run_twins(
                framework, [_twin_of(kind, "twin_x", "a"), _twin_of(kind, "twin_x", "b")], modes, flight_server
            )

        assert count == 2
        assert frame_a["twin_x"] == twin_values("a")
        assert frame_b["twin_x"] == twin_values("b")
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)

    @pytest.mark.parametrize(("name", "request_kind"), _NON_FORWARDING_CASES)
    def test_every_non_forwarding_directive_forks(self, name: str, request_kind: str) -> None:
        if request_kind == "group":
            features = [twin(name, "a"), twin(name, "b")]
        else:
            features = [pushed_twin(name, "a", request_kind), pushed_twin(name, "b", request_kind)]

        count, (frame_a, frame_b) = _run_twins(PyArrowTable, features, {_SYNC})

        assert count == 2
        assert frame_a[name] == twin_values("a")
        assert frame_b[name] == twin_values("b")
        assert len(twins.CALLS) == (1 if request_kind == "group" else 2)

    def test_whole_next_to_part_forks_with_right_values(self) -> None:
        whole = Feature("twin_w", Options(group={"policy": "raise"}))
        part = Feature("twin_w~part", Options(group={"policy": "flag"}))

        count, (whole_frame, part_frame) = _run_twins(PyArrowTable, [whole, part], {_SYNC})

        assert count == 2
        assert whole_frame["twin_w"] == [f"whole[raise]{v}" for v in twins.SOURCE_VALUES]
        assert part_frame["twin_w~part"] == [f"part[flag]{v}" for v in twins.SOURCE_VALUES]
        assert len(twins.CALLS) == 1

    def test_many_twins_fork_with_one_source_call(self) -> None:
        n_twins = 25
        features = [twin("twin_x", f"m{i}") for i in range(n_twins)]

        count, frames = _run_twins(PyArrowTable, features, {_SYNC})

        assert count == n_twins
        assert [frame["twin_x"] for frame in frames] == [twin_values(f"m{i}") for i in range(n_twins)]
        assert len(twins.CALLS) == 1

    def test_forked_step_holding_a_non_twin_feature_returns_it_right(self) -> None:
        _, (alone,) = _run_twins(PyArrowTable, [twin("twin_x", "a")], {_SYNC})
        features = [twin("twin_x", "a"), twin("twin_y", "a"), twin("twin_x", "b")]

        count, (x_a, y_a, x_b) = _run_twins(PyArrowTable, features, {_SYNC})

        assert count == 2
        assert x_a["twin_x"] == twin_values("a")
        assert y_a["twin_y"] == twin_values("a")
        assert x_b["twin_x"] == twin_values("b")
        assert list(x_b) == list(alone)

    @pytest.mark.parametrize("framework", [PyArrowTable, PandasDataFrame], ids=lambda f: f.__name__)
    def test_direct_twins_fork_next_to_an_unrelated_join(self, framework: type[ComputeFramework]) -> None:
        steps, results, features = _forked_join_run(framework)

        assert len(steps) == 2
        assert all(step.own_frame for step in steps)
        assert read_column(results.frame_for(features[0]), "twin_lx") == twin_values("a")
        assert read_column(results.frame_for(features[1]), "twin_lx") == twin_values("b")


def _results_in_order(
    framework: type[ComputeFramework], features: list[Feature], via: str
) -> tuple[list[dict[str, list[Any]]], Any]:
    """Run via run_all or prepare().run(); return the columns of each result in list order, and the RunResult."""
    with _access(framework) as dac:
        arguments: dict[str, Any] = {
            "compute_frameworks": [framework],
            "plugin_collector": PluginCollector.enabled_feature_groups(_TWIN_GROUPS),
            "data_access_collection": dac,
            "parallelization_modes": {_SYNC},
        }
        if via == "run_all":
            results = mloda.run_all(features, **arguments)
        else:
            results = mloda.prepare(features, **arguments).run()
        return [_columns(frame) for frame in results], results


_VIA = pytest.mark.parametrize("via", ["run_all", "prepare_run"])


class TestForkedTwinOrder:
    @_VIA
    @_KINDS
    @pytest.mark.parametrize(
        "framework", [PyArrowTable, PandasDataFrame, PythonDictFramework], ids=lambda f: f.__name__
    )
    def test_reversed_request_order_is_kept(self, framework: type[ComputeFramework], via: str, kind: str) -> None:
        features = [_twin_of(kind, "twin_x", "b"), _twin_of(kind, "twin_x", "a")]

        columns, results = _results_in_order(framework, features, via)

        assert [c["twin_x"] for c in columns] == [twin_values("b"), twin_values("a")]
        assert [_columns(frame)["twin_x"] for _, frame in results.frames()] == [twin_values("b"), twin_values("a")]
        assert _columns(results.frame_for(features[0]))["twin_x"] == twin_values("b")
        assert _columns(results.frame_for(features[1]))["twin_x"] == twin_values("a")

    @_VIA
    def test_option_values_are_not_sorted_as_text(self, via: str) -> None:
        modes = ["10", "9", "100"]

        columns, results = _results_in_order(PyArrowTable, [twin("twin_x", m) for m in modes], via)

        assert [c["twin_x"] for c in columns] == [twin_values(m) for m in modes]
        assert [_columns(frame)["twin_x"] for _, frame in results.frames()] == [twin_values(m) for m in modes]

    @_VIA
    @pytest.mark.parametrize("whole_first", [True, False])
    def test_whole_and_part_follow_the_request_not_the_name(self, via: str, whole_first: bool) -> None:
        whole = Feature("twin_w", Options(group={"policy": "raise"}))
        part = Feature("twin_w~part", Options(group={"policy": "flag"}))
        features = [whole, part] if whole_first else [part, whole]

        columns, results = _results_in_order(PyArrowTable, features, via)

        assert ["twin_w" in c for c in columns] == [whole_first, not whole_first]
        assert "twin_w" not in _columns(results.frame_for(part))
        assert "twin_w" in _columns(results.frame_for(whole))

    @_VIA
    @_KINDS
    def test_a_non_twin_result_keeps_its_plan_position(self, via: str, kind: str) -> None:
        features = [
            twin("twin_y", "c"),
            _twin_of(kind, "twin_x", "b"),
            Feature("twin_other"),
            _twin_of(kind, "twin_x", "a"),
        ]

        columns, results = _results_in_order(PyArrowTable, features, via)

        steps = [step for step, _ in results.frames()]
        plan_index = {step.step_uuid: i for i, step in enumerate(results.plan)}
        by_plan = sorted(steps, key=lambda step: plan_index[step.step_uuid])
        for name in ("twin_other", "twin_y"):
            at = next(i for i, step in enumerate(steps) if name in step.requested_feature_names)
            assert at == next(i for i, step in enumerate(by_plan) if name in step.requested_feature_names)
        assert "twin_y" not in steps[0].requested_feature_names
        assert [c["twin_x"] for c in columns if "twin_x" in c] == [twin_values("b"), twin_values("a")]
        assert [_columns(frame) for _, frame in results.frames()] == columns
        assert _columns(results.frame_for(features[0]))["twin_y"] == twin_values("c")
        assert _columns(results.frame_for(features[1]))["twin_x"] == twin_values("b")
        assert "twin_other" in _columns(results.frame_for(features[2]))
        assert _columns(results.frame_for(features[3]))["twin_x"] == twin_values("a")


def _doubled(mode: str) -> list[str]:
    return [f"{mode}{v}" for v in twin_values(mode)]


_CONSUMER_NAMES = {"twin_c", "twin_c2", "twin_zc", "twin_j", "twin_hc", "twin_phc", "twin_mix"}


def _wanted(name: str, mode: str) -> list[str]:
    return _doubled(mode) if name in _CONSUMER_NAMES else twin_values(mode)


_CONSUMER_SHAPES: dict[str, list[tuple[str, str]]] = {
    "c2": [("twin_c", "a"), ("twin_x", "b")],
    "c2r": [("twin_x", "a"), ("twin_c", "b")],
    "c4": [("twin_c", "a"), ("twin_c2", "b")],
    "c4t": [("twin_c", "a"), ("twin_c", "b")],
    "c6": [("twin_x", "a"), ("twin_x", "b"), ("twin_c", "a")],
    "mix": [("twin_mix", "a"), ("twin_x", "b")],
}


_PROCESS_FRAMEWORKS = [PandasDataFrame, PolarsDataFrame, PythonDictFramework]


def _requests(shape: dict[str, list[tuple[str, str]]], key: str) -> list[Feature]:
    return [twin(name, mode) for name, mode in shape[key]]


class TestForkedConsumers:
    @pytest.mark.parametrize("shape", list(_CONSUMER_SHAPES))
    @pytest.mark.parametrize(("framework", "mode"), _FORK_CASES)
    def test_each_request_returns_the_frame_it_returns_alone(
        self, shape: str, framework: type[ComputeFramework], mode: ParallelizationMode
    ) -> None:
        features = _requests(_CONSUMER_SHAPES, shape)
        alone = [_run_twins(framework, [feature], {mode})[1][0] for feature in features]
        twins.CALLS.clear()

        _, frames = _run_twins(framework, features, {mode})

        for (name, twin_mode), frame, single in zip(_CONSUMER_SHAPES[shape], frames, alone):
            assert frame[name] == _wanted(name, twin_mode)
            assert {key: frame.get(key) for key in single} == single
        assert len(twins.CALLS) == 1

    @pytest.mark.parametrize(
        "framework", [PyArrowTable, PandasDataFrame, PythonDictFramework], ids=lambda f: f.__name__
    )
    @pytest.mark.parametrize("shape", ["c2", "c4t"])
    @pytest.mark.parametrize("directive", ["cascade", "propagate"])
    def test_context_pushed_by_consumers_forks_the_input_with_right_values(
        self, directive: str, shape: str, framework: type[ComputeFramework]
    ) -> None:
        requests = {
            "c2": [pushed_twin("twin_c", "a", directive), context_twin("twin_x", "b", marked=False)],
            "c4t": [pushed_twin("twin_c", "a", directive), pushed_twin("twin_c", "b", directive)],
        }[shape]

        _, frames = _run_twins(framework, requests, {_SYNC})

        for feature, frame in zip(requests, frames):
            name, mode = str(feature.name), str(feature.options.get("mode"))
            assert frame[name] == _wanted(name, mode)
        assert len(twins.CALLS) == 1
        if shape == "c4t":
            with _access(framework) as dac:
                plan = mloda.run_all(
                    requests,
                    compute_frameworks=[framework],
                    plugin_collector=PluginCollector.enabled_feature_groups(_TWIN_GROUPS),
                    data_access_collection=dac,
                    parallelization_modes={_SYNC},
                ).plan
            keys = [s.twin_key for s in plan if s.step_kind == "compute" and "twin_c" in s.requested_feature_names]
            assert len(keys) == 2
            assert keys[0] != keys[1]

    def test_a_consumer_name_sorting_after_the_twin_forks_right(self) -> None:
        features = [twin("twin_zc", "a"), twin("twin_zc", "b")]

        _, (frame_a, frame_b) = _run_twins(PyArrowTable, features, {_SYNC})

        assert frame_a["twin_zc"] == _doubled("a")
        assert frame_b["twin_zc"] == _doubled("b")
        assert len(twins.CALLS) == 1

    @pytest.mark.parametrize(
        ("shape", "framework"),
        [(shape, PyArrowTable) for shape in _CONSUMER_SHAPES]
        + [(shape, framework) for shape in ("c2", "c2r", "c4t") for framework in _PROCESS_FRAMEWORKS],
        ids=lambda value: value if isinstance(value, str) else value.__name__,
    )
    def test_forced_failing_order_keeps_the_values_under_multiprocessing(
        self, shape: str, framework: type[ComputeFramework], flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}
        features = _requests(_CONSUMER_SHAPES, shape)

        with force_step_order(monkeypatch, _mode_step("b"), _mode_step("a")):
            _, frames = _run_twins(framework, features, modes, flight_server)

        for (name, twin_mode), frame in zip(_CONSUMER_SHAPES[shape], frames):
            assert frame[name] == _wanted(name, twin_mode)
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)


_JOIN_GROUPS: set[type[FeatureGroup]] = {TwinLeft, TwinRight, TwinLeftAppend, TwinJoinConsumer}
_JOIN_SHAPES: dict[str, list[tuple[str, str]]] = {
    "j2": [("twin_j", "a"), ("twin_j", "b")],
    "j4": [("twin_j", "a"), ("twin_lx", "b")],
    "j5": [("twin_lx", "a"), ("twin_lx", "b"), ("twin_j", "a")],
}


def _join_link(kind: str, on: str = "twin_group") -> Link:
    """The Link names the twin group TwinLeftAppend or, with on="ancestor", the group TwinLeft it is seeded from."""
    index = Index(("idx",))
    left = TwinLeftAppend if on == "twin_group" else TwinLeft
    if kind == "inner":
        return Link.inner(JoinSpec(left, index), JoinSpec(TwinRight, index))
    return Link.asof(
        JoinSpec(left, index),
        JoinSpec(TwinRight, index),
        left_time_column="t",
        right_time_column="t",
        tolerance=timedelta(hours=2),
    )


def _run_join(
    framework: type[ComputeFramework],
    shape: str,
    kind: str,
    modes: set[ParallelizationMode],
    flight_server: Any = None,
    on: str = "twin_group",
) -> list[dict[str, list[Any]]]:
    """Run the shape with the Link on the twin group or its ancestor; return the columns of each request's frame."""
    features = _requests(_JOIN_SHAPES, shape)
    with _access(framework) as dac:
        results = mloda.run_all(
            features,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(_JOIN_GROUPS),
            links={_join_link(kind, on)},
            data_access_collection=dac,
            parallelization_modes=modes,
            flight_server=flight_server,
        )
        return [_columns(results.frame_for(feature)) for feature in features]


def _assert_join_frames(shape: str, frames: list[dict[str, list[Any]]]) -> None:
    for (name, mode), frame in zip(_JOIN_SHAPES[shape], frames):
        assert set(frame[name]) == set(_wanted(name, mode))


class TestForkedJoinConsumers:
    @pytest.mark.parametrize("on", ["twin_group", "ancestor"])
    @pytest.mark.parametrize("kind", ["inner", "asof"])
    @pytest.mark.parametrize(("framework", "mode"), _JOIN_CASES)
    def test_a_join_consumer_of_one_twin_next_to_a_direct_twin(
        self, framework: type[ComputeFramework], mode: ParallelizationMode, kind: str, on: str
    ) -> None:
        frames = _run_join(framework, "j4", kind, {mode}, on=on)

        _assert_join_frames("j4", frames)
        assert sorted(twins.CALLS) == ["twin_lsrc", "twin_rother"]

    @pytest.mark.parametrize("kind", ["inner", "asof"])
    @pytest.mark.parametrize("shape", ["j2", "j5"])
    @pytest.mark.parametrize("framework", [PyArrowTable, PandasDataFrame], ids=lambda f: f.__name__)
    def test_join_consumer_twins_and_a_direct_pair_with_a_consumer(
        self, framework: type[ComputeFramework], shape: str, kind: str
    ) -> None:
        frames = _run_join(framework, shape, kind, {_SYNC})

        _assert_join_frames(shape, frames)
        assert sorted(twins.CALLS) == ["twin_lsrc", "twin_rother"]

    @pytest.mark.parametrize("on", ["twin_group", "ancestor"])
    @pytest.mark.parametrize(
        ("kind", "framework"),
        [("inner", PyArrowTable), ("inner", PythonDictFramework), ("asof", PyArrowTable)],
        ids=lambda value: value if isinstance(value, str) else value.__name__,
    )
    def test_forced_failing_order_keeps_the_values_under_multiprocessing(
        self, kind: str, framework: type[ComputeFramework], on: str, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}

        with force_step_order(monkeypatch, _mode_step("b", "twin_lx"), _mode_step("a", "twin_lx")):
            frames = _run_join(framework, "j4", kind, modes, flight_server, on=on)

        _assert_join_frames("j4", frames)
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)


@dataclass(frozen=True)
class _HopSet:
    groups: set[type[FeatureGroup]]
    twin: str
    consumer: str
    here: str
    other: str


_HOP_SETS = {
    "source_on_pyarrow": _HopSet(
        {TwinArrowSource, TwinHop, TwinHopConsumer}, "twin_h", "twin_hc", "PyArrowTable", "PandasDataFrame"
    ),
    "source_on_pandas": _HopSet(
        {TwinPandasSource, TwinPandasHop, TwinPandasHopConsumer},
        "twin_ph",
        "twin_phc",
        "PandasDataFrame",
        "PyArrowTable",
    ),
}
_HOP_SOURCES = {"source_on_pyarrow": "twin_asrc", "source_on_pandas": "twin_psrc"}
_HOP_SHAPES: dict[str, list[tuple[str, str, str]]] = {
    "h0": [("twin", "a", "other"), ("twin", "b", "other")],
    "h1": [("twin", "a", "here"), ("twin", "b", "other")],
    "h1r": [("twin", "a", "other"), ("twin", "b", "here")],
    "h2": [("consumer", "a", ""), ("twin", "b", "here")],
    "h3": [("twin", "a", "here"), ("twin", "b", "here"), ("consumer", "a", "")],
}


_HOP_CONTEXT_SHAPES = ["h0", "h1", "h1r"]  # direct twins only; a consumer would need a pushed key
# h0 pins both copies to one framework: an engine refusal or a duplicate request
_HOP_TWO_FRAMEWORK_SHAPES = ["h1", "h1r"]


def _hop_features(spec: _HopSet, shape: str, kind: str = "group") -> list[Feature]:
    """kind: group, split_context, plain_context or identical (every twin gets mode "a")."""
    features: list[Feature] = []
    for request, mode, where in _HOP_SHAPES[shape]:
        if request == "consumer":
            features.append(twin(spec.consumer, mode))
        else:
            framework = spec.here if where == "here" else spec.other
            if kind == "identical":
                mode = "a"
            as_context = kind in ("split_context", "plain_context")
            options = Options(context={"mode": mode}) if as_context else Options(group={"mode": mode})
            keys = {"mode"} if kind == "split_context" else set()
            features.append(Feature(spec.twin, options, compute_framework=framework, split_context_keys=keys))
    return features


def _run_hop(
    hop_set: str, shape: str, modes: set[ParallelizationMode], flight_server: Any = None, kind: str = "group"
) -> list[tuple[str, str, list[Any]]]:
    """Run the shape; return (name, mode, column) per request."""
    spec = _HOP_SETS[hop_set]
    features = _hop_features(spec, shape, kind)
    named = [(str(f.name), str(f.options.get("mode"))) for f in features]
    results = mloda.run_all(
        features,
        compute_frameworks=[PyArrowTable, PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups(spec.groups),
        parallelization_modes=modes,
        flight_server=flight_server,
    )
    return [(name, mode, read_column(results.frame_for(f), name)) for f, (name, mode) in zip(features, named)]


def _assert_hop_values(columns: list[tuple[str, str, list[Any]]]) -> None:
    for name, mode, column in columns:
        assert column == _wanted(name, mode)


class TestForkedTwinsOverAHop:
    @pytest.mark.parametrize("mode", [_SYNC, ParallelizationMode.THREADING], ids=lambda m: m.name)
    @pytest.mark.parametrize(
        ("kind", "shape"),
        [("group", shape) for shape in _HOP_SHAPES]
        + [("split_context", shape) for shape in _HOP_CONTEXT_SHAPES]
        + [("plain_context", shape) for shape in _HOP_TWO_FRAMEWORK_SHAPES]
        + [("identical", shape) for shape in _HOP_TWO_FRAMEWORK_SHAPES],
        ids=lambda v: str(v),
    )
    @pytest.mark.parametrize("hop_set", list(_HOP_SETS))
    def test_forked_twins_across_a_hop_keep_their_values(
        self, hop_set: str, kind: str, shape: str, mode: ParallelizationMode
    ) -> None:
        columns = _run_hop(hop_set, shape, {mode}, kind=kind)

        _assert_hop_values(columns)
        assert twins.CALLS == [_HOP_SOURCES[hop_set]]

    @pytest.mark.parametrize("shape", ["h0", "h1"])
    @pytest.mark.parametrize("hop_set", list(_HOP_SETS))
    def test_hop_twins_are_own_frame_steps(self, hop_set: str, shape: str) -> None:
        spec = _HOP_SETS[hop_set]
        features = _hop_features(spec, shape)

        steps = twin_steps(
            features,
            TwinPandasHop if spec.twin == "twin_ph" else TwinHop,
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups(spec.groups),
            parallelization_modes={_SYNC},
        )

        assert len(steps) == 2
        assert all(step.own_frame for step in steps)

    @pytest.mark.parametrize("shape", ["h1", "h3"])
    @pytest.mark.parametrize("hop_set", list(_HOP_SETS))
    def test_forced_failing_order_keeps_the_values_under_multiprocessing(
        self, hop_set: str, shape: str, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}
        name = _HOP_SETS[hop_set].twin

        with force_step_order(monkeypatch, _mode_step("b", name), _mode_step("a", name)):
            columns = _run_hop(hop_set, shape, modes, flight_server)

        _assert_hop_values(columns)
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)


class TestForkedTwinsOfAHopFedJoinReader:
    """Twins of a PyArrow join reader that a pandas hop also feeds fork onto own frames."""

    _GROUPS = (HD_DIAMOND_LINK_GROUPS - {HdC}) | {TwinHopFedJoinReader, TwinHopFedJoinReaderConsumer}

    def _arguments(self, modes: set[ParallelizationMode]) -> dict[str, Any]:
        return {
            "compute_frameworks": [PyArrowTable, PandasDataFrame],
            "links": {HD_LINK},
            "plugin_collector": PluginCollector.enabled_feature_groups(self._GROUPS),
            "parallelization_modes": modes,
        }

    def _assert_values(self, name: str, depth: int, modes: set[ParallelizationMode], flight_server: Any = None) -> None:
        features = [twin(name, "a"), twin(name, "b")]

        results = mloda.run_all(features, flight_server=flight_server, **self._arguments(modes))

        assert read_column(results.frame_for(features[0]), name) == [f"{'a' * depth}{v}" for v in (11, 22, 33)]
        assert read_column(results.frame_for(features[1]), name) == [f"{'b' * depth}{v}" for v in (11, 22, 33)]

    @pytest.mark.parametrize("name, depth", [("hd_ct", 1), ("hd_cc", 2)], ids=["reader", "consumer"])
    @pytest.mark.parametrize("mode", [_SYNC, ParallelizationMode.THREADING], ids=lambda m: m.name)
    def test_forked_twins_keep_their_values(self, name: str, depth: int, mode: ParallelizationMode) -> None:
        self._assert_values(name, depth, {mode})

    @pytest.mark.parametrize("name, depth", [("hd_ct", 1), ("hd_cc", 2)], ids=["reader", "consumer"])
    def test_forked_twins_keep_their_values_under_multiprocessing(
        self, name: str, depth: int, flight_server: Any
    ) -> None:
        modes = {ParallelizationMode.MULTIPROCESSING}

        self._assert_values(name, depth, modes, flight_server)

        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)

    @pytest.mark.parametrize(
        "name, group",
        [("hd_ct", TwinHopFedJoinReader), ("hd_cc", TwinHopFedJoinReaderConsumer)],
        ids=["reader", "consumer"],
    )
    def test_twins_are_own_frame_steps(self, name: str, group: type[FeatureGroup]) -> None:
        features = [twin(name, "a"), twin(name, "b")]

        steps = twin_steps(features, group, **self._arguments({_SYNC}))

        assert len(steps) == 2
        assert all(step.own_frame for step in steps)


_FILTER_GROUPS: set[type[FeatureGroup]] = {
    FilterSource,
    FilterA,
    FilterB,
    FilterInline,
    FilterCofA,
    FilterCofB,
    FilterDofAB,
    FilterEofSrcA,
    FilterReplace,
    FilterOfReplace,
    FilterGofAO,
    FilterHopConsumer,
    FilterHopConsumerAside,
}
# Iceberg keeps final_filters() False, so it does not fork by filter.
_FILTER_CASES = [case for case in _FORK_CASES if case.values[0] is not IcebergFramework]
_BASIC_FILTER_CASES = [case for case in _FILTER_CASES if case.values[0] in (PyArrowTable, PandasDataFrame)]
_FULL_FILTER_SHAPES = ["s1a", "s1b", "s7", "s8", "chain"]
_BASIC_FILTER_SHAPES = [shape for shape in FILTER_SHAPES if shape not in _FULL_FILTER_SHAPES]


def _run_filtered(
    framework: type[ComputeFramework],
    names: list[str],
    filters: dict[str, int],
    modes: set[ParallelizationMode],
    flight_server: Any = None,
) -> list[dict[str, list[Any]]]:
    """Run the names under equal-filters; return the columns of each request's frame."""
    features = filter_features(names)
    with _access(framework) as dac:
        results = mloda.run_all(
            features,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
            data_access_collection=dac,
            parallelization_modes=modes,
            global_filter=equal_filter(filters),
            flight_server=flight_server,
        )
        return [_columns(results.frame_for(feature)) for feature in features]


def _filter_steps(
    names: list[str],
    filters: dict[str, int],
    framework: type[ComputeFramework] = PyArrowTable,
    group: type[FeatureGroup] = FeatureGroup,
) -> list[FeatureGroupStep]:
    return twin_steps(
        filter_features(names),
        group,
        compute_frameworks=[framework],
        plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
        global_filter=equal_filter(filters),
        parallelization_modes={_SYNC},
    )


def _step_of(steps: list[FeatureGroupStep], group: type[FeatureGroup]) -> FeatureGroupStep:
    (found,) = [step for step in steps if step.feature_group is group]
    return found


def _assert_shape(shape: str, frames: list[dict[str, list[Any]]]) -> None:
    names, _, expected = FILTER_SHAPES[shape]
    for name, frame, rows in zip(names, frames, expected):
        assert frame[name] == rows, name
    assert len(twins.CALLS) == 1


class TestFilteredStepOwnsItsFrame:
    @pytest.mark.parametrize("shape", _FULL_FILTER_SHAPES)
    @pytest.mark.parametrize(("framework", "mode"), _FILTER_CASES)
    def test_rows_per_request_on_every_framework(
        self, shape: str, framework: type[ComputeFramework], mode: ParallelizationMode
    ) -> None:
        frames = _run_filtered(framework, FILTER_SHAPES[shape][0], FILTER_SHAPES[shape][1], {mode})

        _assert_shape(shape, frames)

    @pytest.mark.parametrize("shape", _BASIC_FILTER_SHAPES)
    @pytest.mark.parametrize(("framework", "mode"), _BASIC_FILTER_CASES)
    def test_rows_per_request_on_pyarrow_and_pandas(
        self, shape: str, framework: type[ComputeFramework], mode: ParallelizationMode
    ) -> None:
        frames = _run_filtered(framework, FILTER_SHAPES[shape][0], FILTER_SHAPES[shape][1], {mode})

        _assert_shape(shape, frames)

    def test_a_filtered_step_owns_its_frame_and_its_sibling_does_not(self) -> None:
        steps = _filter_steps(["fa", "fb"], {"fa": 2})

        filtered, sibling = _step_of(steps, FilterA), _step_of(steps, FilterB)
        assert filtered.own_frame
        assert filtered.own_frame_reason == "filter"
        assert not sibling.own_frame
        assert sibling.own_frame_reason is None

    @pytest.mark.parametrize(
        ("names", "filters"),
        [
            pytest.param(["fa", "fb"], {"fsrc": 2}, id="filter_on_the_root"),
            pytest.param(["fa", "fb"], {"fc_b": 20}, id="filter_on_an_unrequested_step"),
            pytest.param(["fa"], {"fb": 2}, id="filter_on_a_step_not_in_the_plan"),
        ],
    )
    def test_a_filter_that_does_not_cut_a_derived_step_forks_nothing(
        self, names: list[str], filters: dict[str, int]
    ) -> None:
        steps = _filter_steps(names, filters)

        assert steps
        assert not any(step.own_frame for step in steps)

    def test_a_group_declaring_final_filters_false_keeps_sharing_the_frame_and_all_rows(self) -> None:
        steps = _filter_steps(["fi", "fb"], {"fi": 2})
        assert not any(step.own_frame for step in steps)

        frames = _run_filtered(PyArrowTable, ["fi", "fb"], {"fi": 2}, {_SYNC})

        assert frames[0]["fi"] == [1, 2, 3]
        assert frames[1]["fb"] == [1, 2, 3]

    def test_a_framework_without_a_filter_engine_plans_without_a_fork(self) -> None:
        steps = _filter_steps(["fa", "fb"], {"fa": 2}, NoFilterEnginePyArrowTable)

        assert steps
        assert not any(step.own_frame for step in steps)

    @pytest.mark.parametrize("filters", [{"fr": 200}, {}], ids=["filtered", "unfiltered"])
    def test_replaces_rows_wins_over_filter_as_the_reason(self, filters: dict[str, int]) -> None:
        steps = _filter_steps(["fr"], filters)

        assert _step_of(steps, FilterReplace).own_frame_reason == "replaces_rows"

    def test_a_filtered_step_on_a_framework_without_a_seed_forks_by_filter(self) -> None:
        steps = _filter_steps(["fa", "fb"], {"fa": 2}, NoSeedPyArrowTable)
        frames = _run_filtered(NoSeedPyArrowTable, ["fa", "fb"], {"fa": 2}, {_SYNC})

        assert _step_of(steps, FilterA).own_frame_reason == "filter"
        assert frames[0]["fa"] == [2]
        assert frames[1]["fb"] == [1, 2, 3]

    def test_a_filtered_twin_keeps_the_filter_reason(self) -> None:
        features = [twin("twin_x", "a"), twin("twin_x", "b")]
        global_filter = GlobalFilter()
        global_filter.add_filter("twin_x", "equal", {"value": "a2"})

        steps = twin_steps(
            features,
            TwinAppend,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(_TWIN_GROUPS),
            global_filter=global_filter,
            parallelization_modes={_SYNC},
        )

        assert len(steps) == 2
        assert all(step.own_frame_reason == "filter" for step in steps)

    def test_the_consumer_of_a_filtered_step_and_the_root_is_planned_on_the_filtered_frame(self) -> None:
        steps = _filter_steps(["fe", "fb"], {"fa": 2})

        assert _step_of(steps, FilterEofSrcA).planned_frame == _step_of(steps, FilterA).uuid

    @pytest.mark.parametrize("entry", ["prepare", "explain"])
    @pytest.mark.parametrize("names", [["fd_ab", "fa"], ["fa", "fd_ab"]], ids=["consumer_first", "filtered_first"])
    def test_a_consumer_of_a_filtered_step_and_its_sibling_is_refused_before_any_read(
        self, entry: str, names: list[str]
    ) -> None:
        call = mloda.prepare if entry == "prepare" else mloda.explain

        with pytest.raises(ValueError) as raised:
            call(
                filter_features(names),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
                global_filter=equal_filter({"fa": 2}),
            )

        message = str(raised.value)
        assert "a filter on 'fa' eliminates rows" in message
        assert "computed on its own frame" in message
        assert "replaces_rows" not in message
        assert "root column" in message
        assert "consumer" in message
        assert "Link" in message
        assert twins.CALLS == []

    def test_a_consumer_of_two_filter_owned_steps_is_refused_naming_a_filter(self) -> None:
        with pytest.raises(ValueError, match=r"a filter on 'f[ab]' eliminates rows"):
            mloda.prepare(
                filter_features(["fd_ab"]),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
                global_filter=equal_filter({"fa": 2, "fb": 2}),
            )

        assert twins.CALLS == []

    def test_a_consumer_of_a_filter_owned_and_a_replaces_rows_step_gets_the_replaces_rows_text(self) -> None:
        with pytest.raises(ValueError) as raised:
            mloda.prepare(
                filter_features(["fg"]),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
                global_filter=equal_filter({"fa": 2}),
            )

        message = str(raised.value)
        assert "a replaces_rows() group's output lives on its own frame" in message
        assert "eliminates rows" not in message
        assert twins.CALLS == []

    def test_a_consumer_behind_a_replaces_rows_step_stays_refused(self) -> None:
        with pytest.raises(ValueError, match="different frames"):
            mloda.prepare(
                filter_features(["fg"]),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
                global_filter=equal_filter({"fo": 201}),
            )

        assert twins.CALLS == []

    def test_a_filter_cutting_a_derived_step_to_zero_rows_leaves_the_sibling_whole(self) -> None:
        features = filter_features(["fa", "fb"])

        results = mloda.run_all(
            features,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
            global_filter=equal_filter({"fa": 99}),
            parallelization_modes={_SYNC},
        )

        assert read_column(results.frame_for(features[0]), "fa") == []
        assert read_column(results.frame_for(features[1]), "fb") == [1, 2, 3]

    @pytest.mark.parametrize("mode", [_SYNC, ParallelizationMode.THREADING], ids=lambda m: m.name)
    def test_a_consumer_across_a_hop_reads_the_filtered_rows_and_the_sibling_keeps_all(
        self, mode: ParallelizationMode
    ) -> None:
        features = [Feature("fh"), Feature("fb", compute_framework="PyArrowTable")]

        results = mloda.run_all(
            features,
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
            global_filter=equal_filter({"fa": 2}),
            parallelization_modes={mode},
        )

        assert read_column(results.frame_for(features[0]), "fh") == [202]
        assert read_column(results.frame_for(features[1]), "fb") == [1, 2, 3]

    def test_a_consumer_reading_a_hopped_filtered_step_and_the_root_reads_the_filtered_rows(self) -> None:
        features = [Feature("fh2")]

        results = mloda.run_all(
            features,
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
            global_filter=equal_filter({"fa": 2}),
            parallelization_modes={_SYNC},
        )

        assert read_column(results.frame_for(features[0]), "fh2") == [202]

    @pytest.mark.parametrize("framework", [PyArrowTable, PandasDataFrame], ids=lambda f: f.__name__)
    def test_a_filtered_step_on_a_link_side_feeds_the_join_consumer_filtered_rows(
        self, framework: type[ComputeFramework]
    ) -> None:
        index = Index(("idx",))
        features = [Feature("fj"), Feature("fl2")]

        results = mloda.run_all(
            features,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {TwinLeft, TwinRight, FilterLeftA, FilterLeftB, FilterJoinConsumer}
            ),
            links={Link.inner(JoinSpec(FilterLeftA, index), JoinSpec(TwinRight, index))},
            global_filter=equal_filter({"fl": 2}),
            parallelization_modes={_SYNC},
        )

        assert set(read_column(results.frame_for(features[0]), "fj")) == {12, 22, 32}
        assert set(read_column(results.frame_for(features[1]), "fl2")) == {1, 2, 3}

    @pytest.mark.parametrize("framework", [PyArrowTable, PandasDataFrame], ids=lambda f: f.__name__)
    def test_a_link_on_the_ancestor_joins_the_filtered_own_frame_and_the_sibling_keeps_all_rows(
        self, framework: type[ComputeFramework]
    ) -> None:
        index = Index(("idx",))
        features = [Feature("fj"), Feature("fl2")]

        results = mloda.run_all(
            features,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {TwinLeft, TwinRight, FilterLeftA, FilterLeftB, FilterJoinConsumer}
            ),
            links={Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index))},
            global_filter=equal_filter({"fl": 2}),
            parallelization_modes={_SYNC},
        )

        assert sorted(read_column(results.frame_for(features[0]), "fj")) == [12, 22, 32]
        assert read_column(results.frame_for(features[1]), "fl2") == [1, 2, 3]

    @pytest.mark.parametrize("mode", [_SYNC, ParallelizationMode.THREADING], ids=lambda m: m.name)
    def test_a_cross_framework_link_on_the_ancestor_joins_the_filtered_own_frame(
        self, mode: ParallelizationMode
    ) -> None:
        index = Index(("idx",))
        features = [Feature("pj"), Feature("fl2", compute_framework="PyArrowTable")]

        results = mloda.run_all(
            features,
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups(_CROSS_JOIN_GROUPS),
            links={Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index))},
            global_filter=equal_filter({"fl": 2}),
            parallelization_modes={mode},
        )

        assert sorted(read_column(results.frame_for(features[0]), "pj")) == [12, 22, 32]
        assert read_column(results.frame_for(features[1]), "fl2") == [1, 2, 3]

    @pytest.mark.parametrize("entry", ["prepare", "explain"])
    @pytest.mark.parametrize(
        ("names", "link"),
        [
            pytest.param(
                ["fj", "fl2"],
                lambda i: Link.inner(JoinSpec(TwinRight, i), JoinSpec(TwinLeft, i)),
                id="ancestor_on_the_right_side",
            ),
            pytest.param(
                ["fj", "fl2"],
                lambda i: Link.right(JoinSpec(TwinLeft, i), JoinSpec(TwinRight, i)),
                id="right_join",
            ),
            pytest.param(
                ["fj", "fk"],
                lambda i: Link.inner(JoinSpec(TwinLeft, i), JoinSpec(TwinRight, i)),
                id="filtered_and_unfiltered_reader_of_one_join",
            ),
        ],
    )
    def test_a_refused_join_over_a_filtered_step_does_not_ask_for_the_link_it_has(
        self, entry: str, names: list[str], link: Callable[[Index], Link]
    ) -> None:
        call = mloda.prepare if entry == "prepare" else mloda.explain

        with pytest.raises(ValueError) as raised:
            call(
                filter_features(names),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_CROSS_JOIN_GROUPS),
                links={link(Index(("idx",)))},
                global_filter=equal_filter({"fl": 2}),
            )

        message = str(raised.value)
        assert "a filter on 'fl' eliminates rows" in message
        assert "join the two with a Link" not in message
        assert "Join them with a Link" not in message
        assert "left side of the Link" in message
        assert twins.CALLS == []

    @pytest.mark.parametrize("entry", ["prepare", "explain"])
    def test_a_filtered_consumer_is_not_named_as_the_filter_that_forks_its_input(self, entry: str) -> None:
        call = mloda.prepare if entry == "prepare" else mloda.explain

        with pytest.raises(ValueError) as raised:
            call(
                filter_features(["fd_ab", "fa"]),
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_FILTER_GROUPS),
                global_filter=equal_filter({"fd_ab": 4, "fa": 2}),
            )

        assert "a filter on 'fa' eliminates rows" in str(raised.value)
        assert twins.CALLS == []


_CROSS_JOIN_GROUPS: set[type[FeatureGroup]] = {
    TwinLeft,
    TwinRight,
    FilterLeftA,
    FilterLeftB,
    FilterJoinConsumer,
    FilterLeftKConsumer,
    FilterCrossJoinConsumer,
}
_REPLACE_JOIN_GROUPS: set[type[FeatureGroup]] = {
    TwinLeft,
    TwinRight,
    TwinKeyedReplace,
    TwinKeyedReplaceJoin,
    TwinKeylessReplace,
    TwinKeylessReplaceJoin,
}


class TestReplacesRowsJoinOnTheOwnFrame:
    @pytest.mark.parametrize("framework", [PyArrowTable, PandasDataFrame], ids=lambda f: f.__name__)
    def test_a_replaces_rows_step_that_provides_the_key_joins_on_its_own_frame(
        self, framework: type[ComputeFramework]
    ) -> None:
        index = Index(("idx",))
        feature = Feature("twin_rkj")

        results = mloda.run_all(
            [feature],
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(_REPLACE_JOIN_GROUPS),
            links={Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index))},
            parallelization_modes={_SYNC},
        )

        expected = [rk + other for rk in (100, 200, 300) for other in (10, 20, 30)]
        assert sorted(read_column(results.frame_for(feature), "twin_rkj")) == sorted(expected)

    @pytest.mark.parametrize("entry", ["prepare", "explain"])
    def test_a_replaces_rows_step_without_the_key_is_refused_before_any_read(self, entry: str) -> None:
        index = Index(("idx",))
        call = mloda.prepare if entry == "prepare" else mloda.explain

        with pytest.raises(ValueError, match="lacks the link key"):
            call(
                [Feature("twin_rnj")],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_REPLACE_JOIN_GROUPS),
                links={Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index))},
            )

        assert twins.CALLS == []

    @pytest.mark.parametrize("entry", ["prepare", "explain"])
    def test_an_asof_link_whose_time_column_the_replaces_rows_step_lacks_is_refused_before_any_read(
        self, entry: str
    ) -> None:
        index = Index(("idx",))
        call = mloda.prepare if entry == "prepare" else mloda.explain
        link = Link.asof(
            JoinSpec(TwinLeft, index),
            JoinSpec(TwinRight, index),
            left_time_column="t",
            right_time_column="t",
            tolerance=timedelta(hours=2),
        )

        with pytest.raises(ValueError, match="lacks the link key"):
            call(
                [Feature("twin_rkj")],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(_REPLACE_JOIN_GROUPS),
                links={link},
            )

        assert twins.CALLS == []


def _forced_run(
    framework: type[ComputeFramework],
    names: list[str],
    groups: set[type[FeatureGroup]],
    link: Link,
    filters: dict[str, int],
    held: str,
    released: str,
    flight_server: Any,
    monkeypatch: pytest.MonkeyPatch,
    mode: ParallelizationMode = ParallelizationMode.MULTIPROCESSING,
) -> list[list[Any]]:
    modes = {mode}
    features = filter_features(names)

    with force_step_order(monkeypatch, by_feature_name(held), by_feature_name(released)):
        results = mloda.run_all(
            features,
            compute_frameworks=[framework],
            plugin_collector=PluginCollector.enabled_feature_groups(groups),
            links={link},
            global_filter=equal_filter(filters),
            flight_server=flight_server,
            parallelization_modes=modes,
        )

    MlodaTestRunner.assert_flight_server_clean(modes, flight_server)
    return [read_column(results.frame_for(feature), name) for feature, name in zip(features, names)]


class TestOwnFrameJoinsUnderForcedOrderAndMultiprocessing:
    def test_a_link_on_the_ancestor_joins_the_filtered_own_frame(
        self, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        index = Index(("idx",))

        fj, fl2 = _forced_run(
            PyArrowTable,
            ["fj", "fl2"],
            {TwinLeft, TwinRight, FilterLeftA, FilterLeftB, FilterJoinConsumer},
            Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index)),
            {"fl": 2},
            "fl",
            "fl2",
            flight_server,
            monkeypatch,
        )

        assert sorted(fj) == [12, 22, 32]
        assert fl2 == [1, 2, 3]

    @pytest.mark.parametrize(
        "mode", [ParallelizationMode.THREADING, ParallelizationMode.MULTIPROCESSING], ids=lambda m: m.name
    )
    def test_a_join_over_the_own_frame_and_a_second_reader_of_that_frame_hold_the_filtered_step(
        self, mode: ParallelizationMode, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        index = Index(("idx",))

        fj, fl = _forced_run(
            PyArrowTable,
            ["fj", "fl"],
            {TwinLeft, TwinRight, FilterLeftA, FilterJoinConsumer},
            Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index)),
            {"fl": 2},
            "fl",
            "fj",
            flight_server,
            monkeypatch,
            mode,
        )

        assert sorted(fj) == [12, 22, 32]
        assert fl == [2]

    def test_a_link_joins_the_keyed_replaces_rows_step(
        self, flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        index = Index(("idx",))

        (twin_rkj,) = _forced_run(
            PyArrowTable,
            ["twin_rkj"],
            _REPLACE_JOIN_GROUPS,
            Link.inner(JoinSpec(TwinLeft, index), JoinSpec(TwinRight, index)),
            {},
            "twin_rk",
            "twin_rother",
            flight_server,
            monkeypatch,
        )

        assert sorted(twin_rkj) == sorted(rk + other for rk in (100, 200, 300) for other in (10, 20, 30))

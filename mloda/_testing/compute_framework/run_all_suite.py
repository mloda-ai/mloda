"""Run-all driven policy suites: pipeline result policies exercised end-to-end through ``mloda.run_all``.

A pipeline result policy is a rule or FeatureGroup-level flag that changes how the pipeline treats a result.
It ships a suite on ``RunAllSuite`` covering every built-in framework in SYNC plus THREADING (a framework without
THREADING declares ``sync_only_reason`` on its adapter), each case a ``PolicySuccess`` or a ``PolicyRaises``.
Hosts only set ``adapter_class``; ``EmptyResultRunAllSuite`` is the worked example.
Why: the retired ``allow_empty_result()`` flag had three enforcement surfaces; the third,
``DataLifecycleManager.get_result_data``, shipped broken while unit tests of the other two passed, and only
``run_all`` on every framework and mode caught it.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

import pytest

from mloda._testing.compute_framework.host import ComputeFrameworkSuite
from mloda._testing.compute_framework.merge_suite import ASOF_SCENARIOS
from mloda._testing.compute_framework_shape import applicable_aspects, serves_asof_merge
from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.source import reclaim
from mloda._testing.suite import SwitchedOffError
from mloda.core.abstract_plugins.compute_framework import ComputeFramework, EmptyResultError
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.optional_dependency import require
from mloda.provider import DataCreatorFeatureGroup, FeatureChainParserMixin, FeatureGroup, FeatureSet, property_spec
from mloda.user import (
    DataAccessCollection,
    Feature,
    GlobalFilter,
    Index,
    JoinSpec,
    Link,
    MissingInputFeatureError,
    Options,
    ParallelizationMode,
    PluginCollector,
    RunResult,
    mloda,
)

__all__ = [
    "AsofRunAllSuite",
    "CauseType",
    "EmptyResultRunAllSuite",
    "JoinReadRunAllSuite",
    "MissingColumnRunAllSuite",
    "PolicyExpectation",
    "PolicyRaises",
    "PolicySuccess",
    "RunAllSuite",
    "SD_A_VALUES",
    "SiblingDictRunAllSuite",
    "UNDECLARED_COLUMN",
    "UndeclaredRead",
    "attribute_read",
    "key_read",
    "pyarrow_filter_read",
    "pyarrow_key_read",
    "run_all_modes",
    "select_read",
]


@dataclass(frozen=True)
class PolicySuccess:
    """run_all returns results; ``assert_result`` is called on them."""

    assert_result: Callable[[RunResult], None]


@dataclass(frozen=True)
class PolicyRaises:
    """run_all raises an Exception whose ``str()`` contains ``match_substring`` (and ``also_contains``)."""

    match_substring: str
    error_type: type[BaseException] | None = None
    cause_type: type[BaseException] | None = None
    also_contains: tuple[str, ...] = ()


PolicyExpectation = PolicySuccess | PolicyRaises

_WORKER_MODES: set[ParallelizationMode] = {ParallelizationMode.SYNC, ParallelizationMode.THREADING}


def run_all_modes(adapter_class: type[FrameworkAdapter]) -> list[ParallelizationMode]:
    """The worker modes the adapter's framework serves; a SYNC-only framework must declare sync_only_reason."""
    adapter = adapter_class()
    framework = adapter.compute_framework()
    modes = [mode for mode in _WORKER_MODES if mode in framework.supported_parallelization_modes()]
    if ParallelizationMode.SYNC not in modes:
        raise SwitchedOffError(f"{adapter_class.__name__}: {framework.__name__} does not serve SYNC")
    serves_threading = ParallelizationMode.THREADING in modes
    if not serves_threading and not adapter_class.sync_only_reason:
        raise SwitchedOffError(
            f"{adapter_class.__name__}: {framework.__name__} serves no THREADING; "
            "set sync_only_reason on the adapter if that is intended"
        )
    if serves_threading and adapter_class.sync_only_reason:
        raise SwitchedOffError(
            f"{adapter_class.__name__}: the sync_only_reason declaration is stale, "
            f"{framework.__name__} serves THREADING"
        )
    return sorted(modes, key=str)


class RunAllSuite(ComputeFrameworkSuite, suite_base=True):
    """Drives a FeatureGroup-level policy end-to-end through ``run_all`` on the host's framework."""

    aspect = "run all"

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return True

    @pytest.fixture(autouse=True)
    # The "_a_" prefix sorts it first among autouse fixtures, so its mark is the outermost.
    def _a_reclaim_suite_built_classes(self) -> Iterator[None]:
        yield from reclaim.reclaimed_scope()

    @pytest.fixture(scope="session")
    def flight_server(self) -> Iterator[Any]:
        if importlib.util.find_spec("pyarrow") is None:
            yield None
            return
        from mloda.core.runtime.flight.runner_flight_server import ParallelRunnerFlightServer

        server = ParallelRunnerFlightServer()
        yield server
        server.end_flight_server_process()

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        if "mode" not in metafunc.fixturenames:
            return
        adapter_class = getattr(metafunc.cls, "adapter_class", None)
        modes = sorted(_WORKER_MODES, key=str) if adapter_class is None else run_all_modes(adapter_class)
        metafunc.parametrize("mode", modes)

    def run_all_connection(self, adapter: FrameworkAdapter) -> Any | None:
        """The connection travelling in the DataAccessCollection; None runs without one."""
        return adapter.connection

    def assert_policy_case(
        self,
        adapter: FrameworkAdapter,
        *,
        feature_name: str | Sequence[str],
        plugin_collector: PluginCollector,
        expectation: PolicyExpectation,
        mode: ParallelizationMode,
        flight_server: Any,
        global_filter: GlobalFilter | None = None,
        links: set[Link] | None = None,
    ) -> RunResult | BaseException:
        names = [feature_name] if isinstance(feature_name, str) else list(feature_name)
        features = [Feature(name=name) for name in names]
        connection = self.run_all_connection(adapter)
        dac = None if connection is None else DataAccessCollection(connections={connection})
        framework = self.served_framework(adapter)

        def run() -> RunResult:
            return mloda.run_all(
                features,
                compute_frameworks=[framework],
                plugin_collector=plugin_collector,
                parallelization_modes={mode},
                flight_server=flight_server,
                data_access_collection=dac,
                global_filter=global_filter,
                links=links,
            )

        if isinstance(expectation, PolicyRaises):
            with pytest.raises(Exception) as excinfo:
                run()
            assert expectation.match_substring in str(excinfo.value)
            for substring in expectation.also_contains:
                assert substring in str(excinfo.value)
            if expectation.error_type is not None:
                assert isinstance(excinfo.value, expectation.error_type)
            if expectation.cause_type is not None:
                assert isinstance(excinfo.value.__cause__, expectation.cause_type)
            return excinfo.value

        result = run()
        expectation.assert_result(result)
        return result


def _root_class(
    names: set[str],
    rows: Any,
    framework: type[ComputeFramework] | None = None,
    name: str | None = None,
) -> type[FeatureGroup]:
    """A tracked root FeatureGroup supporting ``names`` that returns ``rows``, optionally pinned to ``framework``."""

    class _RootFeatureGroup(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return set(names)

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            if isinstance(rows, dict):
                return {key: list(values) for key, values in rows.items()}
            return rows

        @classmethod
        def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
            return None if framework is None else {framework}

    if name is not None:
        _RootFeatureGroup.__name__ = name
    return reclaim.track(_RootFeatureGroup)


def _root_collector(feature_name: str, rows: dict[str, list[Any]]) -> PluginCollector:
    """A collector enabling a tracked root FeatureGroup that returns ``rows`` for ``feature_name``."""
    return PluginCollector.enabled_feature_groups({_root_class({feature_name}, rows)})


class EmptyResultRunAllSuite(RunAllSuite, suite_base=True):
    """A schema-bearing zero-row result succeeds; a zero-column result raises EmptyResultError."""

    aspect = "empty result run all"

    def _assert_single_empty_result(self, adapter: FrameworkAdapter) -> PolicySuccess:
        def check(result: RunResult) -> None:
            assert len(result) == 1
            assert self.row_count(adapter, result[0]) == 0
            for step, frame in result.frames():
                assert step.result_framework is not None
                assert isinstance(frame, step.result_framework.expected_data_framework())

        return PolicySuccess(assert_result=check)

    def test_empty_result_default(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A zero-row result with one empty column succeeds on every framework."""
        self.assert_policy_case(
            adapter,
            feature_name="empty_result_default_col",
            plugin_collector=_root_collector("empty_result_default_col", {"empty_result_default_col": []}),
            expectation=self._assert_single_empty_result(adapter),
            mode=mode,
            flight_server=flight_server,
        )

    def test_empty_result_allowed_succeeds(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A FeatureGroup returning a schema-bearing zero-row result succeeds on every backend."""
        self.assert_policy_case(
            adapter,
            feature_name="empty_result_allowed_col",
            plugin_collector=_root_collector("empty_result_allowed_col", {"empty_result_allowed_col": []}),
            expectation=self._assert_single_empty_result(adapter),
            mode=mode,
            flight_server=flight_server,
        )

    def zero_column_expectation(self) -> PolicyRaises:
        """Override where the backend rejects a zero-column result before the schema guard."""
        return PolicyRaises(match_substring="Result carries no schema", error_type=EmptyResultError)

    def test_zero_column_result_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A zero-column ``{}`` result is schema-less and raises ``zero_column_expectation``."""
        self.assert_policy_case(
            adapter,
            feature_name="empty_result_schemaless_col",
            plugin_collector=_root_collector("empty_result_schemaless_col", {}),
            expectation=self.zero_column_expectation(),
            mode=mode,
            flight_server=flight_server,
        )


SD_A_VALUES = [1, 2, 3]
_PARTIAL_MESSAGE = "PartialResultProbeFirstOnly did not produce the feature(s) ['sd_a__partial_result_probe_first_2']"


def _group(name: str, bases: tuple[type, ...], members: dict[str, Any]) -> type[FeatureGroup]:
    """A tracked FeatureGroup subclass named ``name``."""
    return reclaim.track(type(name, bases, members))


def _inputs_consumer(name: str, inputs: tuple[str, ...]) -> type[FeatureGroup]:
    def input_features(self: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(n) for n in inputs}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [1, 1, 1]}

    return _group(
        name, (FeatureGroup,), {"input_features": input_features, "calculate_feature": classmethod(calculate_feature)}
    )


class SiblingDictRunAllSuite(RunAllSuite, suite_base=True):
    """Dict-returning sibling consumers end-to-end through run_all."""

    aspect = "sibling dict run all"

    def _column(self, adapter: FrameworkAdapter, data: Any, name: str) -> list[Any]:
        return [row[name] for row in self.rows(adapter, data)]

    def _sibling_groups(self, adapter: FrameworkAdapter) -> dict[str, type[FeatureGroup]]:
        column = self._column

        def input_features(self_: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("sd_a")}

        def scaled(name: str, factor: int) -> type[FeatureGroup]:
            def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
                return {name: [v * factor for v in column(adapter, data, "sd_a")]}

            return _group(
                name,
                (FeatureGroup,),
                {"input_features": input_features, "calculate_feature": classmethod(calculate_feature)},
            )

        def overlap(cls: Any, data: Any, features: FeatureSet) -> Any:
            values = column(adapter, data, "sd_a")
            return {"sd_a": values, "SiblingDictOverlap": [v + 10 for v in values]}

        def aggregate(cls: Any, data: Any, features: FeatureSet) -> Any:
            return {"SiblingDictAggregate": [sum(column(adapter, data, "sd_a"))]}

        def aggregate_without_replaces(cls: Any, data: Any, features: FeatureSet) -> Any:
            return {"SiblingDictAggregateNoReplace": [sum(column(adapter, data, "sd_a"))]}

        def replaces_rows(cls: Any) -> bool:
            return True

        def case_fold(cls: Any, data: Any, features: FeatureSet) -> Any:
            return {"SD_A": [v * 2 for v in column(adapter, data, "sd_a")]}

        def case_fold_names(cls: Any) -> set[str]:
            return {"SD_A"}

        groups = {
            "SiblingDictDouble": scaled("SiblingDictDouble", 2),
            "SiblingDictTriple": scaled("SiblingDictTriple", 3),
        }
        for name, fn in (
            ("SiblingDictOverlap", overlap),
            ("SiblingDictAggregate", aggregate),
            ("SiblingDictAggregateNoReplace", aggregate_without_replaces),
            ("SiblingDictCaseFold", case_fold),
        ):
            members: dict[str, Any] = {"input_features": input_features, "calculate_feature": classmethod(fn)}
            if name == "SiblingDictAggregate":
                members["replaces_rows"] = classmethod(replaces_rows)
            if name == "SiblingDictCaseFold":
                members["feature_names_supported"] = classmethod(case_fold_names)
            groups[name] = _group(name, (FeatureGroup,), members)
        return groups

    def _sd_root(self, adapter: FrameworkAdapter) -> type[FeatureGroup]:
        return _root_class({"sd_a"}, {"sd_a": SD_A_VALUES})

    def _assert_column_values(self, adapter: FrameworkAdapter, expected: dict[str, list[Any]]) -> PolicySuccess:
        def check(result: RunResult) -> None:
            columns: dict[str, list[Any]] = {}
            for frame in result:
                for row in self.rows(adapter, frame):
                    for key, value in row.items():
                        columns.setdefault(key, []).append(value)
            for name, values in expected.items():
                assert name in columns, f"missing {name}, got {sorted(columns)}"
                assert columns[name] == values

        return PolicySuccess(assert_result=check)

    def _run_sibling(
        self,
        adapter: FrameworkAdapter,
        names: list[str],
        expected: dict[str, list[Any]],
        mode: ParallelizationMode,
        flight_server: Any,
        global_filter: GlobalFilter | None = None,
    ) -> None:
        groups = self._sibling_groups(adapter)
        enabled = {self._sd_root(adapter), *groups.values()}
        self.assert_policy_case(
            adapter,
            feature_name=names,
            plugin_collector=PluginCollector.enabled_feature_groups(enabled),
            expectation=self._assert_column_values(adapter, expected),
            mode=mode,
            flight_server=flight_server,
            global_filter=global_filter,
        )

    def _partial_first_only(self) -> type[FeatureGroup]:
        def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
            return {features.get_sorted_features()[0].name: [0, 0, 0]}

        return _group(
            "PartialResultProbeFirstOnly",
            (FeatureChainParserMixin, FeatureGroup),
            {
                "PREFIX_PATTERN": r".*__partial_result_probe_first_(?P<n>\d+)$",
                "MIN_IN_FEATURES": 1,
                "MAX_IN_FEATURES": 1,
                "PROPERTY_MAPPING": {
                    "n": property_spec("n", name_converter=int),
                    "in_features": property_spec("src"),
                },
                "calculate_feature": classmethod(calculate_feature),
            },
        )

    def test_consumer_whose_declared_input_was_replaced_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A consumer whose declared input was dropped by a same-length dict repeating another column raises."""
        column = self._column

        def dropper_inputs(self_: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature("sd_b")}

        def dropper(cls: Any, data: Any, features: FeatureSet) -> Any:
            return {"sd_b": column(adapter, data, "sd_b"), "SiblingDictDropper": [0, 0, 0]}

        dropper_group = _group(
            "SiblingDictDropper",
            (FeatureGroup,),
            {"input_features": dropper_inputs, "calculate_feature": classmethod(dropper)},
        )
        root = _root_class({"sd_a", "sd_b"}, {"sd_a": SD_A_VALUES, "sd_b": [4, 5, 6]})
        lost = _inputs_consumer("SiblingDictLostInputConsumer", ("sd_a", "SiblingDictDropper"))
        self.assert_policy_case(
            adapter,
            feature_name=["SiblingDictLostInputConsumer"],
            plugin_collector=PluginCollector.enabled_feature_groups({root, dropper_group, lost}),
            expectation=PolicyRaises(
                match_substring="SiblingDictLostInputConsumer",
                error_type=MissingInputFeatureError,
                also_contains=("declared input(s) ['sd_a'] missing", "dropped by feature group 'SiblingDictDropper'"),
            ),
            mode=mode,
            flight_server=flight_server,
        )

    def test_intermediate_group_missing_a_feature_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """An intermediate group omitting a requested feature raises."""
        consumer = _inputs_consumer(
            "PartialResultProbeConsumer",
            ("sd_a__partial_result_probe_first_1", "sd_a__partial_result_probe_first_2"),
        )
        self.assert_policy_case(
            adapter,
            feature_name=["PartialResultProbeConsumer"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {self._sd_root(adapter), self._partial_first_only(), consumer}
            ),
            expectation=PolicyRaises(match_substring=_PARTIAL_MESSAGE),
            mode=mode,
            flight_server=flight_server,
        )

    def test_source_group_missing_a_feature_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A source group omitting a requested feature raises."""
        creator = _root_class(
            {"sd_src_kept", "sd_src_omitted"}, {"sd_src_kept": [1, 2, 3]}, name="SourceOmittingCreator"
        )
        consumer = _inputs_consumer("SourceOmittingConsumer", ("sd_src_kept", "sd_src_omitted"))
        self.assert_policy_case(
            adapter,
            feature_name=["SourceOmittingConsumer"],
            plugin_collector=PluginCollector.enabled_feature_groups({creator, consumer}),
            expectation=PolicyRaises(
                match_substring="SourceOmittingCreator did not produce the feature(s) ['sd_src_omitted']"
            ),
            mode=mode,
            flight_server=flight_server,
        )

    def test_group_missing_a_requested_feature_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A group omitting one of two requested features raises."""
        self.assert_policy_case(
            adapter,
            feature_name=["sd_a__partial_result_probe_first_1", "sd_a__partial_result_probe_first_2"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {self._sd_root(adapter), self._partial_first_only()}
            ),
            expectation=PolicyRaises(match_substring=_PARTIAL_MESSAGE),
            mode=mode,
            flight_server=flight_server,
        )

    def test_case_differing_dict_key_succeeds(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A dict key differing from the root column only in case succeeds."""
        self._run_sibling(adapter, ["SD_A"], {"SD_A": [2, 4, 6]}, mode, flight_server)

    def test_sibling_dict_consumers_return_both_outputs(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """Two sibling dict consumers both return their output column."""
        expected = {"SiblingDictDouble": [2, 4, 6], "SiblingDictTriple": [3, 6, 9]}
        self._run_sibling(adapter, ["SiblingDictDouble", "SiblingDictTriple"], expected, mode, flight_server)

    def test_overlapping_dict_still_replaces_frame(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A dict repeating the existing column plus its output replaces the frame."""
        self._run_sibling(adapter, ["SiblingDictOverlap"], {"SiblingDictOverlap": [11, 12, 13]}, mode, flight_server)

    def test_replaces_rows_dict_of_other_row_count_replaces_frame(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """An aggregate dict from a replaces_rows() group replaces the frame."""
        self._run_sibling(adapter, ["SiblingDictAggregate"], {"SiblingDictAggregate": [6]}, mode, flight_server)

    def test_different_row_count_dict_without_replaces_rows_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """An aggregate dict from a group without replaces_rows() raises naming both row counts."""
        groups = self._sibling_groups(adapter)
        self.assert_policy_case(
            adapter,
            feature_name=["SiblingDictAggregateNoReplace"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {self._sd_root(adapter), groups["SiblingDictAggregateNoReplace"]}
            ),
            expectation=PolicyRaises(
                match_substring="SiblingDictAggregateNoReplace",
                error_type=ValueError,
                also_contains=("replaces_rows()", "[1] row(s)", "has 3 row(s)"),
            ),
            mode=mode,
            flight_server=flight_server,
        )

    def test_sibling_dict_consumers_return_both_outputs_under_final_filter(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """Sibling outputs are filtered by a final global filter."""
        global_filter = GlobalFilter()
        global_filter.add_filter("sd_a", "min", {"value": 2})
        expected = {"SiblingDictDouble": [4, 6], "SiblingDictTriple": [6, 9]}
        self._run_sibling(
            adapter, ["SiblingDictDouble", "SiblingDictTriple"], expected, mode, flight_server, global_filter
        )


UNDECLARED_COLUMN = "mc_undeclared_col"
UndeclaredRead = Callable[[Any], Any]
CauseType = Callable[[], type[BaseException]]


def key_read(data: Any) -> Any:
    """Subscripts the undeclared column (dict or pandas frame)."""
    return data[UNDECLARED_COLUMN]


def select_read(data: Any) -> Any:
    """Selects the undeclared column on a SQL relation."""
    return data.select(UNDECLARED_COLUMN)


def pyarrow_key_read(data: Any) -> Any:
    """Reads the undeclared column from a PyArrow table by name."""
    return data.column(UNDECLARED_COLUMN)


def pyarrow_filter_read(data: Any) -> Any:
    """Filters a PyArrow table on the undeclared column."""
    pc = require("pyarrow.compute", "filtering PyArrow test tables")
    return data.filter(pc.field(UNDECLARED_COLUMN) > 0)


def attribute_read(data: Any) -> Any:
    """Reads the undeclared column as an attribute (``df.x``)."""
    return getattr(data, UNDECLARED_COLUMN)


def _misspelled_read(data: Any) -> Any:
    return data.fliter


def _consumer_class(name: str, read: UndeclaredRead) -> type[FeatureGroup]:
    def input_features(self: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("mc_declared")}

    def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
        return read(data)

    return _group(
        name, (FeatureGroup,), {"input_features": input_features, "calculate_feature": classmethod(calculate_feature)}
    )


class MissingColumnRunAllSuite(RunAllSuite, suite_base=True):
    """Each undeclared read case raises an explanatory ``ValueError`` through ``run_all``."""

    aspect = "missing column run all"
    required_hooks = ("undeclared_reads",)

    @classmethod
    def undeclared_reads(cls) -> Mapping[str, tuple[UndeclaredRead, CauseType]]:
        """Case name -> (read function, lazy cause type); import no optional backend here, only in the callables."""
        raise NotImplementedError

    def root_values(self, adapter: FrameworkAdapter) -> Any:
        return {"mc_declared": [1, 2, 3]}

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        if "case" in metafunc.fixturenames:
            cases = list(metafunc.cls.undeclared_reads()) if metafunc.cls is not None else []
            metafunc.parametrize("case", cases, ids=cases)
        if "mode" in metafunc.fixturenames:
            metafunc.parametrize("mode", [ParallelizationMode.SYNC])

    def _root(self, adapter: FrameworkAdapter) -> type[FeatureGroup]:
        return _root_class({"mc_declared"}, self.root_values(adapter), adapter.compute_framework())

    def test_undeclared_column_read_raises_explanatory_error(
        self, adapter: FrameworkAdapter, case: str, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """An undeclared column read raises an error naming the consumer and its input_features."""
        self.assert_undeclared_read_raises(adapter, case, mode, flight_server)

    def test_misspelled_method_is_not_translated(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """A misspelled method stays an AttributeError and is not blamed on input_features."""
        consumer = _consumer_class("MisspelledMethodConsumer", _misspelled_read)
        error = self.assert_policy_case(
            adapter,
            feature_name="MisspelledMethodConsumer",
            plugin_collector=PluginCollector.enabled_feature_groups({self._root(adapter), consumer}),
            expectation=PolicyRaises(match_substring="fliter", error_type=AttributeError),
            mode=mode,
            flight_server=flight_server,
        )
        assert "input_features" not in str(error)

    def assert_undeclared_read_raises(
        self,
        adapter: FrameworkAdapter,
        case: str,
        mode: ParallelizationMode,
        flight_server: Any,
        global_filter: GlobalFilter | None = None,
    ) -> BaseException:
        read, cause_factory = self.undeclared_reads()[case]
        cause_type = cause_factory()
        consumer = _consumer_class(case, read)
        error = self.assert_policy_case(
            adapter,
            feature_name=case,
            plugin_collector=PluginCollector.enabled_feature_groups({self._root(adapter), consumer}),
            expectation=PolicyRaises(
                match_substring=case,
                error_type=ValueError,
                cause_type=cause_type,
                also_contains=(cause_type.__name__, UNDECLARED_COLUMN, "input_features"),
            ),
            mode=mode,
            flight_server=flight_server,
            global_filter=global_filter,
        )
        assert isinstance(error, BaseException)
        return error


class AsofRunAllSuite(RunAllSuite, suite_base=True):
    """A backward, single-by-key as-of join end-to-end through run_all, and a missing time column raises."""

    aspect = "asof run all"

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return serves_asof_merge(framework)

    def _asof_case(
        self, adapter: FrameworkAdapter, left_time: str, right_time: str
    ) -> tuple[type[FeatureGroup], type[FeatureGroup], Link, type[FeatureGroup]]:
        """Return (left root, right root, link, joined consumer) of the backward single-key scenario."""
        scenario = ASOF_SCENARIOS["backward_single_key"]
        left = _root_class({"k", "t", "lv"}, scenario["left"].to_python_dict(), name="AsofLeftFeature")
        right = _root_class({"k", "t", "rv"}, scenario["right"].to_python_dict(), name="AsofRightFeature")
        link = Link.asof(
            JoinSpec(left, Index(("k",))),
            JoinSpec(right, Index(("k",))),
            left_time_column=left_time,
            right_time_column=right_time,
            direction="backward",
        )

        def input_features(self_: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature(name="lv", link=link, index=Index(("k",))), Feature(name="rv", index=Index(("k",)))}

        def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
            rows = self.rows(adapter, data)
            repeated = {name: [r[name] for r in rows] for name in rows[0]} if rows else {}
            return {**repeated, cls.get_class_name(): [f"{r['k']}|{r['t']}|{r['rv']}" for r in rows]}

        joined = _group(
            "AsofJoinedFeature",
            (FeatureGroup,),
            {"input_features": input_features, "calculate_feature": classmethod(calculate_feature)},
        )
        return left, right, link, joined

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_missing_time_column_raises(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any, side: str
    ) -> None:
        """A time column the side does not produce raises from the join step, naming side, group and column."""
        left, right, link, joined = self._asof_case(
            adapter, "tt" if side == "left" else "t", "tt" if side == "right" else "t"
        )
        group = "AsofLeftFeature" if side == "left" else "AsofRightFeature"
        self.assert_policy_case(
            adapter,
            feature_name="AsofJoinedFeature",
            plugin_collector=PluginCollector.enabled_feature_groups({left, right, joined}),
            expectation=PolicyRaises(
                match_substring=f"{side} side ({group})",
                error_type=ValueError,
                also_contains=("'tt'", "available columns"),
            ),
            mode=mode,
            flight_server=flight_server,
            links={link},
        )

    def test_backward_single_key(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any
    ) -> None:
        """The joined group sees each left row matched to the latest earlier right row."""
        left, right, link, joined = self._asof_case(adapter, "t", "t")

        def check(result: RunResult) -> None:
            assert len(result) == 1
            rows = self.rows(adapter, result[0])
            assert sorted(str(r["AsofJoinedFeature"]) for r in rows) == ["1|10|1", "1|20|2", "2|15|3"]

        self.assert_policy_case(
            adapter,
            feature_name="AsofJoinedFeature",
            plugin_collector=PluginCollector.enabled_feature_groups({left, right, joined}),
            expectation=PolicySuccess(assert_result=check),
            mode=mode,
            flight_server=flight_server,
            links={link},
        )


# Keys 3 (left only) and 4 (right only) are unmatched; "x" is held by both sides with different values.
_JOIN_LEFT: dict[str, list[Any]] = {"k": [1, 2, 3], "x": ["ax1", "ax2", "ax3"], "a": ["a1", "a2", "a3"], "ta": [10] * 3}
_JOIN_RIGHT: dict[str, list[Any]] = {"k": [1, 2, 4], "x": ["bx1", "bx2", "bx4"], "b": ["b1", "b2", "b4"], "tb": [5] * 3}
_JOINED_KEYS = {"inner": (1, 2), "left": (1, 2, 3), "right": (1, 2, 4), "outer": (1, 2, 3, 4), "asof": (1, 2, 3)}


def _plain_value(value: Any) -> Any:
    """NaN reads as None and an integral float as int."""
    if isinstance(value, float):
        return None if value != value else int(value)
    return value


def _no_rows(rows: dict[str, list[Any]]) -> Any:
    """A zero-row Arrow table keeping the column types; bare empty lists would type every column null."""
    pa = require("pyarrow", "building empty join sides")
    return pa.table({name: pa.array(values).slice(0, 0) for name, values in rows.items()})


def _line(*values: Any) -> str:
    return "|".join(str(value) for value in values)


class JoinReadRunAllSuite(RunAllSuite, suite_base=True):
    """A reader of a joined frame gets the column of the side it asked for, end-to-end through run_all."""

    aspect = "join read run all"

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return "merge" in applicable_aspects(framework)

    def pytest_generate_tests(self, metafunc: Any) -> None:
        super().pytest_generate_tests(metafunc)
        if "jointype" in metafunc.fixturenames:
            adapter_class = getattr(metafunc.cls, "adapter_class", None)
            asof = adapter_class is None or serves_asof_merge(adapter_class().compute_framework())
            metafunc.parametrize("jointype", [name for name in _JOINED_KEYS if asof or name != "asof"])

    def case_only_expectation(self, success: PolicySuccess) -> PolicyExpectation:
        """Override where the backend refuses two columns differing only in case."""
        return success

    def _assert_join_read(
        self,
        adapter: FrameworkAdapter,
        mode: ParallelizationMode,
        flight_server: Any,
        *,
        jointype: str,
        roots: tuple[dict[str, list[Any]], dict[str, list[Any]]],
        reads: tuple[tuple[str, int], ...],
        expected: list[str],
        keys: tuple[str, str] = ("k", "k"),
        times: tuple[str, str] = ("ta", "tb"),
        undeclared: str | None = None,
        case_only: bool = False,
        coerce: bool = False,
        empty: int | None = None,
    ) -> None:
        """``reads`` are (column, side) inputs of one reader, side 0 left and 1 right; it emits them per row."""
        data = [_no_rows(rows) if side == empty else rows for side, rows in enumerate(roots)]
        groups = [
            _root_class(set(roots[0]), data[0], name="JoinReadLeft"),
            _root_class(set(roots[1]) - {undeclared}, data[1], name="JoinReadRight"),
        ]
        left, right = (JoinSpec(group, Index((key,))) for group, key in zip(groups, keys))
        if jointype == "asof":
            link = Link.asof(
                left,
                right,
                left_time_column=times[0],
                right_time_column=times[1],
                direction="backward",
                coerce_time_columns=coerce,
            )
        else:
            link = getattr(Link, jointype)(left, right)
        rows_of = self.rows

        def input_features(self_: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {Feature(name, feature_group=groups[side], index=Index((keys[side],))) for name, side in reads}

        def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
            rows = rows_of(adapter, data)
            # Repeating a read column makes the dict replace the frame, which every joined frame accepts.
            repeated = reads[-1][0]
            return {
                repeated: [_plain_value(row[repeated]) for row in rows],
                cls.get_class_name(): [_line(*(_plain_value(row[n]) for n, _ in reads)) for row in rows],
            }

        reader = _group(
            "JoinReader",
            (FeatureGroup,),
            {"input_features": input_features, "calculate_feature": classmethod(calculate_feature)},
        )

        def check(result: RunResult) -> None:
            assert len(result) == 1
            assert sorted(str(row["JoinReader"]) for row in self.rows(adapter, result[0])) == sorted(expected)

        success = PolicySuccess(assert_result=check)
        self.assert_policy_case(
            adapter,
            feature_name="JoinReader",
            plugin_collector=PluginCollector.enabled_feature_groups({*groups, reader}),
            expectation=self.case_only_expectation(success) if case_only else success,
            mode=mode,
            flight_server=flight_server,
            links={link},
        )

    def _assert_clash_read(
        self,
        adapter: FrameworkAdapter,
        mode: ParallelizationMode,
        flight_server: Any,
        jointype: str,
        read: str,
    ) -> None:
        reads: tuple[tuple[str, int], ...] = (("a", 0), ("b", 1))
        if read != "neither":
            reads = (("x", 0 if read == "left" else 1), *reads)
        expected = []
        for key in _JOINED_KEYS[jointype]:
            values: list[Any] = [f"a{key}" if key != 4 else None, f"b{key}" if key != 3 else None]
            if read == "left":
                values = [f"ax{key}" if key != 4 else None, *values]
            elif read == "right":
                values = [f"bx{key}" if key != 3 else None, *values]
            expected.append(_line(*values))
        self._assert_join_read(
            adapter,
            mode,
            flight_server,
            jointype=jointype,
            roots=(_JOIN_LEFT, _JOIN_RIGHT),
            reads=reads,
            expected=expected,
        )

    @pytest.mark.parametrize("read", ["left", "right", "neither"])
    def test_read_of_a_clashing_column(
        self, adapter: FrameworkAdapter, flight_server: Any, jointype: str, read: str
    ) -> None:
        """The reader gets its side's values, null where that side has no row."""
        mode = ParallelizationMode.SYNC
        if (jointype, read) == ("inner", "right"):
            mode = run_all_modes(type(adapter))[-1]  # THREADING where the framework serves it
        self._assert_clash_read(adapter, mode, flight_server, jointype, read)

    @pytest.mark.parametrize("fk_side", ["left", "right"])
    @pytest.mark.parametrize("read", ["plain", "key"])
    @pytest.mark.parametrize("join", ["inner", "outer", "no_match"])
    def test_losing_column_is_a_link_key(
        self, adapter: FrameworkAdapter, flight_server: Any, join: str, read: str, fk_side: str
    ) -> None:
        """``id`` is a plain column of the orders and the join key of the customers; either one can be read."""
        orders = {"id": ["o-id1", "o-id2", "o-id3"], "customer_id": ["c1", "c2", "c3"], "amt": ["o1", "o2", "o3"]}
        customers = {"id": ["c1", "c2", "c4"], "name": ["n1", "n2", "n4"]}
        order_at = 0 if fk_side == "left" else 1
        customer_at = 1 - order_at
        ids = ["o-id1", "o-id2"] if read == "plain" else ["c1", "c2"]
        expected = [_line(ids[0], "o1", "n1"), _line(ids[1], "o2", "n2")]
        if join == "outer":
            expected.append(_line("o-id3" if read == "plain" else None, "o3", None))
            expected.append(_line(None if read == "plain" else "c4", None, "n4"))
        if join == "no_match":
            customers["id"], expected = ["c7", "c8", "c9"], []
        self._assert_join_read(
            adapter,
            ParallelizationMode.SYNC,
            flight_server,
            jointype="inner" if join == "no_match" else join,
            roots=(orders, customers) if order_at == 0 else (customers, orders),
            keys=("customer_id", "id") if order_at == 0 else ("id", "customer_id"),
            reads=(("id", order_at if read == "plain" else customer_at), ("amt", order_at), ("name", customer_at)),
            expected=expected,
        )

    @pytest.mark.parametrize("read", ["left", "right"])
    def test_read_of_a_same_named_asof_time_column(
        self, adapter: FrameworkAdapter, flight_server: Any, read: str
    ) -> None:
        if not serves_asof_merge(adapter.compute_framework()):
            pytest.fail(f"{adapter.compute_framework().__name__} serves no as-of join; override this test")
        left: dict[str, list[Any]] = {"k": [1, 2, 3], "t": [10, 10, 10], "a": ["a1", "a2", "a3"]}
        right: dict[str, list[Any]] = {"k": [1, 2, 4], "t": [5, 6, 7], "b": ["b1", "b2", "b4"]}
        times = [10, 10, 10] if read == "left" else [5, 6, None]
        self._assert_join_read(
            adapter,
            ParallelizationMode.SYNC,
            flight_server,
            jointype="asof",
            roots=(left, right),
            times=("t", "t"),
            reads=(("t", 0 if read == "left" else 1), ("a", 0), ("b", 1)),
            expected=[_line(times[0], "a1", "b1"), _line(times[1], "a2", "b2"), _line(times[2], "a3", None)],
        )

    @pytest.mark.parametrize("read", ["left", "right"])
    def test_read_over_an_asof_join_of_text_times(
        self, adapter: FrameworkAdapter, flight_server: Any, read: str
    ) -> None:
        """The other side's time column steps aside under a helper name; both texts come back as written."""
        if not serves_asof_merge(adapter.compute_framework()):
            pytest.fail(f"{adapter.compute_framework().__name__} serves no as-of join; override this test")
        # Each side's time column is a plain text column on the other side.
        left: dict[str, list[Any]] = {
            "k": [1, 2, 3],
            "lt": ["2025-06-03", "2025-06-05", "2025-06-07"],
            "rt": ["L1", "L2", "L3"],
            "a": ["a1", "a2", "a3"],
        }
        right: dict[str, list[Any]] = {
            "k": [1, 2, 4],
            "rt": ["2025-06-01", "2025-06-02", "2025-06-04"],
            "lt": ["R1", "R2", "R4"],
            "b": ["b1", "b2", "b4"],
        }
        side = 0 if read == "left" else 1
        plain, time = ("rt", "lt") if read == "left" else ("lt", "rt")
        own = left if side == 0 else right
        matched = [(own[plain][i], own[time][i], left["a"][i], right["b"][i]) for i in (0, 1)]
        unmatched = ("L3", "2025-06-07", "a3", None) if read == "left" else (None, None, "a3", None)
        self._assert_join_read(
            adapter,
            ParallelizationMode.SYNC,
            flight_server,
            jointype="asof",
            roots=(left, right),
            times=("lt", "rt"),
            coerce=True,
            reads=((plain, side), (time, side), ("a", 0), ("b", 1)),
            expected=[_line(*row) for row in (*matched, unmatched)],
        )

    def test_unrequested_column_on_the_other_side(self, adapter: FrameworkAdapter, flight_server: Any) -> None:
        """A column the other side carries without offering it as a feature does not disturb the read."""
        self._assert_join_read(
            adapter,
            ParallelizationMode.SYNC,
            flight_server,
            jointype="inner",
            roots=(_JOIN_LEFT, _JOIN_RIGHT),
            undeclared="x",
            reads=(("x", 0), ("a", 0), ("b", 1)),
            expected=[_line("ax1", "a1", "b1"), _line("ax2", "a2", "b2")],
        )

    def test_names_differing_only_in_case(self, adapter: FrameworkAdapter, flight_server: Any) -> None:
        """``x`` and ``X`` are two columns; the backend's own outcome stays."""
        right = {("X" if name == "x" else name): values for name, values in _JOIN_RIGHT.items()}
        self._assert_join_read(
            adapter,
            ParallelizationMode.SYNC,
            flight_server,
            jointype="inner",
            roots=(_JOIN_LEFT, right),
            undeclared="X",
            case_only=True,
            reads=(("x", 0), ("a", 0), ("b", 1)),
            expected=[_line("ax1", "a1", "b1"), _line("ax2", "a2", "b2")],
        )

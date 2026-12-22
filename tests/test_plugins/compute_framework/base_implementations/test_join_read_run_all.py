"""JoinReadRunAllSuite hosts for every built-in framework with a merge engine (Spark: spark/)."""

from typing import Any

import pytest

from mloda._testing.compute_framework.run_all_suite import (
    JoinReadRunAllSuite,
    PolicyExpectation,
    PolicyRaises,
    PolicySuccess,
    _group,
    _root_class,
)
from mloda._testing.framework_adapter import (
    DuckDBAdapter,
    FrameworkAdapter,
    PandasAdapter,
    PolarsAdapter,
    PolarsLazyAdapter,
    PyArrowAdapter,
    PythonDictAdapter,
    SqliteAdapter,
)
from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import (
    Feature,
    FeatureName,
    Index,
    JoinSpec,
    Link,
    Options,
    ParallelizationMode,
    PluginCollector,
    RunResult,
)

_LEFT: dict[str, list[Any]] = {"k": [1, 2], "x": ["ax1", "ax2"], "a": ["a1", "a2"]}
_RIGHT: dict[str, list[Any]] = {"k": [1, 2], "x": ["bx1", "bx2"], "b": ["b1", "b2"]}


# Polars eager (inner), DuckDB and SQLite return only one side's columns for an empty side, so they do not run all of this.
class _LeftJoinBesideEmptySide(JoinReadRunAllSuite, suite_base=True):
    def _assert_beside_empty(
        self, adapter: FrameworkAdapter, flight_server: Any, join: str, empty: int, expected: list[str]
    ) -> None:
        """Reads "x" from the side that is not empty."""
        self._assert_join_read(
            adapter,
            ParallelizationMode.SYNC,
            flight_server,
            jointype=join,
            roots=(_LEFT, _RIGHT),
            empty=empty,
            reads=(("x", 1 - empty), ("a", 0), ("b", 1)),
            expected=expected,
        )

    @pytest.mark.parametrize(("empty", "expected"), [(0, []), (1, ["ax1|a1|None", "ax2|a2|None"])])
    def test_left_join_beside_a_side_without_rows(
        self, adapter: FrameworkAdapter, flight_server: Any, empty: int, expected: list[str]
    ) -> None:
        self._assert_beside_empty(adapter, flight_server, "left", empty, expected)


class _JoinsBesideEmptySide(_LeftJoinBesideEmptySide, suite_base=True):
    @pytest.mark.parametrize("empty", [0, 1])
    def test_inner_join_beside_a_side_without_rows(
        self, adapter: FrameworkAdapter, flight_server: Any, empty: int
    ) -> None:
        self._assert_beside_empty(adapter, flight_server, "inner", empty, [])


# Column labels per side; 0 is an integer label no feature declares.
_LABELLED: dict[str, tuple[dict[Any, list[Any]], dict[Any, list[Any]], tuple[str, str]]] = {
    "int_on_both_sides": (
        {"k": [1, 2], "x": ["l1", "l2"], "a": ["a1", "a2"], 0: [1, 2]},
        {"k": [1, 2], "x": ["r1", "r2"], "b": ["b1", "b2"], 0: [3, 4]},
        ("k", "k"),
    ),
    "int_beside_an_unread_clash": (
        {"k": [1, 2], "x": ["l1", "l2"], "a": ["a1", "a2"], "y": [1, 2], 0: [1, 2]},
        {"k": [1, 2], "x": ["r1", "r2"], "b": ["b1", "b2"], "y": [3, 4], 0: [3, 4]},
        ("k", "k"),
    ),
    "int_on_the_losing_side": (
        {"k": [1, 2], "x": ["l1", "l2"], "a": ["a1", "a2"]},
        {"k": [1, 2], "x": ["r1", "r2"], "b": ["b1", "b2"], 0: [3, 4]},
        ("k", "k"),
    ),
    "losing_key_int_on_both_sides": (
        {"lk": [1, 2], "x": ["l1", "l2"], "a": ["a1", "a2"], 0: [1, 2]},
        {"x": [1, 2], "b": ["b1", "b2"], 0: [3, 4]},
        ("lk", "x"),
    ),
    "losing_key_int_on_its_side": (
        {"lk": [1, 2], "x": ["l1", "l2"], "a": ["a1", "a2"]},
        {"x": [1, 2], "b": ["b1", "b2"], 0: [3, 4]},
        ("lk", "x"),
    ),
}


class TestPandasJoinReadRunAll(_JoinsBesideEmptySide):
    adapter_class = PandasAdapter

    @pytest.mark.parametrize("case", list(_LABELLED))
    def test_read_beside_an_integer_label(self, adapter: FrameworkAdapter, flight_server: Any, case: str) -> None:
        """The reader takes "x" from the left side."""
        import pandas as pd

        left, right, keys = _LABELLED[case]
        groups = [
            _root_class({n for n in frame if isinstance(n, str)}, pd.DataFrame(frame), name=name)
            for frame, name in ((left, "LabelLeft"), (right, "LabelRight"))
        ]
        left_spec, right_spec = (JoinSpec(group, Index((key,))) for group, key in zip(groups, keys))
        link = Link.inner(left_spec, right_spec)

        def input_features(self_: Any, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return {
                Feature(name, feature_group=groups[side], index=Index((keys[side],)))
                for name, side in (("x", 0), ("a", 0), ("b", 1))
            }

        def calculate_feature(cls: Any, data: Any, features: FeatureSet) -> Any:
            return pd.DataFrame({cls.get_class_name(): data["x"] + "|" + data["a"] + "|" + data["b"]})

        reader = _group(
            "LabelReader",
            (FeatureGroup,),
            {"input_features": input_features, "calculate_feature": classmethod(calculate_feature)},
        )

        def check(result: RunResult) -> None:
            assert len(result) == 1
            assert sorted(result[0]["LabelReader"]) == ["l1|a1|b1", "l2|a2|b2"]

        self.assert_policy_case(
            adapter,
            feature_name="LabelReader",
            plugin_collector=PluginCollector.enabled_feature_groups({*groups, reader}),
            expectation=PolicySuccess(assert_result=check),
            mode=ParallelizationMode.SYNC,
            flight_server=flight_server,
            links={link},
        )


class TestPolarsJoinReadRunAll(_LeftJoinBesideEmptySide):
    adapter_class = PolarsAdapter


class TestPolarsLazyJoinReadRunAll(_JoinsBesideEmptySide):
    adapter_class = PolarsLazyAdapter


class TestPyArrowJoinReadRunAll(_JoinsBesideEmptySide):
    adapter_class = PyArrowAdapter


class TestPythonDictJoinReadRunAll(_JoinsBesideEmptySide):
    adapter_class = PythonDictAdapter


class _CaseInsensitiveSql(JoinReadRunAllSuite, suite_base=True):
    def case_only_expectation(self, success: PolicySuccess) -> PolicyExpectation:
        return PolicyRaises(match_substring="resolve to the same column", error_type=ValueError)


class TestDuckDBJoinReadRunAll(_CaseInsensitiveSql):
    adapter_class = DuckDBAdapter


class TestSqliteJoinReadRunAll(_CaseInsensitiveSql):
    adapter_class = SqliteAdapter

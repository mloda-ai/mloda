"""Regression tests for issue #712: a GlobalFilter on a column that a root FeatureGroup itself outputs."""

import logging
import re
from typing import Any, ClassVar

import pyarrow as pa
import pytest

from mloda.provider import (
    ANY_OUTPUT_PART,
    ComputeFramework,
    DefaultOptionKeys,
    FeatureChainParserMixin,
    FeatureGroup,
    FeatureSet,
    DataCreatorFeatureGroup,
    PropertySpec,
)
from mloda.core.abstract_plugins.components.validators.datatype_validator import DataTypeMismatchError
from mloda.core.filter.filter_engine import BaseFilterEngine
from mloda.user import (
    DataType,
    Feature,
    FeatureName,
    Features,
    FilterType,
    GlobalFilter,
    Options,
    SingleFilter,
    ParallelizationMode,
    PluginCollector,
    mloda,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)
from tests.test_core.test_tooling import MlodaTestRunner


class FilterOwnOutputRetrievalFG(DataCreatorFeatureGroup):
    """Root FeatureGroup that requires context-only options and outputs the filterable distance column."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"retrieval__text", "retrieval__doc_id", "retrieval__distance"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        opts = features.options
        assert opts is not None
        if opts.context.get("query") is None or opts.context.get("index_dir") is None:
            raise ValueError("FilterOwnOutputRetrievalFG requires options.context['query'] and ['index_dir']")
        return {
            "retrieval__text": ["a", "b", "c"],
            "retrieval__doc_id": [1, 2, 3],
            "retrieval__distance": [0.1, 0.4, 0.9],
        }


class FpartRowsAnyFG(DataCreatorFeatureGroup):
    """Serves only parts of fpart__rows, naming them at run time."""

    OUTPUT_PARTS: ClassVar[tuple[str, ...] | None] = (ANY_OUTPUT_PART,)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fpart__rows"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = {str(feature.name) for feature in features.features}
        assert names == {"fpart__rows"}, f"a parts-only group must be handed the base name only, got {names}"
        return {"fpart__rows~s": ["alice", "bob"], "fpart__rows~t": [1, 2]}


class FpartRowsSpacedFG(FpartRowsAnyFG):
    """Serves a part with inner spaces."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = {str(feature.name) for feature in features.features}
        assert names == {"fpart__rows"}, f"a parts-only group must be handed the base name only, got {names}"
        return {"fpart__rows~COUNT(DISTINCT s)": ["alice", "bob"], "fpart__rows~t": [1, 2]}


class FpartRowsSpacedDeclaredFG(FpartRowsSpacedFG):
    """Same spaced part, declared."""

    OUTPUT_PARTS = ("COUNT(DISTINCT s)", "t")


class FpartRowsDeclaredFG(FpartRowsAnyFG):
    """Same group declaring its parts."""

    OUTPUT_PARTS = ("s", "t")


class FpartLiteralFG(DataCreatorFeatureGroup):
    """Claims the literal whole name fpart__lit~k."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fpart__lit~k"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fpart__lit~k": ["alice", "bob"]}


class FpartRowsNumericFG(FpartRowsAnyFG):
    """Declares numeric parts, which the default set_feature_name would strip."""

    OUTPUT_PARTS: ClassVar[tuple[str, ...] | None] = ("0", "1")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fpart__rows~0": ["alice", "bob"], "fpart__rows~1": [1, 2]}


class FpartRowsImplicitFG(FpartRowsNumericFG):
    """Same numeric columns with no declared OUTPUT_PARTS, so `~N` parts are implicit."""

    OUTPUT_PARTS = None


class FpartRowsRenamingFG(FpartRowsAnyFG):
    """Renames the base name in set_feature_name (leaving `~` names untouched) and emits the renamed columns."""

    OUTPUT_PARTS = ("s", "t")

    def set_feature_name(self, config: Options, feature_name: Any) -> Any:
        if "~" in str(feature_name):
            return feature_name
        return type(feature_name)(f"{feature_name}_x")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fpart__rows_x~s": ["alice", "bob"], "fpart__rows_x~t": [1, 2]}


def _run_part_filter(group: type[DataCreatorFeatureGroup], requested: str, filtered: str, flight_server: Any) -> Any:
    global_filter = GlobalFilter()
    global_filter.add_filter(filtered, "equal", {"value": "alice"})
    return MlodaTestRunner.run_api(
        Features([Feature(requested)]),
        compute_frameworks=[PythonDictFramework],
        parallelization_modes={ParallelizationMode.SYNC},
        flight_server=flight_server,
        global_filter=global_filter,
        plugin_collector=PluginCollector.enabled_feature_groups({group}),
    )


# (group, filtered/requested part, other part, base name of the returned column)
_PART_CASES = [
    pytest.param(FpartRowsAnyFG, "s", "t", "fpart__rows", id="any_part"),
    pytest.param(FpartRowsSpacedFG, "COUNT(DISTINCT s)", "t", "fpart__rows", id="part_with_spaces"),
    pytest.param(FpartRowsSpacedDeclaredFG, "COUNT(DISTINCT s)", "t", "fpart__rows", id="declared_part_with_spaces"),
    pytest.param(FpartRowsDeclaredFG, "s", "t", "fpart__rows", id="declared_parts"),
    pytest.param(FpartRowsNumericFG, "0", "1", "fpart__rows", id="numeric_parts"),
    pytest.param(FpartRowsImplicitFG, "0", "1", "fpart__rows", id="implicit_numeric_parts"),
    pytest.param(FpartRowsRenamingFG, "s", "t", "fpart__rows_x", id="renaming_group"),
]


@pytest.mark.parametrize("group, part, other, out_base", _PART_CASES)
def test_filter_on_declared_output_part_filters_rows(
    group: type[DataCreatorFeatureGroup], part: str, other: str, out_base: str, flight_server: Any
) -> None:
    result = _run_part_filter(group, f"fpart__rows~{part}", f"fpart__rows~{part}", flight_server)

    assert len(result.results) == 1
    assert result.results[0] == {f"{out_base}~{part}": ["alice"]}


@pytest.mark.parametrize("group, part, other, out_base", _PART_CASES)
def test_filter_part_differs_from_requested_part(
    group: type[DataCreatorFeatureGroup], part: str, other: str, out_base: str, flight_server: Any
) -> None:
    result = _run_part_filter(group, f"fpart__rows~{other}", f"fpart__rows~{part}", flight_server)

    assert len(result.results) == 1
    assert result.results[0] == {f"{out_base}~{other}": [1]}


class FpartConfigFG(FeatureChainParserMixin, FeatureGroup):
    """Configuration-path chain group declaring parts s and t over a configured source."""

    OUTPUT_PARTS = ("s", "t")
    PROPERTY_MAPPING = {DefaultOptionKeys.in_features: PropertySpec("Source feature", context=True)}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        if str(feature_name).split("~")[0] != "fpart__cfg":
            return False
        return super().match_feature_group_criteria(feature_name, options, data_access_collection)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = {str(feature.name) for feature in features.features}
        assert names == {"fpart__cfg"}, f"a parts group must be handed the base name only, got {names}"
        return {**data, "fpart__cfg~s": ["alice", "bob"], "fpart__cfg~t": [1, 2]}


class FpartConfigSourceFG(DataCreatorFeatureGroup):
    """Root group serving the configured source column."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fpart__src"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"fpart__src": [1, 2]}


def test_filter_on_configuration_path_part_filters_rows(flight_server: Any) -> None:
    options = Options(context={DefaultOptionKeys.in_features: "fpart__src"})
    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("fpart__cfg~s", options), "equal", {"value": "alice"})
    result = MlodaTestRunner.run_api(
        Features([Feature("fpart__cfg~s", options)]),
        compute_frameworks=[PythonDictFramework],
        parallelization_modes={ParallelizationMode.SYNC},
        flight_server=flight_server,
        global_filter=global_filter,
        plugin_collector=PluginCollector.enabled_feature_groups({FpartConfigFG, FpartConfigSourceFG}),
    )

    assert len(result.results) == 1
    assert result.results[0] == {"fpart__cfg~s": ["alice"]}


def test_filter_on_literal_whole_name_with_tilde_still_applies(flight_server: Any) -> None:
    result = _run_part_filter(FpartLiteralFG, "fpart__lit~k", "fpart__lit~k", flight_server)

    assert len(result.results) == 1
    assert result.results[0] == {"fpart__lit~k": ["alice"]}


_ENABLED = PluginCollector.enabled_feature_groups({FilterOwnOutputRetrievalFG})

_EXPECTED_FILTERED_RESULT: dict[str, list[Any]] = {
    "retrieval__text": ["a", "b"],
    "retrieval__distance": [0.1, 0.4],
}


def _make_context_options() -> Options:
    """Fresh Options per feature: Options instances are mutated per feature."""
    return Options(context={"query": "q", "index_dir": "/idx"})


def test_filter_by_name_on_own_output_column_with_context_options(flight_server: Any) -> None:
    """Failure A: filter declared by name must not strip the consumer context keys into group.

    Currently the filter feature lands in its own FeatureSet whose options hold everything in
    group and an empty context, so calculate_feature raises ValueError. Expected: no crash,
    both requested columns present, rows filtered to distance <= 0.5.
    """
    features = Features(
        [
            Feature("retrieval__text", _make_context_options()),
            Feature("retrieval__distance", _make_context_options()),
        ]
    )

    global_filter = GlobalFilter()
    global_filter.add_filter("retrieval__distance", "max", {"value": 0.5})

    result = MlodaTestRunner.run_api(
        features,
        compute_frameworks=[PythonDictFramework],
        parallelization_modes={ParallelizationMode.SYNC},
        flight_server=flight_server,
        global_filter=global_filter,
        plugin_collector=_ENABLED,
    )

    assert len(result.results) == 1
    assert result.results[0] == _EXPECTED_FILTERED_RESULT


def test_filter_feature_with_matching_options_keeps_requested_column(flight_server: Any) -> None:
    """Failure B: the filter twin must not dedupe away the genuinely requested column.

    retrieval__text is requested BEFORE retrieval__distance so the engine creates the filter
    twin first; the requested retrieval__distance is then deduped against the twin and loses
    its initial_requested_data flag, dropping the column from the result. Expected: both
    requested columns present, rows filtered to distance <= 0.5.
    """
    features = Features(
        [
            Feature("retrieval__text", _make_context_options()),
            Feature("retrieval__distance", _make_context_options()),
        ]
    )

    global_filter = GlobalFilter()
    global_filter.add_filter(Feature("retrieval__distance", _make_context_options()), "max", {"value": 0.5})

    result = MlodaTestRunner.run_api(
        features,
        compute_frameworks=[PythonDictFramework],
        parallelization_modes={ParallelizationMode.SYNC},
        flight_server=flight_server,
        global_filter=global_filter,
        plugin_collector=_ENABLED,
    )

    assert len(result.results) == 1
    assert result.results[0] == _EXPECTED_FILTERED_RESULT


def test_unify_options_preserves_key_category() -> None:
    """unify_options must keep consumer group keys in group and consumer context keys in context."""
    global_filter = GlobalFilter()

    unified = global_filter.unify_options(Options(group={"g": 1}, context={"c": 2}), Options())

    assert "c" not in unified.group, f"context key 'c' must not land in group, got group={unified.group}"
    assert unified.group == {"g": 1}
    assert unified.context == {"c": 2}


@pytest.mark.parametrize(
    "filter_column, expected_applicable",
    [("fpart__base~s", True), ("fpart__base~other", False), ("fpart__base", True)],
)
def test_applicable_filters_matches_requested_output_parts(filter_column: str, expected_applicable: bool) -> None:
    """A filter on `<base>~<requested part>` is applicable; an unrequested part is not."""
    feature = Feature("fpart__base")
    feature.record_part("s")
    feature_set = FeatureSet([feature])
    single_filter = SingleFilter(filter_column, FilterType.MIN, {"value": 1})
    feature_set.filters = {single_filter}
    assert BaseFilterEngine.applicable_filters(feature_set) == ([single_filter] if expected_applicable else [])


def test_applicable_filters_none_filters_gives_empty() -> None:
    feature = Feature("fpart__base")
    feature.record_part("s")
    feature_set = FeatureSet([feature])
    feature_set.filters = None
    assert BaseFilterEngine.applicable_filters(feature_set) == []


class FpartTypedFG(DataCreatorFeatureGroup):
    """Typed parts plus plain sibling columns; records the names of each call."""

    OUTPUT_PARTS = ("region", "size", "ratio")
    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"fpart__typed", "fpart__typed_sib", "fpart__typed_other"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.calls.append(sorted(str(feature.name) for feature in features.features))
        return pa.table(
            {
                "fpart__typed": [1, 2],
                "fpart__typed~region": ["A", "B"],
                "fpart__typed~size": [1, 2],
                "fpart__typed~ratio": [1.0, 2.0],
                "fpart__typed_sib": ["A", "B"],
                "fpart__typed_other": [1.0, 2.0],
            }
        )


class FpartTypedSelfFilteringFG(FpartTypedFG):
    """Applies filters itself; records the filtered column names of each call."""

    seen_filters: ClassVar[list[list[str]]] = []

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.seen_filters.append(sorted(str(f.filter_feature.name) for f in features.filters or ()))
        return super().calculate_feature(data, features)


class FpartTypedFourRowFG(FpartTypedFG):
    """Four rows with uncorrelated parts, two of them strings."""

    OUTPUT_PARTS = ("region", "size", "zone")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                "fpart__typed": [1, 2, 3, 4],
                "fpart__typed~region": ["A", "A", "B", "B"],
                "fpart__typed~size": [1, 0, 1, 0],
                "fpart__typed~zone": ["A", "B", "A", "B"],
                "fpart__typed_sib": ["A", "A", "B", "B"],
                "fpart__typed_other": [1, 0, 1, 0],
            }
        )


def _run_typed(
    requests: list[tuple[str, DataType]],
    filtered: str,
    filter_type: DataType | None,
    value: Any = "A",
    feature_group: type[FpartTypedFG] = FpartTypedFG,
    more_filters: tuple[tuple[str, DataType, Any], ...] = (),
) -> list[dict[str, Any]]:
    FpartTypedFG.calls.clear()
    global_filter = GlobalFilter()
    for column, column_type, column_value in ((filtered, filter_type, value), *more_filters):
        global_filter.add_filter(Feature(column, data_type=column_type), "equal", {"value": column_value})
    results = mloda.run_all(
        [Feature(name, data_type=data_type) for name, data_type in requests],
        compute_frameworks=[PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({feature_group}),
        global_filter=global_filter,
    )
    return [table.to_pydict() for table in results]


_PLAN_LOGGER = "mloda.core.prepare.execution_plan"
_TWO_STEP_REQUESTS = [("fpart__typed", DataType.INT64), ("fpart__typed~ratio", DataType.DOUBLE)]


def _plan_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == _PLAN_LOGGER and r.levelno == logging.WARNING]


_WHOLE_ROW = {"fpart__typed": [1], "fpart__typed~region": ["A"], "fpart__typed~size": [1], "fpart__typed~ratio": [1.0]}
_WHOLE_ALL_ROWS = {
    "fpart__typed": [1, 2],
    "fpart__typed~region": ["A", "B"],
    "fpart__typed~size": [1, 2],
    "fpart__typed~ratio": [1.0, 2.0],
}


@pytest.mark.parametrize(
    "requests, filtered, expected",
    [
        pytest.param(
            [("fpart__typed", DataType.INT64)],
            "fpart__typed~region",
            {"fpart__typed": [1], "fpart__typed~region": ["A"], "fpart__typed~size": [1], "fpart__typed~ratio": [1.0]},
            id="part_filter_on_whole",
        ),
        pytest.param(
            [("fpart__typed~size", DataType.INT64)],
            "fpart__typed~region",
            {"fpart__typed~size": [1]},
            id="part_filter_on_other_part",
        ),
        pytest.param(
            [("fpart__typed", DataType.INT64)],
            "fpart__typed_sib",
            {"fpart__typed": [1], "fpart__typed~region": ["A"], "fpart__typed~size": [1], "fpart__typed~ratio": [1.0]},
            id="sibling_column_filter",
        ),
        pytest.param(
            [("fpart__typed~size", DataType.INT64), ("fpart__typed_other", DataType.DOUBLE)],
            "fpart__typed~region",
            {"fpart__typed~size": [1], "fpart__typed_other": [1.0]},
            id="two_types_and_names_in_one_step",
        ),
        pytest.param(
            [("fpart__typed", DataType.INT64), ("fpart__typed_sib", DataType.STRING)],
            "fpart__typed_sib",
            {**_WHOLE_ROW, "fpart__typed_sib": ["A"]},
            id="requested_sibling_filter",
        ),
        pytest.param(
            [("fpart__typed_sib", DataType.STRING), ("fpart__typed", DataType.INT64)],
            "fpart__typed_sib",
            {**_WHOLE_ROW, "fpart__typed_sib": ["A"]},
            id="requested_sibling_filter_first",
        ),
    ],
)
def test_typed_filter_applies_to_requests_of_another_type(
    requests: list[tuple[str, DataType]],
    filtered: str,
    expected: dict[str, list[Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        results = _run_typed(requests, filtered, DataType.STRING)

    assert {column: values for table in results for column, values in table.items()} == expected
    assert len(FpartTypedFG.calls) == 1, f"the filter column must join the call of its hosts: {FpartTypedFG.calls}"
    assert _plan_warnings(caplog) == []


@pytest.mark.parametrize(
    "requests, filtered, filter_type, expected",
    [
        pytest.param(_TWO_STEP_REQUESTS, "fpart__typed_sib", DataType.STRING, _WHOLE_ROW, id="third_type_sibling"),
        pytest.param(_TWO_STEP_REQUESTS, "fpart__typed~region", DataType.STRING, _WHOLE_ROW, id="third_type_part"),
        pytest.param(_TWO_STEP_REQUESTS, "fpart__typed_sib", None, _WHOLE_ROW, id="untyped_sibling"),
        pytest.param(_TWO_STEP_REQUESTS, "fpart__typed~region", None, _WHOLE_ROW, id="untyped_part"),
        pytest.param(
            [("fpart__typed", DataType.INT64), ("fpart__typed_sib", DataType.STRING)],
            "fpart__typed~region",
            DataType.STRING,
            {**_WHOLE_ROW, "fpart__typed_sib": ["A"]},
            id="part_filter_typed_as_the_sibling",
        ),
        pytest.param(
            [("fpart__typed", DataType.INT64), ("fpart__typed_other", DataType.DOUBLE)],
            "fpart__typed~region",
            None,
            {**_WHOLE_ROW, "fpart__typed_other": [1.0]},
            id="untyped_part_two_names",
        ),
    ],
)
def test_filter_column_reaches_every_step_of_another_type(
    requests: list[tuple[str, DataType]],
    filtered: str,
    filter_type: DataType | None,
    expected: dict[str, list[Any]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        results = _run_typed(requests, filtered, filter_type)

    assert len(results) == 2, results
    assert all(len(values) == 1 for table in results for values in table.values()), f"every step is filtered: {results}"
    assert {column: values for table in results for column, values in table.items()} == expected
    assert _plan_warnings(caplog) == []


@pytest.mark.parametrize("reverse", [False, True], ids=["whole_first", "column_first"])
@pytest.mark.parametrize(
    "feature_group, more_requests, expected",
    [
        pytest.param(FpartTypedFG, [], [{"fpart__typed~region": ["A"]}, _WHOLE_ALL_ROWS], id="column_alone"),
        pytest.param(
            FpartTypedFourRowFG,
            [("fpart__typed~zone", DataType.STRING)],
            [
                {"fpart__typed~region": ["A", "A"], "fpart__typed~zone": ["A", "B"]},
                {
                    "fpart__typed": [1, 2, 3, 4],
                    "fpart__typed~region": ["A", "A", "B", "B"],
                    "fpart__typed~size": [1, 0, 1, 0],
                    "fpart__typed~zone": ["A", "B", "A", "B"],
                },
            ],
            id="column_merged_with_another_part",
        ),
    ],
)
def test_requested_filter_column_leaves_the_other_type_unfiltered_and_warns(
    feature_group: type[FpartTypedFG],
    more_requests: list[tuple[str, DataType]],
    expected: list[dict[str, Any]],
    reverse: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    filtered = "fpart__typed~region"
    requests = [("fpart__typed", DataType.INT64), (filtered, DataType.STRING), *more_requests]

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        results = _run_typed(
            requests[::-1] if reverse else requests, filtered, DataType.STRING, feature_group=feature_group
        )

    assert sorted(results, key=len) == expected
    warnings = _plan_warnings(caplog)
    assert len(warnings) == 1, f"one WARNING for the unfiltered host: {warnings}"
    for name in ("fpart__typed", filtered):
        assert re.search(rf"(?<![\w~]){re.escape(name)}(?![\w~])", warnings[0]), warnings[0]
    assert feature_group.__name__ in warnings[0]
    assert "data type" in warnings[0]
    assert "fpart__typed~zone" not in warnings[0], "only the filter's own column is named"


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_filters_on_two_parts_both_apply_to_the_step_of_the_requested_part(reverse: bool) -> None:
    requests = [("fpart__typed_other", DataType.INT64), ("fpart__typed~region", DataType.STRING)]

    results = _run_typed(
        requests[::-1] if reverse else requests,
        "fpart__typed~size",
        DataType.INT64,
        value=1,
        feature_group=FpartTypedFourRowFG,
        more_filters=(("fpart__typed~region", DataType.STRING, "A"),),
    )

    assert sorted(results, key=str) == [{"fpart__typed_other": [1, 1]}, {"fpart__typed~region": ["A"]}]


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
@pytest.mark.parametrize(
    "requests",
    [
        pytest.param(
            [
                ("fpart__typed~size", None),
                ("fpart__typed~region", DataType.STRING),
                ("fpart__typed_other", DataType.INT64),
            ],
            id="column_merged_into_a_part",
        ),
        pytest.param(
            [
                ("fpart__typed~size", DataType.INT64),
                ("fpart__typed", None),
                ("fpart__typed_sib", None),
                ("fpart__typed~region", DataType.STRING),
            ],
            id="column_merged_into_the_whole",
        ),
    ],
)
def test_no_warning_when_every_step_is_filtered(
    requests: list[tuple[str, DataType | None]], reverse: bool, caplog: pytest.LogCaptureFixture
) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter("fpart__typed~region", "equal", {"value": "A"})

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        results = mloda.run_all(
            [Feature(name, data_type=data_type) for name, data_type in (requests[::-1] if reverse else requests)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({FpartTypedFourRowFG}),
            global_filter=global_filter,
        )

    tables = [table.to_pydict() for table in results]
    assert {name for name, _ in requests} <= {column for table in tables for column in table}
    assert all(len(values) == 2 for table in tables for values in table.values()), f"every step is filtered: {tables}"
    assert _plan_warnings(caplog) == []


def test_typed_filter_does_not_warn_when_the_other_step_already_makes_the_column(
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests = [("fpart__typed", DataType.INT64), ("fpart__typed_other", DataType.DOUBLE)]

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        results = _run_typed(requests, "fpart__typed_other", DataType.INT64, value=1)

    assert {column: values for table in results for column, values in table.items()} == {
        "fpart__typed": [1],
        "fpart__typed~region": ["A"],
        "fpart__typed~size": [1],
        "fpart__typed~ratio": [1.0],
        "fpart__typed_other": [1.0],
    }
    assert _plan_warnings(caplog) == []


def test_typed_filter_does_not_warn_when_the_group_applies_filters_itself(
    caplog: pytest.LogCaptureFixture,
) -> None:
    FpartTypedSelfFilteringFG.seen_filters.clear()
    requests = [("fpart__typed", DataType.INT64), ("fpart__typed~region", DataType.STRING)]

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        _run_typed(requests, "fpart__typed~region", DataType.STRING, feature_group=FpartTypedSelfFilteringFG)

    assert FpartTypedSelfFilteringFG.seen_filters == [["fpart__typed~region"]] * 2, "every step gets the filter"
    assert _plan_warnings(caplog) == []


def test_wrongly_typed_filter_still_raises() -> None:
    with pytest.raises(DataTypeMismatchError, match="fpart__typed_sib"):
        _run_typed([("fpart__typed", DataType.INT64)], "fpart__typed_sib", DataType.INT64)

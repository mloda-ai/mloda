"""Pins each operation family's group/implementation contract and that plugins import through mloda.provider."""

from __future__ import annotations

import ast
import importlib
import inspect
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.framework_adapter import PandasAdapter, PolarsLazyAdapter, PyArrowAdapter, PythonDictAdapter
from mloda._testing.operation_group_shape import check_operation_group_shape
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.code_closure import closure_parts
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser_mixin import (
    FeatureChainParserMixin,
)
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.implementation import Implementation, loaded_implementations
from mloda.core.abstract_plugins.operation_feature_group import OperationFeatureGroup
from mloda.provider import DefaultOptionKeys, FeatureSet
from mloda.user import Feature, Options, PluginLoader
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pandas import PandasAggregation
from mloda_plugins.feature_group.experimental.aggregated_feature_group.polars_lazy import PolarsLazyAggregation
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pyarrow import PyArrowAggregation
from mloda_plugins.feature_group.experimental.aggregated_feature_group.python_dict import PythonDictAggregation
from mloda_plugins.feature_group.experimental.clustering.base import ClusteringFeatureGroup
from mloda_plugins.feature_group.experimental.clustering.pandas import PandasClustering
from mloda_plugins.feature_group.experimental.forecasting.pandas import PandasForecasting
from mloda_plugins.feature_group.experimental.data_quality.missing_value.base import MissingValueFeatureGroup
from mloda_plugins.feature_group.experimental.data_quality.missing_value.pandas import PandasMissingValueImputation
from mloda_plugins.feature_group.experimental.data_quality.missing_value.pyarrow import PyArrowMissingValueImputation
from mloda_plugins.feature_group.experimental.data_quality.missing_value.python_dict import (
    PythonDictMissingValueImputation,
)
from mloda_plugins.feature_group.experimental.dimensionality_reduction.base import DimensionalityReductionFeatureGroup
from mloda_plugins.feature_group.experimental.dimensionality_reduction.pandas import PandasDimensionalityReduction
from mloda_plugins.feature_group.experimental.forecasting.base import ForecastingFeatureGroup
from mloda_plugins.feature_group.experimental.geo_distance.base import GeoDistanceFeatureGroup
from mloda_plugins.feature_group.experimental.geo_distance.pandas import PandasGeoDistance
from mloda_plugins.feature_group.experimental.node_centrality.base import NodeCentralityFeatureGroup
from mloda_plugins.feature_group.experimental.node_centrality.pandas import PandasNodeCentrality
from mloda_plugins.feature_group.experimental.sklearn.encoding.base import EncodingFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.encoding.pandas import PandasEncoding
from mloda_plugins.feature_group.experimental.sklearn.pipeline.base import SklearnPipelineFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.pipeline.pandas import PandasSklearnPipeline
from mloda_plugins.feature_group.experimental.sklearn.scaling.base import ScalingFeatureGroup
from mloda_plugins.feature_group.experimental.sklearn.scaling.pandas import PandasScaling
from mloda_plugins.feature_group.experimental.text_cleaning.base import TextCleaningFeatureGroup
from mloda_plugins.feature_group.experimental.text_cleaning.pandas import PandasTextCleaning
from mloda_plugins.feature_group.experimental.text_cleaning.python_dict import PythonDictTextCleaning
from mloda_plugins.feature_group.experimental.time_window.base import TimeWindowFeatureGroup
from mloda_plugins.feature_group.experimental.time_window.pandas import PandasTimeWindow
from mloda_plugins.feature_group.experimental.time_window.pyarrow import PyArrowTimeWindow

from tests.test_plugins.feature_group.experimental.core_input_check import assert_core_rejects_missing_input
from tests.test_plugins.feature_group.experimental.zero_row_result_type_test_mixin import edit_columns

_REPO_ROOT = Path(__file__).resolve().parents[4]
SCAN_ROOT = _REPO_ROOT / "mloda_plugins" / "feature_group" / "experimental"
assert SCAN_ROOT.exists(), f"experimental plugin root not found: {SCAN_ROOT}"

# The core package a plugin module must never import from: the facade is the authoring surface.
CORE_CHAINER_PACKAGE = "mloda.core.abstract_plugins.components.feature_chainer"

# Lower bounds only, so a broken glob or a wrong root cannot make the widened sweeps pass vacuously.
MIN_EXPERIMENTAL_MODULES = 40


def _module_name_of(path: Path) -> str:
    """Dotted module name of a plugin file, derived from the scan root so no path is hard-coded."""
    relative = path.relative_to(SCAN_ROOT.parents[2])
    return ".".join(relative.with_suffix("").parts)


def _imported_modules(path: Path) -> set[str]:
    """Every module name the import statements of one file reference."""
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _family_declarations() -> dict[Path, type[Any]]:
    """The family base of every directory under the scan root that owns a base.py, keyed by directory."""
    declarations: dict[Path, type[Any]] = {}
    for path in sorted(SCAN_ROOT.rglob("base.py")):
        families = _mixin_subclasses_defined_in(_module_name_of(path))
        assert len(families) == 1, f"{path.relative_to(SCAN_ROOT)} defines {len(families)} mixin classes, expected 1"
        declarations[path.parent] = families[0]
    return declarations


def _mixin_subclasses_defined_in(module_name: str) -> list[type[Any]]:
    """The FeatureChainParserMixin subclasses a module defines itself, ignoring imported ones."""
    module = importlib.import_module(module_name)
    return [
        member
        for _name, member in inspect.getmembers(module, inspect.isclass)
        if issubclass(member, FeatureChainParserMixin) and member.__module__ == module_name
    ]


def test_experimental_plugins_import_the_chainer_through_the_facade() -> None:
    """Plugin modules import the chainer API through mloda.provider, never the core package."""
    offenders: list[str] = []
    visited = 0
    for path in sorted(SCAN_ROOT.rglob("*.py")):
        visited += 1
        deep = sorted(
            module
            for module in _imported_modules(path)
            if module == CORE_CHAINER_PACKAGE or module.startswith(f"{CORE_CHAINER_PACKAGE}.")
        )
        if deep:
            offenders.append(f"{path.relative_to(SCAN_ROOT)} imports {deep}")
    assert offenders == [], f"plugin modules must import from mloda.provider, not the core path: {offenders}"
    assert visited >= MIN_EXPERIMENTAL_MODULES, (
        f"sweep visited only {visited} modules under {SCAN_ROOT}: the sweep root is wrong or the glob broke"
    )


def _perform(name: str) -> Any:
    return lambda impl: getattr(impl, name)


def _columns(impl: Any) -> Any:
    return impl.compute_framework.extract_column_names


def _kwargs(**extra: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {"add_column": _perform("_add_result_to_data")}
    spec.update(extra)
    return spec


_ABSENT_OLD_HOOKS = ("_get_available_columns", "_check_source_features_exist")

# (group, implementations, loop method name, feature name, expected keyword callables per implementation)
OPERATION_FAMILIES: dict[str, tuple[type[Any], list[type[Any]], str, str, list[dict[str, Any]]]] = {
    "aggregation": (
        AggregatedFeatureGroup,
        [PandasAggregation, PyArrowAggregation, PolarsLazyAggregation, PythonDictAggregation],
        "aggregate",
        "sales__sum_aggr",
        [
            _kwargs(
                columns=_columns,
                perform=_perform("_perform_aggregation"),
                column_semantics=lambda impl: impl._value_semantics,
            )
        ]
        * 3
        + [
            _kwargs(
                columns=_columns,
                perform=_perform("_perform_aggregation"),
                column_semantics=lambda impl: impl.compute_framework.column_semantics,
            )
        ],
    ),
    "time_window": (
        TimeWindowFeatureGroup,
        [PandasTimeWindow, PyArrowTimeWindow],
        "window",
        "temperature__avg_3_day_window",
        [
            _kwargs(
                columns=_columns,
                perform=_perform("_perform_window_operation"),
                column_semantics=lambda _impl: PandasDataFrame.column_semantics,
            ),
            _kwargs(
                columns=_columns,
                perform=_perform("_perform_window_operation"),
                column_semantics=lambda _impl: PyArrowTable.column_semantics,
            ),
        ],
    ),
    "clustering": (
        ClusteringFeatureGroup,
        [PandasClustering],
        "cluster",
        "a__cluster_kmeans_2",
        [
            _kwargs(
                columns=_columns,
                perform=_perform("_perform_clustering"),
                perform_with_probabilities=_perform("_perform_clustering_with_probabilities"),
            )
        ],
    ),
    "forecasting": (
        ForecastingFeatureGroup,
        [PandasForecasting],
        "forecast",
        "sales__linear_forecast_7day",
        [
            _kwargs(
                columns=_columns,
                perform=_perform("_perform_forecasting"),
                perform_with_confidence=_perform("_perform_forecasting_with_confidence"),
                column_semantics=lambda _impl: PandasDataFrame.column_semantics,
            )
        ],
    ),
    "dimensionality_reduction": (
        DimensionalityReductionFeatureGroup,
        [PandasDimensionalityReduction],
        "reduce",
        "a,b,c__pca_2d",
        [_kwargs(perform=_perform("_perform_reduction"))],
    ),
    "node_centrality": (
        NodeCentralityFeatureGroup,
        [PandasNodeCentrality],
        "centrality",
        "user__degree_centrality",
        [_kwargs(perform=_perform("_calculate_centrality"))],
    ),
    "missing_value": (
        MissingValueFeatureGroup,
        [PandasMissingValueImputation, PyArrowMissingValueImputation, PythonDictMissingValueImputation],
        "impute",
        "income__mean_imputed",
        [_kwargs(columns=_columns, perform=_perform("_perform_imputation"))] * 3,
    ),
    "text_cleaning": (
        TextCleaningFeatureGroup,
        [PandasTextCleaning, PythonDictTextCleaning],
        "clean",
        "text__cleaned_text",
        [_kwargs(source_text=_perform("_get_source_text"), apply=_perform("_apply_operation"))] * 2,
    ),
    "geo_distance": (
        GeoDistanceFeatureGroup,
        [PandasGeoDistance],
        "measure",
        "a&b__haversine_distance",
        [_kwargs(distance=_perform("_calculate_distance"))],
    ),
    "scaling": (
        ScalingFeatureGroup,
        [PandasScaling],
        "scale",
        "income__standard_scaled",
        [_kwargs(training_data=_perform("_extract_training_data"), apply=_perform("_apply_scaler"))],
    ),
    "encoding": (
        EncodingFeatureGroup,
        [PandasEncoding],
        "encode",
        "category__onehot_encoded",
        [_kwargs(training_data=_perform("_extract_training_data"), apply=_perform("_apply_encoder"))],
    ),
    "sklearn_pipeline": (
        SklearnPipelineFeatureGroup,
        [PandasSklearnPipeline],
        "run_pipeline",
        "a,b__sklearn_pipeline_scaling",
        [_kwargs(training_data=_perform("_extract_training_data"), apply=_perform("_apply_pipeline"))],
    ),
}

OPERATION_GROUPS = [(family[0]) for family in OPERATION_FAMILIES.values()]
GROUP_IDS = list(OPERATION_FAMILIES)
IMPLEMENTATION_CASES = [
    pytest.param(name, impl, id=f"{name}-{impl.__name__}")
    for name, family in OPERATION_FAMILIES.items()
    for impl in family[1]
]
DELEGATION_CASES = [
    pytest.param(name, impl, family[4][index], id=f"{name}-{impl.__name__}")
    for name, family in OPERATION_FAMILIES.items()
    for index, impl in enumerate(family[1])
]


@pytest.mark.parametrize("group", OPERATION_GROUPS, ids=GROUP_IDS)
def test_operation_group_is_concrete(group: type[Any]) -> None:
    assert not inspect.isabstract(group)


def test_operation_family_bases_under_the_scan_root_are_exactly_the_table_groups() -> None:
    discovered = {family for family in _family_declarations().values() if issubclass(family, OperationFeatureGroup)}
    assert discovered == set(OPERATION_GROUPS)


@pytest.mark.parametrize("group", OPERATION_GROUPS, ids=GROUP_IDS)
def test_operation_group_shape_check_passes(group: type[Any]) -> None:
    assert check_operation_group_shape(group).failures == ()


EXPECTED_CONTRACT_VERSION: dict[type[Any], int] = {TimeWindowFeatureGroup: 2, ForecastingFeatureGroup: 2}


@pytest.mark.parametrize("group", OPERATION_GROUPS, ids=GROUP_IDS)
def test_core_operation_bases_pin_contract_version(group: type[Any]) -> None:
    assert group.CONTRACT_VERSION == EXPECTED_CONTRACT_VERSION.get(group, 1)


@pytest.mark.parametrize(("name", "impl"), IMPLEMENTATION_CASES)
def test_divergence_subtypes_are_subtypes_of_the_group(name: str, impl: type[Any]) -> None:
    group = OPERATION_FAMILIES[name][0]
    declared = set().union(*(record.subtypes for record in impl.divergences))
    assert declared <= set(group.subtype_universe())


@pytest.mark.parametrize(("name", "impl"), IMPLEMENTATION_CASES)
def test_implementation_serves_its_group(name: str, impl: type[Any]) -> None:
    group = OPERATION_FAMILIES[name][0]
    assert impl.__bases__ == (Implementation,)
    assert impl.feature_group is group
    assert not inspect.isabstract(impl)
    for hook in _ABSENT_OLD_HOOKS:
        assert not hasattr(impl, hook)
    assert impl.compute_framework in group.compute_framework_definition()
    group_part = f"{group.__module__}:{group.__name__}:"
    assert any(part.startswith(group_part) for part in closure_parts(impl, include_dependencies=False))


@pytest.mark.parametrize(("name", "impl", "expected"), DELEGATION_CASES)
def test_calculate_delegates_to_the_group_it_is_handed(name: str, impl: type[Any], expected: dict[str, Any]) -> None:
    _group, _impls, loop, feature_name, _specs = OPERATION_FAMILIES[name]
    group = Mock()
    data = {"a": [1]}
    feature_set = FeatureSet()
    feature_set.add(Feature(feature_name))

    result = impl.calculate(group, data, feature_set, None)

    getattr(group, loop).assert_called_once_with(
        data, feature_set, **{key: resolve(impl) for key, resolve in expected.items()}
    )
    assert result is getattr(group, loop).return_value


_ROWS = 12
_DAYS = [datetime(2024, 1, 1) + timedelta(days=i) for i in range(_ROWS)]
_NUMBERS = [float(i + 1) for i in range(_ROWS)]
_GEO_POINTS = [[50.0 + i * 0.1, 8.0 + i * 0.1] for i in range(_ROWS)]
_NUMERIC_COLUMNS: dict[str, list[Any]] = {
    "a": _NUMBERS,
    "b": [float((i * 7) % 5) for i in range(_ROWS)],
    "c": [float((i * 3) % 4) for i in range(_ROWS)],
}


def _numeric_table() -> TypedTestData:
    return TypedTestData({name: (DataType.DOUBLE, values) for name, values in _NUMERIC_COLUMNS.items()})


def _time_table() -> TypedTestData:
    return TypedTestData(
        {
            "temperature": (DataType.DOUBLE, _NUMBERS),
            "sales": (DataType.DOUBLE, _NUMBERS),
            "reference_time": (DataType.TIMESTAMP_MICROS, _DAYS),
            "ts": (DataType.TIMESTAMP_MICROS, _DAYS),
        }
    )


def _node_table() -> TypedTestData:
    users = [f"u{i % 4}" for i in range(_ROWS)]
    targets = [f"u{(i + 1) % 4}" for i in range(_ROWS)]
    return TypedTestData(
        {
            "user": (DataType.STRING, users),
            "source": (DataType.STRING, users),
            "target": (DataType.STRING, targets),
            "w": (DataType.DOUBLE, _NUMBERS),
        }
    )


def _missing_value_table() -> TypedTestData:
    income: list[Any] = [None if i % 4 == 0 else v for i, v in enumerate(_NUMBERS)]
    return TypedTestData(
        {
            "income": (DataType.DOUBLE, income),
            "region": (DataType.STRING, ["n" if i % 2 else "s" for i in range(_ROWS)]),
        }
    )


# One frame builder per family (a superset of columns) and the option variants that change the declared inputs.
# The shipped groups shape suite runs each variant too, so do not narrow one without checking it.
LOOP_INPUT_CASES: dict[str, tuple[Callable[[], TypedTestData], list[Options]]] = {
    "aggregation": (lambda: TypedTestData({"sales": (DataType.DOUBLE, _NUMBERS)}), [Options()]),
    "time_window": (
        _time_table,
        [Options(), Options({DefaultOptionKeys.reference_time: "ts"})],
    ),
    "clustering": (_numeric_table, [Options(), Options({"output_probabilities": True})]),
    "forecasting": (
        _time_table,
        [
            Options(),
            Options({DefaultOptionKeys.reference_time: "ts"}),
            Options({"output_confidence_intervals": True}),
        ],
    ),
    "dimensionality_reduction": (_numeric_table, [Options()]),
    "node_centrality": (_node_table, [Options(), Options({"weight_column": "w"})]),
    "missing_value": (_missing_value_table, [Options(), Options({"group_by_features": ["region"]})]),
    "text_cleaning": (
        lambda: TypedTestData({"text": (DataType.STRING, ["Hello, The World!"] * _ROWS)}),
        [
            Options({"cleaning_operations": ("normalize",)}),
            Options({"cleaning_operations": ("normalize", "remove_punctuation")}),
        ],
    ),
    "geo_distance": (
        lambda: TypedTestData({"a": (DataType.LIST, _GEO_POINTS), "b": (DataType.LIST, list(reversed(_GEO_POINTS)))}),
        [Options()],
    ),
    "scaling": (lambda: TypedTestData({"income": (DataType.DOUBLE, _NUMBERS)}), [Options()]),
    "encoding": (
        lambda: TypedTestData({"category": (DataType.STRING, ["x", "y", "z"] * (_ROWS // 3))}),
        [Options()],
    ),
    "sklearn_pipeline": (_numeric_table, [Options()]),
}

ADAPTERS: dict[type[ComputeFramework], FrameworkAdapter] = {
    PandasDataFrame: PandasAdapter(),
    PyArrowTable: PyArrowAdapter(),
    PolarsLazyDataFrame: PolarsLazyAdapter(),
    PythonDictFramework: PythonDictAdapter(),
}


def _label_value(value: Any) -> str:
    if isinstance(value, (set, frozenset)):
        value = sorted(str(item) for item in value)
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def _variant_label(options: Options) -> str:
    return (
        "+".join(f"{key}={_label_value(options.get(key))}" for key in sorted(str(k) for k in options.keys()))
        or "default"
    )


LOOP_INPUT_PARAMS = [
    pytest.param(
        name,
        impl,
        options,
        id=f"{name}-{impl.__name__}-{_variant_label(options)}",
        marks=pytest.mark.skipif(
            not impl.compute_framework.is_available(),
            reason=f"{impl.compute_framework.__name__} dependency not installed",
        ),
    )
    for name, family in OPERATION_FAMILIES.items()
    for impl in family[1]
    for options in LOOP_INPUT_CASES.get(name, (None, []))[1]
]


def test_loop_input_cases_cover_every_operation_family() -> None:
    assert set(LOOP_INPUT_CASES) == set(OPERATION_FAMILIES)
    assert all(variants for _builder, variants in LOOP_INPUT_CASES.values())
    frameworks = {impl.compute_framework for family in OPERATION_FAMILIES.values() for impl in family[1]}
    assert frameworks <= set(ADAPTERS)


@pytest.mark.parametrize(("name", "impl", "options"), LOOP_INPUT_PARAMS)
def test_loop_runs_on_declared_inputs_only(name: str, impl: type[Any], options: Options) -> None:
    group = OPERATION_FAMILIES[name][0]
    feature = Feature(OPERATION_FAMILIES[name][3], options)
    declared = group.declared_input_features(feature.options, feature.name)
    assert declared is not None
    inputs = LOOP_INPUT_CASES[name][0]()
    declared_names = {str(f.name) for f in declared}
    assert declared_names <= set(inputs.types)
    table = edit_columns(inputs, drop=[column for column in inputs.types if column not in declared_names])
    data = ADAPTERS[impl.compute_framework].from_typed(table)
    feature_set = FeatureSet()
    feature_set.add(feature)
    feature_set.materialize_option_defaults(group)

    result = impl.calculate(group, data, feature_set, None)

    columns = {str(c) for c in impl.compute_framework.extract_column_names(result)}
    output = str(feature.name)
    assert any(c == output or c.startswith(f"{output}~") for c in columns), columns


def _dropped_input_cases() -> list[Any]:
    cases = []
    for name, family in OPERATION_FAMILIES.items():
        for impl in family[1]:
            skip = pytest.mark.skipif(not impl.compute_framework.is_available(), reason="dependency not installed")
            for options in LOOP_INPUT_CASES[name][1]:
                declared = family[0].declared_input_features(options, family[3])
                assert declared is not None
                for dropped in sorted(str(f.name) for f in declared):
                    label = f"{name}-{impl.__name__}-{_variant_label(options)}-{dropped}"
                    cases.append(pytest.param(name, impl, options, dropped, id=label, marks=skip))
    return cases


@pytest.mark.parametrize(("name", "impl", "options", "dropped"), _dropped_input_cases())
def test_core_rejects_each_dropped_declared_input(name: str, impl: type[Any], options: Options, dropped: str) -> None:
    feature = Feature(OPERATION_FAMILIES[name][3], options)
    table = LOOP_INPUT_CASES[name][0]()
    assert dropped in table.types
    table = edit_columns(table, add={"spare": (DataType.INT64, [0] * table.row_count)}, drop=[dropped])
    data = ADAPTERS[impl.compute_framework].from_typed(table)

    assert_core_rejects_missing_input(impl, data, feature, (dropped,))


def test_every_shipped_implementation_is_in_the_operation_families() -> None:
    """Covers operation groups only; source groups' Implementations are not shape-run."""
    PluginLoader.all()
    shipped = {
        f"{impl.__module__}.{impl.__qualname__}"
        for impl in loaded_implementations()
        if impl.__module__.startswith("mloda_plugins.") and issubclass(impl.feature_group, OperationFeatureGroup)
    }
    tabled = {f"{impl.__module__}.{impl.__qualname__}" for family in OPERATION_FAMILIES.values() for impl in family[1]}
    assert shipped
    assert shipped <= tabled, f"add these to OPERATION_FAMILIES: {sorted(shipped - tabled)}"

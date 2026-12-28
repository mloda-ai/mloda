"""Unit tests for filter column dtype compatibility validation.

Tests the dtype classification, filter value extraction, and base class
defaults added to ComputeFramework (issue #371). Framework-specific
_extract_column_dtype tests live in the DtypeExtractionSuite.
"""

from typing import Any
from uuid import uuid4

import pandas as pd
import pytest

from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.provider import DataCreatorFeatureGroup, FeatureSet
from mloda.user import Feature, GlobalFilter, PluginCollector, SingleFilter, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame


class TestIsStringDtype:
    def test_pyarrow_string(self) -> None:
        assert ComputeFramework._is_string_dtype("string") is True

    def test_pyarrow_utf8(self) -> None:
        assert ComputeFramework._is_string_dtype("utf8") is True

    def test_pyarrow_large_string(self) -> None:
        assert ComputeFramework._is_string_dtype("large_string") is True

    def test_pandas_object(self) -> None:
        assert ComputeFramework._is_string_dtype("object") is True

    def test_sql_varchar(self) -> None:
        assert ComputeFramework._is_string_dtype("varchar") is True

    def test_sql_text(self) -> None:
        assert ComputeFramework._is_string_dtype("text") is True

    def test_int64_is_not_string(self) -> None:
        assert ComputeFramework._is_string_dtype("int64") is False

    def test_float64_is_not_string(self) -> None:
        assert ComputeFramework._is_string_dtype("float64") is False

    def test_python_dict_str(self) -> None:
        assert ComputeFramework._is_string_dtype("str") is True

    def test_struct_is_not_string(self) -> None:
        assert ComputeFramework._is_string_dtype("structtype()") is False

    def test_bool_is_not_string(self) -> None:
        assert ComputeFramework._is_string_dtype("bool") is False


class TestIsNumericDtype:
    def test_int64(self) -> None:
        assert ComputeFramework._is_numeric_dtype("int64") is True

    def test_float64(self) -> None:
        assert ComputeFramework._is_numeric_dtype("float64") is True

    def test_double(self) -> None:
        assert ComputeFramework._is_numeric_dtype("double") is True

    def test_uint32(self) -> None:
        assert ComputeFramework._is_numeric_dtype("uint32") is True

    def test_decimal(self) -> None:
        assert ComputeFramework._is_numeric_dtype("decimal128(10, 2)") is True

    def test_string_is_not_numeric(self) -> None:
        assert ComputeFramework._is_numeric_dtype("string") is False

    def test_bool_is_not_numeric(self) -> None:
        assert ComputeFramework._is_numeric_dtype("bool") is False


class TestExtractColumnDtypeBaseReturnsNone:
    def test_base_class_returns_none(self) -> None:
        class MinimalFramework(ComputeFramework):
            def _extract_column_names(self, data: object) -> set[str]:
                return set()

        fw = MinimalFramework(
            mode=ParallelizationMode.SYNC,
            children_if_root=frozenset(),
            uuid=uuid4(),
        )
        assert fw._extract_column_dtype(None, "col") is None


class TestCollectFilterValues:
    def test_equal_filter(self) -> None:
        from mloda.core.filter.single_filter import SingleFilter

        sf = SingleFilter("col", "equal", {"value": "active"})
        values = ComputeFramework._collect_filter_values(sf)
        assert values == ["active"]

    def test_range_filter(self) -> None:
        from mloda.core.filter.single_filter import SingleFilter

        sf = SingleFilter("col", "range", {"min": 0, "max": 100})
        values = ComputeFramework._collect_filter_values(sf)
        assert 0 in values
        assert 100 in values

    def test_categorical_inclusion_filter(self) -> None:
        from mloda.core.filter.single_filter import SingleFilter

        sf = SingleFilter("col", "categorical_inclusion", {"values": ["a", "b", "c"]})
        values = ComputeFramework._collect_filter_values(sf)
        assert values == ["a", "b", "c"]

    def test_min_filter(self) -> None:
        from mloda.core.filter.single_filter import SingleFilter

        sf = SingleFilter("col", "min", {"min": 5})
        values = ComputeFramework._collect_filter_values(sf)
        assert values == [5]


NUMERIC_FILTERS = [
    pytest.param("min", {"value": 2}, id="min"),
    pytest.param("max", {"value": 2}, id="max"),
    pytest.param("range", {"min": 1, "max": 3}, id="range"),
    pytest.param("equal", {"value": 2}, id="equal"),
]


class UntypedEmptyFilterRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"untyped_filter_x", "untyped_filter_y"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"untyped_filter_x": [], "untyped_filter_y": []}


@pytest.mark.parametrize(
    "filter_type,parameter", [*NUMERIC_FILTERS, pytest.param("equal", {"value": "a"}, id="string_equal")]
)
def test_filter_on_an_untyped_empty_column_returns_zero_rows(filter_type: str, parameter: dict[str, Any]) -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter("untyped_filter_x", filter_type, parameter)

    result = mloda.run_all(
        [Feature("untyped_filter_x"), Feature("untyped_filter_y")],
        compute_frameworks=[PandasDataFrame],
        global_filter=global_filter,
        plugin_collector=PluginCollector.enabled_feature_groups({UntypedEmptyFilterRoot}),
    )

    assert len(result) == 1
    assert len(result[0]) == 0
    assert set(result[0].columns) == {"untyped_filter_x", "untyped_filter_y"}


def _filter_object_column(values: list[Any], filter_type: str, parameter: dict[str, Any]) -> Any:
    """Run the framework's filter validation and elimination on an object column."""
    single_filter = SingleFilter("rv", filter_type, parameter)

    class _FeaturesStub:
        filter_engine = PandasDataFrame.filter_engine
        filters = {single_filter}

        @staticmethod
        def get_all_names() -> set[str]:
            return {"rv"}

        @staticmethod
        def filters_reapplied(feature_group: Any) -> bool:
            return True

    framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    data = pd.DataFrame({"rv": pd.Series(values, dtype=object)})
    return framework.run_final_filter(data, _FeaturesStub())


@pytest.mark.parametrize("filter_type,parameter", NUMERIC_FILTERS)
def test_numeric_filter_removes_the_rows_of_an_all_null_object_column(
    filter_type: str, parameter: dict[str, Any]
) -> None:
    result = _filter_object_column([None, None], filter_type, parameter)

    assert len(result) == 0
    assert list(result.columns) == ["rv"]


@pytest.mark.parametrize("values", [["a", "b"], [None, "b"]], ids=["strings", "strings_and_null"])
@pytest.mark.parametrize("filter_type,parameter", NUMERIC_FILTERS)
def test_numeric_filter_on_an_object_column_of_strings_raises(
    filter_type: str, parameter: dict[str, Any], values: list[Any]
) -> None:
    with pytest.raises(ValueError, match="expects numeric comparison"):
        _filter_object_column(values, filter_type, parameter)

"""Tests for improved error messages in ComputeFramework, including the held column refusal."""

from collections.abc import Callable
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest

from mloda._testing.framework_adapter import DuckDBAdapter, SqliteAdapter
from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.filter.global_filter import GlobalFilter
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


class DictComputeFramework(ComputeFramework):
    """Test compute framework that expects dict data."""

    @classmethod
    def expected_data_framework(cls) -> Any:
        return dict


def _make_cfw(framework: type[ComputeFramework] = DictComputeFramework) -> ComputeFramework:
    cfw = framework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    return cfw


class _UnrelatedError(Exception):
    pass


_UNRAISED = _UnrelatedError("not a missing column")


class _RaisingFeatureGroup(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        raise _UNRAISED


class _MissingCalculateFeatureGroup(FeatureGroup):
    """Defines no calculate_feature."""


class _NoneFeatureGroup(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return None


@pytest.mark.parametrize("group", [_MissingCalculateFeatureGroup, _NoneFeatureGroup])
def test_missing_or_none_calculate_feature_names_the_group(group: type[FeatureGroup]) -> None:
    with pytest.raises(ValueError, match=rf"{group.__name__}: calculate_feature is missing or returned None"):
        _make_cfw().run_calculation(group, FeatureSet([Feature("a")]), location=None)


class TestIsMissingColumnError:
    def test_default_is_false(self) -> None:
        assert ComputeFramework.is_missing_column_error(KeyError("x")) is False
        assert DictComputeFramework.is_missing_column_error(_UnrelatedError("x")) is False

    def test_non_matching_error_from_calculate_feature_passes_through_unchanged(self) -> None:
        cfw = _make_cfw()
        with pytest.raises(_UnrelatedError) as excinfo:
            cfw.run_calculation(_RaisingFeatureGroup, FeatureSet([Feature("a")]), location=None)
        assert excinfo.value is _UNRAISED


class _MissingColumn(Exception):
    pass


class MissingColumnComputeFramework(DictComputeFramework):
    """Treats _MissingColumn as a missing-column error and raises it from transform."""

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        return isinstance(error, _MissingColumn)

    def transform(self, data: Any, feature_names: Any) -> Any:
        raise _MissingColumn("no such column")


class _ListFeatureGroup(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return [1]


class _MissingColumnInSaveFeatureGroup(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return {"a": [1]}


class TestMissingColumnAfterSave:
    def test_a_missing_column_after_a_successful_save_is_still_made_helpful(self) -> None:
        cfw = MissingColumnComputeFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        calls: list[int] = []

        with pytest.raises(ValueError, match="input_features"):
            cfw.run_calculation(
                _ListFeatureGroup, FeatureSet([Feature("a")]), location=None, after_calculate=lambda: calls.append(1)
            )
        assert calls == [1]

    def test_a_missing_column_error_raised_by_the_save_keeps_its_type(self) -> None:
        cfw = MissingColumnComputeFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())

        def failing_save() -> None:
            raise _MissingColumn("from saver")

        with pytest.raises(_MissingColumn, match="from saver"):
            cfw.run_calculation(
                _MissingColumnInSaveFeatureGroup,
                FeatureSet([Feature("a")]),
                location=None,
                after_calculate=failing_save,
            )


class TestValidateExpectedFrameworkErrorMessage:
    """Tests for validate_expected_framework error message clarity."""

    def test_error_contains_actual_type(self) -> None:
        cfw = _make_cfw()
        cfw.data = [1, 2, 3]

        with pytest.raises(ValueError, match="list"):
            cfw.validate_expected_framework()

    def test_error_contains_expected_type(self) -> None:
        cfw = _make_cfw()
        cfw.data = [1, 2, 3]

        with pytest.raises(ValueError, match="Expected type: dict"):
            cfw.validate_expected_framework()

    def test_error_contains_framework_name(self) -> None:
        cfw = _make_cfw()
        cfw.data = [1, 2, 3]

        with pytest.raises(ValueError, match="DictComputeFramework"):
            cfw.validate_expected_framework()

    def test_error_contains_guidance(self) -> None:
        cfw = _make_cfw()
        cfw.data = [1, 2, 3]

        with pytest.raises(ValueError, match="calculate_feature"):
            cfw.validate_expected_framework()


class _ConcatScore(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return pd.concat([data, data[["score"]] * 2], axis=1)


class _InsertScore(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        data.insert(0, "score", [9, 9, 9], allow_duplicates=True)
        return data


class _ProjectScore(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        projection = "*, x * 100 AS score"
        return data.project(projection) if hasattr(data, "project") else data.select(_raw_sql=projection)


class _ConcatAll(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return pd.concat([data, data], axis=1)


class _ArrayScore(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return pa.array([9, 9, 9])


class _AppendScorePart(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return data.append_column("score~part", pa.array([9, 9, 9]))


class _AppendScoreAndOther(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return data.append_column("score", pa.array([9, 9, 9])).append_column("other", pa.array([9, 9, 9]))


class _RootRepeat(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return _arrow("score", "score")


class _ListedColumnsFramework(ComputeFramework):
    @classmethod
    def _column_list(cls, data: Any) -> list[str]:
        return ["a", "b", "a"]


def test_extract_column_names_derives_from_the_column_list() -> None:
    assert _ListedColumnsFramework.extract_column_names(object()) == {"a", "b"}


class _NoColumnListFramework(ComputeFramework):
    @classmethod
    def expected_data_framework(cls) -> Any:
        return pa.Table

    @classmethod
    def extract_column_names(cls, data: Any) -> set[str]:
        return set(data.column_names)


def _arrow(*names: str) -> Any:
    return pa.Table.from_arrays([pa.array([1, 2, 3]) for _ in names], names=list(names))


def _frame() -> Any:
    return pd.DataFrame({"score": [1, 2, 3], "x": [4, 5, 6]})


def _score_set(name: str = "score", filtered: bool = False) -> FeatureSet:
    features = FeatureSet([Feature(name)])
    if filtered:
        global_filter = GlobalFilter()
        global_filter.add_filter("score", "min", {"value": 2})
        features.add_filters(set(global_filter.filters))
    return features


# case -> (framework, group, input frame, repeated column, filtered)
_ADDS_A_HELD_COLUMN: dict[str, tuple[type[ComputeFramework], type[FeatureGroup], Callable[[], Any], str, bool]] = {
    "pandas_insert_in_place": (PandasDataFrame, _InsertScore, _frame, "score", False),
    "pyarrow_returned_array": (PyArrowTable, _ArrayScore, lambda: _arrow("score", "x"), "score", False),
    "output_part": (PyArrowTable, _AppendScorePart, lambda: _arrow("score", "score~part"), "score~part", False),
    "before_the_filter": (PandasDataFrame, _ConcatScore, _frame, "score", True),
    # the repeated int label is listed first
    "non_string_label": (
        PandasDataFrame,
        _ConcatAll,
        lambda: _frame().rename(columns={"score": 0, "x": "score"}),
        "score",
        False,
    ),
}


@pytest.mark.parametrize("case", list(_ADDS_A_HELD_COLUMN))
def test_a_step_adding_a_column_its_input_holds_is_refused(case: str) -> None:
    framework, group, frame, column, filtered = _ADDS_A_HELD_COLUMN[case]

    with pytest.raises(ColumnCollisionError) as raised:
        _make_cfw(framework).run_calculation(group, _score_set(filtered=filtered), location=None, data=frame())

    error = raised.value
    assert error.reason == "held_column"
    assert error.feature_group == group.__name__
    assert error.compute_framework == framework.__name__
    assert f"added the column '{column}' to its input frame, which already holds it." in str(error)


@pytest.mark.parametrize("adapter_class", [DuckDBAdapter, SqliteAdapter])
def test_sql_refuses_a_held_column_with_different_case(adapter_class: type[DuckDBAdapter | SqliteAdapter]) -> None:
    if adapter_class is DuckDBAdapter:
        pytest.importorskip("duckdb")
    with adapter_class() as adapter:
        data = adapter.from_arrow(pa.table({"Score": [1, 2, 3], "x": [4, 5, 6]}))
        cfw = _make_cfw(adapter.compute_framework())
        with pytest.raises(ColumnCollisionError) as raised:
            cfw.run_calculation(_ProjectScore, _score_set(), location=None, data=data)

    error = raised.value
    assert error.reason == "held_column"
    assert error.feature == "score"
    assert "'Score'" in str(error) and "'score'" in str(error)


def test_pandas_keeps_a_held_column_with_different_case() -> None:
    cfw = _make_cfw(PandasDataFrame)
    cfw.run_calculation(_InsertScore, _score_set(), location=None, data=_frame().rename(columns={"score": "Score"}))

    assert cfw.data["Score"].tolist() == [1, 2, 3]
    assert cfw.data["score"].tolist() == [9, 9, 9]


# case -> (framework, group, input frame, requested feature)
_NOT_BLAMED: dict[str, tuple[type[ComputeFramework], type[FeatureGroup], Callable[[], Any], str]] = {
    "foreign_input_frame": (PyArrowTable, _RootRepeat, _frame, "score"),
    "column_the_step_does_not_own": (PyArrowTable, _AppendScoreAndOther, lambda: _arrow("score"), "other"),
    "root_result_with_a_repeat": (PyArrowTable, _RootRepeat, lambda: None, "score"),
    "framework_without_a_column_list": (_NoColumnListFramework, _RootRepeat, lambda: _arrow("score"), "score"),
}


@pytest.mark.parametrize("case", list(_NOT_BLAMED))
def test_a_repeated_column_the_step_did_not_add_is_not_blamed(case: str) -> None:
    framework, group, frame, name = _NOT_BLAMED[case]
    cfw = _make_cfw(framework)

    cfw.run_calculation(group, _score_set(name), location=None, data=frame())

    assert cfw.data.column_names.count("score") == 2

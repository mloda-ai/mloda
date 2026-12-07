from typing import Any

from mloda.user import JoinType
import pytest
from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame
from mloda.user import DataType, FeatureName
from mloda.user import ParallelizationMode
from mloda.user import Index
from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite, DtypeExtractionSuite
from mloda._testing.compute_framework.frame_suite import AppendColumnsSuite, EmptyResultSuite, SeedSuite
from mloda._testing.compute_framework.merge_suite import make_merge_link
from mloda.provider import Cause
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda._testing.framework_adapter import FrameworkAdapter, PolarsLazyAdapter
from tests.helpers.availability_test_helper import (
    assert_unavailable_when_import_blocked,
)

import logging

logger = logging.getLogger(__name__)

try:
    import polars as pl
except ImportError:
    logger.warning("Polars is not installed. Some tests will be skipped.")
    pl = None  # type: ignore


class TestPolarsLazyDataFrameAvailability:
    def test_is_available_when_polars_not_installed(self) -> None:
        """Test that is_available() returns False when polars import fails."""
        assert_unavailable_when_import_blocked(PolarsLazyDataFrame, ["polars"])


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestPolarsLazyDataFrameComputeFramework:
    if pl:
        lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        dict_data = {"column1": [1, 2, 3], "column2": [4, 5, 6]}
        expected_lazy_data = PolarsLazyDataFrame.pl_lazy_frame()(dict_data)
        left_data = PolarsLazyDataFrame.pl_lazy_frame()({"idx": [1, 3], "col1": ["a", "b"]})
        right_data = PolarsLazyDataFrame.pl_lazy_frame()({"idx": [1, 2], "col2": ["x", "z"]})
        idx = Index(("idx",))

    def test_expected_data_framework(self) -> None:
        assert self.lazy_df.expected_data_framework() == pl.LazyFrame

    def test_transform_dict_to_lazy_frame(self) -> None:
        result = self.lazy_df.transform(self.dict_data, [])
        assert isinstance(result, pl.LazyFrame)
        # Verify it's actually lazy (no execution yet) by checking schema
        assert set(result.collect_schema().names()) == {"column1", "column2"}
        # Verify results are correct when collected
        collected = result.collect()
        expected = pl.DataFrame(self.dict_data)
        assert collected.equals(expected)

    def test_transform_arrays(self) -> None:
        data = PolarsLazyDataFrame.pl_series()([1, 2, 3])
        _lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        _lazy_df.data = _lazy_df._pinned_frame = PolarsLazyDataFrame.pl_lazy_frame()({"existing_column": [4, 5, 6]})

        result = _lazy_df.transform(data=data, feature_names=["new_column"])
        assert isinstance(result, pl.LazyFrame)

        # Verify schema without executing
        schema_names = set(result.collect_schema().names())
        assert schema_names == {"existing_column", "new_column"}

        # Verify results when collected
        collected = result.collect()
        expected = pl.DataFrame({"existing_column": [4, 5, 6], "new_column": [1, 2, 3]})
        assert collected.equals(expected)

    def test_series_named_like_existing_column_on_unpinned_frame_reports_duplicate(self) -> None:
        _lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        _lazy_df.data = PolarsLazyDataFrame.pl_lazy_frame()({"existing_column": [4, 5, 6]})
        data = PolarsLazyDataFrame.pl_series()([1, 2, 3])

        with pytest.raises(ValueError, match="already exists"):
            _lazy_df.transform(data=data, feature_names=["existing_column"])

    def test_transform_dataframe_to_lazy(self) -> None:
        """Test converting DataFrame to LazyFrame"""
        df = pl.DataFrame({"col": [1, 2, 3]})
        result = self.lazy_df.transform(df, [])
        assert isinstance(result, pl.LazyFrame)
        # Verify schema
        assert set(result.collect_schema().names()) == {"col"}

    def test_transform_invalid_data(self) -> None:
        with pytest.raises(ValueError):
            self.lazy_df.transform(data=["a"], feature_names=[])

    def test_set_column_names(self) -> None:
        self.lazy_df.data = self.expected_lazy_data
        self.lazy_df.set_column_names()
        assert self.lazy_df.column_names == {"column1", "column2"}

    def test_set_column_names_invalid_data(self) -> None:
        """Test error when data doesn't have collect_schema method"""
        self.lazy_df.data = "invalid_data"
        with pytest.raises(AttributeError):
            self.lazy_df.set_column_names()

    def test_merge_inner(self) -> None:
        _lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        _lazy_df.data = self.left_data
        merge_engine = _lazy_df.merge_engine()
        result = merge_engine().merge(
            _lazy_df.data, self.right_data, make_merge_link(JoinType.INNER, self.idx, self.idx)
        )
        assert isinstance(result, pl.LazyFrame)

        # Verify results when collected
        collected = result.collect()
        expected = self.left_data.join(self.right_data, on="idx", how="inner").collect()
        assert len(collected) == 1
        assert collected.equals(expected)

    def test_merge_left(self) -> None:
        _lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        _lazy_df.data = self.left_data
        merge_engine = _lazy_df.merge_engine()
        result = merge_engine().merge(
            _lazy_df.data, self.right_data, make_merge_link(JoinType.LEFT, self.idx, self.idx)
        )
        assert isinstance(result, pl.LazyFrame)

        # Verify results when collected
        collected = result.collect()
        # Built explicitly: an unordered polars join is not a deterministic reference under polars 2.
        expected = pl.DataFrame({"idx": [1, 3], "col1": ["a", "b"], "col2": ["x", None]})
        assert collected.equals(expected)

    def test_merge_append(self) -> None:
        _lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        _lazy_df.data = self.left_data
        merge_engine = _lazy_df.merge_engine()
        result = merge_engine().merge(
            _lazy_df.data, self.right_data, make_merge_link(JoinType.APPEND, self.idx, self.idx)
        )
        assert isinstance(result, pl.LazyFrame)

        # Verify results when collected
        collected = result.collect()
        expected = pl.concat([self.left_data, self.right_data], how="diagonal").collect()
        assert collected.equals(expected)


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestLazyEagerEquivalence:
    """Test that lazy and eager frameworks produce identical results"""

    if pl:
        dict_data = {"column1": [1, 2, 3], "column2": [4, 5, 6]}

    def test_transform_dict_equivalence(self) -> None:
        """Test that lazy and eager produce same results for dict transformation"""
        from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame

        # Eager transformation
        eager_df = PolarsDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        eager_result = eager_df.transform(self.dict_data, [])

        # Lazy transformation
        lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        lazy_result = lazy_df.transform(self.dict_data, [])

        # Compare collected lazy result with eager result
        assert lazy_result.collect().equals(eager_result)

    def test_select_columns_equivalence(self) -> None:
        """Test that lazy and eager produce same results for column selection"""
        from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame

        # Setup data
        df_data = pl.DataFrame(self.dict_data)
        lazy_data = df_data.lazy()
        feature_names = [FeatureName("column1")]

        # Eager selection
        eager_df = PolarsDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        eager_result = eager_df.select_data_by_column_names(df_data, feature_names)

        # Lazy selection
        lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        lazy_result = lazy_df.select_data_by_column_names(lazy_data, feature_names)

        # Compare results
        assert lazy_result.equals(eager_result)


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
class TestLazyExecutionTiming:
    """Test that operations are actually deferred in lazy mode"""

    if pl:
        dict_data = {"column1": [1, 2, 3], "column2": [4, 5, 6]}

    def test_schema_access_without_execution(self) -> None:
        """Test that we can access schema without triggering execution"""
        lazy_df = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())

        # Create lazy frame
        result = lazy_df.transform(self.dict_data, [])

        # Should be able to get schema without execution
        schema = result.collect_schema()
        assert set(schema.names()) == {"column1", "column2"}

        # Result should still be lazy
        assert isinstance(result, pl.LazyFrame)


class TestPolarsLazyDtypeExtractionSuite(DtypeExtractionSuite):
    adapter_class = PolarsLazyAdapter
    unsupported_cases = {
        "sem_ts_s": (Cause.BACKEND, "Polars widens timestamp[s] to ms"),
        "sem_date64": (Cause.BACKEND, "Polars reads date64 as a Datetime"),
        "sem_time32": (Cause.BACKEND, "Polars Time is nanosecond resolution"),
    }
    stored_as = {
        "sem_ts_s": ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MILLISECOND),
        "sem_date64": ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MILLISECOND),
        "sem_time32": ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.NANOSECOND),
    }
    switched_off = {
        "test_extract_duplicate_column_dtype_returns_first_occurrence": Cause.BACKEND,
        "test_extract_duplicate_column_data_type_returns_first_occurrence": Cause.BACKEND,
        "test_extract_duplicate_column_dtype_reversed_order_returns_first_occurrence": Cause.BACKEND,
        "test_extract_duplicate_column_data_type_reversed_order_returns_first_occurrence": Cause.BACKEND,
        "test_extract_column_dtype_consistent_with_output_schema": Cause.BACKEND,
    }

    @pytest.mark.skip(reason="Polars frames cannot hold duplicate column names")
    def test_extract_duplicate_column_dtype_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None: ...

    @pytest.mark.skip(reason="Polars frames cannot hold duplicate column names")
    def test_extract_duplicate_column_data_type_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None: ...

    @pytest.mark.skip(reason="Polars frames cannot hold duplicate column names")
    def test_extract_duplicate_column_dtype_reversed_order_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None: ...

    @pytest.mark.skip(reason="Polars frames cannot hold duplicate column names")
    def test_extract_duplicate_column_data_type_reversed_order_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None: ...

    @pytest.mark.skip(reason="Polars frames cannot hold duplicate column names")
    def test_extract_column_dtype_consistent_with_output_schema(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None: ...


class TestPolarsLazyEmptyResultSuite(EmptyResultSuite):
    adapter_class = PolarsLazyAdapter


class TestPolarsLazyAppendColumnsSuite(AppendColumnsSuite):
    adapter_class = PolarsLazyAdapter
    needs_pinned_frame = True

    holds_sub_hour_offsets = False

    def time_values(self, adapter: FrameworkAdapter, result: Any, column: str) -> list[Any]:
        """Read through Arrow, since polars to_list drops nanoseconds."""
        return list(adapter._eager(result)[column].to_arrow().to_pylist())  # type: ignore[attr-defined]

    def single_column(self, values: list[Any]) -> Any | None:
        return pl.Series(values)

    def joined_frame(self, adapter: FrameworkAdapter) -> Any:
        left = pl.LazyFrame({"a": [1, 2, 3]})
        # maintain_order keeps repeated collects of this unpinned join plan in one row order under polars 2.
        return left.join(pl.LazyFrame({"a": [3, 1, 2], "b": [30, 10, 20]}), on="a", maintain_order="left")


class TestPolarsLazySeedSuite(SeedSuite):
    adapter_class = PolarsLazyAdapter

    def change_in_place(self, data: Any, column: str, values: list[Any]) -> Any:
        return data.with_columns(pl.Series(column, values))


class TestPolarsLazyDataTypeValidatorSuite(DataTypeValidatorSuite):
    adapter_class = PolarsLazyAdapter
    unsupported_cases = {
        "timestamp_s_col": (
            Cause.BACKEND,
            "Polars has no second-precision datetime; it widens to ms (TIMESTAMP_MILLIS)",
        ),
        "timestamp_us_sub_hour_col": (Cause.BACKEND, "Polars has no sub-hour fixed offset"),
    }
    stored_as = {
        "timestamp_s_col": DataType.TIMESTAMP_MILLIS,
    }


@pytest.mark.skipif(pl is None, reason="Polars is not installed. Skipping this test.")
@pytest.mark.parametrize(
    "name, expected",
    [
        ("Int16", None),
        ("Datetime_ns", None),
        ("Int32", "INT32"),
        ("Datetime_tz", "TIMESTAMP_MICROS_TZ"),
        ("List", "LIST"),
    ],
)
def test_exact_column_data_type(name: str, expected: str | None) -> None:
    from mloda.user import DataType
    from tests.test_plugins.compute_framework.base_implementations.polars.test_polars_dataframe import polars_frame

    framework = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    assert framework._exact_column_data_type(polars_frame(name).lazy(), "c") == (
        DataType[expected] if expected else None
    )

"""
Spark Framework Tests

This module contains comprehensive tests for the Spark compute framework implementation.

Requirements:
- PySpark must be installed (pip install pyspark)
- Java 17+ must be installed and JAVA_HOME environment variable must be set

Environment Setup:
- JAVA_HOME: Must point to a valid Java installation
- SKIP_SPARK_INSTALLATION_TEST: Set to "true" to skip installation validation tests

Test Structure:
- TestSparkFrameworkAvailability: Tests framework availability detection
- TestSparkInstallation: Validates PySpark and Java setup
- TestSparkFrameworkComputeFramework: Core framework functionality tests

The tests use a shared SparkSession fixture to avoid Java gateway conflicts and
ensure proper resource management across all test methods.
"""

import os
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo
from types import SimpleNamespace
from typing import Any
from mloda._testing.compute_framework.dtype_suite import DataTypeValidatorSuite, DtypeExtractionSuite
from mloda._testing.compute_framework.frame_suite import (
    AppendColumnsSuite,
    EmptyResultSuite,
    HeldColumnSuite,
    SeedSuite,
)
from mloda._testing.compute_framework.output_schema_suite import OutputSchemaSuite
from mloda.provider import Cause
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda._testing.framework_adapter import FrameworkAdapter, SparkAdapter
from mloda.user import JoinType
import numpy as np
import pandas as pd
import pytest
from tests.helpers.time_zones import bad_zone_values
from mloda_plugins.compute_framework.base_implementations.spark.spark_framework import SparkFramework
from mloda.user import FeatureName
from mloda.user import ParallelizationMode
from mloda.user import Index
from tests.helpers.availability_test_helper import (
    assert_unavailable_when_import_blocked,
)

# Import shared fixtures and availability flags from conftest.py
from tests.test_plugins.compute_framework.base_implementations.spark.conftest import (
    PYSPARK_AVAILABLE,
    SKIP_REASON,
)
from mloda._testing.compute_framework.merge_suite import make_merge_link

import logging

logger = logging.getLogger(__name__)

_NY = ZoneInfo("America/New_York")
_PLUS_0530 = timezone(timedelta(hours=5, minutes=30))
_NY_START = datetime(2023, 3, 12, 6, 30, tzinfo=UTC)

# Import PySpark types for type checking (only if available)
if PYSPARK_AVAILABLE:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import (
        StructType,
        StructField,
        StringType,
        IntegerType,
        LongType,
        FloatType,
        DoubleType,
        TimestampType,
    )
    import pyspark
else:
    SparkSession = None
    StructType = None
    StructField = None
    StringType = None
    IntegerType = None
    LongType = None
    FloatType = None
    DoubleType = None
    TimestampType = None
    pyspark = None


class TestSparkFrameworkAvailability:
    def test_is_available_when_pyspark_not_installed(self) -> None:
        """Test that is_available() returns False when pyspark import fails."""
        assert_unavailable_when_import_blocked(SparkFramework, ["pyspark.sql"])

    def test_is_available_when_pyarrow_not_installed(self) -> None:
        """Data only enters the framework through Arrow, so a missing pyarrow makes it unavailable."""
        assert_unavailable_when_import_blocked(SparkFramework, ["pyarrow"])


class TestSparkInstallation:
    @pytest.mark.skipif(
        os.getenv("SKIP_SPARK_INSTALLATION_TEST", "false").lower() == "true",
        reason="Spark installation test is disabled by environment variable",
    )
    def test_spark_is_installed(self, spark_session: Any) -> None:
        """Test that PySpark is properly installed and can be imported."""
        try:
            import pyarrow as pa  # noqa: F401

            # Test basic functionality using the shared spark_session fixture
            data = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
            df = spark_session.createDataFrame(data)
            result = df.collect()
            assert len(result) == 2
        except ImportError:
            pytest.fail("PySpark is not installed but is required for this test environment")


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason=SKIP_REASON or "PySpark is not available")
class TestSparkFrameworkComputeFramework:
    def test_expected_data_framework(self, spark_session: Any) -> None:
        from pyspark.sql import DataFrame

        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        assert spark_framework.expected_data_framework() == DataFrame

    def test_transform_dict_to_dataframe(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        dict_data = {"column1": [1, 2, 3], "column2": [4, 5, 6]}
        result = spark_framework.transform(dict_data, [])
        result_data = result.collect()

        expected_data = spark_session.createDataFrame(
            [{"column1": 1, "column2": 4}, {"column1": 2, "column2": 5}, {"column1": 3, "column2": 6}]
        )
        expected_data_collected = expected_data.collect()

        # Compare the data (order might be different)
        assert len(result_data) == len(expected_data_collected)
        assert set(result.columns) == set(expected_data.columns)

    @pytest.mark.parametrize(
        ("values", "zone"),
        [
            pytest.param(
                [_NY_START.astimezone(_NY), None, _NY_START.astimezone(_NY) + timedelta(hours=1)],
                "America/New_York",
                id="ny_middle_none",
            ),
            pytest.param(
                [_NY_START.astimezone(_PLUS_0530), _NY_START.astimezone(_PLUS_0530) + timedelta(hours=1), None],
                "+05:30",
                id="fixed_offset",
            ),
            pytest.param(
                [None, _NY_START.astimezone(_NY), _NY_START.astimezone(_NY) + timedelta(hours=1)],
                "America/New_York",
                id="ny_leading_none",
            ),
            pytest.param(
                [_NY_START.astimezone(_NY), pd.NaT, _NY_START.astimezone(_NY) + timedelta(hours=1)],
                "America/New_York",
                id="ny_middle_nat",
            ),
        ],
    )
    def test_transform_dict_with_aware_datetimes_keeps_instants_and_zone(
        self, spark_session: Any, values: list[Any], zone: str
    ) -> None:
        framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        framework.set_framework_connection_object(spark_session)

        frame = framework.transform({"id": [1, 2, 3], "t": values}, ["id", "t"])

        self._assert_column(frame, "t", zone, values)

    def test_transform_dict_with_aware_datetimes_in_non_utc_session(
        self, spark_session: Any, spark_non_utc_timezone: Any
    ) -> None:
        framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        framework.set_framework_connection_object(spark_session)
        from zoneinfo import ZoneInfo

        kolkata = ZoneInfo("Asia/Kolkata")
        values = [_NY_START.astimezone(kolkata), None, _NY_START.astimezone(kolkata) + timedelta(hours=1)]

        frame = framework.transform({"id": [1, 2, 3], "t": values}, ["id", "t"])

        self._assert_column(frame, "t", "Asia/Kolkata", values)

    @pytest.mark.parametrize("route", ["append_columns", "positional"])
    def test_append_aware_column_onto_zoned_frame_keeps_both_zones(self, spark_session: Any, route: str) -> None:
        import pyarrow as pa

        kolkata = pa.timestamp("us", tz="Asia/Kolkata")
        base_values = [_NY_START, _NY_START + timedelta(hours=2), _NY_START + timedelta(hours=3)]
        table = pa.table({"id": pa.array([1, 2, 3], pa.int64()), "base": pa.array(base_values, kolkata)})
        values = [_NY_START.astimezone(_NY), None, _NY_START.astimezone(_NY) + timedelta(hours=1)]

        with SparkAdapter() as adapter:
            framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
            framework.set_framework_connection_object(adapter.connection)
            base = adapter.from_arrow(table)
            if route == "append_columns":
                frame = framework._append_columns(base, {"t": values})
            else:
                framework.data = framework._pinned_frame = base
                frame = framework.transform(values, ["t"])

        self._assert_column(frame, "base", "Asia/Kolkata", base_values)
        self._assert_column(frame, "t", "America/New_York", values)

    @pytest.mark.parametrize("kind", ["mixed", "custom"])
    @pytest.mark.parametrize("route", ["dict", "append_columns"])
    def test_aware_column_with_unnameable_zones_raises_naming_column(
        self, spark_session: Any, route: str, kind: str
    ) -> None:
        import pyarrow as pa

        values, texts = bad_zone_values(kind)
        with SparkAdapter() as adapter:
            framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
            framework.set_framework_connection_object(adapter.connection)
            with pytest.raises(ValueError) as error:
                if route == "dict":
                    framework.transform({"id": [1, 2], "zoned": values}, ["id", "zoned"])
                else:
                    base = adapter.from_arrow(pa.table({"id": pa.array([1, 2], pa.int64())}))
                    framework._append_columns(base, {"zoned": values})
        for text in ["zoned", *texts]:
            assert text in str(error.value)

    @pytest.mark.parametrize("route", ["dict", "append_columns", "positional"])
    def test_naive_column_is_timestamp_ntz_and_keeps_wall_times(
        self, spark_session: Any, spark_non_utc_timezone: Any, route: str
    ) -> None:
        import pyarrow as pa
        from pyspark.sql.types import TimestampNTZType

        values = [None, datetime(2023, 3, 12, 6, 30), datetime(2023, 3, 12, 7, 30)]
        with SparkAdapter() as adapter:
            framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
            framework.set_framework_connection_object(adapter.connection)
            if route == "dict":
                frame = framework.transform({"id": [1, 2, 3], "t": values}, ["id", "t"])
            else:
                base = adapter.from_arrow(pa.table({"id": pa.array([1, 2, 3], pa.int64())}))
                if route == "append_columns":
                    frame = framework._append_columns(base, {"t": values})
                else:
                    framework.data = framework._pinned_frame = base
                    frame = framework.transform(values, ["t"])

            assert isinstance(frame.schema["t"].dataType, TimestampNTZType)
            rows = {row["id"]: row["t"] for row in frame.collect()}
        assert [rows[i] for i in (1, 2, 3)] == values

    @pytest.mark.parametrize("route", ["dict", "append_columns"])
    def test_nested_cells_build_typed_and_keep_values(self, spark_session: Any, route: str) -> None:
        import pyarrow as pa

        columns: dict[str, tuple[list[Any], str]] = {
            "ints": ([[1, 2], [], [3]], "array<bigint>"),
            "tuples": ([(1.5, 2.5), (3.5,), None], "array<double>"),
            "wall": ([[_DT], [_DT, _DT], [_DT]], "array<timestamp_ntz>"),
            "nat": ([[pd.NaT, 1], [2], [3]], "array<bigint>"),
            "nested": ([[[1], [2, 3]], [[4]], []], "array<array<bigint>>"),
            "cells": ([{"a": 1, "b": "x"}, {"a": 2}, {"a": pd.NaT, "b": "y"}], "struct<a:bigint,b:string>"),
            "dicts": ([[{"a": 1}, {"a": 2, "b": 1.5}], [], None], "array<struct<a:bigint,b:double>>"),
            "empty": ([[], [], []], "array<string>"),
            "wide": ([2**40, 1, None], "bigint"),
            "big": ([[2**40], [-(2**40)], [1]], "array<bigint>"),
            "np_ints": ([np.int64(1), np.int32(2), None], "bigint"),
            "np_wide": ([np.int64(2**40), np.int32(1), None], "bigint"),
            "np_floats": ([np.float64(1.5), np.float64(2.5), None], "double"),
            "null_lists": ([[None, None], [None], []], "array<string>"),
            "gap_structs": ([[{"a": None}], [{"a": None}], []], "array<struct<a:string>>"),
            "empty_dicts": ([{}, {}, {}], "struct<>"),
            "np_bools": ([np.bool_(True), np.bool_(False), None], "boolean"),
            "none": ([None, None, None], "void"),
            "gap_key": (
                [{"a": 1, "b": None}, {"a": 2, "b": None}, {"a": 3, "b": None}],
                "struct<a:bigint,b:void>",
            ),
        }
        expected: dict[str, list[Any]] = {
            "ints": [[1, 2], [], [3]],
            "tuples": [[1.5, 2.5], [3.5], None],
            "wall": [[_DT], [_DT, _DT], [_DT]],
            "nat": [[None, 1], [2], [3]],
            "nested": [[[1], [2, 3]], [[4]], []],
            "cells": [{"a": 1, "b": "x"}, {"a": 2, "b": None}, {"a": None, "b": "y"}],
            "dicts": [[{"a": 1, "b": None}, {"a": 2, "b": 1.5}], [], None],
            "empty": [[], [], []],
            "wide": [2**40, 1, None],
            "big": [[2**40], [-(2**40)], [1]],
            "np_ints": [1, 2, None],
            "np_wide": [2**40, 1, None],
            "np_floats": [1.5, 2.5, None],
            "null_lists": [[None, None], [None], []],
            "gap_structs": [[{"a": None}], [{"a": None}], []],
            "empty_dicts": [{}, {}, {}],
            "np_bools": [True, False, None],
            "none": [None, None, None],
            "gap_key": [{"a": 1, "b": None}, {"a": 2, "b": None}, {"a": 3, "b": None}],
        }
        data = {name: cells for name, (cells, _) in columns.items()}
        with SparkAdapter() as adapter:
            framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
            framework.set_framework_connection_object(adapter.connection)
            if route == "dict":
                frame = framework.transform({"id": [1, 2, 3], **data}, ["id", *data])
            else:
                base = adapter.from_arrow(pa.table({"id": pa.array([1, 2, 3], pa.int64())}))
                frame = framework._append_columns(base, data)

            for name, (_, simple) in columns.items():
                assert frame.schema[name].dataType.simpleString() == simple
            rows = {row["id"]: row.asDict(recursive=True) for row in frame.collect()}
        for name, want in expected.items():
            assert [rows[i][name] for i in (1, 2, 3)] == want

    @pytest.mark.parametrize("route", ["dict", "append_columns"])
    def test_mixed_naive_and_aware_column_raises_naming_column(self, spark_session: Any, route: str) -> None:
        import pyarrow as pa

        values = [datetime(2023, 3, 12, 6, 30), _NY_START.astimezone(_NY)]
        with SparkAdapter() as adapter:
            framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
            framework.set_framework_connection_object(adapter.connection)
            with pytest.raises(ValueError) as error:
                if route == "dict":
                    framework.transform({"id": [1, 2], "t": values}, ["id", "t"])
                else:
                    base = adapter.from_arrow(pa.table({"id": pa.array([1, 2], pa.int64())}))
                    framework._append_columns(base, {"t": values})
        for text in ["t", "naive", "aware"]:
            assert text in str(error.value)

    @staticmethod
    def _assert_column(frame: Any, name: str, zone: str, expected: list[Any]) -> None:
        import pyarrow as pa

        from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import (
            SparkPyArrowTransformer,
        )

        result = SparkPyArrowTransformer.transform_fw_to_other_fw(frame)
        order = result.column("id").to_pylist() if "id" in result.column_names else None
        column = result.column(name)
        assert result.schema.field(name).type == pa.timestamp("us", tz=zone)
        instants = column.cast(pa.timestamp("us", tz="UTC")).to_pylist()
        if order is not None:
            instants = [instants[order.index(i)] for i in sorted(order)]
        assert instants == [None if v is None or v is pd.NaT else v.astimezone(UTC) for v in expected]

    def test_transform_invalid_data(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        with pytest.raises(ValueError):
            spark_framework.transform(data=["a"], feature_names=[])

    def test_select_data_by_column_names(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())

        expected_data = spark_session.createDataFrame(
            [{"column1": 1, "column2": 4}, {"column1": 2, "column2": 5}, {"column1": 3, "column2": 6}]
        )
        data = spark_framework.select_data_by_column_names(expected_data, [FeatureName("column1")])
        assert data.columns == ["column1"]

    def test_set_column_names(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())

        expected_data = spark_session.createDataFrame(
            [{"column1": 1, "column2": 4}, {"column1": 2, "column2": 5}, {"column1": 3, "column2": 6}]
        )
        spark_framework.data = expected_data
        spark_framework.set_column_names()
        assert spark_framework.column_names == {"column1", "column2"}

    def test_merge_inner(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        spark_framework.data = left_data
        merge_engine_class = spark_framework.merge_engine()
        framework_connection = spark_framework.get_framework_connection_object()
        merge_engine = merge_engine_class(framework_connection)
        result = merge_engine.merge(left_data, right_data, make_merge_link(JoinType.INNER, idx, idx))

        # Check that we got a result and it has the expected structure
        assert result is not None
        result_count = result.count()
        assert result_count == 1  # Should have 1 matching row

    def test_merge_left(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        spark_framework.data = left_data
        framework_connection = spark_framework.get_framework_connection_object()
        merge_engine_class = spark_framework.merge_engine()
        merge_engine = merge_engine_class(framework_connection)
        result = merge_engine.merge(left_data, right_data, make_merge_link(JoinType.LEFT, idx, idx))

        # Check that we got a result with all left rows
        assert result is not None
        result_count = result.count()
        assert result_count == 2  # Should have 2 rows (all from left)

    def test_merge_append(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        spark_framework.data = left_data
        framework_connection = spark_framework.get_framework_connection_object()
        merge_engine_class = spark_framework.merge_engine()
        merge_engine = merge_engine_class(framework_connection)
        result = merge_engine.merge(left_data, right_data, make_merge_link(JoinType.APPEND, idx, idx))

        # Check that we got a result with combined rows
        assert result is not None
        result_count = result.count()
        assert result_count == 4  # Should have 2 + 2 rows

    def test_merge_union(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        left_data = spark_session.createDataFrame([{"idx": 1, "col1": "a"}, {"idx": 3, "col1": "b"}])
        right_data = spark_session.createDataFrame([{"idx": 1, "col2": "x"}, {"idx": 2, "col2": "z"}])
        idx = Index(("idx",))

        spark_framework.data = left_data
        framework_connection = spark_framework.get_framework_connection_object()
        merge_engine_class = spark_framework.merge_engine()
        merge_engine = merge_engine_class(framework_connection)
        result = merge_engine.merge(left_data, right_data, make_merge_link(JoinType.UNION, idx, idx))

        # Check that we got a result (union removes duplicates)
        assert result is not None
        result_count = result.count()
        # The exact count depends on duplicate handling, but should be <= 4
        assert result_count <= 4

    def test_framework_connection_object(self, spark_session: Any) -> None:
        """Test that framework connection object is properly set and retrieved."""
        framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        framework.set_framework_connection_object(spark_session)

        connection = framework.get_framework_connection_object()
        assert connection is not None
        if PYSPARK_AVAILABLE:
            assert isinstance(connection, SparkSession)

    def test_framework_connection_object_invalid_type(self, spark_session: Any) -> None:
        """Test that setting invalid connection object raises error."""
        framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())

        with pytest.raises(ValueError, match="Expected a SparkSession object"):
            framework.set_framework_connection_object("invalid")

    def test_transform_empty_dict(self, spark_session: Any) -> None:
        """Test transformation of empty dictionary."""
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        result = spark_framework.transform({}, [])
        assert result is not None
        assert result.count() == 0

    def test_transform_zero_row_multi_column_dict_keeps_names_and_void_types(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        result = spark_framework.transform({"a": [], "b": []}, ["a", "b"])

        assert result.columns == ["a", "b"]
        assert result.count() == 0
        assert [f.dataType.simpleString() for f in result.schema.fields] == ["void", "void"]

    def test_append_zero_length_column_to_zero_row_frame(self, spark_session: Any) -> None:
        import pyarrow as pa

        with SparkAdapter() as adapter:
            framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
            framework.set_framework_connection_object(adapter.connection)
            base = adapter.from_arrow(pa.table({"id": pa.array([], pa.int64())}))
            frame = framework._append_columns(base, {"extra": []})
            assert frame is not None
            assert frame.count() == 0
            assert frame.columns == ["id", "extra"]

    def test_add_column_preserves_existing_user_row_num_column(self, spark_session: Any) -> None:
        """add_column must not clobber a pre-existing user column literally named ``__row_num``.

        The add-column path uses an internal row-number helper column to align new values with
        existing rows. A DataFrame that already owns ``__row_num`` must keep it intact alongside
        the newly added feature column.
        """
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)

        existing = spark_session.createDataFrame(
            [
                {"__row_num": 100, "other": "a"},
                {"__row_num": 200, "other": "b"},
                {"__row_num": 300, "other": "c"},
            ]
        )
        spark_framework.data = spark_framework._pinned_frame = existing

        result = spark_framework.transform([10, 20, 30], ["new_feature"])
        rows = result.collect()

        by_other = {row["other"]: row for row in rows}
        assert set(by_other.keys()) == {"a", "b", "c"}
        # (a) the new column exists with the expected values, aligned per original row
        assert by_other["a"]["new_feature"] == 10
        assert by_other["b"]["new_feature"] == 20
        assert by_other["c"]["new_feature"] == 30
        # (b) the original __row_num column survives with its original distinctive values
        assert "__row_num" in result.columns
        assert sorted(row["__row_num"] for row in rows) == [100, 200, 300]
        assert {by_other["a"]["__row_num"], by_other["b"]["__row_num"], by_other["c"]["__row_num"]} == {100, 200, 300}

    def test_add_column_case_variant_of_existing_raises(self, spark_session: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)
        spark_framework.data = spark_framework._pinned_frame = spark_session.createDataFrame([{"Foo": 1}, {"Foo": 2}])

        with pytest.raises(ValueError, match="Foo"):
            spark_framework.transform([10, 20], ["foo"])

    def test_add_column_case_variant_allowed_when_case_sensitive(self, spark_case_sensitive: Any) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_case_sensitive)
        spark_framework.data = spark_framework._pinned_frame = spark_case_sensitive.createDataFrame(
            [{"Foo": 1}, {"Foo": 2}]
        )

        result = spark_framework.transform([10, 20], ["foo"])

        assert {"Foo", "foo"} <= set(result.columns)
        assert {(r["Foo"], r["foo"]) for r in result.collect()} == {(1, 10), (2, 20)}

    @pytest.mark.parametrize("feature", ["__mloda_rn0__", "__MLODA_RN0__"])
    def test_add_column_named_like_row_number_helper_keeps_values(self, spark_session: Any, feature: str) -> None:
        spark_framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        spark_framework.set_framework_connection_object(spark_session)
        spark_framework.data = spark_framework._pinned_frame = spark_session.createDataFrame(
            [{"other": "a"}, {"other": "b"}, {"other": "c"}]
        )

        result = spark_framework.transform([10, 20, 30], [feature])

        assert {r["other"]: r[feature] for r in result.collect()} == {"a": 10, "b": 20, "c": 30}


class TestSparkDtypeExtractionSuite(DtypeExtractionSuite):
    adapter_class = SparkAdapter
    unsupported_cases = {
        "sem_ts_s": (Cause.BACKEND, "Spark holds timestamps as microseconds, not s"),
        "sem_ts_ms": (Cause.BACKEND, "Spark holds timestamps as microseconds, not ms"),
        "sem_ts_ns": (Cause.BACKEND, "Spark holds timestamps as microseconds, not ns"),
        "sem_ts_utc_ns": (Cause.BACKEND, "Spark holds timestamps as microseconds, not ns"),
        "sem_date64": (Cause.BACKEND, "Spark cannot take Arrow date64"),
        "sem_time32": (Cause.BACKEND, "Spark has no time-of-day type"),
        "sem_time64": (Cause.BACKEND, "Spark's TIME type is not classified yet"),
    }
    stored_as = {
        "sem_ts_s": ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
        "sem_ts_ms": ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
        "sem_ts_ns": ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
        "sem_ts_utc_ns": ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
        "sem_time64": ColumnSemantics(ColumnKind.OTHER),
    }

    unsupported_error_names_column = False

    @classmethod
    def unsupported_error_types(cls) -> tuple[type[BaseException], ...]:
        from pyspark.errors import PySparkException

        return (*super().unsupported_error_types(), PySparkException)

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter


_NO_UNSIGNED = (Cause.BACKEND, "Spark has no unsigned integer types")
_ONE_TIMESTAMP = "Spark has only one TimestampType (microseconds); millisecond cannot be expressed"


class TestSparkDataTypeValidatorSuite(DataTypeValidatorSuite):
    adapter_class = SparkAdapter
    unsupported_cases = {
        "uint8_col": _NO_UNSIGNED,
        "uint64_col": _NO_UNSIGNED,
        "uint16_col": _NO_UNSIGNED,
        "uint32_col": _NO_UNSIGNED,
    }
    unsupported_error_names_column = False
    switched_off = {
        "test_timestamp_ms_column_strict_ms_passes": Cause.BACKEND,
        "test_timestamp_us_column_strict_ms_raises": Cause.BACKEND,
    }

    @classmethod
    def unsupported_error_types(cls) -> tuple[type[BaseException], ...]:
        from pyspark.errors import PySparkException

        return (*super().unsupported_error_types(), PySparkException)

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter

    @pytest.mark.skip(reason=_ONE_TIMESTAMP)
    def test_timestamp_ms_column_strict_ms_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None: ...

    @pytest.mark.skip(reason=_ONE_TIMESTAMP)
    def test_timestamp_us_column_strict_ms_raises(self, adapter: FrameworkAdapter, framework_instance: Any) -> None: ...


class TestSparkEmptyResultSuite(EmptyResultSuite):
    adapter_class = SparkAdapter

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter


class TestSparkAppendColumnsSuite(AppendColumnsSuite):
    adapter_class = SparkAdapter
    holds_nanoseconds = False
    holds_nested_aware = False
    needs_pinned_frame = True
    case_folds_names = True

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter

    def single_column(self, values: list[Any]) -> Any | None:
        return values

    def joined_frame(self, adapter: FrameworkAdapter) -> Any:
        session = adapter.connection
        left = session.createDataFrame([{"a": 1}, {"a": 2}, {"a": 3}])
        right = session.createDataFrame([{"a": 3, "b": 30}, {"a": 1, "b": 10}, {"a": 2, "b": 20}])
        return left.join(right, on="a")


from mloda._testing.compute_framework.connection_suite import ConnectionPickSuite  # noqa: E402
from tests.test_plugins.compute_framework.base_implementations.spark.spark_session_adapter import (  # noqa: E402
    SparkSessionAdapter,
)


class TestSparkSeedSuite(SparkSessionAdapter, SeedSuite):
    def change_in_place(self, data: Any, column: str, values: list[Any]) -> Any:
        """Spark has no in-place change, so this returns a new frame; the suite reads only the new column's presence."""
        import pyspark.sql.functions as F

        return data.withColumn(column, F.lit(0))


class TestSparkHeldColumnSuite(SparkSessionAdapter, HeldColumnSuite):
    """Spark keeps repeated names."""


_NO_PER_DATA_CONNECTION = "Spark data does not carry its own connection; no per-data connection check"


class TestSparkTfsConnectionInit(SparkSessionAdapter, ConnectionPickSuite):
    switched_off = {
        "test_adopt_connection_rejects_data_on_another_connection_than_the_bound_one": Cause.BACKEND,
        "test_adopt_connection_accepts_the_bound_connection_and_adopts_when_unbound": Cause.BACKEND,
        "test_missing_connection_error_names_the_dac_and_connection_handle": Cause.BACKEND,
    }

    def second_connection(self, second_adapter: FrameworkAdapter) -> Any:
        from unittest.mock import Mock

        return Mock(spec=SparkSession)

    @pytest.mark.skip(reason=_NO_PER_DATA_CONNECTION)
    def test_adopt_connection_rejects_data_on_another_connection_than_the_bound_one(
        self, *args: Any, **kwargs: Any
    ) -> None: ...

    @pytest.mark.skip(reason=_NO_PER_DATA_CONNECTION)
    def test_adopt_connection_accepts_the_bound_connection_and_adopts_when_unbound(
        self, *args: Any, **kwargs: Any
    ) -> None: ...

    @pytest.mark.skip(reason=_NO_PER_DATA_CONNECTION)
    def test_missing_connection_error_names_the_dac_and_connection_handle(self, *args: Any, **kwargs: Any) -> None: ...


class _AnalysisExceptionStandIn(Exception):
    """Stand-in for PySpark's AnalysisException carrying an error condition."""

    def __init__(self, condition: str | None) -> None:
        super().__init__("boom")
        self._condition = condition

    def getCondition(self) -> str | None:
        return self._condition


class TestSparkIsMissingColumnErrorStandIn:
    @pytest.fixture(autouse=True)
    def _patch_analysis_exception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "mloda_plugins.compute_framework.base_implementations.spark.spark_framework.AnalysisException",
            _AnalysisExceptionStandIn,
        )

    def test_unresolved_column_condition_is_a_missing_column(self) -> None:
        error = _AnalysisExceptionStandIn("UNRESOLVED_COLUMN.WITH_SUGGESTION")
        assert SparkFramework.is_missing_column_error(error) is True

    def test_other_condition_is_not_a_missing_column(self) -> None:
        assert SparkFramework.is_missing_column_error(_AnalysisExceptionStandIn("TABLE_OR_VIEW_NOT_FOUND")) is False

    def test_missing_condition_is_not_a_missing_column(self) -> None:
        assert SparkFramework.is_missing_column_error(_AnalysisExceptionStandIn(None)) is False


@pytest.mark.skipif(not PYSPARK_AVAILABLE, reason=SKIP_REASON or "PySpark is not available")
class TestSparkIsMissingColumnError:
    def test_analysis_error_without_unresolved_column_condition_is_not_a_missing_column(self) -> None:
        from pyspark.errors import AnalysisException

        error = AnalysisException(message="boom")
        assert SparkFramework.is_missing_column_error(error) is False


_SPARK_FRAMEWORK_MODULE = "mloda_plugins.compute_framework.base_implementations.spark.spark_framework"


class _FakeSparkFrame:
    """Stand-in for a Spark DataFrame whose attribute lookup falls through ``__getattr__``."""

    def filter(self) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        return object.__getattribute__(self, name)


class _FakePySparkAttributeError(AttributeError):
    """Stand-in for PySparkAttributeError carrying an error condition."""

    def __init__(self, condition: str, name: str | None, obj: Any) -> None:
        super().__init__("boom", name=name, obj=obj)
        self._condition = condition

    def getCondition(self) -> str:
        return self._condition


def _attribute_read_error(obj: Any, name: str, condition: str) -> _FakePySparkAttributeError:
    """Build the stand-in error from a real failed attribute lookup so ``name`` and ``obj`` are set."""
    with pytest.raises(AttributeError) as excinfo:
        getattr(obj, name)
    return _FakePySparkAttributeError(condition, excinfo.value.name, excinfo.value.obj)


class TestSparkIsMissingColumnErrorAttributeRead:
    @pytest.fixture(autouse=True)
    def _patch_pyspark_names(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            f"{_SPARK_FRAMEWORK_MODULE}.PySparkAttributeError", _FakePySparkAttributeError, raising=False
        )
        monkeypatch.setattr(f"{_SPARK_FRAMEWORK_MODULE}.DataFrame", _FakeSparkFrame, raising=False)

    def test_attribute_not_supported_on_a_frame_is_a_missing_column(self) -> None:
        error = _attribute_read_error(_FakeSparkFrame(), "x", "ATTRIBUTE_NOT_SUPPORTED")
        assert SparkFramework.is_missing_column_error(error) is True

    def test_plain_attribute_error_with_default_message_is_a_missing_column(self) -> None:
        with pytest.raises(AttributeError) as excinfo:
            getattr(_FakeSparkFrame(), "x")
        assert type(excinfo.value) is AttributeError
        assert SparkFramework.is_missing_column_error(excinfo.value) is True

    def test_jvm_attribute_not_supported_is_not_a_missing_column(self) -> None:
        error = _attribute_read_error(_FakeSparkFrame(), "x", "JVM_ATTRIBUTE_NOT_SUPPORTED")
        assert SparkFramework.is_missing_column_error(error) is False

    def test_misspelled_method_is_not_a_missing_column(self) -> None:
        error = _attribute_read_error(_FakeSparkFrame(), "fliter", "ATTRIBUTE_NOT_SUPPORTED")
        assert SparkFramework.is_missing_column_error(error) is False

    def test_attribute_error_on_a_non_frame_is_not_a_missing_column(self) -> None:
        error = _attribute_read_error(object(), "x", "ATTRIBUTE_NOT_SUPPORTED")
        assert SparkFramework.is_missing_column_error(error) is False


class TestSparkOutputSchemaSuite(OutputSchemaSuite):
    adapter_class = SparkAdapter

    @pytest.fixture
    def adapter(self, spark_session: Any) -> Iterator[FrameworkAdapter]:
        """SparkAdapter borrows the active session, so spark_session must exist first."""
        spark_adapter = self.adapter_class()
        with spark_adapter:
            yield spark_adapter


def _spark_types() -> Any:
    return pytest.importorskip("pyspark.sql.types")


def _jvm_free_spark_frame(spark_type: Any) -> Any:
    """A JVM-free stand-in for a one-column Spark DataFrame."""
    t = _spark_types()
    return SimpleNamespace(columns=["c"], schema=t.StructType([t.StructField("c", spark_type)]))


_SPARK_FOLDS = [
    (lambda t: t.ShortType(), "INT32"),
    (lambda t: t.DecimalType(10, 2), "DECIMAL"),
    (lambda t: t.DecimalType(38, 18), "DECIMAL"),
    (lambda t: t.TimestampType(), "TIMESTAMP_MICROS_TZ"),
    (lambda t: t.TimestampNTZType(), "TIMESTAMP_MICROS"),
]


@pytest.mark.parametrize("make_type, expected", _SPARK_FOLDS)
def test_extract_column_data_type_folds_inexact_types_jvm_free(make_type: Any, expected: str) -> None:
    from mloda.user import DataType

    frame = _jvm_free_spark_frame(make_type(_spark_types()))
    framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    assert framework._extract_column_data_type(frame, "c") == DataType[expected]


@pytest.mark.parametrize("metadata", [{}, {"other": "x"}, {"mloda.time_zone": "America/New_York"}])
def test_extract_column_data_type_timestamp_type_is_tz_jvm_free(metadata: dict[str, str]) -> None:
    from mloda.user import DataType

    t = _spark_types()
    field = t.StructField("c", t.TimestampType(), metadata=metadata)
    frame = SimpleNamespace(columns=["c"], schema=t.StructType([field]))
    framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    assert framework._extract_column_data_type(frame, "c") == DataType.TIMESTAMP_MICROS_TZ
    assert framework._extract_column_data_type(frame, "c") == framework._exact_column_data_type(frame, "c")


_SPARK_EXACT = [
    (lambda t: t.ByteType(), "INT8"),
    (lambda t: t.ShortType(), None),
    (lambda t: t.IntegerType(), "INT32"),
    (lambda t: t.LongType(), "INT64"),
    (lambda t: t.FloatType(), "FLOAT"),
    (lambda t: t.DoubleType(), "DOUBLE"),
    (lambda t: t.BooleanType(), "BOOLEAN"),
    (lambda t: t.StringType(), "STRING"),
    (lambda t: t.StringType("UTF8_LCASE"), "STRING"),
    (lambda t: t.BinaryType(), "BINARY"),
    (lambda t: t.DateType(), "DATE"),
    (lambda t: t.TimestampNTZType(), "TIMESTAMP_MICROS"),
    (lambda t: t.TimestampType(), "TIMESTAMP_MICROS_TZ"),
    (lambda t: t.ArrayType(t.LongType()), "LIST"),
    (lambda t: t.DecimalType(38, 18), "DECIMAL"),
    (lambda t: t.DecimalType(10, 2), None),
]


@pytest.mark.parametrize("make_type, expected", _SPARK_EXACT)
def test_spark_type_to_exact_data_type(make_type: Any, expected: str | None) -> None:
    from mloda.user import DataType

    result = SparkFramework._spark_type_to_exact_data_type(make_type(_spark_types()))
    assert result == (DataType[expected] if expected else None)


def test_exact_column_data_type_jvm_free() -> None:
    from mloda.user import DataType

    framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    frame = _jvm_free_spark_frame(_spark_types().TimestampType())
    assert framework._exact_column_data_type(frame, "c") == DataType.TIMESTAMP_MICROS_TZ
    assert framework._exact_column_data_type(frame, "nope") is None


_DT = datetime(2023, 3, 12, 6, 30)
_AWARE = _NY_START.astimezone(_NY)
_SPARK_TYPES = [
    pytest.param([None, 1, 2], "bigint", None, id="int_leading_none"),
    pytest.param([None, _DT] * 2, "timestamp_ntz", None, id="naive_leading_none"),
    pytest.param([_AWARE, pd.NaT, _AWARE + timedelta(hours=1)], "timestamp", "America/New_York", id="aware_ny_nat_gap"),
    pytest.param([[1, 2], [3]], "array<bigint>", None, id="list_ints"),
    pytest.param([[], None, [1.5, 2.5]], "array<double>", None, id="list_floats_leading_empty_and_none"),
    pytest.param([["a"], ["b", "c"]], "array<string>", None, id="list_strings"),
    pytest.param([[True, False]], "array<boolean>", None, id="list_bools"),
    pytest.param([[_DT, _DT]], "array<timestamp_ntz>", None, id="list_naive_datetimes"),
    pytest.param([(1, 2), (3,)], "array<bigint>", None, id="tuple_cells"),
    pytest.param([[pd.NaT, 1]], "array<bigint>", None, id="list_nat_element_skipped"),
    pytest.param([[], []], "array<string>", None, id="all_empty_lists"),
    pytest.param([[[1], [2, 3]], [[4]]], "array<array<bigint>>", None, id="list_of_lists"),
    pytest.param([{"a": 1, "b": None}, {"a": 2, "b": pd.NaT}], "struct<a:bigint,b:void>", None, id="dict_all_gap_key"),
    pytest.param([{"a": 1}, {"b": "x"}], "struct<a:bigint,b:string>", None, id="dict_disjoint_keys"),
    pytest.param([[{"a": 1}, {"a": 2, "b": 1.5}]], "array<struct<a:bigint,b:double>>", None, id="list_of_dicts"),
    pytest.param([{}, {}], "struct<>", None, id="empty_dicts"),
    pytest.param([2**63 - 1, -(2**63)], "bigint", None, id="int64_bounds_are_long"),
    pytest.param([None, np.int64(1), np.int32(-2), np.uint32(5)], "bigint", None, id="numpy_ints_are_bigint"),
    pytest.param([np.float64(1.5), None], "double", None, id="numpy_float64"),
    pytest.param([np.float32(1.5), None], "float", None, id="numpy_float32"),
    pytest.param([np.bool_(True), None], "boolean", None, id="numpy_bool"),
    pytest.param([1, 2.5], "double", None, id="int_and_float_widen"),
    pytest.param([[1, 2.5]], "array<double>", None, id="list_int_and_float_widen"),
    pytest.param([[Decimal("1.5")]], "array<decimal(2,1)>", None, id="nested_decimal"),
    pytest.param([[date(2023, 3, 12)]], "array<date>", None, id="nested_date"),
    pytest.param([[np.float64(1.5)], [np.float64(2.5)]], "array<double>", None, id="nested_numpy"),
    pytest.param([None, None], "void", None, id="all_none"),
    pytest.param([[None, None]], "array<string>", None, id="list_of_none"),
    pytest.param([[{"a": None}], []], "array<struct<a:string>>", None, id="list_of_structs_all_gap_key"),
    pytest.param([np.uint8(1)], "smallint", None, id="numpy_uint8"),
]


@pytest.mark.parametrize(("values", "expected", "zone"), _SPARK_TYPES)
def test_dict_column_spark_types_jvm_free(values: list[Any], expected: str, zone: str | None) -> None:
    _spark_types()
    from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import (
        spark_schema,
        spark_table,
    )

    table = spark_table(arrow_table({"n": values}))
    assert spark_schema(table.schema)["n"].dataType.simpleString() == expected
    assert getattr(table.schema.field("n").type, "tz", None) == zone


def test_transform_dict_names_the_mixed_column_without_a_session_jvm_free() -> None:
    _spark_types()
    framework = SparkFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    with pytest.raises(ValueError, match="'n'"):
        framework.transform({"n": [1, "x"]}, ["n"])

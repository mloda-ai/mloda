"""
Spark PyArrow Transformer Tests

This module contains comprehensive tests for the Spark PyArrow transformer implementation.

Requirements:
- PySpark must be installed (pip install pyspark)
- PyArrow must be installed (pip install pyarrow)
- Java 17+ must be installed and JAVA_HOME environment variable must be set

Environment Setup:
- JAVA_HOME: Must point to a valid Java installation

Test Coverage:
- Bidirectional transformation between Spark DataFrame and PyArrow Table
- Data integrity verification
- Error handling for missing dependencies
- Framework connection object handling

The tests use a shared SparkSession fixture to avoid Java gateway conflicts and
ensure proper resource management across all test methods.
"""

import pytest
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import (
    SparkPyArrowTransformer,
    reject_nested_zones,
)

# Import shared fixtures and availability flags from conftest.py
from tests.test_plugins.compute_framework.base_implementations.spark.conftest import (
    PYSPARK_AVAILABLE,
    SKIP_REASON,
)

import logging

logger = logging.getLogger(__name__)

# Import PySpark types for schema creation (only if available)
if PYSPARK_AVAILABLE:
    from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
else:
    StructType = None
    StructField = None
    StringType = None
    IntegerType = None
    DoubleType = None

try:
    import pyarrow as pa

    PYARROW_AVAILABLE = True
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]
    PYARROW_AVAILABLE = False


@pytest.fixture
def sample_spark_dataframe(spark_session: Any) -> Any:
    """Create a sample Spark DataFrame for testing."""
    if not PYSPARK_AVAILABLE:
        pytest.skip(SKIP_REASON or "PySpark is not available")

    data = [
        {"id": 1, "name": "Alice", "age": 25, "score": 85.5},
        {"id": 2, "name": "Bob", "age": 30, "score": 92.0},
        {"id": 3, "name": "Charlie", "age": 35, "score": 78.5},
        {"id": 4, "name": "David", "age": 28, "score": 88.0},
        {"id": 5, "name": "Eve", "age": 42, "score": 95.5},
    ]
    return spark_session.createDataFrame(data)


@pytest.fixture
def sample_pyarrow_table() -> Any:
    """Create a sample PyArrow Table for testing."""
    if not PYARROW_AVAILABLE:
        pytest.skip("PyArrow is not available")

    data = {
        "id": [1, 2, 3, 4, 5],
        "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
        "age": [25, 30, 35, 28, 42],
        "score": [85.5, 92.0, 78.5, 88.0, 95.5],
    }
    return pa.table(data)


@pytest.mark.skipif(
    not PYSPARK_AVAILABLE or not PYARROW_AVAILABLE, reason="PySpark or PyArrow is not installed. Skipping this test."
)
class TestSparkPyArrowTransformer:
    """Tests for SparkPyArrowTransformer."""

    def test_framework_types(self) -> None:
        """Test that framework types are correctly identified."""
        from pyspark.sql import DataFrame

        assert SparkPyArrowTransformer.framework() == DataFrame
        assert SparkPyArrowTransformer.other_framework() == pa.Table

    def test_import_methods(self) -> None:
        """Test that import methods work correctly."""
        # These should not raise exceptions
        SparkPyArrowTransformer.import_fw()
        SparkPyArrowTransformer.import_other_fw()

    def test_spark_to_pyarrow_transformation(self, sample_spark_dataframe: Any) -> None:
        """Test transformation from Spark DataFrame to PyArrow Table."""
        # Transform Spark DataFrame to PyArrow Table
        pyarrow_table = SparkPyArrowTransformer.transform_fw_to_other_fw(sample_spark_dataframe)

        # Verify the result is a PyArrow Table
        assert isinstance(pyarrow_table, pa.Table)

        # Verify data integrity
        assert pyarrow_table.num_rows == 5
        assert pyarrow_table.num_columns == 4

        # Check column names
        expected_columns = {"id", "name", "age", "score"}
        actual_columns = set(pyarrow_table.column_names)
        assert actual_columns == expected_columns

        # Check some data values
        id_column = pyarrow_table.column("id").to_pylist()
        assert id_column == [1, 2, 3, 4, 5]

        name_column = pyarrow_table.column("name").to_pylist()
        assert name_column == ["Alice", "Bob", "Charlie", "David", "Eve"]

    def test_pyarrow_to_spark_transformation(self, sample_pyarrow_table: Any, spark_session: Any) -> None:
        """Test transformation from PyArrow Table to Spark DataFrame."""
        # Transform PyArrow Table to Spark DataFrame
        spark_dataframe = SparkPyArrowTransformer.transform_other_fw_to_fw(
            sample_pyarrow_table, framework_connection_object=spark_session
        )

        # Verify the result is a Spark DataFrame
        from pyspark.sql import DataFrame

        assert isinstance(spark_dataframe, DataFrame)

        # Verify data integrity
        assert spark_dataframe.count() == 5
        assert len(spark_dataframe.columns) == 4

        # Check column names
        expected_columns = {"id", "name", "age", "score"}
        actual_columns = set(spark_dataframe.columns)
        assert actual_columns == expected_columns

        # Check some data values
        collected_data = spark_dataframe.collect()
        ids = [row["id"] for row in collected_data]
        assert sorted(ids) == [1, 2, 3, 4, 5]

        names = [row["name"] for row in collected_data]
        assert set(names) == {"Alice", "Bob", "Charlie", "David", "Eve"}

    def test_bidirectional_transformation(self, sample_spark_dataframe: Any, spark_session: Any) -> None:
        """Test bidirectional transformation preserves data integrity."""
        # Original Spark DataFrame
        original_data = sample_spark_dataframe.collect()
        original_count = sample_spark_dataframe.count()

        # Transform to PyArrow and back to Spark
        pyarrow_table = SparkPyArrowTransformer.transform_fw_to_other_fw(sample_spark_dataframe)
        restored_spark_df = SparkPyArrowTransformer.transform_other_fw_to_fw(
            pyarrow_table, framework_connection_object=spark_session
        )

        # Verify data integrity
        assert restored_spark_df.count() == original_count
        assert len(restored_spark_df.columns) == len(sample_spark_dataframe.columns)

        # Check that column names are preserved
        original_columns = set(sample_spark_dataframe.columns)
        restored_columns = set(restored_spark_df.columns)
        assert original_columns == restored_columns

        # Check that data values are preserved (order might be different)
        restored_data = restored_spark_df.collect()

        # Compare by converting to dictionaries and sorting by id
        original_dicts = sorted([row.asDict() for row in original_data], key=lambda x: x["id"])
        restored_dicts = sorted([row.asDict() for row in restored_data], key=lambda x: x["id"])

        assert original_dicts == restored_dicts

    def test_empty_dataframe_transformation(self, spark_session: Any) -> None:
        """Test transformation of empty Spark DataFrame."""
        # Create empty DataFrame with schema
        schema = StructType(
            [
                StructField("id", IntegerType(), True),
                StructField("name", StringType(), True),
                StructField("age", IntegerType(), True),
                StructField("score", DoubleType(), True),
            ]
        )
        empty_df = spark_session.createDataFrame([], schema)

        # Transform to PyArrow
        pyarrow_table = SparkPyArrowTransformer.transform_fw_to_other_fw(empty_df)

        # Verify empty table
        assert isinstance(pyarrow_table, pa.Table)
        assert pyarrow_table.num_rows == 0
        assert pyarrow_table.num_columns == 4

        restored = SparkPyArrowTransformer.transform_other_fw_to_fw(
            pyarrow_table, framework_connection_object=spark_session
        )
        assert len(restored.columns) == 4
        assert SparkPyArrowTransformer.transform_fw_to_other_fw(restored).schema == pyarrow_table.schema

    def test_pyarrow_to_spark_without_connection_object(self, sample_pyarrow_table: Any, spark_session: Any) -> None:
        """Test PyArrow to Spark transformation without explicit connection object."""
        # This should work because we have an active SparkSession
        spark_dataframe = SparkPyArrowTransformer.transform_other_fw_to_fw(sample_pyarrow_table)

        # Verify the result
        from pyspark.sql import DataFrame

        assert isinstance(spark_dataframe, DataFrame)
        assert spark_dataframe.count() == 5

    def test_pyarrow_to_spark_invalid_connection_object(self, sample_pyarrow_table: Any) -> None:
        """Test PyArrow to Spark transformation with invalid connection object."""
        with pytest.raises(ValueError, match="Expected a SparkSession object"):
            SparkPyArrowTransformer.transform_other_fw_to_fw(
                sample_pyarrow_table, framework_connection_object="invalid"
            )

    def test_transformation_with_different_data_types(self, spark_session: Any) -> None:
        """Test transformation with various Spark data types."""
        # Create DataFrame with different data types
        data = [
            {"int_col": 1, "str_col": "test", "float_col": 1.5, "bool_col": True},
            {"int_col": 2, "str_col": "data", "float_col": 2.5, "bool_col": False},
            {"int_col": 3, "str_col": "value", "float_col": 3.5, "bool_col": True},
        ]
        spark_df = spark_session.createDataFrame(data)

        # Transform to PyArrow and back
        pyarrow_table = SparkPyArrowTransformer.transform_fw_to_other_fw(spark_df)
        restored_df = SparkPyArrowTransformer.transform_other_fw_to_fw(
            pyarrow_table, framework_connection_object=spark_session
        )

        # Verify data types are preserved (approximately)
        assert restored_df.count() == 3
        assert len(restored_df.columns) == 4

        # Check that data is preserved
        original_data = spark_df.collect()
        restored_data = restored_df.collect()

        # Sort by int_col for comparison
        original_sorted = sorted([row.asDict() for row in original_data], key=lambda x: x["int_col"])
        restored_sorted = sorted([row.asDict() for row in restored_data], key=lambda x: x["int_col"])

        assert original_sorted == restored_sorted

    def test_large_dataframe_transformation(self, spark_session: Any) -> None:
        """Test transformation with a larger dataset."""
        # Create a larger dataset
        data = [{"id": i, "value": i * 2, "category": f"cat_{i % 3}"} for i in range(1000)]
        large_df = spark_session.createDataFrame(data)

        # Transform to PyArrow
        pyarrow_table = SparkPyArrowTransformer.transform_fw_to_other_fw(large_df)

        # Verify large table
        assert isinstance(pyarrow_table, pa.Table)
        assert pyarrow_table.num_rows == 1000
        assert pyarrow_table.num_columns == 3

        # Transform back to Spark
        restored_df = SparkPyArrowTransformer.transform_other_fw_to_fw(
            pyarrow_table, framework_connection_object=spark_session
        )

        # Verify large DataFrame
        from pyspark.sql import DataFrame

        assert isinstance(restored_df, DataFrame)
        assert restored_df.count() == 1000
        assert len(restored_df.columns) == 3

    def test_transformation_preserves_null_values(self, spark_session: Any) -> None:
        """Test that null values are preserved during transformation."""
        # Create DataFrame with null values
        data = [
            {"id": 1, "name": "Alice", "age": 25},
            {"id": 2, "name": None, "age": 30},
            {"id": 3, "name": "Charlie", "age": None},
            {"id": 4, "name": None, "age": None},
        ]
        df_with_nulls = spark_session.createDataFrame(data)

        # Transform to PyArrow and back
        pyarrow_table = SparkPyArrowTransformer.transform_fw_to_other_fw(df_with_nulls)
        restored_df = SparkPyArrowTransformer.transform_other_fw_to_fw(
            pyarrow_table, framework_connection_object=spark_session
        )

        # Verify null values are preserved
        assert restored_df.count() == 4

        # Check specific null values
        collected_data = restored_df.collect()
        sorted_data = sorted([row.asDict() for row in collected_data], key=lambda x: x["id"])

        assert sorted_data[1]["name"] is None  # id=2
        assert sorted_data[2]["age"] is None  # id=3
        assert sorted_data[3]["name"] is None and sorted_data[3]["age"] is None  # id=4

    @staticmethod
    def _zoned_table(zone: str, name: str = "ts") -> Any:
        from datetime import UTC, datetime

        instants = [datetime(2023, 3, 12, 6, 30, tzinfo=UTC), None, datetime(2023, 3, 12, 7, 30, tzinfo=UTC)]
        return pa.table(
            {"id": pa.array([1, 2, 3], type=pa.int64()), name: pa.array(instants, pa.timestamp("us", zone))}
        )

    @pytest.mark.parametrize("zone", ["America/New_York", "Asia/Kolkata", "UTC"])
    @pytest.mark.parametrize("name", ["ts", "a.b"])
    def test_zoned_column_round_trip_keeps_instants_and_zone(self, spark_session: Any, zone: str, name: str) -> None:
        source = self._zoned_table(zone, name)
        frame = SparkPyArrowTransformer.transform_other_fw_to_fw(source, framework_connection_object=spark_session)
        result = SparkPyArrowTransformer.transform_fw_to_other_fw(frame).sort_by("id")

        assert result.schema.field(name).type == pa.timestamp("us", tz=zone)
        assert (
            result.column(name).cast(pa.timestamp("us", tz="UTC")).to_pylist()
            == source.column(name).cast(pa.timestamp("us", tz="UTC")).to_pylist()
        )

    def test_zero_row_zoned_table_round_trip_keeps_schema_and_zone(self, spark_session: Any) -> None:
        source = self._zoned_table("America/New_York").slice(0, 0)
        frame = SparkPyArrowTransformer.transform_other_fw_to_fw(source, framework_connection_object=spark_session)
        result = SparkPyArrowTransformer.transform_fw_to_other_fw(frame)

        assert result.num_rows == 0
        assert result.schema == source.schema

    def test_zoned_column_round_trip_in_a_non_utc_session(
        self, spark_session: Any, spark_non_utc_timezone: Any
    ) -> None:
        source = self._zoned_table("Asia/Kolkata")
        frame = SparkPyArrowTransformer.transform_other_fw_to_fw(source, framework_connection_object=spark_session)
        result = SparkPyArrowTransformer.transform_fw_to_other_fw(frame).sort_by("id")

        assert result.schema.field("ts").type == pa.timestamp("us", tz="Asia/Kolkata")
        assert result.column("ts").to_pylist() == source.column("ts").to_pylist()

    def test_arrow_table_types_map_to_spark_types_and_keep_values(self, spark_session: Any) -> None:
        wall = datetime(2023, 3, 12, 6, 30)
        source = pa.table(
            {
                "naive": pa.array([wall, None], pa.timestamp("us")),
                "struct": pa.array([{"a": 1}, None], pa.struct([("a", pa.int64())])),
                "map": pa.array([[("k", 1)], None], pa.map_(pa.string(), pa.int64())),
                "null": pa.array([None, None], pa.null()),
                "i32": pa.array([1, None], pa.int32()),
                "i64": pa.array([2**40, None], pa.int64()),
                "dec": pa.array([Decimal("1.25"), None], pa.decimal128(10, 2)),
                "u32": pa.array([2**32 - 1, None], pa.uint32()),
                "dur": pa.array([timedelta(seconds=90), None], pa.duration("s")),
            }
        )
        frame = SparkPyArrowTransformer.transform_other_fw_to_fw(source, framework_connection_object=spark_session)

        types = {f.name: f.dataType.simpleString() for f in frame.schema.fields}
        assert types == {
            "naive": "timestamp_ntz",
            "struct": "struct<a:bigint>",
            "map": "map<string,bigint>",
            "null": "void",
            "i32": "int",
            "i64": "bigint",
            "dec": "decimal(10,2)",
            "u32": "bigint",
            "dur": "interval day to second",
        }
        row = frame.collect()[0].asDict(recursive=True)
        assert row["naive"] == wall
        assert row["struct"] == {"a": 1}
        assert row["map"] == {"k": 1}
        assert row["dec"] == Decimal("1.25")
        assert (row["i32"], row["i64"], row["u32"]) == (1, 2**40, 2**32 - 1)
        assert row["dur"] == timedelta(seconds=90)

    def test_with_time_zones_records_zones_in_field_metadata(self, spark_session: Any) -> None:
        from mloda_plugins.compute_framework.base_implementations.spark import spark_type_semantics as sem
        from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import (
            with_time_zones,
        )

        source = self._zoned_table("America/New_York")
        frame = spark_session.createDataFrame([(1, None)], "id long, ts timestamp")
        tagged = with_time_zones(frame, source.schema)

        assert sem.time_zone(tagged, "ts") == "America/New_York"
        assert sem.time_zone(tagged, "id") is None


@pytest.mark.parametrize(
    "kind",
    [
        "list",
        "large_list",
        "fixed_size_list",
        "list_of_list",
        "list_of_struct",
        "struct",
        "map",
        "list_of_dictionary",
        "struct_of_extension",
        "map_of_run_end_encoded",
        "list_of_dictionary_of_struct",
        "dictionary_of_list",
        "extension_of_struct",
        "run_end_encoded_of_list",
    ],
)
def test_reject_nested_zones_names_column_jvm_free(kind: str) -> None:
    ts = pa.timestamp("us", tz="UTC")
    types: dict[str, pa.DataType] = {
        "list": pa.list_(ts),
        "large_list": pa.large_list(ts),
        "fixed_size_list": pa.list_(ts, 2),
        "list_of_list": pa.list_(pa.list_(ts)),
        "list_of_struct": pa.list_(pa.struct([("ts", ts)])),
        "struct": pa.struct([("ts", ts)]),
        "map": pa.map_(pa.string(), ts),
        "list_of_dictionary": pa.list_(pa.dictionary(pa.int32(), ts)),
        "struct_of_extension": pa.struct([("ts", pa.opaque(ts, "t", "v"))]),
        "map_of_run_end_encoded": pa.map_(pa.string(), pa.run_end_encoded(pa.int32(), ts)),
        "list_of_dictionary_of_struct": pa.list_(pa.dictionary(pa.int32(), pa.struct([("ts", ts)]))),
        "dictionary_of_list": pa.dictionary(pa.int32(), pa.list_(ts)),
        "extension_of_struct": pa.opaque(pa.struct([("ts", ts)]), "t", "v"),
        "run_end_encoded_of_list": pa.run_end_encoded(pa.int32(), pa.list_(ts)),
    }
    with pytest.raises(TimeValueError, match="'n'"):
        reject_nested_zones(pa.schema([("ok", pa.int64()), ("n", types[kind])]))


_AWARE = datetime(2023, 3, 12, 6, 30, tzinfo=ZoneInfo("America/New_York"))


@pytest.mark.parametrize(
    ("values", "words"),
    [
        pytest.param([[_AWARE]], ["nested"], id="aware_in_list"),
        pytest.param([{"a": _AWARE}], ["nested"], id="aware_in_struct_cell"),
        pytest.param([np.uint64(2**63)], ["int64"], id="numpy_uint_past_int64"),
        pytest.param([[np.uint64(2**63)]], ["int64"], id="nested_uint_past_int64"),
        pytest.param([{"a": np.uint64(2**63)}], ["int64"], id="struct_uint_past_int64"),
        pytest.param([np.timedelta64(1001, "ns")], ["duration"], id="duration_sub_microsecond"),
        pytest.param(pa.array([Decimal("1.25")], pa.decimal256(40, 2)), ["decimal"], id="decimal256_past_38"),
        pytest.param(
            pa.array([[Decimal("1.25")]], pa.list_(pa.decimal256(40, 2))), ["decimal"], id="list_decimal256_past_38"
        ),
        pytest.param(
            pa.array([{"a": Decimal("1.25")}], pa.struct([("a", pa.decimal256(40, 2))])),
            ["decimal"],
            id="struct_decimal256_past_38",
        ),
        pytest.param(
            pa.array([[("k", Decimal("1.25"))]], pa.map_(pa.string(), pa.decimal256(40, 2))),
            ["decimal"],
            id="map_decimal256_past_38",
        ),
        pytest.param(
            pa.array([Decimal("1.25")], pa.decimal256(40, 2)).dictionary_encode(),
            ["decimal"],
            id="dictionary_decimal256_past_38",
        ),
        pytest.param(pa.array([1], pa.timestamp("ns")), ["sub-microsecond", "Spark"], id="timestamp_ns_digits"),
        pytest.param(
            pa.array([1], pa.timestamp("ns")).dictionary_encode(),
            ["sub-microsecond", "Spark"],
            id="dictionary_timestamp_ns_digits",
        ),
    ],
)
def test_spark_table_rejects_columns_naming_column_jvm_free(values: Any, words: list[str]) -> None:
    from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import spark_table

    with pytest.raises(ValueError) as error:
        spark_table(arrow_table({"n": values}))
    for text in ["'n'", *words]:
        assert text in str(error.value)
    if "nested" in words:
        assert isinstance(error.value, TimeValueError)


def test_spark_table_passes_whole_microsecond_timestamp_ns_jvm_free() -> None:
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import spark_table

    table = pa.table({"n": pa.array([1000, None, 2000000], pa.timestamp("ns"))})

    got = spark_table(table).column("n").cast(pa.timestamp("us")).to_pylist()
    assert got == [datetime(1970, 1, 1, 0, 0, 0, 1), None, datetime(1970, 1, 1, 0, 0, 0, 2000)]


def test_reject_nested_zones_passes_naive_lists_and_flat_zones_jvm_free() -> None:
    reject_nested_zones(
        pa.schema(
            [
                ("naive", pa.list_(pa.timestamp("us"))),
                ("naive_struct", pa.struct([("ts", pa.timestamp("us"))])),
                ("flat", pa.timestamp("us", tz="UTC")),
                ("naive_wrapped", pa.list_(pa.dictionary(pa.int32(), pa.timestamp("us")))),
                ("flat_wrapped", pa.dictionary(pa.int32(), pa.timestamp("us", tz="UTC"))),
            ]
        )
    )


def test_spark_schema_maps_arrow_map_types_jvm_free() -> None:
    pytest.importorskip("pyspark.sql.types")
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import spark_schema

    schema = spark_schema(
        pa.schema(
            [
                ("m", pa.list_(pa.map_(pa.string(), pa.null()))),
                ("top", pa.map_(pa.string(), pa.null())),
                pa.field("req", pa.map_(pa.string(), pa.int64()), nullable=False),
            ]
        )
    )
    assert schema["m"].dataType.simpleString() == "array<map<string,string>>"
    assert schema["top"].dataType.simpleString() == "map<string,void>"
    assert schema["req"].nullable is False
    assert schema["top"].nullable is True
    assert schema.fieldNames() == ["m", "top", "req"]


@pytest.mark.parametrize(
    "arrow_type",
    [
        pytest.param(pa.time32("s"), id="time32"),
        pytest.param(pa.list_(pa.time32("s")), id="list_time32"),
        pytest.param(pa.list_view(pa.int64()), id="list_view"),
        pytest.param(pa.large_list_view(pa.int64()), id="large_list_view"),
        pytest.param(pa.uuid(), id="extension"),
        pytest.param(pa.month_day_nano_interval(), id="month_day_nano_interval"),
    ],
)
def test_spark_schema_rejects_types_spark_cannot_take_naming_column_jvm_free(arrow_type: pa.DataType) -> None:
    pytest.importorskip("pyspark.sql.types")
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import spark_schema

    with pytest.raises(ValueError) as error:
        spark_schema(pa.schema([("ok", pa.int64()), ("n", arrow_type)]))
    for text in ["'n'", "cannot take Arrow type", str(arrow_type)]:
        assert text in str(error.value)
    if "time32" in str(arrow_type):
        assert "time32" in str(error.value)


@pytest.mark.parametrize("rows", [1, 0], ids=["rows", "zero_rows"])
def test_transform_other_fw_to_fw_rejects_nested_zones_jvm_free(rows: int) -> None:
    values = [[datetime(2021, 1, 1, 1, 30)]][:rows]
    table = pa.table({"n": pa.array(values, type=pa.list_(pa.timestamp("us", tz="UTC")))})
    with pytest.raises(TimeValueError, match="'n'"):
        SparkPyArrowTransformer.transform_other_fw_to_fw(table)


def test_transform_other_fw_to_fw_rejects_unsupported_type_without_session_jvm_free() -> None:
    pytest.importorskip("pyspark.sql.types")
    table = pa.table({"n": pa.array([b"0123456789abcdef"], pa.binary(16)).cast(pa.uuid())})
    with pytest.raises(ValueError, match="'n'"):
        SparkPyArrowTransformer.transform_other_fw_to_fw(table)


@pytest.mark.parametrize(
    "kind",
    [
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "date64",
        "uint64_max_int64",
        "uint64_all_null",
        "string_view",
        "list_uint32",
        "large_list_uint32",
        "struct_uint16",
        "map_uint8",
        "list_date64",
        "binary_view",
        "duration_s",
        "duration_ns_whole_us",
        "list_duration_ms",
        "duration_ns_all_null",
    ],
)
def test_spark_table_casts_types_spark_cannot_take_jvm_free(kind: str) -> None:
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import spark_table

    cases = {
        "uint8": (pa.array([1, None], pa.uint8()), pa.int16()),
        "uint16": (pa.array([1, None], pa.uint16()), pa.int32()),
        "uint32": (pa.array([1, None], pa.uint32()), pa.int64()),
        "uint64": (pa.array([1, None], pa.uint64()), pa.int64()),
        "float16": (pa.array([1.5, None], pa.float16()), pa.float32()),
        "date64": (pa.array([date(2023, 3, 12), None], pa.date64()), pa.date32()),
        "uint64_max_int64": (pa.array([2**63 - 1], pa.uint64()), pa.int64()),
        "uint64_all_null": (pa.array([None, None], pa.uint64()), pa.int64()),
        "list_uint32": (pa.array([[1, None], None], pa.list_(pa.uint32())), pa.list_(pa.int64())),
        "large_list_uint32": (pa.array([[1, None], None], pa.large_list(pa.uint32())), pa.large_list(pa.int64())),
        "struct_uint16": (
            pa.array([{"a": 1}, None], pa.struct([("a", pa.uint16())])),
            pa.struct([("a", pa.int32())]),
        ),
        "map_uint8": (
            pa.array([[("k", 1)], None], pa.map_(pa.string(), pa.uint8())),
            pa.map_(pa.string(), pa.int16()),
        ),
        "list_date64": (pa.array([[date(2023, 3, 12)], None], pa.list_(pa.date64())), pa.list_(pa.date32())),
    }
    cases["duration_s"] = (pa.array([1, None], pa.duration("s")), pa.duration("us"))
    cases["duration_ns_whole_us"] = (pa.array([2000, None], pa.duration("ns")), pa.duration("us"))
    cases["list_duration_ms"] = (
        pa.array([[1, None], None], pa.list_(pa.duration("ms"))),
        pa.list_(pa.duration("us")),
    )
    cases["duration_ns_all_null"] = (pa.array([None, None], pa.duration("ns")), pa.duration("us"))
    if kind == "string_view":
        if not hasattr(pa, "string_view"):
            pytest.skip("pyarrow has no string_view")
        cases["string_view"] = (pa.array(["a", None], pa.string_view()), pa.string())
    if kind == "binary_view":
        if not hasattr(pa, "binary_view"):
            pytest.skip("pyarrow has no binary_view")
        cases["binary_view"] = (pa.array([b"a", None], pa.binary_view()), pa.binary())
    source, expected = cases[kind]
    result = spark_table(pa.table({"n": source}))
    assert result.schema.field("n").type == expected
    assert result.column("n").to_pylist() == source.to_pylist()


def test_spark_table_cast_keeps_field_and_schema_metadata_jvm_free() -> None:
    from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import spark_table

    field = pa.field("n", pa.uint32(), nullable=False, metadata={b"k": b"v"})
    kept = pa.field("m", pa.int64(), nullable=False, metadata={b"k2": b"v2"})
    table = pa.table({"n": pa.array([1, 2], pa.uint32()), "m": pa.array([3, 4], pa.int64())}).cast(
        pa.schema([field, kept], metadata={b"s": b"t"})
    )
    result = spark_table(table)
    out = result.schema.field("n")
    assert out.type == pa.int64()
    assert out.nullable is False
    assert out.metadata == {b"k": b"v"}
    same = result.schema.field("m")
    assert same.type == pa.int64()
    assert same.nullable is False
    assert same.metadata == {b"k2": b"v2"}
    assert result.column("m").to_pylist() == [3, 4]
    assert result.schema.metadata == {b"s": b"t"}

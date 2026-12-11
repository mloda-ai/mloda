from collections.abc import Mapping
from typing import Any

from mloda.provider import BaseTransformer, TimeValueError
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import (
    _unwrap_arrow_type,
    assert_arrow_microsecond_precision,
)
from mloda_plugins.compute_framework.base_implementations.spark.spark_type_semantics import TIME_ZONE_METADATA_KEY

try:
    from pyspark.sql import DataFrame, SparkSession
except ImportError:
    DataFrame = None
    SparkSession = None

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


def with_zone_metadata(sdf: Any, zones: Mapping[str, str]) -> Any:
    """Record the given zone of each named timestamp column in the Spark field metadata."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import TimestampType

    if not zones:
        return sdf
    columns = []
    for field in sdf.schema.fields:
        column = F.col("`" + field.name.replace("`", "``") + "`")
        if field.name in zones and isinstance(field.dataType, TimestampType):
            column = column.alias(field.name, metadata={**field.metadata, TIME_ZONE_METADATA_KEY: zones[field.name]})
        columns.append(column)
    return sdf.select(*columns)


def with_time_zones(sdf: Any, schema: Any) -> Any:
    """Record the zone of each zoned Arrow timestamp field in the Spark field metadata."""
    zones = {f.name: f.type.tz for f in schema if pa.types.is_timestamp(f.type) and f.type.tz}
    return with_zone_metadata(sdf, zones)


def nested_zone_message(column: str) -> str:
    return (
        f"Column {column!r} holds aware datetimes in nested lists, structs or maps; "
        "Spark keeps the zone of top-level timestamp columns only; "
        "move them to top-level timestamp columns or store them as naive UTC."
    )


def _has_nested_zone(dtype: Any) -> bool:
    """True if a tz timestamp sits below the given type, through any nesting or wrapper type."""
    dtype = _unwrap_arrow_type(dtype)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        children = [dtype.value_type]
    elif pa.types.is_struct(dtype):
        children = [f.type for f in dtype]
    elif pa.types.is_map(dtype):
        children = [dtype.key_type, dtype.item_type]
    else:
        return False
    leaves = [_unwrap_arrow_type(c) for c in children]
    return any((pa.types.is_timestamp(c) and bool(c.tz)) or _has_nested_zone(c) for c in leaves)


def reject_nested_zones(schema: Any) -> None:
    """Raise if a tz timestamp is not a top-level field; Spark keeps zones of top-level columns only."""
    for field in schema:
        if _has_nested_zone(field.type):
            raise TimeValueError(nested_zone_message(field.name))


def _spark_type(dtype: Any) -> Any:
    """The Arrow type Spark takes in place of dtype at any depth; dtype itself if nothing changes."""
    if pa.types.is_uint8(dtype):
        return pa.int16()
    if pa.types.is_uint16(dtype):
        return pa.int32()
    if pa.types.is_uint32(dtype) or pa.types.is_uint64(dtype):
        return pa.int64()
    if pa.types.is_float16(dtype):
        return pa.float32()
    if pa.types.is_date64(dtype):
        return pa.date32()
    if hasattr(pa, "string_view") and dtype == pa.string_view():
        return pa.string()
    if hasattr(pa, "binary_view") and dtype == pa.binary_view():
        return pa.binary()
    if pa.types.is_duration(dtype) and dtype.unit != "us":
        return pa.duration("us")
    if pa.types.is_map(dtype):
        key, item = _spark_type(dtype.key_type), _spark_type(dtype.item_type)
        if key is dtype.key_type and item is dtype.item_type:
            return dtype
        return pa.map_(key, pa.field(dtype.item_field.name, item, dtype.item_field.nullable), dtype.keys_sorted)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        value = _spark_type(dtype.value_type)
        if value is dtype.value_type:
            return dtype
        field = dtype.value_field.with_type(value)
        if pa.types.is_list(dtype):
            return pa.list_(field)
        if pa.types.is_large_list(dtype):
            return pa.large_list(field)
        return pa.list_(field, dtype.list_size)
    if pa.types.is_struct(dtype):
        fields = [f.with_type(_spark_type(f.type)) for f in dtype]
        if all(new.type is old.type for new, old in zip(fields, dtype)):
            return dtype
        return pa.struct(fields)
    return dtype


def _has_wide_decimal(dtype: Any) -> bool:
    """True if a decimal with precision above 38 sits at any depth of dtype."""
    if pa.types.is_decimal(dtype):
        return bool(dtype.precision > 38)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype):
        return _has_wide_decimal(dtype.value_type)
    if pa.types.is_dictionary(dtype):
        return _has_wide_decimal(dtype.value_type)
    if pa.types.is_struct(dtype):
        return any(_has_wide_decimal(f.type) for f in dtype)
    if pa.types.is_map(dtype):
        return _has_wide_decimal(dtype.key_type) or _has_wide_decimal(dtype.item_type)
    return False


def spark_table(table: Any) -> Any:
    """Reject nested zones and wide decimals, cast types Spark cannot take, name failed casts; needs no JVM."""
    reject_nested_zones(table.schema)
    assert_arrow_microsecond_precision(table, "Spark")
    for field in table.schema:
        if _has_wide_decimal(field.type):
            raise ValueError(f"Column {field.name!r} has a decimal with precision beyond 38; use float or str.")
    target = pa.schema([f.with_type(_spark_type(f.type)) for f in table.schema], metadata=table.schema.metadata)
    if target.equals(table.schema, check_metadata=True):
        return table
    columns = []
    for index, field in enumerate(target):
        column = table.column(index)
        if not field.type.equals(column.type):
            try:
                column = column.cast(field.type)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
                raise ValueError(
                    f"Column {field.name!r} cannot be cast to {field.type} for Spark: {error}; store as float or str."
                ) from error
        columns.append(column)
    return pa.Table.from_arrays(columns, schema=target)


def _arrays_without_void(dtype: Any, under_array: bool = False) -> Any:
    """The Spark type with NullType inside arrays replaced by string."""
    from pyspark.sql.types import ArrayType, MapType, NullType, StringType, StructField, StructType

    if isinstance(dtype, NullType):
        return StringType() if under_array else dtype
    if isinstance(dtype, ArrayType):
        return ArrayType(_arrays_without_void(dtype.elementType, True), dtype.containsNull)
    if isinstance(dtype, StructType):
        return StructType(
            [StructField(f.name, _arrays_without_void(f.dataType, under_array), f.nullable, f.metadata) for f in dtype]
        )
    if isinstance(dtype, MapType):
        return MapType(
            _arrays_without_void(dtype.keyType, under_array),
            _arrays_without_void(dtype.valueType, under_array),
            dtype.valueContainsNull,
        )
    return dtype


def spark_schema(schema: Any) -> Any:
    """Spark schema of an Arrow schema; void inside arrays becomes string, unsupported types name the column."""
    from pyspark.errors import PySparkTypeError
    from pyspark.sql.pandas.types import from_arrow_type
    from pyspark.sql.types import StructField, StructType

    fields = []
    for f in schema:
        try:
            spark_type = from_arrow_type(f.type, prefer_timestamp_ntz=True)
        except PySparkTypeError as error:
            raise ValueError(f"Column {f.name!r}: Spark cannot take Arrow type {f.type}: {error}") from error
        fields.append(StructField(f.name, spark_type, nullable=f.nullable))
    return _arrays_without_void(StructType(fields))


class SparkPyArrowTransformer(BaseTransformer):
    """
    Transformer for converting between Spark DataFrame and PyArrow Table.

    This transformer handles bidirectional conversion between Spark DataFrame
    and PyArrow Table data structures, using Spark's native PyArrow integration
    for efficient zero-copy operations.
    """

    @classmethod
    def framework(cls) -> Any:
        if DataFrame is None:
            return NotImplementedError
        return DataFrame

    @classmethod
    def other_framework(cls) -> Any:
        if pa is None:
            return NotImplementedError
        return pa.Table

    @classmethod
    def import_fw(cls) -> None:
        from pyspark.sql import DataFrame  # noqa: F401

    @classmethod
    def import_other_fw(cls) -> None:
        import pyarrow as pa  # noqa: F401

    @classmethod
    def transform_fw_to_other_fw(cls, data: Any) -> Any:
        """
        Transform a Spark DataFrame to a PyArrow Table.

        This method uses Spark's native Arrow integration through toArrow()
        for efficient conversion.
        """
        table = data.toArrow()
        for index, (field, spark_field) in enumerate(zip(table.schema, data.schema.fields)):
            zone = spark_field.metadata.get(TIME_ZONE_METADATA_KEY)
            if zone is not None and pa.types.is_timestamp(field.type):
                table = table.set_column(
                    index, field.name, table.column(index).cast(pa.timestamp(field.type.unit, tz=zone))
                )
        return table

    @classmethod
    def transform_other_fw_to_fw(cls, data: Any, framework_connection_object: Any | None = None) -> Any:
        """Transform a PyArrow Table to a Spark DataFrame, using a schema derived from the Arrow schema."""
        table = spark_table(data)
        if DataFrame is None or SparkSession is None:
            raise ImportError("PySpark is not installed. To be able to use this framework, please install pyspark.")
        schema = spark_schema(table.schema)

        if framework_connection_object is not None:
            if not isinstance(framework_connection_object, SparkSession):
                raise ValueError(f"Expected a SparkSession object, got {type(framework_connection_object)}")
            spark = framework_connection_object
        else:
            spark = SparkSession.getActiveSession()
            if spark is None:
                raise ValueError("No active SparkSession found and no framework connection object provided.")

        return with_time_zones(spark.createDataFrame(table, schema=schema), table.schema)

import logging
import numbers
from datetime import datetime
from collections.abc import Callable, Sequence
from typing import Any
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.spark.spark_merge_engine import (
    SparkMergeEngine,
    spark_name_fold,
)
from mloda.user import FeatureName, ParallelizationMode
from mloda.provider import ComputeFramework, ConnectionRequirement
from mloda.provider import BaseFilterEngine, BaseMaskEngine
from mloda.provider import OutputSchema
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import aware_zone, is_gap, null_gaps
from mloda_plugins.compute_framework.base_implementations.attribute_column_read import is_attribute_column_read
from mloda_plugins.compute_framework.base_implementations.spark.spark_filter_engine import SparkFilterEngine
from mloda_plugins.compute_framework.base_implementations.spark.spark_mask_engine import SparkMaskEngine
from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import (
    nested_zone_message,
    with_zone_metadata,
)
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import pick_helper_column_name

try:
    from pyspark.sql import SparkSession, DataFrame
    from pyspark.sql.types import (
        ArrayType,
        StructType,
        StructField,
        StringType,
        IntegerType,
        LongType,
        DoubleType,
        BooleanType,
        TimestampType,
        TimestampNTZType,
    )
    import pyspark.sql.functions as F
    from pyspark.errors import AnalysisException
    from pyspark.errors import PySparkAttributeError
except ImportError:
    AnalysisException = None
    PySparkAttributeError = None
    SparkSession = None
    DataFrame = None
    ArrayType = None
    StructType = None
    StructField = None
    StringType = None
    IntegerType = None
    LongType = None
    DoubleType = None
    BooleanType = None
    TimestampType = None
    TimestampNTZType = None
    F = None

logger = logging.getLogger(__name__)

_SPARK_MISSING_COLUMN_CONDITION = "UNRESOLVED_COLUMN"
_SPARK_ATTRIBUTE_CONDITION = "ATTRIBUTE_NOT_SUPPORTED"


_LEAF_KINDS = (bool, int, float, str, datetime)


def _bag_kind(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return list
    if isinstance(value, dict):
        return dict
    return type(value)


def _is_int(value: Any) -> bool:
    """True for non-bool integers, numpy ints included."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _leaf_type(where: str, bag: list[Any], infer: Callable[[Any], Any]) -> Any:
    """Spark type of a non-empty leaf bag; ints past int32 become LongType, past int64 raise ValueError."""
    first = bag[0]
    if not _is_int(first):
        return infer(first)
    ints = [int(v) for v in bag if _is_int(v)]
    lo, hi = min(ints), max(ints)
    if lo < -(2**63) or hi >= 2**63:
        raise ValueError(f"{where} has ints beyond int64; Spark integers stop there, use float or str.")
    return LongType() if lo < -(2**31) or hi >= 2**31 else infer(int(first))


def _nested_type(name: str, path: str, bag: list[Any], infer: Callable[[Any], Any]) -> Any:
    """Spark type of a non-empty bag of non-gap values; raises ValueError naming the column."""
    where = f"Column {name!r}" + (f" field {path!r}" if path else "")
    kinds = {_bag_kind(v) for v in bag}
    if len(kinds) > 1:
        raise ValueError(f"{where} mixes {sorted(k.__name__ for k in kinds)}; use one type per column.")
    kind = kinds.pop()
    if kind is list:
        items = [e for cell in bag for e in cell if not is_gap(e)]
        return ArrayType(_nested_type(name, path, items, infer) if items else StringType())
    if kind is dict:
        keys = list(dict.fromkeys(k for cell in bag for k in cell))
        if not all(isinstance(k, str) for k in keys):
            raise ValueError(f"{where} has non-str dict keys {keys}.")
        fields = []
        for key in keys:
            present = [cell[key] for cell in bag if key in cell and not is_gap(cell[key])]
            sub = _nested_type(name, f"{path}.{key}" if path else key, present, infer) if present else StringType()
            fields.append(StructField(key, sub, True))
        return StructType(fields)
    if kind not in _LEAF_KINDS:
        raise ValueError(f"{where} has unsupported value type {kind.__name__}.")
    if kind is datetime:
        if any(v.tzinfo is not None for v in bag):
            raise ValueError(f"{where} has aware datetimes inside a list or dict; use naive datetimes.")
        return TimestampNTZType()
    return _leaf_type(where, bag, infer)


def _cell(value: Any) -> Any:
    """Row value for a cell: gaps, also nested ones, become None; numpy ints become Python ints."""
    if isinstance(value, (list, tuple, dict)):
        return null_gaps(value)
    if is_gap(value):
        return None
    return int(value) if type(value) is not int and _is_int(value) else value


def _has_aware_in_list(value: Any) -> bool:
    """True if a list, tuple or dict holds an aware datetime at any depth, skipping gaps."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_aware_in_list(v) for v in value if not is_gap(v))
    return isinstance(value, datetime) and value.tzinfo is not None


def _column_field(name: str, values: Sequence[Any], infer: Callable[[Any], Any]) -> tuple[Any, str | None]:
    """Return the StructField and the zone (if aware) for a column."""
    if any(isinstance(v, (list, tuple, dict)) and _has_aware_in_list(v) for v in values if not is_gap(v)):
        raise ValueError(nested_zone_message(name))
    zone = aware_zone(values, name)
    present = [v for v in values if not is_gap(v)]
    if zone is not None:
        return StructField(name, TimestampType(), True), zone
    if present and all(isinstance(v, datetime) for v in present):
        return StructField(name, TimestampNTZType(), True), None
    if any(isinstance(v, (list, tuple, dict)) for v in present):
        return StructField(name, _nested_type(name, "", present, infer), True), None
    return StructField(name, _leaf_type(f"Column {name!r}", present, infer) if present else infer(""), True), None


class SparkFramework(ComputeFramework):
    """Spark framework implementation for ComputeFramework.

    This framework leverages Apache Spark for distributed data processing.
    It requires a SparkSession to be provided through the framework connection object.
    """

    INSTALL_HINT = 'pip install "mloda[spark]"'

    def set_framework_connection_object(self, framework_connection_object: Any | None = None) -> None:
        """Use given SparkSession connection."""
        if SparkSession is None:
            raise ImportError("PySpark is not installed. To be able to use this framework, please install pyspark.")

        if self.framework_connection_object is None:
            if framework_connection_object is not None:
                if not isinstance(framework_connection_object, SparkSession):
                    raise ValueError(f"Expected a SparkSession object, got {type(framework_connection_object)}")
                self.framework_connection_object = framework_connection_object
            else:
                # Create a default local SparkSession if none provided
                self.framework_connection_object = (
                    SparkSession.builder.appName("MLoda-Spark-Framework")
                    .master("local[*]")
                    .config("spark.sql.adaptive.enabled", "true")
                    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
                    .getOrCreate()
                )

    @classmethod
    def connection_requirement(cls) -> ConnectionRequirement:
        return ConnectionRequirement.SELF_MANAGED

    @classmethod
    def _connection_matches(cls, conn: Any) -> bool:
        return SparkSession is not None and isinstance(conn, SparkSession)

    @staticmethod
    def is_available() -> bool:
        """Check if PySpark is installed and available."""
        try:
            from pyspark.sql import SparkSession  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def supported_parallelization_modes(cls) -> set[ParallelizationMode]:
        """The live SparkSession cannot cross a process boundary."""
        return {ParallelizationMode.SYNC, ParallelizationMode.THREADING}

    @classmethod
    def expected_data_framework(cls) -> Any:
        return cls.spark_dataframe()

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        if AnalysisException is not None and isinstance(error, AnalysisException):
            condition = error.getCondition()
            return condition is not None and condition.startswith(_SPARK_MISSING_COLUMN_CONDITION)
        if PySparkAttributeError is not None and isinstance(error, PySparkAttributeError):
            condition = error.getCondition()
            return condition == _SPARK_ATTRIBUTE_CONDITION and is_attribute_column_read(
                error, (DataFrame,), check_message=False
            )
        return is_attribute_column_read(error, (DataFrame,))

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        return SparkMergeEngine

    def select_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        column_names = set(data.columns)
        _selected_feature_names = self.identify_naming_convention(
            selected_feature_names, column_names, ordering=column_ordering, request_feature_order=request_feature_order
        )
        return data.select(*list(_selected_feature_names))

    @classmethod
    def extract_column_names(cls, data: Any) -> set[str]:
        return set(data.columns)

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        if column_name in data.columns:
            return str(data.schema[column_name].dataType)
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        from pyspark.sql.types import DecimalType, ShortType, TimestampType

        from mloda_plugins.compute_framework.base_implementations.spark.spark_type_semantics import time_zone

        spark_type = data.schema[column_name].dataType
        if isinstance(spark_type, ShortType):
            return DataType.INT32
        if isinstance(spark_type, DecimalType):
            return DataType.DECIMAL
        if isinstance(spark_type, TimestampType):
            return DataType.TIMESTAMP_MICROS if time_zone(data, column_name) is None else DataType.TIMESTAMP_MICROS_TZ
        return self._spark_type_to_exact_data_type(spark_type)

    def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        return self._spark_type_to_exact_data_type(data.schema[column_name].dataType)

    @staticmethod
    def _spark_type_to_exact_data_type(spark_type: Any) -> DataType | None:
        from pyspark.sql.types import (
            ArrayType,
            BinaryType,
            BooleanType,
            ByteType,
            DateType,
            DecimalType,
            DoubleType,
            FloatType,
            IntegerType,
            LongType,
            StringType,
            TimestampNTZType,
            TimestampType,
        )

        if isinstance(spark_type, DecimalType):
            return DataType.DECIMAL if (spark_type.precision, spark_type.scale) == (38, 18) else None
        exact = (
            (ByteType, DataType.INT8),
            (IntegerType, DataType.INT32),
            (LongType, DataType.INT64),
            (FloatType, DataType.FLOAT),
            (DoubleType, DataType.DOUBLE),
            (BooleanType, DataType.BOOLEAN),
            (StringType, DataType.STRING),
            (BinaryType, DataType.BINARY),
            (DateType, DataType.DATE),
            (TimestampNTZType, DataType.TIMESTAMP_MICROS),
            (TimestampType, DataType.TIMESTAMP_MICROS_TZ),
            (ArrayType, DataType.LIST),
        )
        return next((data_type for spark_class, data_type in exact if isinstance(spark_type, spark_class)), None)

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Read schema.fields once, rather than indexing the schema by name per column. Duplicate
        column names (e.g. an un-aliased join) collapse to the first occurrence.
        """
        if isinstance(data, dict):
            return super()._output_schema(data)
        fields = data.schema.fields
        if not fields:
            return None
        seen: dict[str, str] = {}
        for field in fields:
            seen.setdefault(field.name, str(field.dataType))
        return tuple((name, seen[name]) for name in sorted(seen, key=str))

    @classmethod
    def spark_dataframe(cls) -> Any:
        if DataFrame is None:
            raise ImportError("PySpark is not installed. To be able to use this framework, please install pyspark.")
        return DataFrame

    def _infer_spark_type(self, value: Any) -> Any:
        """Infer Spark data type from Python value."""
        if isinstance(value, bool):
            return BooleanType()
        elif isinstance(value, int):
            return IntegerType()
        elif isinstance(value, float):
            return DoubleType()
        else:
            return StringType()

    def transform(
        self,
        data: Any,
        feature_names: Sequence[str],
    ) -> Any:
        transformed_data = self.apply_compute_framework_transformer(data)
        if transformed_data is not None:
            return transformed_data

        if isinstance(data, dict):
            """Initial data: Transform dict to Spark DataFrame"""
            if self.framework_connection_object is None:
                self.set_framework_connection_object()

            spark = self.framework_connection_object

            # Handle empty dict
            if not data:
                return spark.createDataFrame([], StructType([]))  # type: ignore[union-attr]

            # Infer schema from the first row of data
            first_key = next(iter(data.keys()))
            if not data[first_key]:  # Empty list
                schema_fields = [StructField(col, StringType(), True) for col in data.keys()]
                schema = StructType(schema_fields)
                return spark.createDataFrame([], schema)  # type: ignore[union-attr]

            # Create schema based on first values
            schema_fields = []
            zones: dict[str, str] = {}
            for col_name, col_values in data.items():
                field, zone = _column_field(col_name, col_values, self._infer_spark_type)
                schema_fields.append(field)
                if zone:
                    zones[col_name] = zone

            schema = StructType(schema_fields)

            # Convert dict to list of rows
            if data:
                num_rows = len(next(iter(data.values())))
                rows = []
                for i in range(num_rows):
                    row = tuple(_cell(data[col][i]) for col in data.keys())
                    rows.append(row)
                return with_zone_metadata(spark.createDataFrame(rows, schema), zones)  # type: ignore[union-attr]
            else:
                return spark.createDataFrame([], schema)  # type: ignore[union-attr]

        if hasattr(data, "__iter__") and not isinstance(data, (str, bytes, DataFrame)):
            """Added data: Add column to DataFrame"""
            if len(feature_names) == 1:
                feature_name = next(iter(feature_names))
                self._require_pinned_frame_for_column(feature_name)
                return self._join_columns(self.data, {feature_name: list(data)})

            raise ValueError(f"Only one feature can be added at a time: {feature_names}")

        raise ValueError(f"Data {type(data)} is not supported by {self.__class__.__name__}")

    def _join_columns(self, base: Any, columns: dict[str, list[Any]]) -> Any:
        """Appends columns positionally to base with one row-number join; raises on a case-folded collision."""
        from pyspark.sql.window import Window

        fold = spark_name_fold(base)
        for name in columns:
            for existing in base.columns:
                if fold(existing) == fold(name):
                    raise ValueError(f"Feature {name!r} collides with existing column {existing!r}")

        rn = pick_helper_column_name(taken={*base.columns, *columns})
        window_spec = Window.orderBy(F.monotonically_increasing_id())
        existing_with_row_num = base.withColumn(rn, F.row_number().over(window_spec))

        if self.framework_connection_object is None:
            self.set_framework_connection_object()
        spark = self.framework_connection_object
        if spark is None:
            raise RuntimeError("Failed to initialize Spark session")

        values = list(columns.values())
        fields = [StructField(rn, IntegerType(), False)]
        zones: dict[str, str] = {}
        for name, column_values in columns.items():
            field, zone = _column_field(name, column_values, self._infer_spark_type)
            fields.append(field)
            if zone:
                zones[name] = zone
        new_data_df = spark.createDataFrame(
            [(i + 1, *(_cell(column[i]) for column in values)) for i in range(len(values[0]))],
            StructType(fields),
        )
        return with_zone_metadata(existing_with_row_num.join(new_data_df, rn).orderBy(rn).drop(rn), zones)

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        if not isinstance(data, DataFrame):
            return None
        fold = spark_name_fold(data)
        if {fold(c) for c in data.columns} & {fold(n) for n in columns}:
            return None
        row_count = data.count()
        if any(len(values) != row_count for values in columns.values()):
            return None
        return self._join_columns(data, {name: list(values) for name, values in columns.items()})

    @classmethod
    def _positional_append_needs_pinned_frame(cls) -> bool:
        return True

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        return SparkFilterEngine

    @classmethod
    def mask_engine(cls) -> type[BaseMaskEngine]:
        return SparkMaskEngine

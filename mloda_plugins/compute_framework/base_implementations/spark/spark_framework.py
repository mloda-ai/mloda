from collections.abc import Callable, Mapping, Sequence
from typing import Any
from mloda_plugins.compute_framework.base_implementations.spark import spark_type_semantics
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.spark.spark_merge_engine import (
    SparkMergeEngine,
    spark_name_fold,
)
from mloda.user import FeatureName, ParallelizationMode
from mloda.provider import ComputeFramework, ConnectionRequirement
from mloda.provider import BaseFilterEngine, BaseMaskEngine
from mloda.provider import OutputSchema
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table
from mloda_plugins.compute_framework.base_implementations.attribute_column_read import is_attribute_column_read
from mloda_plugins.compute_framework.base_implementations.spark.spark_filter_engine import SparkFilterEngine
from mloda_plugins.compute_framework.base_implementations.spark.spark_mask_engine import SparkMaskEngine
from mloda_plugins.compute_framework.base_implementations.spark.spark_pyarrow_transformer import (
    SparkPyArrowTransformer,
    with_time_zones,
)
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import pick_helper_column_name

try:
    from pyspark.sql import SparkSession, DataFrame
    from pyspark.sql.types import StructType
    import pyspark.sql.functions as F
    from pyspark.errors import AnalysisException
    from pyspark.errors import PySparkAttributeError
except ImportError:
    AnalysisException = None
    PySparkAttributeError = None
    SparkSession = None
    DataFrame = None
    StructType = None
    F = None

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]

_SPARK_MISSING_COLUMN_CONDITION = "UNRESOLVED_COLUMN"
_SPARK_ATTRIBUTE_CONDITION = "ATTRIBUTE_NOT_SUPPORTED"


class SparkFramework(ComputeFramework):
    """Spark framework implementation for ComputeFramework.

    This framework leverages Apache Spark for distributed data processing.
    It requires a SparkSession to be provided through the framework connection object.
    """

    INSTALL_HINT = 'pip install "mloda[spark]"'
    column_classifier = spark_type_semantics.column_semantics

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
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        return {
            TemporalLimit.TIMESTAMP_UNITS: "a second or millisecond timestamp is not held at its own unit",
            TemporalLimit.NANOSECOND_TIMESTAMPS: "sub-microsecond digits are not held",
            TemporalLimit.DATE_UNITS: "a date64 column is not held at its own type",
            TemporalLimit.TIME_OF_DAY: "a time-of-day column is not held at its own unit or type",
            TemporalLimit.NESTED_AWARE_TIMESTAMPS: "aware datetimes inside list or struct cells are not held",
        }

    @classmethod
    def connection_requirement(cls) -> ConnectionRequirement:
        return ConnectionRequirement.SELF_MANAGED

    @classmethod
    def _connection_matches(cls, conn: Any) -> bool:
        return SparkSession is not None and isinstance(conn, SparkSession)

    @classmethod
    def seed_frame(cls, data: Any) -> Any:
        """The DataFrame object cannot change in place; a plan over an external table still re-reads it."""
        return data

    @staticmethod
    def is_available() -> bool:
        """pyspark and pyarrow (dict builds and the transformer need it) must both be installed."""
        try:
            import pyarrow  # noqa: F401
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
    def _column_list(cls, data: Any) -> Sequence[str]:
        return list(data.columns)

    @staticmethod
    def _held_name_fold(data: Any) -> Callable[[str], str]:
        return spark_name_fold(data)

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        if column_name in data.columns:
            return str(data.schema[column_name].dataType)
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        from pyspark.sql.types import DecimalType, ShortType

        spark_type = data.schema[column_name].dataType
        if isinstance(spark_type, ShortType):
            return DataType.INT32
        if isinstance(spark_type, DecimalType):
            return DataType.DECIMAL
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
            if not data:
                if self.framework_connection_object is None:
                    self.set_framework_connection_object()
                return self.framework_connection_object.createDataFrame([], StructType([]))  # type: ignore[union-attr]

            table = arrow_table(data)
            if self.framework_connection_object is None:
                self.set_framework_connection_object()
            return SparkPyArrowTransformer.transform_other_fw_to_fw(table, self.framework_connection_object)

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

        table = arrow_table({rn: pa.array(range(1, len(next(iter(columns.values()))) + 1), pa.int64()), **columns})
        new_data_df = SparkPyArrowTransformer.transform_other_fw_to_fw(table, spark)
        return with_time_zones(existing_with_row_num.join(new_data_df, rn).orderBy(rn).drop(rn), table.schema)

    def _exact_row_count(self, data: Any) -> int | None:
        if isinstance(data, DataFrame):
            return int(data.count())
        return super()._exact_row_count(data)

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

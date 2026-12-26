from collections.abc import Mapping, Sequence
from typing import Any
from mloda_plugins.compute_framework.base_implementations.iceberg import iceberg_type_semantics
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda.provider import BaseMergeEngine
from mloda.user import FeatureName, ParallelizationMode
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table
from mloda.provider import ComputeFramework, ConnectionRequirement
from mloda.provider import BaseFilterEngine
from mloda.provider import OutputSchema
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_filter_engine import (
    IcebergFilterEngine,
    scan_columns,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import (
    PyArrowTable,
    arrow_append_columns,
    arrow_schema_field_type,
    arrow_schema_output_schema,
)

try:
    from pyiceberg.catalog import Catalog
    from pyiceberg.table import Table as IcebergTable
    from pyiceberg.types import (
        BinaryType,
        BooleanType,
        DateType,
        DecimalType,
        DoubleType,
        FloatType,
        IntegerType,
        ListType,
        LongType,
        StringType,
        TimestampType,
        TimestamptzType,
    )
    import pyarrow as pa
except ImportError:
    Catalog = None  # type: ignore[assignment,misc]
    IcebergTable = None  # type: ignore[assignment,misc]
    BinaryType = None  # type: ignore[assignment,misc]
    BooleanType = None  # type: ignore[assignment,misc]
    DateType = None  # type: ignore[assignment,misc]
    DecimalType = None  # type: ignore[assignment,misc]
    DoubleType = None  # type: ignore[assignment,misc]
    FloatType = None  # type: ignore[assignment,misc]
    IntegerType = None  # type: ignore[assignment,misc]
    ListType = None  # type: ignore[assignment,misc]
    LongType = None  # type: ignore[assignment,misc]
    StringType = None  # type: ignore[assignment,misc]
    TimestampType = None  # type: ignore[assignment,misc]
    TimestamptzType = None  # type: ignore[assignment,misc]
    pa = None  # type: ignore[assignment, unused-ignore]

_ICEBERG_EXACT_TYPES: list[tuple[Any, DataType]] = [
    (IntegerType, DataType.INT32),
    (LongType, DataType.INT64),
    (FloatType, DataType.FLOAT),
    (DoubleType, DataType.DOUBLE),
    (BooleanType, DataType.BOOLEAN),
    (StringType, DataType.STRING),
    (BinaryType, DataType.BINARY),
    (DateType, DataType.DATE),
    (TimestamptzType, DataType.TIMESTAMP_MICROS_TZ),
    (TimestampType, DataType.TIMESTAMP_MICROS),
    (ListType, DataType.LIST),
]


class IcebergFramework(ComputeFramework):
    """
    Iceberg compute framework implementation.

    This framework provides integration with Apache Iceberg tables, supporting
    schema evolution, time travel, and efficient data management. It uses PyArrow
    as the interchange format for compatibility with other mloda frameworks.

    Note: This implementation focuses on read operations. The catalog must be
    provided via set_framework_connection_object() before use.
    """

    INSTALL_HINT = 'pip install "mloda[iceberg]"'
    column_classifier = iceberg_type_semantics.column_semantics

    def set_framework_connection_object(self, framework_connection_object: Any | None = None) -> None:
        """
        Set the Iceberg catalog for table operations.

        Args:
            framework_connection_object: Iceberg catalog instance
        """
        if Catalog is None:
            raise ImportError("PyIceberg is not installed. To use this framework, please install pyiceberg.")

        if self.framework_connection_object is None:
            if framework_connection_object is not None:
                # Accept either a catalog instance or a table instance
                if hasattr(framework_connection_object, "load_table"):
                    # It's a catalog
                    self.framework_connection_object = framework_connection_object
                elif isinstance(framework_connection_object, IcebergTable):
                    # It's already a table - store it directly
                    self.framework_connection_object = framework_connection_object
                else:
                    raise ValueError(f"Expected an Iceberg catalog or table, got {type(framework_connection_object)}")

    @classmethod
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        return {
            TemporalLimit.TIMESTAMP_UNITS: "a second or millisecond timestamp is not held at its own unit",
            TemporalLimit.NANOSECOND_TIMESTAMPS: "sub-microsecond digits are not held",
            TemporalLimit.DATE_UNITS: "a date64 column is not held at its own type",
            TemporalLimit.TIME_OF_DAY: "a time-of-day column is not held at its own unit or type",
            TemporalLimit.DURATIONS: "a duration column is not held at its own unit or type",
            TemporalLimit.NON_UTC_ZONES: "zones other than UTC are not held",
        }

    @classmethod
    def connection_requirement(cls) -> ConnectionRequirement:
        return ConnectionRequirement.SELF_MANAGED

    @classmethod
    def _connection_matches(cls, conn: Any) -> bool:
        if Catalog is None:
            return False
        return hasattr(conn, "load_table") or (IcebergTable is not None and isinstance(conn, IcebergTable))

    @classmethod
    def seed_frame(cls, data: Any) -> Any | None:
        """Arrow tables are immutable; a native Iceberg table changes in place on commit, so it gets no seed."""
        return data if pa is not None and isinstance(data, pa.Table) else None

    @staticmethod
    def is_available() -> bool:
        """Check if PyIceberg is installed and available."""
        try:
            import pyiceberg  # noqa: F401
            import pyarrow  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def supported_parallelization_modes(cls) -> set[ParallelizationMode]:
        """The live catalog handle cannot cross a process boundary."""
        return {ParallelizationMode.SYNC, ParallelizationMode.THREADING}

    @classmethod
    def expected_data_framework(cls) -> Any:
        """Return the expected Iceberg table type."""
        if IcebergTable is None:
            raise ImportError("PyIceberg is not installed. To use this framework, please install pyiceberg.")
        return IcebergTable

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        if PyArrowTable.is_missing_column_error(error):
            return True
        return (
            isinstance(error, ValueError)
            and isinstance(error.__cause__, KeyError)
            and str(error).startswith("Could not find column")
        )

    @classmethod
    def result_framework(cls) -> type[ComputeFramework]:
        return PyArrowTable

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        """Iceberg tables don't support direct merging in this framework context."""
        raise NotImplementedError(
            f"Merge functionality is not implemented for {cls.__name__}. "
            "Iceberg tables are typically used for data lake scenarios where merging "
            "is handled at the catalog/table/engine level, not at the compute framework level."
        )

    def select_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        """Select the requested columns; an Iceberg table is scanned into a pa.Table."""
        column_names = self._extract_column_names(data)
        selected = list(
            self.identify_naming_convention(
                selected_feature_names,
                column_names,
                ordering=column_ordering,
                request_feature_order=request_feature_order,
            )
        )
        if IcebergTable is not None and isinstance(data, IcebergTable):
            data = scan_columns(data, selected)
        return data.select(selected)

    @classmethod
    def _column_list(cls, data: Any) -> Sequence[str]:
        if IcebergTable is not None and isinstance(data, IcebergTable):
            return list(data.schema().column_names)
        # After transform, data may be a PyArrow table
        return list(data.schema.names)

    @classmethod
    def _is_native_frame(cls, data: Any) -> bool:
        """A PyArrow table is native too, as transform emits it."""
        return (pa is not None and isinstance(data, pa.Table)) or super()._is_native_frame(data)

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        if IcebergTable is not None and isinstance(data, IcebergTable):
            schema = data.schema()
            if column_name not in set(schema.column_names):
                return None
            return str(schema.find_field(column_name).field_type)
        if pa is not None and isinstance(data, pa.Table):
            arrow_type = arrow_schema_field_type(data.schema, column_name)
            if arrow_type is None:
                return None
            return str(arrow_type)
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if IcebergTable is not None and isinstance(data, IcebergTable):
            field_type = self._native_field_type(data, column_name)
            if isinstance(field_type, DecimalType):
                return DataType.DECIMAL
            return self._iceberg_type_to_exact_data_type(field_type)
        if pa is not None and isinstance(data, pa.Table):
            arrow_type = arrow_schema_field_type(data.schema, column_name)
            if arrow_type is None:
                return None
            return DataType.from_arrow_type_safe(arrow_type)
        return None

    def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if IcebergTable is not None and isinstance(data, IcebergTable):
            return self._iceberg_type_to_exact_data_type(self._native_field_type(data, column_name))
        if pa is not None and isinstance(data, pa.Table):
            arrow_type = arrow_schema_field_type(data.schema, column_name)
            return None if arrow_type is None else DataType._from_arrow_type_exact(arrow_type)
        return None

    @staticmethod
    def _iceberg_type_to_exact_data_type(field_type: Any) -> DataType | None:
        if isinstance(field_type, DecimalType):
            return DataType.DECIMAL if (field_type.precision, field_type.scale) == (38, 18) else None
        return next((dt for t, dt in _ICEBERG_EXACT_TYPES if isinstance(field_type, t)), None)

    @staticmethod
    def _native_field_type(table: Any, column_name: str) -> Any | None:
        schema = table.schema()
        if column_name not in schema.column_names:
            return None
        return schema.find_field(column_name).field_type

    def _exact_row_count(self, data: Any) -> int | None:
        if IcebergTable is None or not isinstance(data, IcebergTable):
            return super()._exact_row_count(data)
        snapshot = data.current_snapshot()
        if snapshot is None:
            return 0
        summary = snapshot.summary.additional_properties if snapshot.summary is not None else {}
        no_deletes = summary.get("total-position-deletes") == "0" and summary.get("total-equality-deletes") == "0"
        if no_deletes and "total-records" in summary:
            return int(summary["total-records"])
        return int(data.scan().to_arrow().num_rows)

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        if not isinstance(data, pa.Table):
            return None
        return arrow_append_columns(data, columns)

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Read the schema once and build the sorted (name, dtype) pairs directly: for a native
        Iceberg table, schema.column_names (nested fields included, e.g. "b.c") read once, then
        schema.find_field(name) per name, an O(1) cached lookup rather than the O(columns) rebuild
        of set(schema.column_names) the old per-column path did. For the PyArrow interchange shape
        reached post-transform, delegate to the same helper PyArrowTable uses.
        """
        if isinstance(data, dict):
            return super()._output_schema(data)
        if IcebergTable is not None and isinstance(data, IcebergTable):
            schema = data.schema()
            names = schema.column_names
            if not names:
                return None
            seen: dict[str, str | None] = {}
            for name in names:
                seen.setdefault(name, str(schema.find_field(name).field_type))
            return tuple((name, seen[name]) for name in sorted(seen, key=str))
        if pa is not None and isinstance(data, pa.Table):
            return arrow_schema_output_schema(data.schema)
        return super()._output_schema(data)

    def transform(self, data: Any, feature_names: Sequence[str]) -> Any:
        """
        Transform data to Iceberg table format.

        Args:
            data: Input data (dict, PyArrow table, etc.)
            feature_names: Sequence of feature names

        Returns:
            Transformed data in Iceberg table format
        """
        # First try the standard transformer approach
        transformed_data = self.apply_compute_framework_transformer(data)
        if transformed_data is not None:
            return transformed_data

        if isinstance(data, dict):
            """Initial data: Transform dict to PyArrow table (Iceberg table creation requires catalog context)"""
            # Convert dict to PyArrow table first
            # The transformer will handle conversion to Iceberg table when needed
            if pa is None:
                raise ImportError("PyArrow is not installed. To use this framework, please install pyarrow.")
            return arrow_table(data)

        if isinstance(data, IcebergTable):
            """Data is already an Iceberg table"""
            return data

        if pa is not None and isinstance(data, pa.Table):
            """PyArrow table: Pass through as-is since Iceberg can work with PyArrow"""
            # For now, we'll pass PyArrow tables through as-is
            # In a real implementation, you might want to convert to Iceberg table
            # but that requires catalog context and table naming
            return data

        raise ValueError(f"Data type {type(data)} is not supported by {self.__class__.__name__}")

    def validate_expected_framework(self, location: str | None = None) -> None:
        """
        Override to accept both Iceberg tables and PyArrow tables.

        Since Iceberg framework can work with PyArrow tables as an interchange format,
        we accept both types.
        """
        if self.expected_data_framework() is None:
            return

        if self.data is None:
            return

        # If location is a string, it means it is a uuid of the object in arrow flight.
        if isinstance(location, str) and self.data is not None:
            return

        # Accept both Iceberg tables and PyArrow tables
        if isinstance(self.data, self.expected_data_framework()):
            return

        if pa is not None and isinstance(self.data, pa.Table):
            return

        raise ValueError(f"Data type {type(self.data)} is not supported by {self.__class__.__name__}")

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        """Return the Iceberg filter engine."""
        return IcebergFilterEngine

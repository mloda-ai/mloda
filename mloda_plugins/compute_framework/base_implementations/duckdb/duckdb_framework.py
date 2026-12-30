from collections.abc import Callable, Mapping, Sequence
from typing import Any
from mloda_plugins.compute_framework.base_implementations.duckdb import duckdb_type_semantics
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.hook_context import OutputSchema
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    MissingRelationColumnError,
    fold_identifier,
)
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_merge_engine import DuckDBMergeEngine
from mloda.user import FeatureName, ParallelizationMode
from mloda.provider import ComputeFramework, ConnectionRequirement
from mloda.provider import BaseFilterEngine, BaseMaskEngine
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_filter_engine import DuckDBFilterEngine
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_mask_engine import DuckDBMaskEngine
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_table as arrow_table_from

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore[assignment]

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


def holds_aware_nanoseconds_at_microseconds() -> bool:
    """True when duckdb is installed and below major version 2."""
    return duckdb is not None and int(duckdb.__version__.split(".")[0]) < 2


_DUCKDB_MISSING_COLUMN_FRAGMENTS = ("not found in FROM clause", "does not have a column named")


_DUCKDB_EXACT_TYPE_MAP: dict[str, DataType] = {
    "INTEGER": DataType.INT32,
    "BIGINT": DataType.INT64,
    "TINYINT": DataType.INT8,
    "UTINYINT": DataType.UINT8,
    "UBIGINT": DataType.UINT64,
    "FLOAT": DataType.FLOAT,
    "DOUBLE": DataType.DOUBLE,
    "REAL": DataType.FLOAT,
    "BOOLEAN": DataType.BOOLEAN,
    "VARCHAR": DataType.STRING,
    "BLOB": DataType.BINARY,
    "DATE": DataType.DATE,
    "TIMESTAMP": DataType.TIMESTAMP_MICROS,
    "TIMESTAMP_MS": DataType.TIMESTAMP_MILLIS,
    "TIMESTAMP WITH TIME ZONE": DataType.TIMESTAMP_MICROS_TZ,
    "TIMESTAMPTZ": DataType.TIMESTAMP_MICROS_TZ,
    "TIMESTAMPTZ_NS": DataType.TIMESTAMP_MICROS_TZ,
    "DECIMAL(38,18)": DataType.DECIMAL,
}
_DUCKDB_FOLDS: dict[str, DataType] = {
    "SMALLINT": DataType.INT32,
    "USMALLINT": DataType.INT32,
    "UINTEGER": DataType.INT64,
    "HUGEINT": DataType.INT64,
    "TIMESTAMP_S": DataType.TIMESTAMP_MICROS,
    "TIMESTAMP_NS": DataType.TIMESTAMP_MICROS,
}


class DuckDBFramework(ComputeFramework):
    """DuckDB framework implementation for ComputeFramework.

    This framework does not support multiprocessing, so it should not be used with multiprocessing.
    """

    INSTALL_HINT = 'pip install "mloda[duckdb]"'
    column_classifier = duckdb_type_semantics.column_semantics

    def set_framework_connection_object(self, framework_connection_object: Any | None = None) -> None:
        """Use given DuckDB connection.

        Pins the DuckDB session timezone to UTC on first assignment so that timestamp
        operations (DATE_TRUNC, time_bucket, EPOCH, ...) are deterministic regardless of
        the incoming connection's preset TimeZone. This is a global set-and-leave, not a
        save/restore: DuckdbRelation is lazy and the SQL only materializes at
        to_arrow_table(), long after this method returns, so restoring the zone here would
        revert it before any relation materializes. The zone persists for the connection's
        lifetime under the framework, so it only needs to be set once at first assignment.
        """
        if duckdb is None:
            raise ImportError("DuckDB is not installed. To be able to use this framework, please install duckdb.")
        if framework_connection_object is None:
            raise ValueError(
                f"A DuckDB connection object is required. Put the connection in the DataAccessCollection and select it with {CONNECTION_HANDLE_OPTION}."
            )
        if not isinstance(framework_connection_object, duckdb.DuckDBPyConnection):
            raise ValueError(f"Expected a DuckDB connection object, got {type(framework_connection_object)}")
        if self.framework_connection_object is not None:
            if self.framework_connection_object is not framework_connection_object:
                raise ValueError("A different connection is already set. Cannot replace an existing connection.")
            return
        framework_connection_object.execute("SET TimeZone='UTC'")
        self.framework_connection_object = framework_connection_object

    @classmethod
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        limits: dict[TemporalLimit, str] = {
            TemporalLimit.TIME_OF_DAY: "a time-of-day column is held at microseconds",
            TemporalLimit.DURATIONS: "an INTERVAL column has no unit",
            TemporalLimit.NANOSECOND_RANGE: "aligning a key to nanoseconds raises outside years 1677 to 2262",
        }
        if holds_aware_nanoseconds_at_microseconds():
            limits[TemporalLimit.NANOSECOND_TIMESTAMPS] = "an aware nanosecond timestamp is held at microseconds"
        return limits

    @classmethod
    def connection_requirement(cls) -> ConnectionRequirement:
        return ConnectionRequirement.REQUIRED

    @classmethod
    def _connection_matches(cls, conn: Any) -> bool:
        return duckdb is not None and isinstance(conn, duckdb.DuckDBPyConnection)

    @classmethod
    def connection_of(cls, data: Any) -> Any | None:
        return data.connection if isinstance(data, DuckdbRelation) else None

    @classmethod
    def seed_frame(cls, data: Any) -> Any:
        return data

    @staticmethod
    def is_available() -> bool:
        """duckdb alone is not enough: data only enters the framework through Arrow (transform() from a
        dict and every framework transformer), so pyarrow decides availability too."""
        try:
            import duckdb  # noqa: F401
            import pyarrow  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def expected_data_framework(cls) -> Any:
        return cls.duckdb_relation()

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        if isinstance(error, MissingRelationColumnError):
            return True
        return (
            duckdb is not None
            and isinstance(error, duckdb.BinderException)
            and any(fragment in str(error) for fragment in _DUCKDB_MISSING_COLUMN_FRAGMENTS)
        )

    @classmethod
    def result_framework(cls) -> type[ComputeFramework]:
        from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

        return PyArrowTable

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        return DuckDBMergeEngine

    def select_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        """Materialize the final result as a PyArrow Table."""
        return self.select_native_data_by_column_names(
            data, selected_feature_names, column_ordering, request_feature_order
        ).to_arrow_table()

    def select_native_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        """The selected columns as a lazy DuckdbRelation."""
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
        return fold_identifier

    def _row_count(self, data: Any) -> int | None:
        """A DuckdbRelation's __len__ runs a COUNT query; never call it for observability."""
        if isinstance(data, DuckdbRelation):
            return None
        return super()._row_count(data)

    def _exact_row_count(self, data: Any) -> int | None:
        if isinstance(data, DuckdbRelation):
            return len(data)
        return super()._exact_row_count(data)

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        if not isinstance(data, DuckdbRelation):
            return None
        if {fold_identifier(c) for c in data.columns} & {fold_identifier(n) for n in columns}:
            return None
        rows = len(data)
        if any(len(values) != rows for values in columns.values()):
            return None
        appended = data.append_columns({name: list(values) for name, values in columns.items()})
        return DuckdbRelation.from_arrow(appended._connection, appended.to_arrow_table())

    @classmethod
    def _positional_append_needs_pinned_frame(cls) -> bool:
        return True

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        if column_name in data.columns:
            dtypes = data.types
            idx = data.columns.index(column_name)
            return str(dtypes[idx])
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        duckdb_type = data.types[data.columns.index(column_name)]
        type_str = str(duckdb_type).upper()
        if duckdb_type.id not in ("list", "array"):
            if type_str in _DUCKDB_FOLDS:
                return _DUCKDB_FOLDS[type_str]
            if type_str.startswith("DECIMAL"):
                return DataType.DECIMAL
        return self._duckdb_type_to_exact_data_type(duckdb_type)

    def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        return self._duckdb_type_to_exact_data_type(data.types[data.columns.index(column_name)])

    @staticmethod
    def _duckdb_type_to_exact_data_type(duckdb_type: Any) -> DataType | None:
        if duckdb_type.id in ("list", "array"):
            return DataType.LIST
        return _DUCKDB_EXACT_TYPE_MAP.get(str(duckdb_type).upper())

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Read columns/types once and zip them; never index into columns per name.

        Duplicate column names (e.g. an un-aliased join) collapse to one entry, first
        occurrence wins.
        """
        if isinstance(data, dict):
            return super()._output_schema(data)
        columns = data.columns
        if not columns:
            return None
        types = data.types
        seen: dict[str, str] = {}
        for name, dtype in zip(columns, types):
            seen.setdefault(name, str(dtype))
        return tuple((name, seen[name]) for name in sorted(seen, key=str))

    @classmethod
    def duckdb_relation(cls) -> Any:
        if duckdb is None:
            raise ImportError("DuckDB is not installed. To be able to use this framework, please install duckdb.")
        return DuckdbRelation

    def transform(
        self,
        data: Any,
        feature_names: Sequence[str],
    ) -> Any:
        transformed_data = self.apply_compute_framework_transformer(data)
        if transformed_data is not None:
            return transformed_data

        if isinstance(data, dict):
            """Initial data: Transform dict to DuckDB relation"""
            if pa is None:
                raise ImportError(
                    "pyarrow is required to build a DuckDB relation from a dict. "
                    "Install it with: pip install 'mloda[duckdb]'"
                )
            arrow_table = arrow_table_from(data)

            if self.framework_connection_object is None:
                raise ValueError(
                    "Framework connection object is not set. Please call set_framework_connection_object() first."
                )
            return DuckdbRelation.from_arrow(self.framework_connection_object, arrow_table)

        if hasattr(data, "__iter__") and not isinstance(data, (str, bytes)):
            if len(feature_names) == 1:
                feature_name = next(iter(feature_names))
                self._require_pinned_frame_for_column(feature_name)
                return self.data.append_column(feature_name, list(data))
            raise ValueError(f"Only one feature can be added at a time: {feature_names}")

        raise ValueError(f"Data {type(data)} is not supported by {self.__class__.__name__}")

    @classmethod
    def supported_parallelization_modes(cls) -> set[ParallelizationMode]:
        """The live connection is reused without thread isolation and cannot cross a process boundary."""
        return {ParallelizationMode.SYNC}

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        return DuckDBFilterEngine

    @classmethod
    def mask_engine(cls) -> type[BaseMaskEngine]:
        return DuckDBMaskEngine

from typing import Any

from mloda_plugins.compute_framework.base_implementations.duckdb import duckdb_type_semantics
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_mask_engine import (
    SqlBaseMaskEngine,
)


class DuckDBMaskEngine(SqlBaseMaskEngine):
    column_classifier = duckdb_type_semantics.column_semantics

    @classmethod
    def supported_data_type(cls) -> type[Any]:
        return DuckdbRelation

    @classmethod
    def _nan_condition(cls, data: Any, column: str) -> str | None:
        return duckdb_type_semantics.nan_condition(data, column)

    @classmethod
    def _check_nan_data(cls, data: Any, method: str) -> None:
        """Reject None before _nan_condition reads data's column types."""
        cls._require_data(data, method)

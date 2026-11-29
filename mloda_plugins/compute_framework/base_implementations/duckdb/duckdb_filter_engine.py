from datetime import datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.duckdb import duckdb_type_semantics
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_filter_engine import SqlBaseFilterEngine
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident


class DuckDBFilterEngine(SqlBaseFilterEngine):
    provides_column_semantics = True

    @classmethod
    def _column_semantics(cls, data: Any, column: str) -> ColumnSemantics:
        return duckdb_type_semantics.column_semantics(data, column)

    @classmethod
    def _build_regex_condition(cls, column_name: str, value: str) -> tuple[str, tuple[Any, ...]]:
        return f"regexp_matches({quote_ident(column_name)}, ?)", (value,)

    @classmethod
    def _inclusion_condition(cls, col: str, param: str, present: list[Any]) -> str:
        # DuckDB 1.x needs pytz to bind a tz-aware IN list
        if any(isinstance(v, datetime) and v.tzinfo is not None for v in present):
            return "(" + " OR ".join(f"{col} = {param}" for _ in present) + ")"
        return super()._inclusion_condition(col, param, present)

    @classmethod
    def _nan_condition(cls, data: Any, column: str) -> str | None:
        return duckdb_type_semantics.nan_condition(data, column)

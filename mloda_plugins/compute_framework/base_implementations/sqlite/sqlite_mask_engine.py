from typing import Any

from mloda.core.abstract_plugins.components.contract.time_value import datetime_bounds
from mloda_plugins.compute_framework.base_implementations.sql import sql_type_semantics
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_instant import (
    INSTANT_FN,
    is_date_or_timestamp,
    register_instant_function,
    require_instant_bounds,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_text_awareness import (
    require_text_bound_awareness,
)
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_mask_engine import (
    SqlBaseMaskEngine,
)


class SqliteMaskEngine(SqlBaseMaskEngine):
    column_classifier = sql_type_semantics.column_semantics

    @classmethod
    def _require_bound_awareness(cls, data: Any, column: str, *bounds: Any) -> None:
        """Also check a datetime bound against the awareness of an ISO-8601 text column."""
        super()._require_bound_awareness(data, column, *bounds)
        if data is not None:
            require_text_bound_awareness(data, column, datetime_bounds(bounds), "mask bound")

    @classmethod
    def supported_data_type(cls) -> type[Any]:
        return SqliteRelation

    @classmethod
    def _comparison_sql(cls, data: Any, column: str, *bounds: Any) -> tuple[str, str]:
        if data is not None and is_date_or_timestamp(data, column):
            require_instant_bounds(column, bounds, inline=True)
            register_instant_function(data.connection)
            return f"{INSTANT_FN}({quote_ident(column)})", f"{INSTANT_FN}({{}})"
        return super()._comparison_sql(data, column, *bounds)

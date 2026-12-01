from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
)
from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_text_awareness
from mloda.core.filter.single_filter import SingleFilter
from mloda_plugins.compute_framework.base_implementations.sql import sql_type_semantics
from mloda_plugins.compute_framework.base_implementations.sql.sql_base_filter_engine import SqlBaseFilterEngine
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_instant import (
    INSTANT_FN,
    is_date_or_timestamp,
    register_instant_function,
    require_instant_bounds,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_value_sample import sample_string_values


class SqliteFilterEngine(SqlBaseFilterEngine):
    column_classifier = sql_type_semantics.column_semantics

    @classmethod
    def _validate_temporal_filter_bounds(cls, data: Any, filter_feature: SingleFilter) -> None:
        """Also check a datetime bound against the awareness of an ISO-8601 text column."""
        super()._validate_temporal_filter_bounds(data, filter_feature)
        bounds = cls._datetime_bounds(filter_feature)
        column = filter_feature.name
        if not bounds or not sql_type_semantics.is_string_like_arrow_type(data.types[data.columns.index(column)]):
            return
        aware = iso8601_text_awareness(sample_string_values(data, column))
        if aware is None:
            return
        column_sem = ColumnSemantics(ColumnKind.INSTANT if aware else ColumnKind.WALL_TIME)
        contract = ComparisonContract(required=frozenset())
        for bound in bounds:
            bound_sem = ColumnSemantics(ColumnKind.WALL_TIME if bound.tzinfo is None else ColumnKind.INSTANT)
            contract.require_compatible(column_sem, bound_sem, column, "filter bound")

    @classmethod
    def _comparison_operands(cls, data: Any, column: str, *bounds: Any) -> tuple[str, str]:
        if column not in data.columns or not is_date_or_timestamp(data, column):
            return super()._comparison_operands(data, column, *bounds)
        require_instant_bounds(column, bounds)
        register_instant_function(data.connection)
        return f"{INSTANT_FN}({quote_ident(column)})", f"{INSTANT_FN}(?)"

    @classmethod
    def _build_regex_condition(cls, column_name: str, value: str) -> tuple[str, tuple[Any, ...]]:
        return f"{quote_ident(column_name)} REGEXP ?", (value,)

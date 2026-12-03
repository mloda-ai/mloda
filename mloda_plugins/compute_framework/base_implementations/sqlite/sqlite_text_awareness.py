"""Timezone-awareness check of datetime bounds against an ISO-8601 text column of a sqlite relation."""

from typing import Any, cast

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
)
from mloda.core.abstract_plugins.components.contract.time_value import TimeKind, time_kind
from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_text_awareness
from mloda_plugins.compute_framework.base_implementations.sql import sql_type_semantics
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_value_sample import sample_string_values


def require_text_bound_awareness(data: Any, column: str, bounds: list[Any], label: str) -> None:
    """Raise TimeValueError when a bound's awareness differs from that of an ISO-8601 text column."""
    if not bounds or not sql_type_semantics.is_string_like_arrow_type(data.types[data.columns.index(column)]):
        return
    aware = iso8601_text_awareness(sample_string_values(data, column))
    if aware is None:
        return
    column_sem = ColumnSemantics(ColumnKind.INSTANT if aware else ColumnKind.WALL_TIME)
    contract = ComparisonContract(required=frozenset())
    for bound in bounds:
        bound_sem = ColumnSemantics(ColumnKind.from_time_kind(cast(TimeKind, time_kind(bound))))
        contract.require_compatible(column_sem, bound_sem, column, label)

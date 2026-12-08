"""Check of date and datetime bounds against an ISO-8601 text column of a sqlite relation."""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
    TimeValueError,
)
from mloda.core.abstract_plugins.components.contract.time_value import TimeKind, bound_semantics, time_kind
from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_text_kind
from mloda_plugins.compute_framework.base_implementations.sql import sql_type_semantics
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_value_sample import sample_string_values

_BOUND_KINDS = frozenset({TimeKind.INSTANT, TimeKind.WALL_TIME, TimeKind.DATE})


def require_text_bound_awareness(data: Any, column: str, bounds: list[Any], label: str) -> None:
    """Raise TimeValueError when a bound's kind or awareness differs from that of an ISO-8601 text column."""
    selected = [b for b in bounds if time_kind(b) in _BOUND_KINDS]
    if not selected or not sql_type_semantics.is_string_like_arrow_type(data.types[data.columns.index(column)]):
        return
    kind = iso8601_text_kind(sample_string_values(data, column))
    if kind is None:
        return
    if kind is ColumnKind.OTHER:
        raise TimeValueError(
            f"Column {column!r} mixes ISO-8601 dates and datetimes, so a {label} cannot compare with it; "
            "make them all dates or all datetimes."
        )
    column_sem = ColumnSemantics(kind)
    contract = ComparisonContract(required=frozenset())
    for bound in selected:
        contract.require_compatible(column_sem, bound_semantics(bound), column, label)

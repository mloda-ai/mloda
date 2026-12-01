"""Column-semantics introspector for python_dict data.

python_dict carries no schema: the kind is read from the values of the column. The native
representation is columnar: column name to a list of values.
"""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda.core.abstract_plugins.components.contract.value_inspection import values_semantics


def column_semantics(data: dict[str, list[Any]], column: str) -> ColumnSemantics | None:
    """Return the observed semantics of ``column``; None when it holds no non-null value."""
    return values_semantics(data.get(column, []))

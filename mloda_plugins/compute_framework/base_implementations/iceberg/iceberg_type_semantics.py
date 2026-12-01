"""Column classifier for Iceberg tables (schema to arrow) and arrow tables."""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.pyarrow import pyarrow_type_semantics
from mloda_plugins.compute_framework.base_implementations.sql.sql_type_semantics import column_semantics_from_arrow

try:
    from pyiceberg.table import Table as IcebergTable
except ImportError:
    IcebergTable = None  # type: ignore[assignment, misc, unused-ignore]


def column_semantics(data: Any, column: str) -> ColumnSemantics | None:
    if IcebergTable is not None and isinstance(data, IcebergTable):
        from pyiceberg.io.pyarrow import schema_to_pyarrow

        return column_semantics_from_arrow(schema_to_pyarrow(data.schema().find_field(column).field_type))
    return pyarrow_type_semantics.column_semantics(data, column)

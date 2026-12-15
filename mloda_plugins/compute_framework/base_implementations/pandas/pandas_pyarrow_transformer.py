from typing import Any

from mloda.provider import BaseTransformer
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import arrow_to_pandas

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]


def _beyond_int64(value: Any) -> bool:
    """Whether a cell holds a Python int, also nested in a dict or list, that Arrow cannot infer as int64."""
    if isinstance(value, int) and not isinstance(value, bool):
        return not -(2**63) <= value < 2**63
    if isinstance(value, dict):
        return any(_beyond_int64(v) for v in value.values())
    if pd.api.types.is_list_like(value):
        return any(_beyond_int64(v) for v in value)
    return False


def _decimal_types_mapper(arrow_type: Any) -> Any | None:
    """Keep decimal columns Arrow-backed to preserve precision and scale; numpy dtypes otherwise."""
    if pa.types.is_decimal(arrow_type):
        return pd.ArrowDtype(arrow_type)
    return None


class PandasPyArrowTransformer(BaseTransformer):
    """
    Transformer for converting between Pandas DataFrame and PyArrow Table.

    This transformer handles bidirectional conversion between Pandas DataFrame
    and PyArrow Table data structures, ensuring proper data type handling and
    metadata management during the transformation process.
    """

    @classmethod
    def framework(cls) -> Any:
        if pd is None:
            return NotImplementedError
        return pd.DataFrame

    @classmethod
    def other_framework(cls) -> Any:
        if pa is None:
            return NotImplementedError
        return pa.Table

    @classmethod
    def import_fw(cls) -> None:
        import pandas as pd  # noqa: F401

    @classmethod
    def import_other_fw(cls) -> None:
        import pyarrow as pa  # noqa: F401

    @classmethod
    def transform_fw_to_other_fw(cls, data: Any) -> Any:
        """
        Transform a Pandas DataFrame to a PyArrow Table.

        This method converts a Pandas DataFrame to a PyArrow Table and
        removes the pandas-specific schema metadata to ensure clean conversion.
        """
        # drop pandas schema metadata
        try:
            pyarrow_table = pa.Table.from_pandas(data)
        except OverflowError as error:
            # Only searched on failure, so the usual conversion does not walk every object cell.
            column = next(
                (name for name, cells in data.items() if cells.dtype == object and any(map(_beyond_int64, cells))),
                None,
            )
            if column is None:
                raise
            raise OverflowError(
                f"Column '{column}' holds an int outside the int64 range, which Arrow cannot infer from Python ints; "
                "cast it to an Arrow type such as uint64 before the conversion."
            ) from error
        schema = pyarrow_table.schema
        metadata = schema.metadata.copy() if schema.metadata else {}
        metadata.pop(b"pandas", None)
        new_schema = schema.with_metadata(metadata)
        return pa.Table.from_arrays(pyarrow_table.columns, schema=new_schema)

    @classmethod
    def transform_other_fw_to_fw(cls, data: Any, framework_connection_object: Any | None = None) -> Any:
        return arrow_to_pandas(data, _decimal_types_mapper)

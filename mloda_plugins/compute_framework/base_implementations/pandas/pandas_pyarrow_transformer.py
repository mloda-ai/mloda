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
        try:
            pyarrow_table = pa.Table.from_pandas(data)
        except OverflowError as exc:
            # Arrow infers Python integers in object columns as int64, even inside lists and structs.
            for name, column in data.items():
                if column.dtype == object:
                    try:
                        pa.array(column, from_pandas=True)
                    except OverflowError:
                        raise OverflowError(f"Overflow converting column {name!r} to Arrow: {exc}") from exc
            raise

        # drop pandas schema metadata
        schema = pyarrow_table.schema
        metadata = schema.metadata.copy() if schema.metadata else {}
        metadata.pop(b"pandas", None)
        new_schema = schema.with_metadata(metadata)
        return pa.Table.from_arrays(pyarrow_table.columns, schema=new_schema)

    @classmethod
    def transform_other_fw_to_fw(cls, data: Any, framework_connection_object: Any | None = None) -> Any:
        return arrow_to_pandas(data, _decimal_types_mapper)

import json
from typing import Any

from mloda.provider import BaseTransformer
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import _is_list_like, arrow_to_pandas

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import pyarrow as pa
    import pyarrow.compute as pc
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]
    pc = None  # type: ignore[assignment, unused-ignore]


def _decimal_types_mapper(arrow_type: Any) -> Any | None:
    """Keep decimal columns Arrow-backed to preserve precision and scale; numpy dtypes otherwise."""
    if pa.types.is_decimal(arrow_type):
        return pd.ArrowDtype(arrow_type)
    return None


def _nullable_int_mapper(arrow_type: Any) -> Any | None:
    if pa.types.is_integer(arrow_type):
        dtypes = {
            pa.int8(): pd.Int8Dtype(),
            pa.int16(): pd.Int16Dtype(),
            pa.int32(): pd.Int32Dtype(),
            pa.int64(): pd.Int64Dtype(),
            pa.uint8(): pd.UInt8Dtype(),
            pa.uint16(): pd.UInt16Dtype(),
            pa.uint32(): pd.UInt32Dtype(),
            pa.uint64(): pd.UInt64Dtype(),
        }
        return dtypes[arrow_type]
    return None


def _holds_integer(arrow_type: Any) -> bool:
    """Whether a list, struct, map or dictionary type has an integer child at any depth."""
    if pa.types.is_integer(arrow_type):
        return True
    if pa.types.is_struct(arrow_type):
        return any(_holds_integer(f.type) for f in arrow_type)
    if pa.types.is_map(arrow_type):
        return _holds_integer(arrow_type.key_type) or _holds_integer(arrow_type.item_type)
    if pa.types.is_dictionary(arrow_type):
        return _holds_integer(arrow_type.value_type)
    if _is_list_like(arrow_type) or pa.types.is_list_view(arrow_type) or pa.types.is_large_list_view(arrow_type):
        return _holds_integer(arrow_type.value_type)
    return False


def _index_column_names(data: Any) -> set[str]:
    metadata = data.schema.metadata or {}
    if b"pandas" not in metadata:
        return set()
    return {c for c in json.loads(metadata[b"pandas"]).get("index_columns", []) if isinstance(c, str)}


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
        pyarrow_table = pa.Table.from_pandas(data)
        schema = pyarrow_table.schema
        metadata = schema.metadata.copy() if schema.metadata else {}
        metadata.pop(b"pandas", None)
        new_schema = schema.with_metadata(metadata)
        return pa.Table.from_arrays(pyarrow_table.columns, schema=new_schema)

    @classmethod
    def transform_other_fw_to_fw(cls, data: Any, framework_connection_object: Any | None = None) -> Any:
        frame = arrow_to_pandas(data, _decimal_types_mapper)
        index_names = _index_column_names(data)
        position = 0
        for i, field in enumerate(data.schema):
            if field.name in index_names:
                continue
            frame_position = position
            position += 1
            is_ree = pa.types.is_run_end_encoded(field.type)
            arrow_type = field.type.value_type if is_ree else field.type
            column = data.column(i)
            if pa.types.is_integer(arrow_type):
                if is_ree:
                    column = pc.run_end_decode(column)
                if column.null_count == 0:
                    continue
                mapper = _nullable_int_mapper
                integer_object_nulls = False
            elif _holds_integer(arrow_type):
                mapper = _decimal_types_mapper
                integer_object_nulls = True
            else:
                continue
            if is_ree and not pa.types.is_integer(arrow_type):
                column = pc.run_end_decode(column)
            one = pa.Table.from_arrays([column], names=[field.name])
            frame.isetitem(frame_position, arrow_to_pandas(one, mapper, integer_object_nulls).iloc[:, 0].array)
        return frame

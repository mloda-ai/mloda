import os
from datetime import UTC, datetime
from typing import Any

from mloda.provider import BaseTransformer

try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = None  # type: ignore[assignment, unused-ignore]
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


def _is_list_like(arrow_type: Any) -> bool:
    return bool(
        pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type)
    )


def _has_nested_aware(arrow_type: Any, nested: bool = False) -> bool:
    """True if an aware timestamp sits in a struct field or map entry, where pandas gets Python datetimes."""
    if pa.types.is_timestamp(arrow_type):
        return nested and arrow_type.tz is not None
    if pa.types.is_struct(arrow_type):
        return any(_has_nested_aware(field.type, True) for field in arrow_type)
    if pa.types.is_map(arrow_type):
        return _has_nested_aware(arrow_type.key_type, True) or _has_nested_aware(arrow_type.item_type, True)
    if _is_list_like(arrow_type):
        return _has_nested_aware(arrow_type.value_type, nested)
    return False


def _rezone(value: Any, arrow_type: Any) -> Any:
    """Give naive UTC datetimes of aware Arrow timestamps back their zone, keeping the pandas container shapes."""
    if value is None:
        return None
    if pa.types.is_timestamp(arrow_type):
        if arrow_type.tz is None or not isinstance(value, datetime) or value.tzinfo is not None:
            return value
        return value.replace(tzinfo=UTC).astimezone(pa.lib.string_to_tzinfo(arrow_type.tz))
    if pa.types.is_struct(arrow_type) and isinstance(value, dict):
        return {field.name: _rezone(value.get(field.name), field.type) for field in arrow_type}
    if pa.types.is_map(arrow_type) and isinstance(value, list):
        return [(_rezone(k, arrow_type.key_type), _rezone(v, arrow_type.item_type)) for k, v in value]
    if _is_list_like(arrow_type) and isinstance(value, np.ndarray) and value.dtype.kind == "O":
        out = value.copy()
        for i, item in enumerate(value):
            out[i] = _rezone(item, arrow_type.value_type)
        return out
    return value


def _restore_nested_zones(df: Any, table: Any) -> Any:
    """PYARROW_IGNORE_TIMEZONE makes to_pandas return aware timestamps in struct fields and maps as naive UTC."""
    if not os.environ.get("PYARROW_IGNORE_TIMEZONE"):
        return df
    same_columns = len(df.columns) == table.num_columns
    for i, label in enumerate(df.columns):
        # pandas metadata can move columns into the index, then the Arrow field is found by name.
        index = i if same_columns else table.schema.get_field_index(str(label))
        field = table.schema.field(index) if index >= 0 else None
        if field is not None and _has_nested_aware(field.type):
            column = df.iloc[:, i]
            values = pd.Series([_rezone(v, field.type) for v in column], index=column.index, dtype=object)
            df.isetitem(i, values)
    return df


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
        df = pa.Table.to_pandas(data, types_mapper=_decimal_types_mapper)
        return _restore_nested_zones(df, data)

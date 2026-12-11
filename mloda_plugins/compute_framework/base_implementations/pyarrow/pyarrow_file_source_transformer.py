import io
from collections.abc import Callable, Iterator
from typing import Any

from mloda.core.abstract_plugins.components.input_data.file_source import FileSource
from mloda.core.optional_dependency import require
from mloda.provider import BaseTransformer
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_file_source_transformer import (
    MISSING_CELL_TOKENS,
    formatted_number_column,
)

try:
    import pyarrow as pa
except ImportError:
    pa = None  # type: ignore[assignment, unused-ignore]

_CELL_RE = (
    r"^\(?-?(?:[$€£¥]|[A-Z]{3})? ?-?\(?(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?\)?"
    r" ?(?:[$€£¥]|[A-Z]{3})?\)?$"
)
SUPPORTED_FORMATS = ("csv", "parquet", "json", "feather", "orc")


def unsupported_format_error(transformer: str, file_format: str) -> ValueError:
    return ValueError(
        f"{transformer} cannot read format {file_format!r}; supported: {', '.join(SUPPORTED_FORMATS)}. "
        "Fix: override file_format() if the suffix is a supported format under another name, "
        "add an Implementation for the framework, or override load_neutral."
    )


class _CarryTrailingCR(io.RawIOBase):
    """Holds back a trailing CR: PyArrow's CSV reader drops an LF that opens a buffer after a CR, even if quoted."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._carried = b""

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        fresh: bytes = self._stream.read(max(size - len(self._carried), 0) if size > 0 else -1)
        data, self._carried = self._carried + fresh, b""
        if size > 0 and fresh and len(data) > 1 and data.endswith(b"\r"):
            data, self._carried = data[:-1], b"\r"
        return data


def _chunked_cells(column: Any) -> Iterator[str | None]:
    for chunk in column.chunks:
        yield from chunk.to_pylist()


def pyarrow_file_loader(file_format: str) -> Callable[[Any, Any, Any], Any]:
    """Build a ``(group, match, features)`` loader reading one fixed file format into a pa.Table."""

    def load(group: Any, match: Any, features: Any) -> Any:
        build = getattr(group, "file_source", None)
        if build is not None:
            source = build(match.access, file_format, features)
        else:
            source = FileSource(path=match.access, format=file_format, columns=tuple(sorted(features.get_all_names())))
        return FileSourcePyArrowTransformer.transform_fw_to_other_fw(source)

    return load


class FileSourcePyArrowTransformer(BaseTransformer):
    """Materialize a ``FileSource`` descriptor into a ``pa.Table`` using PyArrow readers."""

    @classmethod
    def framework(cls) -> Any:
        from mloda.core.abstract_plugins.components.input_data.file_source import FileSource

        return FileSource

    @classmethod
    def other_framework(cls) -> Any:
        if pa is None:
            return NotImplementedError
        return pa.Table

    @classmethod
    def import_fw(cls) -> None:
        import mloda.core.abstract_plugins.components.input_data.file_source  # noqa: F401

    @classmethod
    def import_other_fw(cls) -> None:
        import pyarrow as pa  # noqa: F401

    @classmethod
    def transform_fw_to_other_fw(cls, data: Any) -> Any:
        columns = list(data.columns)
        if data.format == "csv":
            from pyarrow import csv as pyarrow_csv

            with pa.input_stream(data.path) as stream:
                table = pyarrow_csv.read_csv(
                    _CarryTrailingCR(stream),
                    # A quoted line break can straddle PyArrow's block border.
                    parse_options=pyarrow_csv.ParseOptions(newlines_in_values=True),
                    convert_options=pyarrow_csv.ConvertOptions(include_columns=columns),
                )
            from pyarrow import compute as pc

            for index, field in enumerate(table.schema):
                if pa.types.is_string(field.type):
                    column = table.column(index)
                    # Both are necessary conditions of the rule: they keep text columns out of the Python pass.
                    if not pc.any(pc.match_substring_regex(column, r"[0-9]\.[0-9]|[0-9],[0-9]{3},[0-9]{3}")).as_py():
                        continue
                    fits = pc.or_(
                        pc.is_in(column, value_set=pa.array(sorted(MISSING_CELL_TOKENS))),
                        pc.match_substring_regex(column, _CELL_RE),
                    )
                    if not pc.all(fits).as_py():
                        continue
                    values = formatted_number_column(_chunked_cells(column))
                    if values is not None:
                        table = table.set_column(index, field.name, pa.array(values))
            if data.date_format is None:
                return table
            from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_time_text import (
                parse_declared_date_column,
            )

            for index, field in enumerate(table.schema):
                if pa.types.is_string(field.type):
                    parsed = parse_declared_date_column(table.column(index), data.date_format)
                    if parsed is not None:
                        table = table.set_column(index, field.name, parsed)
            return table
        if data.format == "parquet":
            pyarrow_parquet = require("pyarrow.parquet", "reading Parquet files")
            return pyarrow_parquet.read_table(data.path, columns=columns)
        if data.format == "json":
            pyarrow_json = require("pyarrow.json", "reading JSON files")
            result = pyarrow_json.read_json(
                data.path,
                parse_options=pyarrow_json.ParseOptions(explicit_schema=None, unexpected_field_behavior="error"),
            )
            return result.select(columns)
        if data.format == "feather":
            pyarrow_ipc = require("pyarrow.ipc", "reading Feather files")
            # Feather V2 is the Arrow IPC file format; ipc.open_file avoids the deprecated pyarrow.feather.read_table.
            with pyarrow_ipc.open_file(data.path) as reader:
                return reader.read_all().select(columns)
        if data.format == "orc":
            pyarrow_orc = require("pyarrow.orc", "reading ORC files")
            return pyarrow_orc.read_table(source=data.path, columns=columns).select(columns)
        raise unsupported_format_error("FileSourcePyArrowTransformer", data.format)

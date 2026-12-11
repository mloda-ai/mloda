"""A ``FileSource`` descriptor materializes via the transformer chain (with pyarrow installed).

* ``PyArrowTable``  -> ``pa.Table`` via the direct ``(FileSource, pa.Table)`` transformer
  (``FileSourcePyArrowTransformer``), honoring the requested columns via include_columns.
* ``PandasDataFrame`` -> ``pandas.DataFrame`` via the 2-hop
  ``FileSource -> pa.Table -> pandas`` chain (FileSource is a descriptor, so multi-hop
  is allowed for it; a plain dict is NOT rerouted, see test_native_dict_ingestion.py).
* ``PythonDictFramework`` -> ``dict`` via the direct stdlib ``(FileSource, dict)`` transformer.
* ``FileSourcePyArrowTransformer`` reads csv, parquet, json, feather and orc, rejects other
  formats with ``ValueError`` naming the fixes, and the
  reverse direction (pa.Table -> FileSource) with ``NotImplementedError``.
"""

from __future__ import annotations

import csv
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
from pyarrow import csv as pyarrow_csv

from mloda.core.abstract_plugins.components.input_data.file_source import FileSource
from mloda.user import ParallelizationMode
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
    FileSourcePyArrowTransformer,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_file_source_transformer import (
    FileSourceDictTransformer,
)
from tests.mixins.reader_feature_groups.format_file_writers import (
    write_feather,
    write_json,
    write_orc,
    write_parquet,
)


@pytest.fixture()
def csv_path() -> Iterator[str]:
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["A", "B", "C"])
        writer.writerow(["1", "3", "x"])
        writer.writerow(["2", "4", "y"])
    yield path
    os.remove(path)


def _file_source(csv_path: str) -> FileSource:
    return FileSource(path=csv_path, format="csv", columns=("A", "B"))


class TestFileSourceMaterializesPerFramework:
    def test_file_source_materializes_to_pyarrow_table(self, csv_path: str) -> None:
        fw = PyArrowTable(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        result = fw.transform(_file_source(csv_path), ["A", "B"])
        assert isinstance(result, pa.Table)
        assert set(result.column_names) == {"A", "B"}

    def test_file_source_materializes_to_pandas_dataframe(self, csv_path: str) -> None:
        """FileSource is a descriptor, so the 2-hop FileSource -> pa.Table -> pandas chain applies."""
        fw = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        result = fw.transform(_file_source(csv_path), ["A", "B"])
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {"A", "B"}

    def test_file_source_materializes_to_python_dict(self, csv_path: str) -> None:
        fw = PythonDictFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        result = fw.transform(_file_source(csv_path), ["A", "B"])
        assert isinstance(result, dict)
        assert set(result.keys()) == {"A", "B"}
        assert result["A"] == [1, 2]
        assert result["B"] == [3, 4]


class TestFileSourcePyArrowTransformerContract:
    def test_only_requested_columns_are_included(self, csv_path: str) -> None:
        """The pyarrow materialization selects exactly ``FileSource.columns`` (include_columns)."""
        table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(_file_source(csv_path))
        assert isinstance(table, pa.Table)
        assert set(table.column_names) == {"A", "B"}
        assert table.column("A").to_pylist() == [1, 2]

    def test_unknown_format_raises_valueerror_naming_the_fixes(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            FileSourcePyArrowTransformer.transform_fw_to_other_fw(
                FileSource(path="/nonexistent.xlsx", format="xlsx", columns=("A",))
            )
        message = str(excinfo.value)
        assert "xlsx" in message
        assert "file_format" in message
        assert "Implementation" in message
        assert "load_neutral" in message

    @pytest.mark.parametrize(
        "fmt,writer",
        [("parquet", write_parquet), ("json", write_json), ("feather", write_feather), ("orc", write_orc)],
    )
    def test_non_csv_formats_read_the_requested_columns(self, tmp_path: Path, fmt: str, writer: Any) -> None:
        path = tmp_path / f"data.{fmt}"
        writer(path, {"A": [1, 2], "B": [3, 4], "C": [5, 6]})

        table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(
            FileSource(path=str(path), format=fmt, columns=("C", "A"))
        )

        assert table.column_names == ["C", "A"]
        assert table.to_pydict() == {"C": [5, 6], "A": [1, 2]}

    def test_formatted_number_decision_spans_chunks_when_the_anchor_is_in_a_later_chunk(self, tmp_path: Path) -> None:
        """The only anchor cell sits in a later chunk; the whole column still reads as numbers."""
        path = tmp_path / "data.csv"
        rows = ["5," + "x" * 1000 for _ in range(1200)]
        path.write_text("amount,pad\n" + "\n".join(rows) + '\n"1,234.56",x\n', encoding="utf-8")

        table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(
            FileSource(path=str(path), format="csv", columns=("pad", "amount"))
        )

        assert table.column_names == ["pad", "amount"]
        assert table.column("pad").num_chunks > 1
        assert table.column("amount").to_pylist() == [5.0] * 1200 + [1234.56]

    def test_formatted_number_decision_spans_chunks_when_a_later_cell_does_not_match(self, tmp_path: Path) -> None:
        """A non-matching cell in a later chunk keeps the whole column text with its original strings."""
        path = tmp_path / "data.csv"
        rows = ['"1,234.56",' + "x" * 1000 for _ in range(1200)]
        path.write_text("amount,pad\n" + "\n".join(rows) + "\n12%,x\n", encoding="utf-8")

        table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(
            FileSource(path=str(path), format="csv", columns=("amount", "pad"))
        )

        assert table.column("pad").num_chunks > 1
        assert table.column("amount").to_pylist() == ["1,234.56"] * 1200 + ["12%"]

    def test_formatted_number_rule_does_not_apply_to_parquet(self, tmp_path: Path) -> None:
        """A parquet string column holding ``1,234.56`` stays a string column."""
        path = tmp_path / "data.parquet"
        write_parquet(path, {"A": ["1,234.56", "5"]})

        table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(
            FileSource(path=str(path), format="parquet", columns=("A",))
        )

        assert pa.types.is_string(table.schema.field("A").type)
        assert table.column("A").to_pylist() == ["1,234.56", "5"]

    @pytest.mark.parametrize(
        "break_offset,tail,line_break,row_end",
        [
            pytest.param(-1, "tail", "\n", "\n", id="break_last_byte_before_border_no_comma"),
            pytest.param(0, "tail", "\n", "\n", id="break_first_byte_after_border"),
            pytest.param(-1, "9,tail", "\n", "\n", id="break_last_byte_before_border_comma_in_tail"),
            pytest.param(-1, "tail", "\r\n", "\n", id="crlf_split_cr_last_byte_before_border"),
            pytest.param(-2, "tail", "\r\r\n", "\n", id="cr_crlf_split_before_lf"),
            pytest.param(-1, "tail", "\r", "\n", id="bare_cr_last_byte_before_border"),
            pytest.param(-1, "tail", "\r\n", "\r\n", id="crlf_file_crlf_split_cr_last_byte_before_border"),
        ],
    )
    def test_csv_quoted_line_break_at_block_border_matches_the_dict_reader(
        self, tmp_path: Path, break_offset: int, tail: str, line_break: str, row_end: str
    ) -> None:
        """A quoted line break next to pyarrow's block border reads the same rows and types as the csv-based dict reader."""
        block_size = pyarrow_csv.ReadOptions().block_size
        break_at = block_size + break_offset
        plain_row = f"100000,plain{row_end}"
        head = f"id,text{row_end}" + plain_row * ((break_at - 200) // len(plain_row))
        quote_start = '777777,"'
        padding = "x" * (break_at - len(head) - len(quote_start))
        quoted_row = f'{quote_start}{padding}{line_break}{tail}"{row_end}'
        content = "".join([head, quoted_row, plain_row * 5])
        path = tmp_path / "data.csv"
        path.write_bytes(content.encode("utf-8"))

        data = path.read_bytes()
        assert len(data) > block_size
        assert data.index(f'{line_break}{tail}"'.encode()) == break_at

        file_source = FileSource(path=str(path), format="csv", columns=("id", "text"))
        expected = FileSourceDictTransformer.transform_fw_to_other_fw(file_source)
        table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(file_source)

        assert table.to_pydict() == expected
        assert pa.types.is_integer(table.schema.field("id").type)

    @pytest.mark.parametrize("data", [b"", b"\r", b"a\r", b"a\r\nb", b"\r\r\r\n", b"ab\r\rc\r"])
    def test_carry_trailing_cr_chunk_invariant(self, data: bytes) -> None:
        """Chunks stay within size, rejoin to the input, and never split a CR from the LF after it."""
        import io

        from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
            _CarryTrailingCR,
        )

        wrapper = _CarryTrailingCR(io.BytesIO(data))
        chunks: list[bytes] = []
        for _ in range(len(data) + 5):
            chunk = wrapper.read(2)
            if chunk == b"":
                break
            chunks.append(chunk)

        assert _CarryTrailingCR(io.BytesIO(data)).read() == data
        assert all(len(c) <= 2 for c in chunks)
        assert b"".join(chunks) == data
        assert not any(a.endswith(b"\r") and b.startswith(b"\n") for a, b in zip(chunks, chunks[1:]))

    def test_reverse_direction_raises_not_implemented(self) -> None:
        """pa.Table -> FileSource makes no sense; the reverse direction must raise."""
        with pytest.raises(NotImplementedError):
            FileSourcePyArrowTransformer.transform_other_fw_to_fw(pa.table({"A": [1]}))


class TestPyarrowFileLoader:
    def test_group_without_file_source_still_loads_a_csv(self, csv_path: str) -> None:
        """A plain object without a ``file_source`` classmethod loads with the names of the features."""
        from types import SimpleNamespace

        from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
            pyarrow_file_loader,
        )

        features = SimpleNamespace(get_all_names=lambda: {"A", "B"}, options=None)
        table = pyarrow_file_loader("csv")(object(), SimpleNamespace(access=csv_path), features)

        assert set(table.column_names) == {"A", "B"}
        assert table.column("A").to_pylist() == [1, 2]

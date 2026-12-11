"""The stdlib ``FileSource -> dict`` transformer infers types COLUMN-WISE.

Contract for ``FileSourceDictTransformer.transform_fw_to_other_fw`` (matching the
column semantics pyarrow's CSV reader gives, without pyarrow):

  (a) Empty-cell handling matches pyarrow's default CSV reader (``strings_can_be_null=False``):
      a NUMERIC column with a missing cell is ``[None, 3]`` (typed where present, ``None`` for the
      gap); a STRING column's missing interior cell stays ``""`` (empty string, NOT ``None``);
      an ALL-EMPTY column (every cell empty) is inferred as all-``None``.
  (b) A column whose non-empty cells are all integers -> ``int``; all decimals -> ``float``;
      a column mixing numeric and text cells stays ``str``.
  (c) Numeric-LOOKING text stays ``str``: ``"1_000"`` must NOT parse to ``1000``; leading /
      trailing whitespace must NOT be stripped-and-parsed; the words ``"NaN"`` / ``"Inf"``
      alongside non-numeric text stay ``str`` (no ``float('nan')`` / ``float('inf')``).
  (d) A column whose cells are all in ``{true,false,True,False}`` -> Python ``bool``.
  (e) Blank interior / trailing lines are skipped (no ``IndexError``).
  (f) A ragged, non-empty short row raises a clear ``ValueError`` (naming the file path
      and/or a row number), not a bare ``IndexError``.
  (g) Duplicate header names raise a clear ``ValueError`` (naming the duplicated column)
      when a duplicated column is requested, matching pyarrow's refusal.
  (h) A requested column missing from the header raises a clear ``ValueError`` naming it.
  (i) A UTF-8 BOM at the start of the file is tolerated (``utf-8-sig``).
  (j) parquet, json, feather and orc go through the pyarrow transformer (same dict as the
      pyarrow hop); any other ``FileSource.format`` raises ``ValueError``; the reverse direction
      (dict -> FileSource) raises ``NotImplementedError``.
  (k) Null tokens (pyarrow's default ``ConvertOptions.null_values``) become ``None`` in an
      int / float / bool column, stay literal strings in a STRING column
      (``strings_can_be_null=False``), and make a column of only tokens and/or empty cells all-``None``.
  (l) An all-int column with a value outside signed int64 range degrades entirely to ``float``
      (pyarrow's int64 -> double fallback); int64 min/max stay exact; beyond float64 range is ``inf``.
      Digit counts beyond 4300 are deliberate: CPython caps ``int(str)`` there (leading zeros count).
  (m) pyarrow's int64 parser rejects a leading ``+``, so a column containing ``+5`` is ``float``.
  (n) A text column of comma-grouped, marked or parenthesised numbers (``1,234.56``, ``$5.00``,
      ``(1,234.56)``) reads as numbers when it has an anchor (group comma with a decimal point, two group
      commas, or a decimal point that is no thousands separator); anything outside the grammar stays text.
"""

from __future__ import annotations

import csv
import math
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import mloda_plugins.feature_group.input_data.stock_sources  # noqa: F401
from mloda.core.abstract_plugins.components.input_data.file_source import FileSource
from mloda.user import DataAccessCollection, mloda
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_file_source_transformer import (
    FileSourceDictTransformer,
    wide_csv_field_limit,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (  # noqa: F401
    PythonDictFramework,
)
from tests.mixins.reader_feature_groups.format_file_writers import write_parquet

#: pyarrow's default ``ConvertOptions().null_values`` minus ``""``, pinned literally so a pyarrow
#: default change surfaces as a test failure.
_NULL_TOKENS: tuple[str, ...] = (
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "n/a",
    "nan",
    "null",
)


def _csv_source(path: Path, columns: tuple[str, ...], date_format: str | None) -> FileSource:
    if date_format is None:
        return FileSource(path=str(path), format="csv", columns=columns)
    return FileSource(path=str(path), format="csv", columns=columns, date_format=date_format)


def _materialize(tmp_path: Path, content: str, columns: tuple[str, ...], date_format: str | None = None) -> Any:
    path = tmp_path / "data.csv"
    path.write_text(content, encoding="utf-8", newline="")
    return FileSourceDictTransformer.transform_fw_to_other_fw(_csv_source(path, columns, date_format))


def _types(values: list[Any]) -> list[type[Any]]:
    return [type(v) for v in values]


def _parity(
    tmp_path: Path,
    content: str,
    columns: tuple[str, ...],
    expected: dict[str, list[Any]],
    date_format: str | None = None,
) -> dict[str, Any]:
    """Assert the dict materializer yields ``expected``, then that pyarrow agrees on the SAME file.

    The dict-side assertion runs BEFORE ``importorskip("pyarrow")``, so the stdlib expectations stay
    pinned without pyarrow; only the cross-check is skipped. Element TYPES are compared as well as
    values, because ``==`` is type-blind (``5 == 5.0``, ``True == 1``) and would accept exactly the
    int / float / bool divergence this suite exists to catch.
    """
    dict_result: dict[str, Any] = _materialize(tmp_path, content, columns, date_format)

    assert dict_result == expected
    for name in columns:
        assert _types(dict_result[name]) == _types(expected[name]), f"column {name!r} element types"

    pytest.importorskip("pyarrow")
    from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
        FileSourcePyArrowTransformer,
    )

    source = _csv_source(tmp_path / "data.csv", columns, date_format)
    table = FileSourcePyArrowTransformer.transform_fw_to_other_fw(source)
    for name in columns:
        pyarrow_column: list[Any] = table.column(name).to_pylist()
        assert dict_result[name] == pyarrow_column, f"column {name!r} values"
        assert _types(dict_result[name]) == _types(pyarrow_column), f"column {name!r} element types"

    return dict_result


class TestColumnWiseTypeInference:
    def test_empty_cell_is_none_and_numeric_column_keeps_ints(self, tmp_path: Path) -> None:
        """(a) Empty cell -> None; a numeric column with a gap is ``[None, 3]``, not ``["", 3]``."""
        result = _materialize(tmp_path, "a,b,c\n1,,x\n2,3,y\n", ("a", "b", "c"))

        assert result["a"] == [1, 2]
        assert result["b"] == [None, 3]
        assert result["c"] == ["x", "y"]

    def test_string_column_missing_interior_cell_is_empty_string(self, tmp_path: Path) -> None:
        """(a) A STRING column's missing interior cell stays ``""`` (matches pyarrow), not ``None``."""
        result = _materialize(tmp_path, "a,b\nx,1\n,2\ny,3\n", ("a", "b"))

        assert result["a"] == ["x", "", "y"]
        assert result["b"] == [1, 2, 3]

    def test_all_empty_column_is_all_none(self, tmp_path: Path) -> None:
        """(a) A column whose every cell is empty is inferred as all-``None`` (matches pyarrow)."""
        result = _materialize(tmp_path, "a,b\n1,\n2,\n", ("a", "b"))

        assert result["a"] == [1, 2]
        assert result["b"] == [None, None]

    def test_integer_float_and_mixed_columns(self, tmp_path: Path) -> None:
        """(b) all-int -> int; all-decimal -> float; numeric+text -> str."""
        result = _materialize(
            tmp_path,
            "ints,floats,mixed\n1,1.5,1\n2,2.5,x\n",
            ("ints", "floats", "mixed"),
        )

        assert result["ints"] == [1, 2]
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in result["ints"])

        assert result["floats"] == [1.5, 2.5]
        assert all(isinstance(v, float) for v in result["floats"])

        # A column mixing a number and text stays entirely string.
        assert result["mixed"] == ["1", "x"]
        assert all(isinstance(v, str) for v in result["mixed"])

    def test_numeric_looking_text_stays_string(self, tmp_path: Path) -> None:
        """(c) ``"1_000"`` and whitespace-padded numbers must NOT be parsed as numbers."""
        result = _materialize(tmp_path, "a\n1_000\n2\n", ("a",))
        assert result["a"] == ["1_000", "2"]
        assert all(isinstance(v, str) for v in result["a"])

    def test_whitespace_padded_number_is_not_parsed(self, tmp_path: Path) -> None:
        """(c) Leading/trailing whitespace must not be stripped-then-parsed into a number."""
        result = _materialize(tmp_path, "a\n 1 \n2\n", ("a",))
        assert result["a"] == [" 1 ", "2"]
        assert all(isinstance(v, str) for v in result["a"])

    def test_nan_and_inf_words_stay_string(self, tmp_path: Path) -> None:
        """(c) Text ``NaN`` / ``Inf`` next to non-numeric text stays str (no float coercion)."""
        result = _materialize(tmp_path, "a,b\nNaN,Inf\nfoo,bar\n", ("a", "b"))

        assert result["a"] == ["NaN", "foo"]
        assert result["b"] == ["Inf", "bar"]
        for values in (result["a"], result["b"]):
            for v in values:
                assert isinstance(v, str)
                assert not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))

    def test_boolean_column(self, tmp_path: Path) -> None:
        """(d) A column of ``true``/``false`` (any case) -> Python bools."""
        result = _materialize(tmp_path, "flag\ntrue\nfalse\nTrue\nFalse\n", ("flag",))
        assert result["flag"] == [True, False, True, False]
        assert all(isinstance(v, bool) for v in result["flag"])


class TestBlankAndRaggedRows:
    def test_blank_interior_and_trailing_lines_are_skipped(self, tmp_path: Path) -> None:
        """(e) Fully blank lines are skipped rather than raising IndexError."""
        result = _materialize(tmp_path, "a,b\n1,2\n\n3,4\n", ("a", "b"))
        assert result == {"a": [1, 3], "b": [2, 4]}

    def test_ragged_short_row_raises_valueerror_with_context(self, tmp_path: Path) -> None:
        """(f) A non-empty short row raises a clear ValueError, not a bare IndexError."""
        path = tmp_path / "data.csv"
        path.write_text("a,b,c\n1,2,3\n9,8\n", encoding="utf-8")

        with pytest.raises(ValueError) as excinfo:
            FileSourceDictTransformer.transform_fw_to_other_fw(
                FileSource(path=str(path), format="csv", columns=("a", "b", "c"))
            )
        message = str(excinfo.value)
        # Must name the file path and/or a row number so the error is actionable.
        assert str(path) in message or "row" in message.lower(), message

    def test_ragged_long_row_raises_valueerror_with_context(self, tmp_path: Path) -> None:
        """(f) A row with MORE fields than the header raises a clear ValueError (pyarrow errors too),
        rather than silently dropping the extra field(s)."""
        path = tmp_path / "data.csv"
        path.write_text("a,b\n1,2,3\n", encoding="utf-8")

        with pytest.raises(ValueError) as excinfo:
            FileSourceDictTransformer.transform_fw_to_other_fw(
                FileSource(path=str(path), format="csv", columns=("a", "b"))
            )
        message = str(excinfo.value)
        assert str(path) in message or "row" in message.lower(), message

    def test_duplicate_header_raises_valueerror_naming_column(self, tmp_path: Path) -> None:
        """(g) A duplicated header raises a clear ValueError naming the duplicated column."""
        path = tmp_path / "data.csv"
        path.write_text("A,A,B\n1,2,3\n", encoding="utf-8")

        with pytest.raises(ValueError) as excinfo:
            FileSourceDictTransformer.transform_fw_to_other_fw(
                FileSource(path=str(path), format="csv", columns=("A", "B"))
            )
        message = str(excinfo.value)
        assert "duplicate" in message.lower()
        assert "A" in message

    def test_missing_requested_column_raises_valueerror_naming_column(self, tmp_path: Path) -> None:
        """(h) Requesting a column absent from the header raises a clear ValueError naming it."""
        path = tmp_path / "data.csv"
        path.write_text("a,b\n1,2\n", encoding="utf-8")

        with pytest.raises(ValueError) as excinfo:
            FileSourceDictTransformer.transform_fw_to_other_fw(
                FileSource(path=str(path), format="csv", columns=("a", "zzz"))
            )
        assert "zzz" in str(excinfo.value)


class TestWideCsvFieldLimit:
    @pytest.fixture(autouse=True)
    def _restore_limit(self) -> Iterator[int]:
        previous = csv.field_size_limit()
        yield previous
        csv.field_size_limit(previous)

    def test_nested_entries_widen_once_and_restore_on_last_exit(self) -> None:
        previous = csv.field_size_limit()

        with wide_csv_field_limit():
            assert csv.field_size_limit() >= 2**31 - 1
            with wide_csv_field_limit():
                assert csv.field_size_limit() >= 2**31 - 1
            assert csv.field_size_limit() >= 2**31 - 1

        assert csv.field_size_limit() == previous

    def test_exception_in_nested_entries_restores_and_unwinds_the_counter(self) -> None:
        previous = csv.field_size_limit()

        with pytest.raises(RuntimeError, match="boom"):
            with wide_csv_field_limit():
                with wide_csv_field_limit():
                    raise RuntimeError("boom")

        assert csv.field_size_limit() == previous

        with wide_csv_field_limit():
            assert csv.field_size_limit() >= 2**31 - 1
        assert csv.field_size_limit() == previous

    def test_a_wider_limit_is_kept(self) -> None:
        if sys.maxsize < 2**31:
            pytest.skip("csv field limit cannot exceed 2**31 - 1 on this platform")
        csv.field_size_limit(2**31)

        with wide_csv_field_limit():
            assert csv.field_size_limit() == 2**31

        assert csv.field_size_limit() == 2**31


class TestEncodingAndFormat:
    def test_utf8_bom_is_tolerated(self, tmp_path: Path) -> None:
        """(i) A UTF-8 BOM must not leak into the first header name (utf-8-sig decode)."""
        path = tmp_path / "data.csv"
        content = "a,b\n1,x\n2,y\n"
        path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

        result = FileSourceDictTransformer.transform_fw_to_other_fw(
            FileSource(path=str(path), format="csv", columns=("a", "b"))
        )

        assert result["a"] == [1, 2]
        assert result["b"] == ["x", "y"]

    def test_unknown_format_raises_valueerror_naming_the_fixes(self, tmp_path: Path) -> None:
        """(j) A format neither the stdlib reader nor the pyarrow transformer reads raises ValueError."""
        with pytest.raises(ValueError) as excinfo:
            FileSourceDictTransformer.transform_fw_to_other_fw(
                FileSource(path=str(tmp_path / "data.xlsx"), format="xlsx", columns=("a",))
            )
        message = str(excinfo.value)
        assert "xlsx" in message
        assert "file_format" in message
        assert "Implementation" in message
        assert "load_neutral" in message

    def test_non_csv_formats_match_the_pyarrow_hop(self, tmp_path: Path) -> None:
        """(j) A parquet file equals the pyarrow read converted by the pa.Table -> dict transformer."""
        pytest.importorskip("pyarrow")
        from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
            FileSourcePyArrowTransformer,
        )
        from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_pyarrow_transformer import (
            PythonDictPyArrowTransformer,
        )

        path = tmp_path / "data.parquet"
        write_parquet(path, {"a": [1, 2], "b": ["x", "y"], "c": [5, 6]})
        source = FileSource(path=str(path), format="parquet", columns=("a", "b"))

        expected = PythonDictPyArrowTransformer.transform_other_fw_to_fw(
            FileSourcePyArrowTransformer.transform_fw_to_other_fw(source)
        )

        assert FileSourceDictTransformer.transform_fw_to_other_fw(source) == expected

    def test_reverse_direction_raises_not_implemented(self) -> None:
        """(j) dict -> FileSource makes no sense; the reverse direction must raise."""
        with pytest.raises(NotImplementedError):
            FileSourceDictTransformer.transform_other_fw_to_fw({"a": [1]})


class TestCsvInferenceParityWithPyArrow:
    """PARITY pin (issue #662): both materializers must agree on the SAME CSV file.

    pyarrow's CSV reader is the reference, except formatted numbers (n), which are mloda's own rule
    applied by both readers. Covers null tokens (k), int64 overflow (l) and the leading-``+`` refusal (m).
    """

    def test_quoted_trailing_newline_keeps_int_and_float_columns_string(self, tmp_path: Path) -> None:
        """A quoted cell ending in a newline is not a number, so the column stays string."""
        _parity(
            tmp_path,
            'a,b\n"12\n","1.5\n"\n3,2.5\n',
            ("a", "b"),
            {"a": ["12\n", "3"], "b": ["1.5\n", "2.5"]},
        )

    def test_null_token_in_int_column_becomes_none(self, tmp_path: Path) -> None:
        """(k) ``NA`` in an otherwise-int column is a null: ``[1, 2, None]``, not all-string."""
        _parity(tmp_path, "a\n1\n2\nNA\n", ("a",), {"a": [1, 2, None]})

    def test_every_default_null_token_is_recognized_in_an_int_column(self, tmp_path: Path) -> None:
        """(k) The full pyarrow default ``null_values`` set (minus ``""``) nulls out in an int column."""
        content = "a\n1\n" + "\n".join(_NULL_TOKENS) + "\n2\n"
        _parity(tmp_path, content, ("a",), {"a": [1, *([None] * len(_NULL_TOKENS)), 2]})

    def test_null_token_in_float_column_becomes_none(self, tmp_path: Path) -> None:
        """(k) ``null`` in an otherwise-float column is a null; the column stays float."""
        _parity(tmp_path, "a\n1.5\nnull\n2.5\n", ("a",), {"a": [1.5, None, 2.5]})

    def test_null_token_in_bool_column_becomes_none(self, tmp_path: Path) -> None:
        """(k) ``NA`` between bools is a null; the column stays bool."""
        _parity(tmp_path, "a\ntrue\nNA\nfalse\n", ("a",), {"a": [True, None, False]})

    def test_null_tokens_stay_literal_strings_in_a_string_column(self, tmp_path: Path) -> None:
        """(k) ``strings_can_be_null=False``: in a string column a null token is just text."""
        _parity(tmp_path, "a\nx\nNA\nfoo\n", ("a",), {"a": ["x", "NA", "foo"]})

    def test_all_null_token_column_is_all_none(self, tmp_path: Path) -> None:
        """(k) A column of only null tokens (pyarrow infers the ``null`` type) is all-``None``."""
        _parity(tmp_path, "a\nNA\nnull\nNaN\n", ("a",), {"a": [None, None, None]})

    def test_null_tokens_mixed_with_empty_cells_are_all_none(self, tmp_path: Path) -> None:
        """(k) Null tokens plus empty cells (no other cells) -> all-``None``, not empty strings."""
        _parity(tmp_path, "a,b\nNA,1\n,2\nnull,3\n", ("a", "b"), {"a": [None, None, None], "b": [1, 2, 3]})

    def test_int64_overflow_degrades_whole_column_to_float(self, tmp_path: Path) -> None:
        """(l) One out-of-range value turns the whole column float, the in-range cell with it."""
        _parity(tmp_path, "a\n9223372036854775808\n1\n", ("a",), {"a": [9.223372036854776e18, 1.0]})

    def test_negative_int64_overflow_degrades_whole_column_to_float(self, tmp_path: Path) -> None:
        """(l) Below int64 min degrades the column to float as well."""
        _parity(tmp_path, "a\n-9223372036854775809\n1\n", ("a",), {"a": [-9.223372036854776e18, 1.0]})

    def test_int64_boundary_values_stay_exact_ints(self, tmp_path: Path) -> None:
        """(l) int64 max/min are IN range: they must stay exact ints, never lossy floats."""
        _parity(
            tmp_path,
            "a\n9223372036854775807\n-9223372036854775808\n",
            ("a",),
            {"a": [9223372036854775807, -9223372036854775808]},
        )

    def test_integer_too_large_for_float64_becomes_inf(self, tmp_path: Path) -> None:
        """(l) A 401-digit integer overflows float64: ``inf``, exactly as pyarrow yields."""
        result = _parity(tmp_path, "a\n1" + "0" * 400 + "\n2\n", ("a",), {"a": [math.inf, 2.0]})
        assert math.isinf(result["a"][0])

    def test_negative_integer_too_large_for_float64_becomes_negative_inf(self, tmp_path: Path) -> None:
        """(l) The negative counterpart yields ``-inf``."""
        result = _parity(tmp_path, "a\n-1" + "0" * 400 + "\n2\n", ("a",), {"a": [-math.inf, 2.0]})
        assert math.isinf(result["a"][0])

    def test_integer_beyond_int_max_str_digits_becomes_inf(self, tmp_path: Path) -> None:
        """(l) Past the 4300-digit ``int(str)`` cap, an ``int()``-based inference raises. pyarrow
        yields ``inf``; the dict path must too."""
        result = _parity(tmp_path, "a\n" + "1" * 5000 + "\n2\n", ("a",), {"a": [math.inf, 2.0]})
        assert math.isinf(result["a"][0])

    def test_leading_zeros_beyond_int_max_str_digits_stay_exact_int(self, tmp_path: Path) -> None:
        """(l) Leading zeros count toward the 4300-digit cap, so a value that fits int64 can still
        blow it. Both sides must read an exact ``1``, not raise."""
        _parity(tmp_path, "a\n" + "0" * 5000 + "1\n2\n", ("a",), {"a": [1, 2]})

    def test_leading_zeros_within_int_max_str_digits_stay_exact_int(self, tmp_path: Path) -> None:
        """(l) The short counterpart: fixing the huge zero-padded case must not push ``007`` to float."""
        _parity(tmp_path, "a\n007\n2\n", ("a",), {"a": [7, 2]})

    def test_leading_plus_integer_degrades_column_to_float(self, tmp_path: Path) -> None:
        """(m) ``+5`` is not an int for pyarrow: the column falls back to double, ``6`` with it."""
        _parity(tmp_path, "a\n+5\n6\n", ("a",), {"a": [5.0, 6.0]})

    def test_leading_plus_float_stays_float(self, tmp_path: Path) -> None:
        """(m) A leading ``+`` on a DECIMAL is fine for pyarrow's double parser: still float."""
        _parity(tmp_path, "a\n+5.5\n6.5\n", ("a",), {"a": [5.5, 6.5]})

    def test_grouped_decimal_column_reads_as_float(self, tmp_path: Path) -> None:
        """(n) One ``1,234.56`` cell anchors the column: ``[1234.56, 99.5, 250.0]``."""
        _parity(tmp_path, 'a\n"1,234.56"\n99.5\n250\n', ("a",), {"a": [1234.56, 99.5, 250.0]})

    def test_grouped_integer_column_reads_as_int(self, tmp_path: Path) -> None:
        """(n) Two or more group commas anchor an int column."""
        _parity(
            tmp_path,
            'a\n"1,234,567"\n"2,500"\n7\n"(1,000)"\n-3\n',
            ("a",),
            {"a": [1234567, 2500, 7, -1000, -3]},
        )

    @pytest.mark.parametrize(
        ("cells", "expected"),
        [
            pytest.param(["$99.50", "$250.00"], [99.5, 250.0], id="leading-marker-decimals"),
            pytest.param(["1234.56 USD", "99.50 USD"], [1234.56, 99.5], id="trailing-code-decimals"),
            pytest.param(["(99.50)", "(12.5)"], [-99.5, -12.5], id="parenthesised-decimals"),
            pytest.param(["1,234", "99.50"], [1234.0, 99.5], id="single-group-beside-decimal"),
            pytest.param(["USD 0.1234", "USD 5"], [0.1234, 5.0], id="four-decimals-after-zero"),
            pytest.param(["KWD 0.500", "KWD 12"], [0.5, 12.0], id="leading-zero-three-decimals"),
            pytest.param(["1234.500 USD", "5 USD"], [1234.5, 5.0], id="four-digits-before-point"),
            pytest.param(["$1.2345", "$5"], [1.2345, 5.0], id="four-decimals-after-one-digit"),
            pytest.param(["$1.234", "$5.50"], [1.234, 5.5], id="lookalike-beside-anchor"),
        ],
    )
    def test_decimal_point_anchor_reads_column_as_numbers(
        self, tmp_path: Path, cells: list[str], expected: list[float]
    ) -> None:
        """(n) A decimal point that cannot be a thousands separator anchors the column."""
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": expected})

    @pytest.mark.parametrize(
        "cells",
        [
            pytest.param(["1,234", "2,500"], id="only-single-group-ints"),
            pytest.param(["(500)", "(20)"], id="only-parenthesised-ints"),
            pytest.param(["$1,234", "$2,500"], id="only-marked-single-group-ints"),
            pytest.param(["1.234 €", "5 €"], id="only-thousands-looking-point"),
            pytest.param(["$250", "$500"], id="only-leading-marker-ints"),
            pytest.param(["500 USD", "250 USD"], id="only-trailing-code-ints"),
            pytest.param(["$3.459", "$3.519"], id="only-marked-thousands-looking-points"),
            pytest.param(["$999.999", "$100.000"], id="only-marked-three-digit-lookalikes"),
            pytest.param(["(1.234)", "(5)"], id="only-parenthesised-lookalike"),
            pytest.param(["$(250)", "$(500)"], id="only-marked-parenthesised-ints"),
        ],
    )
    def test_column_without_anchor_stays_text(self, tmp_path: Path, cells: list[str]) -> None:
        """(n) Without an anchor (see the anchor tests above) the column stays text."""
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": cells})

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param("12,34.56", id="short-group-after-two-digits"),
            pytest.param("1,2345", id="long-group"),
            pytest.param("1,234,56", id="short-last-group"),
            pytest.param(",123", id="leading-comma"),
            pytest.param("0,123.45", id="leading-zero-group"),
        ],
    )
    def test_malformed_grouping_keeps_column_text_next_to_an_anchor(self, tmp_path: Path, bad: str) -> None:
        """(n) A malformed grouping cell keeps the whole column text even beside ``1,234.56``."""
        cells = ["1,234.56", bad]
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": cells})

    @pytest.mark.parametrize(
        ("prefix", "suffix"),
        [
            pytest.param("$", "", id="dollar-leading"),
            pytest.param("", "$", id="dollar-trailing"),
            pytest.param("€", "", id="euro-leading"),
            pytest.param("", "€", id="euro-trailing"),
            pytest.param("£", "", id="pound-leading"),
            pytest.param("", "£", id="pound-trailing"),
            pytest.param("¥", "", id="yen-leading"),
            pytest.param("", "¥", id="yen-trailing"),
            pytest.param("USD", "", id="code-leading"),
            pytest.param("USD ", "", id="code-leading-space"),
            pytest.param("", "USD", id="code-trailing"),
            pytest.param("", " USD", id="code-trailing-space"),
            pytest.param("", " DEM", id="withdrawn-code-trailing-space"),
            pytest.param("$ ", "", id="dollar-leading-space"),
        ],
    )
    def test_one_shared_marker_is_removed(self, tmp_path: Path, prefix: str, suffix: str) -> None:
        """(n) A marker shared by every cell on the same side is stripped from the numbers."""
        cells = [f"{prefix}1,234.56{suffix}", f"{prefix}5{suffix}"]
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": [1234.56, 5.0]})

    def test_marker_spacing_may_differ_between_cells(self, tmp_path: Path) -> None:
        """(n) The optional space after a marker may differ between cells."""
        _parity(tmp_path, 'a\n"$1,234.56"\n"$ 5"\n', ("a",), {"a": [1234.56, 5.0]})

    @pytest.mark.parametrize(
        "cells",
        [
            pytest.param(["$1,234.56", "€5.00"], id="different-symbols"),
            pytest.param(["USD 1,234.56", "EUR 5.00"], id="different-codes"),
            pytest.param(["$1,234.56", "5.00"], id="marker-on-some-cells"),
            pytest.param(["$1,234.56", "5.00$"], id="same-marker-different-sides"),
        ],
    )
    def test_inconsistent_markers_keep_column_text(self, tmp_path: Path, cells: list[str]) -> None:
        """(n) Mixed markers, a marker on only some cells, or one marker on both sides stay text."""
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": cells})

    @pytest.mark.parametrize(
        "cells",
        [
            pytest.param(["USB 2.0", "USB 3.1"], id="usb-not-a-currency"),
            pytest.param(["1,234.56 KWH", "5 KWH"], id="kwh-not-a-currency"),
            pytest.param(["INV 1,234,567", "INV 2,000,000"], id="inv-not-a-currency"),
        ],
    )
    def test_letters_that_are_no_currency_code_keep_column_text(self, tmp_path: Path, cells: list[str]) -> None:
        """(n) Three uppercase letters outside ISO 4217 are no marker, so the column stays text."""
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": cells})

    @pytest.mark.parametrize(
        "cell",
        [
            pytest.param("-1,234.56", id="minus"),
            pytest.param("(1,234.56)", id="parentheses"),
            pytest.param("($1,234.56)", id="parentheses-marker-inside"),
            pytest.param("-$1,234.56", id="minus-before-marker"),
            pytest.param("$-1,234.56", id="minus-after-marker"),
            pytest.param("-1,234.56 USD", id="minus-trailing-code"),
            pytest.param("USD -1,234.56", id="minus-leading-code"),
            pytest.param("(1,234.56 USD)", id="parentheses-trailing-code"),
            pytest.param("$(1,234.56)", id="number-parentheses-leading-symbol"),
            pytest.param("USD (1,234.56)", id="number-parentheses-leading-code"),
            pytest.param("(1,234.56) USD", id="number-parentheses-trailing-code"),
        ],
    )
    def test_negative_forms_give_a_negative_number(self, tmp_path: Path, cell: str) -> None:
        """(n) Every accepted negative spelling reads as ``-1234.56``."""
        _parity(tmp_path, f'a\n"{cell}"\n', ("a",), {"a": [-1234.56]})

    @pytest.mark.parametrize(
        ("anchor", "bad"),
        [
            pytest.param("1,234.56", "(-1,234.56)", id="parentheses-and-minus"),
            pytest.param("$1,234.56", "-$-5", id="two-minus-signs"),
            pytest.param("1,234.56", "+1,234.56", id="leading-plus"),
            pytest.param("1,234.56", "1,234.56e3", id="exponent"),
            pytest.param("1,234.56", " 1,234.56 ", id="padded"),
            pytest.param("1,234.56", "12%", id="percent"),
            pytest.param("1,234.56", "1.234,56", id="european-format"),
            pytest.param("1,234.56", "1,234.56usd", id="lowercase-code"),
            pytest.param("$1,234.56", "$5 USD", id="two-markers"),
            pytest.param("1,234.56", ".5", id="bare-fraction"),
            pytest.param("1,234.56", "1e3", id="plain-exponent"),
            pytest.param("1,234.56", "(1,234.56", id="unclosed-parenthesis"),
            pytest.param("1,234.56", "1,234.56)", id="unopened-parenthesis"),
            pytest.param("$1,234.56", "$(1,234.56", id="unclosed-number-parenthesis"),
            pytest.param("$1,234.56", "$1,234.56)", id="unopened-number-parenthesis"),
            pytest.param("$1,234.56", "-$(1,234.56)", id="minus-and-number-parentheses"),
            pytest.param("$1,234.56", "($(1,234.56))", id="whole-and-number-parentheses"),
            pytest.param("$1,234.56", "$-(1,234.56)", id="marker-minus-number-parentheses"),
            pytest.param("1,234.56", "((1,234.56))", id="doubled-parentheses"),
            pytest.param("1,234.56", "-(1,234.56)", id="minus-before-parentheses"),
            pytest.param("1,234.56 USD", "(-1,234.56) USD", id="minus-inside-number-parentheses"),
        ],
    )
    def test_cell_outside_the_grammar_keeps_column_text(self, tmp_path: Path, anchor: str, bad: str) -> None:
        """(n) One cell outside the grammar keeps the column text even beside an anchor cell."""
        cells = [anchor, bad]
        content = "a\n" + "".join(f'"{cell}"\n' for cell in cells)
        _parity(tmp_path, content, ("a",), {"a": cells})

    def test_empty_cells_and_null_tokens_are_none_in_a_marked_column(self, tmp_path: Path) -> None:
        """(n) Missing cells are skipped by the check and read as ``None``."""
        _parity(
            tmp_path,
            'a,b\n"$1,234.56",1\n,2\nNA,3\n$5.00,4\n',
            ("a", "b"),
            {"a": [1234.56, None, None, 5.0], "b": [1, 2, 3, 4]},
        )

    def test_grouped_integer_beyond_int64_degrades_column_to_float(self, tmp_path: Path) -> None:
        """(n) A grouped integer outside int64 turns the whole column float, as plain ints do."""
        _parity(
            tmp_path,
            'a\n"9,223,372,036,854,775,808"\n1\n',
            ("a",),
            {"a": [9.223372036854776e18, 1.0]},
        )

    @pytest.mark.parametrize(
        ("date_format", "content"),
        [
            ("%m/%d/%Y", "d,n\n11/15/2025,1\n,2\nNA,3\n10/03/2026,4\n"),
            ("%d.%m.%Y", 'd,n\n15.11.2025,1\n"",2\nnull,3\n03.10.2026,4\n'),
        ],
        ids=["us_slash", "dotted"],
    )
    def test_date_format_types_a_date_column(self, tmp_path: Path, date_format: str, content: str) -> None:
        """An empty cell and a null token are ``None``; the rest are ``datetime.date``."""
        _parity(
            tmp_path,
            content,
            ("d", "n"),
            {"d": [date(2025, 11, 15), None, None, date(2026, 10, 3)], "n": [1, 2, 3, 4]},
            date_format=date_format,
        )

    def test_every_default_null_token_in_a_date_format_column(self, tmp_path: Path) -> None:
        """Every pyarrow default null token is ``None`` next to valid dates; both readers agree."""
        pa_csv = pytest.importorskip("pyarrow.csv")
        tokens = [t for t in pa_csv.ConvertOptions().null_values if t != ""]
        assert set(tokens) == set(_NULL_TOKENS)
        content = "d\n11/15/2025\n" + "\n".join(tokens) + "\n10/03/2026\n"
        _parity(
            tmp_path,
            content,
            ("d",),
            {"d": [date(2025, 11, 15), *([None] * len(tokens)), date(2026, 10, 3)]},
            date_format="%m/%d/%Y",
        )

    def test_only_null_tokens_with_a_date_format_is_all_none(self, tmp_path: Path) -> None:
        """A column of only null tokens stays all-``None`` when ``date_format`` is set."""
        _parity(
            tmp_path,
            "d\nNA\nnull\nNaN\n",
            ("d",),
            {"d": [None, None, None]},
            date_format="%m/%d/%Y",
        )

    def test_column_not_matching_the_declared_format_stays_text(self, tmp_path: Path) -> None:
        _parity(
            tmp_path,
            "d\n15.11.2025\n03.10.2026\n",
            ("d",),
            {"d": ["15.11.2025", "03.10.2026"]},
            date_format="%m/%d/%Y",
        )

    def test_one_bad_cell_keeps_the_whole_column_text(self, tmp_path: Path) -> None:
        _parity(
            tmp_path,
            "d\n11/15/2025\n13/45/2026\n",
            ("d",),
            {"d": ["11/15/2025", "13/45/2026"]},
            date_format="%m/%d/%Y",
        )

    def test_slash_dates_stay_text_without_the_option(self, tmp_path: Path) -> None:
        _parity(tmp_path, "d\n10/03/2026\n11/15/2025\n", ("d",), {"d": ["10/03/2026", "11/15/2025"]})

    def test_non_padded_cells_are_accepted_by_both_readers(self, tmp_path: Path) -> None:
        _parity(
            tmp_path,
            "d\n1/5/2026\n10/03/2026\n",
            ("d",),
            {"d": [date(2026, 1, 5), date(2026, 10, 3)]},
            date_format="%m/%d/%Y",
        )

    @pytest.mark.parametrize(
        ("date_format", "cell"),
        [
            ("%m/%d/%Y", "02/30/2026"),
            ("%m/%d/%Y", "1/5/26"),
            ("%m/%d/%Y", '" 1/5/2026"'),
            ("%d.%m.%Y", "31.02.2026"),
        ],
        ids=["feb30", "two_digit_year", "leading_space", "dotted_feb31"],
    )
    def test_cell_outside_the_declared_format_keeps_the_column_text(
        self, tmp_path: Path, date_format: str, cell: str
    ) -> None:
        valid = "11/15/2025" if date_format == "%m/%d/%Y" else "15.11.2025"
        expected_cell = cell.strip('"')
        _parity(
            tmp_path,
            f"d\n{valid}\n{cell}\n",
            ("d",),
            {"d": [valid, expected_cell]},
            date_format=date_format,
        )

    def test_compact_numeric_dates_stay_int_with_a_compact_format(self, tmp_path: Path) -> None:
        _parity(
            tmp_path,
            "d\n20260115\n20261003\n",
            ("d",),
            {"d": [20260115, 20261003]},
            date_format="%Y%m%d",
        )

    def test_column_mixing_iso_and_declared_shapes_stays_text(self, tmp_path: Path) -> None:
        _parity(
            tmp_path,
            "d\n2026-01-15\n10/03/2026\n",
            ("d",),
            {"d": ["2026-01-15", "10/03/2026"]},
            date_format="%m/%d/%Y",
        )

    def test_iso_dates_are_typed_as_date_without_the_option(self, tmp_path: Path) -> None:
        _parity(
            tmp_path,
            'd\n2026-01-15\n""\nNA\n2026-10-03\n',
            ("d",),
            {"d": [date(2026, 1, 15), None, None, date(2026, 10, 3)]},
        )

    def test_invalid_iso_date_keeps_the_column_text(self, tmp_path: Path) -> None:
        _parity(tmp_path, "d\n2026-02-30\n2026-01-15\n", ("d",), {"d": ["2026-02-30", "2026-01-15"]})


class TestEndToEndPythonDictCsv:
    """run_all on a CSV into PythonDict yields None/typed/bool values (mirrors CSV e2e tests)."""

    def test_run_all_reads_typed_none_and_bool(self, tmp_path: Path) -> None:
        path = tmp_path / "data.csv"
        # a: int column, b: numeric column with a missing cell, c: boolean column.
        path.write_text("a,b,c\n1,,true\n2,3,false\n", encoding="utf-8")

        result = mloda.run_all(
            ["a", "b", "c"],
            compute_frameworks=[PythonDictFramework],
            data_access_collection=DataAccessCollection(files={str(path)}),
        )

        payload = result[0]
        assert isinstance(payload, dict)
        assert payload["a"] == [1, 2]
        assert payload["b"] == [None, 3]
        assert payload["c"] == [True, False]

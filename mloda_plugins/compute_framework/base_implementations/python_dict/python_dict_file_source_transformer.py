import csv
import re
from collections.abc import Iterable
from typing import Any

from mloda.core.abstract_plugins.components.contract.time_value import try_parse_time_text
from mloda.provider import BaseTransformer

#: No leading ``+``: pyarrow's int64 parser refuses it, so such a column takes the float branch.
_INT_RE = re.compile(r"^-?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_BOOL_MAP: dict[str, bool] = {
    "true": True,
    "false": False,
    "True": True,
    "False": False,
    "TRUE": True,
    "FALSE": False,
}
#: pyarrow's default ``ConvertOptions.null_values`` minus ``""`` (empty cells are already ``None``).
_NULL_TOKENS: frozenset[str] = frozenset(
    {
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
    }
)
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_ISO_DATE_FORMAT = "%Y-%m-%d"
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
#: An ``_INT_RE`` cell this short always fits int64, so ``int()`` needs no guard.
_INT_FAST_LEN = 18


def _as_int64(text: str) -> int | None:
    """Value of an ``_INT_RE`` cell if it fits signed int64, else ``None``.

    ``int(str)`` is capped at ``sys.get_int_max_str_digits()`` (4300) and leading zeros count, so
    strip sign and zeros first: over 19 significant digits cannot fit int64 and never reaches ``int()``.
    """
    negative = text[0] == "-"
    digits = (text[1:] if negative else text).lstrip("0")
    if len(digits) > 19:
        return None
    value = int(digits or "0")
    if negative:
        value = -value
    return value if _INT64_MIN <= value <= _INT64_MAX else None


def _parse_dates(cells: list[str | None], typed: list[str], date_format: str | None) -> list[Any] | None:
    """The cells as dates when every typed cell reads in the declared format or as a strict ISO date."""
    for fmt in (date_format, _ISO_DATE_FORMAT):
        if fmt is None or (fmt == _ISO_DATE_FORMAT and not all(_ISO_DATE_RE.fullmatch(c) for c in typed)):
            continue
        parsed = {c: try_parse_time_text(c, fmt) for c in set(typed)}
        if None not in parsed.values():
            return [None if c is None or c in _NULL_TOKENS else parsed[c] for c in cells]
    return None


def _infer_column(cells: list[str | None], date_format: str | None = None) -> list[Any]:
    """Infer a single column's type once (column-wise) and cast its cells, as pyarrow's CSV reader does.

    The type is decided from the cells that are neither empty nor a null token. Empty cells and null
    tokens become ``None`` in an int/float/bool column; in a string column an empty cell stays ``""``
    and a null token stays literal text (``strings_can_be_null=False``). A column of only empty cells
    and/or null tokens is all-``None``. An int column with a value outside int64 range degrades
    entirely to float (``inf`` beyond float64 range). A text column of formatted numbers is typed by
    ``formatted_number_column``.
    """
    typed = [c for c in cells if c is not None and c not in _NULL_TOKENS]

    if not typed:
        return [None] * len(cells)

    if all(_INT_RE.fullmatch(c) for c in typed):
        # Break on the first out-of-range value: the column degrades to float below.
        parsed: list[Any] = []
        for c in cells:
            if c is None or c in _NULL_TOKENS:
                parsed.append(None)
            elif len(c) <= _INT_FAST_LEN:
                parsed.append(int(c))
            else:
                value = _as_int64(c)
                if value is None:
                    break
                parsed.append(value)
        else:
            return parsed
        # From the source string: float(int(...)) would raise on huge values.
        return [None if c is None or c in _NULL_TOKENS else float(c) for c in cells]

    if all(_FLOAT_RE.fullmatch(c) for c in typed):
        return [None if c is None or c in _NULL_TOKENS else float(c) for c in cells]

    if all(c in _BOOL_MAP for c in typed):
        return [None if c is None or c in _NULL_TOKENS else _BOOL_MAP[c] for c in cells]

    formatted = formatted_number_column(cells)
    if formatted is not None:
        return formatted

    dates = _parse_dates(cells, typed, date_format)
    if dates is not None:
        return dates

    return ["" if c is None else c for c in cells]


_MARK = r"\$|€|£|¥|[A-Z]{3}"
_FORMATTED_RE = re.compile(
    rf"(?P<paren>\()?(?P<neg1>-)?(?:(?P<lead>{_MARK}) ?)?(?P<neg2>-)?"
    r"(?P<num>(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)"
    rf"(?: ?(?P<trail>{_MARK}))?(?(paren)\))"
)


def formatted_number_column(cells: Iterable[str | None]) -> list[Any] | None:
    """Type a column of grouped, marked or parenthesised numbers, or ``None`` if it is not one."""
    normalised: list[str | None] = []
    marker: tuple[str, str] | None = None
    anchored = seen = False
    for cell in cells:
        if cell is None or cell == "" or cell in _NULL_TOKENS:
            normalised.append(None)
            continue
        match = _FORMATTED_RE.fullmatch(cell)
        if match is None:
            return None
        lead, trail = match["lead"], match["trail"]
        negatives = sum(match[name] is not None for name in ("paren", "neg1", "neg2"))
        if (lead and trail) or negatives > 1:
            return None
        cell_marker = ("lead", lead) if lead else ("trail", trail) if trail else None
        if seen and marker != cell_marker:
            return None
        marker, seen = cell_marker, True
        number = match["num"]
        commas = number.count(",")
        anchored = anchored or commas >= 2 or (commas == 1 and "." in number)
        normalised.append(("-" if negatives else "") + number.replace(",", ""))
    if not anchored:
        return None
    # Normalised cells are plain int or float text, so _infer_column types them in its int or float branch.
    return _infer_column(normalised)


class FileSourceDictTransformer(BaseTransformer):
    """Materialize a ``FileSource`` into ``dict[str, list[Any]]``; csv needs no pyarrow, other formats use it."""

    @classmethod
    def framework(cls) -> Any:
        from mloda.core.abstract_plugins.components.input_data.file_source import FileSource

        return FileSource

    @classmethod
    def other_framework(cls) -> Any:
        return dict

    @classmethod
    def import_fw(cls) -> None:
        import mloda.core.abstract_plugins.components.input_data.file_source  # noqa: F401

    @classmethod
    def import_other_fw(cls) -> None:
        pass

    @classmethod
    def transform_fw_to_other_fw(cls, data: Any) -> Any:
        if data.format != "csv":
            from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_file_source_transformer import (
                SUPPORTED_FORMATS,
                FileSourcePyArrowTransformer,
                unsupported_format_error,
            )

            if data.format not in SUPPORTED_FORMATS:
                raise unsupported_format_error("FileSourceDictTransformer", data.format)
            return FileSourcePyArrowTransformer.transform_fw_to_other_fw(data).to_pydict()

        with open(data.path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, [])

            index: dict[str, int] = {}
            for name in data.columns:
                occurrences = header.count(name)
                if occurrences > 1:
                    raise ValueError(
                        f"Duplicate column {name!r} in CSV header of {data.path}; cannot resolve which one to read."
                    )
                if occurrences == 0:
                    raise ValueError(f"Column {name!r} not found in CSV header of {data.path}")
                index[name] = header.index(name)

            raw: dict[str, list[str | None]] = {name: [] for name in data.columns}
            for row_number, row in enumerate(reader, start=1):
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(
                        f"Ragged row {row_number} in {data.path}: expected {len(header)} columns, got {len(row)}."
                    )
                for name in data.columns:
                    cell = row[index[name]]
                    raw[name].append(None if cell == "" else cell)

        return {name: _infer_column(cells, data.date_format) for name, cells in raw.items()}

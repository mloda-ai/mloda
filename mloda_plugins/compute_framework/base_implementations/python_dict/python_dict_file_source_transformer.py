import contextlib
import csv
import re
import threading
from collections.abc import Iterable, Iterator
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
MISSING_CELL_TOKENS: frozenset[str] = _NULL_TOKENS | {""}
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_ISO_DATE_FORMAT = "%Y-%m-%d"
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
#: An ``_INT_RE`` cell this short always fits int64, so ``int()`` needs no guard.
_INT_FAST_LEN = 18


# Fits a C long on every platform.
_WIDE_FIELD_LIMIT = 2**31 - 1
_field_limit_lock = threading.Lock()
_field_limit_active = 0
_field_limit_previous = 0


@contextlib.contextmanager
def wide_csv_field_limit() -> Iterator[None]:
    """Raise csv's process-wide field limit; refcounted, the last exit restores the limit saved at the first entry."""
    global _field_limit_active, _field_limit_previous
    with _field_limit_lock:
        if _field_limit_active == 0:
            _field_limit_previous = csv.field_size_limit(max(csv.field_size_limit(), _WIDE_FIELD_LIMIT))
        _field_limit_active += 1
    try:
        yield
    finally:
        with _field_limit_lock:
            _field_limit_active -= 1
            if _field_limit_active == 0:
                csv.field_size_limit(_field_limit_previous)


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


# ISO 4217 List One (2026-09-17) and List Three (2026-01-01).
_ISO_4217_CODES: frozenset[str] = frozenset(
    (
        "ADP AED AFA AFN ALK ALL AMD ANG AOA AOK AON AOR ARA ARP ARS ARY ATS AUD AWG AYM AZM AZN BAD BAM BBD BDT BEC "
        "BEF BEL BGJ BGK BGL BGN BHD BIF BMD BND BOB BOP BOV BRB BRC BRE BRL BRN BRR BSD BTN BUK BWP BYB BYN BYR BZD "
        "CAD CDF CHC CHE CHF CHW CLF CLP CNY COP COU CRC CSD CSJ CSK CUC CUP CVE CYP CZK DDM DEM DJF DKK DOP DZD ECS "
        "ECV EEK EGP ERN ESA ESB ESP ETB EUR FIM FJD FKP FRF GBP GEK GEL GHC GHP GHS GIP GMD GNE GNF GNS GQE GRD GTQ "
        "GWE GWP GYD HKD HNL HRD HRK HTG HUF IDR IEP ILP ILR ILS INR IQD IRR ISJ ISK ITL JMD JOD JPY KES KGS KHR KMF "
        "KPW KRW KWD KYD KZT LAJ LAK LBP LKR LRD LSL LSM LTL LTT LUC LUF LUL LVL LVR LYD MAD MDL MGA MGF MKD MLF MMK "
        "MNT MOP MRO MRU MTL MTP MUR MVQ MVR MWK MXN MXP MXV MYR MZE MZM MZN NAD NGN NIC NIO NLG NOK NPR NZD OMR PAB "
        "PEH PEI PEN PES PGK PHP PKR PLN PLZ PTE PYG QAR RHD ROK ROL RON RSD RUB RUR RWF SAR SBD SCR SDD SDG SDP SEK "
        "SGD SHP SIT SKK SLE SLL SOS SRD SRG SSP STD STN SUR SVC SYP SZL THB TJR TJS TMM TMT TND TOP TPE TRL TRY TTD "
        "TWD TZS UAH UAK UGS UGW UGX USD USN USS UYI UYN UYP UYU UYW UZS VEB VED VEF VES VNC VND VUV WST XAD XAF XAG "
        "XAU XBA XBB XBC XBD XCD XCG XDR XEU XFO XFU XOF XPD XPF XPT XRE XSU XTS XUA XXX YDD YER YUD YUM YUN ZAL ZAR "
        "ZMK ZMW ZRN ZRZ ZWC ZWD ZWG ZWL ZWN ZWR"
    ).split()
)
_MARK = r"\$|€|£|¥|[A-Z]{3}"
_FORMATTED_RE = re.compile(
    rf"(?P<paren>\()?(?P<neg1>-)?(?:(?P<lead>{_MARK}) ?)?(?P<neg2>-)?(?P<nparen>\()?"
    r"(?P<num>(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(?(nparen)\))"
    rf"(?: ?(?P<trail>{_MARK}))?(?(paren)\))"
)
_THOUSANDS_LOOKALIKE_RE = re.compile(r"[1-9][0-9]{0,2}\.[0-9]{3}")


def formatted_number_column(cells: Iterable[str | None]) -> list[Any] | None:
    """Type a column of grouped, marked or parenthesised numbers, or ``None`` if it is not one."""
    normalised: list[str | None] = []
    marker: tuple[str, str] | None = None
    anchored = seen = False
    for cell in cells:
        if cell is None or cell in MISSING_CELL_TOKENS:
            normalised.append(None)
            continue
        match = _FORMATTED_RE.fullmatch(cell)
        if match is None:
            return None
        lead, trail = match["lead"], match["trail"]
        negatives = sum(match[name] is not None for name in ("paren", "neg1", "neg2", "nparen"))
        if (lead and trail) or negatives > 1:
            return None
        mark = lead or trail
        if mark and mark.isalpha() and mark not in _ISO_4217_CODES:
            return None
        cell_marker = ("lead", lead) if lead else ("trail", trail) if trail else None
        if seen and marker != cell_marker:
            return None
        marker, seen = cell_marker, True
        number = match["num"]
        commas = number.count(",")
        anchored = (
            anchored
            or commas >= 2
            or ("." in number and (commas == 1 or _THOUSANDS_LOOKALIKE_RE.fullmatch(number) is None))
        )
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

        with wide_csv_field_limit(), open(data.path, newline="", encoding="utf-8-sig") as f:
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

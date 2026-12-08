"""Core time-value primitives: kinds, normal forms, coordinates, the strict ISO profile, zones, localize, elapsed."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.contract import comparison_contract, time_value
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind
from mloda.core.abstract_plugins.components.contract.time_rule import TimeRule
from mloda.core.abstract_plugins.components.contract.time_value import (
    EPOCH_DATE,
    EPOCH_UTC,
    EPOCH_WALL,
    ISO_TIME_PATTERN,
    MICROS_PER_SECOND,
    TimeKind,
    TimeUnit,
    TimeValueError,
    bound_semantics,
    check_time_column,
    date_from_epoch_days,
    duration_from_micros,
    duration_micros,
    elapsed,
    epoch_days,
    format_iso,
    instant_from_micros,
    instant_micros,
    is_numpy_day,
    localize,
    normalize_time_value,
    parse_iso,
    parse_iso_or_none,
    time_kind,
    wall_from_micros,
    wall_micros,
    zone_info,
    zone_name,
)
from tests.helpers.time_zones import MyZone, NoOffsetZone
from tests.test_core.test_optional_pyarrow._pyarrow_blocker import run_blocked

BERLIN = ZoneInfo("Europe/Berlin")
PLUS2 = timezone(timedelta(hours=2))


def _np() -> Any:
    return pytest.importorskip("numpy")


def _pd() -> Any:
    return pytest.importorskip("pandas")


# ---------------------------------------------------------------- parse_iso

_ACCEPTS: list[tuple[str, date | datetime]] = [
    ("2025-06-01", date(2025, 6, 1)),
    ("2025-06-01T09:30", datetime(2025, 6, 1, 9, 30)),
    ("2025-06-01T09:30:15", datetime(2025, 6, 1, 9, 30, 15)),
    ("2025-06-01 09:30:15", datetime(2025, 6, 1, 9, 30, 15)),
    ("2025-06-01 09:30", datetime(2025, 6, 1, 9, 30)),
    ("2025-06-01T09:30:15.5", datetime(2025, 6, 1, 9, 30, 15, 500000)),
    ("2025-06-01T09:30:15.12", datetime(2025, 6, 1, 9, 30, 15, 120000)),
    ("2025-06-01T09:30:15.123", datetime(2025, 6, 1, 9, 30, 15, 123000)),
    ("2025-06-01T09:30:15.1234", datetime(2025, 6, 1, 9, 30, 15, 123400)),
    ("2025-06-01T09:30:15.12345", datetime(2025, 6, 1, 9, 30, 15, 123450)),
    ("2025-06-01T09:30:15.123456", datetime(2025, 6, 1, 9, 30, 15, 123456)),
    ("2025-06-01T09:30:15.1234560", datetime(2025, 6, 1, 9, 30, 15, 123456)),
    ("2025-06-01T09:30:15.12345600", datetime(2025, 6, 1, 9, 30, 15, 123456)),
    ("2025-06-01T09:30:15.123456000", datetime(2025, 6, 1, 9, 30, 15, 123456)),
    ("2025-06-01T09:30:15Z", datetime(2025, 6, 1, 9, 30, 15, tzinfo=UTC)),
    ("2025-06-01T09:30Z", datetime(2025, 6, 1, 9, 30, tzinfo=UTC)),
    ("2025-06-01T09:30:15+00:00", datetime(2025, 6, 1, 9, 30, 15, tzinfo=UTC)),
    ("2025-06-01T09:30:15+02:00", datetime(2025, 6, 1, 9, 30, 15, tzinfo=PLUS2)),
    ("2025-06-01 09:30:15.25+02:00", datetime(2025, 6, 1, 9, 30, 15, 250000, tzinfo=PLUS2)),
    ("2025-06-01T09:30-05:30", datetime(2025, 6, 1, 9, 30, tzinfo=timezone(-timedelta(hours=5, minutes=30)))),
    ("0001-01-01", date(1, 1, 1)),
    ("9999-12-31T23:59:59.999999", datetime(9999, 12, 31, 23, 59, 59, 999999)),
    ("2024-02-29", date(2024, 2, 29)),
]

_SHAPE_REJECTS: list[object] = [
    "",
    "20250601",
    "20250601T090000+0000",
    "2025-W23-1",
    "2025-152",
    "2025-06",
    "2025-6-1",
    "2025-06-01T9:30",
    "2025-06-01_09:30",
    "2025-06-01t09:30",
    "2025-06-01T09:30z",
    "2025-06-01T09:30:15,5",
    "2025-06-01T09:30:15.",
    "2025-06-01T09:30:15.1234567890",
    "2024-01-01T08",
    "2025-06-01T0930",
    "2025-06-01T09:30+0200",
    "2025-06-01T09:30+02",
    "2025-06-01T09:30+02:00:00",
    "2025-06-01T09:30 +02:00",
    " 2025-06-01",
    "2025-06-01 ",
    "2025-06-01T",
    "2025-06-01T09:30:15+",
    "２０２５-06-01",
    "2025-06-01T٠٩:30",
]

_RANGE_REJECTS: list[object] = [
    "2025-06-01\n",
    "2025-06-01T09:30:15\n",
    "2025-06-01T09:30:15Z\n",
    "0000-01-01",
    "2025-00-10",
    "2025-13-01",
    "2025-06-00",
    "2025-06-31",
    "2025-02-29",
    "2025-02-30",
    "2025-06-01T24:00",
    "2025-06-01T25:00",
    "2025-06-01T09:60",
    "2025-06-01T23:59:60",
    "2025-06-01T09:30+24:00",
    "2025-06-01T09:30+02:60",
    "2025-06-01T09:30:15.1234567",
    "2025-06-01T09:30:15.000000001",
    "2025-06-01T09:30:15.123456789",
]

_NON_STR_REJECTS: list[object] = [20250601, 1.5, None, b"2025-06-01", date(2025, 6, 1), datetime(2025, 6, 1)]

_REJECTS: list[object] = [*_SHAPE_REJECTS, *_RANGE_REJECTS, *_NON_STR_REJECTS]


@pytest.mark.parametrize(("text", "expected"), _ACCEPTS)
def test_parse_iso_accepts(text: str, expected: date | datetime) -> None:
    result = parse_iso(text)

    assert type(result) is type(expected)
    assert result == expected
    if isinstance(expected, datetime) and isinstance(result, datetime):
        assert result.utcoffset() == expected.utcoffset()
        assert (result.tzinfo is None) == (expected.tzinfo is None)


def test_parse_iso_z_and_zero_offset_are_utc() -> None:
    assert parse_iso("2025-06-01T09:30:15Z") == datetime(2025, 6, 1, 9, 30, 15, tzinfo=UTC)
    assert parse_iso("2025-06-01T09:30:15Z").tzinfo == UTC  # type: ignore[attr-defined]
    assert parse_iso("2025-06-01T09:30:15+00:00").tzinfo == UTC  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", _REJECTS, ids=repr)
def test_parse_iso_rejects(text: object) -> None:
    with pytest.raises(TimeValueError):
        parse_iso(text)  # type: ignore[arg-type]


@pytest.mark.parametrize("text", _REJECTS, ids=repr)
def test_parse_iso_or_none_returns_none_for_rejects(text: object) -> None:
    assert parse_iso_or_none(text) is None  # type: ignore[arg-type]


@pytest.mark.parametrize(("text", "expected"), _ACCEPTS)
def test_parse_iso_or_none_matches_parse_iso(text: str, expected: date | datetime) -> None:
    assert parse_iso_or_none(text) == parse_iso(text) == expected


@pytest.mark.parametrize(("text", "expected"), _ACCEPTS)
def test_iso_time_pattern_accepts(text: str, expected: date | datetime) -> None:
    assert re.search(ISO_TIME_PATTERN, text) is not None


@pytest.mark.parametrize("text", _SHAPE_REJECTS, ids=repr)
def test_iso_time_pattern_rejects_shapes(text: str) -> None:
    assert re.search(ISO_TIME_PATTERN, text) is None


def test_iso_time_pattern_is_ascii_portable() -> None:
    assert "\\d" not in ISO_TIME_PATTERN


# ---------------------------------------------------------------- parse_time_text / parse_time_column

_DECLARED_DATES = [
    ("03/10/2026", "%m/%d/%Y", date(2026, 3, 10)),
    ("10.03.2026", "%d.%m.%Y", date(2026, 3, 10)),
    ("1/5/2026", "%m/%d/%Y", date(2026, 1, 5)),
    ("2026-03-10", "%Y-%m-%d", date(2026, 3, 10)),
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2025-06-01", date(2025, 6, 1)),
        ("2025-06-01T09:30:15+02:00", datetime(2025, 6, 1, 9, 30, 15, tzinfo=PLUS2)),
    ],
)
def test_parse_time_text_without_a_format_is_parse_iso(text: str, expected: date | datetime) -> None:
    result = time_value.parse_time_text(text)
    assert result == parse_iso(text) == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(("text", "fmt", "expected"), _DECLARED_DATES)
def test_parse_time_text_declared_format_gives_a_date(text: str, fmt: str, expected: date) -> None:
    result = time_value.parse_time_text(text, fmt)
    assert result == expected
    assert type(result) is date


@pytest.mark.parametrize(
    ("text", "fmt"),
    [
        ("2026-03-10", "%m/%d/%Y"),
        ("31.02.2026", "%d.%m.%Y"),
        ("03/10/2026 extra", "%m/%d/%Y"),
        ("", "%m/%d/%Y"),
    ],
)
def test_parse_time_text_declared_format_mismatch_raises(text: str, fmt: str) -> None:
    with pytest.raises(TimeValueError):
        time_value.parse_time_text(text, fmt)


@pytest.mark.parametrize("fmt", ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S%z", "%d.%m.%Y %I %p"])
def test_parse_time_text_rejects_a_format_with_a_time_or_zone_directive(fmt: str) -> None:
    with pytest.raises(TimeValueError):
        time_value.parse_time_text("2026-03-10 08:30", fmt)


@pytest.mark.parametrize("text", [5, None, b"2026-03-10", date(2026, 3, 10)])
def test_parse_time_text_rejects_non_text(text: object) -> None:
    with pytest.raises(TimeValueError):
        time_value.parse_time_text(text)  # type: ignore[arg-type]


def test_parse_time_column_date_text_keeps_none() -> None:
    result = time_value.parse_time_column(["2025-06-01", None, "2025-06-02"], "t")
    assert result == [date(2025, 6, 1), None, date(2025, 6, 2)]
    assert all(type(v) is date for v in result if v is not None)


def test_parse_time_column_wall_text_is_naive() -> None:
    result = time_value.parse_time_column(["2025-06-01T08:30:00", "2025-06-01 09:00:00", None], "t")
    assert result == [datetime(2025, 6, 1, 8, 30), datetime(2025, 6, 1, 9), None]
    assert result[0].tzinfo is None


def test_parse_time_column_instants_are_utc() -> None:
    result = time_value.parse_time_column(["2025-06-01T12:00:00+02:00", "2025-06-01T09:30:00Z", None], "t")
    assert result == [datetime(2025, 6, 1, 10, tzinfo=UTC), datetime(2025, 6, 1, 9, 30, tzinfo=UTC), None]
    assert all(v is None or v.utcoffset() == timedelta(0) for v in result)


def test_parse_time_column_declared_format() -> None:
    result = time_value.parse_time_column(["03/10/2026", None, "1/5/2026"], "t", "%m/%d/%Y")
    assert result == [date(2026, 3, 10), None, date(2026, 1, 5)]


def test_parse_time_column_empty_cells_are_none() -> None:
    assert time_value.parse_time_column(["2025-06-01", "", None], "t") == [date(2025, 6, 1), None, None]
    assert time_value.parse_time_column(["03/10/2026", ""], "t", "%m/%d/%Y") == [date(2026, 3, 10), None]


@pytest.mark.parametrize("values", [[""], ["", None], ["", ""]])
def test_parse_time_column_only_empty_cells_is_all_none(values: list[Any]) -> None:
    assert time_value.parse_time_column(values, "t") == [None] * len(values)


@pytest.mark.parametrize("values", [[], [None], [None, None]])
def test_parse_time_column_without_cells_is_all_none(values: list[None]) -> None:
    assert time_value.parse_time_column(values, "t") == values


@pytest.mark.parametrize(
    "values",
    [
        ["2025-06-01", "not-a-date"],
        ["2025-06-01T08:00:00", "06/03/2025"],
        ["2025-06-01", 5],
        ["2025-06-01", datetime(2025, 6, 2)],
        ["2025-06-01", b"2025-06-02"],
        ["2025-06-01", "2024-02-30"],
    ],
    ids=repr,
)
def test_parse_time_column_bad_cell_raises_naming_the_column(values: list[Any]) -> None:
    with pytest.raises(TimeValueError, match="event_ts"):
        time_value.parse_time_column(values, "event_ts")


@pytest.mark.parametrize(
    "values",
    [
        ["2025-06-01", "2025-06-02T08:00:00"],
        ["2025-06-02T08:00:00", "2025-06-01"],
        ["2025-06-01T08:00:00", "2025-06-02T08:00:00Z"],
        ["2025-06-01T08:00:00+02:00", "2025-06-02T08:00:00"],
        ["2025-06-01", "2025-06-02T08:00:00+02:00"],
    ],
    ids=repr,
)
def test_parse_time_column_mixed_kinds_raise_naming_the_column(values: list[str]) -> None:
    with pytest.raises(TimeValueError, match="event_ts"):
        time_value.parse_time_column(values, "event_ts")


def test_parse_time_column_declared_format_mismatch_raises_naming_the_column() -> None:
    with pytest.raises(TimeValueError, match="event_ts"):
        time_value.parse_time_column(["03/10/2026", "2026-03-10"], "event_ts", "%m/%d/%Y")


# ---------------------------------------------------------------- format_iso

_FORMATS: list[tuple[object, str]] = [
    (datetime(2025, 6, 1, 9, 30, 15, tzinfo=PLUS2), "2025-06-01T07:30:15+00:00"),
    (datetime(2025, 6, 1, 9, 30, 15, 123456, tzinfo=UTC), "2025-06-01T09:30:15.123456+00:00"),
    (datetime(2025, 6, 1, 9, 30, 15), "2025-06-01T09:30:15"),
    (datetime(2025, 6, 1, 9, 30, 15, 500000), "2025-06-01T09:30:15.500000"),
    (date(2025, 6, 1), "2025-06-01"),
]


@pytest.mark.parametrize(("value", "text"), _FORMATS, ids=lambda v: repr(v))
def test_format_iso_writes_normal_form(value: object, text: str) -> None:
    assert format_iso(value) == text


@pytest.mark.parametrize(("value", "text"), _FORMATS, ids=lambda v: repr(v))
def test_format_iso_round_trips(value: object, text: str) -> None:
    assert parse_iso(format_iso(value)) == normalize_time_value(value)


def test_format_iso_pandas_timestamp_round_trips() -> None:
    pd = _pd()
    stamp = pd.Timestamp("2025-06-01 09:30:15.123456", tz="Europe/Berlin")

    assert format_iso(stamp) == "2025-06-01T07:30:15.123456+00:00"
    assert parse_iso(format_iso(stamp)) == datetime(2025, 6, 1, 7, 30, 15, 123456, tzinfo=UTC)


def test_format_iso_rejects_utc_overflow() -> None:
    with pytest.raises(TimeValueError):
        format_iso(datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1))))


@pytest.mark.parametrize("value", ["2025-06-01", time(12, 0)], ids=["str", "time"])
def test_format_iso_rejects_non_temporal(value: object) -> None:
    with pytest.raises(TimeValueError):
        format_iso(value)


# ---------------------------------------------------------------- time_kind

_KINDS: list[tuple[str, Callable[[], object], TimeKind | None]] = [
    ("aware-datetime", lambda: datetime(2025, 6, 1, tzinfo=PLUS2), TimeKind.INSTANT),
    ("utc-datetime", lambda: datetime(2025, 6, 1, tzinfo=UTC), TimeKind.INSTANT),
    ("naive-datetime", lambda: datetime(2025, 6, 1), TimeKind.WALL_TIME),
    ("date", lambda: date(2025, 6, 1), TimeKind.DATE),
    ("naive-time", lambda: time(9, 30), TimeKind.TIME_OF_DAY),
    ("timedelta", lambda: timedelta(hours=1), TimeKind.DURATION),
    ("pd-aware", lambda: _pd().Timestamp("2025-06-01", tz="UTC"), TimeKind.INSTANT),
    ("pd-naive", lambda: _pd().Timestamp("2025-06-01"), TimeKind.WALL_TIME),
    ("pd-timedelta", lambda: _pd().Timedelta(hours=1), TimeKind.DURATION),
    ("np-datetime64-ns", lambda: _np().datetime64("2025-06-01T09:30:15", "ns"), TimeKind.WALL_TIME),
    ("np-datetime64-D", lambda: _np().datetime64("2025-06-01", "D"), TimeKind.WALL_TIME),
    ("np-timedelta64", lambda: _np().timedelta64(5, "s"), TimeKind.DURATION),
    ("np-datetime64-nat", lambda: _np().datetime64("NaT"), None),
    ("np-timedelta64-nat", lambda: _np().timedelta64("NaT"), None),
    ("pd-nat", lambda: _pd().NaT, None),
    ("str", lambda: "2025-06-01", None),
    ("int", lambda: 5, None),
    ("float", lambda: 1.5, None),
    ("bool", lambda: True, None),
    ("none", lambda: None, None),
]


@pytest.mark.parametrize(("make", "expected"), [(m, e) for _, m, e in _KINDS], ids=[i for i, _, _ in _KINDS])
def test_time_kind(make: Callable[[], object], expected: TimeKind | None) -> None:
    assert time_kind(make()) is expected


_DAY_CASES: list[tuple[str, Callable[[], object], bool]] = [
    ("np-D", lambda: _np().datetime64("2025-06-01", "D"), True),
    ("np-us", lambda: _np().datetime64("2025-06-01T09:30:15", "us"), False),
    ("date", lambda: date(2025, 6, 1), False),
    ("datetime", lambda: datetime(2025, 6, 1), False),
]


@pytest.mark.parametrize(("make", "expected"), [(m, e) for _, m, e in _DAY_CASES], ids=[i for i, _, _ in _DAY_CASES])
def test_is_numpy_day(make: Callable[[], object], expected: bool) -> None:
    assert is_numpy_day(make()) is expected


_SEMANTICS_CASES: list[tuple[str, Callable[[], object], ColumnKind | None, ColumnKind]] = [
    ("np-D-on-date", lambda: _np().datetime64("2025-06-01", "D"), ColumnKind.DATE, ColumnKind.DATE),
    ("np-D-on-wall", lambda: _np().datetime64("2025-06-01", "D"), ColumnKind.WALL_TIME, ColumnKind.WALL_TIME),
    ("np-D-no-column", lambda: _np().datetime64("2025-06-01", "D"), None, ColumnKind.WALL_TIME),
    ("date", lambda: date(2025, 6, 1), None, ColumnKind.DATE),
]


@pytest.mark.parametrize(
    ("make", "column_kind", "expected"),
    [(m, c, e) for _, m, c, e in _SEMANTICS_CASES],
    ids=[i for i, _, _, _ in _SEMANTICS_CASES],
)
def test_bound_semantics(make: Callable[[], object], column_kind: ColumnKind | None, expected: ColumnKind) -> None:
    assert bound_semantics(make(), column_kind).kind is expected


def test_time_enums_have_one_definition() -> None:
    assert time_value.TimeUnit is comparison_contract.TimeUnit
    assert time_value.TimeKind is comparison_contract.TimeKind


def test_time_unit_members() -> None:
    assert {u.name: (u.value, u.per_second) for u in TimeUnit} == {
        "SECOND": ("s", 1),
        "MILLISECOND": ("ms", 1_000),
        "MICROSECOND": ("us", 1_000_000),
        "NANOSECOND": ("ns", 1_000_000_000),
    }
    assert TimeUnit.NANOSECOND == "ns"  # type: ignore[comparison-overlap]
    assert MICROS_PER_SECOND == 1_000_000


def test_time_unit_formats_as_its_value() -> None:
    assert str(TimeUnit.MICROSECOND) == "us"
    assert f"{TimeUnit.NANOSECOND}" == "ns"


# ------------------------------------------------------ normalize_time_value

_NORMAL_FORMS: list[tuple[str, Callable[[], object], object]] = [
    ("aware-to-utc", lambda: datetime(2025, 6, 1, 9, 30, tzinfo=PLUS2), datetime(2025, 6, 1, 7, 30, tzinfo=UTC)),
    ("utc", lambda: datetime(2025, 6, 1, 9, 30, tzinfo=UTC), datetime(2025, 6, 1, 9, 30, tzinfo=UTC)),
    ("zoneinfo", lambda: datetime(2025, 6, 1, 9, 30, tzinfo=BERLIN), datetime(2025, 6, 1, 7, 30, tzinfo=UTC)),
    ("naive", lambda: datetime(2025, 6, 1, 9, 30), datetime(2025, 6, 1, 9, 30)),
    ("date", lambda: date(2025, 6, 1), date(2025, 6, 1)),
    ("time", lambda: time(9, 30, 15, 5), time(9, 30, 15, 5)),
    ("timedelta", lambda: timedelta(hours=1), timedelta(hours=1)),
    (
        "pd-aware",
        lambda: _pd().Timestamp("2025-06-01 09:30:15.123456", tz="Europe/Berlin"),
        datetime(2025, 6, 1, 7, 30, 15, 123456, tzinfo=UTC),
    ),
    ("pd-naive", lambda: _pd().Timestamp("2025-06-01 09:30"), datetime(2025, 6, 1, 9, 30)),
    ("pd-timedelta", lambda: _pd().Timedelta(minutes=90), timedelta(minutes=90)),
    ("np-ns", lambda: _np().datetime64("2025-06-01T09:30:15.123456000", "ns"), datetime(2025, 6, 1, 9, 30, 15, 123456)),
    ("np-us", lambda: _np().datetime64("2025-06-01T09:30:15.123456", "us"), datetime(2025, 6, 1, 9, 30, 15, 123456)),
    ("np-s", lambda: _np().datetime64("2025-06-01T09:30:15", "s"), datetime(2025, 6, 1, 9, 30, 15)),
    ("np-D", lambda: _np().datetime64("2025-06-01", "D"), datetime(2025, 6, 1)),
    ("np-M", lambda: _np().datetime64("2025-06", "M"), datetime(2025, 6, 1)),
    ("np-before-1970", lambda: _np().datetime64("1969-12-31T23:59:59", "s"), datetime(1969, 12, 31, 23, 59, 59)),
    ("np-timedelta", lambda: _np().timedelta64(90, "m"), timedelta(minutes=90)),
]


@pytest.mark.parametrize(
    ("make", "expected"), [(m, e) for _, m, e in _NORMAL_FORMS], ids=[i for i, _, _ in _NORMAL_FORMS]
)
def test_normalize_time_value_normal_forms(make: Callable[[], object], expected: object) -> None:
    result = normalize_time_value(make())

    assert type(result) is type(expected)
    assert result == expected
    if isinstance(result, datetime) and isinstance(expected, datetime):
        assert (result.tzinfo is None) == (expected.tzinfo is None)
        assert result.utcoffset() == expected.utcoffset()
        if expected.tzinfo is not None:
            assert result.tzinfo == UTC


_NORMALIZE_REJECTS: list[tuple[str, Callable[[], object], str]] = [
    ("pd-timestamp-ns", lambda: _pd().Timestamp("2025-01-01 00:00:00.000000001"), "sub-microsecond"),
    ("pd-aware-timestamp-ns", lambda: _pd().Timestamp("2025-01-01 00:00:00.000000001", tz="UTC"), "sub-microsecond"),
    ("np-datetime64-ns", lambda: _np().datetime64("2025-01-01T00:00:00.000000001", "ns"), "sub-microsecond"),
    ("pd-timedelta-ns", lambda: _pd().Timedelta(1, "ns"), "sub-microsecond"),
    ("np-timedelta64-ns", lambda: _np().timedelta64(1, "ns"), "sub-microsecond"),
    ("np-above-9999", lambda: _np().datetime64("10000-01-01", "D"), "outside the supported datetime range"),
    ("np-below-1", lambda: _np().datetime64("0000-12-31", "D"), "outside the supported datetime range"),
    ("np-far-future", lambda: _np().datetime64("300000-01-01", "D"), "outside the supported datetime range"),
    ("np-timedelta-out-of-range", lambda: _np().timedelta64(10**15, "D"), "outside the supported"),
    ("np-datetime-nat", lambda: _np().datetime64("NaT"), ""),
    ("np-timedelta-nat", lambda: _np().timedelta64("NaT"), ""),
    ("pd-nat", lambda: _pd().NaT, ""),
    ("aware-time", lambda: time(9, 30, tzinfo=UTC), ""),
    ("utc-overflow-low", lambda: datetime(1, 1, 1, 0, 0, tzinfo=timezone(timedelta(hours=1))), ""),
    ("utc-overflow-high", lambda: datetime(9999, 12, 31, 23, 59, tzinfo=timezone(-timedelta(hours=1))), ""),
    ("str", lambda: "2025-06-01", ""),
    ("int", lambda: 5, ""),
    ("bool", lambda: True, ""),
    ("none", lambda: None, ""),
]


@pytest.mark.parametrize(
    ("make", "message"), [(m, s) for _, m, s in _NORMALIZE_REJECTS], ids=[i for i, _, _ in _NORMALIZE_REJECTS]
)
def test_normalize_time_value_rejects(make: Callable[[], object], message: str) -> None:
    with pytest.raises(TimeValueError, match=re.escape(message) if message else None):
        normalize_time_value(make())


def test_normalize_generic_unit_timedelta_message_does_not_claim_nat() -> None:
    with pytest.raises(TimeValueError) as error:
        normalize_time_value(_np().timedelta64(5))
    assert "NaT" not in str(error.value)


@pytest.mark.parametrize(
    "make",
    [
        lambda: _np().datetime64("2025-01-01T00:00:00.000000001", "ns"),
        lambda: _np().datetime64("10000-01-01", "D"),
        lambda: _pd().Timedelta(1, "ns"),
        lambda: "not temporal",
        lambda: time(9, 30, tzinfo=UTC),
    ],
    ids=["sub-microsecond", "out-of-range", "timedelta", "non-temporal", "aware-time"],
)
def test_normalize_time_value_message_names_where(make: Callable[[], object]) -> None:
    with pytest.raises(TimeValueError, match=re.escape("column 'ts'")):
        normalize_time_value(make(), "column 'ts'")


def test_time_value_error_is_value_error() -> None:
    assert issubclass(TimeValueError, ValueError)


# ----------------------------------------------------- coordinates / inverses

_INSTANTS: list[datetime] = [
    datetime(2025, 6, 1, 9, 30, 15, 123456, tzinfo=UTC),
    datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
    datetime(1900, 1, 1, tzinfo=UTC),
    datetime(1, 1, 1, tzinfo=UTC),
    datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
]


def test_epochs_have_coordinate_zero() -> None:
    assert instant_micros(EPOCH_UTC) == 0
    assert wall_micros(EPOCH_WALL) == 0
    assert epoch_days(EPOCH_DATE) == 0
    assert EPOCH_UTC == datetime(1970, 1, 1, tzinfo=UTC)
    assert EPOCH_WALL == datetime(1970, 1, 1)
    assert EPOCH_WALL.tzinfo is None
    assert EPOCH_DATE == date(1970, 1, 1)


@pytest.mark.parametrize("value", _INSTANTS, ids=repr)
def test_instant_micros_round_trips(value: datetime) -> None:
    result = instant_from_micros(instant_micros(value))

    assert result == value
    assert result.tzinfo == UTC


@pytest.mark.parametrize("value", _INSTANTS, ids=repr)
def test_wall_micros_round_trips(value: datetime) -> None:
    naive = value.replace(tzinfo=None)
    result = wall_from_micros(wall_micros(naive))

    assert result == naive
    assert result.tzinfo is None


def test_instant_micros_exact_values() -> None:
    assert instant_micros(datetime(1970, 1, 1, 0, 0, 1, tzinfo=UTC)) == MICROS_PER_SECOND
    assert instant_micros(datetime(1969, 12, 31, 23, 59, 59, 999999, tzinfo=UTC)) == -1
    assert instant_micros(datetime(1970, 1, 1, 2, 0, tzinfo=PLUS2)) == 0
    assert instant_micros(datetime(2025, 6, 1, 9, 30, tzinfo=BERLIN)) == instant_micros(
        datetime(2025, 6, 1, 7, 30, tzinfo=UTC)
    )
    assert wall_micros(datetime(1969, 12, 31, 23, 59, 59, 999999)) == -1
    assert wall_micros(datetime(1970, 1, 1, 0, 0, 0, 7)) == 7


def test_epoch_days_round_trips() -> None:
    assert epoch_days(date(1970, 1, 2)) == 1
    assert epoch_days(date(1969, 12, 31)) == -1
    for value in (date(2025, 6, 1), date(1, 1, 1), date(9999, 12, 31), date(1969, 12, 31)):
        assert date_from_epoch_days(epoch_days(value)) == value
    assert type(date_from_epoch_days(0)) is date
    assert date_from_epoch_days(-1) == date(1969, 12, 31)


def test_duration_micros_round_trips() -> None:
    assert duration_micros(timedelta(0)) == 0
    assert duration_micros(timedelta(seconds=1, microseconds=5)) == MICROS_PER_SECOND + 5
    assert duration_micros(timedelta(microseconds=-1)) == -1
    for value in (timedelta(days=-3, microseconds=7), timedelta.max, timedelta.min, timedelta(0)):
        assert duration_from_micros(duration_micros(value)) == value
    assert duration_from_micros(-1) == timedelta(microseconds=-1)


@pytest.mark.parametrize(
    "call",
    [
        lambda: instant_micros(datetime(2025, 6, 1)),
        lambda: instant_micros(date(2025, 6, 1)),  # type: ignore[arg-type]
        lambda: instant_micros("2025-06-01"),  # type: ignore[arg-type]
        lambda: wall_micros(datetime(2025, 6, 1, tzinfo=UTC)),
        lambda: wall_micros(date(2025, 6, 1)),  # type: ignore[arg-type]
        lambda: wall_micros(5),  # type: ignore[arg-type]
        lambda: epoch_days(datetime(2025, 6, 1)),
        lambda: epoch_days("2025-06-01"),  # type: ignore[arg-type]
        lambda: epoch_days(5),  # type: ignore[arg-type]
        lambda: duration_micros(5),  # type: ignore[arg-type]
        lambda: duration_micros(datetime(2025, 6, 1)),  # type: ignore[arg-type]
        lambda: instant_micros(_pd().Timestamp("2025-01-01 00:00:00.000000001", tz="UTC")),
        lambda: wall_micros(_pd().Timestamp("2025-01-01 00:00:00.000000001")),
    ],
    ids=[
        "instant-naive",
        "instant-date",
        "instant-str",
        "wall-aware",
        "wall-date",
        "wall-int",
        "days-datetime",
        "days-str",
        "days-int",
        "duration-int",
        "duration-datetime",
        "instant-pd-nanoseconds",
        "wall-pd-nanoseconds",
    ],
)
def test_coordinates_reject_the_wrong_kind(call: Callable[[], object]) -> None:
    with pytest.raises(TimeValueError):
        call()


@pytest.mark.parametrize(
    "call",
    [instant_from_micros, wall_from_micros, date_from_epoch_days, duration_from_micros],
    ids=["instant", "wall", "date", "duration"],
)
@pytest.mark.parametrize("value", [10**20, -(10**20)], ids=["high", "low"])
def test_inverses_reject_out_of_range_input(call: Callable[[int], object], value: int) -> None:
    with pytest.raises(TimeValueError):
        call(value)


# ----------------------------------------------------------------- zone_info


@pytest.mark.parametrize("name", ["UTC", "+02:00", "-05:30", "+00:00", "Europe/Berlin", "America/New_York"])
def test_zone_info_inverts_zone_name(name: str) -> None:
    expected = "UTC" if name == "+00:00" else name

    assert zone_name(zone_info(name)) == expected


def test_zone_info_values() -> None:
    assert zone_info("UTC") == UTC
    assert zone_info("+00:00") == UTC
    assert zone_info("+02:00") == timezone(timedelta(hours=2))
    assert zone_info("-05:30") == timezone(-timedelta(hours=5, minutes=30))
    berlin = zone_info("Europe/Berlin")
    assert isinstance(berlin, ZoneInfo)
    assert datetime(2025, 7, 1, 12, tzinfo=berlin).utcoffset() == timedelta(hours=2)
    assert datetime(2025, 1, 1, 12, tzinfo=berlin).utcoffset() == timedelta(hours=1)


def test_zone_info_names_utc_without_a_timezone_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(comparison_contract, "_known_zones", lambda: frozenset())

    assert zone_info("UTC") is UTC
    assert zone_info("+02:00") == timezone(timedelta(hours=2))
    with pytest.raises(TimeValueError, match="pip install tzdata"):
        zone_info("Etc/UTC")
    with pytest.raises(TimeValueError) as exc_info:
        zone_info("+0200")
    assert "tzdata" not in str(exc_info.value)


@pytest.mark.parametrize("name", ["Mars/Base", "", "+24:00", "+02:60", "+0200", "utc", "Europe/Berlin "])
def test_zone_info_rejects_unknown_names(name: str) -> None:
    with pytest.raises(TimeValueError) as exc_info:
        zone_info(name)
    assert "tzdata" not in str(exc_info.value)


# ------------------------------------------------------------------ localize

_RULE = TimeRule()
_GAP_WALL = datetime(2025, 3, 30, 2, 30)
_REPEATED_WALL = datetime(2025, 10, 26, 2, 30)
_CET = timedelta(hours=1)
_CEST = timedelta(hours=2)


def test_localize_plain_wall_time() -> None:
    result = localize(datetime(2025, 6, 1, 12), BERLIN, _RULE)

    assert result.utcoffset() == _CEST
    assert result.replace(tzinfo=None) == datetime(2025, 6, 1, 12)


def test_localize_gap_forward() -> None:
    result = localize(_GAP_WALL, BERLIN, TimeRule(gap="forward"))

    assert result.replace(tzinfo=None) == datetime(2025, 3, 30, 3, 30)
    assert result.utcoffset() == _CEST


def test_localize_gap_raise() -> None:
    with pytest.raises(TimeValueError, match="does not exist"):
        localize(_GAP_WALL, BERLIN, TimeRule(gap="raise"))


@pytest.mark.parametrize(("repeated", "offset"), [("earlier", _CEST), ("later", _CET)])
def test_localize_repeated_earlier_later(repeated: str, offset: timedelta) -> None:
    result = localize(_REPEATED_WALL, BERLIN, TimeRule(repeated=repeated))

    assert result.replace(tzinfo=None) == _REPEATED_WALL
    assert result.utcoffset() == offset


def test_localize_repeated_raise() -> None:
    with pytest.raises(TimeValueError, match="occurs twice"):
        localize(_REPEATED_WALL, BERLIN, TimeRule(repeated="raise"))


@pytest.mark.parametrize("source", [_CEST, _CET])
def test_localize_repeated_source_follows_source_offset(source: timedelta) -> None:
    result = localize(_REPEATED_WALL, BERLIN, TimeRule(repeated="source"), source_offset=source)

    assert result.utcoffset() == source


def test_localize_zone_as_name() -> None:
    by_name = localize(_REPEATED_WALL, "Europe/Berlin", TimeRule(repeated="later"))

    assert by_name == localize(_REPEATED_WALL, BERLIN, TimeRule(repeated="later"))
    assert by_name.utcoffset() == _CET
    assert localize(datetime(2025, 6, 1, 12), "+02:00", _RULE).utcoffset() == _CEST


def test_localize_rejects_aware_wall() -> None:
    with pytest.raises(ValueError):
        localize(datetime(2025, 6, 1, 12, tzinfo=UTC), BERLIN, _RULE)


# ------------------------------------------------------------------- elapsed


def test_elapsed_across_dst_fall_back() -> None:
    first = datetime(2025, 10, 26, 2, 30, tzinfo=BERLIN, fold=0)
    second = datetime(2025, 10, 26, 2, 30, tzinfo=BERLIN, fold=1)
    after = datetime(2025, 10, 26, 3, 30, tzinfo=BERLIN)

    assert elapsed(second, first) == timedelta(hours=1)
    assert elapsed(after, first) == timedelta(hours=2)
    assert elapsed(first, second) == timedelta(hours=-1)


def test_elapsed_aware_across_zones_and_microseconds() -> None:
    later = datetime(2025, 6, 1, 12, 0, 0, 5, tzinfo=PLUS2)
    earlier = datetime(2025, 6, 1, 9, 0, tzinfo=UTC)

    assert elapsed(later, earlier) == timedelta(hours=1, microseconds=5)


def test_elapsed_naive_pair_is_wall_difference() -> None:
    assert elapsed(datetime(2025, 3, 31, 12), datetime(2025, 3, 30, 0, 0, 0, 1)) == timedelta(
        days=1, hours=12, microseconds=-1
    )


@pytest.mark.parametrize(
    ("later", "earlier"),
    [
        (datetime(2025, 6, 1), datetime(2025, 6, 1, tzinfo=UTC)),
        (datetime(2025, 6, 1, tzinfo=UTC), datetime(2025, 6, 1)),
        (date(2025, 6, 2), date(2025, 6, 1)),
        (date(2025, 6, 2), datetime(2025, 6, 1)),
        (timedelta(1), timedelta(0)),
        ("2025-06-02", "2025-06-01"),
        (5, 3),
    ],
    ids=["naive-aware", "aware-naive", "dates", "date-datetime", "timedeltas", "strs", "ints"],
)
def test_elapsed_rejects_mixed_and_non_datetimes(later: object, earlier: object) -> None:
    with pytest.raises(TimeValueError):
        elapsed(later, earlier)  # type: ignore[arg-type]


# ------------------------------------------------------- check_time_column

_NY = ZoneInfo("America/New_York")
_KOL = ZoneInfo("Asia/Kolkata")
_AWARE = datetime(2025, 6, 1, 12, tzinfo=_NY)
_NAIVE = datetime(2025, 6, 1, 12)
_DATE = date(2025, 6, 1)


@pytest.mark.parametrize(
    ("values", "column", "field", "words"),
    [
        ([_AWARE, None, _NAIVE], "t", None, ["Column 't'", "naive", "aware"]),
        ([_AWARE, datetime(2025, 6, 1, tzinfo=_KOL)], "t", None, ["Column 't'", "America/New_York", "Asia/Kolkata"]),
        (
            "two_unnameable",
            "t",
            None,
            ["column 't'", "MYZONE"],
        ),
        (
            [date(2025, 6, 1), _NAIVE],
            "t",
            None,
            ["Column 't' mixes dates and datetimes; make them all dates or all datetimes."],
        ),
        ([_NAIVE, date(2025, 6, 1)], "t", None, ["Column 't' mixes dates and datetimes"]),
        ([_AWARE, _NAIVE], "t", "f", ["Column 't' field 'f'", "naive", "aware"]),
        ([date(2025, 6, 1), _NAIVE], None, "f", ["Field 'f' mixes dates and datetimes"]),
        ([_AWARE, _NAIVE], None, None, ["Values mix naive and aware"]),
        (
            [datetime(2025, 6, 1, 12, tzinfo=NoOffsetZone()), _AWARE],
            "t",
            None,
            ["Column 't'", "naive", "aware"],
        ),
        ("np_naive_aware", "t", None, ["Column 't'", "naive", "aware"]),
        ("np_date_datetime64", "t", None, ["Column 't' mixes dates and datetimes"]),
        ("nested_np_day_and_date", "t", None, ["Column 't' mixes dates and datetimes"]),
        ([[_AWARE, _NAIVE], {"k": _NAIVE}], "t", None, ["Column 't' mixes naive and aware"]),
        ([[_DATE, _NAIVE]], "t", None, ["Column 't' mixes dates and datetimes"]),
        ([[_NAIVE], None, [_DATE]], "t", None, ["Column 't' mixes dates and datetimes"]),
        ([[_NAIVE, None], [_AWARE]], "t", None, ["Column 't' mixes naive and aware"]),
        ([(_NAIVE, _AWARE)], "t", None, ["Column 't' mixes naive and aware"]),
        ([[[_NAIVE], [_AWARE]]], "t", None, ["Column 't' mixes naive and aware"]),
        (
            [[_AWARE], [datetime(2025, 6, 1, tzinfo=_KOL)]],
            "t",
            None,
            ["Column 't' mixes time zones", "America/New_York", "Asia/Kolkata"],
        ),
        ([None, [_NAIVE, _AWARE]], "t", None, ["Column 't' mixes naive and aware"]),
        ([{"k": _DATE}, {"k": _NAIVE}], "t", None, ["Column 't' field 'k' mixes dates and datetimes"]),
        ([{"k": _NAIVE}, None, {"k": _AWARE}], "t", None, ["Column 't' field 'k' mixes naive and aware"]),
        (
            [{"k": _AWARE}, {"k": datetime(2025, 6, 1, tzinfo=_KOL)}],
            "t",
            None,
            ["Column 't' field 'k' mixes time zones", "America/New_York", "Asia/Kolkata"],
        ),
        (
            [{"a": {"b": _NAIVE}}, {"a": {"b": _AWARE}}],
            "t",
            None,
            ["Column 't' field 'a.b' mixes naive and aware"],
        ),
        ([{"a": [_NAIVE, _AWARE]}], "t", None, ["Column 't' field 'a' mixes naive and aware"]),
        ([[{"k": _NAIVE}, {"k": _AWARE}]], "t", None, ["Column 't' field 'k' mixes naive and aware"]),
        ([{"k": _NAIVE, "m": _DATE}, {"k": _NAIVE, "m": _NAIVE}], "t", None, ["field 'm' mixes dates and datetimes"]),
    ],
    ids=[
        "naive-aware",
        "two-zones",
        "two-unnameable-zones",
        "date-datetime",
        "datetime-date",
        "field",
        "field-only",
        "no-column",
        "no-offset-tz-and-aware",
        "datetime64-aware",
        "date-datetime64",
        "nested-day-datetime64-and-date",
        "nested",
        "list-date-datetime",
        "list-gap-row-date-datetime",
        "list-rows-naive-aware",
        "tuple-naive-aware",
        "list-of-lists-naive-aware",
        "list-two-zones",
        "none-first-then-list",
        "struct-date-datetime",
        "struct-naive-aware",
        "struct-two-zones",
        "struct-path-joined",
        "struct-list-field",
        "list-of-structs",
        "struct-second-field",
    ],
)
def test_check_time_column_raises_naming_column(
    values: Any, column: str | None, field: str | None, words: list[str]
) -> None:
    if values == "two_unnameable":
        values = [datetime(2025, 6, 1, tzinfo=MyZone()), datetime(2025, 6, 1, tzinfo=MyZone())]
    elif values == "np_naive_aware":
        values = [_np().datetime64("2025-06-01T12:00"), _AWARE]
    elif values == "np_date_datetime64":
        values = [date(2025, 6, 1), _np().datetime64("2025-06-01T12:00")]
    elif values == "nested_np_day_and_date":
        values = [[_np().datetime64("2024-01-01", "D")], [date(2024, 1, 1)]]

    with pytest.raises(TimeValueError) as raised:
        check_time_column(values, column, field)

    for word in words:
        assert word in str(raised.value)


def _check_cases() -> list[Any]:
    return [
        ("typed", lambda: _pd().Series(["2025-06-01"], dtype="datetime64[ns]"), None),
        ("typed-int", lambda: _np().array([1, 2]), None),
        ("empty", lambda: [], None),
        ("gaps", lambda: [None, _pd().NaT, _np().datetime64("NaT"), _pd().NA, float("nan"), Decimal("NaN")], None),
        ("first-non-temporal", lambda: ["a", _AWARE, _NAIVE], None),
        ("first-int", lambda: [1, _AWARE, _NAIVE], None),
        ("nested-consistent-lists", lambda: [[_NAIVE, None], [_NAIVE]], None),
        ("nested-consistent-aware", lambda: [[_AWARE, _AWARE], (_AWARE,)], None),
        ("nested-consistent-structs", lambda: [{"a": _NAIVE, "b": _AWARE}, {"a": _NAIVE, "b": _AWARE}], None),
        ("nested-list-and-struct-paths", lambda: [[_AWARE], {"k": _NAIVE}], None),
        ("nested-non-temporal-list", lambda: [["a", 1], ["b"]], None),
        ("nested-non-temporal-struct", lambda: [{"k": "x"}, {"k": 2}], None),
        ("nested-first-leaf-non-temporal", lambda: [["a", _AWARE, _NAIVE]], None),
        ("nested-first-leaf-float-later-mixed", lambda: [[1.5, _AWARE, _NAIVE]], None),
        ("nested-struct-first-leaf-float-later-mixed", lambda: [{"k": 1.5}, {"k": _AWARE}, {"k": _NAIVE}], None),
        ("nested-long-float-list", lambda: [[float(i) for i in range(5000)], None, [0.5]], None),
        ("nested-dict-of-ints", lambda: [{"a": i, "b": i + 1} for i in range(5000)], None),
        ("nested-empty-lists", lambda: [[], []], None),
        ("nested-all-gaps", lambda: [[None, None], [None]], None),
        ("nested-all-gap-struct", lambda: [{"k": None}, {"k": _pd().NaT}], None),
        ("none-first-then-nested", lambda: [None, [_NAIVE, None]], None),
        ("none-first-then-struct", lambda: [None, {"k": _AWARE}], None),
        ("later-non-temporal", lambda: [_NAIVE, "x", 3], TimeUnit.MICROSECOND),
        (
            "gaps-then-cells",
            lambda: [None, float("nan"), _pd().NaT, Decimal("NaN"), _NAIVE, _NAIVE],
            TimeUnit.MICROSECOND,
        ),
        (
            "no-offset-tz-is-naive",
            lambda: [_NAIVE, datetime(2025, 6, 1, 12, tzinfo=NoOffsetZone())],
            TimeUnit.MICROSECOND,
        ),
        (
            "same-zone-distinct-tzinfo",
            lambda: [_AWARE, datetime(2025, 6, 2, tzinfo=ZoneInfo.no_cache("America/New_York"))],
            TimeUnit.MICROSECOND,
        ),
        (
            "single-unnameable-zone",
            lambda: [datetime(2025, 6, 1, tzinfo=timezone(timedelta(hours=1), "odd"))],
            TimeUnit.MICROSECOND,
        ),
        ("tuple", lambda: (None, _AWARE), TimeUnit.MICROSECOND),
        ("object-ndarray", lambda: _np().array([_NAIVE, None], dtype=object), TimeUnit.MICROSECOND),
        ("object-series", lambda: _pd().Series([_NAIVE, None], dtype=object), TimeUnit.MICROSECOND),
        ("dates", lambda: [date(2025, 6, 1), None], TimeUnit.MICROSECOND),
        ("datetime64-us", lambda: [_np().datetime64("2025-06-01T12:00:00.123456")], TimeUnit.MICROSECOND),
        (
            "datetime64-ns-whole-us",
            lambda: [_np().datetime64("2025-06-01T12:00:00.123456000", "ns")],
            TimeUnit.MICROSECOND,
        ),
        ("timestamp-ns", lambda: [_pd().Timestamp("2025-06-01 12:00:00.000000001")], TimeUnit.NANOSECOND),
        (
            "timestamp-aware-ns",
            lambda: [_pd().Timestamp("2025-06-01 12:00:00.000000001", tz="UTC"), None],
            TimeUnit.NANOSECOND,
        ),
        ("datetime64-ns", lambda: [None, _np().datetime64("2025-06-01T12:00:00.123456789")], TimeUnit.NANOSECOND),
        ("later-cell-ns", lambda: [_NAIVE, _pd().Timestamp("2025-06-01 12:00:00.000000001")], TimeUnit.NANOSECOND),
    ]


@pytest.mark.parametrize(
    ("build", "expected"), [(c[1], c[2]) for c in _check_cases()], ids=[c[0] for c in _check_cases()]
)
def test_check_time_column_result(build: Callable[[], Any], expected: TimeUnit | None) -> None:
    assert check_time_column(build(), "t") is expected


@pytest.mark.parametrize("nanoseconds", [False, True], ids=["micros", "nanos"])
def test_epoch_count_reads_no_offset_tz_as_wall_and_decimal_nan_as_gap(nanoseconds: bool) -> None:
    value = datetime(2024, 1, 1, 12, tzinfo=NoOffsetZone())
    expected = wall_micros(datetime(2024, 1, 1, 12)) * (1000 if nanoseconds else 1)

    assert time_value._epoch_count(value, nanoseconds, "t") == expected
    assert time_value._epoch_count(Decimal("NaN"), nanoseconds, "t") is None


# --------------------------------------------------- stdlib only (no numpy)

_BLOCKED_BODY: str = """
from datetime import UTC, date, datetime, timedelta

from mloda.core.abstract_plugins.components.contract.time_value import (
    check_time_column, elapsed, format_iso, instant_micros, normalize_time_value, parse_iso, time_kind, zone_info,
)

assert time_kind(datetime(2025, 6, 1)).name == "WALL_TIME"
assert time_kind(date(2025, 6, 1)).name == "DATE"
assert normalize_time_value(timedelta(hours=1)) == timedelta(hours=1)
assert format_iso(parse_iso("2025-06-01T09:30:15+02:00")) == "2025-06-01T07:30:15+00:00"
assert instant_micros(datetime(1970, 1, 1, tzinfo=UTC)) == 0
assert elapsed(datetime(2025, 1, 2, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)) == timedelta(days=1)
assert zone_info("Europe/Berlin").key == "Europe/Berlin"
assert check_time_column([datetime(2025, 1, 1), None, datetime(2025, 1, 2)]).name == "MICROSECOND"
assert check_time_column(["a", None]) is None
print("OK")
"""


@pytest.mark.timeout(30)
@pytest.mark.parametrize("blocked", ["numpy", "pandas"])
def test_module_works_with_numpy_or_pandas_blocked(blocked: str) -> None:
    result = run_blocked(_BLOCKED_BODY, module=blocked)

    assert result.returncode == 0, f"stdout: {result.stdout}\nstderr:\n{result.stderr}"
    assert "OK" in result.stdout

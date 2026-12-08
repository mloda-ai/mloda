"""Tests for value inspection in the contract module.

``iso8601_text_awareness`` reports whether a bounded sample of strings is ISO-8601 aware, naive or
neither; ``values_semantics`` classifies Python values into a ``ColumnKind``; ``is_iso8601_string``
probes a single value.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda.core.abstract_plugins.components.contract.value_inspection import (
    is_iso8601_string,
    iso8601_text_awareness,
    values_semantics,
)
from tests.helpers.time_zones import NoOffsetZone


class TestReturnsNone:
    """The helper returns None when it cannot confidently classify a column."""

    def test_empty_iterable_returns_none(self) -> None:
        assert iso8601_text_awareness([]) is None

    def test_all_none_returns_none(self) -> None:
        assert iso8601_text_awareness([None, None]) is None

    def test_plain_strings_return_none(self) -> None:
        assert iso8601_text_awareness(["hello", "world"]) is None

    def test_any_non_iso_value_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-01-01T00:00:00", "not-a-date"]) is None

    def test_non_string_values_return_none(self) -> None:
        assert iso8601_text_awareness([5]) is None


class TestTimezoneAwareness:
    """Awareness is derived from the parsed ISO strings; mixed samples are not classifiable."""

    @pytest.mark.parametrize(
        "values, expected",
        [
            pytest.param(["2024-01-01T00:00:00", "2024-06-01T12:30:00"], False, id="naive"),
            pytest.param(["2024-01-01", "2024-06-01"], False, id="date_only"),
            pytest.param(["2024-01-01T00:00:00+00:00"], True, id="offset"),
            pytest.param(["2024-01-01T00:00:00Z"], True, id="trailing_z"),
            pytest.param(["2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00Z"], True, id="all_aware"),
            pytest.param(["2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00"], None, id="aware_and_naive"),
            pytest.param(["2024-01-01T00:00:00Z", "2024-06-01"], None, id="aware_and_date_only"),
        ],
    )
    def test_awareness(self, values: list[str], expected: bool | None) -> None:
        assert iso8601_text_awareness(values) is expected

    @pytest.mark.parametrize(
        "values, expected",
        [
            pytest.param(["2024-01-01", "2024-06-01"], ColumnKind.DATE, id="date_only"),
            pytest.param(["2024-01-01T00:00:00", "2024-06-01 12:30:00"], ColumnKind.WALL_TIME, id="naive"),
            pytest.param(["2024-01-01", "2024-06-01T12:00:00"], ColumnKind.WALL_TIME, id="date_and_naive"),
            pytest.param(["2024-01-01T00:00:00Z", "2024-06-01T00:00:00+02:00"], ColumnKind.INSTANT, id="aware"),
            pytest.param([], None, id="empty"),
            pytest.param([None, None], None, id="all_null"),
            pytest.param(["not-a-date"], None, id="non_iso"),
            pytest.param([5], None, id="non_str"),
            pytest.param(["2024-01-01T00:00:00Z", "2024-06-01T00:00:00"], None, id="aware_and_naive"),
            pytest.param(["2024-01-01T00:00:00Z", "2024-06-01"], None, id="aware_and_date"),
        ],
    )
    def test_text_kind(self, values: list[Any], expected: ColumnKind | None) -> None:
        from mloda.core.abstract_plugins.components.contract.value_inspection import iso8601_text_kind

        assert iso8601_text_kind(values) is expected


class TestNoneSkipping:
    """None values are skipped when sampling."""

    def test_none_values_are_skipped(self) -> None:
        values: list[Any] = ["2024-01-01T00:00:00", None, "2024-02-01T00:00:00"]
        assert iso8601_text_awareness(values) is False


class TestSeparatorlessFormsRejected:
    """Bare-digit and week/ordinal forms must not read as ISO.

    ``datetime.fromisoformat`` is lenient (accepts separator-less, week and basic forms).
    Requiring a dash-bearing calendar date avoids false-positive temporal
    classification of plain string codes (zip codes, product codes).
    """

    def test_bare_digits_return_none(self) -> None:
        assert iso8601_text_awareness(["20240101"]) is None

    def test_basic_datetime_returns_none(self) -> None:
        assert iso8601_text_awareness(["20240101T000000"]) is None

    def test_week_date_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-W01-1"]) is None

    def test_ordinal_date_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024001"]) is None

    def test_hour_only_time_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-01-01T08"]) is None

    def test_offset_without_colon_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-01-01T08:00:00+0200"]) is None

    def test_extended_calendar_forms_still_accepted(self) -> None:
        for value, aware in [
            ("2024-01-01", False),
            ("2024-01-01T00:00:00", False),
            ("2024-01-01T00:00:00+00:00", True),
            ("2024-01-01T00:00:00Z", True),
        ]:
            assert iso8601_text_awareness([value]) is aware, value


class TestSeparatorRejected:
    """Only 'T' or a single space is a valid ISO-8601 date/time separator.

    fromisoformat is lenient on 3.11+ and accepts an arbitrary single character between the
    date and the time (e.g. '_' or '/'), so such strings would falsely read as ISO.
    The classifier requires the character at index 10 to be 'T' or ' ' when a time part exists.
    """

    def test_underscore_separator_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-01-01_00:00:00"]) is None

    def test_slash_separator_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-01-01/00:00:00"]) is None

    def test_letter_separator_returns_none(self) -> None:
        assert iso8601_text_awareness(["2024-01-01x00:00:00"]) is None

    def test_space_separator_still_accepted(self) -> None:
        assert iso8601_text_awareness(["2024-01-01 00:00:00"]) is False

    def test_t_separator_still_accepted(self) -> None:
        assert iso8601_text_awareness(["2024-01-01T00:00:00"]) is False


class TestIsIso8601String:
    """``is_iso8601_string`` is a fast single-value ISO-8601 date/datetime probe.

    It shares the strict ISO profile of ``parse_iso_or_none``: it requires a
    dash-bearing extended calendar date and rejects bare-digit codes, week dates, ordinal
    dates and any non-str input. It lets the sqlite value sampler fast-reject genuine
    string ID join keys after a single probed value, avoiding a full bounded sample query.
    """

    def test_iso_date_is_true(self) -> None:
        assert is_iso8601_string("2024-01-01") is True

    def test_naive_iso_datetime_is_true(self) -> None:
        assert is_iso8601_string("2024-01-01T00:00:00") is True

    def test_offset_iso_datetime_is_true(self) -> None:
        assert is_iso8601_string("2024-01-01T00:00:00+00:00") is True

    def test_trailing_z_iso_datetime_is_true(self) -> None:
        assert is_iso8601_string("2024-01-01T00:00:00Z") is True

    def test_bare_digits_is_false(self) -> None:
        assert is_iso8601_string("20240101") is False

    def test_week_date_is_false(self) -> None:
        assert is_iso8601_string("2024-W01-1") is False

    def test_plain_string_is_false(self) -> None:
        assert is_iso8601_string("hello") is False

    def test_non_string_int_is_false(self) -> None:
        assert is_iso8601_string(5) is False

    def test_none_is_false(self) -> None:
        assert is_iso8601_string(None) is False

    def test_underscore_separator_is_false(self) -> None:
        assert is_iso8601_string("2024-01-01_00:00:00") is False

    def test_slash_separator_is_false(self) -> None:
        assert is_iso8601_string("2024-01-01/00:00:00") is False

    def test_letter_separator_is_false(self) -> None:
        assert is_iso8601_string("2024-01-01x00:00:00") is False

    def test_space_separator_is_true(self) -> None:
        assert is_iso8601_string("2024-01-01 00:00:00") is True


class _UnnameableTz(tzinfo):
    """A tzinfo no canonical zone name can be derived from."""

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return timedelta(hours=1)

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return "weird"


class TestValuesSemantics:
    """values_semantics maps Python values to a ColumnSemantics; None when there is nothing to classify."""

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([True, False], ColumnSemantics(ColumnKind.BOOLEAN)),
            ([1, 2, 3], ColumnSemantics(ColumnKind.NUMBER, is_integer=True)),
            ([1.5, 2.5], ColumnSemantics(ColumnKind.NUMBER)),
            ([1, 2.5], ColumnSemantics(ColumnKind.NUMBER)),
            ([Decimal("1.5"), Decimal("2")], ColumnSemantics(ColumnKind.NUMBER)),
            (["a", "b"], ColumnSemantics(ColumnKind.TEXT)),
            (["2024-01-01T00:00:00"], ColumnSemantics(ColumnKind.TEXT)),
            ([datetime(2024, 1, 1)], ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)),
            (
                [datetime(2024, 1, 1, tzinfo=UTC)],
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
            ),
            ([date(2024, 1, 1), date(2024, 1, 2)], ColumnSemantics(ColumnKind.DATE)),
            ([time(12, 30)], ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND)),
            ([timedelta(seconds=5)], ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND)),
            ([b"x"], ColumnSemantics(ColumnKind.OTHER)),
            ([[1, 2]], ColumnSemantics(ColumnKind.OTHER)),
            (
                [datetime(2024, 1, 1, tzinfo=NoOffsetZone())],
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
            ),
            (
                [time(9, 30, tzinfo=ZoneInfo("Europe/Berlin"))],
                ColumnSemantics(ColumnKind.TIME_OF_DAY, unit=TimeUnit.MICROSECOND),
            ),
            ([time(9, 30, tzinfo=UTC)], ColumnSemantics(ColumnKind.OTHER)),
        ],
        ids=[
            "bool",
            "int",
            "float",
            "int_and_float",
            "decimal",
            "text",
            "iso_text_is_text",
            "naive_datetime",
            "aware_datetime",
            "date",
            "time",
            "timedelta",
            "bytes",
            "list",
            "naive_offset_tz_datetime",
            "zoned_time",
            "aware_time",
        ],
    )
    def test_kind_per_value_type(self, values: list[Any], expected: ColumnSemantics) -> None:
        assert values_semantics(values) == expected

    def test_int_and_float_is_not_integer(self) -> None:
        semantics = values_semantics([1, 2.5])
        assert semantics is not None
        assert semantics.is_integer is False

    @pytest.mark.parametrize(
        "values",
        [
            [True, 1],
            [1, True],
            [date(2024, 1, 1), datetime(2024, 1, 1)],
            [datetime(2024, 1, 1), date(2024, 1, 1)],
            [datetime(2024, 1, 1), datetime(2024, 1, 1, tzinfo=UTC)],
            [datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1)],
            [1, "a"],
        ],
        ids=[
            "bool_then_int",
            "int_then_bool",
            "date_then_datetime",
            "datetime_then_date",
            "naive_then_aware",
            "aware_then_naive",
            "int_then_text",
        ],
    )
    def test_mixed_kinds_are_other(self, values: list[Any]) -> None:
        assert values_semantics(values) == ColumnSemantics(ColumnKind.OTHER)

    @pytest.mark.parametrize(
        "values",
        [[], [None, None], [float("nan")], [None, float("nan")]],
        ids=["empty", "all_none", "all_nan", "none_and_nan"],
    )
    def test_nothing_to_classify_is_none(self, values: list[Any]) -> None:
        assert values_semantics(values) is None

    def test_none_and_nan_are_skipped(self) -> None:
        assert values_semantics([None, float("nan"), 1.5]) == ColumnSemantics(ColumnKind.NUMBER)
        assert values_semantics([None, 1, 2]) == ColumnSemantics(ColumnKind.NUMBER, is_integer=True)

    def test_unnameable_tz_is_instant_with_unknown_zone(self) -> None:
        semantics = values_semantics([datetime(2024, 1, 1, tzinfo=_UnnameableTz())])
        assert semantics is not None
        assert semantics.kind is ColumnKind.INSTANT
        assert semantics.zone is None

    def test_mixed_zones_first_wins(self) -> None:
        berlin = timezone(timedelta(hours=2))
        semantics = values_semantics([datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=berlin)])
        assert semantics is not None
        assert semantics.kind is ColumnKind.INSTANT
        assert semantics.zone == "UTC"

    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda: pytest.importorskip("pandas").NaT, id="pd_nat"),
            pytest.param(lambda: pytest.importorskip("numpy").datetime64("NaT"), id="np_datetime64_nat"),
            pytest.param(lambda: pytest.importorskip("numpy").timedelta64("NaT"), id="np_timedelta64_nat"),
            pytest.param(lambda: pytest.importorskip("pandas").NA, id="pd_na"),
            pytest.param(lambda: Decimal("NaN"), id="decimal_nan"),
            pytest.param(lambda: Decimal("sNaN"), id="decimal_snan"),
        ],
    )
    def test_gaps_are_skipped(self, make: Callable[[], Any]) -> None:
        gap = make()
        assert values_semantics([gap]) is None
        assert values_semantics([gap, datetime(2024, 1, 1, tzinfo=UTC)]) == ColumnSemantics(
            ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"
        )
        assert values_semantics([datetime(2024, 1, 1), gap]) == ColumnSemantics(
            ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND
        )
        assert values_semantics([1, gap, 2]) == ColumnSemantics(ColumnKind.NUMBER, is_integer=True)

    @pytest.mark.parametrize(
        "make, expected",
        [
            pytest.param(
                lambda pd: pd.Timestamp("2024-01-01"),
                ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND),
                id="naive_timestamp",
            ),
            pytest.param(
                lambda pd: pd.Timestamp("2024-01-01", tz="UTC"),
                ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
                id="aware_timestamp",
            ),
            pytest.param(
                lambda pd: pd.Timedelta(hours=1),
                ColumnSemantics(ColumnKind.DURATION, unit=TimeUnit.MICROSECOND),
                id="timedelta",
            ),
        ],
    )
    def test_pandas_scalars(self, make: Callable[[Any], Any], expected: ColumnSemantics) -> None:
        pd = pytest.importorskip("pandas")
        assert values_semantics([make(pd)]) == expected

    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda np: np.datetime64("2024-01-01T00:00"), id="datetime64"),
            pytest.param(lambda np: np.timedelta64(5, "s"), id="timedelta64"),
        ],
    )
    def test_numpy_temporal_scalars_are_other(self, make: Callable[[Any], Any]) -> None:
        np = pytest.importorskip("numpy")
        assert values_semantics([make(np)]) == ColumnSemantics(ColumnKind.OTHER)

    def test_accepts_a_generator(self) -> None:
        assert values_semantics(v for v in [1, 2]) == ColumnSemantics(ColumnKind.NUMBER, is_integer=True)

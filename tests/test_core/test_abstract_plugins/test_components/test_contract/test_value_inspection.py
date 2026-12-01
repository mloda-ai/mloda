"""Tests for ISO-8601 value inspection in the contract module.

``iso8601_string_semantics`` classifies a bounded sample of strings as temporal
``ColumnSemantics`` with the right timezone awareness (or ``None`` for empty,
non-ISO or mixed samples); ``is_iso8601_string`` probes a single value.
"""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda.core.abstract_plugins.components.contract.value_inspection import (
    is_iso8601_string,
    iso8601_string_semantics,
)


class TestReturnsNone:
    """The helper returns None when it cannot confidently classify a column."""

    def test_empty_iterable_returns_none(self) -> None:
        assert iso8601_string_semantics([]) is None

    def test_all_none_returns_none(self) -> None:
        assert iso8601_string_semantics([None, None]) is None

    def test_plain_strings_return_none(self) -> None:
        assert iso8601_string_semantics(["hello", "world"]) is None

    def test_any_non_iso_value_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01T00:00:00", "not-a-date"]) is None

    def test_non_string_values_return_none(self) -> None:
        assert iso8601_string_semantics([5]) is None


class TestNaiveDatetimeStrings:
    """All-ISO naive datetime strings classify as temporal, not ordered, tz-naive."""

    def test_naive_datetime_semantics(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00", "2024-06-01T12:30:00"])
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_temporal is True
        assert sem.is_ordered is False
        assert sem.is_tz_aware is False


class TestTimezoneAwareness:
    """Timezone awareness is derived from the parsed ISO strings."""

    def test_offset_is_tz_aware(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00+00:00"])
        assert sem is not None
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_trailing_z_is_tz_aware(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00Z"])
        assert sem is not None
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_date_only_is_temporal_and_naive(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01", "2024-02-01"])
        assert sem is not None
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False


class TestNoneSkipping:
    """None values are skipped when sampling."""

    def test_none_values_are_skipped(self) -> None:
        values: list[Any] = ["2024-01-01T00:00:00", None, "2024-02-01T00:00:00"]
        sem = iso8601_string_semantics(values)
        assert sem is not None
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False


class TestSeparatorlessFormsRejected:
    """Bare-digit and week/ordinal forms must classify as non-temporal.

    ``datetime.fromisoformat`` is lenient (accepts separator-less, week and basic forms).
    Requiring a dash-bearing calendar date avoids false-positive temporal
    classification of plain string codes (zip codes, product codes).
    """

    def test_bare_digits_return_none(self) -> None:
        assert iso8601_string_semantics(["20240101"]) is None

    def test_basic_datetime_returns_none(self) -> None:
        assert iso8601_string_semantics(["20240101T000000"]) is None

    def test_week_date_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-W01-1"]) is None

    def test_ordinal_date_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024001"]) is None

    def test_hour_only_time_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01T08"]) is None

    def test_offset_without_colon_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01T08:00:00+0200"]) is None

    def test_extended_calendar_forms_still_accepted(self) -> None:
        for value, aware in [
            ("2024-01-01", False),
            ("2024-01-01T00:00:00", False),
            ("2024-01-01T00:00:00+00:00", True),
            ("2024-01-01T00:00:00Z", True),
        ]:
            sem = iso8601_string_semantics([value])
            assert sem is not None, value
            assert sem.is_temporal is True
            assert sem.is_tz_aware is aware


class TestSeparatorRejected:
    """Only 'T' or a single space is a valid ISO-8601 date/time separator.

    fromisoformat is lenient on 3.11+ and accepts an arbitrary single character between the
    date and the time (e.g. '_' or '/'), so such strings would falsely classify as temporal.
    The classifier requires the character at index 10 to be 'T' or ' ' when a time part exists.
    """

    def test_underscore_separator_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01_00:00:00"]) is None

    def test_slash_separator_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01/00:00:00"]) is None

    def test_letter_separator_returns_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01x00:00:00"]) is None

    def test_space_separator_still_accepted(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01 00:00:00"])
        assert sem is not None
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_t_separator_still_accepted(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00"])
        assert sem is not None
        assert sem.is_temporal is True


class TestIsIso8601String:
    """``is_iso8601_string`` is a fast single-value ISO-8601 date/datetime probe.

    It uses the same shape rules as the private ``_parse_iso`` classifier: it requires a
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


class TestMixedTimezoneAwareness:
    """A sample mixing tz-aware and tz-naive/date-only values is not confidently classifiable."""

    def test_aware_and_naive_return_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00"]) is None

    def test_aware_and_date_only_return_none(self) -> None:
        assert iso8601_string_semantics(["2024-01-01T00:00:00Z", "2024-06-01"]) is None

    def test_all_aware_is_tz_aware_true(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00+00:00", "2024-06-01T00:00:00Z"])
        assert sem is not None
        assert sem.is_tz_aware is True

    def test_all_naive_is_tz_aware_false(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00", "2024-06-01T12:30:00"])
        assert sem is not None
        assert sem.is_tz_aware is False

    def test_all_date_only_is_tz_aware_false(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01", "2024-06-01"])
        assert sem is not None
        assert sem.is_tz_aware is False


class TestIsoStringsHaveNoZone:
    """Offsets in ISO-8601 strings are not zones, so tz stays None."""

    def test_aware_strings_keep_unknown_zone(self) -> None:
        sem = iso8601_string_semantics(["2024-01-01T00:00:00+02:00", "2024-06-01T00:00:00Z"])
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.tz is None


class TestIsoStringsHaveNoKind:
    """ISO text is temporal but has no column kind, so an as-of join cannot take it without coercion."""

    def test_iso_strings_report_no_kind(self) -> None:
        for sample in (["2024-01-01"], ["2024-01-01T00:00:00"], ["2024-01-01T00:00:00Z"]):
            sem = iso8601_string_semantics(sample)
            assert sem is not None
            assert sem.kind is None

    def test_kind_defaults_to_none(self) -> None:
        assert ColumnSemantics(is_ordered=True, is_temporal=False).kind is None

"""Tests for the cross-engine comparison contract (epic #518, Phase 0).

These tests pin down the semantics of the comparison contract used to check
that columns from different compute engines can be safely compared or joined.
"""

import dataclasses
from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnSemantics,
    ComparisonContract,
    SemanticDimension,
    TimeValueError,
)
from tests.helpers.time_zones import keyless_ny


def test_time_value_error_is_a_value_error() -> None:
    assert issubclass(TimeValueError, ValueError)


class TestEnums:
    """SemanticDimension must exist with the exact member values from the contract."""

    def test_semantic_dimension_values(self) -> None:
        assert SemanticDimension.ORDERED.value == "ordered"
        assert SemanticDimension.TEMPORAL.value == "temporal"


class TestDataclassDefaults:
    """ColumnSemantics and ComparisonContract are frozen dataclasses."""

    def test_column_semantics_defaults(self) -> None:
        semantics = ColumnSemantics(is_ordered=True, is_temporal=False)
        assert semantics.is_tz_aware is False

    def test_column_semantics_is_frozen(self) -> None:
        semantics = ColumnSemantics(is_ordered=True, is_temporal=False)
        with pytest.raises((AttributeError, TypeError)):
            semantics.is_ordered = False  # type: ignore[misc]

    def test_contract_field_sets_are_exactly_the_live_ones(self) -> None:
        assert {f.name for f in dataclasses.fields(ComparisonContract)} == {"required"}
        assert {f.name for f in dataclasses.fields(ColumnSemantics)} == {
            "is_ordered",
            "is_temporal",
            "is_tz_aware",
            "tz",
            "kind",
            "is_integer",
        }
        assert {m.name for m in SemanticDimension} == {"ORDERED", "TEMPORAL"}

    def test_comparison_contract_is_frozen(self) -> None:
        contract = ComparisonContract(required=frozenset())
        with pytest.raises((AttributeError, TypeError)):
            contract.required = frozenset({SemanticDimension.ORDERED})  # type: ignore[misc]


class TestValidateDimensions:
    """validate() enforces the required semantic dimensions."""

    def test_ordered_required_but_missing_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        semantics = ColumnSemantics(is_ordered=False, is_temporal=False)
        with pytest.raises(ValueError) as exc_info:
            contract.validate(semantics, "event_id")
        message = str(exc_info.value)
        assert "event_id" in message
        assert "ordered" in message

    def test_temporal_required_but_missing_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        semantics = ColumnSemantics(is_ordered=False, is_temporal=False)
        with pytest.raises(TimeValueError) as exc_info:
            contract.validate(semantics, "ts")
        message = str(exc_info.value)
        assert "ts" in message
        assert "temporal" in message

    def test_all_dimensions_satisfied_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED, SemanticDimension.TEMPORAL}))
        semantics = ColumnSemantics(is_ordered=True, is_temporal=True)
        contract.validate(semantics, "ts")  # must not raise

    def test_empty_required_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset())
        semantics = ColumnSemantics(is_ordered=False, is_temporal=False)
        contract.validate(semantics, "anything")  # must not raise


class TestValidateSide:
    """The optional side label appears in messages only when provided."""

    def test_side_present_in_message_when_provided(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        semantics = ColumnSemantics(is_ordered=False, is_temporal=False)
        with pytest.raises(ValueError) as exc_info:
            contract.validate(semantics, "event_id", side="left")
        assert "left" in str(exc_info.value)

    def test_side_omitted_cleanly_when_empty(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        semantics = ColumnSemantics(is_ordered=False, is_temporal=False)
        with pytest.raises(ValueError) as exc_info:
            contract.validate(semantics, "event_id", side="")
        message = str(exc_info.value)
        assert "event_id" in message
        # An empty side must not leak placeholder artifacts into the message.
        assert "()" not in message
        assert "[]" not in message


class TestRequireCompatibleTimezone:
    """require_compatible() uses a strict naive-vs-aware timezone model."""

    def test_aware_vs_naive_mix_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=True)
        right = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=False)
        with pytest.raises(TimeValueError) as exc_info:
            contract.require_compatible(left, right, "left_ts", "right_ts")
        message = str(exc_info.value)
        assert "both naive or both aware" in message
        assert "left_ts" in message
        assert "right_ts" in message
        assert "timezone" in message.lower() or "tz" in message.lower()

    def test_naive_vs_aware_mix_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=False)
        right = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=True)
        with pytest.raises(TimeValueError):
            contract.require_compatible(left, right, "left_ts", "right_ts")

    def test_both_aware_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=True)
        right = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=True)
        contract.require_compatible(left, right, "left_ts", "right_ts")  # must not raise

    def test_both_naive_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=False)
        right = ColumnSemantics(is_ordered=False, is_temporal=True, is_tz_aware=False)
        contract.require_compatible(left, right, "left_ts", "right_ts")  # must not raise


class TestRequireCompatibleNonTemporal:
    """require_compatible() imposes no timezone checks on non-temporal columns."""

    def test_ordered_keys_return_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        left = ColumnSemantics(is_ordered=True, is_temporal=False)
        right = ColumnSemantics(is_ordered=True, is_temporal=False)
        contract.require_compatible(left, right, "left_id", "right_id")  # must not raise


def _temporal(**kwargs: Any) -> ColumnSemantics:
    return ColumnSemantics(is_ordered=False, is_temporal=True, **kwargs)


class TestColumnSemanticsZone:
    """ColumnSemantics.tz carries the zone; a given zone implies awareness."""

    def test_tz_defaults_to_none(self) -> None:
        assert _temporal().tz is None

    def test_tz_given_implies_aware(self) -> None:
        assert _temporal(tz="America/New_York").is_tz_aware is True

    def test_tz_given_overrides_explicit_naive(self) -> None:
        assert _temporal(is_tz_aware=False, tz="X").is_tz_aware is True

    def test_aware_with_unknown_zone_is_expressible(self) -> None:
        semantics = _temporal(is_tz_aware=True, tz=None)
        assert semantics.is_tz_aware is True
        assert semantics.tz is None

    def test_different_zones_stay_compatible(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        contract.require_compatible(_temporal(tz="UTC"), _temporal(tz="Asia/Kolkata"), "a", "b")

    def test_known_and_unknown_zone_stay_compatible(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        contract.require_compatible(_temporal(tz="UTC"), _temporal(is_tz_aware=True), "a", "b")

    def test_zoned_vs_naive_still_rejected(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        with pytest.raises(ValueError):
            contract.require_compatible(_temporal(tz="UTC"), _temporal(), "a", "b")

    @pytest.mark.parametrize(
        "given, expected",
        [("Etc/GMT-2", "+02:00"), ("Etc/UTC", "UTC"), ("Mars/Base", "Mars/Base")],
    )
    def test_tz_text_is_canonicalized(self, given: str, expected: str) -> None:
        assert _temporal(tz=given).tz == expected


class _ZoneAttrTz(tzinfo):
    """A pytz-like tzinfo exposing its zone name as ``zone``."""

    def __init__(self, zone: str) -> None:
        self.zone = zone

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return None


class _PytzFixedLike(tzinfo):
    """A pytz._FixedOffset-like tzinfo: no zone key, offset in ``_utcoffset``."""

    zone = None

    def __init__(self) -> None:
        self._utcoffset = timedelta(hours=5, minutes=30)

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return self._utcoffset

    def dst(self, dt: datetime | None) -> timedelta | None:
        return timedelta(0)

    def tzname(self, dt: datetime | None) -> str | None:
        return None


class _PytzLocalizedLike(tzinfo):
    """A localized pytz DST zone: the ``zone`` key must win over the offset."""

    zone = "America/New_York"

    def __init__(self) -> None:
        self._utcoffset = timedelta(hours=-5)

    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return self._utcoffset

    def dst(self, dt: datetime | None) -> timedelta | None:
        return timedelta(0)

    def tzname(self, dt: datetime | None) -> str | None:
        return None


class _OddTz(tzinfo):
    def utcoffset(self, dt: datetime | None) -> timedelta | None:
        return None

    def dst(self, dt: datetime | None) -> timedelta | None:
        return None

    def tzname(self, dt: datetime | None) -> str | None:
        return None

    def __str__(self) -> str:
        return "odd-zone"


class _BareTz(tzinfo):
    """A tzinfo that overrides neither tzname nor utcoffset."""


def _dateutil_tzoffset(seconds: int) -> tzinfo:
    tz = pytest.importorskip("dateutil.tz")
    result: tzinfo = tz.tzoffset(None, seconds)
    return result


class TestZoneName:
    """zone_name spells a tzinfo as an IANA key, UTC, a fixed offset or its str."""

    @pytest.mark.parametrize(
        "tz, expected",
        [
            (ZoneInfo("America/New_York"), "America/New_York"),
            (ZoneInfo("Europe/Berlin"), "Europe/Berlin"),
            (UTC, "UTC"),
            (timezone(timedelta(hours=5, minutes=30)), "+05:30"),
            (timezone(timedelta(hours=-8)), "-08:00"),
            (ZoneInfo("UTC"), "UTC"),
            (ZoneInfo("Etc/UTC"), "UTC"),
            (ZoneInfo("GMT"), "UTC"),
            (timezone(timedelta(0), "GMT"), "UTC"),
            (ZoneInfo("Etc/GMT-2"), "+02:00"),
            (ZoneInfo("Etc/GMT+5"), "-05:00"),
            ("Etc/GMT-2", "+02:00"),
            ("+0530", "+05:30"),
            ("-0530", "-05:30"),
            ("+00:00", "UTC"),
            ("Etc/UTC", "UTC"),
            ("America/New_York", "America/New_York"),
            (_ZoneAttrTz("Etc/GMT-2"), "+02:00"),
            (_PytzFixedLike(), "+05:30"),
            (_PytzLocalizedLike(), "America/New_York"),
        ],
    )
    def test_zone_name(self, tz: tzinfo | str, expected: str) -> None:
        from mloda.core.abstract_plugins.components.contract.comparison_contract import zone_name

        assert zone_name(tz) == expected

    def test_zone_name_utc_does_not_need_the_tz_database(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mloda.core.abstract_plugins.components.contract import comparison_contract

        monkeypatch.setattr(comparison_contract, "_known_zones", lambda: frozenset())

        assert comparison_contract.zone_name("UTC") == "UTC"

    @pytest.mark.parametrize(
        "make, expected",
        [
            (lambda t: t.tzutc(), "UTC"),
            (lambda t: t.gettz("America/New_York"), "America/New_York"),
            (lambda t: t.gettz("Etc/GMT-2"), "+02:00"),
            (lambda t: t.gettz("Etc/UTC"), "UTC"),
            (lambda t: t.tzoffset(None, 7200), "+02:00"),
            (lambda t: t.tzoffset("CET", 3600), "+01:00"),
        ],
        ids=["tzutc", "gettz_ny", "gettz_gmt_minus_2", "gettz_etc_utc", "tzoffset_7200", "tzoffset_cet"],
    )
    def test_dateutil_zones(self, make: Callable[[Any], tzinfo], expected: str) -> None:
        tz = pytest.importorskip("dateutil.tz")
        from mloda.core.abstract_plugins.components.contract.comparison_contract import zone_name

        assert zone_name(make(tz)) == expected

    @pytest.mark.parametrize(
        "make, name",
        [
            (lambda: timezone(-timedelta(hours=5, minutes=30, seconds=30)), "-05:30"),
            (lambda: _OddTz(), "odd-zone"),
            (lambda: _dateutil_tzoffset(3601), "tzoffset"),
            (lambda: keyless_ny(), "ZoneInfo"),
            (lambda: "Mars/Base", "Mars/Base"),
            (lambda: _BareTz(), "_BareTz"),  # type: ignore[abstract]
            (lambda: "+25:00", "+25:00"),
            (lambda: "+05:75", "+05:75"),
        ],
        ids=[
            "sub_minute",
            "odd_tz",
            "dateutil_sub_minute",
            "keyless_zoneinfo",
            "unknown_text",
            "bare_tzinfo",
            "offset_hours_out_of_range",
            "offset_minutes_out_of_range",
        ],
    )
    def test_unnameable_raises(self, make: Callable[[], tzinfo | str], name: str) -> None:
        from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError, zone_name

        with pytest.raises(TimeValueError) as exc_info:
            zone_name(make(), " in column 'ts'")
        assert name in str(exc_info.value)
        assert " in column 'ts'" in str(exc_info.value)

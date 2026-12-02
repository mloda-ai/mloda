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
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
    SemanticDimension,
    TimeKind,
    TimeUnit,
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
        semantics = ColumnSemantics(ColumnKind.NUMBER)
        assert semantics.unit is None
        assert semantics.zone is None
        assert semantics.is_integer is False
        assert semantics.is_tz_aware is False

    def test_column_semantics_is_frozen(self) -> None:
        semantics = ColumnSemantics(ColumnKind.NUMBER)
        with pytest.raises((AttributeError, TypeError)):
            semantics.kind = ColumnKind.TEXT  # type: ignore[misc]

    def test_contract_field_sets_are_exactly_the_live_ones(self) -> None:
        assert {f.name for f in dataclasses.fields(ComparisonContract)} == {"required"}
        assert {f.name for f in dataclasses.fields(ColumnSemantics)} == {"kind", "unit", "zone", "is_integer"}
        assert {m.name for m in SemanticDimension} == {"ORDERED", "TEMPORAL"}

    def test_comparison_contract_is_frozen(self) -> None:
        contract = ComparisonContract(required=frozenset())
        with pytest.raises((AttributeError, TypeError)):
            contract.required = frozenset({SemanticDimension.ORDERED})  # type: ignore[misc]


class TestValidateDimensions:
    """validate() enforces the required semantic dimensions."""

    def test_ordered_required_but_missing_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        semantics = ColumnSemantics(ColumnKind.TEXT)
        with pytest.raises(ValueError) as exc_info:
            contract.validate(semantics, "event_id")
        message = str(exc_info.value)
        assert "event_id" in message
        assert "ordered" in message

    def test_temporal_required_but_missing_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        semantics = ColumnSemantics(ColumnKind.NUMBER)
        with pytest.raises(TimeValueError) as exc_info:
            contract.validate(semantics, "ts")
        message = str(exc_info.value)
        assert "ts" in message
        assert "temporal" in message

    def test_all_dimensions_satisfied_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED, SemanticDimension.TEMPORAL}))
        semantics = ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)
        contract.validate(semantics, "ts")  # must not raise

    def test_empty_required_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset())
        semantics = ColumnSemantics(ColumnKind.TEXT)
        contract.validate(semantics, "anything")  # must not raise


class TestValidateSide:
    """The optional side label appears in messages only when provided."""

    def test_side_present_in_message_when_provided(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        semantics = ColumnSemantics(ColumnKind.TEXT)
        with pytest.raises(ValueError) as exc_info:
            contract.validate(semantics, "event_id", side="left")
        assert "left" in str(exc_info.value)

    def test_side_omitted_cleanly_when_empty(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        semantics = ColumnSemantics(ColumnKind.TEXT)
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
        left = ColumnSemantics(ColumnKind.INSTANT)
        right = ColumnSemantics(ColumnKind.WALL_TIME)
        with pytest.raises(TimeValueError) as exc_info:
            contract.require_compatible(left, right, "left_ts", "right_ts")
        message = str(exc_info.value)
        assert "both naive or both aware" in message
        assert "left_ts" in message
        assert "right_ts" in message
        assert "timezone" in message.lower() or "tz" in message.lower()

    def test_naive_vs_aware_mix_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(ColumnKind.WALL_TIME)
        right = ColumnSemantics(ColumnKind.INSTANT)
        with pytest.raises(TimeValueError):
            contract.require_compatible(left, right, "left_ts", "right_ts")

    def test_both_aware_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(ColumnKind.INSTANT)
        right = ColumnSemantics(ColumnKind.INSTANT)
        contract.require_compatible(left, right, "left_ts", "right_ts")  # must not raise

    def test_both_naive_returns_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        left = ColumnSemantics(ColumnKind.WALL_TIME)
        right = ColumnSemantics(ColumnKind.WALL_TIME)
        contract.require_compatible(left, right, "left_ts", "right_ts")  # must not raise

    def test_date_vs_instant_raises(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        with pytest.raises(TimeValueError, match="both naive or both aware"):
            contract.require_compatible(ColumnSemantics(ColumnKind.DATE), ColumnSemantics(ColumnKind.INSTANT), "a", "b")

    @pytest.mark.parametrize(
        "left, right",
        [(ColumnKind.DATE, ColumnKind.WALL_TIME), (ColumnKind.WALL_TIME, ColumnKind.DATE)],
        ids=["date_vs_wall_time", "wall_time_vs_date"],
    )
    def test_date_vs_wall_time_raises(self, left: ColumnKind, right: ColumnKind) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        with pytest.raises(TimeValueError, match="date") as exc_info:
            contract.require_compatible(ColumnSemantics(left), ColumnSemantics(right), "left_d", "right_t")
        message = str(exc_info.value)
        assert "left_d" in message
        assert "right_t" in message
        assert "timestamp" in message

    @pytest.mark.parametrize("other", [ColumnKind.DATE, ColumnKind.TIME_OF_DAY, ColumnKind.DURATION])
    def test_date_vs_non_timestamp_passes(self, other: ColumnKind) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        contract.require_compatible(ColumnSemantics(ColumnKind.DATE), ColumnSemantics(other), "a", "b")


class TestRequireCompatibleNonTemporal:
    """require_compatible() imposes no timezone checks on non-temporal columns."""

    def test_ordered_keys_return_none(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.ORDERED}))
        left = ColumnSemantics(ColumnKind.NUMBER)
        right = ColumnSemantics(ColumnKind.NUMBER)
        contract.require_compatible(left, right, "left_id", "right_id")  # must not raise


def _instant(**kwargs: Any) -> ColumnSemantics:
    return ColumnSemantics(ColumnKind.INSTANT, **kwargs)


# kind -> (is_tz_aware, is_temporal, is_point_in_time, is_asof_key, is_ordered)
_DERIVED: dict[ColumnKind, tuple[bool, bool, bool, bool, bool]] = {
    ColumnKind.INSTANT: (True, True, True, True, True),
    ColumnKind.WALL_TIME: (False, True, True, True, True),
    ColumnKind.DATE: (False, True, True, True, True),
    ColumnKind.TIME_OF_DAY: (False, True, False, False, True),
    ColumnKind.DURATION: (False, True, False, True, True),
    ColumnKind.NUMBER: (False, False, False, True, True),
    ColumnKind.TEXT: (False, False, False, False, False),
    ColumnKind.BOOLEAN: (False, False, False, False, False),
    ColumnKind.OTHER: (False, False, False, False, False),
}


class TestColumnKind:
    """The nine kinds, their readable values and the properties derived from each."""

    def test_kind_values(self) -> None:
        assert {k.name: k.value for k in ColumnKind} == {
            "INSTANT": "instant",
            "WALL_TIME": "wall time",
            "DATE": "date",
            "TIME_OF_DAY": "time of day",
            "DURATION": "duration",
            "NUMBER": "number",
            "TEXT": "text",
            "BOOLEAN": "boolean",
            "OTHER": "other",
        }

    def test_every_kind_has_an_expected_row(self) -> None:
        assert set(_DERIVED) == set(ColumnKind)

    @pytest.mark.parametrize("kind", list(ColumnKind), ids=lambda k: k.name)
    def test_derived_properties(self, kind: ColumnKind) -> None:
        semantics = ColumnSemantics(kind)
        assert (
            semantics.is_tz_aware,
            semantics.is_temporal,
            semantics.is_point_in_time,
            semantics.is_asof_key,
            semantics.is_ordered,
        ) == _DERIVED[kind]

    def test_from_time_kind_covers_exactly_the_temporal_kinds(self) -> None:
        mapped = {ColumnKind.from_time_kind(k) for k in TimeKind}
        assert mapped == {k for k in ColumnKind if ColumnSemantics(k).is_temporal}
        assert len(mapped) == len(TimeKind)


class TestColumnSemanticsValidation:
    """__post_init__ rejects a zone, unit or is_integer on a kind that cannot carry it."""

    @pytest.mark.parametrize("kind", [k for k in ColumnKind if k is not ColumnKind.INSTANT], ids=lambda k: k.name)
    def test_zone_only_on_instant(self, kind: ColumnKind) -> None:
        with pytest.raises(ValueError):
            ColumnSemantics(kind, zone="UTC")

    @pytest.mark.parametrize("kind", [k for k in ColumnKind if k is not ColumnKind.NUMBER], ids=lambda k: k.name)
    def test_is_integer_only_on_number(self, kind: ColumnKind) -> None:
        with pytest.raises(ValueError):
            ColumnSemantics(kind, is_integer=True)

    @pytest.mark.parametrize(
        "kind",
        [ColumnKind.DATE, ColumnKind.NUMBER, ColumnKind.TEXT, ColumnKind.BOOLEAN, ColumnKind.OTHER],
        ids=lambda k: k.name,
    )
    def test_unit_rejected_on_kinds_without_one(self, kind: ColumnKind) -> None:
        with pytest.raises(ValueError, match="Invalid unit 'us'"):
            ColumnSemantics(kind, unit=TimeUnit.MICROSECOND)

    @pytest.mark.parametrize(
        "kind",
        [ColumnKind.INSTANT, ColumnKind.WALL_TIME, ColumnKind.TIME_OF_DAY, ColumnKind.DURATION],
        ids=lambda k: k.name,
    )
    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns", *TimeUnit], ids=str)
    def test_unit_accepted_where_meaningful(self, kind: ColumnKind, unit: str | TimeUnit) -> None:
        assert ColumnSemantics(kind, unit=unit).unit is TimeUnit(unit)  # type: ignore[arg-type]

    @pytest.mark.parametrize("unit", ["m", "day", "", "US", 5, [1]])
    def test_unknown_unit_rejected(self, unit: Any) -> None:
        with pytest.raises(ValueError, match="Invalid unit"):
            ColumnSemantics(ColumnKind.INSTANT, unit=unit)

    def test_integer_number_accepted(self) -> None:
        assert ColumnSemantics(ColumnKind.NUMBER, is_integer=True).is_integer is True


class TestColumnSemanticsZone:
    """ColumnSemantics.zone carries the zone of an INSTANT; None means unknown."""

    def test_zone_defaults_to_none(self) -> None:
        assert _instant().zone is None

    def test_zone_given_is_aware(self) -> None:
        assert _instant(zone="America/New_York").is_tz_aware is True

    def test_instant_with_unknown_zone_is_aware(self) -> None:
        semantics = _instant(zone=None)
        assert semantics.is_tz_aware is True
        assert semantics.zone is None

    def test_different_zones_stay_compatible(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        contract.require_compatible(_instant(zone="UTC"), _instant(zone="Asia/Kolkata"), "a", "b")

    def test_known_and_unknown_zone_stay_compatible(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        contract.require_compatible(_instant(zone="UTC"), _instant(), "a", "b")

    def test_zoned_vs_naive_still_rejected(self) -> None:
        contract = ComparisonContract(required=frozenset({SemanticDimension.TEMPORAL}))
        with pytest.raises(ValueError):
            contract.require_compatible(_instant(zone="UTC"), ColumnSemantics(ColumnKind.WALL_TIME), "a", "b")

    @pytest.mark.parametrize(
        "given, expected",
        [("Etc/GMT-2", "+02:00"), ("Etc/UTC", "UTC"), ("Mars/Base", "Mars/Base")],
    )
    def test_zone_text_is_canonicalized(self, given: str, expected: str) -> None:
        assert _instant(zone=given).zone == expected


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

    def test_zone_name_utc_does_not_need_the_tz_database(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mloda.core.abstract_plugins.components.contract import comparison_contract

        monkeypatch.setattr(comparison_contract, "_known_zones", lambda: frozenset())

        assert comparison_contract.zone_name("UTC") == "UTC"
        with pytest.raises(TimeValueError, match="pip install tzdata"):
            comparison_contract.zone_name("Etc/UTC")
        with pytest.raises(TimeValueError, match="pip install tzdata"):
            comparison_contract.zone_name("GMT")
        with pytest.raises(TimeValueError, match="pip install tzdata"):
            comparison_contract.zone_name(ZoneInfo("Europe/Berlin"))
        with pytest.raises(TimeValueError) as exc_info:
            comparison_contract.zone_name(timezone(timedelta(seconds=30)))
        assert "tzdata" not in str(exc_info.value)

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
        assert "tzdata" not in str(exc_info.value)

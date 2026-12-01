"""Tests for the python_dict column-semantics introspector.

python_dict carries no schema: ordered is inferred from all values, temporal and timezone from
the first non-null value.
"""

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_merge_engine import (
    PythonDictMergeEngine,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_type_semantics import (
    column_semantics,
)
from tests.helpers.time_zones import MyZone

SEMANTICS_ENTRY_POINTS = [
    pytest.param(PythonDictMergeEngine()._column_semantics, id="merge_engine"),
    pytest.param(column_semantics, id="column_semantics"),
]

ORDERED_TEMPORAL_CASES = [
    pytest.param(["2024-01-01T00:00:00", "2024-06-01T12:30:00"], False, True, id="iso_text"),
    pytest.param([1, "a"], False, False, id="int_then_str"),
    pytest.param([datetime(2021, 1, 1), "a"], False, True, id="datetime_then_str"),
    pytest.param(["2024-01-01T00:00:00", 1], False, False, id="iso_text_then_int"),
    pytest.param([True, False], False, False, id="bool"),
    pytest.param([timedelta(days=1)], True, False, id="timedelta"),
    pytest.param([], True, False, id="empty"),
    pytest.param([None, None], True, False, id="all_none"),
]


@pytest.mark.parametrize("entry_point", SEMANTICS_ENTRY_POINTS)
@pytest.mark.parametrize("values,expected_is_ordered,expected_is_temporal", ORDERED_TEMPORAL_CASES)
def test_ordered_and_temporal_matrix(
    entry_point: Callable[[dict[str, list[Any]], str], ColumnSemantics],
    values: list[Any],
    expected_is_ordered: bool,
    expected_is_temporal: bool,
) -> None:
    sem = entry_point({"c": values}, "c")
    assert sem.is_ordered is expected_is_ordered
    assert sem.is_temporal is expected_is_temporal


class TestPythonDictColumnSemantics:
    def data(self) -> dict[str, list[Any]]:
        return {
            "ts_naive": [datetime(2021, 1, 1), datetime(2021, 1, 2)],
            "ts_aware": [
                datetime(2021, 1, 1, tzinfo=UTC),
                datetime(2021, 1, 2, tzinfo=UTC),
            ],
            "num": [1, 2],
            "s": ["a", "b"],
        }

    def test_ts_naive(self) -> None:
        sem = column_semantics(self.data(), "ts_naive")
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is False

    def test_ts_aware(self) -> None:
        sem = column_semantics(self.data(), "ts_aware")
        assert sem.is_ordered is True
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_num(self) -> None:
        sem = column_semantics(self.data(), "num")
        assert sem.is_ordered is True
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False

    def test_s(self) -> None:
        sem = column_semantics(self.data(), "s")
        assert sem.is_ordered is False
        assert sem.is_temporal is False
        assert sem.is_tz_aware is False


class TestPythonDictIso8601StringColumns:
    """ISO-8601 string columns must be value-inspected and classified as temporal.

    python_dict carries no schema, so a column of ISO-8601 datetime STRINGS looks
    non-temporal under first-value type inference. Value-inspection must classify
    these as temporal with the correct timezone awareness.
    """

    def test_naive_iso_datetime_strings_are_temporal(self) -> None:
        data: dict[str, list[Any]] = {"ts": ["2024-01-01T00:00:00", "2024-06-01T12:30:00"]}
        sem = column_semantics(data, "ts")
        assert isinstance(sem, ColumnSemantics)
        assert sem.is_temporal is True
        assert sem.is_ordered is False
        assert sem.is_tz_aware is False

    def test_offset_iso_datetime_strings_are_tz_aware(self) -> None:
        data: dict[str, list[Any]] = {"ts": ["2024-01-01T00:00:00+00:00", "2024-06-01T12:30:00+00:00"]}
        sem = column_semantics(data, "ts")
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True

    def test_z_suffix_iso_datetime_strings_are_tz_aware(self) -> None:
        data: dict[str, list[Any]] = {"ts": ["2024-01-01T00:00:00Z", "2024-06-01T12:30:00Z"]}
        sem = column_semantics(data, "ts")
        assert sem.is_temporal is True
        assert sem.is_tz_aware is True


class TestPythonDictZone:
    """tz is the zone of the first non-null aware value."""

    def test_zoneinfo_key(self) -> None:
        data: dict[str, list[Any]] = {"ts": [None, datetime(2021, 1, 1, 12, tzinfo=ZoneInfo("America/New_York"))]}
        sem = column_semantics(data, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz == "America/New_York"

    def test_utc(self) -> None:
        assert column_semantics({"ts": [datetime(2021, 1, 1, tzinfo=UTC)]}, "ts").tz == "UTC"

    def test_fixed_offset(self) -> None:
        tz = timezone(timedelta(hours=5, minutes=30))
        assert column_semantics({"ts": [datetime(2021, 1, 1, tzinfo=tz)]}, "ts").tz == "+05:30"

    def test_naive_has_no_tz(self) -> None:
        assert column_semantics({"ts": [datetime(2021, 1, 1)]}, "ts").tz is None

    @pytest.mark.parametrize("entry_point", SEMANTICS_ENTRY_POINTS)
    def test_unnameable_tzinfo_is_aware_with_unknown_zone(
        self, entry_point: Callable[[dict[str, list[Any]], str], ColumnSemantics]
    ) -> None:
        sem = entry_point({"ts": [datetime(2021, 1, 1, tzinfo=MyZone())]}, "ts")
        assert sem.is_tz_aware is True
        assert sem.tz is None


@pytest.mark.parametrize("entry_point", SEMANTICS_ENTRY_POINTS)
@pytest.mark.parametrize(
    "values, kind",
    [
        pytest.param([1, 2], "numeric", id="int"),
        pytest.param([1.5, None], "numeric", id="float"),
        pytest.param([datetime(2021, 1, 1)], "timestamp", id="datetime"),
        pytest.param([datetime(2021, 1, 1, tzinfo=UTC)], "timestamp", id="aware_datetime"),
        pytest.param([date(2021, 1, 1)], "date", id="date"),
        pytest.param([timedelta(days=1)], "duration", id="timedelta"),
        pytest.param([True, False], None, id="bool"),
        pytest.param(["a", "b"], None, id="text"),
        pytest.param(["2024-01-01T00:00:00"], None, id="iso_text"),
        pytest.param([time(1, 2)], None, id="time_of_day"),
        pytest.param([], None, id="empty"),
        pytest.param([None, None], None, id="all_none"),
    ],
)
def test_kind(
    entry_point: Callable[[dict[str, list[Any]], str], ColumnSemantics], values: list[Any], kind: str | None
) -> None:
    assert entry_point({"c": values}, "c").kind == kind


@pytest.mark.parametrize("entry_point", SEMANTICS_ENTRY_POINTS)
@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param([1, 2], True, id="int"),
        pytest.param([1, None], True, id="int_with_null"),
        pytest.param([1.5, 2.5], False, id="float"),
        pytest.param([1, 1.5], False, id="mixed_int_float"),
        pytest.param([True, False], False, id="bool"),
        pytest.param([], False, id="empty"),
        pytest.param([None, None], False, id="all_none"),
    ],
)
def test_is_integer(
    entry_point: Callable[[dict[str, list[Any]], str], ColumnSemantics], values: list[Any], expected: bool
) -> None:
    assert entry_point({"c": values}, "c").is_integer is expected

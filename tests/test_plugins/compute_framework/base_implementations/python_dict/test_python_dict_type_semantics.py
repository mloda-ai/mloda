"""Failing tests for the python_dict column-semantics introspector (epic #518, Phase 1).

Defines the not-yet-implemented module-level function ``column_semantics(rows, column)``
in ``mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_type_semantics``.
Because python_dict carries no schema, the function inspects the first non-null value.
Expected to fail at import time (ModuleNotFoundError) until Green implements it.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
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

    def test_plain_strings_stay_non_temporal(self) -> None:
        data: dict[str, list[Any]] = {"s": ["a", "b"]}
        sem = column_semantics(data, "s")
        assert sem.is_temporal is False
        assert sem.is_ordered is False
        assert sem.is_tz_aware is False


class TestPythonDictDatetimeObjectRegression:
    """Real datetime objects must keep their existing schema-based classification."""

    def test_naive_datetime_objects_unchanged(self) -> None:
        data: dict[str, list[Any]] = {"ts": [datetime(2021, 1, 1), datetime(2021, 1, 2)]}
        sem = column_semantics(data, "ts")
        assert sem.is_temporal is True
        assert sem.is_ordered is True
        assert sem.is_tz_aware is False

    def test_aware_datetime_objects_unchanged(self) -> None:
        data: dict[str, list[Any]] = {
            "ts": [
                datetime(2021, 1, 1, tzinfo=UTC),
                datetime(2021, 1, 2, tzinfo=UTC),
            ]
        }
        sem = column_semantics(data, "ts")
        assert sem.is_temporal is True
        assert sem.is_ordered is True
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

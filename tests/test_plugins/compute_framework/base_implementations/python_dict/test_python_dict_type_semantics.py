"""Tests for the python_dict column-semantics introspector.

python_dict carries no schema: the kind is inferred from all non-null values, the zone from
the first aware value. ISO-8601 text is TEXT; a mixed column is OTHER.
"""

from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_type_semantics import (
    column_semantics,
)
from tests.helpers.time_zones import MyZone


@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param([datetime(2021, 1, 1), "a"], ColumnSemantics(ColumnKind.OTHER), id="datetime_then_str"),
        pytest.param(["2024-01-01T00:00:00", 1], ColumnSemantics(ColumnKind.OTHER), id="iso_text_then_int"),
        pytest.param([1, None], ColumnSemantics(ColumnKind.NUMBER, is_integer=True), id="int_with_null"),
        pytest.param([1.5, None], ColumnSemantics(ColumnKind.NUMBER), id="float_with_null"),
        pytest.param([date(2021, 1, 1)], ColumnSemantics(ColumnKind.DATE), id="date"),
    ],
)
def test_semantics_matrix(values: list[Any], expected: ColumnSemantics | None) -> None:
    assert column_semantics({"c": values}, "c") == expected


class TestPythonDictColumnSemantics:
    def test_missing_column_has_nothing_to_classify(self) -> None:
        assert column_semantics({"num": [1, 2]}, "absent") is None


class TestPythonDictIso8601StringColumns:
    """ISO-8601 string columns are TEXT: python_dict has no awareness guard for them."""

    @pytest.mark.parametrize(
        "values",
        [
            ["2024-01-01T00:00:00", "2024-06-01T12:30:00"],
            ["2024-01-01T00:00:00+00:00", "2024-06-01T12:30:00+00:00"],
            ["2024-01-01T00:00:00Z", "2024-06-01T12:30:00Z"],
        ],
        ids=["naive", "offset", "z_suffix"],
    )
    def test_iso_strings_are_text(self, values: list[str]) -> None:
        sem = column_semantics({"ts": values}, "ts")
        assert sem == ColumnSemantics(ColumnKind.TEXT)
        assert sem is not None
        assert sem.is_temporal is False


class TestPythonDictZone:
    """zone is the zone of the first non-null aware value."""

    def test_zoneinfo_key(self) -> None:
        data: dict[str, list[Any]] = {"ts": [None, datetime(2021, 1, 1, 12, tzinfo=ZoneInfo("America/New_York"))]}
        sem = column_semantics(data, "ts")
        assert sem is not None
        assert sem.is_tz_aware is True
        assert sem.zone == "America/New_York"

    def test_utc(self) -> None:
        sem = column_semantics({"ts": [datetime(2021, 1, 1, tzinfo=UTC)]}, "ts")
        assert sem is not None
        assert sem.zone == "UTC"

    def test_fixed_offset(self) -> None:
        tz = timezone(timedelta(hours=5, minutes=30))
        sem = column_semantics({"ts": [datetime(2021, 1, 1, tzinfo=tz)]}, "ts")
        assert sem is not None
        assert sem.zone == "+05:30"

    def test_naive_has_no_zone(self) -> None:
        sem = column_semantics({"ts": [datetime(2021, 1, 1)]}, "ts")
        assert sem is not None
        assert sem.zone is None

    def test_unnameable_tzinfo_is_instant_with_unknown_zone(self) -> None:
        sem = column_semantics({"ts": [datetime(2021, 1, 1, tzinfo=MyZone())]}, "ts")
        assert sem is not None
        assert sem.kind is ColumnKind.INSTANT
        assert sem.zone is None

"""Unit tests for value_set, the shared helper that builds typed pyarrow value sets for is_in."""

from collections.abc import Iterator
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_value_set import value_set


class TestPyArrowValueSet:
    def test_non_empty_values_keep_inferred_type(self) -> None:
        result = value_set(pa.array([1, 2, 3], type=pa.int32()), [1, 2])
        assert result.type == pa.int64()
        assert result.to_pylist() == [1, 2]

    def test_empty_values_take_column_type(self) -> None:
        result = value_set(pa.array([1, 2, 3], type=pa.int32()), [])
        assert result.type == pa.int32()
        assert result.to_pylist() == []

    def test_all_none_values_take_column_type(self) -> None:
        result = value_set(pa.array(["a", "b"], type=pa.string()), [None, None])
        assert result.type == pa.string()
        assert result.to_pylist() == [None, None]

    def test_dictionary_column_yields_value_type(self) -> None:
        column = pa.array(["a", "b", "a"]).dictionary_encode()
        result = value_set(column, [])
        assert result.type == pa.string()

    def test_naive_and_aware_values_raise(self) -> None:
        values = [datetime(2023, 3, 11, 12, 0), datetime(2023, 3, 11, 12, 0, tzinfo=UTC)]
        with pytest.raises(ValueError, match="naive and aware"):
            value_set(pa.array([1], type=pa.timestamp("us", tz="UTC")), values)

    def test_time_and_non_time_values_raise(self) -> None:
        with pytest.raises(ValueError, match="Time cells cannot be mixed"):
            value_set(pa.array([1], type=pa.timestamp("us", tz="UTC")), [datetime(2023, 3, 11, 12, 0), 3])

    @pytest.mark.parametrize(
        "value, matches",
        [
            (datetime(2023, 3, 11, 12, 0, 5, tzinfo=UTC), True),
            (datetime(2023, 3, 11, 12, 0, 5, 1, tzinfo=UTC), False),
            (pd.Timestamp("2023-03-11 12:00:05.000000001", tz="UTC"), False),
        ],
        ids=["exact", "microseconds", "nanoseconds"],
    )
    def test_aware_seconds_column_matches_exactly_without_truncating(self, value: Any, matches: bool) -> None:
        column = pa.array([datetime(2023, 3, 11, 12, 0, 5, tzinfo=UTC)], type=pa.timestamp("s", tz="UTC"))
        found = pc.is_in(column, value_set=value_set(column, [value]))
        assert found.to_pylist() == [matches]

    @pytest.mark.parametrize(
        "unit, value, matches",
        [
            ("ns", pd.Timestamp("2023-03-11 12:00:05.000000001", tz="UTC"), True),
            ("us", pd.Timestamp("2023-03-11 12:00:05.000000001", tz="UTC"), False),
            ("us", pd.Timestamp("2023-03-11 12:00:05.000001", tz="UTC"), True),
        ],
        ids=["ns_column_ns_value", "us_column_ns_value", "us_column_whole_microsecond_value"],
    )
    def test_aware_column_matches_by_unit(self, unit: str, value: Any, matches: bool) -> None:
        column = pa.array([value.value], type=pa.int64()).cast(pa.timestamp("ns", tz="UTC"))
        column = column.cast(pa.timestamp(unit, tz="UTC"), safe=False)
        found = pc.is_in(column, value_set=value_set(column, [value]))
        assert found.to_pylist() == [matches]

    @pytest.mark.parametrize("column_type", [pa.date32(), pa.date64()], ids=["date32", "date64"])
    @pytest.mark.parametrize(
        "value, matches",
        [
            (date(2023, 3, 11), True),
            (datetime(2023, 3, 11, 12, 0, 5), False),
            (datetime(2023, 3, 11), False),
            (pd.Timestamp("2023-03-11 12:00:05"), False),
            (np.datetime64("2023-03-11T12:00:05", "s"), False),
        ],
        ids=["date", "datetime", "midnight_datetime", "pd_timestamp", "np_datetime64"],
    )
    def test_date_column_matches_dates_only(self, column_type: pa.DataType, value: Any, matches: bool) -> None:
        column = pa.array([date(2023, 3, 11)], type=column_type)
        found = pc.is_in(column, value_set=value_set(column, [value]))
        assert found.to_pylist() == [matches]

    @pytest.mark.parametrize("values", [["a", "b"], [None, None]], ids=["values", "all_none"])
    def test_single_pass_iterable_is_consumed_once(self, values: list[Any]) -> None:
        pulled: list[Any] = []

        def generate() -> Iterator[Any]:
            for v in values:
                pulled.append(v)
                yield v

        result = value_set(pa.array(["x"], type=pa.string()), generate())
        assert pulled == values
        assert result.type == pa.string()
        assert result.to_pylist() == values

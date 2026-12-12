"""Tests for the shared Arrow builder and the dict entry points that use it.

PYARROW_IGNORE_TIMEZONE=1 makes plain pyarrow read an aware datetime's wall time as UTC; the
builder must give the same instants and zone with the variable unset or set.
"""

import contextlib
import importlib
import itertools
import math
import sqlite3
import time
import zoneinfo
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from datetime import time as time_of_day
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from dateutil import tz as dateutil_tz

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.provider import FeatureSet
from mloda.user import DataType, Feature
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_framework import IcebergFramework
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_value_set import value_set
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable, arrow_append_columns
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_pyarrow_transformer import (
    PythonDictPyArrowTransformer,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pyarrow import PyArrowAggregation
from mloda_plugins.feature_group.experimental.data_quality.missing_value.pyarrow import PyArrowMissingValueImputation
from mloda_plugins.feature_group.experimental.time_window.base import TimeWindowFeatureGroup
from mloda_plugins.feature_group.experimental.time_window.pyarrow import PyArrowTimeWindow
from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
from tests.helpers.time_zones import bad_zone_values
from tests.mixins.reader_feature_groups.format_file_writers import write_sqlite

NY = ZoneInfo("America/New_York")
NOON_NY = datetime(2023, 3, 11, 12, 0, tzinfo=NY)
LATER_NY = datetime(2023, 3, 13, 9, 30, tzinfo=NY)
KOLKATA = timezone(timedelta(hours=5, minutes=30))
_NAIVE = datetime(2023, 3, 11, 12, 0)
_UTC_NOON = datetime(2023, 3, 11, 12, 0, tzinfo=UTC)
_NP_NAT = np.datetime64("NaT")
_FINER_S = datetime(2024, 1, 1, 0, 0, 0, 5)
_NY_TYPE = pa.timestamp("us", tz="America/New_York")
_STRUCT_TS = pa.struct([("a", pa.timestamp("us"))])
_STAMP_N_STRUCT = pa.struct([("stamp", pa.timestamp("us", tz="UTC")), ("n", pa.int64())])
_AWARE_NAIVE_STRUCT = pa.struct([("a", pa.timestamp("us", tz="UTC")), ("b", pa.timestamp("us"))])

ENV_VALUES = pytest.mark.parametrize("ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"])


@pytest.fixture
def ignore_timezone_env(monkeypatch: pytest.MonkeyPatch, ignore_timezone: str | None) -> None:
    if ignore_timezone is None:
        monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
    else:
        monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", ignore_timezone)


def _utc(values: list[Any]) -> list[datetime | None]:
    return [None if v is None or v is pd.NaT or isinstance(v, np.generic) else v.astimezone(UTC) for v in values]


def _utc_nested(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_utc_nested(v) for v in value]
    if isinstance(value, dict):
        return {k: _utc_nested(v) for k, v in value.items()}
    if isinstance(value, (int, float, str)):
        return value
    return _utc([value])[0]


def _builders() -> Any:
    from mloda_plugins.compute_framework.base_implementations.pyarrow import arrow_build

    return arrow_build


@ENV_VALUES
@pytest.mark.usefixtures("ignore_timezone_env")
class TestArrowBuild:
    @pytest.mark.parametrize(
        "values, zone",
        [
            ([NOON_NY, None, LATER_NY], "America/New_York"),
            ((NOON_NY,), "America/New_York"),
            ([datetime(2023, 3, 11, 12, 0, tzinfo=KOLKATA)], "+05:30"),
            ([NOON_NY, pd.NaT, LATER_NY], "America/New_York"),
            ([pd.Timestamp("2023-03-11 12:00", tz="America/New_York"), pd.NaT], "America/New_York"),
            ([NOON_NY, _NP_NAT, LATER_NY], "America/New_York"),
        ],
        ids=["named_zone_list", "tuple", "fixed_offset", "nat_gap", "pandas_timestamp_nat", "np_nat_gap"],
    )
    def test_array_keeps_instants_and_zone(self, values: Any, zone: str) -> None:
        arr = _builders().arrow_array(values)
        assert arr.type == pa.timestamp("us", tz=zone)
        assert _utc(arr.to_pylist()) == _utc(list(values))

    @pytest.mark.parametrize(
        "values, want_type, explicit",
        [
            ([[NOON_NY, None, LATER_NY]], pa.list_(_NY_TYPE), False),
            ([[NOON_NY, pd.NaT, LATER_NY]], pa.list_(_NY_TYPE), False),
            ([[NOON_NY, _NP_NAT, LATER_NY]], pa.list_(_NY_TYPE), False),
            ([[NOON_NY], None], pa.list_(_NY_TYPE), False),
            ([[NOON_NY], [], None], pa.list_(_NY_TYPE), False),
            ([[[NOON_NY], None]], pa.list_(pa.list_(_NY_TYPE)), False),
            ([(NOON_NY, None)], pa.list_(_NY_TYPE), False),
            (
                [[datetime(2023, 3, 11, 12, 0, tzinfo=KOLKATA), None]],
                pa.list_(pa.timestamp("us", tz="+05:30")),
                False,
            ),
            ([[NOON_NY, None]], pa.list_(pa.timestamp("us", tz="Asia/Tokyo")), True),
            (
                [{"stamp": NOON_NY, "n": 1}, None, {"stamp": LATER_NY, "n": 2}],
                pa.struct([("stamp", _NY_TYPE), ("n", pa.int64())]),
                False,
            ),
            ([None, {"stamp": NOON_NY}], pa.struct([("stamp", _NY_TYPE)]), False),
            (
                [{"stamp": NOON_NY}, {"stamp": None}, {"stamp": pd.NaT}, {"stamp": _NP_NAT}],
                pa.struct([("stamp", _NY_TYPE)]),
                False,
            ),
            (
                [{"stamp": NOON_NY, "other": None}],
                pa.struct([("stamp", _NY_TYPE), ("other", pa.null())]),
                False,
            ),
            (
                [{"stamp": NOON_NY, "other": datetime(2023, 3, 11, 12, 0, tzinfo=KOLKATA)}],
                pa.struct([("stamp", _NY_TYPE), ("other", pa.timestamp("us", tz="+05:30"))]),
                False,
            ),
            ([[{"stamp": NOON_NY}, {"stamp": None}]], pa.list_(pa.struct([("stamp", _NY_TYPE)])), False),
            ([{"stamps": [NOON_NY, None]}], pa.struct([("stamps", pa.list_(_NY_TYPE))]), False),
            ([{"s": {"stamp": NOON_NY}}], pa.struct([("s", pa.struct([("stamp", _NY_TYPE)]))]), False),
            (
                [{"stamp": NOON_NY}, {"stamp": datetime(2023, 3, 11, 12, 0, tzinfo=KOLKATA)}],
                pa.struct([("stamp", pa.timestamp("us", tz="Asia/Tokyo"))]),
                True,
            ),
            ([[(1, NOON_NY)], [(2, LATER_NY)]], pa.map_(pa.int64(), _NY_TYPE), True),
            ([[(1, NOON_NY), (2, pd.NaT)]], pa.map_(pa.int64(), _NY_TYPE), True),
            ([[[(1, NOON_NY), (2, pd.NaT)]], None], pa.large_list(pa.map_(pa.int64(), _NY_TYPE)), True),
        ],
        ids=[
            "none_gap",
            "nat_gap",
            "np_nat_gap",
            "none_row",
            "empty_inner",
            "deep_null_sublist",
            "tuple",
            "offset",
            "typed",
            "struct_sibling_and_none_row",
            "struct_leading_none",
            "struct_field_gaps",
            "struct_sibling_all_gaps",
            "struct_two_zones",
            "list_of_struct",
            "struct_of_list",
            "struct_in_struct",
            "struct_typed_mixed_zones",
            "map_tuple_pairs",
            "map_tuple_pairs_nat",
            "large_list_of_map_tuple_pairs",
        ],
    )
    def test_nested_array_keeps_instants_and_zone(self, values: Any, want_type: pa.DataType, explicit: bool) -> None:
        arr = _builders().arrow_array(values, type=want_type) if explicit else _builders().arrow_array(values)
        assert arr.type == want_type
        assert _utc_nested(arr.to_pylist()) == _utc_nested(values)

    @pytest.mark.parametrize(
        "values, want_type, want",
        [
            ([{1: NOON_NY}, {2: LATER_NY}], pa.map_(pa.int64(), _NY_TYPE), [[(1, NOON_NY)], [(2, LATER_NY)]]),
            ([{NOON_NY: 1}, {LATER_NY: 2}], pa.map_(_NY_TYPE, pa.int64()), [[(NOON_NY, 1)], [(LATER_NY, 2)]]),
            (
                [(NOON_NY, 1), None, (LATER_NY, 2)],
                _STAMP_N_STRUCT,
                [{"stamp": NOON_NY, "n": 1}, None, {"stamp": LATER_NY, "n": 2}],
            ),
            (
                [[(NOON_NY, 1), (LATER_NY, 2)]],
                pa.list_(_STAMP_N_STRUCT),
                [[{"stamp": NOON_NY, "n": 1}, {"stamp": LATER_NY, "n": 2}]],
            ),
        ],
        ids=["datetime_values", "datetime_keys", "struct_tuple_cells", "list_of_struct_tuple_cells"],
    )
    def test_explicit_type_cells_keep_instants(self, values: Any, want_type: pa.DataType, want: Any) -> None:
        arr = _builders().arrow_array(values, type=want_type)
        assert arr.type == want_type
        assert _utc_nested(arr.to_pylist()) == _utc_nested(want)

    @pytest.mark.usefixtures("new_york_local")
    @pytest.mark.parametrize(
        "values, given_type, want_type",
        [
            ([{"a": NOON_NY, "b": _NAIVE}], _AWARE_NAIVE_STRUCT, _AWARE_NAIVE_STRUCT),
            ([(NOON_NY, _NAIVE)], _AWARE_NAIVE_STRUCT, _AWARE_NAIVE_STRUCT),
            (
                [{"a": NOON_NY, "b": _NAIVE}],
                None,
                pa.struct([("a", _NY_TYPE), ("b", pa.timestamp("us"))]),
            ),
        ],
        ids=["dict_cells_typed", "tuple_cells_typed", "dict_cells_inferred"],
    )
    def test_struct_naive_sibling_field_keeps_wall_time(
        self, values: Any, given_type: pa.DataType | None, want_type: pa.DataType
    ) -> None:
        arr = (
            _builders().arrow_array(values) if given_type is None else _builders().arrow_array(values, type=given_type)
        )
        assert arr.type == want_type
        row = arr.to_pylist()[0]
        assert row["b"] == _NAIVE
        assert row["b"].tzinfo is None
        assert row["a"].astimezone(UTC) == NOON_NY.astimezone(UTC)

    def test_table_struct_aware_ns_field_beside_naive_us_field(self) -> None:
        stamp = pd.Timestamp("2024-01-01 12:00:00.123456789", tz="America/New_York")
        table = _builders().arrow_table({"t": [{"a": stamp, "b": _NAIVE}]})
        assert table.schema.field("t").type == pa.struct(
            [("a", pa.timestamp("ns", tz="America/New_York")), ("b", pa.timestamp("us"))]
        )
        column = table.column("t").combine_chunks()
        assert column.field("a").cast(pa.int64()).to_pylist() == [stamp.value]
        assert column.field("b").to_pylist() == [_NAIVE]

    def test_struct_missing_key_reads_back_as_null(self) -> None:
        arr = _builders().arrow_array([{"stamp": NOON_NY, "n": 1}, {"n": 2}])
        assert arr.type == pa.struct([("stamp", _NY_TYPE), ("n", pa.int64())])
        want = [{"stamp": NOON_NY, "n": 1}, {"stamp": None, "n": 2}]
        assert _utc_nested(arr.to_pylist()) == _utc_nested(want)

    @pytest.mark.parametrize(
        "values, target, error",
        [
            ([[NOON_NY], [[NOON_NY]]], None, pa.ArrowInvalid),
            ([[NOON_NY], NOON_NY], None, pa.ArrowInvalid),
            ([5], pa.list_(pa.timestamp("s")), pa.ArrowTypeError),
            ([{"a": 1}], pa.list_(pa.timestamp("s")), pa.ArrowTypeError),
            (["x"], pa.struct([("a", pa.timestamp("s"))]), pa.ArrowTypeError),
            ([5], pa.map_(pa.int64(), pa.timestamp("s")), pa.ArrowTypeError),
            ([2**63], None, OverflowError),
        ],
        ids=[
            "ragged_depth",
            "scalar_and_list",
            "int_for_list",
            "dict_for_list",
            "string_for_struct",
            "int_for_map",
            "int_past_int64",
        ],
    )
    def test_unnamed_build_keeps_the_raw_arrow_error(
        self, values: list[Any], target: pa.DataType | None, error: type[Exception]
    ) -> None:
        with pytest.raises(error):
            _builders().arrow_array(values, target)

    @pytest.mark.parametrize(
        "values, message",
        [
            ([datetime(2024, 1, 1), 3], "Time cells cannot be mixed"),
            ([{"a": datetime(2024, 1, 1)}, {"a": 3}], "Field 'a': time cells cannot be mixed"),
        ],
        ids=["flat", "struct_field"],
    )
    def test_unnamed_time_and_non_time_cells_raise_the_unprefixed_rule(self, values: list[Any], message: str) -> None:
        with pytest.raises(TimeValueError, match=message):
            _builders().arrow_array(values)

    @pytest.mark.parametrize("values", [[NOON_NY], [NOON_NY, pd.NaT]], ids=["no_gap", "nat_gap"])
    def test_explicit_type_wins(self, values: list[Any]) -> None:
        target = pa.timestamp("us", tz="Asia/Tokyo")
        arr = _builders().arrow_array(values, type=target)
        assert arr.type == target
        assert _utc(arr.to_pylist()) == _utc(values)

    def test_explicit_type_keeps_a_time_and_non_time_mix_building(self) -> None:
        arr = _builders().arrow_array([datetime(2024, 1, 1), 3], type=pa.timestamp("us"))
        assert arr.type == pa.timestamp("us")

    @pytest.mark.parametrize(
        "values, target, expected",
        [
            ([datetime(2024, 1, 1, 12, 0, 5), None], pa.timestamp("s"), None),
            ([datetime(2024, 1, 1, 12, 0, 5, 123000)], pa.timestamp("ms"), None),
            ([pd.Timestamp("2024-01-01 12:00:05")], pa.timestamp("s"), None),
            ([date(2024, 1, 1), None], pa.date32(), None),
            ([_UTC_NOON.replace(second=5)], pa.timestamp("s", tz="UTC"), None),
            ([[datetime(2024, 1, 1, 12, 0, 5)], None], pa.list_(pa.timestamp("s")), None),
            ([[date(2024, 1, 1)]], pa.list_(pa.date32()), None),
            (
                [{"a": date(2024, 1, 1), "n": 1, "extra": 5}],
                pa.struct([("a", pa.date32()), ("n", pa.int64())]),
                [{"a": date(2024, 1, 1), "n": 1}],
            ),
            (
                [{1: datetime(2024, 1, 1, 0, 0, 0, 5000)}],
                pa.map_(pa.int64(), pa.timestamp("ms")),
                [[(1, datetime(2024, 1, 1, 0, 0, 0, 5000))]],
            ),
            (
                [{"a": date(2024, 1, 1), "extra": _FINER_S}],
                pa.struct([("a", pa.date32())]),
                [{"a": date(2024, 1, 1)}],
            ),
            (
                [[pd.Timestamp("2024-01-01 00:00:00.000000001")]],
                pa.list_(pa.timestamp("ns")),
                [[pd.Timestamp("2024-01-01 00:00:00.000000001")]],
            ),
        ],
        ids=[
            "seconds",
            "milliseconds",
            "pd_seconds",
            "date32",
            "aware_seconds",
            "list_seconds",
            "list_date32",
            "struct_extra_key",
            "map_ms",
            "struct_extra_key_finer_digits",
            "list_ns_keeps_nanoseconds",
        ],
    )
    def test_explicit_coarser_type_wins_when_digits_fit(
        self, values: list[Any], target: pa.DataType, expected: list[Any] | None
    ) -> None:
        arr = _builders().arrow_array(values, type=target, column="t")
        assert arr.type == target
        want = [v.to_pydatetime() if isinstance(v, pd.Timestamp) else v for v in values]
        assert arr.to_pylist() == (want if expected is None else expected)

    @pytest.mark.parametrize(
        "values, target, field",
        [
            ([_NAIVE, _UTC_NOON], pa.timestamp("us", tz="UTC"), None),
            ([[_NAIVE, _UTC_NOON]], pa.list_(pa.timestamp("us", tz="UTC")), None),
            (
                [{"stamp": _NAIVE}, {"stamp": _UTC_NOON}],
                pa.struct([("stamp", pa.timestamp("us", tz="UTC"))]),
                "field 'stamp'",
            ),
            (
                [{"first": _UTC_NOON, "stamp": _NAIVE}, {"first": _UTC_NOON, "stamp": _UTC_NOON}],
                pa.struct([("first", pa.timestamp("us", tz="UTC")), ("stamp", pa.timestamp("us", tz="UTC"))]),
                "field 'stamp'",
            ),
            (
                [[(1, _NAIVE)], [(2, _UTC_NOON)]],
                pa.map_(pa.int64(), pa.timestamp("us", tz="UTC")),
                "field 'value'",
            ),
            (
                [{1: _UTC_NOON}, {2: _NAIVE}],
                pa.map_(pa.int64(), pa.timestamp("us", tz="UTC")),
                "field 'value'",
            ),
            (
                [(_UTC_NOON, _NAIVE), (_UTC_NOON, _UTC_NOON)],
                pa.struct([("first", pa.timestamp("us", tz="UTC")), ("stamp", pa.timestamp("us", tz="UTC"))]),
                "field 'stamp'",
            ),
        ],
        ids=[
            "flat",
            "nested",
            "struct",
            "struct_aware_sibling_first",
            "map_tuple_pairs",
            "map_dict_cells",
            "struct_tuple",
        ],
    )
    def test_explicit_type_rejects_naive_aware_mix(
        self, values: list[Any], target: pa.DataType, field: str | None
    ) -> None:
        with pytest.raises(ValueError) as err:
            _builders().arrow_array(values, type=target, column="t")
        for text in ["t", "naive", "aware", *([field] if field else [])]:
            assert text in str(err.value)

    @pytest.mark.parametrize("kind", ["mixed", "keyless", "custom", "aware_naive", "naive_aware"])
    @pytest.mark.parametrize(
        "shape, column",
        [
            ("struct", "zoned"),
            ("struct", None),
            ("list_of_struct", "zoned"),
            ("struct_of_list", "zoned"),
            ("struct_in_struct", "zoned"),
        ],
        ids=["struct", "struct_no_column", "list_of_struct", "struct_of_list", "struct_in_struct"],
    )
    def test_struct_field_bad_zone_raises_naming_column_and_field(
        self, shape: str, column: str | None, kind: str
    ) -> None:
        (v0, v1), texts = bad_zone_values(kind)
        values = {
            "struct": [{"stamp": v0}, {"stamp": v1}],
            "list_of_struct": [[{"stamp": v0}, {"stamp": v1}]],
            "struct_of_list": [{"stamp": [v0, v1]}],
            "struct_in_struct": [{"s": {"stamp": v0}}, {"s": {"stamp": v1}}],
        }[shape]
        field = "field 's.stamp'" if shape == "struct_in_struct" else "field 'stamp'"
        with pytest.raises(ValueError) as err:
            _builders().arrow_array(values, column=column)
        message = str(err.value)
        for text in texts:
            assert text in message
        assert field in message.lower()
        if column is None:
            assert "column" not in message.lower()
        else:
            assert column in message

    def test_arrow_array_with_explicit_type_names_the_column_of_a_failed_build(self) -> None:
        with pytest.raises(ValueError) as err:
            _builders().arrow_array(["x"], type=pa.int64(), column="n")
        assert "Column 'n': " in str(err.value)
        assert isinstance(err.value.__cause__, pa.ArrowInvalid)

    def test_table_keeps_instants_and_zone(self) -> None:
        table = _builders().arrow_table({"t": [NOON_NY, LATER_NY], "n": [1, 2]})
        assert table.schema.field("t").type == pa.timestamp("us", tz="America/New_York")
        assert _utc(table.column("t").to_pylist()) == _utc([NOON_NY, LATER_NY])
        assert table.column("n").to_pylist() == [1, 2]

    @pytest.mark.parametrize(
        ("values", "cause"),
        [
            pytest.param([1, "x"], (pa.ArrowInvalid, pa.ArrowTypeError), id="int_and_str"),
            pytest.param([{1: "a"}], pa.ArrowTypeError, id="non_str_dict_key"),
            pytest.param([2**63], OverflowError, id="int_past_int64"),
            pytest.param(np.array([1, "x"], dtype=object), pa.ArrowInvalid, id="np_object_array"),
            pytest.param(pd.Series([1, "x"]), pa.ArrowInvalid, id="pandas_series"),
            pytest.param(np.array([1 + 2j]), pa.ArrowNotImplementedError, id="complex_ndarray"),
        ],
    )
    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(lambda values: _builders().arrow_table({"n": values}), id="arrow_table"),
            pytest.param(lambda values: _builders().arrow_array(values, column="n"), id="arrow_array"),
        ],
    )
    def test_named_build_names_the_column_of_a_failed_build(
        self, build: Callable[[Any], Any], values: Any, cause: tuple[type, ...]
    ) -> None:
        with pytest.raises(ValueError) as err:
            build(values)
        assert "Column 'n': " in str(err.value)
        assert isinstance(err.value.__cause__, cause)

    @pytest.mark.parametrize(
        "columns, message",
        [
            pytest.param(
                {"a": [1, 2, 3], "b": [1, 2]},
                "Columns differ in length: 'a' has length 3, 'b' has length 2.",
                id="lists",
            ),
            pytest.param(
                {"a": [1, 2, 3], "b": np.array([1, 2])},
                "Columns differ in length: 'a' has length 3, 'b' has length 2.",
                id="numpy_column",
            ),
            pytest.param(
                {"a": [1, 2], "b": [1, 2, 3]},
                "Columns differ in length: 'a' has length 2, 'b' has length 3.",
                id="short_first_column",
            ),
        ],
    )
    def test_table_names_the_ragged_column_and_both_lengths(self, columns: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError) as err:
            _builders().arrow_table(columns)
        assert str(err.value) == message

    def test_table_leaves_zone_errors_unprefixed(self) -> None:
        with pytest.raises(ValueError) as err:
            _builders().arrow_table({"n": [datetime(2023, 3, 12, 6, 30), NOON_NY]})
        assert str(err.value).count("Column 'n': ") == 0
        assert "naive" in str(err.value)
        assert "aware" in str(err.value)

    def test_table_passes_arrow_columns_through(self) -> None:
        column = pa.array([1, 2], type=pa.int8())
        table = _builders().arrow_table(
            {
                "a": column,
                "np": np.array([1, 2]),
                "pd": pd.Series([1.0, np.nan]),
                "chunked": pa.chunked_array([[1], [2]]),
            }
        )
        assert table.schema.field("a").type == pa.int8()
        assert table.schema.field("np").type == pa.int64()
        assert table.column("pd").null_count == 1
        assert table.column("chunked").num_chunks == 2
        assert _builders().arrow_table({}).num_columns == 0

    @pytest.mark.parametrize("container", ["ndarray", "series"])
    @pytest.mark.parametrize(
        "values, words",
        [
            (
                [NOON_NY, datetime(2023, 3, 11, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))],
                ["America/New_York", "Asia/Kolkata"],
            ),
            ([NOON_NY, _NAIVE], ["naive", "aware"]),
            ([NOON_NY.date(), _NAIVE], ["date"]),
        ],
        ids=["two_zones", "naive_and_aware", "date_and_datetime"],
    )
    def test_table_object_container_follows_list_rules(
        self, container: str, values: list[Any], words: list[str]
    ) -> None:
        column = np.array(values, dtype=object) if container == "ndarray" else pd.Series(values, dtype=object)
        with pytest.raises(TimeValueError) as err:
            _builders().arrow_table({"zoned": column})
        for text in ["zoned", *words]:
            assert text in str(err.value)

    @pytest.mark.parametrize("container", ["list", "tuple", "ndarray", "series"])
    @pytest.mark.parametrize("zone", [None, "America/New_York"])
    def test_table_keeps_nanosecond_digits_as_timestamp_ns(self, container: str, zone: str | None) -> None:
        stamps = [pd.Timestamp("2024-01-01 12:00:00.123456789", tz=zone), None, pd.Timestamp("2024-06-01", tz=zone)]
        column: Any = {
            "list": stamps,
            "tuple": tuple(stamps),
            "ndarray": np.array(stamps, dtype=object),
            "series": pd.Series(stamps, dtype=object),
        }[container]

        table = _builders().arrow_table({"t": column})

        assert table.schema.field("t").type == pa.timestamp("ns", tz=zone)
        assert table.column("t").cast(pa.int64()).to_pylist() == [
            stamps[0].value,
            None,
            stamps[2].value,
        ]

    @pytest.mark.parametrize(
        "series",
        [pd.Series(["a", np.nan, "b"], dtype=object), pd.Series([1, np.nan, 3], dtype=object)],
        ids=["strings_and_nan", "ints_and_nan"],
    )
    def test_table_object_series_without_times_builds_as_pa_table(self, series: Any) -> None:
        assert _builders().arrow_table({"c": series}).equals(pa.table({"c": series}))

    @pytest.mark.parametrize("gap", [np.nan, pd.NA], ids=["nan", "pd_na"])
    @pytest.mark.parametrize("zone", [None, "America/New_York"])
    @pytest.mark.parametrize("container", ["list", "object_series"])
    def test_table_temporal_column_with_float_gaps_builds_none(
        self, container: str, zone: str | None, gap: Any
    ) -> None:
        stamp = datetime(2024, 1, 1, tzinfo=ZoneInfo(zone) if zone else None)
        cells = [stamp, gap]
        column: Any = cells if container == "list" else pd.Series(cells, dtype=object)

        table = _builders().arrow_table({"c": column})

        assert table.column("c").to_pylist() == [stamp, None]

    @pytest.mark.parametrize("container", ["list", "object_series"])
    def test_array_temporal_column_with_nan_gap_builds_none(self, container: str) -> None:
        cells = [datetime(2024, 1, 1), np.nan]
        values: Any = cells if container == "list" else pd.Series(cells, dtype=object)

        assert _builders().arrow_array(values).to_pylist() == [datetime(2024, 1, 1), None]

    @pytest.mark.parametrize("container", ["list", "object_series"])
    @pytest.mark.parametrize(
        "cell, target, word",
        [
            (pd.Timestamp("2024-01-01 00:00:00.000000001"), pa.timestamp("us"), "sub-microsecond"),
            (np.datetime64("2024-01-01T00:00:00.000000001", "ns"), pa.timestamp("us"), "sub-microsecond"),
            (datetime(2024, 1, 1, 0, 0, 0, 5), pa.timestamp("s"), "seconds"),
            (datetime(2024, 1, 1, 0, 0, 0, 5), pa.timestamp("ms"), "milliseconds"),
            (datetime(2024, 1, 1, 0, 0, 0, 1500), pa.timestamp("ms"), "milliseconds"),
            (pd.Timestamp("2024-01-01 00:00:00.001"), pa.timestamp("s"), "seconds"),
            (pd.Timestamp("2024-01-01 00:00:00.000001"), pa.timestamp("ms"), "milliseconds"),
            (pd.Timestamp("2024-01-01 00:00:00.000000001"), pa.timestamp("ms"), "milliseconds"),
            (np.datetime64("2024-01-01T00:00:00.001", "ms"), pa.timestamp("s"), "seconds"),
            (np.datetime64("2024-01-01T00:00:00.000001", "us"), pa.timestamp("ms"), "milliseconds"),
            (np.datetime64("2024-01-01T00:00:00.000000001", "ns"), pa.timestamp("s"), "seconds"),
            (datetime(2024, 1, 1, tzinfo=UTC).replace(microsecond=5), pa.timestamp("s", tz="UTC"), "seconds"),
            (datetime(2024, 1, 1, 12), pa.date32(), "date"),
            (datetime(2024, 1, 1, 12), pa.date64(), "date"),
            (pd.Timestamp("2024-01-01 12:00"), pa.date32(), "date"),
            (pd.Timestamp("2024-01-01 12:00"), pa.date64(), "date"),
            (np.datetime64("2024-01-01T12:00:00", "s"), pa.date32(), "date"),
            (np.datetime64("2024-01-01T12:00:00", "s"), pa.date64(), "date"),
            (np.datetime64("2024-01-01", "D"), pa.date32(), "date"),
        ],
        ids=[
            "pd_ns_vs_us",
            "np_ns_vs_us",
            "datetime_us_vs_s",
            "datetime_us_vs_ms",
            "datetime_1500us_vs_ms",
            "pd_ms_vs_s",
            "pd_us_vs_ms",
            "pd_ns_vs_ms",
            "np_ms_vs_s",
            "np_us_vs_ms",
            "np_ns_vs_s",
            "aware_us_vs_s",
            "datetime_vs_date32",
            "datetime_vs_date64",
            "pd_vs_date32",
            "pd_vs_date64",
            "np_vs_date32",
            "np_vs_date64",
            "np_day_vs_date32",
        ],
    )
    def test_array_explicit_coarser_type_rejects_finer_digits(
        self, container: str, cell: Any, target: pa.DataType, word: str
    ) -> None:
        values: Any = [cell] if container == "list" else pd.Series([cell], dtype=object)
        with pytest.raises(TimeValueError) as err:
            _builders().arrow_array(values, target, column="t")
        assert "Column 't'" in str(err.value)
        assert word in str(err.value)

    @pytest.mark.parametrize("container", ["list", "object_series"])
    @pytest.mark.parametrize(
        "cells, target, word, subject",
        [
            ([None, [_FINER_S]], pa.list_(pa.timestamp("s")), "seconds", "Column 't' has"),
            ([[_FINER_S]], pa.large_list(pa.timestamp("ms")), "milliseconds", "Column 't' has"),
            ([[_FINER_S]], pa.list_(pa.timestamp("s"), 1), "seconds", "Column 't' has"),
            ([{"a": _FINER_S}], pa.struct([("a", pa.timestamp("s"))]), "seconds", "Column 't' field 'a' has"),
            ([(_FINER_S,)], pa.struct([("a", pa.timestamp("s"))]), "seconds", "Column 't' field 'a' has"),
            (
                [[(_FINER_S,)]],
                pa.list_(pa.struct([("a", pa.timestamp("s"))])),
                "seconds",
                "Column 't' field 'a' has",
            ),
            ([{1: _FINER_S}], pa.map_(pa.int64(), pa.timestamp("s")), "seconds", "Column 't' field 'value' has"),
            (
                [[{"key": 1, "value": _FINER_S}]],
                pa.map_(pa.int64(), pa.timestamp("s")),
                "seconds",
                "Column 't' field 'value' has",
            ),
            ([{_FINER_S: 1}], pa.map_(pa.timestamp("s"), pa.int64()), "seconds", "Column 't' field 'key' has"),
            (
                [[date(2024, 1, 1), datetime(2024, 1, 1, 12)]],
                pa.list_(pa.date32()),
                "date",
                "Column 't' has",
            ),
            ([[np.datetime64("2024-01-01", "D")]], pa.list_(pa.date32()), "date", "Column 't' has"),
            (
                [{"s": {"a": datetime(2024, 1, 1, 12)}}],
                pa.struct([("s", pa.struct([("a", pa.date64())]))]),
                "date",
                "Column 't' field 's.a' has",
            ),
            (
                [[np.datetime64("2024-01-01T00:00:00.000000001", "ns")]],
                pa.list_(pa.timestamp("us")),
                "sub-microsecond",
                "Column 't' has",
            ),
            (
                [{"a": pd.Timestamp("2024-01-01 00:00:00.000000001")}],
                pa.struct([("a", pa.timestamp("ms"))]),
                "milliseconds",
                "Column 't' field 'a' has",
            ),
            (
                [[(1, _FINER_S)]],
                pa.map_(pa.int64(), pa.timestamp("s")),
                "seconds",
                "Column 't' field 'value' has",
            ),
            (
                [{"a": np.datetime64("2024-01-01T00:00:00.000000001", "ns")}],
                pa.struct([("a", pa.timestamp("us"))]),
                "sub-microsecond",
                "Column 't' field 'a' has",
            ),
            (
                [np.array([_FINER_S], dtype=object)],
                pa.list_(pa.timestamp("s")),
                "seconds",
                "Column 't' has",
            ),
            (
                [{"a": pd.NaT}, {"a": datetime(2024, 1, 1, 0, 0, 0, 5, tzinfo=UTC)}],
                pa.struct([("a", pa.timestamp("s", tz="UTC"))]),
                "seconds",
                "Column 't' field 'a' has",
            ),
        ],
        ids=[
            "list_with_none",
            "large_list_ms",
            "fixed_size_list",
            "struct_dict",
            "struct_tuple",
            "list_of_struct_tuple",
            "map_value_dict",
            "map_entry_dicts",
            "map_key",
            "list_date32_datetime",
            "list_date32_np_day",
            "nested_struct_date64",
            "list_us_np_ns",
            "struct_ms_pd_ns",
            "map_pair_entries",
            "struct_us_np_ns",
            "list_s_object_ndarray",
            "struct_nat_then_aware_finer",
        ],
    )
    def test_array_explicit_nested_type_rejects_finer_digits(
        self, container: str, cells: list[Any], target: pa.DataType, word: str, subject: str
    ) -> None:
        values: Any = cells if container == "list" else pd.Series(cells, dtype=object)
        with pytest.raises(TimeValueError) as err:
            _builders().arrow_array(values, target, column="t")
        assert subject in str(err.value)
        assert word in str(err.value)

    @pytest.mark.parametrize(
        "values, target, subject",
        [
            ([datetime(2024, 1, 1, 0, 0, 0, 5)], pa.timestamp("s"), "Values have"),
            ([{"a": _FINER_S}], pa.struct([("a", pa.timestamp("s"))]), "Field 'a' has"),
        ],
        ids=["flat", "struct"],
    )
    def test_array_explicit_coarser_type_rejects_finer_digits_without_column(
        self, values: list[Any], target: pa.DataType, subject: str
    ) -> None:
        with pytest.raises(TimeValueError) as err:
            _builders().arrow_array(values, target)
        assert subject in str(err.value)
        assert "Column" not in str(err.value)

    @pytest.mark.parametrize(
        "cells",
        [
            [pd.Timestamp("2024-01-01 00:00:00.000000001"), datetime(3000, 1, 1)],
            [[pd.Timestamp("2024-01-01 00:00:00.000000001"), datetime(3000, 1, 1)]],
        ],
        ids=["flat", "list"],
    )
    def test_array_nanosecond_out_of_range_without_column(self, cells: list[Any]) -> None:
        with pytest.raises(TimeValueError) as err:
            _builders().arrow_array(cells)
        assert "A value" in str(err.value)
        assert "nanosecond range" in str(err.value)
        assert "Column" not in str(err.value)

    @pytest.mark.parametrize(
        "leaf_type, shape",
        [
            (pa.timestamp("ns"), "list"),
            (pa.timestamp("ns", tz="UTC"), "list"),
            (pa.timestamp("ns"), "struct"),
            (pa.timestamp("ns"), "map_item"),
            (pa.timestamp("ns", tz="UTC"), "map_item"),
            (pa.timestamp("ns"), "map_key"),
            (pa.timestamp("ns"), "fixed_size_list"),
            (pa.timestamp("ns", tz="UTC"), "fixed_size_list"),
            (pa.timestamp("ns"), "list_of_map"),
            (pa.timestamp("ns"), "dictionary"),
            (pa.timestamp("ns"), "run_end_encoded"),
            (pa.timestamp("ns"), "extension"),
            (pa.timestamp("ns"), "list_of_dictionary"),
            (pa.timestamp("ns"), "struct_of_run_end_encoded"),
            (pa.timestamp("ns"), "multi_chunk_dictionary"),
        ],
        ids=[
            "list_naive",
            "list_aware",
            "struct_naive",
            "map_item_naive",
            "map_item_aware",
            "map_key_naive",
            "fixed_size_list_naive",
            "fixed_size_list_aware",
            "list_of_map_naive",
            "dictionary_naive",
            "run_end_encoded_naive",
            "extension_naive",
            "list_of_dictionary_naive",
            "struct_of_run_end_encoded_naive",
            "multi_chunk_dictionary_naive",
        ],
    )
    def test_assert_microsecond_precision_raises_for_nested_ns_digits(self, leaf_type: pa.DataType, shape: str) -> None:
        leaf = pa.array([1], pa.int64()).cast(leaf_type)
        stamp = leaf[0]
        nested: Any
        if shape == "multi_chunk_dictionary":
            whole = pa.array([1000], pa.int64()).cast(leaf_type)
            nested = pa.chunked_array([whole.dictionary_encode(), leaf.dictionary_encode()])
        elif shape == "dictionary":
            nested = leaf.dictionary_encode()
        elif shape == "run_end_encoded":
            nested = pa.RunEndEncodedArray.from_arrays([1], leaf)
        elif shape == "extension":
            nested = pa.ExtensionArray.from_storage(pa.opaque(leaf_type, "t", "v"), leaf)
        elif shape == "list_of_dictionary":
            nested = pa.ListArray.from_arrays([0, 1], leaf.dictionary_encode())
        elif shape == "struct_of_run_end_encoded":
            nested = pa.StructArray.from_arrays([pa.RunEndEncodedArray.from_arrays([1], leaf)], names=["a"])
        elif shape == "list":
            nested = pa.array([[stamp, None]], pa.list_(leaf_type))
        elif shape == "struct":
            nested = pa.array([{"a": stamp}], pa.struct([("a", leaf_type)]))
        elif shape == "map_item":
            nested = pa.array([[("k", stamp)]], pa.map_(pa.string(), leaf_type))
        elif shape == "map_key":
            nested = pa.array([[(stamp, "v")]], pa.map_(leaf_type, pa.string()))
        elif shape == "fixed_size_list":
            nested = pa.array([[stamp, None]], pa.list_(leaf_type, 2))
        else:
            nested = pa.array([[[("k", stamp)]]], pa.list_(pa.map_(pa.string(), leaf_type)))
        table = pa.table({"t": nested})

        with pytest.raises(TimeValueError) as err:
            _builders().assert_arrow_microsecond_precision(table, "Holder")

        assert "Column 't'" in str(err.value)
        assert "sub-microsecond" in str(err.value)

    @pytest.mark.parametrize("shape", ["flat", "struct_sibling", "list", "dictionary"])
    def test_assert_microsecond_precision_aware_only_skips_naive_leaves(self, shape: str) -> None:
        naive = pa.array([1], pa.int64()).cast(pa.timestamp("ns"))[0]
        aware = pa.array([123456000], pa.int64()).cast(pa.timestamp("ns", tz="UTC"))[0]
        column: Any
        if shape == "dictionary":
            column = pa.array([1], pa.int64()).cast(pa.timestamp("ns")).dictionary_encode()
        elif shape == "flat":
            column = pa.array([1], pa.int64()).cast(pa.timestamp("ns"))
        elif shape == "struct_sibling":
            column = pa.array(
                [{"a": aware, "b": naive}],
                pa.struct([("a", pa.timestamp("ns", tz="UTC")), ("b", pa.timestamp("ns"))]),
            )
        else:
            column = pa.array([[naive]], pa.list_(pa.timestamp("ns")))

        _builders().assert_arrow_microsecond_precision(pa.table({"t": column}), "Holder", aware_only=True)

    @pytest.mark.parametrize("shape", ["struct", "dictionary"])
    def test_assert_microsecond_precision_aware_only_still_raises_for_aware_digits(self, shape: str) -> None:
        aware_type = pa.timestamp("ns", tz="UTC")
        aware = pa.array([1], pa.int64()).cast(aware_type)
        column = (
            aware.dictionary_encode()
            if shape == "dictionary"
            else pa.array([{"a": aware[0]}], pa.struct([("a", aware_type)]))
        )

        with pytest.raises(TimeValueError):
            _builders().assert_arrow_microsecond_precision(pa.table({"t": column}), "Holder", aware_only=True)

    @pytest.mark.parametrize(
        "shape",
        [
            "list",
            "struct",
            "list_of_struct",
            "dictionary",
            "run_end_encoded",
            "extension",
            "sliced_run_end_encoded",
            "dictionary_unreferenced_entry",
            "zero_chunk_dictionary",
            "all_null_dictionary",
        ],
    )
    def test_assert_microsecond_precision_passes_nested_whole_microseconds(self, shape: str) -> None:
        ns = pa.timestamp("ns")
        stamp = pa.array([123456000], pa.int64()).cast(ns)[0]
        whole = pa.array([123456000], pa.int64()).cast(ns)
        nested: Any
        if shape == "dictionary":
            nested = whole.dictionary_encode()
        elif shape == "run_end_encoded":
            nested = pa.RunEndEncodedArray.from_arrays([1], whole)
        elif shape == "extension":
            nested = pa.ExtensionArray.from_storage(pa.opaque(ns, "t", "v"), whole)
        elif shape == "sliced_run_end_encoded":
            runs = pa.array([123456000, 1], pa.int64()).cast(ns)
            nested = pa.RunEndEncodedArray.from_arrays([1, 2], runs).slice(0, 1)
        elif shape == "dictionary_unreferenced_entry":
            entries = pa.array([123456000, 1], pa.int64()).cast(ns)
            nested = pa.DictionaryArray.from_arrays(pa.array([0], pa.int32()), entries)
        elif shape == "zero_chunk_dictionary":
            nested = pa.chunked_array([], type=pa.dictionary(pa.int32(), ns))
        elif shape == "all_null_dictionary":
            nested = pa.DictionaryArray.from_arrays(pa.array([None], pa.int32()), pa.array([1], pa.int64()).cast(ns))
        elif shape == "list":
            nested = pa.array([[stamp, None]], pa.list_(pa.timestamp("ns")))
        elif shape == "struct":
            nested = pa.array([{"a": stamp}], pa.struct([("a", pa.timestamp("ns"))]))
        else:
            nested = pa.array([[{"a": stamp}]], pa.list_(pa.struct([("a", pa.timestamp("ns"))])))

        _builders().assert_arrow_microsecond_precision(pa.table({"t": nested}), "Holder")


class TestArrowBuildUnchanged:
    """Naive, non-datetime, empty and all-null columns behave exactly like pa.array."""

    @pytest.mark.parametrize(
        "values",
        [
            [datetime(2023, 3, 11, 12, 0), None],
            [[_NAIVE, None], None],
            [np.datetime64("2023-03-11T12:00", "ns"), np.datetime64("NaT", "ns")],
            [1, 2, None],
            ["a", None],
            [],
            [None, None],
            [{}, None],
            [{"a": 1}, {"b": "x"}],
            [[1.5, 2.5], None],
            [[float(i) for i in range(2000)], None, [0.5]],
            [{"a": i, "b": i + 1} for i in range(2000)],
        ],
        ids=[
            "naive",
            "nested_naive",
            "numpy_ns_nat",
            "ints",
            "strings",
            "empty",
            "all_none",
            "empty_dict",
            "dict_rows_union_keys",
            "nested_floats",
            "long_float_list",
            "dict_of_ints",
        ],
    )
    @ENV_VALUES
    @pytest.mark.usefixtures("ignore_timezone_env")
    def test_array_matches_pa_array(self, values: list[Any]) -> None:
        got = _builders().arrow_array(values)
        want = pa.array(values)
        assert got.type == want.type
        assert got.to_pylist() == want.to_pylist()

    @pytest.mark.parametrize(
        "values, substituted, types",
        [
            ([_NAIVE, pd.NaT], [_NAIVE, None], [None, pa.timestamp("us")]),
            (
                [pd.Timestamp("2023-03-11 12:00"), pd.NaT],
                [pd.Timestamp("2023-03-11 12:00"), None],
                [None, pa.timestamp("us")],
            ),
            ([pd.NaT, pd.NaT], [None, None], [None, pa.timestamp("us"), pa.timestamp("us", tz="UTC")]),
            ([pd.NaT, None], [None, None], [None, pa.timestamp("us"), pa.timestamp("us", tz="UTC")]),
            ([_NAIVE, _NP_NAT], [_NAIVE, None], [None, pa.timestamp("us")]),
            ([_NP_NAT, _NP_NAT], [None, None], [None, pa.timestamp("us"), pa.timestamp("us", tz="UTC")]),
            ([[_NAIVE, pd.NaT]], [[_NAIVE, None]], [None, pa.list_(pa.timestamp("us"))]),
            ([[_UTC_NOON, pd.NaT]], [[_UTC_NOON, None]], [None, pa.list_(pa.timestamp("us", tz="UTC"))]),
            ([None, [_NAIVE, pd.NaT]], [None, [_NAIVE, None]], [None, pa.list_(pa.timestamp("us"))]),
            ([[_NAIVE, _NP_NAT]], [[_NAIVE, None]], [None, pa.list_(pa.timestamp("us"))]),
            ([[[_NAIVE, pd.NaT]]], [[[_NAIVE, None]]], [None, pa.list_(pa.list_(pa.timestamp("us")))]),
            ([(_NAIVE, pd.NaT)], [(_NAIVE, None)], [None, pa.list_(pa.timestamp("us"))]),
            ([[None], [pd.NaT]], [[None], [None]], [None]),
            ([{"a": _NAIVE}, {"a": pd.NaT}], [{"a": _NAIVE}, {"a": None}], [_STRUCT_TS]),
            ([{"a": _NAIVE}, {"a": _NP_NAT}], [{"a": _NAIVE}, {"a": None}], [_STRUCT_TS]),
            ([{1: _NAIVE}, {1: pd.NaT}], [{1: _NAIVE}, {1: None}], [_STRUCT_TS]),
            ([{"a": [_NAIVE, pd.NaT]}], [{"a": [_NAIVE, None]}], [pa.struct([("a", pa.list_(pa.timestamp("us")))])]),
            ([[{"a": _NAIVE}, {"a": pd.NaT}]], [[{"a": _NAIVE}, {"a": None}]], [pa.list_(_STRUCT_TS)]),
            (
                [{1: _NAIVE}, {2: pd.NaT}],
                [{1: _NAIVE}, {2: None}],
                [pa.map_(pa.int64(), pa.timestamp("us"))],
            ),
            (
                [[(1, _NAIVE), (2, pd.NaT)]],
                [[(1, _NAIVE), (2, None)]],
                [pa.map_(pa.int64(), pa.timestamp("us"))],
            ),
        ],
        ids=[
            "naive_nat",
            "pd_timestamp_nat",
            "all_nat",
            "nat_none",
            "naive_np_nat",
            "all_np_nat",
            "nested_naive_nat",
            "nested_aware_nat",
            "nested_none_row",
            "nested_np_nat",
            "deep_nested_nat",
            "tuple_nested_nat",
            "nested_all_gap",
            "struct_nat",
            "struct_np_nat",
            "struct_type_int_keys",
            "list_in_struct_nat",
            "struct_in_list_nat",
            "map_int_keys",
            "map_tuple_pairs",
        ],
    )
    def test_nat_list_matches_none_substituted(
        self, values: list[Any], substituted: list[Any], types: list[pa.DataType | None]
    ) -> None:
        for type_ in types:
            got = _builders().arrow_array(values, type=type_)
            want = pa.array(substituted, type=type_)
            assert got.type == want.type
            assert got.to_pylist() == want.to_pylist()


@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param([None, NOON_NY, None], "America/New_York", id="ny"),
        pytest.param([datetime(2023, 3, 11, tzinfo=KOLKATA)], "+05:30", id="fixed_offset"),
        pytest.param([_UTC_NOON, None], "UTC", id="utc"),
        pytest.param(
            [
                datetime(2023, 1, 1, tzinfo=timezone(timedelta(hours=1), "CET")),
                datetime(2023, 1, 2, tzinfo=timezone(timedelta(hours=1))),
            ],
            "+01:00",
            id="named_and_unnamed_offset_are_one_zone",
        ),
        pytest.param(
            [
                datetime(2023, 1, 1, tzinfo=ZoneInfo("Europe/Berlin")),
                datetime(2023, 7, 1, tzinfo=ZoneInfo("Europe/Berlin")),
            ],
            "Europe/Berlin",
            id="winter_and_summer_one_zone",
        ),
        pytest.param([_NAIVE, _NAIVE], None, id="naive"),
        pytest.param([None, None], None, id="all_none"),
        pytest.param([], None, id="empty"),
        pytest.param([1, 2], None, id="ints"),
        pytest.param([_NAIVE, _UTC_NOON, "x"], None, id="datetimes_and_non_datetime"),
        pytest.param([NOON_NY, pd.NaT, LATER_NY], "America/New_York", id="nat_gap"),
        pytest.param([pd.NaT, NOON_NY], "America/New_York", id="nat_first"),
        pytest.param([pd.NaT, pd.NaT], None, id="all_nat"),
        pytest.param(
            [_UTC_NOON, datetime(2023, 3, 11, 12, 0, tzinfo=ZoneInfo("Etc/UTC"))],
            "UTC",
            id="utc_and_etc_utc_are_one_zone",
        ),
        pytest.param(
            [
                datetime(2023, 3, 11, 12, 0, tzinfo=timezone(timedelta(hours=2))),
                datetime(2023, 3, 11, 12, 0, tzinfo=ZoneInfo("Etc/GMT-2")),
            ],
            "+02:00",
            id="offset_and_etc_gmt_are_one_zone",
        ),
        pytest.param(
            [datetime(2023, 3, 11, 12, 0, tzinfo=dateutil_tz.tzoffset("CET", 3600))],
            "+01:00",
            id="dateutil_tzoffset_named_cet",
        ),
    ],
)
def test_aware_zone(values: list[Any], expected: str | None) -> None:
    assert _builders().aware_zone(values) == expected


def test_aware_zone_names_slash_less_dst_keys() -> None:
    """Legacy keys are only checked where tzdata ships them."""
    for key in [k for k in ("CET", "EST5EDT") if k in zoneinfo.available_timezones()]:
        assert _builders().aware_zone([datetime(2025, 6, 1, 12, tzinfo=ZoneInfo(key)), None]) == key


def test_datetime_fields_without_dtype_keeps_datetime_paths_and_drops_others() -> None:
    values = [{"d": date(2024, 1, 1), "s": "x", "t": NOON_NY, "n": {"t": _NAIVE}}]
    assert _builders().datetime_fields(values) == {("t",): ("t", [NOON_NY]), ("n", "t"): ("n.t", [_NAIVE])}


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param(None, True, id="none"),
        pytest.param(pd.NaT, True, id="pd_nat"),
        pytest.param(pd.NA, True, id="pd_na"),
        pytest.param(float("nan"), False, id="nan"),
        pytest.param(np.datetime64("NaT"), True, id="np_nat"),
        pytest.param(np.datetime64("NaT", "ns"), True, id="np_nat_ns"),
        pytest.param(np.timedelta64("NaT"), True, id="np_timedelta_nat"),
        pytest.param(np.datetime64("2023-03-11T12:00"), False, id="np_datetime64_value"),
        pytest.param(0, False, id="zero"),
        pytest.param("", False, id="empty_string"),
        pytest.param(_NAIVE, False, id="naive"),
        pytest.param(NOON_NY, False, id="aware"),
        pytest.param(pd.Timestamp("2023-03-11 12:00", tz="America/New_York"), False, id="pd_timestamp"),
    ],
)
def test_is_gap(value: Any, expected: bool) -> None:
    assert _builders().is_gap(value) is expected


@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param(["a", "b"], False, id="str"),
        pytest.param([None, None], False, id="all_none"),
        pytest.param([], False, id="empty"),
        pytest.param(
            [None, 1, True, b"x", 1.5, float("nan"), date(2023, 3, 11), _NAIVE, NOON_NY], False, id="mixed_plain"
        ),
        pytest.param(("a", 1, None), False, id="tuple_plain"),
        pytest.param([["a", "b"], ("c",)], False, id="nested_plain"),
        pytest.param([pd.Timestamp("2023-03-11 12:00")], False, id="pd_timestamp"),
        pytest.param([np.datetime64("2023-03-11T12:00")], False, id="np_datetime64"),
        pytest.param({"a": "x"}, False, id="dict_plain"),
        pytest.param(["a", pd.NaT], True, id="nat"),
        pytest.param([1, np.datetime64("NaT")], True, id="np_datetime64_nat"),
        pytest.param([np.timedelta64("NaT")], True, id="np_timedelta64_nat"),
        pytest.param(["a", ["b", pd.NaT]], True, id="nested_list_nat"),
        pytest.param([("a", pd.NaT)], True, id="nested_tuple_nat"),
        pytest.param([{"k": pd.NaT}], True, id="nested_dict_nat"),
        pytest.param({"a": "x", "b": pd.NaT}, True, id="dict_nat"),
        pytest.param(("a", pd.NaT), True, id="tuple_nat"),
    ],
)
def test_has_gap(values: Any, expected: bool) -> None:
    assert _builders().has_gap(values) is expected


def test_has_gap_plain_cells_skip_the_cell_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    builders = _builders()
    real_is_gap = builders.is_gap
    calls: list[Any] = []

    def recording(value: Any) -> bool:
        calls.append(value)
        return bool(real_is_gap(value))

    monkeypatch.setattr(builders, "is_gap", recording)

    assert builders.has_gap(["a", 1, None]) is False
    assert builders.has_gap([["a", "b"]]) is False
    assert calls == []

    assert builders.has_gap(["a", pd.NaT]) is True
    assert pd.NaT in calls


_SPY_MODULES = {
    "polars": "mloda_plugins.compute_framework.base_implementations.polars.dataframe",
    "sqlite": "mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation",
}

_ALL_SCANS = ("check_time_column", "reject_time_cell_mix", "aware_zone", "has_gap")
_SPY_NAMES = {"sqlite": (*_ALL_SCANS[:3], "_is_duration")}


def _scan_module(entry: str) -> Any:
    if entry == "polars":
        pytest.importorskip("polars")
    if entry in _SPY_MODULES:
        return importlib.import_module(_SPY_MODULES[entry])
    return _builders()


def _spy_time_scans(monkeypatch: pytest.MonkeyPatch, module: Any, names: tuple[str, ...] = _ALL_SCANS) -> list[str]:
    calls: list[str] = []
    for name in names:

        def recording(*args: Any, _name: str = name, _real: Any = getattr(module, name), **kwargs: Any) -> Any:
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, name, recording)
    return calls


def _build_via(entry: str, values: Any, lead: bool = False) -> Any:
    data = {"p": ["x"] * len(values), "c": values} if lead else {"c": values}
    if entry == "polars":
        pytest.importorskip("polars")
        from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame

        return PolarsDataFrame._aware_series(data)
    if entry == "sqlite":
        return _sqlite_from_dict(data)
    builders = _builders()
    if entry == "table":
        return builders.arrow_table(data).column("c")
    return builders.arrow_array(values, column="c")


ENTRY_POINTS = pytest.mark.parametrize("entry", ["table", "array", "polars", "sqlite"])


@ENTRY_POINTS
@pytest.mark.parametrize(
    "values",
    [
        pytest.param(["a", "b"], id="strings"),
        pytest.param([None, None, "a"], id="leading_none_strings"),
        pytest.param(("a", None), id="tuple_strings"),
        pytest.param([1, 2.5, None], id="ints_and_floats"),
        pytest.param([b"x", None], id="bytes"),
        pytest.param([True, False, None], id="bools"),
        pytest.param([1.5, float("nan")], id="float_nan"),
        pytest.param([None, None], id="all_none"),
        pytest.param([], id="empty"),
        pytest.param(pd.Series([None, "a", "b"], dtype=object), id="series_object"),
        pytest.param(np.array([None, 1, 2], dtype=object), id="ndarray_object"),
        pytest.param(np.array(["a", "b"], dtype=object), id="ndarray_object_strings"),
        pytest.param(np.array([True, False], dtype=object), id="ndarray_object_bools"),
    ],
)
def test_plain_columns_skip_the_time_scans(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, entry: str, values: Any
) -> None:
    calls = _spy_time_scans(monkeypatch, _scan_module(entry), _SPY_NAMES.get(entry, _ALL_SCANS))
    got = _build_via(entry, values)
    assert calls == []
    if entry == "polars":
        pl = pytest.importorskip("polars")
        ndarray_dtypes = {
            "ndarray_object": pl.Int64,
            "ndarray_object_strings": pl.String,
            "ndarray_object_bools": pl.Boolean,
        }
        param_id = request.node.callspec.id.split("-")[0]
        if isinstance(values, np.ndarray):
            want = {"c": ndarray_dtypes[param_id]}
        else:
            want = {"c": pl.Float64} if {int, float} <= set(map(type, values)) else {}
        assert {n: s.dtype for n, s in got.items()} == want
    if entry in ("table", "array"):
        want = pa.array(values)
        assert got.type == want.type
        assert got.null_count == want.null_count


@ENTRY_POINTS
@pytest.mark.parametrize(
    "values",
    [
        pytest.param([None, datetime(2024, 1, 1)], id="naive_datetime"),
        pytest.param([np.str_("a")], id="str_subclass"),
        pytest.param(pd.Series([None, datetime(2024, 1, 1)], dtype=object), id="series_naive_datetime"),
    ],
)
def test_non_plain_columns_keep_the_time_scans(monkeypatch: pytest.MonkeyPatch, entry: str, values: Any) -> None:
    calls = _spy_time_scans(monkeypatch, _scan_module(entry), _SPY_NAMES.get(entry, _ALL_SCANS))
    _build_via(entry, values, lead=entry != "array")
    assert "check_time_column" in calls
    assert "reject_time_cell_mix" in calls
    if entry == "sqlite":
        assert "_is_duration" in calls


@pytest.mark.parametrize(
    "values, zones",
    [
        pytest.param([NOON_NY, datetime(2023, 3, 11, tzinfo=KOLKATA)], ["America/New_York", "+05:30"], id="ny_kolkata"),
        pytest.param(
            [
                datetime(2023, 1, 1, tzinfo=timezone(timedelta(hours=1), "CET")),
                datetime(2023, 7, 1, tzinfo=timezone(timedelta(hours=2), "CEST")),
            ],
            ["+01:00", "+02:00"],
            id="cet_cest_fixed_offsets",
        ),
        pytest.param([_UTC_NOON, _NAIVE], ["naive", "aware"], id="aware_then_naive"),
        pytest.param([_NAIVE, None, _UTC_NOON], ["naive", "aware"], id="naive_then_aware"),
        pytest.param([_NAIVE, pd.NaT, _UTC_NOON], ["naive", "aware"], id="naive_nat_aware"),
        pytest.param(
            [NOON_NY, pd.NaT, datetime(2023, 3, 11, tzinfo=KOLKATA)],
            ["America/New_York", "+05:30"],
            id="ny_nat_kolkata",
        ),
    ],
)
def test_aware_zone_rejects_mixed_zones(values: list[Any], zones: list[str]) -> None:
    with pytest.raises(TimeValueError) as named:
        _builders().aware_zone(values, "zoned_col")
    for text in ["zoned_col", *zones]:
        assert text in str(named.value)
    with pytest.raises(TimeValueError) as unnamed:
        _builders().aware_zone(values)
    assert "zoned_col" not in str(unnamed.value)
    assert "column" not in str(unnamed.value)
    for zone in zones:
        assert zone in str(unnamed.value)


@pytest.fixture
def new_york_local(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if not hasattr(time, "tzset"):
        pytest.skip("time.tzset is POSIX only")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class _BerlinKeyPlus3(tzinfo):
    """Claims the key Europe/Berlin but keeps a constant +03:00 offset."""

    key = "Europe/Berlin"

    def utcoffset(self, dt: datetime | None) -> timedelta:
        return timedelta(hours=3)

    def dst(self, dt: datetime | None) -> timedelta:
        return timedelta(0)

    def tzname(self, dt: datetime | None) -> str:
        return "BERLIN"


def _summer(tz: Any) -> list[Any]:
    return [datetime(2023, 7, 1, 12, 0, tzinfo=tz)]


@pytest.mark.parametrize(
    "kind",
    [
        "keyless",
        "custom",
        "key_with_wrong_offset",
        "tzstr_est5edt",
        pytest.param(
            "tzlocal", marks=pytest.mark.skipif(not hasattr(time, "tzset"), reason="time.tzset is POSIX only")
        ),
    ],
)
def test_aware_zone_rejects_unnameable_zone(kind: str, request: pytest.FixtureRequest) -> None:
    from dateutil import tz

    if kind == "key_with_wrong_offset":
        values, texts = _summer(_BerlinKeyPlus3()), ["Europe/Berlin"]
    elif kind == "tzstr_est5edt":
        values, texts = _summer(tz.tzstr("EST5EDT")), ["EST"]
    elif kind == "tzlocal":
        request.getfixturevalue("new_york_local")
        values, texts = _summer(tz.tzlocal()), []
    else:
        values, texts = bad_zone_values(kind)
    with pytest.raises(TimeValueError) as named:
        _builders().aware_zone(values, "zoned_col")
    for text in ["zoned_col", *texts]:
        assert text in str(named.value)


def _arrow_of(result: Any) -> pa.Table:
    return result if isinstance(result, pa.Table) else result.to_arrow_table()


def _python_dict(data: dict[str, list[Any]]) -> Any:
    return PythonDictPyArrowTransformer.transform_fw_to_other_fw(data)


def _duckdb_from_dict(data: dict[str, list[Any]]) -> Any:
    duckdb = pytest.importorskip("duckdb")

    return DuckdbRelation.from_dict(duckdb.connect(), data)


def _duckdb_framework(data: dict[str, list[Any]]) -> Any:
    duckdb = pytest.importorskip("duckdb")

    framework = DuckDBFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    framework.set_framework_connection_object(duckdb.connect())
    return framework.transform(data, ["t"])


def _iceberg_framework(data: dict[str, list[Any]]) -> Any:
    pytest.importorskip("pyiceberg")
    framework = IcebergFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    return framework.transform(data, ["t"])


def _pyarrow_framework(data: dict[str, list[Any]]) -> Any:
    framework = PyArrowTable(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    return framework.transform(data, ["t"])


def _polars_framework(data: dict[str, list[Any]]) -> Any:
    pytest.importorskip("polars")
    from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame

    framework = PolarsDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    return framework.transform(data, list(data)).to_arrow()


def _polars_lazy_framework(data: dict[str, list[Any]]) -> Any:
    pytest.importorskip("polars")
    from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame

    framework = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    return framework.transform(data, list(data)).collect().to_arrow()


def _append_columns(data: dict[str, list[Any]]) -> Any:
    return arrow_append_columns(pa.table({"id": pa.array([1, 2], type=pa.int64())}), data)


def _pandas_transform(data: dict[str, list[Any]]) -> Any:
    from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

    return PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset()).transform(data, list(data))


def _pandas_transform_rows(data: dict[str, list[Any]]) -> Any:
    from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

    rows = [dict(zip(data, row)) for row in zip(*data.values())]
    return PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset()).transform(rows, list(data))


def _pandas_transform_series(data: dict[str, list[Any]]) -> Any:
    from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

    (name,) = data
    framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    framework.data = pd.DataFrame({"id": range(len(data[name]))})
    return framework.transform(pd.Series(data[name], dtype=object), [name])


def _python_dict_transform_rows(data: dict[str, list[Any]]) -> Any:
    from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
        PythonDictFramework,
    )

    rows = [dict(zip(data, row)) for row in zip(*data.values())]
    return PythonDictFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset()).transform(rows, list(data))


def _python_dict_validate(data: dict[str, list[Any]]) -> Any:
    from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
        PythonDictFramework,
    )

    return PythonDictFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset()).validate_native_data(data)


def _sqlite_from_dict(data: dict[str, list[Any]]) -> Any:
    return SqliteRelation.from_dict(sqlite3.connect(":memory:"), data)


def _sqlite_append_columns(data: dict[str, list[Any]]) -> Any:
    return SqliteRelation.from_dict(sqlite3.connect(":memory:"), {"id": [1, 2]}).append_columns(data)


def _duckdb_append_columns(data: dict[str, list[Any]]) -> Any:
    duckdb = pytest.importorskip("duckdb")

    base = DuckdbRelation.from_dict(duckdb.connect(), {"id": [1, 2]})
    return base.append_columns(data)


def _polars_append_columns(data: dict[str, list[Any]]) -> Any:
    pl = pytest.importorskip("polars")
    from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame

    framework = PolarsDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    appended: Any = framework._append_columns(pl.DataFrame({"id": [1, 2]}), data)
    return appended.to_arrow()


def _polars_lazy_append_columns(data: dict[str, list[Any]]) -> Any:
    pl = pytest.importorskip("polars")
    from mloda_plugins.compute_framework.base_implementations.polars.lazy_dataframe import PolarsLazyDataFrame

    framework = PolarsLazyDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
    appended: Any = framework._append_columns(pl.LazyFrame({"id": [1, 2]}), data)
    return appended.collect().to_arrow()


_POLARS_ENTRY_POINTS: list[Callable[[dict[str, list[Any]]], Any]] = [
    _polars_framework,
    _polars_lazy_framework,
    _polars_append_columns,
    _polars_lazy_append_columns,
]

_ENTRY_POINTS: list[Callable[[dict[str, list[Any]]], Any]] = [
    _python_dict,
    _duckdb_from_dict,
    _duckdb_framework,
    _iceberg_framework,
    _pyarrow_framework,
    *_POLARS_ENTRY_POINTS,
    _append_columns,
    _sqlite_from_dict,
    _duckdb_append_columns,
]


def _arrow_table(data: dict[str, list[Any]]) -> Any:
    return _builders().arrow_table(data)


def _arrow_array_columns(data: dict[str, list[Any]]) -> Any:
    return pa.table({name: _builders().arrow_array(values, column=name) for name, values in data.items()})


_TIME_FIRSTS: list[Any] = [
    np.datetime64("2024-01-01T00:00", "s"),
    pd.Timestamp("2024-01-01 00:00:00.000000001"),
    np.datetime64("2024-01-01T00:00:00.000000001", "ns"),
    datetime(2024, 1, 1),
    datetime(2024, 1, 1, tzinfo=UTC),
    date(2024, 1, 1),
]
_TIME_FIRST_IDS = ["second_unit", "pd_ns", "np_ns", "naive_datetime", "aware_datetime", "date"]

_DATETIME64_ENTRY_POINTS: list[Callable[[dict[str, list[Any]]], Any]] = [
    *[build for build in _ENTRY_POINTS if build is not _sqlite_from_dict],
    _arrow_table,
    _arrow_array_columns,
]

# The datetime64 entry points plus SQLite, which rejects mixed time and non-time cells too.
_MIX_ENTRY_POINTS: list[Callable[[dict[str, list[Any]]], Any]] = [
    *_DATETIME64_ENTRY_POINTS,
    _sqlite_from_dict,
    _sqlite_append_columns,
]

# The positional-append builders append to a two-row base, and this test needs three cells.
_GAP_MIX_ENTRY_POINTS = [
    b
    for b in _MIX_ENTRY_POINTS
    if b not in (_append_columns, _polars_append_columns, _polars_lazy_append_columns, _sqlite_append_columns)
]

# SQLite has no list or struct cells.
_NESTED_ENTRY_POINTS = [build for build in _ENTRY_POINTS if build is not _sqlite_from_dict]


_NS_NY = pa.timestamp("ns", tz="America/New_York")
_NS_A = pd.Timestamp("2024-03-10 12:00:00.123456789", tz="America/New_York")
_NS_B = pd.Timestamp("2024-11-03 09:30:00.000000001", tz="America/New_York")
_ZONED_SHAPES: dict[str, Callable[[], pa.Array]] = {
    "flat": lambda: pa.array([_NS_A, None, _NS_B], _NS_NY),
    "struct": lambda: pa.array(
        [{"t": _NS_A, "n": 1}, {"t": None, "n": 2}, None], pa.struct([("t", _NS_NY), ("n", pa.int64())])
    ),
    "list": lambda: pa.array([[_NS_A, None], [], None], pa.list_(_NS_NY)),
    "large_list": lambda: pa.array([[_NS_A, None], [], None], pa.large_list(_NS_NY)),
    "fixed_size_list": lambda: pa.array([[_NS_A, None], [_NS_B, _NS_A], None], pa.list_(_NS_NY, 2)),
    "list_of_struct": lambda: pa.array([[{"t": _NS_A}, {"t": None}], [], None], pa.list_(pa.struct([("t", _NS_NY)]))),
    "map": lambda: pa.array([[("k", _NS_A), ("j", None)], [], None], pa.map_(pa.string(), _NS_NY)),
    "dictionary": lambda: pa.array([_NS_A, None, _NS_B], _NS_NY).dictionary_encode(),
}


@ENV_VALUES
@pytest.mark.usefixtures("ignore_timezone_env")
class TestEntryPointsKeepNonUtcInstants:
    @pytest.mark.usefixtures("new_york_local")
    def test_polars_struct_naive_sibling_field_keeps_wall_time(self) -> None:
        table = _arrow_of(_polars_framework({"t": [{"a": NOON_NY, "b": _NAIVE}]}))
        row = table.column("t").to_pylist()[0]
        assert row["b"] == _NAIVE
        assert row["b"].tzinfo is None
        assert row["a"].astimezone(UTC) == NOON_NY.astimezone(UTC)

    @pytest.mark.parametrize("zone_source", ["zoneinfo", "dateutil"])
    @pytest.mark.parametrize("build", _ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_keeps_instants_and_zone(
        self, build: Callable[[dict[str, list[Any]]], Any], zone_source: str
    ) -> None:
        if zone_source == "dateutil":
            tz: Any = pytest.importorskip("dateutil.tz").gettz("America/New_York")
        else:
            tz = NY
        values = [NOON_NY.replace(tzinfo=tz), LATER_NY.replace(tzinfo=tz)]
        table = _arrow_of(build({"t": values}))
        field_type = table.schema.field("t").type
        assert pa.types.is_timestamp(field_type)
        assert field_type.tz == "America/New_York"
        assert _utc(table.column("t").to_pylist()) == _utc([NOON_NY, LATER_NY])

    @pytest.mark.parametrize("zone_source", ["zoneinfo", "dateutil"])
    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_nested_keeps_instants_and_zone(
        self, build: Callable[[dict[str, list[Any]]], Any], zone_source: str
    ) -> None:
        if zone_source == "dateutil":
            tz: Any = pytest.importorskip("dateutil.tz").gettz("America/New_York")
        else:
            tz = NY
        values = [[NOON_NY.replace(tzinfo=tz), None], [LATER_NY.replace(tzinfo=tz)]]
        table = _arrow_of(build({"t": values}))
        field_type = table.schema.field("t").type
        assert pa.types.is_list(field_type) or pa.types.is_large_list(field_type)
        assert pa.types.is_timestamp(field_type.value_type)
        assert field_type.value_type.tz == "America/New_York"
        assert _utc_nested(table.column("t").to_pylist()) == _utc_nested(values)

    @pytest.mark.parametrize("hours", [5, -3], ids=["plus_05", "minus_03"])
    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_nested_keeps_whole_hour_offset(
        self, build: Callable[[dict[str, list[Any]]], Any], hours: int
    ) -> None:
        offset = timezone(timedelta(hours=hours))
        values: list[list[datetime | None]] = [[NOON_NY.astimezone(offset), None], [LATER_NY.astimezone(offset)]]
        got = _arrow_of(build({"t": values})).column("t").to_pylist()
        assert _utc_nested(got) == _utc_nested(values)
        offsets = [[None if v is None else v.utcoffset() for v in row] for row in got]
        assert offsets == [[None if v is None else v.utcoffset() for v in row] for row in values]

    @pytest.mark.parametrize("first", [NOON_NY, pd.Timestamp(NOON_NY)], ids=["datetime", "pd_timestamp"])
    @pytest.mark.parametrize("build", _ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_keeps_nat_gap(self, build: Callable[[dict[str, list[Any]]], Any], first: Any) -> None:
        table = _arrow_of(build({"t": [first, pd.NaT]}))
        field_type = table.schema.field("t").type
        assert pa.types.is_timestamp(field_type)
        assert field_type.tz == "America/New_York"
        assert _utc(table.column("t").to_pylist()) == [NOON_NY.astimezone(UTC), None]

    @pytest.mark.parametrize("shape", ["struct", "list_of_struct", "struct_of_list", "struct_in_struct"])
    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_struct_keeps_instants_and_zone_per_field(
        self, build: Callable[[dict[str, list[Any]]], Any], shape: str
    ) -> None:
        plus5 = timezone(timedelta(hours=5))
        ny, off = NOON_NY, LATER_NY.astimezone(plus5)

        def row(stamp: Any, at: Any, n: Any) -> dict[str, Any]:
            return {"ny": stamp, "off": at, "n": n}

        rows = [row(ny, off, 1), row(pd.NaT, None, 2.5)]
        want_rows = [row(ny, off, 1.0), row(None, None, 2.5)]
        cells: dict[str, Callable[[list[Any]], list[Any]]] = {
            "struct": lambda r: [r[0], r[1]],
            "list_of_struct": lambda r: [r, None],
            "struct_of_list": lambda r: [{k: [r[0][k], r[1][k]] for k in r[0]}, None],
            "struct_in_struct": lambda r: [{"s": r[0]}, {"s": r[1]}],
        }
        values = cells[shape](rows)
        want = cells[shape](want_rows)
        table = _arrow_of(build({"t": values}))
        got = table.column("t").to_pylist()
        assert _utc_nested(got) == _utc_nested(want)
        field_type = table.schema.field("t").type
        while not pa.types.is_struct(field_type):
            field_type = field_type.value_type
        if shape == "struct_in_struct":
            field_type = field_type.field("s").type
        names = {f.name: f.type for f in field_type}
        ny_type = names["ny"].value_type if shape == "struct_of_list" else names["ny"]
        assert ny_type.tz == "America/New_York"
        first = got[0]
        if shape == "list_of_struct":
            first = first[0]
        if shape == "struct_in_struct":
            first = first["s"]
        off_value = first["off"][0] if shape == "struct_of_list" else first["off"]
        assert off_value.utcoffset() == off.utcoffset()

    @pytest.mark.parametrize("hours", [5, -3], ids=["plus_05", "minus_03"])
    @pytest.mark.parametrize("build", _ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_keeps_whole_hour_offset(self, build: Callable[[dict[str, list[Any]]], Any], hours: int) -> None:
        offset = timezone(timedelta(hours=hours))
        values = [NOON_NY.astimezone(offset), LATER_NY.astimezone(offset)]
        table = _arrow_of(build({"t": values}))
        assert pa.types.is_timestamp(table.schema.field("t").type)
        got = table.column("t").to_pylist()
        assert _utc(got) == _utc(values)
        assert [v.utcoffset() for v in got] == [v.utcoffset() for v in values]

    @pytest.mark.parametrize(
        "values",
        [
            [NOON_NY, LATER_NY],
            [NOON_NY.astimezone(KOLKATA), LATER_NY],
            [NOON_NY.astimezone(KOLKATA), None, LATER_NY],
            [NOON_NY.astimezone(KOLKATA), pd.NaT, LATER_NY],
        ],
        ids=["same_zone", "kolkata_and_ny", "kolkata_none_ny", "kolkata_nat_ny"],
    )
    def test_value_set_keeps_instants_and_zone(self, values: list[Any]) -> None:
        column = pa.array([NOON_NY.astimezone(UTC)], type=pa.timestamp("us", tz="America/New_York"))
        result = value_set(column, values)
        assert result.type == pa.timestamp("us", tz="America/New_York")
        assert _utc(result.to_pylist()) == _utc(values)

    def test_value_set_on_dictionary_column_with_aware_values_keeps_instants_and_zone(self) -> None:
        values = [NOON_NY.astimezone(KOLKATA), LATER_NY.astimezone(KOLKATA)]
        column = pa.array(_utc([NOON_NY, LATER_NY]), type=pa.timestamp("us", tz="America/New_York")).dictionary_encode()
        result = value_set(column, values)
        assert result.type == pa.timestamp("us", tz="America/New_York")
        assert _utc(result.to_pylist()) == _utc(values)

    def test_value_set_naive_values_on_aware_column_stay_naive(self) -> None:
        column = pa.array([NOON_NY.astimezone(UTC)], type=pa.timestamp("us", tz="America/New_York"))
        assert value_set(column, [_NAIVE]).type == pa.timestamp("us")

    @pytest.mark.parametrize("rows", [3, 0], ids=["rows", "zero_rows"])
    @pytest.mark.parametrize("shape", list(_ZONED_SHAPES), ids=list(_ZONED_SHAPES))
    def test_arrow_to_pandas_keeps_instants_zone_and_ns_digits(self, shape: str, rows: int) -> None:
        column = _ZONED_SHAPES[shape]().slice(0, rows)
        table = pa.table({"t": column})

        df = _builders().arrow_to_pandas(table)

        if shape in ("flat", "dictionary"):
            assert df["t"].dtype == pd.DatetimeTZDtype("ns", "America/New_York")
        else:
            assert df["t"].dtype == pd.ArrowDtype(column.type)
        want = column.dictionary_decode() if shape == "dictionary" else column
        back = pa.Table.from_pandas(df).column("t").combine_chunks()
        assert back.type == want.type
        assert back.equals(want)

    @pytest.mark.parametrize(
        ("arr", "integer_object_nulls", "dtype", "first"),
        [
            (pa.array([2**53 + 1, None], pa.int64()), False, "Int64", [2**53 + 1]),
            (pa.array([[2**53 + 1, None], [1]], pa.list_(pa.int64())), False, object, [2**53 + 1, None]),
            (pa.array([2**53 + 1, None], pa.int64()), True, object, [2**53 + 1]),
        ],
        ids=["flat", "nested", "integer_object_nulls"],
    )
    def test_arrow_to_pandas_keeps_integers_exact_by_default(
        self, arr: Any, integer_object_nulls: bool, dtype: Any, first: list[Any]
    ) -> None:
        column = _builders().arrow_to_pandas(pa.table({"c": arr}), integer_object_nulls=integer_object_nulls)["c"]

        cell = column.tolist()[0]
        values = list(cell) if isinstance(cell, list | np.ndarray) else [cell]
        assert column.dtype == dtype
        assert values == first
        assert all(v is None or type(v) is int for v in values)

    def test_arrow_to_pandas_caller_mapper_wins_for_an_int_type(self) -> None:
        table = pa.table({"c": pa.array([2**53 + 1, None], pa.int64())})

        df = _builders().arrow_to_pandas(table, types_mapper={pa.int64(): pd.ArrowDtype(pa.int64())}.get)

        assert df["c"].dtype == pd.ArrowDtype(pa.int64())

    def test_arrow_to_pandas_keeps_an_arrow_backed_int_column_the_first_read_restores(self) -> None:
        df = pd.DataFrame({"c": pd.array([2**53 + 1, None], dtype="int64[pyarrow]")})

        out = _builders().arrow_to_pandas(pa.Table.from_pandas(df))

        assert out["c"].dtype == pd.ArrowDtype(pa.int64())
        assert out["c"].tolist()[0] == 2**53 + 1
        assert out["c"].isna().tolist() == [False, True]

    def test_arrow_to_pandas_composes_with_a_caller_types_mapper(self) -> None:
        decimal = pa.decimal128(10, 2)
        table = pa.table(
            {
                "zoned": _ZONED_SHAPES["flat"](),
                "nested": _ZONED_SHAPES["list"](),
                "naive": pa.array([_NAIVE, None, _NAIVE], pa.timestamp("us")),
                "naive_list": pa.array([[_NAIVE, None], [], None], pa.list_(pa.timestamp("us"))),
                "i": pa.array([1, 2, 3], pa.int64()),
                "f": pa.array([1.5, None, 2.5], pa.float64()),
                "s": pa.array(["a", None, "c"], pa.string()),
                "d": pa.array([Decimal("1.10"), None, Decimal("2.20")], decimal),
            }
        )

        df = _builders().arrow_to_pandas(table, types_mapper={decimal: pd.ArrowDtype(decimal)}.get)
        plain = table.select(["naive", "naive_list", "i", "f", "s"]).to_pandas()

        assert df["d"].dtype == pd.ArrowDtype(decimal)
        assert df["nested"].dtype == pd.ArrowDtype(table.schema.field("nested").type)
        assert df["zoned"].dtype == pd.DatetimeTZDtype("ns", "America/New_York")
        assert df["naive_list"].dtype == plain["naive_list"].dtype
        assert not isinstance(df["naive_list"].dtype, pd.ArrowDtype)
        pd.testing.assert_frame_equal(df[["naive", "i", "f", "s"]], plain[["naive", "i", "f", "s"]])
        for got, want in zip(df["naive_list"], plain["naive_list"]):
            assert (got is None and want is None) or np.array_equal(got, want, equal_nan=True)


@pytest.mark.parametrize(
    "values, want_type, want_values",
    [
        pytest.param([_NAIVE, pd.NaT], pa.timestamp("us"), [_NAIVE, None], id="naive_nat"),
        pytest.param([pd.Timestamp(_NAIVE), pd.NaT], pa.timestamp("us"), [_NAIVE, None], id="pd_nat"),
        pytest.param([pd.Timestamp(_NAIVE), None], pa.timestamp("us"), [_NAIVE, None], id="pd_none"),
        pytest.param([pd.NaT, pd.NaT], None, [None, None], id="all_nat"),
        pytest.param([_NAIVE, _NP_NAT], pa.timestamp("us"), [_NAIVE, None], id="naive_np_nat"),
        pytest.param([_NP_NAT, _NP_NAT], None, [None, None], id="all_np_nat"),
    ],
)
@pytest.mark.parametrize("build", _ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
def test_dict_build_naive_nat_list(
    build: Callable[[dict[str, list[Any]]], Any],
    values: list[Any],
    want_type: pa.DataType | None,
    want_values: list[Any],
) -> None:
    table = _arrow_of(build({"t": values}))
    if want_type is None:  # all-NaT builds like all-None, except SQLite from_dict (timestamp)
        want_type = (
            pa.timestamp("us")
            if build is _sqlite_from_dict
            else _arrow_of(build({"t": [None, None]})).schema.field("t").type
        )
    assert table.schema.field("t").type == want_type
    assert table.column("t").to_pylist() == want_values


@pytest.mark.parametrize("gap", [pd.NaT, _NP_NAT], ids=["pd_nat", "np_nat"])
@pytest.mark.parametrize(
    "shape",
    [
        lambda g: [[_NAIVE, g], [_NAIVE]],
        lambda g: [{"a": _NAIVE, "b": 1}, {"a": g, "b": 2}],
    ],
    ids=["nested_list", "struct"],
)
@pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
def test_dict_build_nested_nat_matches_none(
    build: Callable[[dict[str, list[Any]]], Any], shape: Callable[[Any], list[Any]], gap: Any
) -> None:
    got = _arrow_of(build({"t": shape(gap)}))
    want = _arrow_of(build({"t": shape(None)}))
    assert got.schema.field("t").type == want.schema.field("t").type
    assert got.column("t").to_pylist() == want.column("t").to_pylist()


class TestBuildsDatetime64Cells:
    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cell, expected",
        [
            (np.datetime64("2024-03-05", "D"), datetime(2024, 3, 5)),
            (np.datetime64("2024-03-05T01:02:03", "s"), datetime(2024, 3, 5, 1, 2, 3)),
            (np.datetime64("2024-03-05T01:02:03.123456", "us"), datetime(2024, 3, 5, 1, 2, 3, 123456)),
            (np.datetime64("2024-03-05T01:02:03.123", "ms"), datetime(2024, 3, 5, 1, 2, 3, 123000)),
            (np.datetime64("3000-01-01T00:00:00", "us"), datetime(3000, 1, 1)),
            (np.datetime64("2024-03", "M"), datetime(2024, 3, 1)),
            (np.datetime64("2024", "Y"), datetime(2024, 1, 1)),
            (
                np.datetime64("2024-03-07", "W"),
                np.datetime64("2024-03-07", "W").astype("datetime64[us]").item(),
            ),
        ],
        ids=["days", "seconds", "microseconds", "milliseconds", "year_3000", "months", "years", "weeks"],
    )
    def test_cells_without_nanosecond_digits_keep_their_value(
        self, build: Callable[[dict[str, list[Any]]], Any], cell: Any, expected: datetime
    ) -> None:
        table = _arrow_of(build({"t": [cell, None]}))

        assert table.column("t").to_pylist() == [expected, None]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_cells_with_nanosecond_digits_are_held_exactly(self, build: Callable[[dict[str, list[Any]]], Any]) -> None:
        cell = np.datetime64("2024-03-05T01:02:03.123456789", "ns")

        table = _arrow_of(build({"t": [cell, None]}))

        assert table.schema.field("t").type == pa.timestamp("ns")
        assert table.column("t").cast(pa.int64()).to_pylist() == [cell.astype("int64"), None]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_object_series_of_nanosecond_timestamps_is_held_exactly(
        self, build: Callable[[dict[str, list[Any]]], Any]
    ) -> None:
        stamp = pd.Timestamp("2024-03-05T01:02:03.123456789")
        series = pd.Series([stamp, None], dtype=object)

        table = _arrow_of(build({"t": series}))

        assert table.schema.field("t").type == pa.timestamp("ns")
        assert table.column("t").cast(pa.int64()).to_pylist() == [stamp.value, None]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_plain_datetime_mixed_with_nanosecond_timestamp_is_held_exactly(
        self, build: Callable[[dict[str, list[Any]]], Any]
    ) -> None:
        plain = datetime(2024, 3, 5, 1, 2, 3, 123456)
        stamp = pd.Timestamp("2024-03-05T01:02:03.123456789")

        table = _arrow_of(build({"t": [plain, stamp]}))

        assert table.schema.field("t").type == pa.timestamp("ns")
        assert table.column("t").cast(pa.int64()).to_pylist() == [pd.Timestamp(plain).value, stamp.value]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize("coarse", ["D", "M", "Y"])
    def test_coarse_cell_mixed_with_nanosecond_timestamp_is_held_exactly(
        self, build: Callable[[dict[str, list[Any]]], Any], coarse: str
    ) -> None:
        day: Any = np.datetime64("2024-03-05" if coarse == "D" else "2024-03" if coarse == "M" else "2024", coarse)  # type: ignore[call-overload]
        stamp = pd.Timestamp("2024-03-05T01:02:03.123456789")

        table = _arrow_of(build({"t": [day, stamp]}))

        assert table.schema.field("t").type == pa.timestamp("ns")
        assert table.column("t").cast(pa.int64()).to_pylist() == [
            day.astype("datetime64[ns]").astype("int64"),
            stamp.value,
        ]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize("coarse", ["D", "M", "Y"])
    def test_coarse_cell_mixed_with_plain_datetime_builds_wall_time(
        self, build: Callable[[dict[str, list[Any]]], Any], coarse: str
    ) -> None:
        day: Any = np.datetime64("2024-03-05" if coarse == "D" else "2024-03" if coarse == "M" else "2024", coarse)  # type: ignore[call-overload]
        plain = datetime(2024, 3, 5, 1, 2, 3, 123456)
        first = {"D": datetime(2024, 3, 5), "M": datetime(2024, 3, 1), "Y": datetime(2024, 1, 1)}[coarse]

        table = _arrow_of(build({"t": [day, plain]}))

        assert table.column("t").to_pylist() == [first, plain]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_microsecond_cell_mixed_with_plain_datetime_builds_exactly(
        self, build: Callable[[dict[str, list[Any]]], Any]
    ) -> None:
        cell = np.datetime64("2024-03-05T01:02:03.123456", "us")
        plain = datetime(2024, 3, 6, 4, 5, 6, 654321)

        table = _arrow_of(build({"t": [cell, plain]}))

        assert table.column("t").to_pylist() == [datetime(2024, 3, 5, 1, 2, 3, 123456), plain]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_microsecond_cell_mixed_with_nanosecond_timestamp_is_held_exactly(
        self, build: Callable[[dict[str, list[Any]]], Any]
    ) -> None:
        cell = np.datetime64("2024-03-05T01:02:03.123456", "us")
        stamp = pd.Timestamp("2024-03-05T01:02:03.123456789")

        table = _arrow_of(build({"t": [cell, stamp]}))

        assert table.schema.field("t").type == pa.timestamp("ns")
        assert table.column("t").cast(pa.int64()).to_pylist() == [
            cell.astype("datetime64[ns]").astype("int64"),
            stamp.value,
        ]

    @pytest.mark.parametrize(
        "build, ns",
        [
            *[(b, ns) for b in _DATETIME64_ENTRY_POINTS for ns in (False, True)],
            (_sqlite_from_dict, False),
            (_sqlite_append_columns, False),
        ],
        ids=lambda v: v.__name__.lstrip("_") if callable(v) else ("ns" if v else "us"),
    )
    @pytest.mark.parametrize("gap", [np.nan, pd.NA], ids=["nan", "pd_na"])
    @pytest.mark.parametrize("container", ["list", "object_series"])
    @pytest.mark.parametrize("order", ["gap_last", "gap_first"])
    def test_temporal_column_with_float_gaps_builds_none(
        self, build: Callable[[dict[str, list[Any]]], Any], ns: bool, gap: Any, container: str, order: str
    ) -> None:
        stamp = pd.Timestamp("2024-01-01 00:00:00.000000001") if ns else pd.Timestamp("2024-01-01")
        cells = [stamp, gap] if order == "gap_last" else [gap, stamp]
        column: Any = cells if container == "list" else pd.Series(cells, dtype=object)

        table = _arrow_of(build({"t": column}))

        want = stamp.value if ns else stamp.value // 1000
        assert table.column("t").cast(pa.int64()).to_pylist() == ([want, None] if order == "gap_last" else [None, want])
        assert table.schema.field("t").type == pa.timestamp("ns" if ns else "us")

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells, expected",
        [
            ([[np.datetime64("2024-03-05", "D")], None], [[datetime(2024, 3, 5)], None]),
            ([{"a": np.datetime64("2024-03-05", "D")}, None], [{"a": datetime(2024, 3, 5)}, None]),
            ([[np.datetime64("2024-03", "M")], None], [[datetime(2024, 3, 1)], None]),
            (
                [[np.datetime64("2024-03-05", "D"), datetime(2024, 3, 5, 1, 2, 3, 123456)], None],
                [[datetime(2024, 3, 5), datetime(2024, 3, 5, 1, 2, 3, 123456)], None],
            ),
        ],
        ids=["day_in_list", "day_in_struct", "month_in_list", "day_mixed_with_datetime"],
    )
    def test_nested_coarse_or_mixed_cells_become_naive_datetimes(
        self, build: Callable[[dict[str, list[Any]]], Any], cells: list[Any], expected: list[Any]
    ) -> None:
        table = _arrow_of(build({"t": cells}))

        assert table.column("t").to_pylist() == expected

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize("shape", ["list", "struct"])
    def test_nested_nanosecond_cells_are_held_exactly(
        self, build: Callable[[dict[str, list[Any]]], Any], shape: str
    ) -> None:
        cell = np.datetime64("2024-03-05T01:02:03.123456789", "ns")

        table = _arrow_of(build({"t": [[cell] if shape == "list" else {"a": cell}, None]}))

        field_type = table.schema.field("t").type
        leaf_type = field_type.value_type if shape == "list" else field_type.field("a").type
        assert leaf_type == pa.timestamp("ns")
        row = table.column("t").to_pylist()[0]
        leaf = row[0] if shape == "list" else row["a"]
        assert pd.Timestamp(leaf).value == cell.astype("int64")

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "leaves, texts",
        [
            ([np.datetime64("2024-03-05T01:02:03.123456789", "ns"), datetime(2024, 3, 5)], []),
            (
                [pd.Timestamp("2024-01-01 00:00:00.000000001"), datetime(3000, 1, 1)],
                ["nanosecond range"],
            ),
            (
                [pd.Timestamp("2024-01-01 00:00:00.000000001"), datetime(1500, 1, 1)],
                ["nanosecond range"],
            ),
            (
                [pd.Timestamp("2024-01-01 00:00:00.000000001", tz="UTC"), datetime(3000, 1, 1, tzinfo=UTC)],
                ["nanosecond range"],
            ),
        ],
        ids=["mixed_with_datetime", "naive_year_3000", "naive_year_1500", "aware_year_3000"],
    )
    def test_nested_nanosecond_cell_mixed_with_datetime_raises_naming_column_and_field(
        self, build: Callable[[dict[str, list[Any]]], Any], leaves: list[Any], texts: list[str]
    ) -> None:
        cells = [{"wide_field": leaves}, None]

        with pytest.raises(TimeValueError) as error:
            build({"t": cells})

        assert "Column 't' field 'wide_field'" in str(error.value)
        for text in texts:
            assert text in str(error.value)

    @pytest.mark.parametrize("build", _MIX_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize("order", ["time_first", "time_later"])
    @pytest.mark.parametrize("other", [3, 1.5, "x", Decimal("1")], ids=["int", "float", "string", "decimal"])
    @pytest.mark.parametrize("time", _TIME_FIRSTS, ids=_TIME_FIRST_IDS)
    def test_time_column_with_a_non_time_cell_raises_naming_the_column(
        self, build: Callable[[dict[str, list[Any]]], Any], time: Any, other: Any, order: str
    ) -> None:
        cells = [time, other] if order == "time_first" else [other, time]
        with pytest.raises(ValueError) as error:
            build({"t": cells})
        assert "Column 't'" in str(error.value)
        assert "cannot be mixed" in str(error.value)

    @pytest.mark.parametrize("build", _GAP_MIX_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize("gap", [None, float("nan"), pd.NA], ids=["none", "nan", "pd_na"])
    def test_gap_first_time_cell_then_string_raises_cannot_be_mixed(
        self, build: Callable[[dict[str, list[Any]]], Any], gap: Any
    ) -> None:
        with pytest.raises(ValueError) as error:
            build({"t": [gap, pd.Timestamp("2024-01-01 00:00:00.000000001"), "x"]})
        assert "Column 't'" in str(error.value)
        assert "cannot be mixed" in str(error.value)

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells",
        [
            [[pd.Timestamp("2024-01-01")], ["x"]],
            [["x"], [pd.Timestamp("2024-01-01")]],
            [[datetime(2024, 1, 1)], [3]],
            [[3], [datetime(2024, 1, 1)]],
            [[datetime(2024, 1, 1), 3], None],
            [(datetime(2024, 1, 1), 3), None],
            [np.array([datetime(2024, 1, 1), 3], dtype=object), None],
        ],
        ids=[
            "ts_then_string",
            "string_then_ts",
            "dt_then_int",
            "int_then_dt",
            "one_list_cell",
            "one_tuple_cell",
            "object_ndarray_cell",
        ],
    )
    def test_nested_time_column_with_a_non_time_leaf_raises_naming_the_column(
        self, build: Callable[[dict[str, list[Any]]], Any], cells: list[Any]
    ) -> None:
        with pytest.raises(ValueError) as error:
            build({"t": cells})
        assert "Column 't'" in str(error.value)
        assert "cannot be mixed" in str(error.value)

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells",
        [
            [{"a": pd.Timestamp("2024-01-01")}, {"a": "x"}],
            [{"a": 3}, {"a": datetime(2024, 1, 1)}],
            [[{"a": pd.Timestamp("2024-01-01")}], [{"a": "x"}]],
            [{"a": [datetime(2024, 1, 1)]}, {"a": [3]}],
        ],
        ids=["ts_then_string", "int_then_dt", "struct_in_list", "list_in_struct"],
    )
    def test_struct_field_with_a_non_time_leaf_raises_naming_the_field(
        self, build: Callable[[dict[str, list[Any]]], Any], cells: list[Any]
    ) -> None:
        with pytest.raises(ValueError) as error:
            build({"t": cells})
        assert "Column 't' field 'a'" in str(error.value)
        assert "cannot be mixed" in str(error.value)

    @pytest.mark.parametrize("build", _MIX_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells",
        [
            ["x", pd.NaT],
            [1.5, float("nan")],
        ],
        ids=["string_nat", "float_nan"],
    )
    def test_non_time_column_still_builds(self, build: Callable[[dict[str, list[Any]]], Any], cells: list[Any]) -> None:
        build({"t": cells})

    @pytest.mark.parametrize("build", _MIX_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells, expected",
        [
            ([3, pd.NA], [3, None]),
            ([pd.NA, "a"], [None, "a"]),
            ([1.5, pd.NA], [1.5, None]),
            ([True, pd.NA], [True, None]),
            ([3, pd.NaT], [3, None]),
            ([3, np.datetime64("NaT")], [3, None]),
            ([3, None], [3, None]),
            ([None, pd.NaT], [None, None]),
        ],
        ids=["int", "string_first", "float", "bool", "int_nat", "int_np_nat", "int_none", "all_gaps"],
    )
    @pytest.mark.parametrize("container", [list, lambda v: np.array(v, dtype=object)], ids=["list", "object_ndarray"])
    def test_non_time_column_maps_gaps_to_null(
        self,
        build: Callable[[dict[str, list[Any]]], Any],
        cells: list[Any],
        expected: list[Any],
        container: Callable[[list[Any]], Any],
    ) -> None:
        got = _arrow_of(build({"t": container(cells)})).column("t").to_pylist()
        assert got == expected
        assert [type(v) for v in got] == [type(v) for v in expected]

    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells, expected",
        [
            ([[1, pd.NA], None], [[1, None], None]),
            ([{"a": 1}, {"a": pd.NA}], [{"a": 1}, {"a": None}]),
        ],
        ids=["list", "struct"],
    )
    def test_nested_pd_na_maps_to_null(
        self, build: Callable[[dict[str, list[Any]]], Any], cells: list[Any], expected: list[Any]
    ) -> None:
        assert _arrow_of(build({"t": cells})).column("t").to_pylist() == expected

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_non_time_float_lists_still_build(self, build: Callable[[dict[str, list[Any]]], Any]) -> None:
        build({"t": [[1.5, 2.5], [3.0]]})

    @pytest.mark.parametrize("build", _POLARS_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_polars_all_date_column_with_gap_still_builds(self, build: Callable[[dict[str, list[Any]]], Any]) -> None:
        table = _arrow_of(build({"d": [date(2024, 1, 1), None]}))

        assert table.schema.field("d").type == pa.date32()
        assert table.column("d").to_pylist() == [date(2024, 1, 1), None]

    @pytest.mark.parametrize("build", _MIX_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "container",
        [lambda v: pd.Series(v, dtype=object), lambda v: np.array(v, dtype=object)],
        ids=["series", "ndarray"],
    )
    @pytest.mark.parametrize("other", ["x", 3], ids=["string", "int"])
    @pytest.mark.parametrize("order", ["time_first", "time_later"])
    def test_object_container_time_cell_and_non_time_cell_raises_cannot_be_mixed(
        self,
        build: Callable[[dict[str, list[Any]]], Any],
        container: Callable[[list[Any]], Any],
        other: Any,
        order: str,
    ) -> None:
        time = pd.Timestamp("2024-01-01 00:00:00.000000001")
        cells = [time, other] if order == "time_first" else [other, time]
        values: Any = container(cells)
        with pytest.raises(ValueError) as error:
            build({"t": values})
        assert "Column 't'" in str(error.value)
        assert "cannot be mixed" in str(error.value)

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "cells",
        [
            [np.datetime64("3000-01-01", "us"), pd.Timestamp("2024-01-01 00:00:00.000000001")],
            [pd.Timestamp("2024-01-01 00:00:00.000000001"), datetime(3000, 1, 1)],
            [pd.Timestamp("2024-01-01 00:00:00.000000001", tz="UTC"), datetime(3000, 1, 1, tzinfo=UTC)],
        ],
        ids=["datetime64", "naive_year_3000", "aware_year_3000"],
    )
    def test_year_3000_with_nanosecond_digits_raises_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any], cells: list[Any]
    ) -> None:
        with pytest.raises(TimeValueError) as error:
            build({"wide": cells})
        message = str(error.value)
        assert "Column 'wide'" in message
        assert "nanosecond range" in message

    @pytest.mark.parametrize("build", _POLARS_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_picosecond_cell_below_nanosecond_raises_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any]
    ) -> None:
        with pytest.raises(TimeValueError) as error:
            build({"ps": [np.datetime64(1001, "ps"), np.datetime64(2000, "ps")]})
        assert "ps" in str(error.value)

    @pytest.mark.parametrize("build", _POLARS_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_year_3000_timestamp_with_datetime64_builds_at_microseconds(
        self, build: Callable[[dict[str, list[Any]]], Any]
    ) -> None:
        table = _arrow_of(build({"t": [pd.Timestamp("3000-01-01"), np.datetime64("2024-01-01")]}))

        assert table.schema.field("t").type == pa.timestamp("us")
        assert table.column("t").to_pylist() == [datetime(3000, 1, 1), datetime(2024, 1, 1)]


# The positional appends add onto a two-row base, so three-cell cases cannot run on them.
_POSITIONAL_APPENDS = (_append_columns, _polars_append_columns, _polars_lazy_append_columns, _duckdb_append_columns)

# (id, values, polars message fragment, has three cells)
_NUMBER_BESIDE_CASES: list[tuple[str, list[Any], str, bool]] = [
    ("bool_float", [True, 2.5], "Column 'c'", False),
    ("float_text", [2.5, "x"], "Column 'c'", False),
    ("nested_int_text", [[1, "x"], None], "Column 'c'", False),
    ("numpy_bool_float", [np.True_, 2.5], "Column 'c'", False),
    ("float_bytes", [2.5, b"x"], "Column 'c'", False),
    ("struct_int_text", [{"a": 1}, {"a": "x"}], "Column 'c' field 'a'", False),
    ("bool_int_float", [True, 1, 2.5], "Column 'c'", True),
    ("int_float_text", [1, 2.5, "x"], "Column 'c'", True),
]


_DEC = Decimal("1.5")
_DEC_TYPE = pa.decimal128(2, 1)
_TD_MS = np.timedelta64(5, "ms")


def _leaf_type(arrow_type: pa.DataType) -> pa.DataType:
    while pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_struct(arrow_type):
        arrow_type = arrow_type.field("a").type if pa.types.is_struct(arrow_type) else arrow_type.value_type
    return arrow_type


_WIDE_DECIMAL = Decimal("1." + "1" * 39)


class TestMixedIntFloatCells:
    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values, expected",
        [
            pytest.param([1, 2.5], [1.0, 2.5], id="int_first"),
            pytest.param([2.5, 1], [2.5, 1.0], id="float_first"),
            pytest.param([2**53, 1.5], [float(2**53), 1.5], id="max_exact_int"),
            pytest.param([-(2**53), 1.5], [-float(2**53), 1.5], id="min_exact_int"),
            pytest.param((1, 2.5), [1.0, 2.5], id="tuple"),
            pytest.param(np.array([1, 2.5], dtype=object), [1.0, 2.5], id="object_ndarray"),
            pytest.param(pd.Series([1, 2.5], dtype=object), [1.0, 2.5], id="object_series"),
            pytest.param([np.int64(1), 2.5], [1.0, 2.5], id="np_int"),
            pytest.param([1, np.float64(2.5)], [1.0, 2.5], id="np_float"),
            pytest.param([np.float32(1.5), 1], [1.5, 1.0], id="np_float32_first"),
        ],
    )
    def test_int_and_float_cells_build_as_double(
        self, build: Callable[[dict[str, list[Any]]], Any], values: Any, expected: list[float]
    ) -> None:
        column = _arrow_of(build({"c": values})).column("c")

        assert column.type == pa.float64()
        assert column.to_pylist() == expected

    # _duckdb_append_columns appends onto a two-row base, so a third cell raises a length mismatch.
    @pytest.mark.parametrize(
        "build",
        [b for b in _GAP_MIX_ENTRY_POINTS if b is not _duckdb_append_columns],
        ids=lambda f: f.__name__.lstrip("_"),
    )
    @pytest.mark.parametrize("gap", [None, pd.NaT, pd.NA], ids=["none", "pd_nat", "pd_na"])
    def test_int_float_and_gap_cells_build_as_double(
        self, build: Callable[[dict[str, list[Any]]], Any], gap: Any
    ) -> None:
        column = _arrow_of(build({"c": [1, 2.5, gap]})).column("c")

        assert column.type == pa.float64()
        assert column.to_pylist() == [1.0, 2.5, None]

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize("container", [list, lambda v: np.array(v, dtype=object)], ids=["list", "object_ndarray"])
    def test_int_beside_nan_builds_as_double(
        self, build: Callable[[dict[str, list[Any]]], Any], container: Callable[[list[Any]], Any]
    ) -> None:
        column = _arrow_of(build({"c": container([1, float("nan")])})).column("c")

        values = column.to_pylist()
        assert column.type == pa.float64()
        assert values[0] == 1.0
        assert math.isnan(values[1])

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values",
        [
            pytest.param([2**53 + 1, 1.5], id="large_positive_first"),
            pytest.param([-(2**53) - 1, 1.5], id="large_negative_first"),
            pytest.param([1.5, 2**53 + 1], id="large_positive_last"),
            pytest.param([np.int64(2**53 + 1), 1.5], id="np_int64_large"),
        ],
    )
    def test_int_beyond_exact_double_raises_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any]
    ) -> None:
        with pytest.raises(ValueError, match="Column 'c'"):
            build({"c": values})

    @pytest.mark.parametrize(
        "build, values, polars_where",
        [
            pytest.param(b, values, where, id=f"{b.__name__.lstrip('_')}-{case}")
            for case, values, where, three_cells in _NUMBER_BESIDE_CASES
            for b in _DATETIME64_ENTRY_POINTS
            if not three_cells or b not in _POSITIONAL_APPENDS
        ],
    )
    def test_number_beside_bool_or_text_raises_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any], polars_where: str
    ) -> None:
        with pytest.raises(ValueError, match="Column 'c'") as error:
            build({"c": values})
        if build in _POLARS_ENTRY_POINTS:
            assert polars_where in str(error.value)

    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values, expected",
        [
            pytest.param([[1, 2.5], None], [[1.0, 2.5], None], id="list"),
            pytest.param([(1, 2.5), None], [[1.0, 2.5], None], id="tuple_cells"),
            pytest.param([{"a": 1}, {"a": 2.5}], [{"a": 1.0}, {"a": 2.5}], id="struct"),
            pytest.param([{"a": [1, 2]}, {"a": [2.5]}], [{"a": [1.0, 2.0]}, {"a": [2.5]}], id="list_in_struct"),
            pytest.param([[1, pd.NaT], [2.5]], [[1.0, None], [2.5]], id="nested_gap"),
        ],
    )
    def test_nested_int_and_float_cells_build_as_double(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any], expected: list[Any]
    ) -> None:
        column = _arrow_of(build({"c": values})).column("c")

        assert _leaf_type(column.type) == pa.float64()
        assert column.to_pylist() == expected

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values, leaf, expected",
        [
            pytest.param([_DEC, 2], _DEC_TYPE, [_DEC, Decimal("2.0")], id="decimal_int"),
            pytest.param([2, _DEC], _DEC_TYPE, [Decimal("2.0"), _DEC], id="int_decimal"),
            pytest.param([[_DEC, 2], None], _DEC_TYPE, [[_DEC, Decimal("2.0")], None], id="decimal_int_in_list"),
            pytest.param(
                [{"a": _DEC}, {"a": 2}], _DEC_TYPE, [{"a": _DEC}, {"a": Decimal("2.0")}], id="decimal_int_in_struct"
            ),
            pytest.param(np.array([_DEC, 2], dtype=object), _DEC_TYPE, [_DEC, Decimal("2.0")], id="object_ndarray"),
            pytest.param([{b"a": 1}, {b"a": 2}], pa.int64(), [{"a": 1}, {"a": 2}], id="bytes_key_struct"),
            pytest.param([[1], np.array([2])], pa.int64(), [[1], [2]], id="list_beside_ndarray"),
            pytest.param([[1], np.array([2.5])], pa.float64(), [[1.0], [2.5]], id="list_beside_float_ndarray"),
            pytest.param(
                [{"a": [1]}, {"a": np.array([2.5])}],
                pa.float64(),
                [{"a": [1.0]}, {"a": [2.5]}],
                id="struct_list_beside_float_ndarray",
            ),
            pytest.param([np.array([1]), None], pa.int64(), [[1], None], id="ndarray_with_none"),
        ],
    )
    def test_cells_build_with_the_arrow_type(
        self, build: Callable[[dict[str, list[Any]]], Any], values: Any, leaf: pa.DataType, expected: list[Any]
    ) -> None:
        column = _arrow_of(build({"c": values})).column("c")

        assert _leaf_type(column.type) == leaf
        assert column.to_pylist() == expected

    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values, expected",
        [
            pytest.param([{"a": 1}, {"b": 2}], [{"a": 1, "b": None}, {"a": None, "b": 2}], id="disjoint_keys"),
            pytest.param([{"a": 1}, {"a": 2, "b": 3}], [{"a": 1, "b": None}, {"a": 2, "b": 3}], id="extra_key"),
            pytest.param([{}, {"a": 1}], [{"a": None}, {"a": 1}], id="empty_dict_first"),
            pytest.param(
                [{"x": {"a": 1}}, {"x": {"b": 2}}],
                [{"x": {"a": 1, "b": None}}, {"x": {"a": None, "b": 2}}],
                id="nested_disjoint_keys",
            ),
        ],
    )
    def test_dict_cells_with_differing_keys_build_the_union_struct(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any], expected: list[Any]
    ) -> None:
        column = _arrow_of(build({"c": values})).column("c")

        assert column.to_pylist() == expected

    # The duckdb builders read numpy durations as an interval, so they are excluded here.
    @pytest.mark.parametrize(
        "build",
        [
            b
            for b in _DATETIME64_ENTRY_POINTS
            if b not in (_duckdb_from_dict, _duckdb_framework, _duckdb_append_columns)
        ],
        ids=lambda f: f.__name__.lstrip("_"),
    )
    @pytest.mark.parametrize(
        "values, expected_type, expected",
        [
            pytest.param([_TD_MS, _TD_MS], pa.duration("ms"), [timedelta(milliseconds=5)] * 2, id="two_cells"),
            pytest.param([_TD_MS, None], pa.duration("ms"), [timedelta(milliseconds=5), None], id="with_none"),
            pytest.param(
                [_TD_MS, np.timedelta64("NaT")], pa.duration("ms"), [timedelta(milliseconds=5), None], id="with_nat"
            ),
            pytest.param(
                [timedelta(1), float("nan")], pa.duration("us"), [timedelta(1), None], id="timedelta_with_nan"
            ),
        ],
    )
    def test_duration_cells_build_as_duration(
        self,
        build: Callable[[dict[str, list[Any]]], Any],
        values: list[Any],
        expected_type: pa.DataType,
        expected: list[Any],
    ) -> None:
        column = _arrow_of(build({"c": values})).column("c")

        assert column.type == expected_type
        assert column.to_pylist() == expected

    @pytest.mark.parametrize("build", _DATETIME64_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values",
        [
            pytest.param([_DEC, 2.5], id="decimal_float"),
            pytest.param([_DEC, True], id="decimal_bool"),
            pytest.param([_DEC, "x"], id="decimal_text"),
            pytest.param([_TD_MS, 2.5], id="duration_float"),
            pytest.param([_TD_MS, np.timedelta64(1, "s")], id="duration_mixed_units"),
            pytest.param([{1: 1}, {1: 2.5}], id="int_key_struct_float"),
            pytest.param([{1: 1}, {1: 2}], id="int_key_struct"),
            pytest.param([{1: datetime(2024, 1, 1)}, {1: datetime(2024, 1, 2)}], id="int_key_datetime_struct"),
            pytest.param([[1], 2], id="list_scalar"),
            pytest.param([2, [1]], id="scalar_list"),
            pytest.param([[], 2], id="empty_list_scalar"),
            pytest.param([[1.0], float("nan")], id="list_nan"),
            pytest.param([np.array([1]), 2], id="ndarray_scalar"),
            pytest.param([[1], {"a": 1}], id="list_dict"),
            pytest.param([{}, [1]], id="empty_dict_list"),
            pytest.param([[[1]], [2]], id="nested_list_beside_list"),
            pytest.param([[{"a": 1}], [2]], id="list_of_struct_beside_list"),
            pytest.param([{"a": [1]}, {"a": 2}], id="struct_field_list_scalar"),
            pytest.param([Decimal("1"), [2]], id="decimal_beside_list"),
            pytest.param([_TD_MS, 2], id="np_duration_int"),
            pytest.param([timedelta(1), 2.5], id="timedelta_float"),
            pytest.param([timedelta(1), 2], id="timedelta_int"),
            pytest.param([timedelta(1), "x"], id="timedelta_text"),
            pytest.param([timedelta(1), datetime(2024, 1, 1)], id="timedelta_datetime"),
            pytest.param([time_of_day(1, 2), 2], id="time_int"),
            pytest.param([time_of_day(1, 2), datetime(2024, 1, 1)], id="time_datetime"),
            pytest.param([Decimal("Infinity"), 2], id="decimal_infinity_int"),
            pytest.param([Decimal("NaN"), Decimal("1")], id="decimal_nan_only"),
            pytest.param([Decimal("-Infinity"), Decimal("1")], id="decimal_neg_infinity_only"),
            pytest.param([np.zeros((2, 2)), np.zeros((2, 2))], id="ndarray_2d_same_shape"),
            pytest.param([np.zeros((2, 2)), np.zeros((3, 2))], id="ndarray_2d_different_shapes"),
        ],
    )
    def test_cells_no_arrow_type_holds_raise_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any]
    ) -> None:
        with pytest.raises(ValueError, match="Column 'c'"):
            build({"c": values})

    @pytest.mark.parametrize(
        "build",
        [*_POLARS_ENTRY_POINTS, _duckdb_from_dict, _duckdb_framework, _duckdb_append_columns],
        ids=lambda f: f.__name__.lstrip("_"),
    )
    @pytest.mark.parametrize(
        "values",
        [
            pytest.param([_WIDE_DECIMAL, 2], id="flat"),
            pytest.param([[_WIDE_DECIMAL, 2], None], id="list_cell"),
            pytest.param([{"a": _WIDE_DECIMAL}, {"a": 2}], id="struct_field"),
            pytest.param([_WIDE_DECIMAL, _WIDE_DECIMAL], id="wide_only"),
            pytest.param([Decimal("1" * 30), Decimal("0." + "1" * 11)], id="digits_plus_scale"),
            pytest.param([Decimal("1E+40"), Decimal("1")], id="exponent"),
        ],
    )
    def test_decimal_over_38_digits_raises_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any]
    ) -> None:
        with pytest.raises(ValueError, match="Column 'c'"):
            build({"c": values})

    @pytest.mark.parametrize("build", _POLARS_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "values, expected_type",
        [
            pytest.param([Decimal("1.5"), Decimal("2")], pa.decimal128(38, 1), id="plain"),
            pytest.param([Decimal("1.5"), None], pa.decimal128(38, 1), id="with_null"),
            pytest.param(
                [Decimal("0." + "1" * 37), Decimal("0." + "2" * 37)], pa.decimal128(38, 37), id="digits_38_scale_37"
            ),
        ],
    )
    def test_decimal_only_column_keeps_the_polars_decimal(
        self, build: Callable[[dict[str, list[Any]]], Any], values: list[Any], expected_type: pa.DataType
    ) -> None:
        column = _arrow_of(build({"c": values})).column("c")

        assert column.type == expected_type
        assert column.to_pylist() == values


class TestEntryPointsRejectUnnameableZones:
    @pytest.mark.parametrize(
        "shape", ["cell", "rows", "struct", "list_of_struct", "struct_of_list", "struct_in_struct"]
    )
    @pytest.mark.parametrize("kind", ["mixed", "keyless", "custom", "aware_naive", "naive_aware"])
    @pytest.mark.parametrize("build", _NESTED_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_nested_dict_build_raises_naming_column_and_zone(
        self, build: Callable[[dict[str, list[Any]]], Any], kind: str, shape: str
    ) -> None:
        (v0, v1), texts = bad_zone_values(kind)
        shapes: dict[str, list[Any]] = {
            "cell": [[v0, v1], None],
            "rows": [[v0], [v1]],
            "struct": [{"stamp": v0}, {"stamp": v1}],
            "list_of_struct": [[{"stamp": v0}, {"stamp": v1}], None],
            "struct_of_list": [{"stamp": [v0, v1]}, None],
            "struct_in_struct": [{"s": {"stamp": v0}}, {"s": {"stamp": v1}}],
        }
        nested = shapes[shape]
        with pytest.raises(ValueError) as error:
            build({"zoned": nested})
        message = str(error.value)
        for text in ["zoned", *texts]:
            assert text in message
        if shape in {"struct", "list_of_struct", "struct_of_list", "struct_in_struct"}:
            assert ("field 's.stamp'" if shape == "struct_in_struct" else "field 'stamp'") in message.lower()

    @pytest.mark.parametrize("kind", ["mixed", "keyless", "custom", "aware_naive", "naive_aware", "date_datetime"])
    @pytest.mark.parametrize("build", _ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    def test_dict_build_raises_naming_column_and_zone(
        self, build: Callable[[dict[str, list[Any]]], Any], kind: str
    ) -> None:
        if kind == "date_datetime":
            values, texts = [NOON_NY.date(), _NAIVE], ["date"]
        else:
            values, texts = bad_zone_values(kind)
        with pytest.raises(TimeValueError) as error:
            build({"zoned": values})
        for text in ["zoned", *texts]:
            assert text in str(error.value)

    @pytest.mark.parametrize("kind", ["mixed", "keyless", "custom", "aware_naive", "naive_aware", "date_datetime"])
    @pytest.mark.parametrize(
        "build",
        [
            _pandas_transform,
            _python_dict_validate,
            _pandas_transform_rows,
            _pandas_transform_series,
            _python_dict_transform_rows,
        ],
        ids=lambda f: f.__name__.lstrip("_"),
    )
    def test_pandas_and_python_dict_dict_entries_raise_naming_column(
        self, build: Callable[[dict[str, list[Any]]], Any], kind: str
    ) -> None:
        if kind == "date_datetime":
            values, texts = [NOON_NY.date(), _NAIVE], ["date"]
        else:
            values, texts = bad_zone_values(kind)
        if kind in {"keyless", "custom"}:  # one unnameable zone alone passes; two distinct zones must not
            second = values[1]
            assert isinstance(second, datetime)
            values = [values[0], second.replace(tzinfo=NY)]
            texts = []
        with pytest.raises(TimeValueError) as error:
            build({"zoned": values})
        for text in ["zoned", *texts]:
            assert text in str(error.value)

    def test_pandas_series_transform_leaves_rejected_column_off_the_frame(self) -> None:
        from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame

        framework = PandasDataFrame(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        framework.data = pd.DataFrame({"id": [0, 1]})
        values, _ = bad_zone_values("aware_naive")
        with pytest.raises(TimeValueError):
            framework.transform(pd.Series(values, dtype=object), ["zoned"])
        assert "zoned" not in framework.data.columns

    @pytest.mark.parametrize("build", _POLARS_ENTRY_POINTS, ids=lambda f: f.__name__.lstrip("_"))
    @pytest.mark.parametrize(
        "shape",
        [
            "flat",
            "nested",
            "nested_ns",
            "struct",
            "list_of_struct",
            "struct_of_list",
            "struct_in_struct",
            "struct_decimal_int",
        ],
    )
    def test_polars_rejects_sub_hour_offset_naming_column_and_zone(
        self, build: Callable[[dict[str, list[Any]]], Any], shape: str
    ) -> None:
        v0, v1 = NOON_NY.astimezone(KOLKATA), LATER_NY.astimezone(KOLKATA)
        shapes: dict[str, list[Any]] = {
            "flat": [v0, v1],
            "nested": [[v0, v1], None],
            "struct": [{"a": v0}, {"a": v1}],
            "list_of_struct": [[{"a": v0}, {"a": v1}], None],
            "struct_of_list": [{"a": [v0, v1]}, None],
            "struct_in_struct": [{"s": {"a": v0}}, {"s": {"a": v1}}],
            "struct_decimal_int": [{"a": v0, "d": Decimal("1.5")}, {"a": v1, "d": 2}],
            "nested_ns": [[pd.Timestamp(v0.replace(microsecond=1)) + pd.Timedelta(1, "ns"), pd.Timestamp(v1)], None],
        }
        values = shapes[shape]
        with pytest.raises(TimeValueError) as error:
            build({"zoned": values})
        message = str(error.value)
        want_field = "s.a" if shape == "struct_in_struct" else "a"
        for text in [
            "zoned",
            "+05:30",
            *([] if shape in {"flat", "nested", "nested_ns"} else [f"field '{want_field}'"]),
        ]:
            assert text in message


def _ny_column(values: list[datetime | None]) -> pa.Array:
    return pa.array([None if v is None else v.astimezone(UTC) for v in values], type=_NY_TYPE)


def _time_window_max(tmp_path: Path) -> tuple[pa.Array, list[datetime | None], str]:
    values = [NOON_NY, None, LATER_NY]
    table = pa.table({"ref": _ny_column([NOON_NY, NOON_NY + timedelta(hours=1), LATER_NY]), "v": _ny_column(values)})
    span = TimeWindowFeatureGroup._window_span(1, "second")
    column = PyArrowTimeWindow._perform_window_operation(table, "max", span, ["v"], "ref")
    return column, values, "America/New_York"


def _missing_value_ffill(tmp_path: Path) -> tuple[pa.Array, list[datetime | None], str]:
    table = pa.table({"v": _ny_column([None, NOON_NY, None, LATER_NY])})
    column = PyArrowMissingValueImputation._perform_imputation(table, "ffill", ["v"])
    return column, [None, NOON_NY, NOON_NY, LATER_NY], "America/New_York"


def _missing_value_grouped_ffill(tmp_path: Path) -> tuple[pa.Array, list[datetime | None], str]:
    table = pa.table({"v": _ny_column([NOON_NY, None, LATER_NY, None]), "g": ["a", "a", "b", "b"]})
    column = PyArrowMissingValueImputation._perform_grouped_imputation(table, "ffill", "v", None, ["g"])
    return column, [NOON_NY, NOON_NY, LATER_NY, LATER_NY], "America/New_York"


def _sqlite_produce(tmp_path: Path, feature: Feature, zones: tuple[Any, ...] = (NY,)) -> pa.Array:
    values = [NOON_NY, None, LATER_NY]
    path = tmp_path / "zoned.db"
    write_sqlite(path, {"t": {"c": [None if v is None else v.isoformat() for v in values]}})
    feature_set = FeatureSet()
    feature_set.add(feature)
    with contextlib.closing(SqliteFG.connect({"sqlite": str(path)})) as connection:
        cycle = itertools.cycle(zones)

        def to_zone(_cursor: Any, row: tuple[Any, ...]) -> tuple[Any, ...]:
            return tuple(datetime.fromisoformat(v).astimezone(next(cycle)) if isinstance(v, str) else v for v in row)

        connection.row_factory = to_zone
        table = SqliteFG.produce_rows(connection, "t", feature_set)
    return table.column("c")


def _sqlite_inferred(tmp_path: Path) -> tuple[pa.Array, list[datetime | None], str | None]:
    return _sqlite_produce(tmp_path, Feature.not_typed("c")), [NOON_NY, None, LATER_NY], "America/New_York"


def _sqlite_declared_naive(tmp_path: Path) -> tuple[pa.Array, list[datetime | None], str | None]:
    column = _sqlite_produce(tmp_path, Feature("c", data_type=DataType.TIMESTAMP_MICROS))
    return (
        column,
        [None if v is None else v.astimezone(UTC).replace(tzinfo=None) for v in (NOON_NY, None, LATER_NY)],
        None,
    )


def _aggregation_python_value(tmp_path: Path) -> tuple[pa.Array, list[datetime | None], str]:
    table = PyArrowAggregation._add_result_to_data(pa.table({"n": [1, 2]}), "out", NOON_NY)
    return table.column("out"), [NOON_NY, NOON_NY], "America/New_York"


_FEATURE_GROUP_BUILDS: list[Callable[[Path], tuple[pa.Array, list[datetime | None], str | None]]] = [
    _time_window_max,
    _missing_value_ffill,
    _missing_value_grouped_ffill,
    _sqlite_inferred,
    _sqlite_declared_naive,
    _aggregation_python_value,
]


@ENV_VALUES
@pytest.mark.usefixtures("ignore_timezone_env")
class TestFeatureGroupBuildsKeepNonUtcInstants:
    @pytest.mark.parametrize("build", _FEATURE_GROUP_BUILDS, ids=lambda f: f.__name__.lstrip("_"))
    def test_build_keeps_instants_and_zone(
        self, build: Callable[[Path], tuple[pa.Array, list[datetime | None], str | None]], tmp_path: Path
    ) -> None:
        column, expected_values, expected_zone = build(tmp_path)
        assert pa.types.is_timestamp(column.type)
        assert column.type.tz == expected_zone
        got = column.to_pylist()
        assert got == expected_values if expected_zone is None else _utc(got) == _utc(expected_values)


def test_sqlite_produce_rows_rejects_mixed_zones(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as error:
        _sqlite_produce(tmp_path, Feature.not_typed("c"), zones=(NY, KOLKATA))
    for text in ["c", "America/New_York", "+05:30"]:
        assert text in str(error.value)

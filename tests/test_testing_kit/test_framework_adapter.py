"""FrameworkAdapter: one test adapter per compute framework, plus the Arrow table builder."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from mloda._testing.source import reclaim
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.provider import DataCreatorFeatureGroup, FeatureSet
from mloda.user import DataAccessCollection, Feature, ParallelizationMode, PluginCollector, mloda

_NAMES = ["PythonDict", "PyArrow", "Pandas", "Polars", "PolarsLazy", "DuckDB", "Sqlite", "Iceberg"]
_TYPED = {
    "PythonDict": False,
    "PyArrow": True,
    "Pandas": True,
    "Polars": True,
    "PolarsLazy": True,
    "DuckDB": True,
    "Sqlite": True,
    "Iceberg": True,
}
_CONNECTION = ["DuckDB", "Sqlite", "Iceberg"]


def _make(name: str) -> Any:
    import mloda._testing.framework_adapter as module

    return getattr(module, f"{name}Adapter")()


def _data() -> TypedTestData:
    return TypedTestData(
        {
            "i": (DataType.INT64, [1, None, 3]),
            "d": (DataType.DOUBLE, [1.5, 2.5, None]),
            "s": (DataType.STRING, ["a", None, "c"]),
            "b": (DataType.BOOLEAN, [True, False, None]),
        }
    )


def _zero_rows() -> TypedTestData:
    return TypedTestData({"i": (DataType.INT64, []), "d": (DataType.DOUBLE, [])})


@pytest.fixture(params=_NAMES)
def name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def adapter(name: str) -> Any:
    instance = _make(name)
    if not instance.is_available():
        pytest.skip(f"{name} backend unavailable")
    return instance


def test_capabilities_typed_columns(name: str) -> None:
    assert _make(name).capabilities.typed_columns is _TYPED[name]


def test_round_trip(adapter: Any) -> None:
    with adapter:
        result = adapter.from_typed(_data())

        assert adapter.column_names(result) == ["i", "d", "s", "b"]
        assert adapter.row_count(result) == 3
        assert adapter.column_values(result, "i") == [1, None, 3]
        assert adapter.column_values(result, "d") == [1.5, 2.5, None]
        assert adapter.column_values(result, "s") == ["a", None, "c"]
        assert adapter.column_values(result, "b") == [True, False, None]


def test_rows_reads_the_result_as_a_list_of_dicts(adapter: Any) -> None:
    with adapter:
        result = adapter.from_typed(_data())

        assert adapter.rows(result) == [
            {"i": 1, "d": 1.5, "s": "a", "b": True},
            {"i": None, "d": 2.5, "s": None, "b": False},
            {"i": 3, "d": None, "s": "c", "b": None},
        ]


@pytest.fixture
def _reclaimed() -> Iterator[None]:
    yield from reclaim.reclaimed_scope()


def test_adapter_reads_a_run_all_result(adapter: Any, _reclaimed: None) -> None:
    class _RootFeatureGroup(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"adapter_run_all_col"}

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return {"adapter_run_all_col": [1, 2]}

        @classmethod
        def compute_framework_rule(cls) -> Any:
            return {adapter.compute_framework()}

    with adapter:
        result = mloda.run_all(
            [Feature("adapter_run_all_col")],
            compute_frameworks=[adapter.compute_framework()],
            plugin_collector=PluginCollector.enabled_feature_groups({reclaim.track(_RootFeatureGroup)}),
            parallelization_modes={ParallelizationMode.SYNC},
            data_access_collection=(
                None if adapter.connection is None else DataAccessCollection(connections={adapter.connection})
            ),
        )

        assert adapter.rows(result[0]) == [{"adapter_run_all_col": 1}, {"adapter_run_all_col": 2}]
        assert adapter.row_count(result[0]) == 2
        assert adapter.column_values(result[0], "adapter_run_all_col") == [1, 2]
        assert adapter.column_names(result[0]) == ["adapter_run_all_col"]
        assert adapter.lost_type(result[0], "adapter_run_all_col") is False


def test_rows_zero_row_result_is_empty_list(adapter: Any) -> None:
    with adapter:
        assert adapter.rows(adapter.from_typed(_zero_rows())) == []


def test_null_timestamp_reads_back_as_none(adapter: Any) -> None:
    values = [datetime(2024, 1, 1), None]
    with adapter:
        result = adapter.from_typed(TypedTestData({"t": (DataType.TIMESTAMP_MICROS, values)}))

        read = adapter.column_values(result, "t")

    assert read[0] == datetime(2024, 1, 1)
    assert read[1] is None


def test_list_cells_read_back_as_lists(adapter: Any) -> None:
    if type(adapter).__name__ == "SqliteAdapter":
        pytest.skip("SQLite cannot hold LIST")
    values = [[1, 2], None, [3]]
    with adapter:
        result = adapter.from_typed(TypedTestData({"l": (DataType.LIST, values)}))

        assert adapter.column_values(result, "l") == values


def test_pandas_string_column_types_like_production() -> None:
    adapter = _pandas()

    assert adapter.lost_type(adapter.from_typed(_data()), "s") is (_production_string_dtype() == "object")


@pytest.mark.parametrize("name", _CONNECTION)
def test_open_twice_raises(name: str) -> None:
    adapter = _make(name)
    if not adapter.is_available():
        pytest.skip(f"{name} backend unavailable")
    with adapter:
        with pytest.raises(RuntimeError):
            adapter.open()


def test_to_arrow_table_only_empty_lists_raises_naming_column() -> None:
    pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    with pytest.raises(ValueError, match="items"):
        to_arrow_table(TypedTestData({"items": (DataType.LIST, [[], []])}))


def test_zero_row_keeps_names(adapter: Any) -> None:
    with adapter:
        result = adapter.from_typed(_zero_rows())

        assert adapter.row_count(result) == 0
        assert adapter.column_names(result) == ["i", "d"]


def test_lost_type_false_for_numeric_columns(adapter: Any) -> None:
    with adapter:
        result = adapter.from_typed(_data())
        zero = adapter.from_typed(_zero_rows())

        assert adapter.lost_type(result, "i") is False
        assert adapter.lost_type(result, "d") is False
        assert adapter.lost_type(zero, "i") is False
        assert adapter.lost_type(zero, "d") is False


@pytest.mark.parametrize("name", ["PyArrow", "Pandas", "Polars", "PolarsLazy", "DuckDB", "Iceberg"])
def test_nullable_int_and_bool_keep_exact_type(adapter: Any) -> None:
    with adapter:
        result = adapter.from_typed(_data())

        assert adapter.has_type(result, "i", DataType.INT64) is True
        assert adapter.has_type(result, "b", DataType.BOOLEAN) is True
        assert adapter.lost_type(result, "i") is False
        assert adapter.lost_type(result, "b") is False


@pytest.mark.parametrize("name", ["PyArrow", "Pandas", "Polars", "PolarsLazy"])
def test_lost_type_true_for_null_typed_column(name: str) -> None:
    pa = pytest.importorskip("pyarrow")
    adapter = _make(name)
    if not adapter.is_available():
        pytest.skip(f"{name} backend unavailable")

    result = adapter.from_arrow(pa.table({"n": pa.array([None, None], type=pa.null())}))

    assert adapter.lost_type(result, "n") is True


_INT32_CHECKS: dict[str, Callable[[Any], bool]] = {
    "PyArrow": lambda t: str(t) == "int32",
    "Pandas": lambda t: str(t) == "int32",
    "Polars": lambda t: str(t) == "Int32",
    "PolarsLazy": lambda t: str(t) == "Int32",
    "DuckDB": lambda t: str(t) == "int32",
    "Iceberg": lambda t: str(t) == "int32",
}


@pytest.mark.parametrize("name", list(_INT32_CHECKS))
def test_int32_keeps_native_width(name: str) -> None:
    adapter = _make(name)
    if not adapter.is_available():
        pytest.skip(f"{name} backend unavailable")
    with adapter:
        result = adapter.from_typed(TypedTestData({"c": (DataType.INT32, [1, 2])}))

        assert _INT32_CHECKS[name](adapter.column_type(result, "c"))


_EXACT = ["PyArrow", "Pandas", "Polars", "PolarsLazy", "DuckDB"]
_NEIGHBORS = [
    (DataType.INT32, DataType.INT64, [1, 2]),
    (DataType.FLOAT, DataType.DOUBLE, [1.5, 2.5]),
    (DataType.TIMESTAMP_MILLIS, DataType.TIMESTAMP_MICROS, [datetime(2024, 1, 1), datetime(2024, 1, 2)]),
]
_UTC = datetime(2024, 1, 1, tzinfo=UTC)


# Iceberg skips TIMESTAMP_MILLIS: it has no millisecond timestamp.
_EXACT_CASES = [(n, *case) for n in _EXACT for case in _NEIGHBORS] + [
    ("Iceberg", *case) for case in _NEIGHBORS if case[0] is not DataType.TIMESTAMP_MILLIS
]


@pytest.mark.parametrize(("name", "own", "neighbor", "values"), _EXACT_CASES)
def test_has_type_is_exact(adapter: Any, own: DataType, neighbor: DataType, values: list[Any]) -> None:
    with adapter:
        result = adapter.from_typed(TypedTestData({"c": (own, values)}))

        assert adapter.has_type(result, "c", own) is True
        assert adapter.has_type(result, "c", neighbor) is False


@pytest.mark.parametrize("name", ["PythonDict", "Sqlite"])
def test_has_type_is_none_without_exact_native_type(name: str, adapter: Any) -> None:
    with adapter:
        result = adapter.from_typed(TypedTestData({"c": (DataType.INT64, [1, 2])}))

        assert adapter.has_type(result, "c", DataType.INT64) is None


@pytest.mark.parametrize("rows", [True, False])
@pytest.mark.parametrize(
    ("data_type", "sample"),
    [
        (DataType.INT8, 1),
        (DataType.UINT8, 1),
        (DataType.UINT64, 1),
        (DataType.TIMESTAMP_MILLIS, datetime(2024, 1, 1)),
    ],
)
@pytest.mark.parametrize("name", ["Iceberg"])
def test_iceberg_has_type_none_without_native_type(
    name: str, adapter: Any, data_type: DataType, sample: Any, rows: bool
) -> None:
    with adapter:
        result = adapter.from_typed(TypedTestData({"c": (data_type, [sample] if rows else [])}))

        assert adapter.has_type(result, "c", data_type) is None


@pytest.mark.parametrize(
    ("own", "neighbor", "value", "arrow_types"),
    [
        (DataType.STRING, DataType.BINARY, "a", None),
        (DataType.BINARY, DataType.STRING, b"a", None),
        (DataType.LIST, DataType.INT64, [1], {"c": "list_int64"}),
    ],
)
@pytest.mark.parametrize("name", ["Iceberg"])
def test_iceberg_zero_row_width_artefacts_are_normalized(
    name: str, adapter: Any, own: DataType, neighbor: DataType, value: Any, arrow_types: Any
) -> None:
    pa = pytest.importorskip("pyarrow")
    kwargs = {"arrow_types": {"c": pa.list_(pa.int64())}} if arrow_types else {}
    with adapter:
        full = adapter.from_typed(TypedTestData({"c": (own, [value])}), **kwargs)
        empty = adapter.from_typed(TypedTestData({"c": (own, [])}), **kwargs)

        assert adapter.has_type(empty, "c", own) is True
        assert adapter.has_type(empty, "c", neighbor) is False
        assert adapter.column_type(empty, "c") == adapter.column_type(full, "c")


@pytest.mark.parametrize(
    ("array", "data_type", "expected"),
    [
        ([1], DataType.INT8, True),
        ([datetime(2024, 1, 1)], DataType.TIMESTAMP_MILLIS, True),
        (["a"], DataType.STRING, False),
    ],
)
@pytest.mark.parametrize("name", ["Iceberg"])
def test_iceberg_has_type_on_arrow_table_matches_pyarrow(
    name: str, adapter: Any, array: list[Any], data_type: DataType, expected: bool
) -> None:
    pa = pytest.importorskip("pyarrow")
    arrow_type = {
        DataType.INT8: pa.int8(),
        DataType.TIMESTAMP_MILLIS: pa.timestamp("ms"),
        DataType.STRING: pa.large_string(),
    }[data_type]
    table = pa.table({"c": pa.array(array, type=arrow_type)})

    assert adapter.has_type(table, "c", data_type) is expected
    assert adapter.column_type(table, "c") == arrow_type


@pytest.mark.parametrize("name", _EXACT + ["Iceberg"])
def test_has_type_timezone_aware_vs_naive(name: str, adapter: Any) -> None:
    with adapter:
        aware = adapter.from_typed(TypedTestData({"t": (DataType.TIMESTAMP_MICROS_TZ, [_UTC])}))
        naive = adapter.from_typed(TypedTestData({"t": (DataType.TIMESTAMP_MICROS, [datetime(2024, 1, 1)])}))

        assert adapter.has_type(aware, "t", DataType.TIMESTAMP_MICROS_TZ) is True
        assert adapter.has_type(naive, "t", DataType.TIMESTAMP_MICROS_TZ) is False


@pytest.mark.parametrize("rows", [[[1, 2], [3]], []])
@pytest.mark.parametrize("name", ["PyArrow", "Polars", "PolarsLazy", "DuckDB", "Iceberg"])
def test_has_type_list(name: str, adapter: Any, rows: list[Any]) -> None:
    pa = pytest.importorskip("pyarrow")
    data = TypedTestData({"l": (DataType.LIST, rows)})
    with adapter:
        result = adapter.from_typed(data, arrow_types={"l": pa.list_(pa.int64())})

        assert adapter.has_type(result, "l", DataType.LIST) is True
        assert adapter.has_type(result, "l", DataType.INT64) is False


def test_pandas_object_date_has_no_exact_type() -> None:
    adapter = _make("Pandas")
    if not adapter.is_available():
        pytest.skip("Pandas backend unavailable")
    result = adapter.from_typed(TypedTestData({"d": (DataType.DATE, [datetime(2024, 1, 1).date()])}))

    assert adapter.has_type(result, "d", DataType.DATE) is None


@pytest.mark.parametrize("ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"])
@pytest.mark.parametrize(
    ("tz", "zone"),
    [
        (timezone(timedelta(hours=2)), "+02:00"),
        (ZoneInfo("America/New_York"), "America/New_York"),
        (timezone(timedelta(hours=5, minutes=30)), "+05:30"),
    ],
    ids=["+02:00", "new_york", "+05:30"],
)
@pytest.mark.parametrize("override", [False, True], ids=["inferred", "arrow_types_override"])
def test_to_arrow_table_keeps_instants_and_zone(
    monkeypatch: pytest.MonkeyPatch, tz: Any, zone: str, ignore_timezone: str | None, override: bool
) -> None:
    pa = pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    if ignore_timezone is None:
        monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
    else:
        monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", ignore_timezone)
    values = [datetime(2023, 3, 11, 12, 0, tzinfo=tz), datetime(2023, 3, 12, 12, 0, tzinfo=tz), None, pd.NaT]
    arrow_types = {"t": pa.timestamp("ns", tz=zone)} if override else None
    table = to_arrow_table(TypedTestData({"t": (DataType.TIMESTAMP_MICROS_TZ, values)}), arrow_types=arrow_types)

    field_type = table.schema.field("t").type
    assert pa.types.is_timestamp(field_type)
    assert field_type.unit == ("ns" if override else "us")
    assert field_type.tz == zone
    if override:
        assert field_type == arrow_types["t"]  # type: ignore[index]
    read = table.column("t").to_pylist()
    assert read[2] is None
    assert read[3] is None
    for got, want in zip(read[:2], values[:2]):
        assert got == want
        assert got.utcoffset() == want.utcoffset()


@pytest.mark.parametrize("ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"])
@pytest.mark.parametrize("shape", ["list_override", "list_of_list_override", "list_inferred"])
def test_to_arrow_table_keeps_aware_values_in_nested_columns(
    monkeypatch: pytest.MonkeyPatch, ignore_timezone: str | None, shape: str
) -> None:
    pa = pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    if ignore_timezone is None:
        monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
    else:
        monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", ignore_timezone)
    ny = ZoneInfo("America/New_York")
    noon, later = datetime(2023, 3, 11, 12, 0, tzinfo=ny), datetime(2023, 3, 13, 9, 30, tzinfo=ny)
    stamp = pa.timestamp("us", tz="America/New_York")
    values: list[Any]
    if shape == "list_of_list_override":
        values = [[[noon, None], []], [[later]]]
        want_type = pa.list_(pa.list_(stamp))
    else:
        values = [[noon, None], [later]]
        want_type = pa.list_(stamp)
    arrow_types = None if shape == "list_inferred" else {"c": want_type}

    table = to_arrow_table(TypedTestData({"c": (DataType.LIST, values)}), arrow_types=arrow_types)

    assert table.schema.field("c").type == want_type
    assert table.column("c").to_pylist() == values


def test_to_arrow_table_reads_nat_as_null_in_naive_column() -> None:
    pa = pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    naive = datetime(2023, 3, 11, 12, 0)
    table = to_arrow_table(TypedTestData({"t": (DataType.TIMESTAMP_MICROS, [naive, pd.NaT, None])}))
    assert table.schema.field("t").type == pa.timestamp("us")
    assert table.column("t").to_pylist() == [naive, None, None]


@pytest.mark.parametrize("kind", ["mixed", "keyless", "custom"])
def test_to_arrow_table_rejects_mixed_and_unnameable_zones_naming_column(kind: str) -> None:
    pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table
    from tests.helpers.time_zones import bad_zone_values

    values, texts = bad_zone_values(kind)
    with pytest.raises(ValueError) as error:
        to_arrow_table(TypedTestData({"zoned": (DataType.TIMESTAMP_MICROS_TZ, values)}))

    for text in ["zoned", *texts]:
        assert text in str(error.value)


def test_to_arrow_table_zero_row_timezone_is_utc() -> None:
    pa = pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    table = to_arrow_table(TypedTestData({"t": (DataType.TIMESTAMP_MICROS_TZ, [])}))

    assert table.schema.field("t").type == pa.timestamp("us", tz="UTC")


def test_to_arrow_table_empty_list_raises() -> None:
    pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    with pytest.raises(ValueError, match="items"):
        to_arrow_table(TypedTestData({"items": (DataType.LIST, [])}))


def test_to_arrow_table_override_applies() -> None:
    pa = pytest.importorskip("pyarrow")
    from mloda._testing.framework_adapter import to_arrow_table

    table = to_arrow_table(TypedTestData({"c": (DataType.INT32, [1, 2])}), arrow_types={"c": pa.int16()})

    assert table.schema.field("c").type == pa.int16()


@pytest.mark.parametrize("name", _CONNECTION)
def test_from_typed_outside_session_raises(name: str) -> None:
    adapter = _make(name)
    if not adapter.is_available():
        pytest.skip(f"{name} backend unavailable")

    with pytest.raises(RuntimeError):
        adapter.from_typed(_data())


@pytest.mark.parametrize("name", _CONNECTION)
def test_connection_lifecycle(name: str) -> None:
    adapter = _make(name)
    if not adapter.is_available():
        pytest.skip(f"{name} backend unavailable")

    with adapter:
        assert adapter.connection is not None
    assert adapter.connection is None


def _iceberg() -> Any:
    adapter = _make("Iceberg")
    if not adapter.is_available():
        pytest.skip("Iceberg backend unavailable")
    return adapter


def test_iceberg_from_typed_returns_real_table_and_reads_plain_arrow() -> None:
    import pyarrow as pa

    adapter = _iceberg()
    from pyiceberg.table import Table

    with adapter:
        result = adapter.from_typed(_data())
        plain = pa.table({"x": [1, 2], "y": ["a", "b"]})

        assert isinstance(result, Table)
        assert adapter.namespace == "mloda_test"
        assert result.name()[:-1] == (adapter.namespace,)
        assert adapter.column_names(plain) == ["x", "y"]
        assert adapter.column_values(plain, "y") == ["a", "b"]


def test_iceberg_close_removes_warehouse_directory() -> None:
    """The warehouse temp dir exists while open and is removed and reset to None on close."""
    from pathlib import Path

    adapter = _iceberg()
    with adapter:
        warehouse = Path(adapter.warehouse)
        assert warehouse.is_dir()

    assert not warehouse.exists()
    assert adapter.warehouse is None


def test_iceberg_null_typed_column_raises_value_error() -> None:
    pa = pytest.importorskip("pyarrow")
    adapter = _iceberg()
    with adapter:
        with pytest.raises(ValueError):
            adapter.from_arrow(pa.table({"n": pa.array([None, None], type=pa.null())}))


def test_iceberg_fixed_offset_timestamp_raises_unsupported() -> None:
    pa = pytest.importorskip("pyarrow")
    adapter = _iceberg()
    from pyiceberg.io.pyarrow import UnsupportedPyArrowTypeException

    table = pa.table({"t": pa.array([], type=pa.timestamp("us", tz="+02:00"))})
    with adapter:
        with pytest.raises(UnsupportedPyArrowTypeException):
            adapter.from_arrow(table)


def _pandas() -> Any:
    pytest.importorskip("pandas")
    adapter = _make("Pandas")
    if not adapter.is_available():
        pytest.skip("Pandas backend unavailable")
    return adapter


def _production_string_dtype() -> str:
    import pyarrow as pa

    from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import (
        PandasPyArrowTransformer,
    )

    return str(PandasPyArrowTransformer.transform_other_fw_to_fw(pa.table({"s": pa.array(["x"])}))["s"].dtype)


def test_pandas_object_string_column_fits_by_value() -> None:
    import pandas as pd

    frame = pd.DataFrame({"s": pd.Series(["a", "b"], dtype=object)})

    assert _pandas().has_type(frame, "s", DataType.STRING) is None


@pytest.mark.parametrize(
    ("unit", "data_type", "expected"),
    [
        ("s", DataType.TIMESTAMP_MICROS, True),
        ("ms", DataType.TIMESTAMP_MICROS, False),
        ("ns", DataType.TIMESTAMP_MICROS, True),
        ("ns", DataType.TIMESTAMP_MILLIS, False),
        ("s", DataType.TIMESTAMP_MILLIS, False),
        ("ms", DataType.TIMESTAMP_MILLIS, True),
    ],
)
def test_pandas_timestamp_micros_accepts_s_us_ns(unit: str, data_type: DataType, expected: bool) -> None:
    adapter = _pandas()
    frame = adapter.from_typed(TypedTestData({"t": (DataType.TIMESTAMP_MICROS, [datetime(2024, 1, 1)])}))
    frame["t"] = frame["t"].astype(f"datetime64[{unit}]")

    assert adapter.has_type(frame, "t", data_type) is expected


def test_pandas_sparse_column_has_type_does_not_raise() -> None:
    import pandas as pd

    frame = pd.DataFrame({"c": pd.arrays.SparseArray([1, 0, 2], dtype="int64")})

    assert _pandas().has_type(frame, "c", DataType.INT64) in (True, False, None)


def _column_types(name: str, frame: Any) -> list[str]:
    if name == "Pandas":
        return [str(frame.dtypes.iloc[i]) for i in range(2)]
    if name == "DuckDB":
        return [str(t) for t in frame.types]
    return [str(t) for t in frame.schema.types]


_DUP_TYPES: dict[str, dict[DataType, str]] = {
    "PyArrow": {DataType.INT64: "int64", DataType.STRING: "string"},
    "Pandas": {DataType.INT64: "int64", DataType.STRING: ""},
    "DuckDB": {DataType.INT64: "BIGINT", DataType.STRING: "VARCHAR"},
    "Iceberg": {DataType.INT64: "int64", DataType.STRING: "string"},
}


@pytest.mark.parametrize("name", ["PyArrow", "Pandas", "DuckDB", "Iceberg"])
@pytest.mark.parametrize("pair", [(DataType.INT64, DataType.STRING), (DataType.STRING, DataType.INT64)])
def test_duplicate_column_frame_keeps_names_and_types(name: str, adapter: Any, pair: tuple[DataType, DataType]) -> None:
    expected = dict(_DUP_TYPES[name])
    if name == "Pandas":
        expected[DataType.STRING] = _production_string_dtype()
    with adapter:
        frame = adapter.duplicate_column_frame(*pair)

        assert adapter.column_names(frame) == ["a", "a"]
        assert _column_types(name, frame) == [expected[pair[0]], expected[pair[1]]]


@pytest.mark.parametrize("rows", [None, 0], ids=["full", "empty"])
def test_pandas_from_arrow_matches_production_dtypes_and_nulls(rows: int | None) -> None:
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    from datetime import date
    from decimal import Decimal

    from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import (
        PandasPyArrowTransformer,
    )

    table = pa.table(
        {
            "s": pa.array(["a", None, "c"]),
            "f": pa.array([1.0, float("nan"), None], type=pa.float64()),
            "d": pa.array([Decimal("1.10"), None, Decimal("3.30")], type=pa.decimal128(10, 2)),
            "ts": pa.array([datetime(2024, 1, 1), None, datetime(2024, 1, 3)], type=pa.timestamp("us")),
            "tz": pa.array(
                [datetime(2024, 1, 1, tzinfo=UTC), None, datetime(2024, 1, 3, tzinfo=UTC)],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "dt": pa.array([date(2024, 1, 1), None, date(2024, 1, 3)], type=pa.date32()),
            "l": pa.array([[1], None, [2, 3]], type=pa.list_(pa.int64())),
            "s_null": pa.array([None, None, None], type=pa.string()),
            "n_null": pa.array([None, None, None], type=pa.null()),
            "ls": pa.array(["a", None, "c"], type=pa.large_string()),
            "st": pa.array([{"x": 1}, None, {"x": 3}], type=pa.struct([("x", pa.int64())])),
            "i64": pa.array([1, 2, 3], type=pa.int64()),
            "i32": pa.array([1, 2, 3], type=pa.int32()),
            "u8": pa.array([1, 2, 3], type=pa.uint8()),
            "b": pa.array([True, False, True], type=pa.bool_()),
        }
    )
    if rows is not None:
        table = table.slice(0, rows)
    adapted = _pandas().from_arrow(table)
    production = PandasPyArrowTransformer.transform_other_fw_to_fw(table)

    for column in table.column_names:
        assert adapted[column].dtype == production[column].dtype, column
        assert adapted[column].isna().tolist() == production[column].isna().tolist(), column


@pytest.mark.parametrize(
    ("arrow_type", "values", "adapted", "production"),
    [
        ("int64", [1, None, 3], "Int64", "float64"),
        ("bool_", [True, None, False], "boolean", "object"),
        ("int64", [2**60 + 1, None], "Int64", "float64"),
        ("uint8", [1, None], "UInt8", "float64"),
    ],
)
def test_pandas_from_arrow_nullable_deliberately_diverges_from_production(
    arrow_type: str, values: list[Any], adapted: str, production: str
) -> None:
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    from mloda_plugins.compute_framework.base_implementations.pandas.pandas_pyarrow_transformer import (
        PandasPyArrowTransformer,
    )

    table = pa.table({"c": pa.array(values, type=getattr(pa, arrow_type)())})

    adapter_column = _pandas().from_arrow(table)["c"]
    assert str(adapter_column.dtype) == adapted
    assert adapter_column.iloc[0] == values[0]
    assert str(PandasPyArrowTransformer.transform_other_fw_to_fw(table)["c"].dtype) == production


def test_pyarrow_has_type_on_duplicate_column_frame_uses_the_first_column() -> None:
    import pyarrow as pa

    table = pa.table([pa.array([1], pa.int16()), pa.array(["x"])], names=["a", "a"])

    assert _make("PyArrow").has_type(table, "a", DataType.INT32) is False


@pytest.mark.parametrize("data_type", [DataType.INT32, DataType.INT64])
def test_sqlite_has_type_on_a_plain_arrow_table_is_none(data_type: DataType) -> None:
    import pyarrow as pa

    table = pa.table({"c": pa.array([1], pa.int64())})

    assert _make("Sqlite").has_type(table, "c", data_type) is None


def test_iceberg_duplicate_column_frame_is_plain_arrow() -> None:
    import pyarrow as pa

    adapter = _iceberg()
    with adapter:
        assert isinstance(adapter.duplicate_column_frame(DataType.INT64, DataType.STRING), pa.Table)


@pytest.mark.parametrize("name", ["PythonDict", "Polars", "PolarsLazy", "Sqlite"])
def test_duplicate_column_frame_cannot_hold(adapter: Any) -> None:
    with adapter:
        with pytest.raises(NotImplementedError, match="cannot hold"):
            adapter.duplicate_column_frame(DataType.INT64, DataType.STRING)


@pytest.mark.parametrize("name", ["PythonDict", "PyArrow", "Pandas", "Polars", "PolarsLazy", "Iceberg"])
def test_zero_column_frame_has_no_columns(adapter: Any) -> None:
    with adapter:
        assert adapter.column_names(adapter.zero_column_frame()) == []


@pytest.mark.parametrize("name", ["DuckDB", "Sqlite"])
def test_zero_column_frame_cannot_hold(adapter: Any) -> None:
    with adapter:
        with pytest.raises(NotImplementedError, match="cannot hold"):
            adapter.zero_column_frame()


@pytest.mark.parametrize("name", ["PyArrow", "Pandas", "Polars", "DuckDB"])
def test_int16_is_not_exactly_int32(adapter: Any) -> None:
    import pyarrow as pa

    with adapter:
        result = adapter.from_typed(TypedTestData({"c": (DataType.INT32, [1, 2])}), {"c": pa.int16()})

        assert adapter.has_type(result, "c", DataType.INT32) is False


def _toy_adapter(with_exact: bool, lost: bool = False) -> Any:
    from mloda._testing.framework_adapter import AdapterCapabilities, PythonDictAdapter
    from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
        PythonDictFramework,
    )

    class _ToyFramework(PythonDictFramework):
        def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
            return DataType.INT64 if column_name == "c" else None

    class _ToyAdapter(PythonDictAdapter):
        capabilities = AdapterCapabilities(typed_columns=True)
        untyped_may_hold = frozenset({DataType.STRING})

        def compute_framework(self) -> Any:
            return _ToyFramework if with_exact else PythonDictFramework

        def lost_type(self, result: Any, column: str) -> bool:
            return lost

    return _ToyAdapter()


@pytest.mark.parametrize("method", ["from_typed", "duplicate_column_frame", "zero_column_frame"])
def test_base_pyarrow_defaults_without_pyarrow_name_the_adapter_and_the_override(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    from mloda._testing.framework_adapter import FrameworkAdapter, PythonDictAdapter

    class _BaseDefaultAdapter(PythonDictAdapter):
        from_typed = FrameworkAdapter.from_typed
        duplicate_column_frame = FrameworkAdapter.duplicate_column_frame
        zero_column_frame = FrameworkAdapter.zero_column_frame

    calls: dict[str, tuple[Any, ...]] = {
        "from_typed": (TypedTestData({"c": (DataType.INT64, [1, 2])}),),
        "duplicate_column_frame": (DataType.INT64, DataType.STRING),
        "zero_column_frame": (),
    }
    monkeypatch.setitem(sys.modules, "pyarrow", None)

    with pytest.raises(
        ImportError,
        match=re.escape(f"_BaseDefaultAdapter.{method}")
        + ".*"
        + re.escape("override it in a custom adapter to build frames without pyarrow"),
    ):
        getattr(_BaseDefaultAdapter(), method)(*calls[method])


def test_base_has_type_uses_the_framework_exact_readback() -> None:
    adapter = _toy_adapter(with_exact=True)
    frame = {"c": [1], "u": [1]}

    assert adapter.has_type(frame, "c", DataType.INT64) is True
    assert adapter.has_type(frame, "c", DataType.INT32) is False
    assert adapter.has_type(frame, "u", DataType.INT64) is False


def test_base_has_type_untyped_column_is_none_only_for_types_it_may_hold() -> None:
    adapter = _toy_adapter(with_exact=True, lost=True)
    frame = {"u": ["a"]}

    assert adapter.has_type(frame, "u", DataType.STRING) is None
    assert adapter.has_type(frame, "u", DataType.INT64) is False


def test_base_has_type_is_none_for_a_framework_without_exact_readback() -> None:
    adapter = _toy_adapter(with_exact=False)

    assert adapter.has_type({"c": [1]}, "c", DataType.INT64) is None

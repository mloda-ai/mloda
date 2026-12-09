"""Tests for the DuckdbRelation class."""

from collections.abc import Callable
from datetime import datetime
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import (
    DuckdbRelation,
    _DUCKDB_1X,
)
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_type_semantics import is_tz_aware_type
from mloda._testing.compute_framework.relation_suite import SqlRelationWindowSuite
from mloda._testing.framework_adapter import DuckDBAdapter, FrameworkAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError


def _naive_ts(*hours: int) -> list[datetime]:
    return [datetime(2021, 1, 1, hour, 30) for hour in hours]


def _tz_table(unit: str = "us", zone: str = "+05:00") -> pa.Table:
    return pa.table(
        {
            "id": pa.array([1, 2, 3], type=pa.int64()),
            "ts": pa.array(_naive_ts(1, 2, 3), type=pa.timestamp(unit, tz=zone)),
        }
    )


def _leaves(arrow_type: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    """Leaf types by field path: struct field names, map key/value, lists transparent."""
    if pa.types.is_map(arrow_type):
        return {
            **_leaves(arrow_type.key_type, (*path, "key")),
            **_leaves(arrow_type.item_type, (*path, "value")),
        }
    if pa.types.is_struct(arrow_type):
        leaves: dict[tuple[str, ...], Any] = {}
        for field in arrow_type:
            leaves.update(_leaves(field.type, (*path, field.name)))
        return leaves
    if hasattr(arrow_type, "value_type"):
        return _leaves(arrow_type.value_type, path)
    return {path: arrow_type}


def _plain(value: Any) -> Any:
    if value is np.ma.masked:
        return None
    if isinstance(value, (list, np.ndarray)):
        return [_plain(v) for v in value]
    return None if value is None or pd.isna(value) else value


def _offsets(value: Any) -> Any:
    if isinstance(value, list):
        return [_offsets(v) for v in value]
    return None if value is None else value.utcoffset()


def _shaped_tz_table(shape: str, unit: str = "us", zone: str = "+05:00") -> pa.Table:
    if shape == "flat":
        return _tz_table(unit, zone)
    ts = pa.timestamp(unit, tz=zone)
    first, second = _naive_ts(1, 2)
    if shape == "list":
        ids = pa.array([1, 2, 3], type=pa.int64())
        return pa.table({"id": ids, "ts": pa.array([[first, None], None, [second]], type=pa.list_(ts))})
    ids = pa.array([1, 2, 3], type=pa.int64())
    ny = pa.timestamp(unit, tz="America/New_York")
    if shape == "list_list":
        nested = [[[first, None], None], None, [[second]]]
        return pa.table({"id": ids, "ts": pa.array(nested, type=pa.list_(pa.list_(ts)))})
    pair = pa.struct([("a", ts), ("b", ny)])
    if shape == "struct":
        values: list[Any] = [{"a": first, "b": second}, None, {"a": None, "b": first}]
        return pa.table({"id": ids, "ts": pa.array(values, type=pair)})
    if shape == "list_struct":
        values = [[{"a": first, "b": second}, None], None, [{"a": second, "b": None}]]
        return pa.table({"id": ids, "ts": pa.array(values, type=pa.list_(pair))})
    if shape == "struct_list":
        values = [{"a": [first, None], "b": [second]}, None, {"a": None, "b": []}]
        lists = pa.struct([("a", pa.list_(ts)), ("b", pa.list_(ny))])
        return pa.table({"id": ids, "ts": pa.array(values, type=lists)})
    if shape == "map":
        values = [[(first, second)], None, [(second, None)]]
        return pa.table({"id": ids, "ts": pa.array(values, type=pa.map_(ts, ny))})
    if shape == "struct_map":
        values = [{"a": first, "m": [("k", second)]}, None, {"a": None, "m": None}]
        mixed = pa.struct([("a", ts), ("m", pa.map_(pa.string(), ny))])
        return pa.table({"id": ids, "ts": pa.array(values, type=mixed)})
    raise ValueError(f"unknown shape {shape!r}")


_NY_US = pa.timestamp("us", tz="America/New_York")

_ZONES = ["+05:00", "-03:30", "UTC", "Europe/Berlin"]

_ZONE_PRESERVING_OPS: list[tuple[str, Callable[[DuckdbRelation], DuckdbRelation], str, str | None]] = [
    ("filter", lambda r: r.filter("id > 1"), "ts", "+05:00"),
    ("select", lambda r: r.select("ts", "id"), "ts", "+05:00"),
    ("order", lambda r: r.order("id"), "ts", "+05:00"),
    ("limit", lambda r: r.limit(2), "ts", "+05:00"),
    ("set_alias", lambda r: r.set_alias("a"), "ts", "+05:00"),
    ("project_same_name", lambda r: r.project('"ts" AS "ts", "id"'), "ts", "+05:00"),
    ("aggregate", lambda r: r.aggregate('max("ts") AS "ts"'), "ts", "+05:00"),
    ("query", lambda r: r.query("v", 'SELECT "ts", "id" FROM v'), "ts", "+05:00"),
    ("window", lambda r: r.window("COUNT(*)", "w"), "ts", "+05:00"),
    ("project_rename", lambda r: r.project('"ts" AS "ts2"'), "ts2", None),
    ("project_varchar_cast", lambda r: r.project('CAST("ts" AS VARCHAR) AS "ts"'), "ts", None),
]


class TestDuckdbRelation(SqlRelationWindowSuite):
    adapter_class = DuckDBAdapter

    def raw_projection(self, relation: Any, sql: str) -> Any:
        return relation.project(sql)

    def test_types_exposes_relation_types_aligned_with_columns(self, connection: Any) -> None:
        arrow = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int64()),
                "score": pa.array([1.5, 2.5], type=pa.float64()),
                "name": pa.array(["Alice", "Bob"], type=pa.string()),
                "flag": pa.array([True, False], type=pa.bool_()),
            }
        )
        rel = DuckdbRelation.from_arrow(connection, arrow)

        assert list(zip(rel.columns, (str(dtype) for dtype in rel.types), strict=True)) == [
            ("id", "BIGINT"),
            ("score", "DOUBLE"),
            ("name", "VARCHAR"),
            ("flag", "BOOLEAN"),
        ]

    def test_types_aligned_with_columns_after_filter(self, sample_relation: "DuckdbRelation") -> None:
        filtered = sample_relation.filter("age >= ?", (35,))

        assert list(zip(filtered.columns, (str(dtype) for dtype in filtered.types), strict=True)) == [
            ("id", "BIGINT"),
            ("age", "BIGINT"),
            ("name", "VARCHAR"),
            ("category", "VARCHAR"),
        ]

    def test_types_reordered_after_select_projection(self, connection: Any) -> None:
        arrow = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int64()),
                "score": pa.array([1.5, 2.5], type=pa.float64()),
                "name": pa.array(["Alice", "Bob"], type=pa.string()),
            }
        )
        rel = DuckdbRelation.from_arrow(connection, arrow)

        projected = rel.select("score", "id")

        assert list(zip(projected.columns, (str(dtype) for dtype in projected.types), strict=True)) == [
            ("score", "DOUBLE"),
            ("id", "BIGINT"),
        ]

    def test_types_after_append_column(self, connection: Any) -> None:
        base = DuckdbRelation.from_arrow(connection, pa.table({"id": pa.array([1, 2], type=pa.int64())}))

        result = base.append_column("flag", [True, False])

        assert list(zip(result.columns, (str(dtype) for dtype in result.types), strict=True)) == [
            ("id", "BIGINT"),
            ("flag", "BOOLEAN"),
        ]

    def test_types_after_inner_join(self, connection: Any) -> None:
        left = DuckdbRelation.from_dict(connection, {"idx": [1, 2, 3], "val": ["a", "b", "c"]})
        right = DuckdbRelation.from_dict(connection, {"idx": [2, 3, 4], "score": [10, 20, 30]})

        left_aliased = left.set_alias("left_rel")
        right_aliased = right.set_alias("right_rel")

        joined = left_aliased.join(right_aliased, "left_rel.idx = right_rel.idx", how="inner")

        assert list(zip(joined.columns, (str(dtype) for dtype in joined.types), strict=True)) == [
            ("idx", "BIGINT"),
            ("val", "VARCHAR"),
            ("score", "BIGINT"),
        ]

    # DuckDB-specific tests

    def test_stores_connection_and_relation(self, connection: Any) -> None:
        native_rel = connection.from_arrow(pa.table({"x": [1, 2]}))
        rel = DuckdbRelation(connection, native_rel)
        assert rel.connection is connection
        assert rel.columns == ["x"]

    def test_drop_is_noop(self, sample_relation: "DuckdbRelation") -> None:
        sample_relation.drop()
        assert len(sample_relation) == 5

    def test_right_join(self, connection: Any) -> None:
        left = DuckdbRelation.from_dict(connection, {"idx": [1, 2, 3], "val": ["a", "b", "c"]})
        right = DuckdbRelation.from_dict(connection, {"idx": [2, 3, 4], "score": [10, 20, 30]})

        left_aliased = left.set_alias("left_rel")
        right_aliased = right.set_alias("right_rel")

        result = left_aliased.join(right_aliased, "left_rel.idx = right_rel.idx", how="right")
        assert len(result) == 3

    def test_outer_join(self, connection: Any) -> None:
        left = DuckdbRelation.from_dict(connection, {"idx": [1, 2, 3], "val": ["a", "b", "c"]})
        right = DuckdbRelation.from_dict(connection, {"idx": [2, 3, 4], "score": [10, 20, 30]})

        left_aliased = left.set_alias("left_rel")
        right_aliased = right.set_alias("right_rel")

        result = left_aliased.join(right_aliased, "left_rel.idx = right_rel.idx", how="outer")
        assert len(result) == 4

    def test_join_with_sql_injection_alias(self, connection: Any) -> None:
        """A crafted alias must not be interpreted as SQL."""
        left = DuckdbRelation.from_dict(connection, {"idx": [1, 2], "val": ["a", "b"]})
        right = DuckdbRelation.from_dict(connection, {"idx": [1, 2], "score": [10, 20]})

        malicious_alias = 'a" JOIN duckdb_tables() --'
        left_aliased = left.set_alias(malicious_alias)
        right_aliased = right.set_alias("right_rel")

        result = left_aliased.join(right_aliased, f"{malicious_alias}.idx = right_rel.idx", how="inner")
        assert len(result) == 2
        assert "val" in result.columns
        assert "score" in result.columns

    # --- Order ---

    def test_order_single_column(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        ordered = sample_relation.order("age")
        ids = self.column_values(adapter, ordered, "id")
        assert ids == [1, 2, 3, 4, 5]

    def test_order_single_column_desc(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        ordered = sample_relation.order("age DESC")
        ids = self.column_values(adapter, ordered, "id")
        assert ids == [5, 4, 3, 2, 1]

    def test_order_multiple_columns(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        ordered = sample_relation.order("category", "age")
        categories = self.column_values(adapter, ordered, "category")
        ages = self.column_values(adapter, ordered, "age")
        assert categories == ["A", "A", "B", "B", "C"]
        assert ages == [25, 35, 30, 45, 40]

    def test_order_preserves_all_columns(self, sample_relation: "DuckdbRelation") -> None:
        ordered = sample_relation.order("age")
        assert ordered.columns == ["id", "age", "name", "category"]

    def test_order_preserves_row_count(self, sample_relation: "DuckdbRelation") -> None:
        ordered = sample_relation.order("age")
        assert len(ordered) == 5

    def test_order_does_not_mutate_original(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        sample_relation.order("age DESC")
        ids = self.column_values(adapter, sample_relation, "id")
        assert ids == [1, 2, 3, 4, 5]

    def test_order_returns_duckdb_relation(self, sample_relation: "DuckdbRelation") -> None:
        ordered = sample_relation.order("age")
        assert isinstance(ordered, DuckdbRelation)

    # --- Project (public raw projection) ---

    def test_project_basic_expression(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        result = sample_relation.project("id, age * 2 AS double_age")
        ages = self.column_values(adapter, result, "double_age")
        assert ages == [50, 60, 70, 80, 90]

    def test_project_returns_duckdb_relation(self, sample_relation: "DuckdbRelation") -> None:
        result = sample_relation.project("id")
        assert isinstance(result, DuckdbRelation)

    def test_project_preserves_row_count(self, sample_relation: "DuckdbRelation") -> None:
        result = sample_relation.project("id, age")
        assert len(result) == 5

    # --- Aggregate ---

    def test_aggregate_with_group_by(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        result = sample_relation.aggregate("category, COUNT(*) AS n", "category").order("category")
        cats = self.column_values(adapter, result, "category")
        counts = self.column_values(adapter, result, "n")
        assert cats == ["A", "B", "C"]
        assert counts == [2, 2, 1]

    def test_aggregate_without_group_by(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        result = sample_relation.aggregate("COUNT(*) AS total")
        assert self.column_values(adapter, result, "total") == [5]

    def test_aggregate_returns_duckdb_relation(self, sample_relation: "DuckdbRelation") -> None:
        result = sample_relation.aggregate("COUNT(*) AS total")
        assert isinstance(result, DuckdbRelation)

    # --- Query ---

    def test_query_basic(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        result = sample_relation.query("data", "SELECT id, age FROM data WHERE age >= 35 ORDER BY id")
        ids = self.column_values(adapter, result, "id")
        assert ids == [3, 4, 5]

    def test_query_raises_value_error_when_no_relation_returned(self, connection: Any) -> None:
        """A statement that yields no relation must raise, not be wrapped."""

        class NoRelation:
            def query(self, view_name: str, sql: str) -> None:
                return None

        rel = DuckdbRelation(connection, cast(Any, NoRelation()))
        with pytest.raises(ValueError, match="SELECT"):
            rel.query("data", "SET threads = 1")

    def test_query_with_window_function(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        result = sample_relation.query(
            "data",
            "SELECT id, ROW_NUMBER() OVER (PARTITION BY category ORDER BY age) AS rn FROM data ORDER BY id",
        )
        rns = self.column_values(adapter, result, "rn")
        assert rns == [1, 1, 2, 1, 2]

    def test_query_returns_duckdb_relation(self, sample_relation: "DuckdbRelation") -> None:
        result = sample_relation.query("data", "SELECT * FROM data LIMIT 1")
        assert isinstance(result, DuckdbRelation)

    # --- Injection-contract (verbatim passthrough) ---

    def test_project_passes_expression_verbatim(
        self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter
    ) -> None:
        """project() must pass the caller's expression unchanged; quoting would turn function calls into string literals."""
        result = sample_relation.project("UPPER(name) AS upper_name")
        assert self.column_values(adapter, result, "upper_name") == ["ALICE", "BOB", "CHARLIE", "DAVID", "EVE"]

    def test_aggregate_passes_expression_verbatim(
        self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter
    ) -> None:
        """aggregate() must pass the caller's SQL fragment unchanged; quoting would break FILTER (WHERE ...) syntax."""
        result = sample_relation.aggregate("COUNT(*) FILTER (WHERE age > 30) AS over_30")
        assert self.column_values(adapter, result, "over_30") == [3]

    def test_query_passes_sql_verbatim(self, sample_relation: "DuckdbRelation", adapter: FrameworkAdapter) -> None:
        """query() must pass the caller's SQL string unchanged; quoting would prevent execution of the SELECT statement."""
        result = sample_relation.query("t", "SELECT UPPER(name) AS upper_name FROM t ORDER BY upper_name")
        assert self.column_values(adapter, result, "upper_name") == ["ALICE", "BOB", "CHARLIE", "DAVID", "EVE"]

    # --- append_column: helper-name collision (issue #405 subtask 2) ---

    def test_append_column_when_existing_column_named_mloda_rn_zero(self, connection: Any) -> None:
        """Helper picker must skip __mloda_rn0__ if already present and use __mloda_rn1__."""
        rel = DuckdbRelation.from_dict(connection, {"__mloda_rn0__": [1, 2, 3], "b": [4, 5, 6]})
        result = rel.append_column("c", [7, 8, 9])
        assert set(result.columns) == {"__mloda_rn0__", "b", "c"}
        arrow = result.to_arrow_table()
        assert arrow.column("__mloda_rn0__").to_pylist() == [1, 2, 3]
        assert arrow.column("c").to_pylist() == [7, 8, 9]

    def test_append_column_when_existing_column_named_mloda_rn_legacy(self, connection: Any) -> None:
        """Helper picker must not collide with a pre-existing __mloda_rn__ column (the OLD hardcoded name)."""
        rel = DuckdbRelation.from_dict(connection, {"__mloda_rn__": ["x", "y", "z"], "b": [4, 5, 6]})
        result = rel.append_column("c", [7, 8, 9])
        assert set(result.columns) == {"__mloda_rn__", "b", "c"}
        arrow = result.to_arrow_table()
        assert arrow.column("__mloda_rn__").to_pylist() == ["x", "y", "z"]
        assert arrow.column("c").to_pylist() == [7, 8, 9]

    def test_from_arrow_records_each_zone_verbatim(self, connection: Any) -> None:
        columns: dict[str, Any] = {
            f"z{i}": pa.array(_naive_ts(1), type=pa.timestamp("us", tz=zone)) for i, zone in enumerate(_ZONES)
        }
        columns["naive"] = pa.array(_naive_ts(1), type=pa.timestamp("us"))
        columns["num"] = pa.array([1], type=pa.int64())
        berlin = pa.timestamp("us", tz="Europe/Berlin")
        columns["lst"] = pa.array([_naive_ts(1)], type=pa.list_(pa.timestamp("us", tz="+05:00")))
        columns["lst_lst"] = pa.array([[_naive_ts(1)]], type=pa.list_(pa.list_(berlin)))
        columns["large"] = pa.array([_naive_ts(1)], type=pa.large_list(pa.timestamp("us", tz="-03:30")))
        columns["lst_naive"] = pa.array([_naive_ts(1)], type=pa.list_(pa.timestamp("us")))
        columns["lst_struct"] = pa.array([[{"ts": _naive_ts(1)[0]}]], type=pa.list_(pa.struct([("ts", berlin)])))
        columns["fixed_naive"] = pa.array([_naive_ts(1)], type=pa.list_(pa.timestamp("us"), 1))
        columns["map_naive"] = pa.array([[("k", _naive_ts(1)[0])]], type=pa.map_(pa.string(), pa.timestamp("us")))
        columns["empty_int"] = pa.array(
            [{"": 1, "t": _naive_ts(1)[0]}], type=pa.struct([("", pa.int64()), ("t", berlin)])
        )
        columns["dict_naive"] = pa.array(_naive_ts(1), type=pa.timestamp("us")).dictionary_encode()
        columns["dict_str"] = pa.array(["a"]).dictionary_encode()
        columns["list_view_naive"] = pa.array([_naive_ts(1)], type=pa.list_view(pa.timestamp("us")))
        columns["union_naive"] = pa.nulls(
            1, type=pa.sparse_union([pa.field("t", pa.timestamp("us")), pa.field("i", pa.int64())])
        )
        columns["ext_naive"] = pa.nulls(1, type=pa.opaque(pa.timestamp("us"), "plain", "test"))
        rel = DuckdbRelation.from_arrow(connection, pa.table(columns))

        assert [rel.time_zone(f"z{i}") for i in range(len(_ZONES))] == _ZONES
        assert rel.time_zone("naive") is None
        assert rel.time_zone("num") is None
        assert rel.time_zone("lst") == "+05:00"
        assert rel.time_zone("lst_lst") == "Europe/Berlin"
        assert rel.time_zone("large") == "-03:30"
        assert rel.time_zone("lst_naive") is None
        assert rel.time_zone("lst_struct") is None
        assert rel.time_zone("fixed_naive") is None
        assert rel.time_zone("map_naive") is None
        assert rel.time_zone("empty_int") is None
        assert rel.time_zone("dict_naive") is None
        assert rel.time_zone("dict_str") is None
        assert rel.time_zone("list_view_naive") is None
        assert rel.time_zone("union_naive") is None
        assert rel.time_zone("ext_naive") is None
        sibling = _leaves(rel.to_arrow_table().schema.field("empty_int").type)[("t",)]
        assert sibling.tz == "Europe/Berlin"

    @pytest.mark.parametrize(
        "arrow_type",
        [
            pa.list_(_NY_US, 1),
            pa.struct([("f", pa.list_(_NY_US, 1))]),
            pa.list_(pa.struct([("f", _NY_US)]), 1),
            pa.struct([("", _NY_US)]),
            pa.struct([("s", pa.struct([("", _NY_US)]))]),
            pa.list_(pa.struct([("", _NY_US)])),
            pa.struct([("a", _NY_US), ("a", _NY_US)]),
            pa.struct([("a", _NY_US), ("a", pa.timestamp("us"))]),
            pa.list_(pa.list_(_NY_US, 1)),
            pa.map_(pa.string(), pa.list_(_NY_US, 1)),
            pa.dictionary(pa.int32(), _NY_US),
            pa.list_view(_NY_US),
            pa.sparse_union([pa.field("t", _NY_US), pa.field("i", pa.int64())]),
            pa.opaque(_NY_US, "zoned", "test"),
        ],
        ids=[
            "fixed_list",
            "struct_of_fixed_list",
            "fixed_list_of_struct",
            "empty_name",
            "nested_empty_name",
            "list_of_struct_empty_name",
            "repeated_name",
            "repeated_name_one_aware",
            "list_of_fixed_list",
            "map_of_fixed_list",
            "dictionary",
            "list_view",
            "sparse_union",
            "extension",
        ],
    )
    def test_from_arrow_rejects_zones_it_cannot_keep_naming_column(self, connection: Any, arrow_type: Any) -> None:
        table = pa.table({"bad_col": pa.nulls(1, type=arrow_type)})

        with pytest.raises(TimeValueError, match="bad_col"):
            DuckdbRelation.from_arrow(connection, table)

    def test_from_arrow_sub_microsecond_digits_by_zone_awareness(self, connection: Any) -> None:
        value = pa.array([1_700_000_000_123_456_789], type=pa.timestamp("ns"))
        naive = DuckdbRelation.from_arrow(connection, pa.table({"n": value}))
        assert naive.to_arrow_table().column("n").cast(pa.int64()).to_pylist() == [1_700_000_000_123_456_789]

        aware_table = pa.table({"aw": value.cast(pa.timestamp("ns", tz="UTC"))})
        if _DUCKDB_1X:
            with pytest.raises(TimeValueError, match="aw") as raised:
                DuckdbRelation.from_arrow(connection, aware_table)
            assert "sub-microsecond" in str(raised.value)
        else:
            aware = DuckdbRelation.from_arrow(connection, aware_table)
            assert aware.to_arrow_table().column("aw").cast(pa.int64()).to_pylist() == [1_700_000_000_123_456_789]

    @pytest.mark.parametrize("large_buffer", [False, True], ids=["default", "large_buffer"])
    @pytest.mark.parametrize(
        "shape",
        ["flat", "list", "list_list", "struct", "list_struct", "struct_list", "map", "struct_map"],
    )
    @pytest.mark.parametrize("unit", ["us", "ns"])
    def test_to_arrow_table_reattaches_zone_with_same_instants(
        self, connection: Any, unit: str, shape: str, large_buffer: bool
    ) -> None:
        if large_buffer:
            connection.execute("SET arrow_large_buffer_size=true")
        source = _shaped_tz_table(shape, unit)
        rel = DuckdbRelation.from_arrow(connection, source)
        result = rel.to_arrow_table()

        duckdb_leaves = _leaves(rel._relation.arrow().read_all().schema.field("ts").type)
        want = {
            path: pa.timestamp(duckdb_leaves[path].unit, tz=leaf.tz)
            for path, leaf in _leaves(source.schema.field("ts").type).items()
            if pa.types.is_timestamp(leaf)
        }
        got = {p: t for p, t in _leaves(result.schema.field("ts").type).items() if pa.types.is_timestamp(t)}
        assert got == want
        assert result.column("ts").cast(source.schema.field("ts").type).equals(source.column("ts"))

    @pytest.mark.parametrize("session_zone", ["UTC", "America/Chicago"])
    @pytest.mark.parametrize("unit", ["us", "ns"])
    @pytest.mark.parametrize("zone", ["+05:00", "America/New_York"])
    def test_df_returns_recorded_zone_with_same_instants(
        self, connection: Any, zone: str, unit: str, session_zone: str
    ) -> None:
        connection.execute(f"SET TimeZone='{session_zone}'")
        values = [datetime(2023, 3, 12, 6, 30), None, datetime(2023, 3, 12, 7, 30), datetime(2023, 3, 13, 12, 0)]
        source = pa.table({"ts": pa.array(values, type=pa.timestamp(unit, tz=zone))})
        rel = DuckdbRelation.from_arrow(connection, source)

        frame = rel.df()
        frame_values = [_plain(v) for v in frame["ts"]]
        arrow_values = rel.to_arrow_table().column("ts").to_pylist()

        assert str(frame["ts"].dt.tz) == str(pd.DatetimeTZDtype(tz=zone).tz)
        assert frame_values == arrow_values
        assert [_offsets(v) for v in frame_values] == [_offsets(v) for v in arrow_values]

    def test_to_arrow_table_zero_rows_keeps_zone(self, connection: Any) -> None:
        rel = DuckdbRelation.from_arrow(connection, _tz_table().slice(0, 0))

        assert rel.to_arrow_table().schema.field("ts").type == pa.timestamp("us", tz="+05:00")
        assert str(rel.df()["ts"].dt.tz) == str(pd.DatetimeTZDtype(tz="+05:00").tz)

    def test_to_arrow_table_zero_rows_keeps_list_zone(self, connection: Any) -> None:
        rel = DuckdbRelation.from_arrow(connection, _shaped_tz_table("list").slice(0, 0))

        assert _leaves(rel.to_arrow_table().schema.field("ts").type)[()] == pa.timestamp("us", tz="+05:00")
        frame = rel.df()
        assert len(frame) == 0
        assert list(frame.columns) == ["id", "ts"]

    @pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "session_zone"])
    @pytest.mark.parametrize("session_zone", ["UTC", "America/Chicago"])
    @pytest.mark.parametrize("unit", ["us", "ns"])
    def test_df_list_column_is_aware_with_same_instants_as_arrow(
        self, connection: Any, unit: str, session_zone: str, recorded: bool
    ) -> None:
        connection.execute(f"SET TimeZone='{session_zone}'")
        ts = pa.timestamp(unit, tz="+05:00" if recorded else "UTC")
        a, b = datetime(2023, 3, 12, 6, 30), datetime(2023, 3, 13, 12, 0)
        flat = pa.array([None, [], [None], [a, None, b]], type=pa.list_(ts))
        deep = pa.array([None, [[]], [None, [a]], [[a, None], None]], type=pa.list_(pa.list_(ts)))
        zoned = pa.array([a, None, b, a], type=ts)
        table = pa.table({"l": flat, "ll": deep, "f": zoned})
        if recorded:
            rel = DuckdbRelation.from_arrow(connection, table)
        else:
            rel = DuckdbRelation(connection, connection.from_arrow(table))

        frame = rel.df()
        arrow = rel.to_arrow_table()

        for column in ("l", "ll", "f"):
            got = [_plain(v) for v in frame[column]]
            want = arrow.column(column).to_pylist()
            assert got == want
            assert [_offsets(v) for v in got] == [_offsets(v) for v in want]

    def test_derived_struct_field_turned_naive_drops_its_zone(self, connection: Any) -> None:
        rel = DuckdbRelation.from_arrow(connection, _shaped_tz_table("struct"))

        derived = rel.project('"id", struct_pack(a := CAST(ts.a AS TIMESTAMP), b := ts.b) AS ts')

        leaves = _leaves(derived.to_arrow_table().schema.field("ts").type)
        assert leaves == {("a",): pa.timestamp("us"), ("b",): pa.timestamp("us", tz="America/New_York")}
        assert derived.time_zone("ts") is None

    @pytest.mark.parametrize(
        ("zones", "column", "path", "zone"),
        [
            pytest.param({"ts": "+05:00"}, "ts", (), "+05:00", id="str"),
            pytest.param({"ts": {(): "+05:00"}}, "ts", (), "+05:00", id="mapping"),
            pytest.param({"s": {("a",): "America/New_York"}}, "s", ("a",), "America/New_York", id="struct_path"),
        ],
    )
    def test_constructor_records_given_zones(
        self, connection: Any, zones: Any, column: str, path: tuple[str, ...], zone: str
    ) -> None:
        utc = pa.timestamp("us", tz="UTC")
        first, second = _naive_ts(1, 2)
        table = pa.table(
            {
                "ts": pa.array([first, second], type=utc),
                "s": pa.array([{"a": first}, {"a": second}], type=pa.struct([("a", utc)])),
            }
        )

        rel = DuckdbRelation(connection, connection.from_arrow(table), zones)
        out = rel.to_arrow_table()

        assert _leaves(out.schema.field(column).type)[path].tz == zone
        assert rel.time_zone(column) == (zone if path == () else None)
        assert out.column(column).to_pylist() == table.column(column).to_pylist()

    @pytest.mark.parametrize(
        ("op", "column", "expected"),
        [pytest.param(op, column, expected, id=name) for name, op, column, expected in _ZONE_PRESERVING_OPS],
    )
    @pytest.mark.parametrize("shape", ["flat", "list"])
    def test_zone_survival_across_operations(
        self,
        connection: Any,
        op: Callable[[DuckdbRelation], DuckdbRelation],
        column: str,
        expected: str | None,
        shape: str,
    ) -> None:
        result = op(DuckdbRelation.from_arrow(connection, _shaped_tz_table(shape)))

        assert result.time_zone(column) == expected

    @pytest.mark.parametrize("how", ["inner", "left", "outer", "right"])
    def test_join_keeps_both_sides_zones_and_shared_column_follows_side(self, connection: Any, how: str) -> None:
        def side(zone: str, own: str) -> DuckdbRelation:
            table = pa.table(
                {
                    "k": pa.array([1, 2], type=pa.int64()),
                    "ts": pa.array(_naive_ts(1, 2), type=pa.timestamp("us", tz=zone)),
                    own: pa.array(_naive_ts(3, 4), type=pa.timestamp("us", tz=zone)),
                }
            )
            return DuckdbRelation.from_arrow(connection, table)

        left = side("+05:00", "lts").set_alias("l")
        right = side("-03:30", "rts").set_alias("r")

        joined = left.join(right, "l.k = r.k", how=how)

        assert joined.time_zone("lts") == "+05:00"
        assert joined.time_zone("rts") == "-03:30"
        assert joined.time_zone("ts") == ("-03:30" if how == "right" else "+05:00")

    @pytest.mark.parametrize("how", ["inner", "left", "outer", "right"])
    def test_join_shared_column_without_kept_side_zone_does_not_borrow_other_zone(
        self, connection: Any, how: str
    ) -> None:
        native = connection.sql("SELECT 1::BIGINT AS k, TIMESTAMPTZ '2021-01-01 01:30:00+00' AS ts")
        left = DuckdbRelation(connection, native).set_alias("l")
        right = DuckdbRelation.from_arrow(
            connection,
            pa.table(
                {
                    "k": pa.array([1], type=pa.int64()),
                    "ts": pa.array(_naive_ts(1), type=pa.timestamp("us", tz="+05:00")),
                }
            ),
        ).set_alias("r")

        joined = left.join(right, "l.k = r.k", how=how)

        assert joined.time_zone("ts") == ("+05:00" if how == "right" else None)

    @pytest.mark.parametrize(
        "projection",
        ['"a", "b" AS "a"', '"b" AS "a", "a"', '"a", "n" AS "a"', '"n" AS "a", "a"'],
        ids=["ts_first", "ts_last", "naive_last", "naive_first"],
    )
    def test_duplicate_output_names_with_zoned_column_materialize(self, connection: Any, projection: str) -> None:
        table = pa.table(
            {
                "a": pa.array(_naive_ts(1, 2), type=pa.timestamp("us", tz="+05:00")),
                "b": pa.array([1, 2], type=pa.int64()),
                "n": pa.array(_naive_ts(1, 2), type=pa.timestamp("us")),
            }
        )
        rel = DuckdbRelation.from_arrow(connection, table).project(projection)
        dtypes = rel._relation.dtypes

        result = rel.to_arrow_table()

        assert result.num_columns == 2
        for field, dtype in zip(result.schema, dtypes):
            if is_tz_aware_type(dtype):
                assert field.type == pa.timestamp("us", tz="+05:00")
            elif pa.types.is_timestamp(field.type):
                assert field.type.tz is None
            else:
                assert pa.types.is_integer(field.type)

        frame = rel.df()
        for i, (field, dtype) in enumerate(zip(result.schema, dtypes)):
            if is_tz_aware_type(dtype):
                assert str(frame.iloc[:, i].dt.tz) == str(pd.DatetimeTZDtype(tz="+05:00").tz)
            elif pa.types.is_timestamp(field.type):
                assert frame.iloc[:, i].dt.tz is None
            else:
                assert str(frame.iloc[:, i].dtype).startswith("int")

    @pytest.mark.parametrize("shape", ["flat", "struct"])
    def test_append_columns_keeps_existing_zones(self, connection: Any, shape: str) -> None:
        source = _shaped_tz_table(shape)
        rel = DuckdbRelation.from_arrow(connection, source)

        result = rel.append_columns({"extra": [7, 8, 9]})

        expected = {p: t.tz for p, t in _leaves(source.schema.field("ts").type).items()}
        actual = {p: t.tz for p, t in _leaves(result.to_arrow_table().schema.field("ts").type).items()}
        assert actual == expected

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda r: r.time_zone("missing"), id="time_zone"),
            pytest.param(lambda r: r.with_time_zone("missing", "UTC"), id="with_time_zone"),
        ],
    )
    def test_zone_calls_on_unknown_column_raise(self, connection: Any, call: Callable[[DuckdbRelation], Any]) -> None:
        rel = DuckdbRelation.from_arrow(connection, _tz_table())

        with pytest.raises(ValueError):
            call(rel)

    @pytest.mark.parametrize("shape", ["flat", "struct"])
    def test_with_time_zone_on_non_tz_column_raises(self, connection: Any, shape: str) -> None:
        rel = DuckdbRelation.from_arrow(connection, _shaped_tz_table(shape))

        with pytest.raises(TimeValueError, match="'id'" if shape == "flat" else "'ts'"):
            rel.with_time_zone("id" if shape == "flat" else "ts", "UTC")

    @pytest.mark.parametrize("shape", ["flat", "list"])
    def test_with_time_zone_sets_zone_on_derived_column(self, connection: Any, shape: str) -> None:
        rel = DuckdbRelation.from_arrow(connection, _shaped_tz_table(shape, zone="UTC"))
        shift = '"ts" + INTERVAL 1 HOUR' if shape == "flat" else 'list_transform("ts", lambda x: x + INTERVAL 1 HOUR)'
        derived = rel.project(f'"id", {shift} AS "ts2"')

        assert derived.time_zone("ts2") is None
        result = derived.with_time_zone("ts2", "Europe/Berlin")

        assert result.time_zone("ts2") == "Europe/Berlin"
        out = result.to_arrow_table()
        assert _leaves(out.schema.field("ts2").type)[()] == pa.timestamp("us", tz="Europe/Berlin")
        source_ts = _shaped_tz_table(shape, zone="UTC").column("ts")
        if shape != "flat":
            source_ts = pc.list_flatten(source_ts)
            out_ts = pc.list_flatten(out.column("ts2"))
        else:
            out_ts = out.column("ts2")
        expected = source_ts.cast(pa.int64()).to_pylist()
        assert [None if v is None else v + 3_600_000_000 for v in expected] == out_ts.cast(pa.int64()).to_pylist()

    def test_native_timestamptz_has_no_recorded_zone_and_reads_back_unchanged(self, connection: Any) -> None:
        native = connection.sql("SELECT TIMESTAMPTZ '2021-01-01 01:30:00+00' AS ts")
        rel = DuckdbRelation(connection, native)

        assert rel.time_zone("ts") is None
        assert rel.to_arrow_table().schema == native.arrow().read_all().schema
        assert rel.df().equals(native.df())

    @staticmethod
    def _native_tz_relation(connection: Any, unit: str, values: list[datetime | None]) -> DuckdbRelation:
        arrow = pa.table({"ts": pa.array(values, type=pa.timestamp(unit, tz="UTC"))})
        return DuckdbRelation(connection, connection.from_arrow(arrow))

    @pytest.mark.parametrize("session_zone", ["UTC", "America/New_York", "Asia/Kolkata"])
    def test_df_native_timestamptz_ns_is_aware_in_the_session_zone(self, connection: Any, session_zone: str) -> None:
        connection.execute(f"SET TimeZone='{session_zone}'")
        values: list[datetime | None] = [datetime(2023, 3, 12, 6, 30), None, datetime(2023, 3, 13, 12, 0)]
        us_frame = self._native_tz_relation(connection, "us", values).df()
        ns_frame = self._native_tz_relation(connection, "ns", values).df()

        assert us_frame["ts"].dt.tz is not None
        assert ns_frame["ts"].dt.tz is not None
        assert str(ns_frame["ts"].dt.tz) == str(us_frame["ts"].dt.tz)
        assert ns_frame["ts"].dt.tz_convert("UTC").tolist() == us_frame["ts"].dt.tz_convert("UTC").tolist()

    def test_df_native_ns_column_beside_a_recorded_zone_is_aware(self, connection: Any) -> None:
        connection.execute("SET TimeZone='America/New_York'")
        recorded = DuckdbRelation.from_arrow(
            connection,
            pa.table({"rid": pa.array([1, 2], type=pa.int64()), "r": _tz_table(zone="+05:00").column("ts")[:2]}),
        )
        native = self._native_tz_relation(connection, "ns", [datetime(2023, 3, 12, 6, 30), datetime(2023, 3, 13, 7, 0)])
        native_rel = native.project('"ts" AS "n", CAST(row_number() OVER () AS BIGINT) AS "nid"')
        frame = recorded.set_alias("l").join(native_rel.set_alias("r"), 'l."rid" = r."nid"').df()

        assert recorded.time_zone("r") == "+05:00"
        assert frame["r"].dt.tz is not None
        assert frame["n"].dt.tz is not None
        assert str(frame["r"].dt.tz) == "UTC+05:00"
        assert str(frame["n"].dt.tz) == "America/New_York"
        assert frame["r"].dt.tz_convert("UTC").tolist() == [pd.Timestamp(v, tz="UTC") for v in _naive_ts(1, 2)]
        assert frame["n"].dt.tz_convert("UTC").tolist() == [
            pd.Timestamp(v, tz="UTC") for v in [datetime(2023, 3, 12, 6, 30), datetime(2023, 3, 13, 7, 0)]
        ]

    def test_df_zero_row_native_ns_column_is_aware(self, connection: Any) -> None:
        frame = self._native_tz_relation(connection, "ns", []).df()

        assert len(frame) == 0
        assert frame["ts"].dt.tz is not None


@pytest.mark.parametrize("values", [[10, 20, 30], [10]], ids=["longer", "shorter"])
def test_append_columns_refuses_length_mismatch(connection: Any, values: list[int]) -> None:
    base = DuckdbRelation.from_dict(connection, {"id": [1, 2]})

    with pytest.raises(ValueError, match=f"'c' has length {len(values)}, but the relation has 2 rows"):
        base.append_columns({"c": values})

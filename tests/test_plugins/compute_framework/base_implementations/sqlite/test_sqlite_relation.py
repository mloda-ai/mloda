import datetime
import sqlite3
import types
import warnings
from collections.abc import Callable
from decimal import Decimal
from zoneinfo import ZoneInfo
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda._testing.compute_framework.merge_suite import make_merge_link
from mloda._testing.compute_framework.relation_suite import SqlRelationWindowSuite
from mloda._testing.framework_adapter import SqliteAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda.user import DataType, Index
from tests.helpers.time_zones import bad_zone_values
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_merge_engine import SqliteMergeEngine
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident
from mloda_plugins.compute_framework.base_implementations.sql.sql_window import (
    CurrentRow,
    OrderBy,
    Preceding,
    Unbounded,
    WindowFrame,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_affinity import sqlite_affinity_class
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import (
    _PROBE_ROWS,
    SqliteRelation,
    UnstorableColumnError,
    _infer_arrow_type_from_values,
    _is_numpy_scalar,
    _infer_sqlite_type_from_values,
    _sqlite_affinity_to_arrow_type,
)
from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG

_COLS = "a", "n", "d", "b", "t", "i", "r", "x"


def _row_count(connection: sqlite3.Connection) -> int:
    count: int = connection.execute("SELECT COUNT(*) FROM loose").fetchone()[0]
    return count


def _merge_with_self(method: str) -> Callable[[sqlite3.Connection], SqliteRelation]:
    def build(c: sqlite3.Connection) -> SqliteRelation:
        index = Index(("i",))
        merge = getattr(SqliteMergeEngine(c), method)
        result: SqliteRelation = merge(SqliteRelation(c, "loose"), SqliteRelation(c, "loose"), index, index)
        return result

    return build


def _merge_asof_loose(c: sqlite3.Connection) -> SqliteRelation:
    index = Index(("i",))
    cfg = AsOfJoinConfig(left_time_column="r", right_time_column="r", direction="backward")
    right = SqliteRelation(c, "loose").select("i", "r")
    result: SqliteRelation = SqliteMergeEngine(c).merge(
        SqliteRelation(c, "loose"), right, make_merge_link(JoinType.ASOF, index, index, cfg)
    )
    return result


_NO_HINT_BUILDERS: dict[str, Callable[[sqlite3.Connection], SqliteRelation]] = {
    "table": lambda c: SqliteRelation(c, "loose"),
    "select": lambda c: SqliteRelation(c, "loose").select(*_COLS),
    "limit": lambda c: SqliteRelation(c, "loose").limit(5),
    "order": lambda c: SqliteRelation(c, "loose").order("i"),
    "filter": lambda c: SqliteRelation(c, "loose").filter("1 = 1"),
    "filter_over_view": lambda c: SqliteRelation(c, "loose").limit(5).filter("1 = 1"),
    "append": lambda c: SqliteRelation(c, "loose").append_column("extra", [1, 2][: _row_count(c)]),
    "join": lambda c: SqliteRelation(c, "loose").join(SqliteRelation(c, "other"), "i"),
    "merge_union": _merge_with_self("merge_union"),
    "merge_append": _merge_with_self("merge_append"),
    "merge_asof": _merge_asof_loose,
}


class TestSqliteRelation(SqlRelationWindowSuite):
    adapter_class = SqliteAdapter

    def test_types_exposes_arrow_schema_from_arrow_aligned_with_columns(self, connection: sqlite3.Connection) -> None:
        arrow = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int64()),
                "score": pa.array([1.5, 2.5], type=pa.float64()),
                "name": pa.array(["Alice", "Bob"], type=pa.string()),
                "flag": pa.array([True, False], type=pa.bool_()),
            }
        )
        rel = SqliteRelation.from_arrow(connection, arrow)

        assert list(zip(rel.columns, rel.types, strict=True)) == [
            ("id", pa.int64()),
            ("score", pa.float64()),
            ("name", pa.string()),
            ("flag", pa.bool_()),
        ]

    def test_to_arrow_table_preserves_arrow_schema_for_non_empty_from_arrow(
        self, connection: sqlite3.Connection
    ) -> None:
        arrow = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int32()),
                "score": pa.array([1.5, 2.5], type=pa.float32()),
                "flag": pa.array([True, False], type=pa.bool_()),
            }
        )
        rel = SqliteRelation.from_arrow(connection, arrow)

        result = rel.to_arrow_table()
        flag_values = result.column("flag").to_pylist()

        assert {
            "schema": result.schema,
            "flag_value_types": [type(value) for value in flag_values],
            "flag_values": flag_values,
        } == {
            "schema": arrow.schema,
            "flag_value_types": [bool, bool],
            "flag_values": [True, False],
        }

    def test_raw_sql_star_projection_preserves_passthrough_arrow_types(self, connection: sqlite3.Connection) -> None:
        timestamps = [
            datetime.datetime(2024, 1, 1, 12, 0, 0, 123456),
            datetime.datetime(2024, 1, 2, 13, 30, 0, 654321),
        ]
        arrow = pa.table(
            {
                "id": pa.array([1, 2], type=pa.int32()),
                "flag": pa.array([True, False], type=pa.bool_()),
                "ts": pa.array(timestamps, type=pa.timestamp("us")),
            }
        )
        rel = SqliteRelation.from_arrow(connection, arrow)

        projected = rel.select(_raw_sql="*, id + 1 AS next_id")
        result = projected.to_arrow_table()

        projected_types_by_name = dict(zip(projected.columns, projected.types, strict=True))
        next_id_relation_type = projected_types_by_name["next_id"]
        next_id_materialized_type = result.schema.field("next_id").type
        flag_values = result.column("flag").to_pylist()

        assert {
            "projected_passthrough_types": [projected_types_by_name[column] for column in arrow.column_names],
            "materialized_passthrough_types": [result.schema.field(column).type for column in arrow.column_names],
            "next_id_relation_type": next_id_relation_type,
            "next_id_materialized_type": next_id_materialized_type,
            "next_id_relation_is_string": pa.types.is_string(next_id_relation_type),
            "next_id_relation_is_numeric": pa.types.is_integer(next_id_relation_type)
            or pa.types.is_floating(next_id_relation_type),
            "flag_values": flag_values,
            "flag_value_types": [type(value) for value in flag_values],
            "ts_values": result.column("ts").to_pylist(),
        } == {
            "projected_passthrough_types": [pa.int32(), pa.bool_(), pa.timestamp("us")],
            "materialized_passthrough_types": [pa.int32(), pa.bool_(), pa.timestamp("us")],
            "next_id_relation_type": next_id_materialized_type,
            "next_id_materialized_type": pa.int64(),
            "next_id_relation_is_string": False,
            "next_id_relation_is_numeric": True,
            "flag_values": [True, False],
            "flag_value_types": [bool, bool],
            "ts_values": timestamps,
        }

    def test_raw_sql_expression_type_survives_empty_filter(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(
            connection,
            pa.table({"id": pa.array([1, 2], type=pa.int32())}),
        )

        projected = rel.select(_raw_sql="*, id + 1 AS next_id")
        empty = projected.filter("id > ?", (10,))
        types_by_name = dict(zip(empty.columns, empty.types, strict=True))
        result = empty.to_arrow_table()

        assert {
            "row_count": result.num_rows,
            "relation_next_id_type": types_by_name["next_id"],
            "arrow_next_id_type": result.schema.field("next_id").type,
        } == {
            "row_count": 0,
            "relation_next_id_type": pa.int64(),
            "arrow_next_id_type": pa.int64(),
        }

    @pytest.mark.parametrize(
        "case, expected",
        [
            ("star", pa.int64()),
            ("non_star", pa.int64()),
            ("filtered_star", pa.int64()),
            ("float_expr", pa.float64()),
            ("text_expr", pa.string()),
            ("row_number", pa.int64()),
            ("raw_then_order", pa.int64()),
        ],
    )
    def test_computed_column_type_is_the_same_without_rows(
        self, connection: sqlite3.Connection, case: str, expected: pa.DataType
    ) -> None:
        def source(rows: bool) -> SqliteRelation:
            data = {
                "value": pa.array([1, 2] if rows else [], pa.int64()),
                "score": pa.array([1.5, 2.5] if rows else [], pa.float64()),
                "name": pa.array(["a", "b"] if rows else [], pa.string()),
            }
            return SqliteRelation.from_arrow(connection, pa.table(data))

        def build(rel: SqliteRelation) -> tuple[SqliteRelation, str]:
            if case == "star":
                return rel.select(_raw_sql="*, value * 2 AS doubled"), "doubled"
            if case == "non_star":
                return rel.select(_raw_sql="value * 2 AS doubled"), "doubled"
            if case == "filtered_star":
                return rel.filter("value > ?", (10,)).select(_raw_sql="*, value * 2 AS doubled"), "doubled"
            if case == "float_expr":
                return rel.select(_raw_sql="*, score + 10 AS plus"), "plus"
            if case == "text_expr":
                return rel.select(_raw_sql="*, name || 'x' AS tagged"), "tagged"
            if case == "row_number":
                return rel.with_row_number("rn", order_by=[OrderBy("value")]), "rn"
            return rel.select(_raw_sql="*, value * 2 AS doubled").order("value"), "doubled"

        for rel in (source(rows=False), source(rows=True)):
            built, column = build(rel)
            arrow = built.to_arrow_table()
            relation_type = dict(zip(built.columns, built.types, strict=True))[column]
            assert arrow.schema.field(column).type == expected
            assert relation_type == expected

    def test_from_dict_mixed_zone_column_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection
    ) -> None:
        values, _ = bad_zone_values("mixed")
        with pytest.raises(ValueError) as error:
            SqliteRelation.from_dict(connection, {"zoned": values})
        assert "zoned" in str(error.value)
        assert connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall() == []

    def test_to_arrow_table_mixed_zone_rows_raise_naming_column(self, connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE zoned_rows (zoned)")
        connection.executemany(
            "INSERT INTO zoned_rows VALUES (?)", [("2023-03-11T12:00:00-05:00",), ("2023-03-11T12:00:00+05:30",)]
        )
        connection.row_factory = lambda _cursor, row: tuple(
            datetime.datetime.fromisoformat(v) if isinstance(v, str) else v for v in row
        )
        with pytest.raises(ValueError) as error:
            SqliteRelation(connection, "zoned_rows").to_arrow_table()
        assert "zoned" in str(error.value)

    def test_mixed_storage_classes_become_string(self, connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE loose (a)")
        connection.executemany("INSERT INTO loose VALUES (?)", [(1,), ("y",)])
        loose = SqliteRelation(connection, "loose").select("a").to_arrow_table()
        full = SqliteRelation.from_arrow(connection, pa.table({"value": pa.array([1, 2], pa.int64())}))
        case = full.select(_raw_sql="*, CASE WHEN value = 1 THEN 'n/a' ELSE value END AS mixed").to_arrow_table()

        assert (loose.schema.field("a").type, loose.column("a").to_pylist()) == (pa.string(), ["1", "y"])
        assert (case.schema.field("mixed").type, case.column("mixed").to_pylist()) == (pa.string(), ["n/a", "2"])

    def test_int_and_float_mix_stays_float64(self, connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE nums (a)")
        connection.executemany("INSERT INTO nums VALUES (?)", [(1,), (2.5,)])
        arrow = SqliteRelation(connection, "nums").select("a").to_arrow_table()
        assert (arrow.schema.field("a").type, arrow.column("a").to_pylist()) == (pa.float64(), [1.0, 2.5])

    def test_column_arrow_cannot_build_raises_value_error_naming_it(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"bad_int": pa.array([1], pa.int64())}))
        connection.execute(f"INSERT INTO {quote_ident(rel.table_name)} VALUES ('text')")  # nosec
        with pytest.raises(ValueError, match="bad_int"):
            rel.to_arrow_table()

        connection.execute("CREATE TABLE texty (bad_mix)")
        connection.executemany("INSERT INTO texty VALUES (?)", [("y",), (b"\xff",)])
        with pytest.raises(ValueError, match="bad_mix"):
            SqliteRelation(connection, "texty").select("bad_mix").to_arrow_table()

    @pytest.mark.parametrize("rows", [False, True])
    def test_relation_without_hints_types_raw_projection(self, connection: sqlite3.Connection, rows: bool) -> None:
        connection.execute("CREATE TABLE plain (value INTEGER, score REAL)")
        if rows:
            connection.executemany("INSERT INTO plain VALUES (?, ?)", [(1, 1.5), (2, 2.5)])
        built = SqliteRelation(connection, "plain").select(_raw_sql="*, value * 2 AS doubled")
        schema = built.to_arrow_table().schema
        types = dict(zip(built.columns, built.types, strict=True))
        expected = {"value": pa.int64(), "score": pa.float64(), "doubled": pa.int64()}

        assert {name: schema.field(name).type for name in expected} == expected
        assert types == expected

    @pytest.mark.parametrize("rows", [0, 1, 2])
    def test_lag_window_type_is_int64_for_any_row_count(self, connection: sqlite3.Connection, rows: int) -> None:
        source = SqliteRelation.from_arrow(connection, pa.table({"value": pa.array([1, 2][:rows], pa.int64())}))
        built = source.window("LAG(value)", "prev", order_by=[OrderBy("value")])
        types = dict(zip(built.columns, built.types, strict=True))

        assert built.to_arrow_table().schema.field("prev").type == pa.int64()
        assert types["prev"] == pa.int64()

    @pytest.mark.parametrize(
        "expr",
        [
            "LAG(score, 1)",
            "LEAD(score, 1)",
            "LAG(score, 2)",
            "LEAD(score, 2)",
            "LAG(score, 3)",
            "LEAD(score, 3)",
            "LAG(score, 6)",
            "LEAD(score, 6)",
        ],
    )
    @pytest.mark.parametrize("partition_by", [["region"], ["region", "sub"]])
    def test_offset_window_type_on_all_null_source_keeps_source_type(
        self, connection: sqlite3.Connection, expr: str, partition_by: list[str]
    ) -> None:
        table = pa.table({"region": ["A"] * 3, "sub": ["x"] * 3, "score": pa.array([None] * 3, pa.int64())})
        source = SqliteRelation.from_arrow(connection, table)
        built = source.window(expr, "w", partition_by=partition_by, order_by=[OrderBy("score")])
        built = built.select(_raw_sql="*, score - w AS d")
        types = dict(zip(built.columns, built.types, strict=True))
        schema = built.to_arrow_table().schema

        assert (types["w"], types["d"]) == (pa.int64(), pa.int64())
        assert (schema.field("w").type, schema.field("d").type) == (pa.int64(), pa.int64())

    @pytest.mark.parametrize("ordered", [False, True], ids=["unordered", "ordered"])
    @pytest.mark.parametrize("rows", [0, 3], ids=["empty", "all_null"])
    def test_chained_named_selects_keep_types_without_values(
        self, connection: sqlite3.Connection, rows: int, ordered: bool
    ) -> None:
        def fail_on_value(value: int | None) -> int | None:
            if value is not None:
                raise ValueError("value")
            return value

        connection.create_function("fail_on_value", 1, fail_on_value)
        built = SqliteRelation.from_arrow(connection, pa.table({"value": pa.array([None] * rows, pa.int64())}))
        features = [
            ("LAG(value, 4)", "first"),
            ("LAG(first, 4)", "second"),
            ("MAX(fail_on_value(value))", "failing"),
            ("LAG(first, 1)", "later"),
        ]
        for func, alias in features:
            numbered = built.with_row_number("rn", order_by=[OrderBy("value")])
            built = numbered.window(func, alias, order_by=[OrderBy("value")]).select(*built.columns, alias)
            if ordered:
                built = built.order("value")

        types = dict(zip(built.columns, built.types, strict=True))
        schema = built.to_arrow_table().schema
        kept = ["value", "first", "second", "later"]

        assert {name: types[name] for name in kept} == dict.fromkeys(kept, pa.int64())
        assert {name: schema.field(name).type for name in kept} == dict.fromkeys(kept, pa.int64())
        assert (types["failing"], schema.field("failing").type) == (pa.string(), pa.string())

    @pytest.mark.parametrize("rows", [0, 3], ids=["empty", "all_null"])
    def test_raw_sql_rename_does_not_keep_the_replaced_column_type(
        self, connection: sqlite3.Connection, rows: int
    ) -> None:
        table = pa.table({"a": pa.array([None] * rows, pa.int64()), "b": pa.array([None] * rows, pa.string())})

        built = SqliteRelation.from_arrow(connection, table).select("a", "b").select(_raw_sql="b AS a")

        assert (built.types, built.to_arrow_table().schema.types) == ([pa.string()], [pa.string()])

    @pytest.mark.parametrize("partition_by", [["region"], ["region", "sub"]])
    def test_offset_window_type_probe_limit_is_pinned(
        self, connection: sqlite3.Connection, partition_by: list[str]
    ) -> None:
        table = pa.table({"region": ["A"] * 3, "sub": ["x"] * 3, "score": pa.array([None] * 3, pa.int64())})
        source = SqliteRelation.from_arrow(connection, table)
        within = source.window(
            f"LAG(score, {_PROBE_ROWS - 2})", "w", partition_by=partition_by, order_by=[OrderBy("score")]
        )
        beyond = source.window(
            f"LAG(score, {_PROBE_ROWS - 1})", "w", partition_by=partition_by, order_by=[OrderBy("score")]
        )

        assert dict(zip(within.columns, within.types, strict=True))["w"] == pa.int64()
        assert dict(zip(beyond.columns, beyond.types, strict=True))["w"] == pa.string()

    @pytest.mark.parametrize("expr", ["LAG(score, 1)", "LAG(score, 6)"])
    @pytest.mark.parametrize(
        "projection",
        ["DISTINCT region, sub, score", "MIN(region) AS region, MIN(sub) AS sub, MAX(score) AS score"],
    )
    def test_offset_window_type_over_collapsing_projection_keeps_source_type(
        self, connection: sqlite3.Connection, projection: str, expr: str
    ) -> None:
        table = pa.table({"region": ["A"] * 3, "sub": ["x"] * 3, "score": pa.array([None] * 3, pa.int64())})
        source = SqliteRelation.from_arrow(connection, table).select(_raw_sql=projection)
        built = source.window(expr, "w", partition_by=["region"], order_by=[OrderBy("score")])
        built = built.select(_raw_sql="*, score - w AS d")
        types = dict(zip(built.columns, built.types, strict=True))
        schema = built.to_arrow_table().schema

        assert (types["w"], types["d"]) == (pa.int64(), pa.int64())
        assert (schema.field("w").type, schema.field("d").type) == (pa.int64(), pa.int64())

    @pytest.mark.parametrize(
        "raw_sql, column, expected",
        [
            ("*, NULLIF(value, 1) AS n", "n", pa.int64()),
            ("*, CASE WHEN value > 1 THEN value * 1.5 ELSE value END AS c", "c", pa.float64()),
        ],
    )
    def test_value_dependent_expression_type_without_rows(
        self, connection: sqlite3.Connection, raw_sql: str, column: str, expected: pa.DataType
    ) -> None:
        source = SqliteRelation.from_arrow(connection, pa.table({"value": pa.array([], pa.int64())}))
        built = source.select(_raw_sql=raw_sql)

        assert built.to_arrow_table().schema.field(column).type == expected
        assert dict(zip(built.columns, built.types, strict=True))[column] == expected

    def test_chained_projections_and_windows_do_not_scan_while_building(self, connection: sqlite3.Connection) -> None:
        source = SqliteRelation.from_arrow(
            connection,
            pa.table({"value": pa.array([], pa.int64()), "ts": pa.array([], pa.timestamp("us", tz="Europe/Berlin"))}),
        )
        statements: list[str] = []
        connection.set_trace_callback(statements.append)

        built = (
            source.select(_raw_sql="*, value * 2 AS doubled")
            .select(_raw_sql="*, doubled * 2 AS quad")
            .select("value", "ts", "quad")
            .with_row_number("rn", order_by=[OrderBy("value")])
            .order("value")
            .order("ts")
            .window("ROW_NUMBER()", "by_ts", order_by=[OrderBy("ts")])
        )

        assert not [s for s in statements if s.startswith("SELECT *") and "LIMIT 0" not in s]
        types = dict(zip(built.columns, built.types, strict=True))
        assert (types["quad"], types["rn"]) == (pa.int64(), pa.int64())

    @pytest.mark.parametrize("helper", [False, True], ids=["plain", "all_null_helper"])
    def test_chained_named_selects_evaluate_each_feature_only_when_read(
        self, connection: sqlite3.Connection, helper: bool
    ) -> None:
        calls = 0

        def counting(value: int) -> int:
            nonlocal calls
            calls += 1
            return value

        connection.create_function("counting", 1, counting)
        kept_types = [pa.int64(), pa.string()] if helper else [pa.int64()]
        kept_values: dict[str, list[int | None]] = {"value": [3, 1, 2]}
        if helper:
            kept_values["helper"] = [None, None, None]
        costs: dict[int, int] = {}

        for count in (1, 4):
            # Fresh per count: a type cached on the source would hide the upstream reads.
            source = SqliteRelation.from_arrow(connection, pa.table({"value": pa.array([3, 1, 2], pa.int64())}))
            if helper:
                source = source.select(_raw_sql="*, NULL AS helper").select("value", "helper")
            calls = 0
            built = source
            for i in range(count):
                numbered = built.with_row_number("rn", order_by=[OrderBy("value")])
                windowed = numbered.window("SUM(counting(value))", f"f{i}", order_by=[OrderBy("value")])
                built = windowed.select(*built.columns, f"f{i}")

            assert calls == 0

            types = built.types
            table = built.to_arrow_table()
            costs[count] = calls
            features = [f"f{i}" for i in range(count)]

            assert types == kept_types + [pa.int64()] * count
            assert table.schema.types == types
            assert table.to_pydict() == {**kept_values, **{name: [6, 1, 3] for name in features}}

        assert costs[1] > 0
        assert costs[4] == 4 * costs[1]

    def test_columns_of_named_select_and_order_run_no_sql(self, connection: sqlite3.Connection) -> None:
        source = SqliteRelation.from_arrow(
            connection, pa.table({"value": pa.array([1], pa.int64()), "name": pa.array(["a"], pa.string())})
        )
        selected = source.select("name", "value")
        ordered = source.order("value")
        ordered_select = selected.order("value")
        statements: list[str] = []
        connection.set_trace_callback(statements.append)

        columns = [selected.columns, ordered.columns, ordered_select.columns]

        assert statements == []
        assert columns == [["name", "value"], ["value", "name"], ["name", "value"]]

    def test_select_repeated_name_keeps_suffixed_column(self, connection: sqlite3.Connection) -> None:
        source = SqliteRelation.from_arrow(connection, pa.table({"a": pa.array([1], pa.int64())}))

        assert source.select("a", "a").columns == ["a", "a:1"]

    def test_passthrough_types_survive_row_number_and_order(self, connection: sqlite3.Connection) -> None:
        arrow = pa.table(
            {
                "flag": pa.array([True], pa.bool_()),
                "ts": pa.array([datetime.datetime(2024, 1, 1)], pa.timestamp("us")),
            }
        )
        source = SqliteRelation.from_arrow(connection, arrow)
        numbered = source.with_row_number("rn", order_by=[OrderBy("flag")])
        ordered = numbered.order("flag")

        for rel in (numbered, ordered):
            types = dict(zip(rel.columns, rel.types, strict=True))
            assert (types["flag"], types["ts"]) == (pa.bool_(), pa.timestamp("us"))

    def test_invalid_timestamp_text_raises_value_error_naming_column(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"when_ts": pa.array([], pa.timestamp("us"))}))
        connection.execute(f"INSERT INTO {quote_ident(rel.table_name)} VALUES ('not a date')")  # nosec
        with pytest.raises(ValueError, match="when_ts"):
            rel.to_arrow_table()

    @pytest.mark.parametrize(
        ("zone", "stamp"),
        [
            ("Europe/Berlin", datetime.datetime(1890, 1, 1, tzinfo=ZoneInfo("Europe/Berlin"))),
            ("Africa/Monrovia", datetime.datetime(1960, 1, 1, tzinfo=ZoneInfo("Africa/Monrovia"))),
        ],
    )
    def test_stored_offset_with_seconds_round_trips_the_same_instant(
        self, connection: sqlite3.Connection, zone: str, stamp: datetime.datetime
    ) -> None:
        arrow = pa.table({"when_ts": pa.array([stamp], pa.timestamp("us", tz=zone))})
        back = SqliteRelation.from_arrow(connection, arrow).to_arrow_table().column("when_ts").to_pylist()
        assert back == [stamp]

    def test_date_only_text_in_timestamp_column_reads_as_midnight(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"when_ts": pa.array([], pa.timestamp("us"))}))
        connection.execute(f"INSERT INTO {quote_ident(rel.table_name)} VALUES ('2025-06-01')")  # nosec
        assert rel.to_arrow_table().column("when_ts").to_pylist() == [datetime.datetime(2025, 6, 1)]

    def test_datetime_text_in_date_column_raises_naming_the_column(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"day_col": pa.array([], pa.date32())}))
        connection.execute(f"INSERT INTO {quote_ident(rel.table_name)} VALUES ('2025-06-01T08:00:00')")  # nosec
        with pytest.raises(ValueError, match="day_col"):
            rel.to_arrow_table()

    def test_filter_aware_datetime_param_keeps_its_offset_text(self, connection: sqlite3.Connection) -> None:
        texts = pa.array(["2025-06-01T09:00:00+02:00", "2025-06-01T07:00:00+00:00"], pa.string())
        rel = SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2], "s": texts}))
        param = datetime.datetime(2025, 6, 1, 9, tzinfo=datetime.timezone(datetime.timedelta(hours=2)))
        assert rel.filter('"s" = ?', (param,)).to_arrow_table().column("id").to_pylist() == [1]

    def test_order_by_invalid_timestamp_text_raises_operational_error(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"when_ts": pa.array([], pa.timestamp("us"))}))
        connection.execute(f"INSERT INTO {quote_ident(rel.table_name)} VALUES ('not a date')")  # nosec
        ordered = rel.order("when_ts")
        with pytest.raises(sqlite3.OperationalError):
            ordered.to_arrow_table()

    @staticmethod
    def _berlin_rows(connection: sqlite3.Connection, rows: list[tuple[int, str | None]]) -> SqliteRelation:
        table = pa.table({"id": pa.array([], pa.int64()), "t": pa.array([], pa.timestamp("us", tz="Europe/Berlin"))})
        rel = SqliteRelation.from_arrow(connection, table)
        connection.executemany(f"INSERT INTO {quote_ident(rel.table_name)} VALUES (?, ?)", rows)  # nosec
        return rel

    def test_partition_and_rank_group_equal_instants_with_different_offsets(
        self, connection: sqlite3.Connection
    ) -> None:
        rel = self._berlin_rows(
            connection,
            [(1, "2025-10-26T02:30:00+02:00"), (2, "2025-10-26T01:30:00+01:00"), (3, "2025-10-26T02:10:00+01:00")],
        )
        result = (
            rel.window("COUNT(*)", "n", partition_by=("t",))
            .window("RANK()", "rk", order_by=("t",))
            .order("id")
            .to_arrow_table()
        )
        assert result.column("n").to_pylist() == [2, 2, 1]
        assert result.column("rk").to_pylist() == [1, 1, 3]

    @pytest.mark.parametrize(
        "table, column, expected",
        [
            (
                pa.table({"id": [1, 2], "c": pa.array([datetime.date(1970, 1, 2), datetime.date(1969, 12, 31)])}),
                "c",
                [1, -1],
            ),
            (
                pa.table(
                    {
                        "id": [1, 2],
                        "c": pa.array(
                            [datetime.datetime(1970, 1, 1, 0, 0, 1), datetime.datetime(1970, 1, 1)],
                            pa.timestamp("us", tz="UTC"),
                        ),
                    }
                ),
                "c",
                [1_000_000, 0],
            ),
            (
                pa.table(
                    {
                        "id": [1, 2],
                        "c": pa.array(
                            [datetime.datetime(1970, 1, 1, 0, 0, 1), datetime.datetime(1970, 1, 1)],
                            pa.timestamp("us"),
                        ),
                    }
                ),
                "c",
                [1_000_000, 0],
            ),
            (pa.table({"id": [1, 2], "c": pa.array([7, -3], pa.int64())}), "c", [7, -3]),
        ],
        ids=["date32", "timestamp_utc", "timestamp_naive_as_utc", "int64"],
    )
    def test_sort_key_values(
        self, connection: sqlite3.Connection, table: pa.Table, column: str, expected: list[int]
    ) -> None:
        rel = SqliteRelation.from_arrow(connection, table)
        for r in (rel, rel.order("id")):
            keys = r.select(_raw_sql=f"{r.sort_key(column)} AS k").to_arrow_table().column("k").to_pylist()
            assert keys == expected

    def test_sort_key_equal_instants_with_different_offsets_are_equal(self, connection: sqlite3.Connection) -> None:
        rel = self._berlin_rows(connection, [(1, "2025-10-26T02:30:00+02:00"), (2, "2025-10-26T01:30:00+01:00")])
        for r in (rel, rel.order("id")):
            keys = r.select(_raw_sql=f"{r.sort_key('t')} AS k").to_arrow_table().column("k").to_pylist()
            assert keys[0] == keys[1]
            assert isinstance(keys[0], int)

    @pytest.mark.parametrize(
        "arrow_type, values",
        [
            (
                pa.timestamp("us", tz="Europe/Berlin"),
                [datetime.datetime(2025, 10, d, tzinfo=datetime.UTC) for d in (24, 25, 26)],
            ),
            (pa.date32(), [datetime.date(2025, 10, d) for d in (24, 25, 26)]),
        ],
        ids=["timestamp", "date32"],
    )
    @pytest.mark.parametrize(
        "frame, expected",
        [
            (WindowFrame("range", Preceding(1), CurrentRow()), {"timestamp": None, "date32": [1, 2, 2]}),
            (WindowFrame("range", Unbounded(), CurrentRow()), {"timestamp": [1, 2, 3], "date32": [1, 2, 3]}),
            (WindowFrame("rows", Preceding(1), CurrentRow()), {"timestamp": [1, 2, 2], "date32": [1, 2, 2]}),
        ],
        ids=["range_offset", "range_unbounded", "rows_offset"],
    )
    def test_window_frame_offset_on_temporal_key(
        self,
        connection: sqlite3.Connection,
        arrow_type: pa.DataType,
        values: list[Any],
        frame: WindowFrame,
        expected: dict[str, list[int] | None],
    ) -> None:
        table = pa.table({"id": pa.array([1, 2, 3], pa.int64()), "when_ts": pa.array(values, arrow_type)})
        rel = SqliteRelation.from_arrow(connection, table)
        want = expected["timestamp" if pa.types.is_timestamp(arrow_type) else "date32"]
        if want is None:
            with pytest.raises(ValueError, match="when_ts"):
                rel.window("COUNT(*)", "n", order_by=("when_ts",), frame=frame)
        else:
            result = rel.window("COUNT(*)", "n", order_by=("when_ts",), frame=frame).order("id").to_arrow_table()
            assert result.column("n").to_pylist() == want

    def test_window_alias_collision_reported_before_range_offset_rejection(
        self, connection: sqlite3.Connection
    ) -> None:
        table = pa.table({"when_ts": pa.array([datetime.datetime(2025, 10, 26)], pa.timestamp("us"))})
        rel = SqliteRelation.from_arrow(connection, table)
        frame = WindowFrame("range", Preceding(1), CurrentRow())
        with pytest.raises(ValueError, match="already exists"):
            rel.window("COUNT(*)", "when_ts", order_by=("when_ts",), frame=frame)

    def test_utf8_bytes_in_text_column_decode(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"txt": pa.array(["x"], pa.string())}))
        connection.execute(f"INSERT INTO {quote_ident(rel.table_name)} VALUES (?)", (b"abc",))  # nosec
        arrow = rel.to_arrow_table()

        assert (arrow.schema.field("txt").type, arrow.column("txt").to_pylist()) == (pa.string(), ["x", "abc"])

    @pytest.mark.parametrize("rows", ["none", "nulls", "ints"])
    @pytest.mark.parametrize("builder", sorted(_NO_HINT_BUILDERS))
    def test_no_hint_columns_type_the_same_through_every_builder(
        self, connection: sqlite3.Connection, rows: str, builder: str
    ) -> None:
        connection.execute("CREATE TABLE loose (a, n NUMERIC, d DECIMAL, b BOOLEAN, t DATE, i INTEGER, r REAL, x BLOB)")
        connection.execute("CREATE TABLE other (i INTEGER, o)")
        connection.execute("INSERT INTO other VALUES (1, 'x')")
        if rows == "nulls":
            connection.executemany("INSERT INTO loose VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [(None,) * 8] * 2)
        if rows == "ints":
            connection.executemany("INSERT INTO loose VALUES (1, 1, 1, 1, 1, 1, 1.5, x'00')", [()] * 2)

        rel = _NO_HINT_BUILDERS[builder](connection)

        loose = ["a", "n", "d", "b", "t"]
        expected = {c: pa.int64() if rows == "ints" else pa.string() for c in loose}
        controls = {"i": pa.int64(), "r": pa.float64(), "x": pa.large_binary()}
        arrow = rel.to_arrow_table()
        schema = arrow.schema
        assert {c: schema.field(c).type for c in loose} == expected
        if rows == "nulls":
            assert all(v is None for c in loose for v in arrow.column(c).to_pylist())
        if rows == "none":
            assert {c: schema.field(c).type for c in controls} == controls
            by_name = dict(zip(rel.columns, rel.types, strict=True))
            assert {c: by_name[c] for c in [*loose, *controls]} == {**expected, **controls}

    @pytest.mark.parametrize("rows", [0, 1])
    @pytest.mark.parametrize("pseudo", ["rowid", "ROWID", "oid"])
    def test_select_pseudo_column_on_unhinted_table(
        self, connection: sqlite3.Connection, pseudo: str, rows: int
    ) -> None:
        connection.execute("CREATE TABLE loose (a, n NUMERIC)")
        connection.executemany("INSERT INTO loose VALUES (1, 1)", [()] * rows)

        selected = SqliteRelation(connection, "loose").select("a", pseudo)
        arrow = selected.to_arrow_table()

        assert selected.columns == ["a", "rowid"]
        assert (arrow.num_rows, arrow.schema.types[-1]) == (rows, pa.int64())

    @pytest.mark.parametrize("rows", [0, 1])
    @pytest.mark.parametrize("pseudo", ["rowid", "ROWID", "oid"])
    def test_select_pseudo_column_on_hinted_table(self, connection: sqlite3.Connection, pseudo: str, rows: int) -> None:
        built = SqliteRelation.from_arrow(connection, pa.table({"a": pa.array([1] * rows, pa.int64())}))

        selected = built.select("a", pseudo)

        expected = [pa.int64(), pa.int64()]
        assert selected.columns == ["a", "rowid"]
        assert (selected.types, selected.to_arrow_table().schema.types) == (expected, expected)

    @pytest.mark.parametrize("mode", ["join", "append"])
    def test_hinted_columns_mixed_with_unhinted_report_value_types(
        self, connection: sqlite3.Connection, mode: str
    ) -> None:
        connection.execute("CREATE TABLE unhinted (i INTEGER, a)")
        connection.execute("INSERT INTO unhinted VALUES (1, NULL)")
        if mode == "join":
            hinted = SqliteRelation.from_arrow(
                connection,
                pa.table(
                    {
                        "i": pa.array([1], pa.int64()),
                        "flag": pa.array([True], pa.bool_()),
                        "d": pa.array([datetime.date(2024, 1, 1)], pa.date32()),
                    }
                ),
            )
            rel = SqliteRelation(connection, "unhinted").join(hinted, "i")
            hinted_expected = {"flag": pa.int64(), "d": pa.string()}
        else:
            rel = SqliteRelation(connection, "unhinted").append_column("flag", [True])
            hinted_expected = {"flag": pa.int64()}

        schema = rel.to_arrow_table().schema
        by_name = dict(zip(rel.columns, rel.types, strict=True))
        assert {c: schema.field(c).type for c in hinted_expected} == hinted_expected
        assert {c: by_name[c] for c in hinted_expected} == hinted_expected

    def test_placeholder_row_failure_falls_back_to_string(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"value": pa.array([], pa.int64())}))
        arrow = rel.select(_raw_sql="*, rowid + 1 AS r").to_arrow_table()
        assert (arrow.num_rows, arrow.schema.field("r").type) == (0, pa.string())

    def test_append_column_preserves_bool_arrow_type(self, connection: sqlite3.Connection) -> None:
        base = SqliteRelation.from_arrow(connection, pa.table({"id": pa.array([1, 2], type=pa.int32())}))

        result = base.append_column("flag", [True, False])
        arrow = result.to_arrow_table()
        types_by_name = dict(zip(result.columns, result.types, strict=True))
        flag_values = arrow.column("flag").to_pylist()

        assert {
            "relation_flag_type": types_by_name["flag"],
            "arrow_flag_type": arrow.schema.field("flag").type,
            "flag_values": flag_values,
            "flag_value_types": [type(value) for value in flag_values],
        } == {
            "relation_flag_type": pa.bool_(),
            "arrow_flag_type": pa.bool_(),
            "flag_values": [True, False],
            "flag_value_types": [bool, bool],
        }

    def test_from_dict_preserves_bytes_as_large_binary(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(connection, {"payload": [b"abc", b"\xff\x00"]})
        expected_type = pa.large_binary()

        types_by_name = dict(zip(rel.columns, rel.types, strict=True))
        assert types_by_name["payload"] == expected_type

        arrow = rel.to_arrow_table()
        assert arrow.schema.field("payload").type == expected_type
        assert arrow.column("payload").to_pylist() == [b"abc", b"\xff\x00"]

    @pytest.mark.parametrize(
        ("cells", "arrow_type", "sqlite_type", "expected"),
        [
            ([np.int64(1), None, np.int64(3)], pa.int64(), "integer", [1, None, 3]),
            ([np.int32(1), np.int32(2), None], pa.int64(), "integer", [1, 2, None]),
            ([np.bool_(True), None, np.bool_(False)], pa.bool_(), "integer", [True, None, False]),
            ([np.float32(1.5), None, np.float32(2.5)], pa.float64(), "real", [1.5, None, 2.5]),
            ([1, pd.NA, 3], pa.int64(), "integer", [1, None, 3]),
            ([pd.NA, "a"], pa.string(), "text", [None, "a"]),
        ],
        ids=["int64", "int32", "bool", "float32", "pd_na_int", "pd_na_text"],
    )
    def test_from_dict_scalar_cells_store_as_python_values(
        self,
        connection: sqlite3.Connection,
        cells: list[Any],
        arrow_type: pa.DataType,
        sqlite_type: str,
        expected: list[Any],
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"x": cells})
        stored = [
            row[0]
            for row in connection.execute(f"SELECT typeof(x) FROM {quote_ident(rel.table_name)}").fetchall()  # nosec
        ]
        assert rel.types == [arrow_type]
        assert {t for t in stored if t != "null"} == {sqlite_type}
        assert rel.to_arrow_table().to_pylist() == [{"x": value} for value in expected]

    @pytest.mark.parametrize(
        ("column", "operator", "param", "expected_ids"),
        [
            ("n", "=", np.int64(2), [2]),
            ("n", "=", np.int32(2), [2]),
            ("flag", "=", np.bool_(True), [1]),
            ("f", "=", np.float32(1.5), [3]),
            ("ts", "=", np.datetime64("2024-01-02"), [2]),
            ("ts", "=", np.datetime64("2024-01-02T00:00:00"), [2]),
            ("ts", "<", np.datetime64("NaT"), []),
            ("n", "=", pd.NA, []),
        ],
        ids=["int64", "int32", "bool", "float32", "datetime64_day", "datetime64_second", "nat", "pd_na"],
    )
    def test_filter_binds_numpy_scalar_params(
        self, connection: sqlite3.Connection, column: str, operator: str, param: Any, expected_ids: list[int]
    ) -> None:
        rel = SqliteRelation.from_dict(
            connection,
            {
                "id": [1, 2, 3],
                "n": [0, 2, 5],
                "flag": [True, False, False],
                "f": [0.5, 2.5, 1.5],
                "ts": [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 2), datetime.datetime(2024, 1, 3)],
            },
        )
        result = rel.filter(f'"{column}" {operator} ?', (param,))
        assert [row["id"] for row in result.to_arrow_table().to_pylist()] == expected_ids

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (np.int64(1), True),
            (np.bool_(True), True),
            (np.datetime64("2024-01-01"), True),
            (np.array(1), False),
            (np.array([1, 2]), False),
            (1, False),
            (None, False),
        ],
        ids=["int64", "bool", "datetime64", "zero_dim_array", "array", "python_int", "none"],
    )
    def test_is_numpy_scalar(self, value: Any, expected: bool) -> None:
        assert _is_numpy_scalar(value) is expected

    def test_raw_sql_all_null_expression_type_is_order_independent(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"id": pa.array([1, 2], type=pa.int32())}))

        materialized_first = rel.select(_raw_sql="*, NULL AS empty_value")
        materialized_first_arrow = materialized_first.to_arrow_table()
        materialized_first_types = dict(zip(materialized_first.columns, materialized_first.types, strict=True))

        types_first = rel.select(_raw_sql="*, NULL AS empty_value")
        types_first_types = dict(zip(types_first.columns, types_first.types, strict=True))
        types_first_arrow = types_first.to_arrow_table()

        assert {
            "materialized_first_relation_type": materialized_first_types["empty_value"],
            "materialized_first_arrow_type": materialized_first_arrow.schema.field("empty_value").type,
            "types_first_relation_type": types_first_types["empty_value"],
            "types_first_arrow_type": types_first_arrow.schema.field("empty_value").type,
            "materialized_first_values": materialized_first_arrow.column("empty_value").to_pylist(),
            "types_first_values": types_first_arrow.column("empty_value").to_pylist(),
        } == {
            "materialized_first_relation_type": pa.string(),
            "materialized_first_arrow_type": pa.string(),
            "types_first_relation_type": pa.string(),
            "types_first_arrow_type": pa.string(),
            "materialized_first_values": [None, None],
            "types_first_values": [None, None],
        }

    def test_drop_removes_table(self, sample_relation: SqliteRelation) -> None:
        """drop() should drop the underlying temp table so it can no longer be queried."""
        table_name = sample_relation.table_name
        sample_relation.drop()
        with pytest.raises(sqlite3.OperationalError):
            sample_relation._connection.execute(f'SELECT * FROM "{table_name}"').fetchall()  # nosec

    def test_empty_table_preserves_column_types(self, connection: sqlite3.Connection) -> None:
        """Empty table converted to Arrow must preserve the original column types, not default to string."""
        arrow = pa.Table.from_pydict(
            {
                "id": pa.array([], type=pa.int64()),
                "score": pa.array([], type=pa.float64()),
                "name": pa.array([], type=pa.string()),
            }
        )
        rel = SqliteRelation.from_arrow(connection, arrow)
        result = rel.to_arrow_table()
        assert result.num_rows == 0
        assert pa.types.is_integer(result.schema.field("id").type), (
            f"Expected int type for 'id', got {result.schema.field('id').type}"
        )
        assert pa.types.is_floating(result.schema.field("score").type), (
            f"Expected float type for 'score', got {result.schema.field('score').type}"
        )
        assert pa.types.is_string(result.schema.field("name").type) or pa.types.is_large_string(
            result.schema.field("name").type
        ), f"Expected string type for 'name', got {result.schema.field('name').type}"

    def test_outer_join_shared_key_uses_wider_right_dtype(self, connection: sqlite3.Connection) -> None:
        right_only_idx = 2**40
        left = SqliteRelation.from_arrow(connection, pa.table({"idx": pa.array([1], type=pa.int32())}))
        right = SqliteRelation.from_arrow(connection, pa.table({"idx": pa.array([right_only_idx], type=pa.int64())}))

        result = left.join(right, "idx", how="outer")
        arrow = result.to_arrow_table()
        types_by_name = dict(zip(result.columns, result.types, strict=True))

        assert {
            "relation_idx_type": types_by_name["idx"],
            "arrow_idx_type": arrow.schema.field("idx").type,
            "idx_values": sorted(arrow.column("idx").to_pylist()),
        } == {
            "relation_idx_type": pa.int64(),
            "arrow_idx_type": pa.int64(),
            "idx_values": [1, right_only_idx],
        }

    def test_append_column_when_existing_column_named_mloda_rn_legacy(self, connection: sqlite3.Connection) -> None:
        """Helper picker must not collide with a pre-existing __mloda_rn__ column (the OLD hardcoded name)."""
        rel = SqliteRelation.from_dict(connection, {"__mloda_rn__": ["x", "y", "z"], "b": [4, 5, 6]})
        result = rel.append_column("c", [7, 8, 9])
        assert set(result.columns) == {"__mloda_rn__", "b", "c"}
        arrow = result.to_arrow_table()
        assert arrow.column("__mloda_rn__").to_pylist() == ["x", "y", "z"]
        assert arrow.column("b").to_pylist() == [4, 5, 6]
        assert arrow.column("c").to_pylist() == [7, 8, 9]

    def test_append_column_when_existing_column_named_mloda_rn_zero(self, connection: sqlite3.Connection) -> None:
        """Helper picker must skip __mloda_rn0__ if already present and use a free __mloda_rn{n}__ name."""
        rel = SqliteRelation.from_dict(connection, {"__mloda_rn0__": [1, 2, 3], "b": [4, 5, 6]})
        result = rel.append_column("c", [7, 8, 9])
        assert set(result.columns) == {"__mloda_rn0__", "b", "c"}
        arrow = result.to_arrow_table()
        assert arrow.column("__mloda_rn0__").to_pylist() == [1, 2, 3]
        assert arrow.column("b").to_pylist() == [4, 5, 6]
        assert arrow.column("c").to_pylist() == [7, 8, 9]

    def test_join_with_sql_injection_alias(self, connection: sqlite3.Connection) -> None:
        """A crafted alias must not be interpreted as SQL."""
        left = SqliteRelation.from_dict(connection, {"idx": [1, 2], "val": ["a", "b"]})
        right = SqliteRelation.from_dict(connection, {"idx": [1, 2], "score": [10, 20]})

        malicious_alias = 'a" JOIN sqlite_master --'
        left_aliased = left.set_alias(malicious_alias)
        right_aliased = right.set_alias("right_rel")

        result = left_aliased.join(right_aliased, f"{malicious_alias}.idx = right_rel.idx", how="inner")
        assert len(result) == 2
        assert "val" in result.columns
        assert "score" in result.columns

    # --- Pseudo-columns and exact-case name lookup ---

    @pytest.mark.parametrize("pseudo", ["rowid", "ROWID", "oid", "OID", "_rowid_", "_RowId_"])
    @pytest.mark.parametrize("as_order_by", [False, True], ids=["str", "orderby"])
    def test_with_row_number_accepts_pseudo_column_order_by(
        self, connection: sqlite3.Connection, pseudo: str, as_order_by: bool
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"v": ["a", "b", "c"]})
        item: Any = OrderBy(pseudo) if as_order_by else pseudo
        result = rel.with_row_number("rn", order_by=[item])
        arrow = result.to_arrow_table()
        assert "rn" in result.columns
        assert arrow.column("v").to_pylist() == ["a", "b", "c"]
        assert arrow.column("rn").to_pylist() == [1, 2, 3]

    @pytest.mark.parametrize("pseudo", ["rowid", "OID", "_ROWID_"])
    def test_with_row_number_accepts_pseudo_column_partition_by(
        self, connection: sqlite3.Connection, pseudo: str
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"v": ["a", "b", "c"]})
        result = rel.with_row_number("rn", partition_by=[pseudo])
        assert "rn" in result.columns
        assert result.to_arrow_table().column("rn").to_pylist() == [1, 1, 1]

    @pytest.mark.parametrize("pseudo", ["rowid", "ROWID", "oid", "_rowid_"])
    def test_window_accepts_pseudo_column(self, connection: sqlite3.Connection, pseudo: str) -> None:
        rel = SqliteRelation.from_dict(connection, {"v": ["a", "b", "c"]})
        result = rel.window("ROW_NUMBER()", "rn", order_by=[OrderBy(pseudo)])
        assert "rn" in result.columns
        assert result.to_arrow_table().column("rn").to_pylist() == [1, 2, 3]

    @pytest.mark.parametrize("method", ["window", "with_row_number"])
    @pytest.mark.parametrize(
        "alias, partition_by, order_by",
        [
            ("rowid", ("rowid",), ()),
            ("ROWID", (), (OrderBy("rowid"),)),
            ("oid", ("OID",), ()),
        ],
    )
    def test_alias_folding_to_referenced_pseudo_column_raises(
        self,
        connection: sqlite3.Connection,
        method: str,
        alias: str,
        partition_by: tuple[str, ...],
        order_by: tuple[OrderBy, ...],
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"v": [1, 2, 3]})
        with pytest.raises(ValueError, match=alias):
            if method == "window":
                rel.window("SUM(v)", alias, partition_by=partition_by, order_by=order_by)
            else:
                rel.with_row_number(alias, partition_by=partition_by, order_by=order_by)

    @pytest.mark.parametrize("bad", ["missing", "V"])
    def test_order_missing_or_case_mismatched_name_raises(self, connection: sqlite3.Connection, bad: str) -> None:
        rel = SqliteRelation.from_dict(connection, {"v": [1, 2]})
        with pytest.raises(ValueError, match=bad):
            rel.order(bad)


class TestSqliteRelationTableNameQuoting:
    def test_table_name_with_embedded_quote(self, connection: sqlite3.Connection) -> None:
        """A table name with an embedded double-quote must still be handled correctly."""
        tricky_name = 'table"name'
        conn = connection
        conn.execute(f"CREATE TEMP TABLE {quote_ident(tricky_name)} (x INTEGER)")
        conn.execute(f"INSERT INTO {quote_ident(tricky_name)} VALUES (42)")  # nosec
        rel = SqliteRelation(conn, tricky_name)
        cols = rel.columns
        assert cols == ["x"]
        assert len(rel) == 1

    def test_quote_ident_prevents_sql_injection(self, connection: sqlite3.Connection) -> None:
        """quote_ident neutralizes a SQL injection payload used as a table name."""
        conn = connection
        injection_name = 'x"; DROP TABLE secret; --'

        conn.execute("CREATE TABLE secret (val TEXT)")
        conn.execute("INSERT INTO secret VALUES ('safe')")

        conn.execute(f"CREATE TABLE {quote_ident(injection_name)} (id INTEGER)")
        conn.execute(f"INSERT INTO {quote_ident(injection_name)} VALUES (1)")  # nosec
        rows = conn.execute("SELECT val FROM secret").fetchall()
        assert rows == [("safe",)]

        result = conn.execute(f"SELECT id FROM {quote_ident(injection_name)}").fetchall()  # nosec
        assert result == [(1,)]


class TestTypeHints:
    """SqliteRelation.type_hints exposes propagated per-column type hints without scanning rows."""

    def test_from_arrow_exposes_hints_aligned_with_columns(self, connection: sqlite3.Connection) -> None:
        relation = SqliteRelation.from_arrow(connection, pa.table({"b": ["x"], "a": [1]}))
        assert relation.type_hints == [pa.string(), pa.int64()]

    def test_unresolved_raw_sql_column_reports_none_without_scanning(self, connection: sqlite3.Connection) -> None:
        relation = SqliteRelation.from_arrow(connection, pa.table({"b": ["x"], "a": [1]}))
        derived = relation.select(_raw_sql="*, a * 2 AS c")

        statements: list[str] = []
        connection.set_trace_callback(statements.append)

        assert derived.type_hints == [pa.string(), pa.int64(), None]
        assert derived.select("a", "c").type_hints == [pa.int64(), None]
        assert not [s for s in statements if s.startswith("SELECT *") and "LIMIT 0" not in s]

    def test_non_star_raw_projection_reports_none_for_computed_column(self, connection: sqlite3.Connection) -> None:
        relation = SqliteRelation.from_arrow(connection, pa.table({"a": [1]}))
        assert relation.select(_raw_sql="a * 2 AS c").type_hints == [None]


class TestInferSqliteType:
    def test_int_before_float_returns_real(self) -> None:
        """When a float follows an int in the list, widest type (REAL) should win."""
        result = _infer_sqlite_type_from_values([1, 1.5, 2])
        assert result == "REAL", f"Expected REAL but got {result}"

    @pytest.mark.parametrize("gap", [None, pd.NaT, np.datetime64("NaT")], ids=["none", "pd_nat", "np_nat"])
    def test_gap_then_float_returns_real(self, gap: Any) -> None:
        """Missing values are skipped; a float after the gap must win."""
        result = _infer_sqlite_type_from_values([gap, 1, 2.5])
        assert result == "REAL", f"Expected REAL but got {result}"

    def test_all_ints_returns_integer(self) -> None:
        result = _infer_sqlite_type_from_values([1, 2, 3])
        assert result == "INTEGER"

    def test_string_after_int_returns_text(self) -> None:
        result = _infer_sqlite_type_from_values([1, "hello"])
        assert result == "TEXT"

    @pytest.mark.parametrize(
        "values",
        [[None, None], [pd.NaT, None], [np.datetime64("NaT"), np.datetime64("NaT")]],
        ids=["none", "pd_nat_none", "np_nat"],
    )
    def test_all_gaps_returns_text(self, values: list[Any]) -> None:
        result = _infer_sqlite_type_from_values(values)
        assert result == "TEXT"

    def test_string_before_float_returns_text(self) -> None:
        """TEXT dominates: a string before a float must not be overridden by the float."""
        result = _infer_sqlite_type_from_values(["hello", 1.5])
        assert result == "TEXT", f"Expected TEXT but got {result}"


class TestInferArrowType:
    @pytest.mark.parametrize(
        "values, expected",
        [
            ([None, None], pa.string()),
            ([pd.NaT, None], pa.timestamp("us")),
            ([np.datetime64("NaT"), np.datetime64("NaT")], pa.timestamp("us")),
            ([np.timedelta64("NaT"), None], pa.string()),
        ],
    )
    def test_all_gaps_infer_timestamp_only_for_datetime_like_gap(
        self, values: list[Any], expected: pa.DataType
    ) -> None:
        assert _infer_arrow_type_from_values(values) == expected


# Shared precedence coverage for both the arrow-type test and the sqlite_affinity_class test below:
# declared_type -> (expected sqlite_affinity_class label, expected _sqlite_affinity_to_arrow_type result).
_AFFINITY_CASES = [
    ("INTEGER", "INTEGER", pa.int64()),
    ("INT", "INTEGER", pa.int64()),
    # Ordering tie: INT is checked before CHAR, so a type containing both resolves to INTEGER.
    ("INT CHAR", "INTEGER", pa.int64()),
    ("TEXT BLOB", "TEXT", pa.string()),
    ("BLOB SUB_TYPE TEXT", "TEXT", pa.string()),
    ("CHAR DOUBLE", "TEXT", pa.string()),
    ("CLOB", "TEXT", pa.string()),
    ("VARCHAR(255)", "TEXT", pa.string()),
    ("BLOB", "BLOB", pa.large_binary()),
    # Ordering tie: BLOB is checked before REAL/FLOA/DOUB, so a type containing both resolves to BLOB.
    ("DOUBLE BLOB", "BLOB", pa.large_binary()),
    ("REAL", "REAL", pa.float64()),
    ("FLOAT", "REAL", pa.float64()),
    ("DOUBLE", "REAL", pa.float64()),
    ("NUMERIC", "NUMERIC", pa.string()),
    ("DECIMAL(10,5)", "NUMERIC", pa.string()),
    # Empty/undeclared type stays at the string fallback here, unlike SQLite's real BLOB-affinity rule.
    ("", "NUMERIC", pa.string()),
]


class TestSqliteAffinityToArrowType:
    @pytest.mark.parametrize("declared_type,expected_label,expected_arrow_type", _AFFINITY_CASES)
    def test_affinity_check_order_matches_sqlite(
        self, declared_type: str, expected_label: str, expected_arrow_type: pa.DataType
    ) -> None:
        result = _sqlite_affinity_to_arrow_type(declared_type)
        assert result == expected_arrow_type, f"Expected {expected_arrow_type} but got {result}"

    @pytest.mark.parametrize("declared_type,expected_label,expected_arrow_type", _AFFINITY_CASES)
    def test_sqlite_affinity_class_matches_precedence(
        self, declared_type: str, expected_label: str, expected_arrow_type: pa.DataType
    ) -> None:
        result = sqlite_affinity_class(declared_type)
        assert result == expected_label, f"Expected {expected_label} but got {result}"


_LABEL_TO_DATATYPE: dict[str, DataType | None] = {
    "INTEGER": DataType.INT64,
    "TEXT": DataType.STRING,
    "BLOB": DataType.BINARY,
    "REAL": DataType.DOUBLE,
    "NUMERIC": None,
}


class TestAffinityClassMatchesRelationAndReaderCallSites:
    """Both call sites must agree with sqlite_affinity_class's label for the same declared type,
    parametrized over the shared _AFFINITY_CASES list rather than a second hardcoded one."""

    @pytest.mark.parametrize("declared_type,expected_label,expected_arrow_type", _AFFINITY_CASES)
    def test_call_sites_agree(self, declared_type: str, expected_label: str, expected_arrow_type: pa.DataType) -> None:
        assert sqlite_affinity_class(declared_type) == expected_label
        assert _sqlite_affinity_to_arrow_type(declared_type) == expected_arrow_type
        assert SqliteFG._affinity_to_datatype(declared_type) == _LABEL_TO_DATATYPE[expected_label]


class TestSqliteDatetimeAdapter:
    def test_inserting_datetime_does_not_emit_default_adapter_warning(self, connection: sqlite3.Connection) -> None:
        """Inserting datetime/date values must not trigger Python 3.12's default-adapter DeprecationWarning."""
        data: dict[str, list[Any]] = {
            "ts": [datetime.datetime(2024, 1, 1, 12, 0), datetime.datetime(2024, 1, 2, 12, 0)],
            "d": [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            SqliteRelation.from_dict(connection, data)

    def test_inserting_datetime_via_from_arrow_does_not_emit_default_adapter_warning(
        self, connection: sqlite3.Connection
    ) -> None:
        """from_arrow's executemany path must also be free of the default-adapter DeprecationWarning."""
        arrow_table = pa.table(
            {
                "ts": pa.array(
                    [datetime.datetime(2024, 1, 1, 12, 0), datetime.datetime(2024, 1, 2, 12, 0)],
                    type=pa.timestamp("us"),
                ),
                "d": pa.array([datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)], type=pa.date32()),
                "ts_ns": pa.array([datetime.datetime(2024, 1, 1, 12, 0), None], type=pa.timestamp("ns")),
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            rel = SqliteRelation.from_arrow(connection, arrow_table)
        assert rel.to_arrow_table().column("ts_ns").to_pylist() == [datetime.datetime(2024, 1, 1, 12, 0), None]

    def test_direct_executemany_with_datetime_does_not_emit_default_adapter_warning(self) -> None:
        """Module-global adapter registration must cover any sqlite3 connection, not only SqliteRelation."""
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t (ts TEXT)")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            conn.executemany(
                "INSERT INTO t VALUES (?)",
                [(datetime.datetime(2024, 1, 1, 12, 0),), (datetime.datetime(2024, 1, 2, 12, 0),)],
            )
        conn.close()

    @pytest.mark.parametrize("tz", [None, "UTC"])
    def test_ns_column_with_microsecond_digits_stores_same_text_as_us_column(
        self, connection: sqlite3.Connection, tz: str | None
    ) -> None:
        zone = datetime.UTC if tz else None
        values = [datetime.datetime(2024, 1, 1, 12, 0, 0, 123456, tzinfo=zone), None]
        table = pa.table(
            {"us": pa.array(values, pa.timestamp("us", tz)), "ns": pa.array(values, pa.timestamp("ns", tz))}
        )
        rel = SqliteRelation.from_arrow(connection, table)
        rows = connection.execute(f"SELECT us, ns FROM {quote_ident(rel._table_name)}").fetchall()  # nosec
        text = "2024-01-01T12:00:00.123456" + ("+00:00" if tz else "")
        assert rows == [(text, text), (None, None)]
        assert rel.to_arrow_table().column("ns").to_pylist() == values

    @pytest.mark.parametrize(
        "builder,tz",
        [
            ("from_arrow", None),
            ("from_arrow", "UTC"),
            ("from_arrow_run_end", None),
            ("from_arrow_dictionary", None),
            ("from_dict", None),
            ("from_dict_datetime64", None),
            ("from_dict_series", None),
        ],
        ids=["arrow", "arrow_tz", "arrow_run_end", "arrow_dictionary", "dict", "dict_datetime64", "dict_series"],
    )
    def test_sub_microsecond_timestamp_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection, builder: str, tz: str | None
    ) -> None:
        if builder.startswith("from_arrow"):
            zone = datetime.UTC if tz else None
            values = [datetime.datetime(2024, 1, 1, tzinfo=zone), None, datetime.datetime(2024, 1, 2, tzinfo=zone)]
            arrow = pa.array(values, pa.timestamp("ns", tz))
            arrow = pa.array([arrow[0].value, None, arrow[2].value + 1], pa.int64()).cast(pa.timestamp("ns", tz))
            if builder == "from_arrow_run_end":
                arrow = pc.run_end_encode(arrow)
            if builder == "from_arrow_dictionary":
                arrow = arrow.dictionary_encode()
        cells: list[Any] = [pd.Timestamp("2024-01-01"), None, pd.Timestamp("2024-01-02 00:00:00.000000001")]
        if builder == "from_dict_datetime64":
            cells = [np.datetime64("2024-01-01"), None, np.datetime64("2024-01-02T00:00:00.000000001")]
        column: Any = pd.Series(cells, dtype="datetime64[ns]") if builder == "from_dict_series" else cells
        with pytest.raises(ValueError) as error:
            if builder.startswith("from_arrow"):
                SqliteRelation.from_arrow(connection, pa.table({"ts": arrow}))
            else:
                SqliteRelation.from_dict(connection, {"ts": column})
        assert "ts" in str(error.value)
        assert "sub-microsecond" in str(error.value)
        assert connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall() == []

    @pytest.mark.parametrize("gap", [np.nan, pd.NA], ids=["nan", "pd_na"])
    @pytest.mark.parametrize("order", ["gap_last", "gap_first"])
    def test_from_dict_date_column_with_gap_stores_date32_null(
        self, connection: sqlite3.Connection, gap: Any, order: str
    ) -> None:
        day = datetime.date(2024, 1, 1)
        cells = [day, gap] if order == "gap_last" else [gap, day]
        rel = SqliteRelation.from_dict(connection, {"d": cells})
        assert rel.types == [pa.date32()]
        assert rel.to_arrow_table().column("d").to_pylist() == ([day, None] if order == "gap_last" else [None, day])

    def test_from_dict_numpy_datetime64_cells_store_as_timestamps(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(
            connection,
            {
                "ts": [np.datetime64("2024-01-01T12:00:00"), np.datetime64("NaT"), np.datetime64("2024-01-02")],
                "mixed": [
                    np.datetime64("2024-01-01T00:00:00.000001000", "ns"),
                    pd.NaT,
                    datetime.datetime(2024, 1, 3),
                ],
            },
        )
        assert rel.types == [pa.timestamp("us"), pa.timestamp("us")]
        assert rel.to_arrow_table().column("mixed").to_pylist() == [
            datetime.datetime(2024, 1, 1, 0, 0, 0, 1),
            None,
            datetime.datetime(2024, 1, 3),
        ]
        rows = connection.execute(f"SELECT ts, typeof(ts) FROM {quote_ident(rel._table_name)}").fetchall()  # nosec
        assert rows == [("2024-01-01T12:00:00", "text"), (None, "null"), ("2024-01-02T00:00:00", "text")]
        assert rel.to_arrow_table().column("ts").to_pylist() == [
            datetime.datetime(2024, 1, 1, 12, 0),
            None,
            datetime.datetime(2024, 1, 2),
        ]
        appended = rel.append_column(
            "ts2", [np.datetime64("2024-01-03"), np.datetime64("2024-01-04"), np.datetime64("2024-01-05")]
        )
        assert appended.to_arrow_table().column("ts2").to_pylist() == [
            datetime.datetime(2024, 1, 3),
            datetime.datetime(2024, 1, 4),
            datetime.datetime(2024, 1, 5),
        ]

    def test_from_dict_timedelta64_gaps_bind_as_null_and_append_column_rejects_durations(
        self, connection: sqlite3.Connection
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"d": [np.timedelta64("NaT"), None]})
        assert rel.types == [pa.string()]
        assert rel.to_arrow_table().column("d").to_pylist() == [None, None]
        with pytest.raises(TimeValueError) as error:
            rel.append_column("e", [np.timedelta64(1, "D"), np.timedelta64(2, "h")])
        assert "'e'" in str(error.value)
        assert "durations" in str(error.value)

    @pytest.mark.parametrize(
        ("arrow_type", "value", "fragment"),
        [
            (pa.duration("us"), datetime.timedelta(seconds=1), "durations"),
            (pa.time32("ms"), datetime.time(1, 2, 3), ""),
            (pa.time64("ns"), datetime.time(1, 2, 3), ""),
        ],
        ids=["duration", "time32", "time64"],
    )
    def test_from_arrow_duration_or_time_of_day_column_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection, arrow_type: pa.DataType, value: object, fragment: str
    ) -> None:
        table = pa.table({"c": pa.array([value, None], arrow_type)})
        with pytest.raises(TimeValueError) as error:
            SqliteRelation.from_arrow(connection, table)
        assert "'c'" in str(error.value)
        assert fragment in str(error.value)
        assert connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall() == []

        rel = SqliteRelation.from_arrow(connection, pa.table({"c": pa.array([None, None], arrow_type)}))
        assert rel.to_arrow_table().column("c").to_pylist() == [None, None]

    @pytest.mark.parametrize(
        ("column", "fragment"),
        [
            (
                pa.DictionaryArray.from_arrays(
                    pa.array([0], pa.int32()), pa.array([datetime.timedelta(seconds=1)], pa.duration("us"))
                ),
                "durations",
            ),
            (
                pa.RunEndEncodedArray.from_arrays([2], pa.array([datetime.timedelta(seconds=1)], pa.duration("us"))),
                "durations",
            ),
            (
                pa.DictionaryArray.from_arrays(
                    pa.array([0], pa.int32()), pa.array([datetime.time(1, 2, 3)], pa.time64("ns"))
                ),
                "times of day",
            ),
        ],
        ids=["dictionary_of_duration", "run_end_duration", "dictionary_of_time64"],
    )
    def test_from_arrow_wrapped_duration_or_time_column_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection, column: pa.Array, fragment: str
    ) -> None:
        with pytest.raises(TimeValueError) as error:
            SqliteRelation.from_arrow(connection, pa.table({"c": column}))
        assert "'c'" in str(error.value)
        assert fragment in str(error.value)
        assert connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall() == []

    @pytest.mark.parametrize(
        ("cells", "fragment"),
        [
            (
                [np.datetime64("2024-01-01T12:00:00"), datetime.datetime(2024, 1, 1, 12, tzinfo=datetime.UTC)],
                "mixes naive and aware",
            ),
            (
                [datetime.datetime(2024, 1, 1, 12, tzinfo=datetime.UTC), np.datetime64("2024-01-01T12:00:00")],
                "mixes naive and aware",
            ),
            ([np.datetime64("10000-01-01T00:00:00", "us")], "outside the supported datetime range"),
            ([np.datetime64(300000, "Y")], "outside the supported datetime range"),
            ([np.timedelta64(1, "D"), np.timedelta64(2, "h")], "durations"),
            ([np.timedelta64("NaT"), None, np.timedelta64(1, "D")], "durations"),
            ([datetime.timedelta(seconds=1, microseconds=5), None], "durations"),
            ([pd.Timedelta(hours=2), pd.NaT], "durations"),
            ([datetime.time(1, 2, 3), None], ""),
            ([None, datetime.time(1, 2, 3, 5)], ""),
            ([datetime.datetime(2024, 1, 1), 3], "cannot be mixed"),
            ([datetime.datetime(2024, 1, 1), datetime.timedelta(days=1)], "durations"),
            ([datetime.datetime(2024, 1, 1), datetime.time(1, 2, 3)], "times of day"),
        ],
        ids=[
            "datetime64_then_aware",
            "aware_then_datetime64",
            "out_of_range",
            "coarse_out_of_range",
            "timedelta64",
            "timedelta64_after_gaps",
            "datetime_timedelta",
            "pd_timedelta",
            "time_of_day",
            "time_of_day_after_gap",
            "datetime_then_int",
            "datetime_then_duration",
            "datetime_then_time_of_day",
        ],
    )
    def test_from_dict_invalid_temporal_cells_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection, cells: list[Any], fragment: str
    ) -> None:
        with pytest.raises(TimeValueError) as error:
            SqliteRelation.from_dict(connection, {"ts": cells})
        assert "'ts'" in str(error.value)
        assert fragment in str(error.value)
        assert connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall() == []

    @pytest.mark.parametrize(
        ("condition", "params", "position"),
        [
            ('"x" > ?', (np.timedelta64(0, "s"),), 0),
            ('"x" > ?', (np.timedelta64("NaT"),), 0),
            ('"x" > ?', (datetime.timedelta(0),), 0),
            ('"x" > ?', (pd.Timedelta(0),), 0),
            ('"x" > ? AND "x" < ?', (1, np.timedelta64(1, "D")), 1),
        ],
        ids=[
            "timedelta64",
            "timedelta64_nat",
            "datetime_timedelta",
            "pd_timedelta",
            "duration_after_valid_param",
        ],
    )
    def test_filter_duration_param_raises_and_leaves_no_table(
        self, connection: sqlite3.Connection, condition: str, params: tuple[Any, ...], position: int
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"x": [1, 2, 3]})
        query = "SELECT name FROM sqlite_temp_master WHERE type = 'table'"
        before = connection.execute(query).fetchall()
        with pytest.raises(TimeValueError) as error:
            rel.filter(condition, params)
        assert "duration" in str(error.value)
        assert f"Filter parameter {position}" in str(error.value)
        assert connection.execute(query).fetchall() == before

    @pytest.mark.parametrize(
        ("param", "fragment"),
        [
            (np.datetime64("2024-01-01T00:00:00.000000001"), "sub-microsecond"),
            (np.datetime64("10000-01-01T00:00:00", "us"), "outside the supported datetime range"),
            (np.datetime64(300000, "Y"), "outside the supported datetime range"),
            (pd.Timestamp("2024-01-01 00:00:00.000000001"), "sub-microsecond"),
            (2**63, "signed 64-bit"),
            (-(2**63) - 1, "signed 64-bit"),
            (np.uint64(2**63), "signed 64-bit"),
        ],
        ids=[
            "sub_microsecond",
            "out_of_range",
            "coarse_out_of_range",
            "pd_timestamp_sub_microsecond",
            "int_above_int64",
            "int_below_int64",
            "numpy_uint64_above_int64",
        ],
    )
    def test_filter_invalid_param_raises_naming_param_and_leaves_no_table(
        self, connection: sqlite3.Connection, param: Any, fragment: str
    ) -> None:
        rel = SqliteRelation.from_dict(connection, {"id": [1, 2], "ts": [datetime.datetime(2024, 1, 1), None]})
        tables_before = connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall()
        with pytest.raises(ValueError) as error:
            rel.filter('"id" = ? AND "ts" < ?', (1, param))
        assert "Filter parameter 1" in str(error.value)
        assert fragment in str(error.value)
        assert (
            connection.execute("SELECT name FROM sqlite_temp_master WHERE type = 'table'").fetchall() == tables_before
        )

    def test_all_null_ns_column_builds_without_raising(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"ts": pa.array([None, None], pa.timestamp("ns"))}))
        assert rel.to_arrow_table().column("ts").to_pylist() == [None, None]


_TEMP_TABLES_SQL = "SELECT name FROM sqlite_temp_master WHERE type = 'table'"


_DICT_DECIMAL_ARRAY = pa.DictionaryArray.from_arrays(
    pa.array([0, 1], pa.int32()),
    pa.array([Decimal("1.5"), Decimal("2.5")], pa.decimal128(5, 2)),
)
_ALL_NULL_REE_DECIMAL = pa.RunEndEncodedArray.from_arrays([2], pa.array([None], pa.decimal128(5, 2)))


class TestSqliteUnstorableColumns:
    @pytest.mark.parametrize(
        "nested",
        [
            pa.array([[1], [2]], pa.list_(pa.int64())),
            pa.array([[1], [2]], pa.large_list(pa.int64())),
            pa.array([[1], [2]], pa.list_(pa.int64(), 1)),
            pa.array([{"a": 1}, {"a": 2}], pa.struct([("a", pa.int64())])),
            pa.array([[("k", 1)], [("k", 2)]], pa.map_(pa.string(), pa.int64())),
            pa.DictionaryArray.from_arrays(pa.array([0, 1], pa.int32()), pa.array([[1], [2]])),
            pa.array([None, [1]], pa.list_(pa.int64())),
            pa.UnionArray.from_dense(
                pa.array([0, 1], pa.int8()), pa.array([0, 0], pa.int32()), [pa.array([1]), pa.array(["a"])]
            ),
            pa.ExtensionArray.from_storage(
                pa.fixed_shape_tensor(pa.int64(), [1]), pa.array([[1], [2]], pa.list_(pa.int64(), 1))
            ),
            pa.array([[1], [2]], pa.list_(pa.timestamp("ns"))),
            pa.array([Decimal("1.5"), Decimal("2.5")], pa.decimal256(40, 2)),
            pa.DictionaryArray.from_arrays(
                pa.array([0, 1], pa.int32()), pa.array([Decimal("1.5"), Decimal("2.5")], pa.decimal128(10, 2))
            ),
            pa.array([None, Decimal("1.5")], pa.decimal128(10, 2)),
            pa.RunEndEncodedArray.from_arrays([2], pa.array([Decimal("1.5")], pa.decimal128(5, 2))),
            pa.RunEndEncodedArray.from_arrays([2], pa.array([[1]], pa.list_(pa.int64()))),
            pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([None, Decimal("1.5")], pa.decimal128(5, 2))),
            pa.chunked_array(
                [
                    pa.RunEndEncodedArray.from_arrays([1], pa.array([None], pa.decimal128(5, 2))),
                    pa.RunEndEncodedArray.from_arrays([1], pa.array([Decimal("1.5")], pa.decimal128(5, 2))),
                ]
            ),
            pa.RunEndEncodedArray.from_arrays([1, 3], pa.array([None, Decimal("1.5")], pa.decimal128(5, 2))).slice(
                1, 2
            ),
            pa.ExtensionArray.from_storage(pa.opaque(_DICT_DECIMAL_ARRAY.type, "t", "v"), _DICT_DECIMAL_ARRAY),
            pa.RunEndEncodedArray.from_arrays(
                [2],
                pa.DictionaryArray.from_arrays(
                    pa.array([0], pa.int32()), pa.array([Decimal("1.5")], pa.decimal128(5, 2))
                ),
            ),
            pa.DictionaryArray.from_arrays(
                pa.array([0, 1], pa.int32()), pa.array([None, Decimal("1.5")], pa.decimal128(5, 2))
            ),
            pa.array([1, 2**63], pa.uint64()),
            pa.DictionaryArray.from_arrays(pa.array([0, 1], pa.int32()), pa.array([1, 2**63], pa.uint64())),
            pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([1, 2**63], pa.uint64())),
            pa.chunked_array([pa.array([1], pa.uint64()), pa.array([2**63], pa.uint64())]),
        ],
        ids=[
            "list",
            "large_list",
            "fixed_size_list",
            "struct",
            "map",
            "dictionary_of_list",
            "null_first_then_list",
            "union",
            "extension_tensor",
            "list_of_sub_microsecond_timestamps",
            "decimal256",
            "dictionary_of_decimal",
            "null_first_then_decimal",
            "run_end_decimal",
            "run_end_list",
            "run_end_null_then_decimal",
            "chunked_run_end_null_then_decimal",
            "run_end_sliced_to_decimal_run",
            "extension_of_dictionary_of_decimal",
            "run_end_of_dictionary_of_decimal",
            "dictionary_of_null_and_decimal",
            "uint64_above_int64",
            "dictionary_of_uint64_above_int64",
            "run_end_uint64_above_int64",
            "chunked_uint64_above_int64",
        ],
    )
    def test_from_arrow_unstorable_column_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection, nested: pa.Array
    ) -> None:
        with pytest.raises(UnstorableColumnError) as error:
            SqliteRelation.from_arrow(connection, pa.table({"ok": [1, 2], "c": nested}))
        assert "'c'" in str(error.value)
        assert "'ok'" not in str(error.value)
        assert connection.execute(_TEMP_TABLES_SQL).fetchall() == []

    @pytest.mark.parametrize(
        "column",
        [
            pa.array([None, None], pa.list_(pa.int64())),
            pa.array([], pa.list_(pa.int64())),
            pa.array(["a", "b"]).dictionary_encode(),
            pa.array([None, None], pa.decimal128(10, 2)),
            pa.array([], pa.decimal128(10, 2)),
            pa.RunEndEncodedArray.from_arrays([2], pa.array([None], pa.decimal128(10, 2))),
            pa.RunEndEncodedArray.from_arrays([2], pa.array([None], pa.duration("us"))),
            pa.chunked_array(
                [
                    pa.RunEndEncodedArray.from_arrays([1], pa.array([None], pa.decimal128(5, 2))),
                    pa.RunEndEncodedArray.from_arrays([1], pa.array([None], pa.decimal128(5, 2))),
                ]
            ),
            pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([None, Decimal("1.5")], pa.decimal128(5, 2))).slice(
                0, 1
            ),
            pa.ExtensionArray.from_storage(pa.opaque(_ALL_NULL_REE_DECIMAL.type, "t", "v"), _ALL_NULL_REE_DECIMAL),
            pa.DictionaryArray.from_arrays(pa.array([0, 0], pa.int32()), pa.array([None], pa.decimal128(5, 2))),
            pa.array([2**63 - 1, None], pa.uint64()),
            pa.array([None, None], pa.uint64()),
            pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([5, 2**63], pa.uint64())).slice(0, 1),
            pa.DictionaryArray.from_arrays(pa.array([0, 0], pa.int32()), pa.array([1, 2**63], pa.uint64())),
        ],
        ids=[
            "all_null_list",
            "zero_row_list",
            "dictionary_of_string",
            "all_null_decimal",
            "zero_row_decimal",
            "run_end_all_null_decimal",
            "run_end_all_null_duration",
            "chunked_run_end_all_null_decimal",
            "run_end_sliced_to_null_run",
            "extension_of_run_end_all_null_decimal",
            "dictionary_pointing_at_null_decimal",
            "uint64_at_int64_max",
            "all_null_uint64",
            "run_end_sliced_to_in_range_uint64",
            "dictionary_with_unused_uint64_above_int64",
        ],
    )
    def test_from_arrow_storable_column_still_builds(self, connection: sqlite3.Connection, column: pa.Array) -> None:
        rel = SqliteRelation.from_arrow(connection, pa.table({"c": column}))
        assert rel.to_arrow_table().column("c").to_pylist() == column.to_pylist()

    @pytest.mark.parametrize(
        "column,expected",
        [
            (pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([1, None], pa.int64())), pa.int64()),
            (pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([True, None], pa.bool_())), pa.bool_()),
            (pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([1.5, None], pa.float64())), pa.float64()),
            (
                pa.RunEndEncodedArray.from_arrays(
                    [1, 2], pa.array([datetime.datetime(2024, 1, 1), None], pa.timestamp("us"))
                ),
                pa.timestamp("us"),
            ),
            (
                pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([datetime.date(2024, 1, 1), None], pa.date32())),
                pa.date32(),
            ),
            (pa.RunEndEncodedArray.from_arrays([1, 2], pa.array(["a", None], pa.string())), pa.string()),
            (pa.array([1, None], pa.int64()).dictionary_encode(), pa.int64()),
            (pa.array([True, None], pa.bool_()).dictionary_encode(), pa.bool_()),
            (pa.array([1.5, None], pa.float64()).dictionary_encode(), pa.float64()),
            (
                pa.array([datetime.datetime(2024, 1, 1), None], pa.timestamp("us")).dictionary_encode(),
                pa.timestamp("us"),
            ),
            (pa.array([datetime.date(2024, 1, 1), None], pa.date32()).dictionary_encode(), pa.date32()),
            (
                pa.RunEndEncodedArray.from_arrays(
                    [1, 2],
                    pa.array(
                        [datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC), None],
                        pa.timestamp("us", tz="UTC"),
                    ),
                ),
                pa.timestamp("us", tz="UTC"),
            ),
            (
                pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([1, None], pa.int64()).dictionary_encode()),
                pa.int64(),
            ),
            (
                pa.ExtensionArray.from_storage(
                    pa.opaque(
                        pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([1, None], pa.int64())).type, "t", "v"
                    ),
                    pa.RunEndEncodedArray.from_arrays([1, 2], pa.array([1, None], pa.int64())),
                ),
                pa.int64(),
            ),
        ],
        ids=[
            "run_end_int64",
            "run_end_bool",
            "run_end_float64",
            "run_end_timestamp",
            "run_end_date32",
            "run_end_string",
            "dictionary_int64",
            "dictionary_bool",
            "dictionary_float64",
            "dictionary_timestamp",
            "dictionary_date32",
            "run_end_timestamp_utc",
            "run_end_of_dictionary_int64",
            "extension_of_run_end_int64",
        ],
    )
    def test_from_arrow_wrapped_column_round_trips(
        self, connection: sqlite3.Connection, column: pa.Array, expected: pa.DataType
    ) -> None:
        result = SqliteRelation.from_arrow(connection, pa.table({"c": column})).to_arrow_table().column("c")
        assert result.to_pylist() == column.to_pylist()
        assert result.type == expected

    @pytest.mark.parametrize(
        "cell",
        [
            [1],
            (1,),
            np.array([1]),
            {"a": 1},
            {1},
            [datetime.datetime(2024, 1, 1)],
            frozenset({1}),
            types.MappingProxyType({"a": 1}),
            Decimal("1.5"),
            2**63,
            2**64,
            -(2**63) - 1,
            np.uint64(2**63),
        ],
        ids=[
            "list",
            "tuple",
            "ndarray",
            "dict",
            "set",
            "list_of_datetimes",
            "frozenset",
            "mapping_proxy",
            "decimal",
            "int_above_int64",
            "int_above_uint64",
            "int_below_int64",
            "numpy_uint64_above_int64",
        ],
    )
    def test_from_dict_and_append_column_unstorable_cell_raises_naming_column_and_leaves_no_table(
        self, connection: sqlite3.Connection, cell: Any
    ) -> None:
        with pytest.raises(UnstorableColumnError) as error:
            SqliteRelation.from_dict(connection, {"ok": [1, 2], "c": [None, cell]})
        assert "'c'" in str(error.value)
        assert "'ok'" not in str(error.value)
        assert connection.execute(_TEMP_TABLES_SQL).fetchall() == []

        rel = SqliteRelation.from_dict(connection, {"ok": [1, 2]})
        tables_before = connection.execute(_TEMP_TABLES_SQL).fetchall()
        with pytest.raises(UnstorableColumnError) as error:
            rel.append_column("c", [None, cell])
        assert "'c'" in str(error.value)
        assert connection.execute(_TEMP_TABLES_SQL).fetchall() == tables_before

    def test_from_dict_int64_boundaries_round_trip_and_filter(self, connection: sqlite3.Connection) -> None:
        rel = SqliteRelation.from_dict(connection, {"c": [-(2**63), 2**63 - 1, np.uint64(2**63 - 1)]})
        assert rel.to_arrow_table().column("c").to_pylist() == [-(2**63), 2**63 - 1, 2**63 - 1]
        assert len(rel.filter('"c" = ?', (2**63 - 1,)).to_arrow_table()) == 2

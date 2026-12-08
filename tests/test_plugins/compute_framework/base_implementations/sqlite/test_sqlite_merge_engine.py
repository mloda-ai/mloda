import datetime
import sqlite3
from typing import Any

import pyarrow as pa
import pytest

from mloda._testing.compute_framework.merge_suite import MergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import SqliteAdapter
from mloda.provider import Cause
from mloda.user import JoinType
from mloda.user import Index
from mloda.user import Feature, FilterType, SingleFilter
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident
from mloda_plugins.compute_framework.base_implementations.sqlite import sqlite_instant
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_filter_engine import SqliteFilterEngine
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_merge_engine import SqliteMergeEngine
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation


@pytest.fixture
def index_obj() -> Index:
    return Index(("idx",))


@pytest.fixture
def left_data(connection: sqlite3.Connection) -> SqliteRelation:
    arrow = pa.Table.from_pydict({"idx": [1, 3], "col1": ["a", "b"]})
    return SqliteRelation.from_arrow(connection, arrow)


@pytest.fixture
def right_data(connection: sqlite3.Connection) -> SqliteRelation:
    arrow = pa.Table.from_pydict({"idx": [1, 2], "col2": ["x", "z"]})
    return SqliteRelation.from_arrow(connection, arrow)


class TestSqliteMergeEngine:
    def test_merge_inner(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        engine = SqliteMergeEngine(connection)
        result = engine.merge_inner(left_data, right_data, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 1
        assert result_df["idx"].tolist()[0] == 1

    def test_merge_left(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        engine = SqliteMergeEngine(connection)
        result = engine.merge_left(left_data, right_data, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 2
        result_df = result_df.sort_values("idx").reset_index(drop=True)
        assert result_df["idx"].tolist() == [1, 3]

    def test_merge_right(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        engine = SqliteMergeEngine(connection)
        result = engine.merge_right(left_data, right_data, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 2
        result_df = result_df.sort_values("idx").reset_index(drop=True)
        assert result_df["idx"].tolist() == [1, 2]

    def test_merge_append(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        engine = SqliteMergeEngine(connection)
        result = engine.merge_append(left_data, right_data, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 4
        assert "idx" in result_df.columns
        assert "col1" in result_df.columns
        assert "col2" in result_df.columns

    def test_merge_union(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        engine = SqliteMergeEngine(connection)
        result = engine.merge_union(left_data, right_data, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) <= 4
        assert "idx" in result_df.columns

    def test_merge_with_different_join_columns(self, connection: sqlite3.Connection) -> None:
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"left_id": [1, 2], "col1": ["a", "b"]}))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"right_id": [1, 3], "col2": ["x", "z"]}))

        left_index = Index(("left_id",))
        right_index = Index(("right_id",))

        engine = SqliteMergeEngine(connection)
        result = engine.merge_inner(left, right, left_index, right_index)
        result_df = result.df()
        assert len(result_df) == 1

    def test_merge_with_empty_datasets(self, connection: sqlite3.Connection, index_obj: Index) -> None:
        empty = SqliteRelation.from_arrow(
            connection,
            pa.Table.from_pydict({"idx": pa.array([], type=pa.int64()), "col": pa.array([], type=pa.string())}),
        )
        non_empty = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1], "col": ["a"]}))

        engine = SqliteMergeEngine(connection)

        result = engine.merge_inner(empty, non_empty, index_obj, index_obj)
        assert len(result.df()) == 0

        result = engine.merge_inner(non_empty, empty, index_obj, index_obj)
        assert len(result.df()) == 0

    def test_framework_connection_error(self) -> None:
        engine = SqliteMergeEngine()

        conn = sqlite3.connect(":memory:")
        data = SqliteRelation.from_dict(conn, {"idx": [1], "col": ["a"]})
        index_obj = Index(("idx",))

        with pytest.raises(ValueError, match="Framework connection not set"):
            engine.merge_inner(data, data, index_obj, index_obj)

    def test_merge_method_integration(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        engine = SqliteMergeEngine(connection)
        result = engine.merge(left_data, right_data, make_merge_link(JoinType.INNER, index_obj, index_obj))
        assert len(result.df()) == 1

    def test_get_column_names(self, connection: sqlite3.Connection) -> None:
        engine = SqliteMergeEngine(connection)
        data = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"a": [1], "b": ["x"], "c": [1.0]}))
        cols = engine.get_column_names(data)
        assert set(cols) == {"a", "b", "c"}

    def test_is_empty_data(self, connection: sqlite3.Connection) -> None:
        engine = SqliteMergeEngine(connection)

        empty = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"col": pa.array([], type=pa.int64())}))
        assert engine.is_empty_data(empty) is True

        non_empty = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"col": [1]}))
        assert engine.is_empty_data(non_empty) is False

    def test_merge_union_sequential_calls_dont_conflict(
        self, connection: sqlite3.Connection, left_data: SqliteRelation, right_data: SqliteRelation, index_obj: Index
    ) -> None:
        """Two sequential merge_union calls must not silently use stale data."""
        engine = SqliteMergeEngine(connection)
        _result1 = engine.merge_union(left_data, right_data, index_obj, index_obj)
        # Second merge with different data
        left2 = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [10, 20], "col1": ["x", "y"]}))
        right2 = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [30], "col2": ["z"]}))
        result2 = engine.merge_union(left2, right2, index_obj, index_obj)
        # result2 must contain idx=10,20,30 not the original idx=1,3,1,2
        idx_values2 = sorted(result2.df()["idx"].tolist())
        assert idx_values2 == [10, 20, 30], f"Expected [10, 20, 30] but got {idx_values2}"

    def test_left_join_with_empty_right_preserves_all_left_rows(
        self, connection: sqlite3.Connection, index_obj: Index
    ) -> None:
        """LEFT JOIN with empty right side should return ALL left rows (not empty)."""
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 2, 3], "val": ["a", "b", "c"]}))
        empty_right = SqliteRelation.from_arrow(
            connection,
            pa.Table.from_pydict({"idx": pa.array([], type=pa.int64()), "score": pa.array([], type=pa.float64())}),
        )
        engine = SqliteMergeEngine(connection)
        result = engine.merge_left(left, empty_right, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 3, f"Expected 3 rows (all left rows) but got {len(result_df)}"

    def test_right_join_with_empty_left_preserves_all_right_rows(
        self, connection: sqlite3.Connection, index_obj: Index
    ) -> None:
        """RIGHT JOIN with empty left side should return ALL right rows (not empty)."""
        empty_left = SqliteRelation.from_arrow(
            connection,
            pa.Table.from_pydict({"idx": pa.array([], type=pa.int64()), "val": pa.array([], type=pa.string())}),
        )
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 2], "score": [10.0, 20.0]}))
        engine = SqliteMergeEngine(connection)
        result = engine.merge_right(empty_left, right, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 2, f"Expected 2 rows (all right rows) but got {len(result_df)}"

    def test_outer_join_with_one_empty_side_preserves_non_empty(
        self, connection: sqlite3.Connection, index_obj: Index
    ) -> None:
        """FULL OUTER JOIN with one empty side should return all rows from the non-empty side."""
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 2], "val": ["a", "b"]}))
        empty_right = SqliteRelation.from_arrow(
            connection,
            pa.Table.from_pydict({"idx": pa.array([], type=pa.int64()), "score": pa.array([], type=pa.float64())}),
        )
        engine = SqliteMergeEngine(connection)
        result = engine.merge_full_outer(left, empty_right, index_obj, index_obj)
        result_df = result.df()
        assert len(result_df) == 2, f"Expected 2 rows from the non-empty side but got {len(result_df)}"

    def test_merge_full_outer(self, connection: sqlite3.Connection) -> None:
        """FULL OUTER JOIN: left=[1,2,3], right=[2,3,4] -> 4 rows with NULLs for unmatched sides."""
        left = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [1, 2, 3], "left_val": ["a", "b", "c"]})
        )
        right = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [2, 3, 4], "right_val": ["x", "y", "z"]})
        )
        index_obj = Index(("idx",))
        engine = SqliteMergeEngine(connection)
        result = engine.merge_full_outer(left, right, index_obj, index_obj)
        result_df = result.df().sort_values("idx").reset_index(drop=True)

        assert len(result_df) == 4, f"Expected 4 rows but got {len(result_df)}"
        assert set(result_df["idx"].tolist()) == {1, 2, 3, 4}

        # idx=1 has no right match -> right_val should be None/NaN
        row_1 = result_df[result_df["idx"] == 1].iloc[0]
        assert row_1["left_val"] == "a"
        assert row_1["right_val"] is None or str(row_1["right_val"]) in ("None", "nan", "")

        # idx=4 has no left match -> left_val should be None/NaN
        row_4 = result_df[result_df["idx"] == 4].iloc[0]
        assert row_4["right_val"] == "z"
        assert row_4["left_val"] is None or str(row_4["left_val"]) in ("None", "nan", "")

        # idx=2 and idx=3 should have both values
        row_2 = result_df[result_df["idx"] == 2].iloc[0]
        assert row_2["left_val"] == "b"
        assert row_2["right_val"] == "x"

    def test_full_outer_join_left_is_view(self, connection: sqlite3.Connection) -> None:
        """FULL OUTER JOIN where the left side is a view (from .select()) must not crash on rowid."""
        left_table = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [1, 2, 3], "col1": ["a", "b", "c"]})
        )
        # .select() produces a TEMP VIEW (_is_view=True), which has no rowid
        left_view = left_table.select("idx", "col1")
        right = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [2, 3, 4], "right_val": ["x", "y", "z"]})
        )
        index_obj = Index(("idx",))
        engine = SqliteMergeEngine(connection)
        result = engine.merge_full_outer(left_view, right, index_obj, index_obj)
        result_df = result.df().sort_values("idx").reset_index(drop=True)

        assert len(result_df) == 4, f"Expected 4 rows but got {len(result_df)}"
        assert set(result_df["idx"].tolist()) == {1, 2, 3, 4}

    def test_full_outer_join_both_views(self, connection: sqlite3.Connection) -> None:
        """FULL OUTER JOIN where both sides are views must not crash on rowid."""
        left_table = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [1, 2, 3], "col1": ["a", "b", "c"]})
        )
        right_table = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [2, 3, 4], "right_val": ["x", "y", "z"]})
        )
        # Both sides become views via .select()
        left_view = left_table.select("idx", "col1")
        right_view = right_table.select("idx", "right_val")
        index_obj = Index(("idx",))
        engine = SqliteMergeEngine(connection)
        result = engine.merge_full_outer(left_view, right_view, index_obj, index_obj)
        result_df = result.df().sort_values("idx").reset_index(drop=True)

        assert len(result_df) == 4, f"Expected 4 rows but got {len(result_df)}"
        assert set(result_df["idx"].tolist()) == {1, 2, 3, 4}

    def test_full_outer_join_left_is_prior_join_result(self, connection: sqlite3.Connection) -> None:
        """FULL OUTER JOIN where the left side is a prior inner join result (a view) must not crash."""
        # Create three base tables
        table_a = SqliteRelation.from_arrow(
            connection, pa.Table.from_pydict({"idx": [1, 2, 3], "a_val": ["a1", "a2", "a3"]})
        )
        table_b = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [2, 3], "b_val": ["b2", "b3"]}))
        table_c = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [3, 4], "c_val": ["c3", "c4"]}))

        index_obj = Index(("idx",))
        engine = SqliteMergeEngine(connection)

        # Inner join of A and B produces a view (idx=[2,3])
        inner_result = engine.merge_inner(table_a, table_b, index_obj, index_obj)
        assert inner_result._is_view is True

        # Full outer join of the inner join result with C
        # Left side is a view from the prior join; this exercises the rowid bug path
        result = engine.merge_full_outer(inner_result, table_c, index_obj, index_obj)
        result_df = result.df().sort_values("idx").reset_index(drop=True)

        # inner_result has idx=[2,3], table_c has idx=[3,4]
        # Full outer: idx=2 (left only), idx=3 (both), idx=4 (right only) -> 3 rows
        assert len(result_df) == 3, f"Expected 3 rows but got {len(result_df)}"
        assert set(result_df["idx"].tolist()) == {2, 3, 4}

    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    def test_set_operation_case_only_collision_raises(self, connection: sqlite3.Connection, method: str) -> None:
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"id": [1], "Val": [10]}))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"id": [2], "val": [20]}))
        index_obj = Index(("id",))
        engine = SqliteMergeEngine(connection)
        with pytest.raises(ValueError, match="rename"):
            getattr(engine, method)(left, right, index_obj, index_obj)

    @pytest.mark.parametrize(
        "method,empty_side",
        [("merge_inner", "right"), ("merge_inner", "left"), ("merge_left", "left"), ("merge_right", "right")],
    )
    def test_join_case_only_collision_raises_with_empty_side(
        self, connection: sqlite3.Connection, method: str, empty_side: str
    ) -> None:
        full_left = pa.Table.from_pydict({"id": [1], "Val": [10]})
        full_right = pa.Table.from_pydict({"id": [1], "val": [20]})
        empty_left = pa.table({"id": pa.array([], pa.int64()), "Val": pa.array([], pa.int64())})
        empty_right = pa.table({"id": pa.array([], pa.int64()), "val": pa.array([], pa.int64())})
        left = SqliteRelation.from_arrow(connection, empty_left if empty_side == "left" else full_left)
        right = SqliteRelation.from_arrow(connection, empty_right if empty_side == "right" else full_right)
        index_obj = Index(("id",))
        engine = SqliteMergeEngine(connection)
        with pytest.raises(ValueError, match="rename"):
            getattr(engine, method)(left, right, index_obj, index_obj)

    @pytest.mark.parametrize("method", ["merge_inner", "merge_left"])
    @pytest.mark.parametrize("bad_side", ["left", "right"])
    def test_join_key_case_mismatch_raises(self, connection: sqlite3.Connection, method: str, bad_side: str) -> None:
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"id": [1], "a": [10]}))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"id": [1], "b": [20]}))
        left_index, right_index = (
            (Index(("ID",)), Index(("id",))) if bad_side == "left" else (Index(("id",)), Index(("ID",)))
        )
        engine = SqliteMergeEngine(connection)
        with pytest.raises(ValueError, match="ID"):
            getattr(engine, method)(left, right, left_index, right_index)

    @pytest.mark.parametrize("method", ["merge_inner", "merge_left"])
    def test_join_multi_index_key_case_mismatch_raises(self, connection: sqlite3.Connection, method: str) -> None:
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"id": [1], "ts": [5], "a": [10]}))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"id": [1], "ts": [5], "b": [20]}))
        engine = SqliteMergeEngine(connection)
        with pytest.raises(ValueError, match="TS"):
            getattr(engine, method)(left, right, Index(("id", "TS")), Index(("id", "ts")))


class TestSqliteMergeEngineViewLeak:
    """Regression tests for issue #475: SQL merge engines must not leak per-merge temp views.

    merge_union, merge_append and merge_asof register uniquely-named `_left_<uuid>` /
    `_right_<uuid>` temp views on every call and never drop them. On a long-lived connection
    these accumulate. These tests run many merges through ONE connection and assert the
    catalog does not retain the temp registration views, while results stay correct.
    """

    @staticmethod
    def _leaked_view_count(connection: sqlite3.Connection) -> int:
        row = connection.execute(
            "SELECT count(*) FROM sqlite_temp_master WHERE type='view' "
            "AND (name LIKE '_left_%' OR name LIKE '_right_%')"
        ).fetchone()
        return int(row[0])

    def test_merge_union_does_not_leak_views(self, connection: sqlite3.Connection, index_obj: Index) -> None:
        engine = SqliteMergeEngine(connection)
        for _ in range(5):
            left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 3], "col1": ["a", "b"]}))
            right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 2], "col2": ["x", "z"]}))
            table = engine.merge_union(left, right, index_obj, index_obj).to_arrow_table()
            assert table.num_rows <= 4
            assert set(table.column("idx").to_pylist()) == {1, 2, 3}

        assert self._leaked_view_count(connection) == 0

    def test_merge_append_does_not_leak_views(self, connection: sqlite3.Connection, index_obj: Index) -> None:
        engine = SqliteMergeEngine(connection)
        for _ in range(5):
            left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 3], "col1": ["a", "b"]}))
            right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1, 2], "col2": ["x", "z"]}))
            table = engine.merge_append(left, right, index_obj, index_obj).to_arrow_table()
            assert table.num_rows == 4

        assert self._leaked_view_count(connection) == 0

    def test_merge_asof_does_not_leak_views(self, connection: sqlite3.Connection) -> None:
        engine = SqliteMergeEngine(connection)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        for _ in range(5):
            left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"k": [1], "t": [10], "lv": [100]}))
            right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"k": [1], "t": [8], "rv": [7]}))
            table = engine.merge(
                left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
            ).to_arrow_table()
            assert table.num_rows == 1
            assert table.column("rv").to_pylist()[0] == 7

        assert self._leaked_view_count(connection) == 0


def test_execute_sql_raises_value_error_when_no_connection() -> None:
    engine = SqliteMergeEngine()
    with pytest.raises(ValueError, match="Framework connection is not set"):
        engine._execute_sql("SELECT 1")


class TestSqliteMergeEngineMultiIndex(MergeEngineSuite):
    adapter_class = SqliteAdapter
    unsupported_cases = {"join_overflow": (Cause.BACKEND, "SQLite stores microseconds, so it cannot hold the ns key")}


class TestSqliteUnionResultTypes:
    def test_typeless_column_on_one_side_stays_string_with_zero_rows(self, connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE lhs (idx INTEGER, loose)")
        connection.execute("CREATE TABLE rhs (idx INTEGER, other TEXT)")
        engine = SqliteMergeEngine(connection)
        index = Index(("idx",))
        result = engine.merge_union(SqliteRelation(connection, "lhs"), SqliteRelation(connection, "rhs"), index, index)
        by_name = dict(zip(result.columns, result.types, strict=True))
        arrow = result.to_arrow_table()
        assert by_name["loose"] == pa.string()
        assert arrow.schema.field("loose").type == pa.string()
        assert arrow.num_rows == 0

    @pytest.mark.parametrize("integer_first", [True, False], ids=["integer_first", "text_first"])
    def test_integer_against_text_column_is_string_in_both_side_orders(
        self, connection: sqlite3.Connection, integer_first: bool
    ) -> None:
        connection.execute("CREATE TABLE ints (idx INTEGER, mixed INTEGER)")
        connection.execute("CREATE TABLE texts (idx INTEGER, mixed TEXT)")
        engine = SqliteMergeEngine(connection)
        index = Index(("idx",))
        ints, texts = SqliteRelation(connection, "ints"), SqliteRelation(connection, "texts")
        left, right = (ints, texts) if integer_first else (texts, ints)
        result = engine.merge_union(left, right, index, index)
        by_name = dict(zip(result.columns, result.types, strict=True))
        arrow = result.to_arrow_table()
        assert by_name["mixed"] == pa.string()
        assert arrow.schema.field("mixed").type == pa.string()
        assert arrow.num_rows == 0

    def test_hinted_int_float_and_string_columns_keep_their_types(
        self, connection: sqlite3.Connection, index_obj: Index
    ) -> None:
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1], "v": [1.5]}))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [2], "w": ["a"]}))
        result = SqliteMergeEngine(connection).merge_union(left, right, index_obj, index_obj)
        by_name = dict(zip(result.columns, result.types, strict=True))
        assert by_name == {"idx": pa.int64(), "v": pa.float64(), "w": pa.string()}

    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    @pytest.mark.parametrize("with_rows", [True, False], ids=["rows", "zero_rows"])
    def test_hinted_bool_and_timestamp_columns_keep_their_types(
        self, connection: sqlite3.Connection, index_obj: Index, method: str, with_rows: bool
    ) -> None:
        schema = pa.schema([("idx", pa.int64()), ("flag", pa.bool_()), ("ts", pa.timestamp("us"))])
        t1, t2 = datetime.datetime(2024, 1, 1, 12, 0, 0), datetime.datetime(2024, 6, 2, 8, 30, 0)
        left_data = {"idx": [1], "flag": [True], "ts": [t1]} if with_rows else {"idx": [], "flag": [], "ts": []}
        right_data = {"idx": [2], "flag": [False], "ts": [t2]} if with_rows else {"idx": [], "flag": [], "ts": []}
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict(left_data, schema=schema))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict(right_data, schema=schema))
        result = getattr(SqliteMergeEngine(connection), method)(left, right, index_obj, index_obj)
        by_name = dict(zip(result.columns, result.types, strict=True))
        assert by_name["flag"] == pa.bool_()
        assert by_name["ts"] == pa.timestamp("us")
        arrow = result.to_arrow_table()
        assert arrow.schema.field("flag").type == pa.bool_()
        assert arrow.schema.field("ts").type == pa.timestamp("us")
        if with_rows:
            rows = sorted(zip(*(arrow.column(n).to_pylist() for n in ("idx", "flag", "ts")), strict=True))
            assert rows == [(1, True, t1), (2, False, t2)]
        else:
            assert arrow.num_rows == 0

    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    def test_hinted_bool_against_hinted_int_column_is_int64(
        self, connection: sqlite3.Connection, index_obj: Index, method: str
    ) -> None:
        left = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [1], "m": [True]}))
        right = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [2], "m": [5]}))
        result = getattr(SqliteMergeEngine(connection), method)(left, right, index_obj, index_obj)
        by_name = dict(zip(result.columns, result.types, strict=True))
        assert by_name["m"] == pa.int64()
        arrow = result.to_arrow_table()
        assert arrow.schema.field("m").type == pa.int64()
        assert sorted(zip(arrow.column("idx").to_pylist(), arrow.column("m").to_pylist(), strict=True)) == [
            (1, 1),
            (2, 5),
        ]

    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    @pytest.mark.parametrize("with_rows", [True, False], ids=["rows", "zero_rows"])
    @pytest.mark.parametrize(
        ("left_type", "right_type", "expected"),
        [
            (pa.timestamp("us"), pa.timestamp("ms"), pa.timestamp("us")),
            (pa.timestamp("ms"), pa.timestamp("us"), pa.timestamp("us")),
            (pa.timestamp("s"), pa.timestamp("us"), pa.timestamp("us")),
            (pa.timestamp("us"), pa.timestamp("s"), pa.timestamp("us")),
            (pa.timestamp("ms", tz="UTC"), pa.timestamp("us", tz="UTC"), pa.timestamp("us", tz="UTC")),
            (pa.timestamp("us", tz="UTC"), pa.timestamp("ms", tz="UTC"), pa.timestamp("us", tz="UTC")),
            (pa.date32(), pa.date64(), pa.date32()),
            (pa.date64(), pa.date32(), pa.date32()),
            (pa.date32(), pa.timestamp("us"), pa.string()),
            (pa.timestamp("ms"), pa.timestamp("us", tz="UTC"), pa.string()),
        ],
        ids=[
            "naive_us_ms",
            "naive_ms_us",
            "naive_s_us",
            "naive_us_s",
            "utc_ms_us",
            "utc_us_ms",
            "date32_date64",
            "date64_date32",
            "date_vs_timestamp",
            "naive_vs_aware",
        ],
    )
    def test_union_of_temporal_units_and_widths(
        self,
        connection: sqlite3.Connection,
        method: str,
        with_rows: bool,
        left_type: pa.DataType,
        right_type: pa.DataType,
        expected: pa.DataType,
    ) -> None:
        def sample(typ: pa.DataType, shared: bool) -> list[Any]:
            day = 1 if shared else 2
            if pa.types.is_date(typ):
                return [datetime.date(2025, 6, day)]
            tz = datetime.UTC if getattr(typ, "tz", None) else None
            return [datetime.datetime(2025, 6, day, 8, tzinfo=tz)]

        left_values = sample(left_type, True) + sample(left_type, False) if with_rows else []
        left = _zone_rel(connection, left_type, left_values)
        right = _zone_rel(connection, right_type, sample(right_type, True) if with_rows else [])
        index = Index(("t",))
        result = getattr(SqliteMergeEngine(connection), method)(left, right, index, index)
        assert dict(zip(result.columns, result.types, strict=True)) == {"t": expected}
        arrow = result.to_arrow_table()
        assert arrow.schema.field("t").type == expected
        if not with_rows:
            assert arrow.num_rows == 0
        elif expected != pa.string():
            values = arrow.column("t").to_pylist()
            assert len(values) == (2 if method == "merge_union" else 3)
            assert set(values) == set(sample(expected, True) + sample(expected, False))

    @pytest.mark.parametrize("with_rows", [True, False], ids=["rows", "zero_rows"])
    def test_union_with_star_raw_projection_keeps_known_types(
        self, connection: sqlite3.Connection, index_obj: Index, with_rows: bool
    ) -> None:
        stamp = datetime.datetime(2024, 1, 1, 12, 0, 0)
        schema = pa.schema([("idx", pa.int64()), ("ts", pa.timestamp("us")), ("flag", pa.bool_()), ("x", pa.int64())])
        rows: dict[str, list[Any]] = {"idx": [], "ts": [], "flag": [], "x": []}
        if with_rows:
            rows = {"idx": [1, 2], "ts": [stamp, stamp], "flag": [True, False], "x": [1, None]}
        typed = SqliteRelation.from_arrow(connection, pa.Table.from_pydict(rows, schema=schema))
        raw = typed.select(_raw_sql="*, x + 1 AS y")
        result = SqliteMergeEngine(connection).merge_union(typed, raw, index_obj, index_obj)
        by_name = dict(zip(result.columns, result.types, strict=True))
        assert by_name["ts"] == pa.timestamp("us")
        assert by_name["flag"] == pa.bool_()
        assert by_name["y"] == pa.int64()
        arrow = result.to_arrow_table()
        assert [arrow.schema.field(n).type for n in result.columns] == list(result.types)
        bound = SingleFilter(Feature("ts"), FilterType.MIN, {"value": datetime.datetime(2024, 1, 1)})
        filtered = SqliteFilterEngine.do_min_filter(result, bound)
        assert filtered.to_arrow_table().num_rows == arrow.num_rows

    def test_union_with_non_star_raw_projection_keeps_text_column_as_string(
        self, connection: sqlite3.Connection, index_obj: Index
    ) -> None:
        schema = pa.schema([("idx", pa.int64()), ("ts", pa.timestamp("us"))])
        typed = SqliteRelation.from_arrow(connection, pa.Table.from_pydict({"idx": [], "ts": []}, schema=schema))
        raw = typed.select(_raw_sql="idx, ts")
        result = SqliteMergeEngine(connection).merge_union(raw, typed, index_obj, index_obj)
        assert dict(zip(result.columns, result.types, strict=True))["ts"] == pa.string()
        assert result.to_arrow_table().schema.field("ts").type == pa.string()


_S = datetime.datetime(2025, 6, 1, 8, 0, tzinfo=datetime.UTC)
_L = datetime.datetime(2025, 6, 2, 8, 0, tzinfo=datetime.UTC)
_R = datetime.datetime(2025, 6, 3, 8, 0, tzinfo=datetime.UTC)
_JOIN_EXPECTED = {
    JoinType.INNER: [(1, 9)],
    JoinType.LEFT: [(1, 9), (2, None)],
    JoinType.RIGHT: [(1, 9), (None, 8)],
    JoinType.OUTER: [(1, 9), (2, None), (None, 8)],
}


def _pairs(table: pa.Table) -> list[tuple[int | None, int | None]]:
    rows = table.to_pylist()
    return sorted(((r["lv"], r["rv"]) for r in rows), key=lambda p: (p[0] is None, p[0] or 0, p[1] or 0))


class TestSqliteTemporalEquiJoin:
    @staticmethod
    def _rel(
        connection: sqlite3.Connection, keys: list[Any], typ: pa.DataType, payload: str, vals: list[int]
    ) -> SqliteRelation:
        return SqliteRelation.from_arrow(connection, pa.table({"t": pa.array(keys, typ), payload: vals}))

    @pytest.mark.parametrize("join_type", [JoinType.INNER, JoinType.LEFT, JoinType.RIGHT, JoinType.OUTER])
    @pytest.mark.parametrize("kind", ["cross_zone_timestamp", "date"])
    def test_equi_join_on_temporal_key(self, connection: sqlite3.Connection, join_type: JoinType, kind: str) -> None:
        if kind == "date":
            ltyp = rtyp = pa.date32()
            lkeys: list[Any] = [datetime.date(2025, 6, 1), datetime.date(2025, 6, 2)]
            rkeys: list[Any] = [datetime.date(2025, 6, 1), datetime.date(2025, 6, 3)]
        else:
            ltyp, rtyp = pa.timestamp("us", tz="+02:00"), pa.timestamp("us", tz="UTC")
            lkeys, rkeys = [_S, _L], [_S, _R]
        left = self._rel(connection, lkeys, ltyp, "lv", [1, 2])
        right = self._rel(connection, rkeys, rtyp, "rv", [9, 8])
        link = make_merge_link(join_type, Index(("t",)), Index(("t",)))
        out = SqliteMergeEngine(connection).merge(left, right, link).to_arrow_table()
        assert sorted(out.column_names) == ["lv", "rv", "t"]
        assert _pairs(out) == _JOIN_EXPECTED[join_type]

    @pytest.mark.parametrize(
        ("join_type", "empty_side"), [(JoinType.LEFT, "right"), (JoinType.RIGHT, "left")], ids=["left", "right"]
    )
    def test_empty_side_keeps_other_rows_without_helper_column(
        self, connection: sqlite3.Connection, join_type: JoinType, empty_side: str
    ) -> None:
        ltyp, rtyp = pa.timestamp("us", tz="+02:00"), pa.timestamp("us", tz="UTC")
        full_left = empty_side == "right"
        left = self._rel(connection, [_S, _L] if full_left else [], ltyp, "lv", [1, 2] if full_left else [])
        right = self._rel(connection, [] if full_left else [_S, _R], rtyp, "rv", [] if full_left else [9, 8])
        link = make_merge_link(join_type, Index(("t",)), Index(("t",)))
        out = SqliteMergeEngine(connection).merge(left, right, link).to_arrow_table()
        assert sorted(out.column_names) == ["lv", "rv", "t"]
        expected = [(1, None), (2, None)] if full_left else [(None, 8), (None, 9)]
        assert sorted(_pairs(out), key=lambda p: (p[0] or 0, p[1] or 0)) == expected

    def test_dst_berlin_key_matches_utc_key(self, connection: sqlite3.Connection) -> None:
        winter = datetime.datetime(2025, 1, 15, 12, 0, tzinfo=datetime.UTC)
        summer = datetime.datetime(2025, 7, 15, 12, 0, tzinfo=datetime.UTC)
        left = self._rel(connection, [winter, summer], pa.timestamp("us", tz="Europe/Berlin"), "lv", [1, 2])
        right = self._rel(connection, [winter, summer], pa.timestamp("us", tz="UTC"), "rv", [10, 20])
        link = make_merge_link(JoinType.INNER, Index(("t",)), Index(("t",)))
        out = SqliteMergeEngine(connection).merge(left, right, link).to_arrow_table()
        assert sorted((r["lv"], r["rv"]) for r in out.to_pylist()) == [(1, 10), (2, 20)]

    def test_multi_index_matches_only_when_both_agree(self, connection: sqlite3.Connection) -> None:
        left = SqliteRelation.from_arrow(
            connection,
            pa.table({"k": [1, 1, 2], "t": pa.array([_S, _L, _S], pa.timestamp("us", tz="+02:00")), "lv": [1, 2, 3]}),
        )
        right = SqliteRelation.from_arrow(
            connection,
            pa.table({"k": [1, 2, 2], "t": pa.array([_S, _L, _S], pa.timestamp("us", tz="UTC")), "rv": [7, 8, 9]}),
        )
        link = make_merge_link(JoinType.INNER, Index(("k", "t")), Index(("k", "t")))
        out = SqliteMergeEngine(connection).merge(left, right, link).to_arrow_table()
        assert sorted((r["lv"], r["rv"]) for r in out.to_pylist()) == [(1, 7), (3, 9)]

    def test_null_temporal_key_never_matches(self, connection: sqlite3.Connection) -> None:
        left = self._rel(connection, [None, _S], pa.timestamp("us", tz="+02:00"), "lv", [1, 2])
        right = self._rel(connection, [None, _S], pa.timestamp("us", tz="UTC"), "rv", [8, 9])
        engine = SqliteMergeEngine(connection)
        inner = engine.merge(left, right, make_merge_link(JoinType.INNER, Index(("t",)), Index(("t",))))
        assert _pairs(inner.to_arrow_table()) == [(2, 9)]
        outer = engine.merge(left, right, make_merge_link(JoinType.OUTER, Index(("t",)), Index(("t",))))
        assert _pairs(outer.to_arrow_table()) == [(1, None), (2, 9), (None, 8)]

    @pytest.mark.parametrize("join_type", [JoinType.INNER, JoinType.OUTER])
    def test_instant_function_runs_exactly_twice_per_row(
        self, monkeypatch: pytest.MonkeyPatch, connection: sqlite3.Connection, join_type: JoinType
    ) -> None:
        calls = 0
        original = sqlite_instant._instant_us

        def counting(value: str | None) -> int | None:
            nonlocal calls
            calls += 1
            result: int | None = original(value)
            return result

        monkeypatch.setattr(sqlite_instant, "_instant_us", counting)
        n = 50
        keys = [_S + datetime.timedelta(minutes=i) for i in range(n)]
        left = self._rel(connection, keys, pa.timestamp("us", tz="+02:00"), "lv", list(range(n)))
        right = self._rel(connection, keys, pa.timestamp("us", tz="UTC"), "rv", list(range(n)))
        link = make_merge_link(join_type, Index(("t",)), Index(("t",)))
        out = SqliteMergeEngine(connection).merge(left, right, link).to_arrow_table()
        assert out.num_rows == n
        assert calls == 2 * n, calls


_ZONE_PLUS2 = pa.timestamp("us", tz="+02:00")
_ZONE_UTC = pa.timestamp("us", tz="UTC")
_ZONE_BERLIN = pa.timestamp("us", tz="Europe/Berlin")
_NAIVE_S = datetime.datetime(2025, 6, 1, 8)
_NAIVE_R = datetime.datetime(2025, 6, 3, 8)


def _zone_rel(connection: sqlite3.Connection, typ: pa.DataType, values: list[Any]) -> SqliteRelation:
    return SqliteRelation.from_arrow(connection, pa.table({"t": pa.array(values, typ)}))


class TestSqliteCrossZoneUnion:
    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    @pytest.mark.parametrize("plus2_first", [True, False], ids=["plus2_left", "utc_left"])
    def test_cross_zone_result_takes_left_type_and_dedups_instants(
        self, connection: sqlite3.Connection, method: str, plus2_first: bool
    ) -> None:
        only_plus2, only_utc = (
            datetime.datetime(2025, 6, 2, 8, tzinfo=datetime.UTC),
            datetime.datetime(2025, 6, 3, 8, tzinfo=datetime.UTC),
        )
        plus2 = _zone_rel(connection, _ZONE_PLUS2, [_S, only_plus2, None])
        utc = _zone_rel(connection, _ZONE_UTC, [_S, only_utc, None])
        left, right = (plus2, utc) if plus2_first else (utc, plus2)
        expected_type = _ZONE_PLUS2 if plus2_first else _ZONE_UTC
        index = Index(("t",))
        result = getattr(SqliteMergeEngine(connection), method)(left, right, index, index)
        assert dict(zip(result.columns, result.types, strict=True)) == {"t": expected_type}
        arrow = result.to_arrow_table()
        assert arrow.schema.field("t").type == expected_type
        values = arrow.column("t").to_pylist()
        if method == "merge_union":
            assert sorted(v for v in values if v is not None) == [_S, only_plus2, only_utc]
            assert values.count(None) == 1
        else:
            assert sorted(v for v in values if v is not None) == [_S, _S, only_plus2, only_utc]
            assert values.count(None) == 2

    @pytest.mark.parametrize("left_type", [_ZONE_PLUS2, _ZONE_BERLIN], ids=["plus2", "berlin"])
    def test_cross_zone_stored_text_matches_from_arrow_of_left_type(
        self, connection: sqlite3.Connection, left_type: pa.DataType
    ) -> None:
        winter, summer = datetime.datetime(2025, 1, 15, 12, tzinfo=datetime.UTC), _S
        left = _zone_rel(connection, left_type, [winter])
        right = _zone_rel(connection, _ZONE_UTC, [summer, winter])
        reference = _zone_rel(connection, left_type, [winter, summer])
        index = Index(("t",))
        result = SqliteMergeEngine(connection).merge_union(left, right, index, index)
        stored_sql = f"SELECT t FROM {quote_ident(result.table_name)}"  # nosec
        expected_sql = f"SELECT t FROM {quote_ident(reference.table_name)}"  # nosec
        stored = sorted(r[0] for r in connection.execute(stored_sql).fetchall())
        expected = sorted(r[0] for r in connection.execute(expected_sql).fetchall())
        assert stored == expected

    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    def test_cross_zone_zero_rows_keep_left_type(self, connection: sqlite3.Connection, method: str) -> None:
        left = _zone_rel(connection, _ZONE_PLUS2, [])
        right = _zone_rel(connection, _ZONE_UTC, [])
        index = Index(("t",))
        result = getattr(SqliteMergeEngine(connection), method)(left, right, index, index)
        arrow = result.to_arrow_table()
        assert arrow.schema.field("t").type == _ZONE_PLUS2
        assert arrow.num_rows == 0

    @pytest.mark.parametrize(
        ("left_type", "left_values", "right_type", "right_values", "expected_type", "rows"),
        [
            (pa.timestamp("us"), [_NAIVE_S], _ZONE_UTC, [_S, _R], pa.string(), None),
            (_ZONE_UTC, [_S], pa.timestamp("us"), [_NAIVE_S, _NAIVE_R], pa.string(), None),
            (_ZONE_UTC, [_S], _ZONE_UTC, [_S, _R], _ZONE_UTC, 2),
        ],
        ids=["naive_left", "naive_right", "same_zone"],
    )
    def test_no_rewrite_when_zones_do_not_differ(
        self,
        connection: sqlite3.Connection,
        left_type: pa.DataType,
        left_values: list[datetime.datetime],
        right_type: pa.DataType,
        right_values: list[datetime.datetime],
        expected_type: pa.DataType,
        rows: int | None,
    ) -> None:
        left = _zone_rel(connection, left_type, left_values)
        right = _zone_rel(connection, right_type, right_values)
        index = Index(("t",))
        result = SqliteMergeEngine(connection).merge_union(left, right, index, index)
        assert dict(zip(result.columns, result.types, strict=True)) == {"t": expected_type}
        if rows is not None:
            assert result.to_arrow_table().num_rows == rows

    @pytest.mark.parametrize("method", ["merge_union", "merge_append"])
    @pytest.mark.parametrize("seconds_first", [True, False], ids=["s_left", "us_left"])
    @pytest.mark.parametrize("with_rows", [True, False], ids=["rows", "zero_rows"])
    def test_cross_zone_with_different_units_keeps_the_finer_unit(
        self, connection: sqlite3.Connection, method: str, seconds_first: bool, with_rows: bool
    ) -> None:
        fine = datetime.datetime(2025, 6, 1, 9, 0, 0, 123456, tzinfo=datetime.UTC)
        seconds = _zone_rel(connection, pa.timestamp("s", tz="+02:00"), [_S] if with_rows else [])
        micros = _zone_rel(connection, _ZONE_UTC, [_S, fine] if with_rows else [])
        left, right = (seconds, micros) if seconds_first else (micros, seconds)
        expected_type = _ZONE_PLUS2 if seconds_first else _ZONE_UTC
        index = Index(("t",))
        result = getattr(SqliteMergeEngine(connection), method)(left, right, index, index)
        assert dict(zip(result.columns, result.types, strict=True)) == {"t": expected_type}
        arrow = result.to_arrow_table()
        assert arrow.schema.field("t").type == expected_type
        if with_rows:
            expected = [_S, fine] if method == "merge_union" else [_S, _S, fine]
            assert sorted(arrow.column("t").to_pylist()) == expected
        else:
            assert arrow.num_rows == 0

    def test_one_sided_columns_are_null_on_the_other_side(self, connection: sqlite3.Connection) -> None:
        only_utc = datetime.datetime(2025, 6, 3, 8, tzinfo=datetime.UTC)
        left = SqliteRelation.from_arrow(
            connection, pa.table({"t": pa.array([_S], _ZONE_PLUS2), "lonly": pa.array([1])})
        )
        right = SqliteRelation.from_arrow(
            connection, pa.table({"t": pa.array([_S, only_utc], _ZONE_UTC), "ronly": pa.array([2, 3])})
        )
        index = Index(("t",))
        result = SqliteMergeEngine(connection).merge_union(left, right, index, index)
        by_name = dict(zip(result.columns, result.types, strict=True))
        assert by_name["t"] == _ZONE_PLUS2
        rows = result.to_arrow_table().to_pylist()
        keyed = sorted(((r["t"], r["lonly"], r["ronly"]) for r in rows), key=lambda r: (r[0], r[1] or 0, r[2] or 0))
        assert keyed == [(_S, None, 2), (_S, 1, None), (only_utc, None, 3)]

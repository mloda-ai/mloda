import datetime
import sqlite3
from typing import Any

import pyarrow as pa
import pytest

from mloda._testing.compute_framework.mask_suite import SqlMaskEngineSuite
from mloda._testing.framework_adapter import FrameworkAdapter, SqliteAdapter
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.provider import BaseMaskEngine, Cause
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import quote_ident, quote_value
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_mask_engine import SqliteMaskEngine
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation


class TestSqliteSqlMaskEngine(SqlMaskEngineSuite):
    adapter_class = SqliteAdapter
    switched_off = {
        "test_is_in_decimal": Cause.BACKEND,
        "test_is_in_decimal_unrepresentable_values_match_nothing": Cause.BACKEND,
        "test_decimal_comparison_null_row_is_false": Cause.BACKEND,
    }

    def evaluate_mask(self, adapter: FrameworkAdapter, mask: Any, data: SqliteRelation) -> list[bool]:
        conn = data.connection
        table_name = data.table_name
        sql = f"SELECT CASE WHEN {mask} THEN 1 ELSE 0 END AS match FROM {quote_ident(table_name)}"  # nosec
        rows = conn.execute(sql).fetchall()
        return [bool(row[0]) for row in rows]

    def select_rows(self, adapter: FrameworkAdapter, mask: Any, data: SqliteRelation) -> Any:
        return data.filter(mask)

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_is_in_decimal(self, engine: type[BaseMaskEngine], decimal_data: Any) -> None: ...

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_is_in_decimal_unrepresentable_values_match_nothing(
        self, engine: type[BaseMaskEngine], decimal_data: Any
    ) -> None: ...

    @pytest.mark.skip(reason="SQLite has no decimal storage type; a decimal column cannot be inserted")
    def test_decimal_comparison_null_row_is_false(self, engine: type[BaseMaskEngine], decimal_data: Any) -> None: ...


def _utc(month: int, day: int, hour: int, minute: int = 0) -> datetime.datetime:
    return datetime.datetime(2025, month, day, hour, minute, tzinfo=datetime.UTC)


_BERLIN = (
    pa.timestamp("us", tz="Europe/Berlin"),
    [_utc(1, 15, 23, 30), _utc(6, 1, 8), _utc(6, 1, 9, 30), _utc(6, 1, 9), None],
)
_PLUS2 = (pa.timestamp("us", tz="+02:00"), [_utc(6, 1, 8), _utc(6, 1, 9), None])
_NAIVE = (pa.timestamp("us"), [datetime.datetime(2025, 6, 1, 8), datetime.datetime(2025, 6, 1, 9), None])
_DATES = (
    pa.date32(),
    [datetime.date(2025, 5, 31), datetime.date(2025, 6, 1), datetime.date(2025, 6, 2), datetime.date(2025, 6, 3)],
)
_NAIVE_9 = datetime.datetime(2025, 6, 1, 9)


def _temporal(connection: sqlite3.Connection, kind: tuple[pa.DataType, list[Any]]) -> SqliteRelation:
    typ, values = kind
    arrow = pa.table({"id": list(range(1, len(values) + 1)), "t": pa.array(values, typ)})
    return SqliteRelation.from_arrow(connection, arrow)


class TestSqliteTemporalMasks:
    @pytest.mark.parametrize(
        ("kind", "op", "bound", "expected"),
        [
            (_BERLIN, "greater_equal", _utc(6, 1, 9), [3, 4]),
            (_BERLIN, "greater_than", _utc(6, 1, 9), [3]),
            (_BERLIN, "less_equal", _utc(6, 1, 9), [1, 2, 4]),
            (_BERLIN, "less_than", _utc(6, 1, 9), [1, 2]),
            (_BERLIN, "equal", _utc(6, 1, 9), [4]),
            (_PLUS2, "greater_equal", _utc(6, 1, 9), [2]),
        ],
        ids=[
            "berlin_ge",
            "berlin_gt",
            "berlin_le",
            "berlin_lt",
            "berlin_eq",
            "plus2_ge_utc",
        ],
    )
    def test_comparison_selects_by_instant(
        self,
        connection: sqlite3.Connection,
        kind: tuple[pa.DataType, list[Any]],
        op: str,
        bound: datetime.datetime,
        expected: list[int],
    ) -> None:
        rel = _temporal(connection, kind)
        mask = getattr(SqliteMaskEngine, op)(rel, "t", bound)
        assert sorted(rel.filter(mask).to_arrow_table().column("id").to_pylist()) == expected

    @pytest.mark.parametrize("op", ["greater_equal", "is_in"])
    @pytest.mark.parametrize(
        ("text", "bound", "encode"),
        [
            (["2025-06-02 09:00:00", None], datetime.datetime(2025, 6, 2, 8, 30), False),
            (["2025-06-01T08:00:00+00:00", "2025-06-01T09:00:00+00:00", None], _NAIVE_9, False),
            (["2025-06-01T08:00:00", "2025-06-01T09:00:00", None], _utc(6, 1, 9), False),
            (["2025-06-01", "2025-06-02", None], datetime.date(2025, 6, 1), False),
            (["2025-06-01", "2025-06-02", None], "np_day", False),
            (["2025-06-02 09:00:00", None], datetime.datetime(2025, 6, 2, 8, 30), True),
            (["2025-06-01", "2025-06-02", None], "pd_nat", False),
            (["2025-06-01", "2025-06-02", None], "np_nat", False),
        ],
        ids=[
            "space_separated_naive_bound",
            "aware_text_naive_bound",
            "naive_text_aware_bound",
            "date_text_date_bound",
            "date_text_numpy_day_bound",
            "dictionary_encoded_text",
            "pandas_nat_bound",
            "numpy_nat_bound",
        ],
    )
    def test_time_bound_on_text_raises(
        self, connection: sqlite3.Connection, op: str, text: list[str | None], bound: Any, encode: bool
    ) -> None:
        if bound == "np_day":
            bound = pytest.importorskip("numpy").datetime64("2025-06-01", "D")
        elif bound == "pd_nat":
            bound = pytest.importorskip("pandas").NaT
        elif bound == "np_nat":
            bound = pytest.importorskip("numpy").datetime64("NaT")
        column = pa.array(text, pa.string())
        if encode:
            column = column.dictionary_encode()
        rel = SqliteRelation.from_arrow(connection, pa.table({"id": list(range(1, len(text) + 1)), "t": column}))
        with pytest.raises(TimeValueError, match="'t'"):
            getattr(SqliteMaskEngine, op)(rel, "t", [bound] if op == "is_in" else bound)

    @pytest.mark.parametrize(
        ("op", "bound", "expected"),
        [("greater_equal", "2025-06-02", [2, 3]), ("is_in", ["2025-06-02"], [2])],
        ids=["greater_equal", "is_in"],
    )
    def test_text_bound_on_text_compares_as_text(
        self, connection: sqlite3.Connection, op: str, bound: Any, expected: list[int]
    ) -> None:
        text = pa.array(["2025-06-01", "2025-06-02", "2025-06-03"], pa.string())
        rel = SqliteRelation.from_arrow(connection, pa.table({"id": [1, 2, 3], "t": text}))
        mask = getattr(SqliteMaskEngine, op)(rel, "t", bound)
        assert sorted(rel.filter(mask).to_arrow_table().column("id").to_pylist()) == expected

    @pytest.mark.parametrize(
        ("values", "expected"),
        [([_utc(6, 1, 9), None], [4, 5]), ([_utc(6, 1, 9), _utc(1, 15, 23, 30)], [1, 4])],
        ids=["with_null", "without_null"],
    )
    def test_is_in_selects_by_instant(
        self, connection: sqlite3.Connection, values: list[datetime.datetime | None], expected: list[int]
    ) -> None:
        rel = _temporal(connection, _BERLIN)
        mask = SqliteMaskEngine.is_in(rel, "t", values)
        assert sorted(rel.filter(mask).to_arrow_table().column("id").to_pylist()) == expected

    @pytest.mark.parametrize("op", ["greater_equal", "is_in"])
    def test_numeric_bound_on_timestamp_column_raises(self, connection: sqlite3.Connection, op: str) -> None:
        rel = _temporal(connection, _BERLIN)
        bound: Any = [5] if op == "is_in" else 5
        with pytest.raises(TimeValueError) as error:
            getattr(SqliteMaskEngine, op)(rel, "t", bound)  # raised when the mask is built
        assert "'t'" in str(error.value)

    @pytest.mark.parametrize("op", ["greater_equal", "is_in"])
    @pytest.mark.parametrize(
        ("kind", "bound_kind"),
        [
            pytest.param(_BERLIN, "np_datetime64", id="berlin-np"),
            pytest.param(_BERLIN, "pd_timestamp_sub_microsecond", id="berlin-pd"),
            pytest.param(_NAIVE, "np_datetime64", id="naive-np"),
            pytest.param(_NAIVE, "pd_timestamp_sub_microsecond", id="naive-pd"),
        ],
    )
    def test_numpy_and_sub_microsecond_pandas_bounds_raise(
        self, connection: sqlite3.Connection, op: str, kind: tuple[pa.DataType, list[Any]], bound_kind: str
    ) -> None:
        if bound_kind == "np_datetime64":
            bound: Any = pytest.importorskip("numpy").datetime64("2025-06-01T09:00:00", "us")
        else:
            bound = pytest.importorskip("pandas").Timestamp("2025-06-01 09:00:00.000000001", tz="UTC")
        rel = _temporal(connection, kind)
        with pytest.raises(TimeValueError) as error:
            getattr(SqliteMaskEngine, op)(rel, "t", [bound] if op == "is_in" else bound)
        assert "'t'" in str(error.value)

    @pytest.mark.parametrize("op", ["greater_equal", "is_in"])
    @pytest.mark.parametrize("kind", [_BERLIN, _DATES], ids=["berlin", "date"])
    @pytest.mark.parametrize("bound_kind", ["np_nat", "pd_na"])
    def test_unquotable_gap_bound_raises_naming_column(
        self, connection: sqlite3.Connection, op: str, kind: tuple[pa.DataType, list[Any]], bound_kind: str
    ) -> None:
        if bound_kind == "np_nat":
            bound: Any = pytest.importorskip("numpy").datetime64("NaT")
        else:
            bound = pytest.importorskip("pandas").NA
        rel = _temporal(connection, kind)
        with pytest.raises(TimeValueError) as error:
            getattr(SqliteMaskEngine, op)(rel, "t", [bound] if op == "is_in" else bound)
        assert "'t'" in str(error.value)

    def test_rebuild_with_active_cursor_does_not_reregister(self, connection: sqlite3.Connection) -> None:
        rel = _temporal(connection, _BERLIN)
        SqliteMaskEngine.equal(rel, "t", _utc(6, 1, 9))
        cursor = connection.execute("VALUES (1), (2), (3)")
        cursor.fetchone()
        mask = SqliteMaskEngine.equal(rel, "t", _utc(6, 1, 9))
        assert sorted(rel.filter(mask).to_arrow_table().column("id").to_pylist()) == [4]
        assert cursor.fetchall() == [(2,), (3,)]

    def test_old_sqlite_never_queries_function_list(
        self, connection: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("sqlite3.sqlite_version_info", (3, 29, 0))
        monkeypatch.setattr("sqlite3.sqlite_version", "3.29.0")
        rel = _temporal(connection, _BERLIN)
        statements: list[str] = []
        connection.set_trace_callback(statements.append)
        SqliteMaskEngine.equal(rel, "t", _utc(6, 1, 9))
        mask = SqliteMaskEngine.equal(rel, "t", _utc(6, 1, 9))
        assert sorted(rel.filter(mask).to_arrow_table().column("id").to_pylist()) == [4]
        assert not any("pragma_function_list" in s for s in statements)

    def test_no_data_keeps_plain_text_condition(self) -> None:
        bound = _utc(6, 1, 9)
        assert SqliteMaskEngine.greater_equal(None, "t", bound) == f"{quote_ident('t')} >= {quote_value(bound)}"

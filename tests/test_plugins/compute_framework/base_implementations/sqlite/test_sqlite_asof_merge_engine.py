"""
Tests for SqliteMergeEngine.merge_asof (point-in-time / as-of join).

Consumes the shared AsofMergeEngineSuite. SQLite native ASOF cannot express
'nearest', so a negative test pins that 'nearest' raises a ValueError.
"""

import contextlib
import sqlite3
from datetime import date, datetime, timedelta, UTC
from typing import Any

import pytest

import pyarrow as pa

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, _norm, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, SqliteAdapter
from mloda.provider import Cause
from mloda.user import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda_plugins.compute_framework.base_implementations.sqlite import sqlite_instant
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation


_TS_UTC = pa.timestamp("us", tz="UTC")
_TS_PLUS2 = pa.timestamp("us", tz="+02:00")


def _asof_times(time_kind: str, n: int, later: bool) -> pa.Array:
    if time_kind == "numeric":
        return pa.array([10 if later else 5] * n)
    return pa.array([datetime(2025, 6, 1, 10 if later else 9)] * n, pa.timestamp("us"))


def _frame(adapter: FrameworkAdapter, rows: list[dict[str, Any]]) -> Any:
    return adapter.from_arrow(pa.Table.from_pylist(rows))


class TestSqliteAsofMergeEngine(AsofMergeEngineSuite):
    """Unit tests for SqliteMergeEngine.merge_asof."""

    adapter_class = SqliteAdapter
    switched_off = {
        "test_timedelta_tolerance_duration": Cause.BACKEND,
        "test_coerce_time_columns_with_timedelta_tolerance": Cause.BACKEND,
    }

    @classmethod
    def coerced_time(cls, iso: str) -> Any:
        """SQLite coerces ISO text to the julianday day number."""
        with contextlib.closing(sqlite3.connect(":memory:")) as connection:
            return connection.execute("SELECT julianday(?)", (iso,)).fetchone()[0]

    @pytest.mark.skip(reason="SQLite cannot hold a duration column")
    def test_timedelta_tolerance_duration(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

    @pytest.mark.skip(reason="SQLite coerces ISO text to julianday day numbers, so the tolerance is a number of days")
    def test_coerce_time_columns_with_timedelta_tolerance(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None: ...

    def test_coerce_one_sided_string_vs_numeric_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """sqlite coercion turns ISO TEXT into julianday() day numbers. If only ONE side is a
        string column and the other side is already numeric (unknown unit, e.g. epoch seconds),
        the join would silently compare julian day numbers against epoch values. With
        coerce_time_columns=True, when exactly one side's time column needs coercion and the
        other is already ordered, the engine must raise ValueError naming the coerced column
        and advising to cast manually."""
        cfg = AsOfJoinConfig(
            left_time_column="t",
            right_time_column="t",
            direction="backward",
            coerce_time_columns=True,
        )
        engine = merge_engine

        left_string = _frame(adapter, [{"k": "a", "t": "2025-06-03T00:00:00", "lv": 1}])
        right_numeric = _frame(adapter, [{"k": "a", "t": 1.0, "rv": 1.0}, {"k": "a", "t": 2.0, "rv": 2.0}])
        with pytest.raises(ValueError, match=r"'t'.*cast"):
            engine.merge(left_string, right_numeric, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

        # Symmetric case: left numeric, right string must raise as well.
        left_numeric = _frame(adapter, [{"k": "a", "t": 1.0, "lv": 1}, {"k": "a", "t": 2.0, "lv": 2}])
        right_string = _frame(adapter, [{"k": "a", "t": "2025-06-03T00:00:00", "rv": 1.0}])
        with pytest.raises(ValueError, match=r"'t'.*cast"):
            engine.merge(left_numeric, right_string, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_nearest_raises_value_error(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Vector F: SQLite native ASOF cannot express 'nearest' in v1 -> ValueError."""
        left = _frame(adapter, [{"k": 1, "t": 10, "lv": 100}])
        right = _frame(adapter, [{"k": 1, "t": 8, "rv": 7}])

        engine = merge_engine
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest")
        with pytest.raises(ValueError, match="nearest"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_tie_yields_single_row(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Tie contract: when two right rows share the identical boundary time within the same
        by-key, the ASOF join must still yield exactly ONE row per left row (parity with
        duckdb/pandas/python_dict/pyarrow). Ties are broken deterministically by ordering the
        candidate right rows on their non-key columns ascending, so the smaller rv (100) wins.
        """
        left = _frame(adapter, [{"k": 1, "t": 10, "lv": 1}])
        right = _frame(adapter, [{"k": 1, "t": 5, "rv": 100}, {"k": 1, "t": 5, "rv": 200}])

        engine = merge_engine
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

        result_dicts = adapter.rows(result)
        assert len(result_dicts) == 1, f"expected 1 row, got {len(result_dicts)}: {result_dicts}"
        assert _norm(result_dicts[0]["rv"]) == 100

    @pytest.mark.parametrize("direction", ["backward", "forward"])
    @pytest.mark.parametrize("zones", ["naive", "utc", "plus2_utc", "date"])
    def test_temporal_asof_orders_by_instant(
        self, zones: str, direction: Any, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        if zones == "date":
            left_type: pa.DataType = pa.date32()
            right_type: pa.DataType = pa.date32()
            base: Any = date(2025, 6, 10)
            before: Any = base - timedelta(days=1)
            after: Any = base + timedelta(days=1)
        else:
            left_tz, right_tz = {"naive": (None, None), "utc": ("UTC", "UTC"), "plus2_utc": ("+02:00", "UTC")}[zones]
            left_type = pa.timestamp("us", tz=left_tz)
            right_type = pa.timestamp("us", tz=right_tz)
            base = datetime(2025, 6, 1, 8, 0, 0, tzinfo=None if zones == "naive" else UTC)
            before, after = base - timedelta(microseconds=1), base + timedelta(microseconds=1)
        left = adapter.from_arrow(pa.table({"k": [1, 1], "t": pa.array([base, None], left_type), "lv": [1, 2]}))
        right = adapter.from_arrow(
            pa.table(
                {
                    "k": [1, 1, 1],
                    "t": pa.array([before, after, None], right_type),
                    "rv": ["before", "after", "null"],
                }
            )
        )
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction=direction)
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        rows = {r["lv"]: r["rv"] for r in result}
        assert rows == {1: "before" if direction == "backward" else "after", 2: None}

    def test_temporal_asof_repro_offset_ignored_by_text(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        left = adapter.from_arrow(
            pa.table(
                {
                    "k": [1],
                    "t": pa.array([datetime(2025, 6, 1, 8, 0, tzinfo=UTC)], _TS_PLUS2),
                    "lv": [1],
                }
            )
        )
        right = adapter.from_arrow(
            pa.table(
                {
                    "k": [1],
                    "t": pa.array([datetime(2025, 6, 1, 9, 30, tzinfo=UTC)], _TS_UTC),
                    "rv": [1],
                }
            )
        )
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        assert [_norm(r["rv"]) for r in result] == [None]

    @pytest.mark.parametrize("exact", [True, False])
    def test_temporal_asof_same_instant_across_zones(
        self, exact: bool, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        left = adapter.from_arrow(
            pa.table(
                {
                    "k": [1],
                    "t": pa.array([datetime(2025, 6, 1, 8, 0, 0, 1, tzinfo=UTC)], _TS_PLUS2),
                    "lv": [1],
                }
            )
        )
        right = adapter.from_arrow(
            pa.table(
                {
                    "k": [1],
                    "t": pa.array([datetime(2025, 6, 1, 8, 0, 0, 1, tzinfo=UTC)], _TS_UTC),
                    "rv": [7],
                }
            )
        )
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", allow_exact_matches=exact)
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        assert [_norm(r["rv"]) for r in result] == [7 if exact else None]

    def test_temporal_asof_dst_fall_back_orders_by_instant(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        berlin = pa.timestamp("us", tz="Europe/Berlin")
        utc = UTC
        # 02:30+02:00 (00:30Z) and 02:10+01:00 (01:10Z) on the October fall-back; left 02:05+01:00 (01:05Z).
        right = adapter.from_arrow(
            pa.table(
                {
                    "k": [1, 1],
                    "t": pa.array(
                        [datetime(2025, 10, 26, 0, 30, tzinfo=utc), datetime(2025, 10, 26, 1, 10, tzinfo=utc)], berlin
                    ),
                    "rv": ["cest", "cet"],
                }
            )
        )
        left = adapter.from_arrow(
            pa.table({"k": [1], "t": pa.array([datetime(2025, 10, 26, 1, 5, tzinfo=utc)], berlin), "lv": [1]})
        )
        backward = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        forward = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="forward")
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), backward))
        )
        assert [r["rv"] for r in result] == ["cest"]
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), forward))
        )
        assert [r["rv"] for r in result] == ["cet"]

    @pytest.mark.parametrize("time_kind", ["numeric", "timestamp"])
    @pytest.mark.parametrize("zones", ["plus2_utc", "berlin_utc"])
    def test_temporal_by_key_pairs_equal_instants_across_zones(
        self, zones: str, time_kind: str, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        left_zone = {"plus2_utc": "+02:00", "berlin_utc": "Europe/Berlin"}[zones]
        winter, summer = datetime(2025, 1, 15, 12, tzinfo=UTC), datetime(2025, 7, 15, 12, tzinfo=UTC)
        other = datetime(2025, 1, 16, 12, tzinfo=UTC)
        left_t, right_t = _asof_times(time_kind, 3, later=True), _asof_times(time_kind, 2, later=False)
        left = adapter.from_arrow(
            pa.table(
                {
                    "k": pa.array([winter, summer, other], pa.timestamp("us", tz=left_zone)),
                    "t": left_t,
                    "lv": [1, 2, 3],
                }
            )
        )
        right = adapter.from_arrow(pa.table({"k": pa.array([winter, summer], _TS_UTC), "t": right_t, "rv": ["w", "s"]}))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        assert {r["lv"]: r["rv"] for r in result} == {1: "w", 2: "s", 3: None}

    @pytest.mark.parametrize("time_kind", ["numeric", "timestamp"])
    def test_multi_by_matches_only_when_int_and_timestamp_key_agree(
        self, time_kind: str, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        a, b = datetime(2025, 6, 1, 8, tzinfo=UTC), datetime(2025, 6, 1, 9, tzinfo=UTC)
        left = adapter.from_arrow(
            pa.table(
                {
                    "i": [1, 1, 2],
                    "k": pa.array([a, b, a], _TS_PLUS2),
                    "t": _asof_times(time_kind, 3, later=True),
                    "lv": [1, 2, 3],
                }
            )
        )
        right = adapter.from_arrow(
            pa.table(
                {
                    "i": [1, 2],
                    "k": pa.array([a, b], _TS_UTC),
                    "t": _asof_times(time_kind, 2, later=False),
                    "rv": [7, 8],
                }
            )
        )
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        index = Index(("i", "k"))
        result = adapter.rows(merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, index, index, cfg)))
        assert {r["lv"]: _norm(r["rv"]) for r in result} == {1: 7, 2: None, 3: None}

    @pytest.mark.parametrize(("gap_minutes", "matches"), [(4, True), (5, True), (6, False)])
    def test_timedelta_tolerance_on_timestamps_cross_zone(
        self, gap_minutes: int, matches: bool, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        left_t = datetime(2025, 6, 1, 8, 0, tzinfo=UTC)
        right_t = datetime(2025, 6, 1, 8, 0, tzinfo=UTC) - timedelta(minutes=gap_minutes)
        left = adapter.from_arrow(pa.table({"k": [1], "t": pa.array([left_t], _TS_PLUS2), "lv": [1]}))
        right = adapter.from_arrow(pa.table({"k": [1], "t": pa.array([right_t], _TS_UTC), "rv": [7]}))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=timedelta(minutes=5))
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        assert [_norm(r["rv"]) for r in result] == [7 if matches else None]

    @pytest.mark.parametrize(
        ("by_kind", "time_kind"),
        [("int", "timestamp"), ("timestamp", "numeric"), ("timestamp", "timestamp")],
    )
    def test_instant_function_runs_once_per_input_row(
        self,
        by_kind: str,
        time_kind: str,
        monkeypatch: pytest.MonkeyPatch,
        adapter: FrameworkAdapter,
        merge_engine: Any,
    ) -> None:
        calls = 0
        original = sqlite_instant._instant_us

        def counting(value: str | None) -> int | None:
            nonlocal calls
            calls += 1
            return original(value)

        monkeypatch.setattr(sqlite_instant, "_instant_us", counting)
        n = 50
        start = datetime(2025, 6, 1)
        by_instants = [start.replace(tzinfo=UTC)] * n
        left_by = pa.array([1] * n) if by_kind == "int" else pa.array(by_instants, _TS_PLUS2)
        right_by = pa.array([1] * n) if by_kind == "int" else pa.array(by_instants, _TS_UTC)
        if time_kind == "timestamp":
            left_t = pa.array([start + timedelta(minutes=i) for i in range(n)], pa.timestamp("us"))
            right_t = pa.array([start + timedelta(seconds=30 + 60 * i) for i in range(n)], pa.timestamp("us"))
        else:
            left_t, right_t = pa.array(list(range(0, 2 * n, 2))), pa.array(list(range(1, 2 * n, 2)))
        left = adapter.from_arrow(pa.table({"k": left_by, "t": left_t, "lv": list(range(n))}))
        right = adapter.from_arrow(pa.table({"k": right_by, "t": right_t, "rv": list(range(n))}))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        adapter.rows(merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)))
        instant_columns = (by_kind == "timestamp") + (time_kind == "timestamp")
        assert 0 < calls <= 2 * instant_columns * (n + n), calls

    @pytest.mark.parametrize(("tolerance_days", "matches"), [(2, True), (1, False)])
    def test_timedelta_tolerance_on_dates(
        self, tolerance_days: int, matches: bool, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        left = adapter.from_arrow(pa.table({"k": [1], "t": pa.array([date(2025, 6, 10)], pa.date32()), "lv": [1]}))
        right = adapter.from_arrow(pa.table({"k": [1], "t": pa.array([date(2025, 6, 8)], pa.date32()), "rv": [7]}))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=timedelta(days=tolerance_days))
        result = adapter.rows(
            merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        )
        assert [_norm(r["rv"]) for r in result] == [7 if matches else None]

    def test_case_only_output_collision_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        left = _frame(adapter, [{"id": 1, "ts": 10, "val": 100}])
        right = _frame(adapter, [{"id": 1, "ts": 8, "Val": 7}])
        engine = merge_engine
        cfg = AsOfJoinConfig(left_time_column="ts", right_time_column="ts", direction="backward")
        with pytest.raises(ValueError, match="rename"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("id",)), Index(("id",)), cfg))

    @pytest.mark.parametrize("bad_side", ["left", "right"])
    @pytest.mark.parametrize("key_kind", ["by", "time"])
    def test_case_mismatched_key_raises(
        self, key_kind: str, bad_side: str, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        left = _frame(adapter, [{"id": 1, "ts": 10, "val": 100}])
        right = _frame(adapter, [{"id": 1, "ts": 8, "rv": 7}])
        engine = merge_engine
        left_by, right_by, left_t, right_t = "id", "id", "ts", "ts"
        if key_kind == "by":
            left_by, right_by = ("ID", "id") if bad_side == "left" else ("id", "ID")
            bad = "ID"
        else:
            left_t, right_t = ("TS", "ts") if bad_side == "left" else ("ts", "TS")
            bad = "TS"
        cfg = AsOfJoinConfig(left_time_column=left_t, right_time_column=right_t, direction="backward")
        with pytest.raises(ValueError, match=bad):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index((left_by,)), Index((right_by,)), cfg))

    @pytest.mark.parametrize("helper", ["_mloda_lid", "_MLODA_RN", "_mloda_rn", "_MLODA_LID"])
    def test_left_column_named_like_helper_is_safe(
        self, helper: str, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        hv = [1, 1, 1] if "lid" in helper.lower() else [111, 222, 333]
        left = _frame(
            adapter,
            [{"id": 1, "ts": 10, helper: hv[0]}, {"id": 1, "ts": 20, helper: hv[1]}, {"id": 2, "ts": 5, helper: hv[2]}],
        )
        right = _frame(adapter, [{"id": 1, "ts": 8, "rv": 100}, {"id": 1, "ts": 15, "rv": 200}])
        engine = merge_engine
        cfg = AsOfJoinConfig(left_time_column="ts", right_time_column="ts", direction="backward")
        result = adapter.rows(
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("id",)), Index(("id",)), cfg))
        )
        rows = sorted(result, key=lambda r: (r["id"], r["ts"]))
        assert [r[helper] for r in rows] == hv
        assert [_norm(r["rv"]) for r in rows] == [100, 200, None]

    @pytest.mark.parametrize("kind", ["naive", "plus2", "date"])
    def test_temporal_result_keeps_arrow_types_and_chains(
        self, kind: str, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        """The as-of result keeps arrow types (zone, date, int32) so a second as-of join runs on it."""
        t_type: pa.DataType
        rt_type: pa.DataType
        if kind == "date":
            t_type, rt_type = pa.date32(), pa.timestamp("us")
            base: Any = date(2025, 6, 10)
            gap1, gap2 = timedelta(days=2), timedelta(days=1)
            rt_value: Any = datetime(2025, 1, 2, 3, 4, 5)
        else:
            t_type = pa.timestamp("us") if kind == "naive" else _TS_PLUS2
            rt_type = _TS_UTC
            tzinfo = None if kind == "naive" else UTC
            base = datetime(2025, 6, 1, 8, 0, 0, tzinfo=tzinfo)
            gap1, gap2 = timedelta(hours=1), timedelta(minutes=30)
            rt_value = datetime(2025, 1, 2, 3, 4, 5, tzinfo=UTC)

        left = adapter.from_arrow(
            pa.table(
                {
                    "k": ["a", "b"],
                    "t": pa.array([base, base], t_type),
                    "n": pa.array([1, 2], pa.int32()),
                }
            )
        )
        right = adapter.from_arrow(
            pa.table(
                {
                    "k": ["a"],
                    "t": pa.array([base - gap1], t_type),
                    "rt": pa.array([rt_value], rt_type),
                    "rv": [7],
                }
            )
        )
        third = adapter.from_arrow(pa.table({"k": ["a"], "t": pa.array([base - gap2], t_type), "tv": [99]}))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        by = Index(("k",))

        result = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, by, by, cfg))
        table = result.to_arrow_table()
        assert table.schema.field("t").type == t_type
        assert table.schema.field("n").type == pa.int32()
        assert table.schema.field("rt").type == rt_type
        rows = sorted(table.to_pylist(), key=lambda r: r["k"])
        assert [r["rv"] for r in rows] == [7, None]
        assert [r["n"] for r in rows] == [1, 2]
        assert [r["rt"] for r in rows] == [rt_value, None]

        chained_table = merge_engine.merge(result, third, make_merge_link(JoinType.ASOF, by, by, cfg)).to_arrow_table()
        assert chained_table.schema.field("t").type == t_type
        chained = sorted(chained_table.to_pylist(), key=lambda r: r["k"])
        assert [r["tv"] for r in chained] == [99, None]

    def test_coerced_iso_text_is_julianday_so_number_tolerance_is_days(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        """Coerced ISO text becomes julianday numbers: tolerance=1 matches a gap of 1 day, not 2 days."""
        left = _frame(adapter, [{"k": "a", "t": "2025-06-03", "lv": 1}, {"k": "a", "t": "2025-06-04", "lv": 2}])
        right = _frame(adapter, [{"k": "a", "t": "2025-06-02", "rv": 7}])
        cfg = AsOfJoinConfig(
            left_time_column="t", right_time_column="t", direction="backward", tolerance=1, coerce_time_columns=True
        )
        by = Index(("k",))

        rows = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, by, by, cfg)).to_arrow_table().to_pylist()

        assert [r["rv"] for r in sorted(rows, key=lambda r: r["lv"])] == [7, None]

    def test_coerce_on_unhinted_views_keeps_value_inferred_types(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        """Computed view columns have no hints, so coercion must not turn them into PRAGMA-guessed strings."""
        conn = adapter.connection
        conn.execute("CREATE TEMP TABLE unhinted_l_tbl (k TEXT, t TEXT, n INTEGER)")
        conn.execute("INSERT INTO unhinted_l_tbl VALUES ('a', '2025-06-01T08:00:00', 1)")
        conn.execute("CREATE TEMP TABLE unhinted_r_tbl (k TEXT, t TEXT, rv INTEGER)")
        conn.execute("INSERT INTO unhinted_r_tbl VALUES ('a', '2025-06-01T07:00:00', 7)")
        conn.execute("CREATE TEMP VIEW unhinted_l_view AS SELECT k, t, n + 0 AS n FROM unhinted_l_tbl")
        conn.execute("CREATE TEMP VIEW unhinted_r_view AS SELECT k, t, rv * 1 AS rv FROM unhinted_r_tbl")
        left = SqliteRelation(conn, "unhinted_l_view", _is_view=True)
        right = SqliteRelation(conn, "unhinted_r_view", _is_view=True)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", coerce_time_columns=True)
        by = Index(("k",))

        table = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, by, by, cfg)).to_arrow_table()

        assert table.schema.field("n").type == pa.int64()
        assert table.schema.field("rv").type == pa.int64()
        assert table.to_pylist()[0]["n"] == 1
        assert table.to_pylist()[0]["rv"] == 7

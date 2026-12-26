"""
Tests for DuckDBMergeEngine.merge_asof (point-in-time / as-of join).

Consumes the shared AsofMergeEngineSuite. Preserves the DuckDB-specific
test that 'nearest' direction raises ValueError.
"""

from typing import Any

import pytest

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, _norm, make_merge_link
from mloda._testing.framework_adapter import DuckDBAdapter, FrameworkAdapter
from mloda.provider import Cause
from mloda.user import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_merge_engine import DuckDBMergeEngine
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_relation import DuckdbRelation

import logging

logger = logging.getLogger(__name__)

try:
    import duckdb
    import pyarrow as pa
except ImportError:
    logger.warning("DuckDB or PyArrow is not installed. Some tests will be skipped.")
    duckdb = None  # type: ignore[assignment]
    pa = None  # type: ignore[assignment, unused-ignore]

IS_DUCKDB_1X = duckdb is not None and duckdb.__version__.startswith("1.")


def _frame(adapter: FrameworkAdapter, rows: list[dict[str, Any]]) -> Any:
    return adapter.from_arrow(pa.Table.from_pylist(rows))


class TestDuckDBAsofMergeEngine(AsofMergeEngineSuite):
    """Unit tests for DuckDBMergeEngine.merge_asof."""

    adapter_class = DuckDBAdapter
    unsupported_cases = (
        {"asof_untyped_timestamp": (Cause.BACKEND, "DuckDB 1.x types an all-null column as INTEGER")}
        if IS_DUCKDB_1X
        else {}
    )

    @pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed")
    @pytest.mark.parametrize(
        ("left_t", "right_t"),
        [
            pytest.param(
                ["2025-03-09T02:30:00", "2025-03-09T04:00:00"],
                ["2025-03-09T01:30:00", "2025-03-09T03:30:00"],
                id="wall_across_the_new_york_gap",
            ),
            pytest.param(["2025-03-09", "2025-03-11"], ["2025-03-08", "2025-03-10"], id="date"),
            pytest.param(
                ["2025-03-09T12:00:00+02:00", "2025-03-09T13:00:00+02:00"],
                ["2025-03-09T09:30:00Z", "2025-03-09T10:30:00Z"],
                id="instant_offsets",
            ),
        ],
    )
    def test_coerce_under_a_non_utc_session_zone_keeps_the_text_and_the_order(
        self, non_utc_connection: Any, left_t: list[str], right_t: list[str]
    ) -> None:
        """The session zone changes neither the parsed order nor the text kept in the result."""
        left = DuckdbRelation.from_arrow(non_utc_connection, pa.table({"k": ["a", "a"], "t": left_t, "lv": [1, 2]}))
        right = DuckdbRelation.from_arrow(
            non_utc_connection, pa.table({"k": ["a", "a"], "t": right_t, "rv": [1.0, 2.0]})
        )
        cfg = AsOfJoinConfig(
            left_time_column="t", right_time_column="t", direction="backward", coerce_time_columns=True
        )

        result = DuckDBMergeEngine(non_utc_connection).merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )
        rows = sorted(result.to_arrow_table().to_pylist(), key=lambda r: r["lv"])

        assert [r["rv"] for r in rows] == [1.0, 2.0]
        assert [r["t"] for r in rows] == left_t
        assert set(rows[0]) == {"k", "t", "lv", "rv"}

    @pytest.mark.skipif(duckdb is None, reason="DuckDB is not installed")
    def test_nearest_raises_value_error(self) -> None:
        """Vector F: DuckDB native ASOF cannot express 'nearest' in v1 -> ValueError."""
        import duckdb as _duckdb  # noqa: PLC0415

        conn = _duckdb.connect()
        left = DuckdbRelation.from_arrow(conn, pa.Table.from_pydict({"k": [1], "t": [10], "lv": [100]}))
        right = DuckdbRelation.from_arrow(conn, pa.Table.from_pydict({"k": [1], "t": [8], "rv": [7]}))

        engine = DuckDBMergeEngine(conn)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest")
        with pytest.raises(ValueError):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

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

    def test_left_column_named_like_right_rename_helper_is_safe(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        left = _frame(adapter, [{"id": 1, "ts": 10, "_mloda_r_val": 5}, {"id": 1, "ts": 20, "_mloda_r_val": 6}])
        right = _frame(adapter, [{"id": 1, "ts": 8, "val": 100}, {"id": 1, "ts": 15, "val": 200}])
        engine = merge_engine
        cfg = AsOfJoinConfig(left_time_column="ts", right_time_column="ts", direction="backward")
        result = adapter.rows(
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("id",)), Index(("id",)), cfg))
        )
        rows = sorted(result, key=lambda r: r["ts"])
        assert [r["_mloda_r_val"] for r in rows] == [5, 6]
        assert [_norm(r["val"]) for r in rows] == [100, 200]

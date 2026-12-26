"""
Tests for PyArrowMergeEngine as-of join (point-in-time / as-of join).

Consumes the shared AsofMergeEngineSuite.
"""

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, make_merge_link
from mloda.provider import Cause, TimeValueError
from mloda._testing.framework_adapter import FrameworkAdapter, PyArrowAdapter
from mloda.user import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_merge_engine import PyArrowMergeEngine
from tests.test_plugins.compute_framework.base_implementations.pyarrow.test_pyarrow_merge_engine import (
    _named_rows,
    _table_rows,
)

import logging

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]


class TestPyArrowAsofMergeEngine(AsofMergeEngineSuite):
    """Unit tests for PyArrowMergeEngine as-of join."""

    adapter_class = PyArrowAdapter
    switched_off = {
        "test_allow_exact_matches_false": Cause.BACKEND,
        "test_timedelta_tolerance_duration": Cause.BACKEND,
    }

    @pytest.mark.skip(reason="Acero cannot join on a duration key, see test_duration_time_column_raises_clear_error")
    def test_timedelta_tolerance_duration(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

    def test_nearest_direction(self) -> None:
        """Vector F: native PyArrow Acero (Table.join_asof) cannot express 'nearest' -> ValueError.

        Acero's asof join only supports a directional (forward/backward) tolerance match;
        a symmetric 'nearest' search is not available, so it must be rejected like the SQL engines.
        """
        left = pa.Table.from_pydict({"k": [1], "t": [10], "lv": [100]})
        right = pa.Table.from_pydict({"k": [1, 1], "t": [8, 15], "rv": ["A", "B"]})

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest")
        with pytest.raises(ValueError, match="PyArrowMergeEngine"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_allow_exact_matches_false(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        """Override Vector C: Acero's asof match range always includes exact matches.

        Native PyArrow ``Table.join_asof`` performs an inclusive tolerance comparison, so
        there is no way to exclude an exact-time match. ``allow_exact_matches=False`` must
        therefore be rejected with a ValueError rather than silently returning the exact row.
        """
        left = pa.Table.from_pydict({"k": [1], "t": [10], "lv": [100]})
        right = pa.Table.from_pydict({"k": [1, 1], "t": [10, 5], "rv": [99, 1]})

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(
            left_time_column="t",
            right_time_column="t",
            direction="backward",
            allow_exact_matches=False,
        )
        with pytest.raises(ValueError, match="PyArrowMergeEngine"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    @staticmethod
    def _timedelta_join(arrow_type: Any, right: Any, lefts: list[Any], tolerance: timedelta) -> list[Any]:
        """rv per left row (ordered by lv) of a backward join with a timedelta tolerance."""
        left_table = pa.table({"k": [1] * len(lefts), "t": pa.array(lefts, arrow_type), "lv": list(range(len(lefts)))})
        right_table = pa.table({"k": [1], "t": pa.array([right], arrow_type), "rv": [7]})
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=tolerance)
        index = Index(("k",))
        result = PyArrowMergeEngine().merge(left_table, right_table, make_merge_link(JoinType.ASOF, index, index, cfg))
        return [row["rv"] for row in sorted(result.to_pylist(), key=lambda r: r["lv"])]

    @pytest.mark.parametrize("unit", ["s", "ms", "ns"])
    def test_timedelta_tolerance_is_converted_per_timestamp_unit(self, unit: str) -> None:
        t0 = datetime(2021, 1, 1, 0, 0, 8)
        lefts = [t0 + timedelta(seconds=2), t0 + timedelta(seconds=92)]
        assert self._timedelta_join(pa.timestamp(unit), t0, lefts, timedelta(seconds=5)) == [7, None]

    def test_timedelta_tolerance_is_floored_to_the_timestamp_unit(self) -> None:
        """1500 ms on a seconds column is 1 s: a gap of 1 s matches, a gap of 2 s does not."""
        t0 = datetime(2021, 1, 1, 0, 0, 8)
        lefts = [t0 + timedelta(seconds=1), t0 + timedelta(seconds=2)]
        assert self._timedelta_join(pa.timestamp("s"), t0, lefts, timedelta(milliseconds=1500)) == [7, None]

    def test_timedelta_tolerance_is_converted_on_dates(self) -> None:
        lefts = [date(2025, 6, 10), date(2025, 9, 8)]
        assert self._timedelta_join(pa.date64(), date(2025, 6, 8), lefts, timedelta(days=5)) == [7, None]

    def test_timedelta_tolerance_is_floored_to_whole_days_on_dates(self) -> None:
        """2.5 days on a date column is 2 days: a gap of 2 days matches, a gap of 3 days does not."""
        lefts = [date(2025, 6, 10), date(2025, 6, 11)]
        assert self._timedelta_join(pa.date32(), date(2025, 6, 8), lefts, timedelta(days=2, hours=12)) == [7, None]

    def test_duration_time_column_raises_clear_error(self) -> None:
        """Acero cannot join on a duration key: raise a ValueError naming it, not Acero's ArrowInvalid."""
        left = pa.table({"k": [1], "t": pa.array([timedelta(seconds=10)], pa.duration("us")), "lv": [1]})
        right = pa.table({"k": [1], "t": pa.array([timedelta(seconds=8)], pa.duration("us")), "rv": [7]})
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=timedelta(seconds=5))
        index = Index(("k",))

        with pytest.raises(ValueError, match="(?i)duration"):
            PyArrowMergeEngine().merge(left, right, make_merge_link(JoinType.ASOF, index, index, cfg))

    @pytest.mark.parametrize("arrow_type", [pa.time32("s"), pa.time64("us")], ids=["time32", "time64"])
    def test_time_of_day_keys_raise(self, arrow_type: Any) -> None:
        left = pa.table({"k": [1], "t": pa.array([time(1, 0, 10)], arrow_type), "lv": [1]})
        right = pa.table({"k": [1], "t": pa.array([time(1, 0, 8)], arrow_type), "rv": [7]})
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        index = Index(("k",))

        with pytest.raises(TimeValueError, match="time of day"):
            PyArrowMergeEngine().merge(left, right, make_merge_link(JoinType.ASOF, index, index, cfg))

    def test_tolerance_float_rejected(self) -> None:
        """A non-integer float tolerance on float columns cannot be an Acero integer span -> ValueError."""
        left = pa.Table.from_pydict({"k": [1], "t": [10.0], "lv": [100]})
        right = pa.Table.from_pydict({"k": [1, 1], "t": [8.0, 15.0], "rv": ["A", "B"]})

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(
            left_time_column="t",
            right_time_column="t",
            direction="backward",
            tolerance=5.5,
        )
        with pytest.raises(ValueError, match="PyArrowMergeEngine"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_tolerance_float_integer_valued_accepted(self) -> None:
        """A NumPy integer scalar tolerance must be accepted and behave like the int."""
        left = pa.Table.from_pydict({"k": [1], "t": [10], "lv": [100]})
        right = pa.Table.from_pydict({"k": [1, 1], "t": [8, 15], "rv": ["A", "B"]})

        engine = PyArrowMergeEngine()
        tolerance: Any = np.int64(5)
        cfg = AsOfJoinConfig(
            left_time_column="t",
            right_time_column="t",
            direction="backward",
            tolerance=tolerance,
        )
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        rows = result.to_pylist()
        assert len(rows) == 1
        assert rows[0]["rv"] == "A"

    def test_unbounded_tolerance_extreme_int64_no_overflow(self) -> None:
        """Unbounded tolerance on extreme int64 on-keys (forward) must not raise OverflowError."""
        left = pa.Table.from_pydict({"k": [1], "t": pa.array([-(2**62)], pa.int64()), "lv": [1]})
        right = pa.Table.from_pydict({"k": [1], "t": pa.array([2**62], pa.int64()), "rv": [5]})

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="forward")
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        rows = result.to_pylist()
        assert len(rows) == 1
        assert rows[0]["lv"] == 1

    def test_asof_preserves_nested_and_join_asof_rejected_payload_types(self) -> None:
        """List, decimal and dictionary-encoded non-key columns must survive an as-of join."""
        left = pa.Table.from_pydict(
            {
                "k": [1, 1],
                "t": [3, 10],
                "ls": pa.array([["a"], []], type=pa.list_(pa.string())),
            }
        )
        right = pa.Table.from_pydict(
            {
                "k": [1],
                "t": [5],
                "rs": pa.array([["x", "y"]], type=pa.list_(pa.string())),
                "rd": pa.array([Decimal("1.25")], type=pa.decimal128(5, 2)),
                "rc": pa.array(["c"]).dictionary_encode(),
            }
        )

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

        assert set(result.column_names) == {"k", "t", "ls", "rs", "rd", "rc"}
        assert result.schema.field("ls").type == pa.list_(pa.string())
        assert result.schema.field("rs").type == pa.list_(pa.string())
        assert result.schema.field("rd").type == pa.decimal128(5, 2)
        assert result.schema.field("rc").type == pa.dictionary(pa.int32(), pa.string())

        rows = sorted(result.to_pylist(), key=lambda r: r["t"])
        assert rows[0]["t"] == 3
        assert rows[0]["ls"] == ["a"]
        assert rows[0]["rs"] is None
        assert rows[0]["rd"] is None
        assert rows[0]["rc"] is None

        assert rows[1]["t"] == 10
        assert rows[1]["ls"] == []
        assert rows[1]["rs"] == ["x", "y"]
        assert rows[1]["rd"] == Decimal("1.25")
        assert rows[1]["rc"] == "c"

    @pytest.mark.parametrize("right_rows", [1, 0], ids=["matched", "empty_right"])
    def test_colliding_right_value_column_dropped(self, right_rows: int) -> None:
        """A right VALUE column colliding with a left column is dropped; the left column survives."""
        left = pa.Table.from_pydict({"k": [1, 1], "t": [20, 10], "lv": [200, 100], "shared": ["L2", "L1"]})
        right = pa.Table.from_pydict({"k": [1], "t": [5], "rv": ["X"], "shared": ["R"]}).slice(0, right_rows)

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

        matched = "X" if right_rows else None
        assert result.column_names.count("shared") == 1
        assert result.to_pylist() == [
            {"k": 1, "t": 10, "lv": 100, "shared": "L1", "rv": matched},
            {"k": 1, "t": 20, "lv": 200, "shared": "L2", "rv": matched},
        ]

    @pytest.mark.parametrize("coerce", [False, True], ids=["ordered_time", "coerced_text_time"])
    @pytest.mark.parametrize("repeated_side", ["left", "right"])
    def test_repeated_value_column_keeps_its_values(self, repeated_side: str, coerce: bool) -> None:
        """A column name one side holds twice keeps both columns' values."""
        lt, rt = ("lt", "rt") if coerce else ("t", "t")
        left_times: list[Any] = ["2021-01-01T00:00:03", "2021-01-01T00:00:10"] if coerce else [3, 10]
        right_time: Any = "2021-01-01T00:00:05" if coerce else 5
        notes = ["note", "note"]
        left_names, left_columns = ["k", lt], [[1, 1], left_times]
        right_names, right_columns = ["k", rt], [[1], [right_time]]
        if repeated_side == "left":
            left_names += notes
            left_columns += [["l1", "l2"], ["m1", "m2"]]
            right_names += ["rv"]
            right_columns += [["x"]]
        else:
            left_names += ["lv"]
            left_columns += [["l1", "l2"]]
            right_names += notes
            right_columns += [["r1"], ["s1"]]
        left = pa.table(left_columns, names=left_names)
        right = pa.table(right_columns, names=right_names)

        cfg = AsOfJoinConfig(left_time_column=lt, right_time_column=rt, coerce_time_columns=coerce)
        index = Index(("k",))
        result = PyArrowMergeEngine().merge(left, right, make_merge_link(JoinType.ASOF, index, index, cfg))

        names = left_names + right_names[2:]
        unmatched = [column[0] for column in left_columns] + [None] * (len(right_names) - 2)
        matched = [column[1] for column in left_columns] + [column[0] for column in right_columns[2:]]
        if coerce:
            names.append(rt)
            unmatched.append(None)
            matched.append(right_time)
        assert _table_rows(result) == _named_rows(names, [unmatched, matched])

    @pytest.mark.parametrize(
        "repeated_side, column, coerce",
        [
            ("left", "k", False),
            ("right", "rk", False),
            ("left", "t", False),
            ("right", "rt", False),
            ("left", "t", True),
        ],
        ids=["by_key_left", "by_key_right", "time_left", "time_right", "coerced_text_time_left"],
    )
    def test_repeated_join_column_raises(self, repeated_side: str, column: str, coerce: bool) -> None:
        """A by-key or time column that one side holds twice is rejected by name."""
        time_value: Any = "2021-01-01T00:00:05" if coerce else 5
        values = {"k": 1, "rk": 1, "t": time_value, "rt": time_value}
        left_names, right_names = ["k", "t"], ["rk", "rt"]
        (left_names if repeated_side == "left" else right_names).append(column)
        left = pa.table([[values[name]] for name in left_names], names=left_names)
        right = pa.table([[values[name]] for name in right_names], names=right_names)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="rt", coerce_time_columns=coerce)
        link = make_merge_link(JoinType.ASOF, Index(("k",)), Index(("rk",)), cfg)

        with pytest.raises(ValueError) as excinfo:
            PyArrowMergeEngine().merge(left, right, link)

        assert str(excinfo.value) == (
            f"Cannot join on column '{column}': it occurs more than once in the {repeated_side} data; "
            "rename or drop one. Left index: ('k',), right index: ('rk',)."
        )

    def test_asof_tz_aware_left_naive_right_raises(self) -> None:
        """Cross-side timezone guard: a tz-AWARE left time column joined against a tz-NAIVE right
        time column must raise a clear ValueError mentioning timezone, BEFORE Acero surfaces its
        low-level on-key type-mismatch error.
        """
        left = pa.Table.from_pydict(
            {
                "k": [1, 1],
                "t": pa.array(
                    [
                        datetime(2021, 1, 1, 0, 0, 10, tzinfo=UTC),
                        datetime(2021, 1, 1, 0, 0, 20, tzinfo=UTC),
                    ],
                    type=pa.timestamp("us", tz="UTC"),
                ),
                "lv": [1, 2],
            }
        )
        right = pa.Table.from_pydict(
            {
                "k": [1],
                "t": pa.array([datetime(2021, 1, 1, 0, 0, 8)], type=pa.timestamp("us")),
                "rv": ["A"],
            }
        )

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        with pytest.raises(ValueError, match=r"(?i)time[ -]?zone"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_differing_string_key_carry(self) -> None:
        """Differing-name string by-keys (lk vs rk) survive via the carry column."""
        left = pa.Table.from_pydict({"lk": ["a"], "lt": [10], "lv": [100]})
        right = pa.Table.from_pydict({"rk": ["a"], "rt": [5], "rv": ["X"]})

        engine = PyArrowMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", direction="backward")
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("lk",)), Index(("rk",)), cfg))
        rows = result.to_pylist()
        assert len(rows) == 1
        assert "lk" in result.column_names
        assert "rk" in result.column_names
        assert rows[0]["lk"] == "a"
        assert rows[0]["rk"] == "a"
        assert rows[0]["rv"] == "X"

    def test_null_typed_key_and_time_columns_stay_null_typed(self) -> None:
        empty = pa.array([], type=pa.null())
        left = pa.table({"k": empty, "t": empty, "lv": pa.array([], type=pa.int64())})
        right = pa.table({"k": empty, "t": empty, "rv": pa.array([], type=pa.int64())})
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")

        result = PyArrowMergeEngine().merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )

        assert result.num_rows == 0
        assert result.schema.field("k").type == pa.null()
        assert result.schema.field("t").type == pa.null()

    def test_zero_row_right_keeps_view_payload_and_column_order(self) -> None:
        """An empty right side keeps a string_view left payload and the column order of a matched join."""
        left = pa.table({"k": [1, 1], "t": [10, 20], "lv": pa.array(["a", "b"], pa.string_view())})
        right = pa.table({"k": [1], "rt": [5], "rv": [7]})
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="rt")
        link = make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)

        matched = PyArrowMergeEngine().merge(left, right, link)
        result = PyArrowMergeEngine().merge(left, right.slice(0, 0), link)

        assert result.schema.field("lv").type == pa.string_view()
        assert result.column("lv").to_pylist() == ["a", "b"]
        assert result.column_names == matched.column_names

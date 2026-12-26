"""
Tests for PythonDictMergeEngine.merge_asof (point-in-time / as-of join).

Consumes the shared AsofMergeEngineSuite. PythonDict's native format is a columnar dict.
"""

from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, PythonDictAdapter
from mloda.provider import Cause
from mloda.user import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_merge_engine import (
    PythonDictMergeEngine,
)

import logging

logger = logging.getLogger(__name__)

try:
    import pyarrow as pa
except ImportError:
    logger.warning("PyArrow is not installed. Some tests will be skipped.")
    pa = None  # type: ignore[assignment, unused-ignore]


class TestPythonDictAsofMergeEngine(AsofMergeEngineSuite):
    """Unit tests for PythonDictMergeEngine.merge_asof."""

    adapter_class = PythonDictAdapter
    switched_off = {"test_repeated_asof_column_raises": Cause.BACKEND}

    def test_nearest_direction(self) -> None:
        """Vector F: PythonDict supports 'nearest' -> closer right row (t=8, gap 2) matched."""
        left = {"k": [1], "t": [10], "lv": [100]}
        right = {"k": [1, 1], "t": [8, 15], "rv": ["A", "B"]}

        engine = PythonDictMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest")
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

        assert len(result["rv"]) == 1
        assert result["rv"][0] == "A"

    def test_nearest_across_the_dst_repeated_hour_picks_the_closer_instant(self) -> None:
        """Berlin 02:00 CET is 30 min after 02:30 CEST and 40 min before 02:40 CET: the earlier instant wins."""
        berlin = ZoneInfo("Europe/Berlin")
        left = {"k": [1], "t": [datetime(2025, 10, 26, 1, 0, tzinfo=UTC).astimezone(berlin)], "lv": [1]}
        right_times = [datetime(2025, 10, 26, 0, 30, tzinfo=UTC), datetime(2025, 10, 26, 1, 40, tzinfo=UTC)]
        right = {"k": [1, 1], "t": [t.astimezone(berlin) for t in right_times], "rv": [8, 9]}
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="nearest")

        result = PythonDictMergeEngine().merge(
            left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )

        assert result["rv"] == [8]

    @pytest.mark.parametrize(
        "left,right,expected",
        [
            pytest.param(
                {"k": [], "t": [], "lv": []},
                {"k": [1], "t": [5], "rv": ["A"]},
                {"k": [], "t": [], "lv": [], "rv": []},
                id="empty_left",
            ),
            pytest.param(
                {"k": [1, 2], "t": [10, 11], "lv": [100, 200]},
                {"k": [], "t": [], "rv": []},
                {"k": [1, 2], "t": [10, 11], "lv": [100, 200], "rv": [None, None]},
                id="empty_right",
            ),
            pytest.param(
                {"k": [1, 2], "t": [None, None], "lv": [100, 200]},
                {"k": [1], "t": [5], "rv": ["A"]},
                {"k": [1, 2], "t": [None, None], "lv": [100, 200], "rv": [None, None]},
                id="all_none_left_time",
            ),
            pytest.param(
                {"k": [1, 2], "t": [10, 11], "lv": [100, 200]},
                {"k": [1], "t": [None], "rv": ["A"]},
                {"k": [1, 2], "t": [10, 11], "lv": [100, 200], "rv": [None, None]},
                id="all_none_right_time",
            ),
            pytest.param(
                {},
                {"k": [1], "t": [5], "rv": ["A"]},
                {"k": [], "t": [], "rv": []},
                id="schemaless_left",
            ),
            pytest.param(
                {"k": [1, 2], "t": [10, 11], "lv": [100, 200]},
                {},
                {"k": [1, 2], "t": [10, 11], "lv": [100, 200]},
                id="schemaless_right",
            ),
        ],
    )
    @pytest.mark.parametrize("tolerance", [None, 0, 5])
    def test_empty_and_all_none_inputs(
        self,
        left: dict[str, list[Any]],
        right: dict[str, list[Any]],
        expected: dict[str, list[Any]],
        tolerance: int | None,
    ) -> None:
        engine = PythonDictMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=tolerance)
        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        assert result == expected

    def test_mixed_time_column_raises_value_error(self) -> None:
        """A heterogeneous time column (int then str) is not orderable. The guard must scan all
        non-null values, not just the first, and raise a clear ValueError naming the column
        instead of letting a raw comparison TypeError surface later."""
        left = {"k": ["a", "a"], "t": [1, "2025-06-01"], "lv": [1, 2]}
        right = {"k": ["a"], "t": [1], "rv": [1.0]}

        engine = PythonDictMergeEngine()
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")
        with pytest.raises(ValueError, match=r"'t'.*(datetime|numeric)"):
            engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

    def test_tie_breaks_ascending_and_is_order_independent(self) -> None:
        """
        Tie determinism: two right rows share the identical boundary timestamp within a
        by-key. The winner must be the row whose right non-key column values sort ASCENDING
        (smallest wins), matching the sqlite backend fix (fc805f0), and the result must be
        INDEPENDENT of right-input ordering.

        Left {k:1, t:10, lv:1}; two right rows tie at t=10 (== left t, backward, allow_exact
        default True): {k:1, t:10, rv:5} and {k:1, t:10, rv:2}. Expected exactly one row with
        rv==2 regardless of which order the tied right rows are supplied in.
        """
        left = {"k": [1], "t": [10], "lv": [1]}
        right_a = {"k": [1, 1], "t": [10, 10], "rv": [5, 2]}
        right_b = {"k": [1, 1], "t": [10, 10], "rv": [2, 5]}

        cfg = AsOfJoinConfig(
            left_time_column="t",
            right_time_column="t",
            direction="backward",
            allow_exact_matches=True,
        )

        result_a = PythonDictMergeEngine().merge(
            left, right_a, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )
        assert len(result_a["rv"]) == 1
        assert result_a["rv"][0] == 2

        # Order-independence: reversed right input must yield the identical winner.
        result_b = PythonDictMergeEngine().merge(
            left, right_b, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg)
        )
        assert len(result_b["rv"]) == 1
        assert result_b["rv"][0] == 2

    @pytest.mark.skip(reason="A Python dict cannot hold duplicate column names")
    def test_repeated_asof_column_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

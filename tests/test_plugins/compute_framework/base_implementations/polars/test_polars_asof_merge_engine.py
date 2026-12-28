"""
Tests for PolarsMergeEngine / PolarsLazyMergeEngine merge_asof (as-of join).

Two hosts: one for the eager PolarsMergeEngine (pl.DataFrame), one for the
lazy PolarsLazyMergeEngine (pl.LazyFrame).
"""

from datetime import UTC, datetime, time, timedelta
from typing import Any

import pytest

from mloda._testing.compute_framework.merge_suite import AsofMergeEngineSuite, make_merge_link
from mloda._testing.framework_adapter import FrameworkAdapter, PolarsAdapter, PolarsLazyAdapter
from mloda.provider import Cause, TimeValueError
from mloda.user import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType

import logging

logger = logging.getLogger(__name__)

try:
    import polars as pl
except ImportError:
    logger.warning("Polars is not installed. Some tests will be skipped.")
    pl = None  # type: ignore


def _tz_aware_left_naive_right() -> tuple[Any, Any]:
    """(tz-AWARE left, tz-NAIVE right) polars frames for the cross-side as-of tz guard."""
    left = pl.DataFrame(
        {
            "k": [1, 1],
            "t": [
                datetime(2021, 1, 1, 0, 0, 10, tzinfo=UTC),
                datetime(2021, 1, 1, 0, 0, 20, tzinfo=UTC),
            ],
            "lv": [1, 2],
        }
    )
    right = pl.DataFrame({"k": [1], "t": [datetime(2021, 1, 1, 0, 0, 8)], "rv": [7.0]})
    return left, right


def _both_tz_aware() -> tuple[Any, Any]:
    """Both-aware (same tz) polars frames for the false-positive guard."""
    left = pl.DataFrame(
        {
            "k": [1, 1],
            "t": [
                datetime(2021, 1, 1, 0, 0, 10, tzinfo=UTC),
                datetime(2021, 1, 1, 0, 0, 20, tzinfo=UTC),
            ],
            "lv": [1, 2],
        }
    )
    right = pl.DataFrame({"k": [1], "t": [datetime(2021, 1, 1, 0, 0, 8, tzinfo=UTC)], "rv": [7.0]})
    return left, right


class _PolarsAsofChecks:
    """As-of timezone guard, time-of-day and Null-typed column tests shared by the eager and lazy polars hosts."""

    @staticmethod
    def _as_framework(adapter: FrameworkAdapter, left: Any, right: Any) -> tuple[Any, Any]:
        return adapter.from_arrow(left.to_arrow()), adapter.from_arrow(right.to_arrow())

    def test_asof_tz_aware_left_naive_right_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        left, right = self._as_framework(adapter, *_tz_aware_left_naive_right())
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        with pytest.raises(ValueError, match=r"(?i)time[ -]?zone"):
            result = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
            adapter.rows(result)

    def test_asof_time_of_day_keys_raise(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        left = pl.DataFrame({"k": [1], "t": [time(1, 0, 10)], "lv": [1]}, schema_overrides={"t": pl.Time})
        right = pl.DataFrame({"k": [1], "t": [time(1, 0, 8)], "rv": [7.0]}, schema_overrides={"t": pl.Time})
        left, right = self._as_framework(adapter, left, right)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        with pytest.raises(TimeValueError, match="time of day"):
            result = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
            adapter.rows(result)

    def test_asof_both_tz_aware_succeeds(self, adapter: FrameworkAdapter, merge_engine: Any) -> None:
        left, right = self._as_framework(adapter, *_both_tz_aware())
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", direction="backward")
        result = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))
        rows = {row["lv"]: row["rv"] for row in adapter.rows(result)}
        assert rows[1] == 7.0
        assert rows[2] == 7.0

    def test_asof_null_typed_key_and_time_columns_stay_null_typed(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        empty = pl.Series([], dtype=pl.Null)
        left = pl.DataFrame({"k": empty, "t": empty, "lv": pl.Series([], dtype=pl.Int64)})
        right = pl.DataFrame({"k": empty, "t": empty, "rv": pl.Series([], dtype=pl.Int64)})
        left, right = self._as_framework(adapter, left, right)
        for tolerance in (None, timedelta(days=1)):
            cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=tolerance)
            result = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

            assert adapter.rows(result) == []
            assert adapter.column_type(result, "k") == pl.Null
            assert adapter.column_type(result, "t") == pl.Null

    def test_asof_left_payload_named_like_null_typed_right_time_keeps_its_type(
        self, adapter: FrameworkAdapter, merge_engine: Any
    ) -> None:
        empty = pl.Series([], dtype=pl.Null)
        left = pl.DataFrame({"k": empty, "t": empty, "rt": pl.Series([], dtype=pl.Int64)})
        right = pl.DataFrame({"k": empty, "rt": empty, "rv": pl.Series([], dtype=pl.Int64)})
        left, right = self._as_framework(adapter, left, right)
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="rt")
        result = merge_engine.merge(left, right, make_merge_link(JoinType.ASOF, Index(("k",)), Index(("k",)), cfg))

        assert adapter.rows(result) == []
        assert adapter.column_type(result, "t") == pl.Null
        assert adapter.column_type(result, "rt") == pl.Int64


class TestPolarsAsofMergeEngine(_PolarsAsofChecks, AsofMergeEngineSuite):
    """Unit tests for the eager PolarsMergeEngine.merge_asof."""

    adapter_class = PolarsAdapter
    switched_off = {"test_repeated_asof_column_raises": Cause.BACKEND}

    @pytest.mark.skip(reason="Polars cannot hold duplicate column names")
    def test_repeated_asof_column_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...


class TestPolarsLazyAsofMergeEngine(_PolarsAsofChecks, AsofMergeEngineSuite):
    """Unit tests for the lazy PolarsLazyMergeEngine.merge_asof."""

    adapter_class = PolarsLazyAdapter
    switched_off = {"test_repeated_asof_column_raises": Cause.BACKEND}

    @pytest.mark.skip(reason="Polars cannot hold duplicate column names")
    def test_repeated_asof_column_raises(self, adapter: FrameworkAdapter, merge_engine: Any) -> None: ...

"""Lazy two-sided column-semantics seam (issue #594)."""

from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics
from mloda.provider import BaseMergeEngine
from mloda.user import Index

_CALLS: list[tuple[Any, str]] = []


def _recording_classifier(data: Any, column: str) -> ColumnSemantics | None:
    _CALLS.append((data, column))
    return ColumnSemantics(ColumnKind.TEXT)


class _RecordingMergeEngine(BaseMergeEngine):
    column_classifier = _recording_classifier


class TestLazyTwoSidedColumnSemantics:
    def test_left_non_temporal_short_circuits_right(self) -> None:
        _CALLS.clear()
        engine = _RecordingMergeEngine()
        left_index = Index(("lk",))
        right_index = Index(("rk",))

        engine._validate_equi_join_time_columns("left", "right", left_index, right_index)

        assert _CALLS == [("left", "lk")]

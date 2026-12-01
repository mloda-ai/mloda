"""Tests for the shared reference-time validator on TimeReferenceMixin.

A reference column must be a point in time: an instant, a wall time or a date.
"""

from __future__ import annotations

from typing import Any

import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeValueError,
)
from mloda_plugins.feature_group.experimental.time_reference_mixin import TimeReferenceMixin


def _validator() -> Any:
    """Return the shared validator classmethod."""
    return getattr(TimeReferenceMixin, "_validate_reference_time_column")


class TestValidateReferenceTimeColumn:
    """Unit-level tests for the shared reference-time contract validator."""

    def test_validate_reference_time_column_exists(self) -> None:
        assert hasattr(TimeReferenceMixin, "_validate_reference_time_column")

    @pytest.mark.parametrize("kind", [ColumnKind.INSTANT, ColumnKind.WALL_TIME, ColumnKind.DATE], ids=lambda k: k.name)
    def test_accepts_point_in_time_kinds(self, kind: ColumnKind) -> None:
        _validator()(ColumnSemantics(kind), "reference_time")

    @pytest.mark.parametrize(
        "kind",
        [
            ColumnKind.DURATION,
            ColumnKind.TIME_OF_DAY,
            ColumnKind.TEXT,
            ColumnKind.NUMBER,
            ColumnKind.BOOLEAN,
            ColumnKind.OTHER,
        ],
        ids=lambda k: k.name,
    )
    def test_rejects_other_kinds(self, kind: ColumnKind) -> None:
        with pytest.raises(TimeValueError, match="reference_time"):
            _validator()(ColumnSemantics(kind), "reference_time")

    def test_rejects_unknown_semantics(self) -> None:
        with pytest.raises(TimeValueError, match="reference_time"):
            _validator()(None, "reference_time")

    def test_message_names_the_accepted_kinds(self) -> None:
        with pytest.raises(TimeValueError, match=r"point in time \(instant, wall time or date\)"):
            _validator()(ColumnSemantics(ColumnKind.TEXT), "reference_time")

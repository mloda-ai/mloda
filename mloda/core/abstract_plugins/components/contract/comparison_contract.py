"""Cross-engine comparison contract (epic #518, Phase 0)."""

from dataclasses import dataclass
from datetime import UTC, tzinfo
from enum import Enum


class SemanticDimension(Enum):
    """Semantic dimensions a column may need to satisfy for comparison."""

    ORDERED = "ordered"
    TEMPORAL = "temporal"


@dataclass(frozen=True)
class ColumnSemantics:
    """Observed semantics of a single column.

    ``is_ordered``: the column's type (for python_dict, the Python type of every non-null value) is a
    quantity type such as a number, a date, a datetime or a duration; bool does not count. Text is
    never ordered, also when every value parses as ISO-8601; such a column can still be
    ``is_temporal``. It does not promise that the engine's as-of join accepts every ordered column.
    """

    is_ordered: bool
    is_temporal: bool
    is_tz_aware: bool = False
    tz: str | None = None

    def __post_init__(self) -> None:
        if self.tz is not None:
            object.__setattr__(self, "is_tz_aware", True)


def zone_name(tz: tzinfo) -> str:
    """Name of a tzinfo: IANA key, "UTC", a fixed offset as +HH:MM, else str(tz)."""
    key = getattr(tz, "key", None) or getattr(tz, "zone", None)
    if isinstance(key, str):
        return key
    if tz is UTC:
        return "UTC"
    offset = tz.utcoffset(None)
    if offset is not None:
        total = int(offset.total_seconds())
        if total == 0 and tz.tzname(None) == "UTC":
            return "UTC"
        sign = "+" if total >= 0 else "-"
        hours, mins = divmod(abs(total) // 60, 60)
        return f"{sign}{hours:02d}:{mins:02d}"
    return str(tz)


@dataclass(frozen=True)
class ComparisonContract:
    """Contract that columns must satisfy to be compared or joined."""

    required: frozenset[SemanticDimension]

    def validate(self, semantics: ColumnSemantics, column: str, side: str = "") -> None:
        label = f"{side} " if side else ""

        if SemanticDimension.ORDERED in self.required and not semantics.is_ordered:
            raise ValueError(f"Column '{column}' {label}must be ordered.")
        if SemanticDimension.TEMPORAL in self.required and not semantics.is_temporal:
            raise ValueError(f"Column '{column}' {label}must be temporal.")

    def require_compatible(
        self, left: ColumnSemantics, right: ColumnSemantics, left_column: str, right_column: str
    ) -> None:
        if not (left.is_temporal and right.is_temporal):
            return

        if left.is_tz_aware != right.is_tz_aware:
            raise ValueError(f"Columns '{left_column}' and '{right_column}' have incompatible timezone awareness.")

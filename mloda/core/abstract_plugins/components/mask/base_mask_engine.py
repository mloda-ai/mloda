from abc import ABC, abstractmethod
from typing import Any, ClassVar

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnClassifier,
    ColumnKind,
    ComparisonContract,
)
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.contract.time_value import (
    TimeKind,
    _is_nat,
    bound_semantics,
    day_bound_for,
    is_numpy_day,
    time_kind,
)
from mloda.core.abstract_plugins.components.mask.null_or_nan import is_null_or_nan, split_null_or_nan

_BOUND_KINDS = frozenset({TimeKind.INSTANT, TimeKind.WALL_TIME, TimeKind.DATE})


class BaseMaskEngine(ABC):
    """Abstract engine for building boolean masks over tabular data.

    Each compute framework provides a subclass implementing these primitives
    and wires it via ComputeFramework.mask_engine().
    A null or NaN row never matches (a mask holds False there) unless the call targets them, as
    ``equal`` and ``is_in`` with a gap do. A gap (None, NaN, pd.NA, NaT) counts as None; as an ordered
    bound it raises ValueError. A date, datetime or NaT bound on a text column raises TimeValueError.
    SQL conditions yield NULL, which WHERE and CASE WHEN treat as no match.
    ``data`` is the frame or relation being masked, never None.
    """

    column_classifier: ClassVar[ColumnClassifier | None] = None

    @classmethod
    @abstractmethod
    def supported_data_type(cls) -> type[Any]:
        """Return the data container type this engine handles (e.g. pa.Table, pd.DataFrame)."""
        ...

    @classmethod
    @abstractmethod
    def all_true(cls, data: Any) -> Any:
        """Return an all-True mask matching data's row count, boolean-typed even at zero rows."""
        ...

    @classmethod
    @abstractmethod
    def combine(cls, mask1: Any, mask2: Any) -> Any:
        """Combine two masks with logical AND."""
        ...

    @classmethod
    @abstractmethod
    def equal(cls, data: Any, column: str, value: Any) -> Any:
        """Return a boolean mask where data[column] == value; a gap matches null/NaN rows."""
        ...

    @classmethod
    @abstractmethod
    def greater_equal(cls, data: Any, column: str, value: Any) -> Any:
        """Return a boolean mask where data[column] >= value."""
        ...

    @classmethod
    @abstractmethod
    def less_equal(cls, data: Any, column: str, value: Any) -> Any:
        """Return a boolean mask where data[column] <= value."""
        ...

    @classmethod
    @abstractmethod
    def less_than(cls, data: Any, column: str, value: Any) -> Any:
        """Return a boolean mask where data[column] < value."""
        ...

    @classmethod
    @abstractmethod
    def greater_than(cls, data: Any, column: str, value: Any) -> Any:
        """Return a boolean mask where data[column] > value."""
        ...

    @classmethod
    @abstractmethod
    def is_in(cls, data: Any, column: str, values: Any) -> Any:
        """Boolean mask of data[column] in values (list/tuple/set/frozenset, else TypeError); empty matches
        nothing, a gap in values matches null/NaN rows."""
        ...

    @classmethod
    def _require_data(cls, data: Any, method: str) -> None:
        """Raise TypeError if data is None, naming the caller method and expected type."""
        if data is None:
            type_name = cls.supported_data_type().__name__
            raise TypeError(f"{cls.__name__}.{method} needs the {type_name} being masked as data, got None")

    @classmethod
    def _require_bound_awareness(cls, data: Any, column: str, *bounds: Any) -> None:
        """Raise TimeValueError for a temporal bound on a text column, or on an awareness or kind mismatch."""
        selected = [b for b in bounds if time_kind(b) in _BOUND_KINDS]
        has_nat = any(_is_nat(b) for b in bounds)
        if not (selected or has_nat) or data is None or cls.column_classifier is None:
            return
        col_sem = cls.column_classifier(data, column)
        if col_sem is None:
            return
        if col_sem.kind is ColumnKind.TEXT:
            raise TimeValueError(
                f"Column {column!r} holds text, which does not compare with a date, datetime or NaT mask bound. "
                "Give it a date or timestamp type, or parse it to one first."
            )
        if not col_sem.is_point_in_time:
            return
        contract = ComparisonContract(required=frozenset())
        for bound in selected:
            contract.require_compatible(col_sem, bound_semantics(bound, col_sem.kind), column, "mask bound")

    @classmethod
    def _bound_column_kind(cls, data: Any, column: str) -> ColumnKind | None:
        """Kind of the column a day-unit numpy bound is converted for; None when it has no semantics."""
        if cls.column_classifier is None:
            return None
        col_sem = cls.column_classifier(data, column)
        return None if col_sem is None else col_sem.kind

    @classmethod
    def _comparable_bounds(cls, data: Any, column: str, *bounds: Any) -> tuple[Any, ...]:
        """Check the bounds' awareness, reject a gap, then turn a day-unit numpy bound into what the column compares."""
        cls._require_bound_awareness(data, column, *bounds)
        for bound in bounds:
            if is_null_or_nan(bound):
                raise ValueError(f"Column {column!r}: a gap bound {bound!r} cannot order rows; use equal or is_in.")
        if (
            data is None
            or cls.column_classifier is None
            or not any(is_numpy_day(b) and time_kind(b) is not None for b in bounds)
        ):
            return bounds
        kind = cls._bound_column_kind(data, column)
        return tuple(day_bound_for(b, kind) for b in bounds)

    @classmethod
    def _split_gaps(cls, data: Any, column: str, *values: Any) -> tuple[list[Any], bool]:
        """Text-check the raw values, then return the comparable present ones and whether a gap was present."""
        cls._require_bound_awareness(data, column, *values)
        present, has_gap = split_null_or_nan(values)
        return list(cls._comparable_bounds(data, column, *present)), has_gap

    # -- Convenience methods (concrete, built from primitives above) ----------

    @classmethod
    def between(
        cls,
        data: Any,
        column: str,
        min_value: Any,
        max_value: Any,
        *,
        min_exclusive: bool = False,
        max_exclusive: bool = False,
    ) -> Any:
        """Return a boolean mask where data[column] is between min_value and max_value."""
        lo = cls.greater_than(data, column, min_value) if min_exclusive else cls.greater_equal(data, column, min_value)
        hi = cls.less_than(data, column, max_value) if max_exclusive else cls.less_equal(data, column, max_value)
        return cls.combine(lo, hi)

    @classmethod
    def all_of(cls, data: Any, masks: list[Any]) -> Any:
        """Combine a list of masks with logical AND. Returns all-True mask if list is empty."""
        if len(masks) == 0:
            return cls.all_true(data)
        out = masks[0]
        for m in masks[1:]:
            out = cls.combine(out, m)
        return out

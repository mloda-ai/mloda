from abc import ABC
from copy import copy
from dataclasses import replace
from typing import Any, ClassVar

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnClassifier,
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
    TimeValueError,
    _REMOVED_HOOKS,
    classify,
)
from mloda.core.abstract_plugins.components.contract.time_value import (
    TimeKind,
    bound_semantics,
    datetime_bounds,
    day_bound_for,
    is_numpy_day,
    _is_foreign,
    _is_nat,
    _read_iso,
    time_kind,
)
from mloda.core.filter.single_filter import SingleFilter

_BOUND_KEYS = frozenset({"value", "values", "min", "max"})
TEMPORAL_GUARD_FILTER_TYPES = frozenset({"range", "min", "max", "equal", "categorical_inclusion"})


def _is_date_bound(bound: Any) -> bool:
    return time_kind(bound) is TimeKind.DATE or is_numpy_day(bound)


def _has_numpy_day(value: Any) -> bool:
    return isinstance(value, (tuple, frozenset)) and any(is_numpy_day(v) for v in value)


def _day_bound(value: Any, kind: ColumnKind | None) -> Any:
    if isinstance(value, (tuple, frozenset)):
        return type(value)(_day_bound(v, kind) for v in value)
    if kind in (ColumnKind.DATE, ColumnKind.WALL_TIME, ColumnKind.INSTANT) and is_numpy_day(value) and value != value:
        return None
    return day_bound_for(value, kind)


def _has_text(value: Any) -> bool:
    return isinstance(value, str) or (isinstance(value, (tuple, frozenset)) and any(_has_text(v) for v in value))


def _parse_text(value: Any, column: str) -> Any:
    if isinstance(value, str):
        parsed = _read_iso(value)
        if isinstance(parsed, TimeValueError):
            raise TimeValueError(f"Column '{column}' bound: {parsed}")
        return parsed
    if isinstance(value, (tuple, frozenset)):
        return type(value)(_parse_text(v, column) for v in value)
    return value


class BaseFilterEngine(ABC):
    column_classifier: ClassVar[ColumnClassifier | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for hook in _REMOVED_HOOKS:
            if hasattr(cls, hook):
                raise TypeError(f"{cls.__name__} defines '{hook}', which was removed; set column_classifier instead.")
        if hasattr(cls, "text_rejects_temporal_bounds"):
            raise TypeError(
                f"{cls.__name__} defines 'text_rejects_temporal_bounds', which was removed; "
                "a date or datetime bound on a text column always raises TimeValueError."
            )

    @classmethod
    def _classify(cls, data: Any, column: str) -> ColumnSemantics | None:
        return classify(cls.column_classifier, cls.__name__, data, column)

    @classmethod
    def final_filters(cls) -> bool:
        """This function should return True if the filters should be applied after the feature calculation."""
        return False

    @classmethod
    def apply_filters(cls, data: Any, features: Any) -> Any:
        return cls.apply_single_filters(data, features)

    @classmethod
    def applicable_filters(cls, features: Any) -> list[SingleFilter]:
        """Return the filters that apply_filters will actually process.

        A filter is applicable when its column name appears in features.get_all_names() or is a requested part column.
        This method is the single source of truth for that decision; both the filter
        engine and the pre-elimination validator in ComputeFramework use it.
        """
        # Call-time import: feature_set imports this module at module level.
        from mloda.core.abstract_plugins.components.feature_set import FeatureSet

        if features.filters is None:
            return []
        all_names = set(features.get_all_names())
        if isinstance(features, FeatureSet):
            # A filter on a declared output part names its column, which no feature carries as its own name.
            all_names.update(
                f"{feature.name}~{part}" for feature in features.features for part in feature.requested_parts
            )
        return [sf for sf in features.filters if sf.filter_feature.name in all_names]

    @classmethod
    def apply_single_filters(cls, data: Any, features: Any) -> Any:
        """This function should be used to apply filters to the data if filters are applied one by one."""
        for single_filter in cls.applicable_filters(features):
            data = cls.do_filter(data, single_filter)

        return data

    @classmethod
    def do_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        if filter_feature.filter_type is None:
            raise ValueError(f"Filter type evaluates to None {filter_feature.filter_feature.name}.")

        if filter_feature.filter_type in TEMPORAL_GUARD_FILTER_TYPES:
            filter_feature = cls._prepared_filter(data, filter_feature)
            cls._validate_temporal_filter_bounds(data, filter_feature)

        if filter_feature.filter_type == "range":
            return cls.do_range_filter(data, filter_feature)
        elif filter_feature.filter_type == "min":
            return cls.do_min_filter(data, filter_feature)
        elif filter_feature.filter_type == "max":
            return cls.do_max_filter(data, filter_feature)
        elif filter_feature.filter_type == "equal":
            return cls.do_equal_filter(data, filter_feature)
        elif filter_feature.filter_type == "regex":
            return cls.do_regex_filter(data, filter_feature)
        elif filter_feature.filter_type == "categorical_inclusion":
            return cls.do_categorical_inclusion_filter(data, filter_feature)
        else:
            return cls.do_custom_filter(data, filter_feature)

    @classmethod
    def do_range_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError

    @classmethod
    def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError

    @classmethod
    def do_max_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name

        # Check if this is a complex parameter with max/max_exclusive or a simple one with value
        has_max = filter_feature.parameter.max_value is not None
        has_value = filter_feature.parameter.value is not None

        if has_max:
            # Complex parameter - use get_min_max_operator
            min_parameter, max_parameter, max_operator = cls.get_min_max_operator(filter_feature)

            if min_parameter is not None:
                raise ValueError(
                    f"Filter parameter {filter_feature.parameter} not supported as max filter: {filter_feature.name}"
                )

            if max_parameter is None:
                raise ValueError(
                    f"Filter parameter {filter_feature.parameter} is None although expected: {filter_feature.name}"
                )

            if max_operator is True:
                return cls._apply_max_exclusive_filter(data, column_name, max_parameter)
            return cls._apply_max_inclusive_filter(data, column_name, max_parameter)
        elif has_value:
            # Simple parameter - extract the value
            value = filter_feature.parameter.value
            if value is None:
                raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")
            return cls._apply_max_inclusive_filter(data, column_name, value)
        else:
            raise ValueError(f"No valid filter parameter found in {filter_feature.parameter}")

    @classmethod
    def _apply_max_exclusive_filter(cls, data: Any, column_name: str, threshold: Any) -> Any:
        """Keep rows where column_name < threshold."""
        raise NotImplementedError

    @classmethod
    def _apply_max_inclusive_filter(cls, data: Any, column_name: str, threshold: Any) -> Any:
        """Keep rows where column_name <= threshold."""
        raise NotImplementedError

    @classmethod
    def do_equal_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError

    @classmethod
    def do_regex_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError

    @classmethod
    def do_categorical_inclusion_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError

    @classmethod
    def do_custom_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError

    @classmethod
    def _prepared_filter(cls, data: Any, filter_feature: SingleFilter) -> SingleFilter:
        """Parse ISO text bounds on a temporal column, then convert day-unit numpy bounds for the column's kind."""
        raw = filter_feature.parameter._raw
        if cls.column_classifier is not None and any(k in _BOUND_KEYS and _has_text(v) for k, v in raw):
            col_sem = cls._classify(data, filter_feature.name)
            if col_sem is not None and col_sem.kind in (ColumnKind.DATE, ColumnKind.WALL_TIME, ColumnKind.INSTANT):
                parsed = copy(filter_feature)
                parsed.parameter = replace(
                    filter_feature.parameter,
                    _raw=tuple((k, _parse_text(v, filter_feature.name) if k in _BOUND_KEYS else v) for k, v in raw),
                )
                filter_feature = parsed
        return cls._day_bounds_for_column(data, filter_feature)

    @classmethod
    def _day_bounds_for_column(cls, data: Any, filter_feature: SingleFilter) -> SingleFilter:
        """A day-unit numpy bound becomes a date on a date column or a naive midnight on a naive timestamp column."""
        raw = filter_feature.parameter._raw
        if cls.column_classifier is None or not any(is_numpy_day(v) or _has_numpy_day(v) for _, v in raw):
            return filter_feature
        col_sem = cls._classify(data, filter_feature.name)
        kind = None if col_sem is None else col_sem.kind
        converted = copy(filter_feature)
        converted.parameter = replace(filter_feature.parameter, _raw=tuple((k, _day_bound(v, kind)) for k, v in raw))
        return converted

    @staticmethod
    def _bound_candidates(filter_feature: SingleFilter) -> list[Any]:
        param = filter_feature.parameter
        return [param.value, param.min_value, param.max_value, *(param.values or [])]

    @classmethod
    def _validate_temporal_filter_bounds(cls, data: Any, filter_feature: SingleFilter) -> None:
        """Guard that instant and wall-time filter bounds match the column's tz-awareness; needs a column_classifier."""
        candidates = cls._bound_candidates(filter_feature)
        bounds = datetime_bounds(candidates)
        date_bounds = [b for b in candidates if _is_date_bound(b) and b == b]
        if cls.column_classifier is None:
            bounds = [b for b in bounds if not _is_date_bound(b)]
        else:
            bounds = [b for b in bounds if not _is_date_bound(b)] + date_bounds
        has_nat = cls.column_classifier is not None and any(
            _is_nat(b) and not _is_foreign(b, "numpy", "timedelta64") for b in candidates
        )
        if not bounds and not has_nat:
            return

        column = filter_feature.name
        col_sem = cls._classify(data, column)
        if col_sem is None:
            return
        if col_sem.kind is ColumnKind.TEXT:
            raise TimeValueError(
                f"Filter column {column!r} holds text, which does not compare with a date, datetime or NaT bound. "
                "Parse the column to a date or datetime first (for a CSV file, set the date_format option)."
            )
        contract = ComparisonContract(required=frozenset())
        for bound in bounds:
            contract.require_compatible(col_sem, bound_semantics(bound, col_sem.kind), column, "filter bound")

    @classmethod
    def get_min_max_operator(cls, filter_feature: SingleFilter) -> Any:
        """Convenience method to get min, max, and max operator from filter parameters"""

        min_parameter = filter_feature.parameter.min_value
        max_parameter = filter_feature.parameter.max_value
        is_max_exclusive = filter_feature.parameter.max_exclusive

        return min_parameter, max_parameter, is_max_exclusive

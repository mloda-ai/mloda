from abc import ABC
from copy import copy
from dataclasses import replace
from typing import Any, ClassVar, cast

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnClassifier,
    ColumnKind,
    ColumnSemantics,
    ComparisonContract,
    _REMOVED_HOOKS,
    classify,
)
from mloda.core.abstract_plugins.components.contract.time_value import TimeKind, time_kind
from mloda.core.filter.single_filter import SingleFilter

TEMPORAL_GUARD_FILTER_TYPES = frozenset({"range", "min", "max", "equal", "categorical_inclusion"})


def _is_date_bound(bound: Any) -> bool:
    if time_kind(bound) is TimeKind.DATE:
        return True
    return (
        type(bound).__module__ == "numpy" and type(bound).__name__ == "datetime64" and bound.dtype.str.endswith("[D]")
    )


def _is_numpy_day(bound: Any) -> bool:
    return time_kind(bound) is not TimeKind.DATE and _is_date_bound(bound)


def _has_numpy_day(value: Any) -> bool:
    return isinstance(value, (tuple, frozenset)) and any(_is_numpy_day(v) for v in value)


def _midnight(value: Any) -> Any:
    if _is_numpy_day(value):
        return value.astype("datetime64[us]").item()
    if isinstance(value, (tuple, frozenset)):
        return type(value)(_midnight(v) for v in value)
    return value


class BaseFilterEngine(ABC):
    column_classifier: ClassVar[ColumnClassifier | None] = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for hook in _REMOVED_HOOKS:
            if hook in vars(cls):
                raise TypeError(f"{cls.__name__} defines '{hook}', which was removed; set column_classifier instead.")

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
            cls._validate_temporal_filter_bounds(data, filter_feature)
            filter_feature = cls._day_bounds_as_midnight(data, filter_feature)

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
    def _day_bounds_as_midnight(cls, data: Any, filter_feature: SingleFilter) -> SingleFilter:
        """On a timestamp column, a day-unit numpy bound becomes a naive midnight datetime."""
        raw = filter_feature.parameter._raw
        if cls.column_classifier is None or not any(_is_numpy_day(v) or _has_numpy_day(v) for _, v in raw):
            return filter_feature
        col_sem = cls._classify(data, filter_feature.name)
        if col_sem is None or col_sem.kind not in (ColumnKind.WALL_TIME, ColumnKind.INSTANT):
            return filter_feature
        converted = copy(filter_feature)
        converted.parameter = replace(filter_feature.parameter, _raw=tuple((k, _midnight(v)) for k, v in raw))
        return converted

    @staticmethod
    def _datetime_bounds(filter_feature: SingleFilter) -> list[Any]:
        param = filter_feature.parameter
        candidates = [param.value, param.min_value, param.max_value, *(param.values or [])]
        # NaT never equals itself; skip it.
        return [b for b in candidates if time_kind(b) in (TimeKind.INSTANT, TimeKind.WALL_TIME) and b == b]

    @classmethod
    def _validate_temporal_filter_bounds(cls, data: Any, filter_feature: SingleFilter) -> None:
        """Guard that instant and wall-time filter bounds match the column's tz-awareness; needs a column_classifier."""
        datetime_bounds = cls._datetime_bounds(filter_feature)
        param = filter_feature.parameter
        candidates = [param.value, param.min_value, param.max_value, *(param.values or [])]
        date_bounds = [b for b in candidates if _is_date_bound(b) and b == b]
        if cls.column_classifier is None:
            datetime_bounds = [b for b in datetime_bounds if not _is_date_bound(b)]
        else:
            datetime_bounds = [b for b in datetime_bounds if not _is_date_bound(b)] + date_bounds
        if not datetime_bounds:
            return

        column = filter_feature.name
        col_sem = cls._classify(data, column)
        if col_sem is None:
            return
        contract = ComparisonContract(required=frozenset())
        for bound in datetime_bounds:
            if _is_date_bound(bound) and time_kind(bound) is not TimeKind.DATE:
                kind = TimeKind.DATE if col_sem.kind is ColumnKind.DATE else TimeKind.WALL_TIME
            else:
                kind = TimeKind.DATE if _is_date_bound(bound) else cast(TimeKind, time_kind(bound))
            contract.require_compatible(
                col_sem, ColumnSemantics(ColumnKind.from_time_kind(kind)), column, "filter bound"
            )

    @staticmethod
    def _bound_semantics(bound: Any) -> ColumnSemantics:
        kind = time_kind(bound)
        assert kind is not None
        return ColumnSemantics(ColumnKind.from_time_kind(kind))

    @classmethod
    def get_min_max_operator(cls, filter_feature: SingleFilter) -> Any:
        """Convenience method to get min, max, and max operator from filter parameters"""

        min_parameter = filter_feature.parameter.min_value
        max_parameter = filter_feature.parameter.max_value
        is_max_exclusive = filter_feature.parameter.max_exclusive

        return min_parameter, max_parameter, is_max_exclusive

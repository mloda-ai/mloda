from abc import abstractmethod
from typing import Any

from mloda.provider import BaseFilterEngine
from mloda.core.abstract_plugins.components.mask.null_or_nan import split_null_or_nan
from mloda.user import SingleFilter

from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    null_or_nan_condition,
    quote_ident,
)


class SqlBaseFilterEngine(BaseFilterEngine):
    """Shared SQL condition-building logic for SQL-based filter engines.

    Column names are quoted via ``quote_ident``. Filter values use ``?``
    placeholders, passed as params to the relation's ``filter()`` method.
    How those params are bound depends on the backend: PEP 249 native
    parameterization where supported, ``inline_params`` fallback otherwise.

    Subclasses must implement:
    - _build_regex_condition(column_name, value): Build regex SQL for the specific dialect
    A dialect whose float columns can store NaN overrides _nan_condition().
    """

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def _nan_condition(cls, data: Any, column: str) -> str | None:
        """Return a SQL condition true when column holds NaN, or None if the dialect cannot."""
        return None

    @classmethod
    def _null_or_nan_condition(cls, data: Any, column: str) -> str:
        return null_or_nan_condition(quote_ident(column), cls._nan_condition(data, column))

    @classmethod
    def _comparison_operands(cls, data: Any, column: str, *bounds: Any) -> tuple[str, str]:
        """SQL expressions for the column and for a bound parameter, compared by range/equality/IN."""
        return quote_ident(column), "?"

    @classmethod
    def _apply_filter(cls, data: Any, condition: str, params: tuple[Any, ...] = ()) -> Any:
        return data.filter(condition, params)

    @classmethod
    @abstractmethod
    def _build_regex_condition(cls, column_name: str, value: str) -> tuple[str, tuple[Any, ...]]:
        raise NotImplementedError

    @classmethod
    def do_range_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        min_parameter, max_parameter, max_operator = cls.get_min_max_operator(filter_feature)

        if min_parameter is None or max_parameter is None:
            raise ValueError(f"Filter parameter {filter_feature.parameter} not supported")

        col, param = cls._comparison_operands(data, filter_feature.name, min_parameter, max_parameter)
        max_op = "<" if max_operator is True else "<="
        condition = f"{col} >= {param} AND {col} {max_op} {param}"

        return cls._apply_filter(data, condition, (min_parameter, max_parameter))

    @classmethod
    def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name
        value = filter_feature.parameter.value

        if value is None:
            raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")

        col, param = cls._comparison_operands(data, column_name, value)
        condition = f"{col} >= {param}"
        nan_cond = cls._nan_condition(data, column_name)
        if nan_cond is not None:
            condition = f"(({condition}) AND NOT {nan_cond})"
        return cls._apply_filter(data, condition, (value,))

    @classmethod
    def _apply_max_exclusive_filter(cls, data: Any, column_name: str, threshold: Any) -> Any:
        col, param = cls._comparison_operands(data, column_name, threshold)
        condition = f"{col} < {param}"
        return cls._apply_filter(data, condition, (threshold,))

    @classmethod
    def _apply_max_inclusive_filter(cls, data: Any, column_name: str, threshold: Any) -> Any:
        col, param = cls._comparison_operands(data, column_name, threshold)
        condition = f"{col} <= {param}"
        return cls._apply_filter(data, condition, (threshold,))

    @classmethod
    def do_equal_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name
        value = filter_feature.parameter.value

        if value is None:
            raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")

        col, param = cls._comparison_operands(data, column_name, value)
        condition = f"{col} = {param}"
        return cls._apply_filter(data, condition, (value,))

    @classmethod
    def do_regex_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name
        value = filter_feature.parameter.value

        if value is None:
            raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")

        condition, params = cls._build_regex_condition(column_name, value)
        return cls._apply_filter(data, condition, params)

    @classmethod
    def _inclusion_condition(cls, col: str, param: str, present: list[Any]) -> str:
        placeholders = ", ".join(param for _ in present)
        return f"{col} IN ({placeholders})"

    @classmethod
    def do_categorical_inclusion_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        column_name = filter_feature.name
        values = filter_feature.parameter.values

        if values is None:
            raise ValueError(f"Filter parameter 'values' not found in {filter_feature.parameter}")

        present, has_null_or_nan = split_null_or_nan(values)

        conditions: list[str] = []
        params: list[Any] = []
        if present:
            col, param = cls._comparison_operands(data, column_name, *present)
            conditions.append(cls._inclusion_condition(col, param, present))
            params.extend(present)
        if has_null_or_nan:
            conditions.append(cls._null_or_nan_condition(data, column_name))

        condition = " OR ".join(conditions) if conditions else "1 = 0"
        return cls._apply_filter(data, condition, tuple(params))

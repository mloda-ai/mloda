from abc import abstractmethod
from datetime import date
from decimal import Decimal
from typing import Any

from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.abstract_plugins.components.utils import require_value_collection
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    null_or_nan_condition,
    quote_ident,
    quote_value,
    require_exact_columns,
)


class SqlBaseMaskEngine(BaseMaskEngine):
    """SQL-native mask engine that returns SQL condition strings.

    Instead of fetching data into Python, this engine builds SQL WHERE-clause
    fragments that can be embedded in CASE WHEN expressions or other SQL
    constructs by downstream consumers.

    Subclasses must implement supported_data_type() for their specific relation type.
    A dialect whose float columns can store NaN overrides _nan_condition().
    """

    @classmethod
    @abstractmethod
    def supported_data_type(cls) -> type[Any]: ...

    @classmethod
    def _nan_condition(cls, data: Any, column: str) -> str | None:
        """Return a SQL condition true when column holds NaN, or None if the dialect cannot."""
        return None

    @classmethod
    def _check_nan_data(cls, data: Any, method: str) -> None:
        """No-op hook; a dialect whose _nan_condition reads data overrides this to reject None."""
        return None

    @classmethod
    def _require_column(cls, data: Any, column: str) -> None:
        """Raise ``ValueError`` unless ``column`` is an exact entry of ``data.columns`` (None passes)."""
        if data is not None:
            require_exact_columns(data.columns, [column])

    @classmethod
    def _comparison_sql(cls, data: Any, column: str, *bounds: Any) -> tuple[str, str]:
        """Return (column expression, value template with ``{}``) used by value comparisons."""
        return quote_ident(column), "{}"

    @classmethod
    def _literal(cls, column: str, value: Any) -> str:
        """Render a bound as a SQL literal; raise TypeError naming the column when it has no rendering."""
        if not isinstance(value, (bool, int, float, Decimal, date, str)):
            raise TypeError(f"Column {column!r}: cannot render a {type(value).__name__} bound as a SQL literal.")
        return quote_value(value)

    @classmethod
    def _null_or_nan_condition(cls, data: Any, column: str) -> str:
        return null_or_nan_condition(quote_ident(column), cls._nan_condition(data, column))

    @classmethod
    def all_true(cls, data: Any) -> str:
        return "1 = 1"

    @classmethod
    def combine(cls, mask1: Any, mask2: Any) -> str:
        return f"({mask1}) AND ({mask2})"

    @classmethod
    def equal(cls, data: Any, column: str, value: Any) -> str:
        cls._require_column(data, column)
        present, has_gap = cls._split_gaps(data, column, value)
        if has_gap:
            cls._check_nan_data(data, "equal")
            return cls._null_or_nan_condition(data, column)
        (value,) = present
        col, tmpl = cls._comparison_sql(data, column, value)
        return f"{col} = {tmpl.format(cls._literal(column, value))}"

    @classmethod
    def greater_equal(cls, data: Any, column: str, value: Any) -> str:
        cls._require_column(data, column)
        (value,) = cls._comparable_bounds(data, column, value)
        col, tmpl = cls._comparison_sql(data, column, value)
        cond = f"{col} >= {tmpl.format(cls._literal(column, value))}"
        cls._check_nan_data(data, "greater_equal")
        nan_cond = cls._nan_condition(data, column)
        if nan_cond is not None:
            return f"(({cond}) AND NOT {nan_cond})"
        return cond

    @classmethod
    def less_equal(cls, data: Any, column: str, value: Any) -> str:
        cls._require_column(data, column)
        (value,) = cls._comparable_bounds(data, column, value)
        col, tmpl = cls._comparison_sql(data, column, value)
        return f"{col} <= {tmpl.format(cls._literal(column, value))}"

    @classmethod
    def less_than(cls, data: Any, column: str, value: Any) -> str:
        cls._require_column(data, column)
        (value,) = cls._comparable_bounds(data, column, value)
        col, tmpl = cls._comparison_sql(data, column, value)
        return f"{col} < {tmpl.format(cls._literal(column, value))}"

    @classmethod
    def greater_than(cls, data: Any, column: str, value: Any) -> str:
        cls._require_column(data, column)
        (value,) = cls._comparable_bounds(data, column, value)
        col, tmpl = cls._comparison_sql(data, column, value)
        cond = f"{col} > {tmpl.format(cls._literal(column, value))}"
        cls._check_nan_data(data, "greater_than")
        nan_cond = cls._nan_condition(data, column)
        if nan_cond is not None:
            return f"(({cond}) AND NOT {nan_cond})"
        return cond

    @classmethod
    def is_in(cls, data: Any, column: str, values: Any) -> str:
        cls._require_column(data, column)
        require_value_collection(values, "is_in values")
        if isinstance(values, (set, frozenset)):
            value_list = sorted(values, key=repr)
        else:
            value_list = list(values)
        present, has_null_or_nan = cls._split_gaps(data, column, *value_list)
        if not present and not has_null_or_nan:
            return "1 = 0"
        parts = []
        if present:
            col, tmpl = cls._comparison_sql(data, column, *present)
            quoted = ", ".join(tmpl.format(cls._literal(column, v)) for v in present)
            parts.append(f"{col} IN ({quoted})")
        if has_null_or_nan:
            cls._check_nan_data(data, "is_in")
            parts.append(cls._null_or_nan_condition(data, column))
        if len(parts) == 1:
            return parts[0]
        return f"({parts[0]} OR {parts[1]})"

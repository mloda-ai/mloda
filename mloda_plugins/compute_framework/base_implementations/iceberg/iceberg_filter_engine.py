from collections.abc import Sequence
from datetime import date, datetime
from functools import reduce
from typing import Any
from mloda.core.abstract_plugins.components.mask.null_or_nan import is_null_or_nan, split_null_or_nan
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda.core.filter.filter_engine import TEMPORAL_GUARD_FILTER_TYPES
from mloda.user import SingleFilter
from mloda_plugins.compute_framework.base_implementations.sql.sql_type_semantics import column_semantics_from_arrow
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_filter_engine import PyArrowFilterEngine
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_pyarrow_transformer import (
    normalize_arrow_types,
)

try:
    from pyiceberg.table import Table as IcebergTable
    from pyiceberg.expressions import (
        AlwaysTrue,
        GreaterThanOrEqual,
        LessThanOrEqual,
        EqualTo,
        And,
        Or,
        In,
        IsNull,
        IsNaN,
        Reference,
    )
    import pyarrow.compute as pc
except ImportError:
    IcebergTable: type[Any] | None = None  # type: ignore[no-redef]
    AlwaysTrue: type[Any] | None = None  # type: ignore[no-redef]
    GreaterThanOrEqual: type[Any] | None = None  # type: ignore[no-redef]
    LessThanOrEqual: type[Any] | None = None  # type: ignore[no-redef]
    EqualTo: type[Any] | None = None  # type: ignore[no-redef]
    And: type[Any] | None = None  # type: ignore[no-redef]
    Or: type[Any] | None = None  # type: ignore[no-redef]
    In: type[Any] | None = None  # type: ignore[no-redef]
    IsNull: type[Any] | None = None  # type: ignore[no-redef]
    IsNaN: type[Any] | None = None  # type: ignore[no-redef]
    Reference: type[Any] | None = None  # type: ignore[no-redef]
    pc = None

_PUSHDOWN_FILTER_TYPES = frozenset({"range", "min", "max", "equal", "categorical_inclusion"})


def scan_columns(table: Any, names: Sequence[str], row_filter: Any = None) -> Any:
    """Scan an Iceberg table to exactly `names`, a nested path (e.g. "b.c") as its own top-level column."""
    kwargs: dict[str, Any] = {"selected_fields": tuple(names)}
    if row_filter is not None:
        kwargs["row_filter"] = row_filter
    scanned = normalize_arrow_types(table.scan(**kwargs).to_arrow())

    for name in names:
        if "." in name and name not in scanned.column_names:
            root, *rest = name.split(".")
            scanned = scanned.append_column(name, pc.struct_field(scanned[root], rest))

    return scanned.select(list(names))


# Iceberg primitive type name -> Python value types pyiceberg converts to that type exactly.
# float and decimal are absent: float32 rounding can make a pushed bound stricter than PyArrow's,
# and a decimal scale mismatch fails to bind rather than filtering correctly.
_EXACT_TYPE_MATCH: dict[str, tuple[type, ...]] = {
    "int": (int,),
    "long": (int,),
    "double": (int, float),
    "string": (str,),
    "boolean": (bool,),
    "date": (date,),
    "timestamp": (datetime,),
    "timestamptz": (datetime,),
}


class IcebergFilterEngine(PyArrowFilterEngine):
    """Filters Iceberg tables by scan pushdown plus the PyArrow filters; other data via the PyArrow filters."""

    @classmethod
    def _column_semantics(cls, data: Any, column: str) -> ColumnSemantics:
        if IcebergTable is not None and isinstance(data, IcebergTable):
            from pyiceberg.io.pyarrow import schema_to_pyarrow

            return column_semantics_from_arrow(schema_to_pyarrow(data.schema().find_field(column).field_type))
        return super()._column_semantics(data, column)

    @classmethod
    def apply_filters(cls, data: Any, features: Any) -> Any:
        """Push type-exact filters into the scan, then apply every filter to the result."""
        if not isinstance(data, IcebergTable):
            return super().apply_filters(data, features)

        applicable = cls.applicable_filters(features)
        if not applicable:
            return data

        # Guard before the scan so a tz mismatch raises without I/O.
        for f in applicable:
            if f.filter_type in TEMPORAL_GUARD_FILTER_TYPES:
                cls._validate_temporal_filter_bounds(data, f)

        schema = data.schema()
        # Build pushable expressions before scanning: a malformed filter raises before the scan
        # only when it is pushable.
        expressions: list[Any] = [cls._build_iceberg_expression(f) for f in applicable if cls._is_pushable(schema, f)]
        row_filter = reduce(And, expressions, AlwaysTrue())

        feature_names = features.get_all_names()
        needed = (
            set(feature_names) | {str(f.filter_feature.name) for f in applicable} | set(features.link_index_columns)
        )
        selected = [
            name
            for name in schema.column_names
            if name in needed or any(name.startswith(f"{feature_name}~") for feature_name in feature_names)
        ]

        scanned = scan_columns(data, selected, row_filter=row_filter)

        # The PyArrow pass applies the filters Iceberg cannot push and re-checks the pushed ones.
        return super().apply_filters(scanned, features)

    @classmethod
    def _is_pushable(cls, schema: Any, filter_feature: SingleFilter) -> bool:
        """A filter is pushable when every bound's Python type converts exactly to the column's Iceberg type."""
        if filter_feature.filter_type not in _PUSHDOWN_FILTER_TYPES:
            return False

        field = schema.find_field(str(filter_feature.filter_feature.name))
        accepted = _EXACT_TYPE_MATCH.get(str(field.field_type))
        if accepted is None:
            return False

        if filter_feature.filter_type == "categorical_inclusion":
            values = filter_feature.parameter.values
            if values is None:
                # _build_iceberg_expression raises for this before the scan.
                return True
            present, _ = split_null_or_nan(values)
            bounds = present
        else:
            bounds = [
                v
                for v in (
                    filter_feature.parameter.value,
                    filter_feature.parameter.min_value,
                    filter_feature.parameter.max_value,
                )
                if v is not None
            ]

        return all(type(v) in accepted and not is_null_or_nan(v) for v in bounds)

    @classmethod
    def _build_iceberg_expression(cls, filter_feature: SingleFilter) -> Any:
        """Build an Iceberg filter expression from a SingleFilter."""
        if any(
            expr is None
            for expr in [EqualTo, And, Or, In, IsNull, IsNaN, GreaterThanOrEqual, LessThanOrEqual, Reference]
        ):
            return None

        column_name = str(filter_feature.filter_feature.name)
        filter_type = filter_feature.filter_type

        if filter_type == "equal":
            value = cls._extract_parameter_value(filter_feature, "value")
            if value is None:
                raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")
            return EqualTo(Reference(column_name), value)

        elif filter_type == "min":
            value = cls._extract_parameter_value(filter_feature, "value")
            if value is None:
                raise ValueError(f"Filter parameter 'value' not found in {filter_feature.parameter}")
            return GreaterThanOrEqual(Reference(column_name), value)

        elif filter_type == "max":
            has_max = cls._has_parameter(filter_feature, "max")
            has_value = cls._extract_parameter_value(filter_feature, "value") is not None

            if has_max:
                min_param, max_param, _ = cls.get_min_max_operator(filter_feature)
                if min_param is not None:
                    raise ValueError(
                        f"Filter parameter {filter_feature.parameter} not supported as max filter: "
                        f"{filter_feature.name}"
                    )
                # Always push the max as inclusive: pyiceberg rebinds a double bound to float32 per data
                # file after a float-to-double promotion, so a strict bound could drop rows the PyArrow
                # pass keeps. The PyArrow pass enforces exclusivity afterward.
                return LessThanOrEqual(Reference(column_name), max_param)
            elif has_value:
                value = cls._extract_parameter_value(filter_feature, "value")
                return LessThanOrEqual(Reference(column_name), value)
            else:
                raise ValueError(f"No valid filter parameter found in {filter_feature.parameter}")

        elif filter_type == "range":
            min_param, max_param, _ = cls.get_min_max_operator(filter_feature)
            if min_param is None or max_param is None:
                raise ValueError(f"Filter parameter {filter_feature.parameter} not supported")

            expr_min = GreaterThanOrEqual(Reference(column_name), min_param)
            # Always push the max as inclusive; see the comment in the "max" branch above.
            expr_max = LessThanOrEqual(Reference(column_name), max_param)
            return And(expr_min, expr_max)

        elif filter_type == "categorical_inclusion":
            values = cls._extract_parameter_value(filter_feature, "values")
            if values is None:
                raise ValueError(f"Filter parameter 'values' not found in {filter_feature.parameter}")
            present, has_null_or_nan = split_null_or_nan(values)
            ref = Reference(column_name)
            expression: Any = In(ref, set(present))
            if has_null_or_nan:
                # Mirrors PyArrow's is_null(nan_is_null=True); IsNaN binds to AlwaysFalse on non-float columns.
                expression = Or(expression, IsNull(ref), IsNaN(ref))
            return expression

        else:
            raise NotImplementedError(f"Unsupported Iceberg filter type: {filter_type!r}")

    @classmethod
    def _extract_parameter_value(cls, filter_feature: SingleFilter, param_name: str) -> Any:
        """Extract a parameter value from filter feature."""
        if param_name == "value":
            return filter_feature.parameter.value
        elif param_name == "values":
            return filter_feature.parameter.values
        elif param_name == "min":
            return filter_feature.parameter.min_value
        elif param_name == "max":
            return filter_feature.parameter.max_value
        elif param_name == "max_exclusive":
            return filter_feature.parameter.max_exclusive
        return None

    @classmethod
    def _has_parameter(cls, filter_feature: SingleFilter, param_name: str) -> bool:
        """Check if filter feature has a specific parameter."""
        value = cls._extract_parameter_value(filter_feature, param_name)
        if param_name == "max_exclusive":
            return True
        return value is not None

    @classmethod
    def do_custom_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
        raise NotImplementedError("Custom filtering is not supported for Iceberg tables")

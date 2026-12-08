from __future__ import annotations

import datetime
import decimal
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from mloda_plugins.compute_framework.base_implementations.python_dict import python_dict_type_semantics
from mloda.core.abstract_plugins.components.contract.time_value import check_time_column
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.merge.base_merge_engine import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_merge_engine import (
    PythonDictMergeEngine,
)
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.utils import safe_field
from mloda.core.filter.filter_engine import BaseFilterEngine
from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_filter_engine import (
    PythonDictFilterEngine,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_mask_engine import (
    PythonDictMaskEngine,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_utils import (
    is_nat,
    row_count,
    rows_to_columnar,
    validate_columnar_dict,
)

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.hook_context import OutputSchema


class PythonDictFramework(ComputeFramework):
    """
    PythonDict Compute Framework

    Uses a COLUMNAR ``dict[str, list[Any]]`` as the data structure for tabular data.
    This framework provides a simple, dependency-free implementation using
    native Python data structures.

    Data Structure:
        dict[str, list[Any]] - Each key is a column name, each value is that column's
        list of cell values. All value-lists share one length (= the row count). The
        schema is the set of keys, present even at zero rows.

    Example:
        {
            "col1": [1, 2],
            "col2": ["a", "b"],
        }

    ``{"a": []}`` is a valid schema-bearing zero-row frame (one known column). ``{}`` is
    the only schema-less value (zero columns).
    """

    column_classifier = python_dict_type_semantics.column_semantics

    @classmethod
    def seed_frame(cls, data: Any) -> Any:
        return dict(data)

    @classmethod
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        return {
            TemporalLimit.timestamp_units: "plain second and millisecond values carry no unit and are read at microseconds",
            TemporalLimit.nanosecond_timestamps: "plain sub-microsecond values carry no unit and are read at microseconds",
            TemporalLimit.time_of_day: "a time-of-day column is not held at its own unit or type",
            TemporalLimit.durations: "a duration column is not held at its own unit or type",
        }

    @classmethod
    def expected_data_framework(cls) -> Any:
        return dict

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        return PythonDictMergeEngine

    def select_data_by_column_names(
        self,
        data: dict[str, list[Any]],
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        if not data:
            return {}

        _selected_feature_names = self.identify_naming_convention(
            selected_feature_names,
            set(data.keys()),
            ordering=column_ordering,
            request_feature_order=request_feature_order,
        )

        # Copy the column lists so mutating the selection cannot mutate framework internals.
        return {k: list(data[k]) for k in _selected_feature_names if k in data}

    @classmethod
    def extract_column_names(cls, data: Any) -> set[str]:
        if isinstance(data, dict):
            return set(data.keys())
        # Row-wise list[dict] (still an accepted pre-transform shape): columns are the keys.
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return set(data[0].keys())
        return set()

    def _is_schemaless_empty(self, data: Any) -> bool:
        """Only the empty dict ``{}`` (zero columns) is schema-less. A zero-row but
        column-bearing frame such as ``{"a": []}`` carries a schema and is NOT schema-less.
        """
        return isinstance(data, dict) and not data

    @staticmethod
    def _column_values(data: Any, column_name: str) -> list[Any]:
        """Return the values of ``column_name`` for either columnar dict or row-wise list[dict]."""
        if isinstance(data, list):
            return [row.get(column_name) for row in data if isinstance(row, dict)]
        return data.get(column_name, [])  # type: ignore[no-any-return]

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        if not isinstance(data, dict):
            return None
        self._validate_columnar_dict(columns)
        if row_count(columns) != row_count(data):
            return None
        return {**data, **columns}

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        for value in self._column_values(data, column_name):
            if value is not None:
                return type(value).__name__
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        for val in self._column_values(data, column_name):
            if val is None or is_nat(val):
                continue
            if isinstance(val, bool):
                return DataType.BOOLEAN
            if isinstance(val, int):
                return DataType.INT64
            if isinstance(val, float):
                return DataType.DOUBLE
            if isinstance(val, str):
                return DataType.STRING
            if isinstance(val, bytes):
                return DataType.BINARY
            if isinstance(val, datetime.datetime):
                return DataType.TIMESTAMP_MICROS if val.utcoffset() is None else DataType.TIMESTAMP_MICROS_TZ
            if isinstance(val, list):
                return DataType.LIST
            if isinstance(val, datetime.date):
                return DataType.DATE
            if isinstance(val, decimal.Decimal):
                return DataType.DECIMAL
            return None
        return None

    @staticmethod
    def _row_dtypes(row: Any, names: tuple[str, ...]) -> dict[str, str]:
        """Non-None dtypes for ``names`` read off a single row; a name absent from the result stays unresolved."""
        return {name: type(value).__name__ for name in names if (value := row.get(name)) is not None}

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Row-wise list[dict] resolves every column's dtype in a single pass over rows;
        other shapes (columnar dict included) delegate to the base implementation."""
        if not (isinstance(data, list) and data and isinstance(data[0], dict)):
            return super()._output_schema(data)

        names = self._extract_column_names(data)
        if not names:
            return None

        dtypes: dict[str, str | None] = dict.fromkeys(names)
        unresolved = set(names)
        for row in data:
            if not unresolved:
                break
            pending = tuple(unresolved)

            def _read_row(row: Any = row, pending: tuple[str, ...] = pending) -> dict[str, str] | None:
                return self._row_dtypes(row, pending)

            # One safe_field call per row (not per cell): a hostile column must not force a
            # per-cell try/except for every column that would otherwise resolve cheaply.
            resolved = safe_field(_read_row, None)
            if resolved is None:
                # The batch read raised; isolate the hostile column(s) so a single bad column
                # does not also degrade this row's otherwise-readable columns.
                resolved = {}
                for name in pending:

                    def _read_cell(row: Any = row, name: str = name) -> dict[str, str] | None:
                        return self._row_dtypes(row, (name,))

                    cell_result = safe_field(_read_cell, None)
                    if cell_result is not None:
                        resolved.update(cell_result)
            for name, dtype in resolved.items():
                dtypes[name] = dtype
                unresolved.discard(name)

        return tuple((str(name), dtypes[name]) for name in sorted(names, key=str))

    @staticmethod
    def _validate_columnar_dict(data: dict[str, Any]) -> None:
        """Reject mixed time columns, then apply the shared columnar contract."""
        for name, values in data.items():
            if isinstance(values, (list, tuple)) or hasattr(values, "dtype"):
                check_time_column(values, str(name))
        validate_columnar_dict(data)

    def validate_native_data(self, data: Any) -> None:
        """Enforce the columnar contract when a dict result bypasses ``transform``.

        A scalar/mixed dict such as ``{"a": 1}`` is the expected framework type (``dict``) and
        would otherwise be stored without validation. This raises the same ``ValueError``
        ``transform`` raises for a malformed columnar dict.
        """
        if isinstance(data, dict):
            self._validate_columnar_dict(data)

    def transform(self, data: Any, feature_names: Sequence[str]) -> dict[str, list[Any]]:
        """
        Transforms data to the COLUMNAR PythonDict framework format.

        Args:
            data: Input data to transform
            feature_names: Sequence of feature names being processed

        Returns:
            dict[str, list[Any]]: Data in columnar PythonDict format

        Raises:
            ValueError: If data type is not supported
        """

        # The representational empties [] and {} normalize to the schema-less {}. None is a
        # missing return value (state A), not an empty result, and falls through to the
        # unsupported-type rejection below.
        if isinstance(data, list) and not data:
            return {}
        if isinstance(data, dict) and not data:
            return {}

        transformed_data = self.apply_compute_framework_transformer(data)
        if transformed_data is not None:
            return transformed_data  # type: ignore[no-any-return]

        if isinstance(data, dict):
            self._validate_columnar_dict(data)
            return data

        if isinstance(data, list):
            # List of row dicts -> pivot to columnar. Keys must be homogeneous across rows.
            columnar = rows_to_columnar(data)
            self._validate_columnar_dict(columnar)
            return columnar

        raise ValueError(f"Data type {type(data)} is not supported by {self.__class__.__name__}")

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        """
        Returns the filter engine for PythonDict framework.

        Returns:
            Type[BaseFilterEngine]: PythonDictFilterEngine class
        """
        return PythonDictFilterEngine

    @classmethod
    def mask_engine(cls) -> type[BaseMaskEngine]:
        return PythonDictMaskEngine

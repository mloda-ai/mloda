from collections.abc import Mapping, Sequence
from typing import Any

from mloda_plugins.compute_framework.base_implementations.pandas import pandas_type_semantics
from mloda.core.abstract_plugins.components.contract.time_value import check_time_column
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda.provider import BaseFilterEngine, BaseMaskEngine, BaseMergeEngine, ComputeFramework, OutputSchema
from mloda.user import FeatureName
from mloda_plugins.compute_framework.base_implementations.attribute_column_read import is_attribute_column_read
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_filter_engine import PandasFilterEngine
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_mask_engine import PandasMaskEngine
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_merge_engine import PandasMergeEngine

try:
    import pandas as pd
except ImportError:
    pd = None

_PANDAS_LOCAL_VARIABLE_PREFIX = "local variable"
# datetime64 s and ns count as exact TIMESTAMP_MICROS because pandas coerces them.
_PANDAS_EXACT: dict[tuple[str, int | None], DataType] = {
    ("i", 1): DataType.INT8,
    ("i", 4): DataType.INT32,
    ("i", 8): DataType.INT64,
    ("u", 1): DataType.UINT8,
    ("u", 8): DataType.UINT64,
    ("f", 4): DataType.FLOAT,
    ("f", 8): DataType.DOUBLE,
    ("b", 1): DataType.BOOLEAN,
}
_PANDAS_FOLDS: dict[tuple[str, int | None], DataType] = {
    ("i", 2): DataType.INT32,
    ("u", 2): DataType.INT32,
    ("u", 4): DataType.INT64,
    ("f", 2): DataType.FLOAT,
}


def _kind_and_size(dtype: Any) -> tuple[str, int | None]:
    numpy_dtype = getattr(dtype, "numpy_dtype", dtype)
    return getattr(numpy_dtype, "kind", ""), getattr(numpy_dtype, "itemsize", None)


def _checked_time_columns(frame: Any, names: Sequence[str] | None = None) -> Any:
    """Raise on mixed time cells in the object-dtype columns (all, or the named ones); return the frame."""
    for position, name in enumerate(frame.columns):
        if (names is None or name in names) and str(frame.dtypes.iloc[position]) == "object":
            check_time_column(frame.iloc[:, position], str(name))
    return frame


def _with_exact_dtypes(frame: Any, columns: Mapping[Any, Any]) -> Any:
    """Keep empty lists untyped (object), and ints with None nullable so no int rounds through float64."""
    for name, values in columns.items():
        if isinstance(values, (list, tuple)) and name in frame.columns:
            kinds = set(map(type, values))
            if not kinds:
                frame[name] = frame[name].astype(object)
            elif kinds == {int, type(None)}:
                ints = [v for v in values if v is not None]
                if all(-(2**63) <= v < 2**63 for v in ints):
                    dtype = "Int64"
                elif all(0 <= v < 2**64 for v in ints):
                    dtype = "UInt64"
                else:
                    dtype = "object"
                frame[name] = pd.array(values, dtype=dtype)
    return frame


def _copy_on_write() -> bool:
    """True when pandas copy on write is in force (always on pandas 3)."""
    major = int(pd.__version__.split(".")[0])
    if major >= 3:
        return True
    if major == 2:
        return pd.get_option("mode.copy_on_write") is True
    return False


class PandasDataFrame(ComputeFramework):
    INSTALL_HINT = 'pip install "mloda[pandas]"'
    column_classifier = pandas_type_semantics.column_semantics

    @staticmethod
    def is_available() -> bool:
        """Check if Pandas is installed and available."""
        try:
            import pandas  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        return {
            TemporalLimit.TIME_OF_DAY: "Python time objects are held at microseconds",
            TemporalLimit.NANOSECOND_RANGE: "aligning a key to nanoseconds raises outside years 1677 to 2262",
        }

    @classmethod
    def expected_data_framework(cls) -> Any:
        return cls.pd_dataframe()

    @classmethod
    def nan_is_null(cls) -> bool:
        """Pandas float64 columns fold NaN and null."""
        return True

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        if pd is None:
            return False
        if isinstance(error, pd.errors.UndefinedVariableError):
            return not str(error).startswith(_PANDAS_LOCAL_VARIABLE_PREFIX)
        return is_attribute_column_read(error, (pd.DataFrame,))

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        return PandasMergeEngine

    def select_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        column_names = set(data.columns)
        _selected_feature_names = self.identify_naming_convention(
            selected_feature_names, column_names, ordering=column_ordering, request_feature_order=request_feature_order
        )
        return data[[f for f in _selected_feature_names]]

    @classmethod
    def _column_list(cls, data: Any) -> Sequence[str]:
        return list(data.columns)

    def _first_column(self, data: Any, column_name: str) -> tuple[int, Any] | None:
        """Return (position, dtype) of column_name's first occurrence; a duplicated label indexes to a DataFrame."""
        for position, (name, dtype) in enumerate(zip(data.columns, data.dtypes)):
            if name == column_name:
                return position, dtype
        return None

    def _first_column_dtype(self, data: Any, column_name: str) -> Any | None:
        found = self._first_column(data, column_name)
        return None if found is None else found[1]

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        if not isinstance(data, pd.DataFrame):
            return None
        if any(len(values) != len(data) for values in columns.values()):
            return None
        appended = data.assign(**{name: list(values) for name, values in columns.items()})
        return _checked_time_columns(_with_exact_dtypes(appended, columns), list(columns))

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        dtype = self._first_column_dtype(data, column_name)
        if dtype is None:
            return None
        return str(dtype)

    def _validate_filter_dtype_compatibility(self, data: Any, single_filter: Any, fg_name: str) -> None:
        found = self._first_column(data, single_filter.filter_feature.name)
        if found is not None and pandas_type_semantics.is_untyped(data.iloc[:, found[0]]):
            return
        super()._validate_filter_dtype_compatibility(data, single_filter, fg_name)

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        found = self._first_column(data, column_name)
        if found is None:
            return None
        position, dtype = found
        if pd.api.types.is_object_dtype(dtype):
            inferred = pd.api.types.infer_dtype(data.iloc[:, position], skipna=True)
            return DataType.STRING if inferred == "string" else None
        if isinstance(dtype, pd.ArrowDtype):
            return DataType.from_arrow_type_safe(dtype.pyarrow_dtype)
        fold = _PANDAS_FOLDS.get(_kind_and_size(dtype))
        if fold is not None:
            return fold
        exact = self._pandas_dtype_to_exact_data_type(dtype)
        if exact is not None:
            return exact
        if pd.api.types.is_bool_dtype(dtype):
            return DataType.BOOLEAN
        if pd.api.types.is_float_dtype(dtype) and dtype.itemsize > 8:
            return DataType.DOUBLE
        return None

    def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        dtype = self._first_column_dtype(data, column_name)
        if dtype is None:
            return None
        return self._pandas_dtype_to_exact_data_type(dtype)

    @staticmethod
    def _pandas_dtype_to_exact_data_type(dtype: Any) -> DataType | None:
        if isinstance(dtype, pd.ArrowDtype):
            return DataType._from_arrow_type_exact(dtype.pyarrow_dtype)
        if isinstance(dtype, pd.StringDtype):
            return DataType.STRING
        if isinstance(dtype, pd.DatetimeTZDtype):
            return DataType.TIMESTAMP_MICROS_TZ
        kind, size = _kind_and_size(dtype)
        if kind == "M":
            return DataType.TIMESTAMP_MILLIS if str(dtype) == "datetime64[ms]" else DataType.TIMESTAMP_MICROS
        return _PANDAS_EXACT.get((kind, size))

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Zip columns/dtypes positionally (indexing by name breaks on duplicates); first
        occurrence's dtype wins for duplicate names.
        """
        if isinstance(data, dict):
            return super()._output_schema(data)
        columns = data.columns
        if len(columns) == 0:
            return None
        seen: dict[str, str] = {}
        for name, dtype in zip(columns, data.dtypes):
            seen.setdefault(str(name), str(dtype))
        return tuple((name, seen[name]) for name in sorted(seen, key=str))

    @classmethod
    def seed_frame(cls, data: Any) -> Any:
        return data.copy(deep=not _copy_on_write())

    @classmethod
    def pd_dataframe(cls) -> Any:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        return pd.DataFrame

    @classmethod
    def pd_series(cls) -> Any:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        return pd.Series

    def transform(
        self,
        data: Any,
        feature_names: Sequence[str],
    ) -> Any:
        transformed_data = self.apply_compute_framework_transformer(data)
        if transformed_data is not None:
            return transformed_data

        if isinstance(data, dict):
            """Initial data: Transform dict to table"""
            return _checked_time_columns(_with_exact_dtypes(self.pd_dataframe().from_dict(data), data))

        if isinstance(data, self.pd_series()):
            """Added data: Add column to table"""
            if len(feature_names) == 1:
                feature_name = next(iter(feature_names))

                if feature_name in self.data.columns:
                    raise ValueError(f"Feature {feature_name} already exists in the dataframe")

                if str(data.dtype) == "object":
                    check_time_column(data, str(feature_name))
                self.data[feature_name] = data
                return _checked_time_columns(self.data, [feature_name])
            raise ValueError(f"Only one feature can be added at a time: {feature_names}")

        if isinstance(data, list) and all(isinstance(item, dict) for item in data):
            frame = self.pd_dataframe()(data)
            rows = {name: [row.get(name) for row in data] for name in frame.columns}
            return _checked_time_columns(_with_exact_dtypes(frame, rows))

        raise ValueError(f"Data {type(data)} is not supported by {self.__class__.__name__}")

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        return PandasFilterEngine

    @classmethod
    def mask_engine(cls) -> type[BaseMaskEngine]:
        return PandasMaskEngine

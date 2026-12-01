from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from mloda.core.abstract_plugins.components.contract.time_value import (
    _ATTOS,
    _is_gap,
    _numpy_count,
    TimeUnit,
    TimeValueError,
    check_time_column,
    instant_micros,
    wall_micros,
    zone_info,
)
from mloda_plugins.compute_framework.base_implementations.polars import polars_type_semantics
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.hook_context import OutputSchema
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.polars.polars_merge_engine import PolarsMergeEngine
from mloda.user import FeatureName
from mloda.provider import ComputeFramework
from mloda.provider import BaseFilterEngine, BaseMaskEngine
from mloda_plugins.compute_framework.base_implementations.attribute_column_read import is_attribute_column_read
from mloda_plugins.compute_framework.base_implementations.polars.polars_filter_engine import PolarsFilterEngine
from mloda_plugins.compute_framework.base_implementations.polars.polars_mask_engine import PolarsMaskEngine
from mloda_plugins.compute_framework.base_implementations.pyarrow.arrow_build import (
    aware_zone,
    datetime_fields,
    has_gap,
    is_gap,
    is_object_container,
    null_gaps,
    utc_copy,
)
from mloda_plugins.compute_framework.base_implementations.polars.polars_pyarrow_transformer import (
    reject_sub_hour_zone,
)

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]


_HOUR = timedelta(hours=1)


def _polars_zone(zone: str) -> str:
    """Map a whole-hour fixed offset to its Etc/GMT zone (inverted sign); other names pass through."""
    offset = zone_info(zone).utcoffset(None)
    if offset is None or offset % _HOUR:
        return zone
    hours = offset // _HOUR
    return "UTC" if not hours else f"Etc/GMT{-hours:+d}"


def _with_polars_zone(dtype: Any, zones: dict[tuple[Any, ...], str], path: tuple[Any, ...] = ()) -> Any:
    """The nested dtype with the Datetime leaves at the given struct-field paths in their zones."""
    if isinstance(dtype, pl.List):
        return pl.List(_with_polars_zone(dtype.inner, zones, path))
    if isinstance(dtype, pl.Struct):
        return pl.Struct([pl.Field(f.name, _with_polars_zone(f.dtype, zones, (*path, f.name))) for f in dtype.fields])
    if isinstance(dtype, pl.Datetime) and path in zones:
        return pl.Datetime(dtype.time_unit, zones[path])
    return dtype


def _is_datetime64(value: Any) -> bool:
    cls = type(value)
    return cls.__module__.split(".")[0] == "numpy" and cls.__name__ == "datetime64"


def _epoch_count(value: Any, nanoseconds: bool, name: str) -> int | None:
    """Exact integer epoch count of one cell: UTC for aware, wall for naive; None for a gap."""
    if is_gap(value):
        return None
    if getattr(value, "nanosecond", None) is not None:
        value = value.asm8
    if _is_datetime64(value):
        count, unit = _numpy_count(value, name)
        if unit in ("Y", "M"):
            count, unit = _numpy_count(value.astype("datetime64[D]"), name)
        result, rest = divmod(count * _ATTOS[unit], 10**9 if nanoseconds else 10**12)
        if rest:
            raise TimeValueError(f"Column {name!r} value {value!r} has digits below the {_TARGET[nanoseconds]}.")
    else:
        micros = wall_micros(value) if value.tzinfo is None else instant_micros(value)
        result = micros * 1000 if nanoseconds else micros
    if not -(2**63) < result < 2**63:
        raise TimeValueError(
            f"Column {name!r} value {value!r} is outside the {_TARGET[nanoseconds]} range"
            + (" (years 1677 to 2262)." if nanoseconds else ".")
        )
    return result


_TARGET = {True: "nanosecond", False: "microsecond"}


def _epoch_series(name: str, values: Any, unit: TimeUnit | None, zone: str | None) -> Any:
    """Datetime Series built from integer epoch counts, so no pyarrow and no digit loss."""
    nanoseconds = unit is TimeUnit.NANOSECOND
    counts = [_epoch_count(v, nanoseconds, name) for v in values]
    series = pl.Series(name, counts, dtype=pl.Int64).cast(pl.Datetime("ns" if nanoseconds else "us"))
    if zone is None:
        return series
    return series.dt.replace_time_zone("UTC").dt.convert_time_zone(_polars_zone(zone))


_POLARS_EXACT: dict[Any, DataType] = (
    {
        pl.Int8: DataType.INT8,
        pl.Int32: DataType.INT32,
        pl.Int64: DataType.INT64,
        pl.UInt8: DataType.UINT8,
        pl.UInt64: DataType.UINT64,
        pl.Float32: DataType.FLOAT,
        pl.Float64: DataType.DOUBLE,
        pl.Boolean: DataType.BOOLEAN,
        pl.String: DataType.STRING,
        pl.Binary: DataType.BINARY,
        pl.Date: DataType.DATE,
    }
    if pl is not None
    else {}
)
_POLARS_DATETIME_EXACT = {"ms": DataType.TIMESTAMP_MILLIS, "us": DataType.TIMESTAMP_MICROS}


class PolarsDataFrame(ComputeFramework):
    INSTALL_HINT = 'pip install "mloda[polars]"'
    column_classifier = polars_type_semantics.column_semantics

    @classmethod
    def seed_frame(cls, data: Any) -> Any:
        return data.clone()

    @staticmethod
    def is_available() -> bool:
        """Check if Polars is installed and available."""
        try:
            import polars  # noqa: F401

            return True
        except ImportError:
            return False

    @classmethod
    def expected_data_framework(cls) -> Any:
        return cls.pl_dataframe()

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        if pl is None:
            return False
        if isinstance(error, pl.exceptions.ColumnNotFoundError):
            return True
        if not is_attribute_column_read(error, (pl.DataFrame, pl.LazyFrame)):
            return False
        obj = getattr(error, "obj", None)
        return not (isinstance(obj, pl.DataFrame) and getattr(error, "name", None) in obj.columns)

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        return PolarsMergeEngine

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
        return data.select(list(_selected_feature_names))

    @classmethod
    def extract_column_names(cls, data: Any) -> set[str]:
        return set(data.columns)

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        if not isinstance(data, pl.DataFrame):
            return None
        if any(len(values) != data.height for values in columns.values()):
            return None
        aware = self._aware_series(columns)
        return data.with_columns(
            [aware[name] if name in aware else pl.Series(name, values) for name, values in columns.items()]
        )

    @staticmethod
    def _aware_series(columns: Mapping[str, Any]) -> dict[str, Any]:
        """Series for aware and gapped list columns; raise on mixed, unnameable or sub-hour zones."""
        series = {}
        for name, values in columns.items():
            unit = (
                check_time_column(values, name)
                if is_object_container(values) or isinstance(values, (list, tuple))
                else None
            )
            if unit is not None:
                values = [None if type(v) is not datetime and _is_gap(v) else v for v in values]
            if isinstance(values, (list, tuple)):
                first = next((v for v in values if not is_gap(v)), None)
                zones = {}
                if isinstance(first, (list, tuple, dict)):
                    for path, (field, group) in datetime_fields(values).items():
                        zone = aware_zone(group, name, field)
                        if zone is not None:
                            reject_sub_hour_zone(name, zone, field=field)
                            zones[path] = _polars_zone(zone)
                if zones:
                    nested = pl.Series(name, utc_copy(values))
                    series[name] = nested.cast(_with_polars_zone(nested.dtype, zones))
                    continue
                zone = aware_zone(values, name)
                if zone is not None:
                    reject_sub_hour_zone(name, zone)
                if unit is not None and (
                    unit is TimeUnit.NANOSECOND or any(type(v) is not datetime and _is_datetime64(v) for v in values)
                ):
                    series[name] = _epoch_series(name, values, unit, zone)
                elif zone is not None:
                    utc = [None if is_gap(v) else v.astimezone(UTC) for v in values]
                    series[name] = pl.Series(name, utc, dtype=pl.Datetime("us", _polars_zone(zone)))
                elif unit is not None or has_gap(values):
                    series[name] = pl.Series(name, null_gaps(values))
        return series

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        if column_name in data.columns:
            return str(data[column_name].dtype)
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        return self._polars_type_to_data_type(data[column_name].dtype)

    def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        if column_name not in data.columns:
            return None
        return self._polars_exact_data_type(data[column_name].dtype)

    @staticmethod
    def _polars_type_to_data_type(dtype: Any) -> DataType | None:
        if pl is None:
            return None
        if dtype in (pl.Int16, pl.UInt16):
            return DataType.INT32
        if dtype == pl.UInt32:
            return DataType.INT64
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is None and dtype.time_unit == "ns":
            return DataType.TIMESTAMP_MICROS
        if isinstance(dtype, pl.Decimal):
            return DataType.DECIMAL
        return PolarsDataFrame._polars_exact_data_type(dtype)

    @staticmethod
    def _polars_exact_data_type(dtype: Any) -> DataType | None:
        if pl is None:
            return None
        if isinstance(dtype, (pl.List, pl.Array)):
            return DataType.LIST
        if isinstance(dtype, pl.Datetime):
            if dtype.time_zone is not None:
                return DataType.TIMESTAMP_MICROS_TZ
            return _POLARS_DATETIME_EXACT.get(dtype.time_unit)
        if isinstance(dtype, pl.Decimal):
            return DataType.DECIMAL if (dtype.precision, dtype.scale) == (38, 18) else None
        return _POLARS_EXACT.get(dtype)

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Read `.schema` once and build the sorted (name, dtype) pairs from it directly. The dict
        interchange shape must be handled first, since it reaches this method before transform()
        normalizes it.
        """
        if isinstance(data, dict):
            return super()._output_schema(data)
        schema = data.schema
        if not schema:
            return None
        return tuple((name, str(dtype)) for name, dtype in sorted(schema.items(), key=lambda pair: pair[0]))

    @classmethod
    def pl_dataframe(cls) -> Any:
        if pl is None:
            raise ImportError("Polars is not installed. To be able to use this framework, please install polars.")
        return pl.DataFrame

    @classmethod
    def pl_series(cls) -> Any:
        if pl is None:
            raise ImportError("Polars is not installed. To be able to use this framework, please install polars.")
        return pl.Series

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
            return self.pl_dataframe()({**data, **self._aware_series(data)})

        if isinstance(data, self.pl_series()):
            """Added data: Add column to table"""
            if len(feature_names) == 1:
                feature_name = next(iter(feature_names))

                if feature_name in self.data.columns:
                    raise ValueError(f"Feature {feature_name} already exists in the dataframe")

                # In Polars, we use with_columns to add new columns
                return self.data.with_columns(data.alias(feature_name))
            raise ValueError(f"Only one feature can be added at a time: {feature_names}")

        raise ValueError(f"Data {type(data)} is not supported by {self.__class__.__name__}")

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        return PolarsFilterEngine

    @classmethod
    def mask_engine(cls) -> type[BaseMaskEngine]:
        return PolarsMaskEngine

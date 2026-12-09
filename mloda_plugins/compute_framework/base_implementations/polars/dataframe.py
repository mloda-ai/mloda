from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from mloda.core.abstract_plugins.components.contract.time_value import (
    _epoch_count,
    _has_sub_microsecond,
    _is_gap,
    TimeUnit,
    check_time_column,
    zone_info,
)
from mloda_plugins.compute_framework.base_implementations.polars import polars_type_semantics
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.divergence import TemporalLimit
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
    _is_datetime64,
    _CONTAINER_TYPES,
    _NON_TIME_CELL_TYPES,
    _with_zone,
    arrow_array,
    aware_zone,
    datetime_fields,
    has_gap,
    is_gap,
    is_object_container,
    nested_cells,
    null_gaps,
    only_datetimes,
    reject_time_cell_mix,
    reject_wide_decimal,
    utc_copy,
    _wall_where,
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


def _epoch_series(name: str, values: Any, unit: TimeUnit | None, zone: str | None) -> Any:
    """Datetime Series built from integer epoch counts, so no pyarrow and no digit loss."""
    nanoseconds = unit is TimeUnit.NANOSECOND
    counts = [_epoch_count(v, nanoseconds, f"Column {name!r}") for v in values]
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

_EXACT_DOUBLE = 2**53


_NUMPY_TIME_NAMES = ("timedelta64", "datetime64")


def _numpy_names(t: type) -> set[str]:
    return {c.__name__ for c in t.__mro__ if c.__module__ == "numpy"}


def _kind(t: type) -> str | None:
    """The mix kind of a cell type: bool, int, float, text, decimal or duration; None for anything else."""
    mro = t.__mro__
    if str in mro or bytes in mro:
        return "text"
    names = _numpy_names(t)
    if bool in mro or (t.__module__ == "numpy" and t.__name__ in ("bool", "bool_")):
        return "bool"
    if Decimal in mro:
        return "decimal"
    if timedelta in mro or "timedelta64" in names:
        return "duration"
    if int in mro:
        return "int"
    if float in mro:
        return "float"
    if not names.intersection(_NUMPY_TIME_NAMES):
        if "integer" in names:
            return "int"
        if "floating" in names:
            return "float"
    return None


def _beyond_polars_decimal(cells: list[Decimal]) -> bool:
    """True when a non-finite cell, or the widest integer part plus scale, exceeds polars' 38 digits."""
    if not all(d.is_finite() for d in cells):
        return True
    digits = max(max(d.adjusted() + 1, 0) for d in cells)
    scale = max(max(-int(d.as_tuple().exponent) for d in cells), 0)
    return digits + scale > 38


def _collect_kinds(seq: Any, path: tuple[str, ...], kinds: dict[tuple[str, ...], set[str]]) -> None:
    types = set(map(type, seq))
    found = kinds.setdefault(path, set())
    found.update(k for t in types if (k := _kind(t)) is not None)
    decimals = [c for c in seq if isinstance(c, Decimal)]
    if decimals and _beyond_polars_decimal(decimals):
        found.add("wide")
    arrays = {t for t in types if "ndarray" in _numpy_names(t)}
    if not arrays and not any(_CONTAINER_TYPES.intersection(t.__mro__) for t in types):
        return
    nested: list[Any] = []
    keyed: dict[str, list[Any]] = {}
    shapes = set()
    key_sets = set()
    gaps = False
    for cell in seq:
        if isinstance(cell, (list, tuple)):
            shapes.add("list")
            nested.extend(cell)
        elif isinstance(cell, dict):
            shapes.add("dict")
            key_sets.add(frozenset(map(str, cell)))
            for key, item in cell.items():
                if not isinstance(key, str):
                    found.add("key")
                keyed.setdefault(str(key), []).append(item)
        elif type(cell) in arrays:
            shapes.add("array")
            if cell.ndim > 1:
                found.add("shape")
        elif is_gap(cell):
            gaps = True
        else:
            shapes.add("scalar")
    if len(key_sets) > 1:
        found.add("key")
    if len(shapes) > 1 or ("array" in shapes and gaps):
        found.add("shape")
    if nested:
        _collect_kinds(nested, path, kinds)
    for key, items in keyed.items():
        _collect_kinds(items, (*path, key), kinds)


def _floated(cell: Any, path: tuple[str, ...], floats: set[tuple[str, ...]], name: str) -> Any:
    if isinstance(cell, (list, tuple)):
        items = [_floated(item, path, floats, name) for item in cell]
        return tuple(items) if isinstance(cell, tuple) else items
    if isinstance(cell, dict):
        return {key: _floated(item, (*path, str(key)), floats, name) for key, item in cell.items()}
    if is_gap(cell):
        return None
    if path in floats and (kind := _kind(type(cell))) in ("int", "float"):
        if kind == "int" and abs(cell) > _EXACT_DOUBLE:
            raise ValueError(
                f"Column {name!r}: integer {cell} is outside the range a double holds exactly, "
                "so it cannot share a column with float cells."
            )
        return float(cell)
    return cell


def _widen_numbers(name: str, values: Any) -> tuple[Any, bool]:
    """Widen int beside float leaves; return the values and whether Arrow must build them."""
    kinds: dict[tuple[str, ...], set[str]] = {}
    _collect_kinds(values, (), kinds)
    for path, found in kinds.items():
        if found & {"int", "float"} and found & {"bool", "text"}:
            raise ValueError(f"{_wall_where(name, path)} mixes numbers with bool or text cells, so no type holds them.")
    if any(
        found & {"duration", "shape", "key", "wide"} or ("decimal" in found and len(found) > 1)
        for found in kinds.values()
    ):
        return values, True
    floats = {path for path, found in kinds.items() if {"int", "float"} <= found}
    if not floats:
        return values, False
    return [_floated(cell, (), floats, name) for cell in values], False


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
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        return {
            TemporalLimit.TIMESTAMP_UNITS: "a second timestamp is widened to milliseconds",
            TemporalLimit.DATE_UNITS: "a date64 column is read as Datetime",
            TemporalLimit.TIME_OF_DAY: "a time-of-day column is held at nanoseconds",
            TemporalLimit.SUB_HOUR_OFFSETS: "fixed offsets such as +05:30 are not held",
            TemporalLimit.NANOSECOND_RANGE: "aligning a key to nanoseconds raises outside years 1677 to 2262",
        }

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
        """Series for aware, gapped, int-plus-float and Arrow-built columns; raise on mixed or unusable zones."""
        series = {}
        for name, values in columns.items():
            values = nested_cells(values)
            scannable = is_object_container(values) or isinstance(values, (list, tuple))
            types = set(map(type, values)) if scannable else set()
            if scannable and types <= _NON_TIME_CELL_TYPES:
                if len(types - {type(None)}) > 1:
                    values = _widen_numbers(name, values)[0]
                if values is not columns[name]:
                    series[name] = pl.Series(name, values)
                continue
            unit = check_time_column(values, name) if scannable else None
            via_arrow = False
            if scannable:
                reject_time_cell_mix(values, name)
                values, via_arrow = _widen_numbers(name, values)
                if via_arrow and not isinstance(values, (list, tuple)):
                    values = list(values)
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
                        via_arrow = via_arrow or any(_has_sub_microsecond(v) or _is_datetime64(v) for v in group)
                if via_arrow:
                    built = arrow_array(values, column=name)
                    reject_wide_decimal(built.type, name, "polars")
                    series[name] = pl.Series(name, built.cast(_with_zone(built.type, zones)))
                    continue
                if zones:
                    nested = pl.Series(name, utc_copy(values))
                    series[name] = nested.cast(_with_polars_zone(nested.dtype, zones))
                    continue
                zone = aware_zone(values, name)
                if zone is not None:
                    reject_sub_hour_zone(name, zone)
                if (
                    unit is not None
                    and only_datetimes(values)
                    and (
                        unit is TimeUnit.NANOSECOND
                        or any(type(v) is not datetime and _is_datetime64(v) for v in values)
                    )
                ):
                    series[name] = _epoch_series(name, values, unit, zone)
                elif zone is not None:
                    utc = [None if is_gap(v) else v.astimezone(UTC) for v in values]
                    series[name] = pl.Series(name, utc, dtype=pl.Datetime("us", _polars_zone(zone)))
                elif unit is not None or has_gap(values):
                    series[name] = pl.Series(name, null_gaps(values))
                elif values is not columns[name]:
                    series[name] = pl.Series(name, values)
            elif values is not columns[name]:
                series[name] = pl.Series(name, values)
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

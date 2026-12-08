"""Conformance suites for dtype extraction and DataTypeValidator enforcement on framework-native frames."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pytest

from mloda.core.abstract_plugins.components.divergence import TemporalLimit
from mloda._testing.compute_framework.host import ComputeFrameworkSuite
from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.validators.datatype_validator import (
    DataTypeMismatchError,
    DataTypeValidator,
)
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, ColumnSemantics, TimeUnit
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.optional_dependency import require
from mloda.provider import DefaultOptionKeys, FeatureSet
from mloda.user import DataType, Feature

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["DataTypeValidatorSuite", "DtypeExtractionSuite"]

_TS: tuple[datetime, ...] = (datetime(2024, 1, 1), datetime(2024, 1, 2), datetime(2024, 1, 3))
_TS_UTC: tuple[datetime, ...] = tuple(v.replace(tzinfo=UTC) for v in _TS)

_DTYPE_SAMPLE = TypedTestData(
    {
        "int_col": (DataType.INT64, (1, 2, 3)),
        "str_col": (DataType.STRING, ("a", "b", "c")),
        "float_col": (DataType.DOUBLE, (1.0, 2.0, 3.0)),
    }
)
_DECIMAL_SAMPLE = TypedTestData({"d": (DataType.DECIMAL, (Decimal("12.34"), Decimal("5.50"), Decimal("99.99"), None))})
_PRECISION_SAMPLE = TypedTestData(
    {
        "int32_col": (DataType.INT32, (1, 2, 3)),
        "int64_col": (DataType.INT64, (1, 2, 3)),
        "float32_col": (DataType.FLOAT, (1.0, 2.0, 3.0)),
        "float64_col": (DataType.DOUBLE, (1.0, 2.0, 3.0)),
        "timestamp_ms_col": (DataType.TIMESTAMP_MILLIS, _TS),
        "timestamp_us_col": (DataType.TIMESTAMP_MICROS, _TS),
    }
)

# Case id -> expected resolved DataType (not the Arrow physical type) and values; the case id is the column name.
_CASES: dict[str, tuple[DataType, tuple[Any, ...]]] = {
    "int8_col": (DataType.INT8, (1, 2, 3)),
    "uint8_col": (DataType.UINT8, (1, 2, 3)),
    "uint64_col": (DataType.UINT64, (1, 2, 3)),
    "int16_col": (DataType.INT32, (1, 2, 3)),
    "uint16_col": (DataType.INT32, (1, 2, 3)),
    "uint32_col": (DataType.INT64, (1, 2, 3)),
    "timestamp_us_tz_col": (DataType.TIMESTAMP_MICROS_TZ, _TS_UTC),
    "timestamp_s_col": (DataType.TIMESTAMP_MICROS, _TS),
    "timestamp_ns_col": (DataType.TIMESTAMP_MICROS, _TS),
    "timestamp_ns_tz_col": (DataType.TIMESTAMP_MICROS_TZ, _TS_UTC),
    "list_str_col": (DataType.LIST, (["a"], ["b", "c"], [])),
    "list_struct_col": (DataType.LIST, ([{"x": 1}], [{"x": 2}, {"x": 3}], [])),
    "list_fixed_col": (DataType.LIST, ([1, 2], [3, 4], [5, 6])),
}

# Zoned case id -> (zone, zone string, instants).
_INSTANTS_UTC: tuple[datetime, ...] = (datetime(2023, 3, 11, 17, tzinfo=UTC), datetime(2023, 3, 12, 16, tzinfo=UTC))
_ZONED_CASES: dict[str, tuple[tzinfo, str, tuple[datetime | None, ...]]] = {
    "timestamp_us_dst_col": (ZoneInfo("America/New_York"), "America/New_York", (*_INSTANTS_UTC, None)),
    "timestamp_us_sub_hour_col": (timezone(timedelta(hours=5, minutes=30)), "+05:30", (*_INSTANTS_UTC, None)),
    "timestamp_us_whole_hour_col": (timezone(timedelta(hours=2)), "+02:00", (*_INSTANTS_UTC, None)),
}

# Cases whose Arrow type differs from the declared type's own; the others get a type readback.
_ARROW_OVERRIDES: dict[str, Callable[[Any], Any]] = {
    "int16_col": lambda pa: pa.int16(),
    "uint16_col": lambda pa: pa.uint16(),
    "uint32_col": lambda pa: pa.uint32(),
    "timestamp_s_col": lambda pa: pa.timestamp("s"),
    "timestamp_ns_col": lambda pa: pa.timestamp("ns"),
    "timestamp_ns_tz_col": lambda pa: pa.timestamp("ns", tz="UTC"),
    "list_str_col": lambda pa: pa.list_(pa.string()),
    "list_struct_col": lambda pa: pa.list_(pa.struct([("x", pa.int64())])),
    "list_fixed_col": lambda pa: pa.list_(pa.int64(), 2),
}


_TEMPORAL_TYPES = frozenset(
    {DataType.DATE, DataType.TIMESTAMP_MILLIS, DataType.TIMESTAMP_MICROS, DataType.TIMESTAMP_MICROS_TZ}
)
_TEMPORAL_CASES = frozenset(case_id for case_id, (declared, _) in _CASES.items() if declared in _TEMPORAL_TYPES)

# Semantics case id -> (Arrow type factory, integer values the Arrow type accepts, expected semantics). The Arrow
# meaning is the expectation; a framework that stores a case differently lists it in unsupported_cases and the
# stored value in stored_as, or (temporal cases) raises unsupported_error_types.
_K = ColumnKind
_SEMANTIC_VALUES: tuple[Any, ...] = (1, 2, None)
_NAIVE_VALUES: tuple[Any, ...] = (*_TS[:2], None)
_DATE_VALUES: tuple[Any, ...] = (date(2024, 1, 1), date(2024, 1, 2), None)
_INSTANT_VALUES: tuple[Any, ...] = (*_TS_UTC[:2], None)
_SEMANTIC_CASES: dict[str, tuple[Callable[[Any], Any], tuple[Any, ...], ColumnSemantics | None]] = {
    "sem_ts_s": (lambda pa: pa.timestamp("s"), _NAIVE_VALUES, ColumnSemantics(_K.WALL_TIME, unit=TimeUnit.SECOND)),
    "sem_ts_ms": (
        lambda pa: pa.timestamp("ms"),
        _NAIVE_VALUES,
        ColumnSemantics(_K.WALL_TIME, unit=TimeUnit.MILLISECOND),
    ),
    "sem_ts_us": (
        lambda pa: pa.timestamp("us"),
        _NAIVE_VALUES,
        ColumnSemantics(_K.WALL_TIME, unit=TimeUnit.MICROSECOND),
    ),
    "sem_ts_ns": (
        lambda pa: pa.timestamp("ns"),
        _NAIVE_VALUES,
        ColumnSemantics(_K.WALL_TIME, unit=TimeUnit.NANOSECOND),
    ),
    "sem_ts_utc_us": (
        lambda pa: pa.timestamp("us", tz="UTC"),
        _INSTANT_VALUES,
        ColumnSemantics(_K.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC"),
    ),
    "sem_ts_utc_ns": (
        lambda pa: pa.timestamp("ns", tz="UTC"),
        _INSTANT_VALUES,
        ColumnSemantics(_K.INSTANT, unit=TimeUnit.NANOSECOND, zone="UTC"),
    ),
    "sem_date32": (lambda pa: pa.date32(), _DATE_VALUES, ColumnSemantics(_K.DATE)),
    "sem_date64": (lambda pa: pa.date64(), _DATE_VALUES, ColumnSemantics(_K.DATE)),
    "sem_time32": (
        lambda pa: pa.time32("ms"),
        _SEMANTIC_VALUES,
        ColumnSemantics(_K.TIME_OF_DAY, unit=TimeUnit.MILLISECOND),
    ),
    "sem_time64": (
        lambda pa: pa.time64("ns"),
        (1_000, 2_000, None),
        ColumnSemantics(_K.TIME_OF_DAY, unit=TimeUnit.NANOSECOND),
    ),
    "sem_duration": (
        lambda pa: pa.duration("us"),
        _SEMANTIC_VALUES,
        ColumnSemantics(_K.DURATION, unit=TimeUnit.MICROSECOND),
    ),
    "sem_text": (lambda pa: pa.string(), ("a", "b", None), ColumnSemantics(_K.TEXT)),
    "sem_bool": (lambda pa: pa.bool_(), (True, False, None), ColumnSemantics(_K.BOOLEAN)),
    "sem_all_null": (lambda pa: pa.null(), (None, None, None), None),
    "sem_int64": (lambda pa: pa.int64(), _SEMANTIC_VALUES, ColumnSemantics(_K.NUMBER, is_integer=True)),
    "sem_float64": (lambda pa: pa.float64(), (1.5, 2.5, None), ColumnSemantics(_K.NUMBER)),
}
# The declared type only has to fit the values (the Arrow override sets the physical type).
_SEMANTIC_DECLARED: dict[str, DataType] = {
    "sem_ts_s": DataType.TIMESTAMP_MICROS,
    "sem_ts_ms": DataType.TIMESTAMP_MILLIS,
    "sem_ts_us": DataType.TIMESTAMP_MICROS,
    "sem_ts_ns": DataType.TIMESTAMP_MICROS,
    "sem_date32": DataType.DATE,
    "sem_date64": DataType.DATE,
    "sem_ts_utc_us": DataType.TIMESTAMP_MICROS_TZ,
    "sem_ts_utc_ns": DataType.TIMESTAMP_MICROS_TZ,
    "sem_text": DataType.STRING,
    "sem_bool": DataType.BOOLEAN,
    "sem_float64": DataType.DOUBLE,
}


_TEMPORAL_KINDS = frozenset({_K.INSTANT, _K.WALL_TIME, _K.DATE, _K.TIME_OF_DAY, _K.DURATION})
_TEMPORAL_SEMANTIC_CASES = frozenset(
    case_id
    for case_id, (_, _, expected) in _SEMANTIC_CASES.items()
    if expected is not None and expected.kind in _TEMPORAL_KINDS
)


def _assert_readback(adapter: FrameworkAdapter, frame: Any, data: TypedTestData) -> None:
    """Every column of a test frame keeps its declared type (None means the adapter cannot tell)."""
    for column, declared in data.types.items():
        assert adapter.has_type(frame, column, declared) is not False, (
            f"test frame lost the declared type {declared} of column '{column}'"
        )


class DtypeExtractionSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of _extract_column_dtype and _extract_column_data_type; every available framework is served."""

    aspect = "dtype extraction"
    case_ids = frozenset(_SEMANTIC_CASES)
    temporal_case_limits = {
        "sem_ts_s": frozenset({TemporalLimit.timestamp_units}),
        "sem_ts_ms": frozenset({TemporalLimit.timestamp_units}),
        "sem_ts_us": frozenset({TemporalLimit.timestamp_units}),
        "sem_ts_utc_us": frozenset({TemporalLimit.timestamp_units}),
        "sem_ts_ns": frozenset({TemporalLimit.nanosecond_timestamps}),
        "sem_ts_utc_ns": frozenset({TemporalLimit.nanosecond_timestamps}),
        "sem_date32": frozenset({TemporalLimit.date_units}),
        "sem_date64": frozenset({TemporalLimit.date_units}),
        "sem_time32": frozenset({TemporalLimit.time_of_day}),
        "sem_time64": frozenset({TemporalLimit.time_of_day}),
        "sem_duration": frozenset({TemporalLimit.durations}),
    }
    stored_as_case_ids = frozenset(_SEMANTIC_CASES)

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return True

    def arrow_types(self, name: str) -> Mapping[str, pa.DataType] | None:
        if name == "decimal":
            pa = require("pyarrow", "building Arrow test tables")
            return {"d": pa.decimal128(10, 2)}
        if name in _SEMANTIC_CASES:
            return {name: _SEMANTIC_CASES[name][0](require("pyarrow", "building Arrow test tables"))}
        return super().arrow_types(name)

    @pytest.mark.parametrize("case_id", list(_SEMANTIC_CASES))
    def test_column_semantics_reads_arrow_meaning(
        self, adapter: FrameworkAdapter, framework_instance: Any, case_id: str
    ) -> None:
        """Kind, unit, zone and is_integer of each column equal the Arrow meaning of its type."""
        _, values, expected = _SEMANTIC_CASES[case_id]
        declared = _SEMANTIC_DECLARED.get(case_id, DataType.INT64)
        data = TypedTestData({case_id: (declared, values)})
        if self.is_unsupported(case_id):
            if case_id in self.stored_as:
                expected = self.stored_as[case_id]
            elif case_id in _TEMPORAL_SEMANTIC_CASES:
                with self.declared_error(case_id, column=case_id):
                    framework_instance.column_semantics(self.frame(adapter, case_id, data), case_id)
                return
            else:
                self.skip_unsupported_case(case_id)
        frame = self.frame(adapter, case_id, data)
        got = framework_instance.column_semantics(frame, case_id)
        assert got == expected, f"{case_id}: got {got}, expected {expected}"

    def test_column_classifier_is_the_one_the_engines_read(self, framework: type[ComputeFramework]) -> None:
        classifier = framework.column_classifier
        assert classifier is not None
        assert framework.filter_engine().column_classifier is classifier
        mask_engine = framework.mask_engine()
        if mask_engine is not None:
            assert mask_engine.column_classifier is classifier
        try:
            merge_engine = framework.merge_engine()
        except NotImplementedError:
            return
        assert merge_engine.column_classifier is classifier

    def _sample(self, adapter: FrameworkAdapter) -> Any:
        frame = self.frame(adapter, "dtype_sample", _DTYPE_SAMPLE)
        _assert_readback(adapter, frame, _DTYPE_SAMPLE)
        return frame

    def test_extract_int_column_dtype_is_numeric(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        dtype = framework_instance._extract_column_dtype(self._sample(adapter), "int_col")
        assert dtype is not None, "_extract_column_dtype returned None for existing int column"
        assert ComputeFramework._is_numeric_dtype(str(dtype).lower()), f"int dtype '{dtype}' not classified as numeric"

    def test_extract_string_column_dtype_is_string(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        dtype = framework_instance._extract_column_dtype(self._sample(adapter), "str_col")
        assert dtype is not None, "_extract_column_dtype returned None for existing string column"
        assert ComputeFramework._is_string_dtype(str(dtype).lower()), f"string dtype '{dtype}' not classified as string"

    def test_extract_float_column_dtype_is_numeric(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        dtype = framework_instance._extract_column_dtype(self._sample(adapter), "float_col")
        assert dtype is not None, "_extract_column_dtype returned None for existing float column"
        assert ComputeFramework._is_numeric_dtype(str(dtype).lower()), (
            f"float dtype '{dtype}' not classified as numeric"
        )

    def test_extract_missing_column_returns_none(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        assert framework_instance._extract_column_dtype(self._sample(adapter), "nonexistent") is None

    def test_int_dtype_is_not_string(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        dtype = framework_instance._extract_column_dtype(self._sample(adapter), "int_col")
        assert dtype is not None
        assert not ComputeFramework._is_string_dtype(str(dtype).lower()), (
            f"int dtype '{dtype}' incorrectly classified as string"
        )

    def test_string_dtype_is_not_numeric(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        dtype = framework_instance._extract_column_dtype(self._sample(adapter), "str_col")
        assert dtype is not None
        assert not ComputeFramework._is_numeric_dtype(str(dtype).lower()), (
            f"string dtype '{dtype}' incorrectly classified as numeric"
        )

    def test_extract_decimal_column_data_type(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        frame = self.frame(adapter, "decimal", _DECIMAL_SAMPLE)
        assert framework_instance._extract_column_data_type(frame, "d") == DataType.DECIMAL

    def test_extract_duplicate_column_dtype_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        frame = self.duplicate_column_frame(adapter, DataType.INT64, DataType.STRING)
        dtype = framework_instance._extract_column_dtype(frame, "a")
        assert dtype is not None, "_extract_column_dtype returned None for a duplicate column"
        assert ComputeFramework._is_numeric_dtype(str(dtype).lower()), (
            f"duplicate column dtype '{dtype}' should match the first (int) occurrence"
        )

    def test_extract_duplicate_column_data_type_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        frame = self.duplicate_column_frame(adapter, DataType.INT64, DataType.STRING)
        data_type = framework_instance._extract_column_data_type(frame, "a")
        assert data_type is not None, "_extract_column_data_type returned None for a duplicate column"
        assert data_type == DataType.INT64, (
            f"duplicate column data type '{data_type}' should match the first (int) occurrence"
        )

    def test_extract_duplicate_column_dtype_reversed_order_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        """Reversing the order proves first-occurrence wins, not "prefers numeric"."""
        frame = self.duplicate_column_frame(adapter, DataType.STRING, DataType.INT64)
        dtype = framework_instance._extract_column_dtype(frame, "a")
        assert dtype is not None, "_extract_column_dtype returned None for a duplicate column"
        assert ComputeFramework._is_string_dtype(str(dtype).lower()), (
            f"duplicate column dtype '{dtype}' should match the first (string) occurrence"
        )

    def test_extract_duplicate_column_data_type_reversed_order_returns_first_occurrence(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        frame = self.duplicate_column_frame(adapter, DataType.STRING, DataType.INT64)
        data_type = framework_instance._extract_column_data_type(frame, "a")
        assert data_type is not None, "_extract_column_data_type returned None for a duplicate column"
        assert data_type == DataType.STRING, (
            f"duplicate column data type '{data_type}' should match the first (string) occurrence"
        )

    def test_extract_column_dtype_consistent_with_output_schema(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        """_extract_column_dtype must agree with _output_schema's first-occurrence handling."""
        frame = self.duplicate_column_frame(adapter, DataType.INT64, DataType.STRING)
        output_schema = framework_instance._output_schema(frame)
        assert output_schema is not None, "_output_schema returned None for a duplicate column table"
        schema_dtype = dict(output_schema)["a"]
        extracted_dtype = framework_instance._extract_column_dtype(frame, "a")
        assert schema_dtype == extracted_dtype, (
            f"_output_schema reports '{schema_dtype}' but _extract_column_dtype reports '{extracted_dtype}'"
        )


class DataTypeValidatorSuite(ComputeFrameworkSuite, suite_base=True):
    """Contract tests of DataTypeValidator on framework-native frames; every available framework is served."""

    aspect = "datatype validator"
    case_ids = frozenset(_CASES) | frozenset(_ZONED_CASES)
    temporal_case_limits = {
        "timestamp_s_col": frozenset({TemporalLimit.timestamp_units}),
        "timestamp_us_tz_col": frozenset({TemporalLimit.timestamp_units}),
        "timestamp_ns_col": frozenset({TemporalLimit.nanosecond_timestamps}),
        "timestamp_ns_tz_col": frozenset({TemporalLimit.nanosecond_timestamps}),
        "timestamp_us_dst_col": frozenset({TemporalLimit.non_utc_zones}),
        "timestamp_us_whole_hour_col": frozenset({TemporalLimit.non_utc_zones}),
        "timestamp_us_sub_hour_col": frozenset({TemporalLimit.sub_hour_offsets, TemporalLimit.non_utc_zones}),
    }
    stored_as_case_ids = frozenset(_CASES)

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return True

    def arrow_types(self, name: str) -> Mapping[str, pa.DataType] | None:
        override = _ARROW_OVERRIDES.get(name)
        if override is not None:
            return {name: override(require("pyarrow", "building Arrow test tables"))}
        return super().arrow_types(name)

    def _validator_frame(self, adapter: FrameworkAdapter) -> Any:
        frame = self.frame(adapter, "validator", _DTYPE_SAMPLE)
        _assert_readback(adapter, frame, _DTYPE_SAMPLE)
        return frame

    def _precision_frame(self, adapter: FrameworkAdapter) -> Any:
        frame = self.frame(adapter, "precision", _PRECISION_SAMPLE)
        _assert_readback(adapter, frame, _PRECISION_SAMPLE)
        return frame

    @staticmethod
    def _validate(framework_instance: Any, frame: Any, feature: Feature, strict: bool = False) -> None:
        """Run the validator with the resolver closure run_validate_output_features binds per call."""
        if strict:
            feature.options.add_to_group(DefaultOptionKeys.strict_type_enforcement, True)
        DataTypeValidator.validate(
            FeatureSet([feature]), lambda col: framework_instance._extract_column_data_type(frame, col)
        )

    @pytest.mark.parametrize("case_id", list(_CASES))
    def test_extended_column_resolves_to_expected_data_type(
        self, adapter: FrameworkAdapter, framework_instance: Any, case_id: str
    ) -> None:
        declared, values = _CASES[case_id]
        data = TypedTestData({case_id: (declared, values)})
        if self.is_unsupported(case_id):
            if case_id in self.stored_as:
                declared = self.stored_as[case_id]
            elif case_id in _TEMPORAL_CASES:
                with self.declared_error(case_id, column=case_id):
                    frame = self.frame(adapter, case_id, data)
                    framework_instance._extract_column_data_type(frame, case_id)
                return
            else:
                self.skip_unsupported_case(case_id)
        frame = self.frame(adapter, case_id, data)
        if case_id not in _ARROW_OVERRIDES:
            _assert_readback(adapter, frame, data)
        assert framework_instance._extract_column_data_type(frame, case_id) == declared

    def test_int_column_int64_declaration_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """An int column declared as INT64 must pass (exact or widened match)."""
        self._validate(framework_instance, self._validator_frame(adapter), Feature.int64_of("int_col"))

    def test_str_column_string_declaration_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """A string column declared as STRING must pass (exact match)."""
        self._validate(framework_instance, self._validator_frame(adapter), Feature.str_of("str_col"))

    def test_str_column_int_declaration_raises_in_strict(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        with pytest.raises(DataTypeMismatchError):
            self._validate(framework_instance, self._validator_frame(adapter), Feature.int64_of("str_col"), strict=True)

    def test_str_column_int_declaration_raises_in_lenient(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        """STRING vs numeric is not loosely compatible: lenient mode only relaxes within numeric and timestamp."""
        with pytest.raises(DataTypeMismatchError):
            self._validate(framework_instance, self._validator_frame(adapter), Feature.int64_of("str_col"))

    def test_untyped_feature_skipped(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """A feature with data_type=None must skip validation regardless of column content."""
        self._validate(framework_instance, self._validator_frame(adapter), Feature.not_typed("str_col"))

    def test_missing_column_skipped(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """A feature naming a column not in the data must not raise (resolver returns None)."""
        self._validate(framework_instance, self._validator_frame(adapter), Feature.int64_of("nonexistent_col"))

    def test_int_column_double_declaration_lenient_passes(
        self, adapter: FrameworkAdapter, framework_instance: Any
    ) -> None:
        """INT64 actual vs DOUBLE declared in lenient mode must pass (numeric widening)."""
        self._validate(framework_instance, self._validator_frame(adapter), Feature.double_of("int_col"))

    def test_int32_column_strict_int32_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        self._validate(framework_instance, self._precision_frame(adapter), Feature.int32_of("int32_col"), strict=True)

    def test_int64_column_strict_int32_raises(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """INT64 actual vs INT32 declared in strict mode must raise (narrowing forbidden)."""
        with pytest.raises(DataTypeMismatchError):
            self._validate(
                framework_instance, self._precision_frame(adapter), Feature.int32_of("int64_col"), strict=True
            )

    def test_int32_column_strict_int64_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """INT32 actual vs INT64 declared in strict mode must pass (widening allowed)."""
        self._validate(framework_instance, self._precision_frame(adapter), Feature.int64_of("int32_col"), strict=True)

    def test_float32_column_strict_float_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        self._validate(framework_instance, self._precision_frame(adapter), Feature.float_of("float32_col"), strict=True)

    def test_float64_column_strict_float_raises(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """DOUBLE actual vs FLOAT declared in strict mode must raise (narrowing forbidden)."""
        with pytest.raises(DataTypeMismatchError):
            self._validate(
                framework_instance, self._precision_frame(adapter), Feature.float_of("float64_col"), strict=True
            )

    def test_float32_column_strict_double_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """FLOAT actual vs DOUBLE declared in strict mode must pass (widening allowed)."""
        self._validate(
            framework_instance, self._precision_frame(adapter), Feature.double_of("float32_col"), strict=True
        )

    def test_timestamp_ms_column_strict_ms_passes(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        self._validate(
            framework_instance,
            self._precision_frame(adapter),
            Feature.timestamp_millis_of("timestamp_ms_col"),
            strict=True,
        )

    def test_timestamp_us_column_strict_ms_raises(self, adapter: FrameworkAdapter, framework_instance: Any) -> None:
        """TIMESTAMP_MICROS actual vs TIMESTAMP_MILLIS declared strict must raise (narrowing)."""
        with pytest.raises(DataTypeMismatchError):
            self._validate(
                framework_instance,
                self._precision_frame(adapter),
                Feature.timestamp_millis_of("timestamp_us_col"),
                strict=True,
            )

    @pytest.mark.parametrize("ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"])
    @pytest.mark.parametrize("case_id", list(_ZONED_CASES))
    def test_zoned_column_keeps_instants_and_zone(
        self,
        adapter: FrameworkAdapter,
        framework_instance: Any,
        monkeypatch: pytest.MonkeyPatch,
        case_id: str,
        ignore_timezone: str | None,
    ) -> None:
        """Instants and zone survive; a declared case raises naming the column and the zone."""
        if ignore_timezone is None:
            monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
        else:
            monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", ignore_timezone)
        zone, zone_name, instants = _ZONED_CASES[case_id]
        values = [None if v is None else v.astimezone(zone) for v in instants]
        data = TypedTestData({case_id: (DataType.TIMESTAMP_MICROS_TZ, values)})
        if self.is_unsupported(case_id):
            with self.declared_error(case_id, column=case_id) as raised:
                self.frame(adapter, case_id, data)
            assert zone_name in str(raised.value)
            return
        frame = self.frame(adapter, case_id, data)
        read = self.column_values(adapter, frame, case_id)
        assert len(read) == len(values)
        for got, want in zip(read, values):
            if want is None:
                assert got is None
            else:
                assert got == want
                assert got.utcoffset() == want.utcoffset()
        semantics = framework_instance.column_semantics(frame, case_id)
        assert semantics is not None
        assert semantics.is_tz_aware
        assert semantics.zone == zone_name
        assert framework_instance._extract_column_data_type(frame, case_id) == DataType.TIMESTAMP_MICROS_TZ

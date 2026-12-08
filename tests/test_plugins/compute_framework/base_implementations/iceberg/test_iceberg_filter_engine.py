import datetime
from decimal import Decimal
from typing import Any, cast
import pytest
import numpy as np
from unittest.mock import Mock, patch

from mloda.user import Feature
from mloda.user import SingleFilter
from mloda.user import FilterType
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_filter_engine import IcebergFilterEngine
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_filter_engine import scan_columns
from mloda._testing.compute_framework.filter_suite import EXPECTED_IDS_MIN, FilterEngineSuite
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda._testing.framework_adapter import FrameworkAdapter, IcebergAdapter
from mloda.provider import Cause
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError

import logging

logger = logging.getLogger(__name__)

try:
    import pyiceberg
    import pyarrow as pa
    import pyarrow.compute as pc
    from pyiceberg.io.pyarrow import UnsupportedPyArrowTypeException
    from pyiceberg.table import Table as IcebergTable
    from pyiceberg.schema import Schema
    from pyiceberg.types import (
        NestedField,
        LongType,
        StringType,
        DoubleType,
        DateType,
        TimestampType,
        StructType,
        FloatType,
        DecimalType,
        IntegerType,
        TimestamptzType,
        BooleanType,
    )
    from pyiceberg.expressions import (
        GreaterThan,
        LessThan,
        GreaterThanOrEqual,
        LessThanOrEqual,
        EqualTo,
        And,
        Or,
        In,
        IsNull,
        IsNaN,
        Reference,
        AlwaysTrue,
    )
    from pyiceberg.expressions.visitors import bind
except ImportError:
    logger.warning("PyIceberg or PyArrow is not installed. Some tests will be skipped.")
    pyiceberg = None  # type: ignore
    pa = None  # type: ignore[assignment, unused-ignore]
    pc = None
    UnsupportedPyArrowTypeException = None  # type: ignore
    IcebergTable = None  # type: ignore
    Schema = None  # type: ignore
    NestedField = None  # type: ignore
    LongType = None  # type: ignore
    StringType = None  # type: ignore
    DoubleType = None  # type: ignore
    DateType = None  # type: ignore
    TimestampType = None  # type: ignore
    StructType = None  # type: ignore
    FloatType = None  # type: ignore
    DecimalType = None  # type: ignore
    IntegerType = None  # type: ignore
    TimestamptzType = None  # type: ignore
    BooleanType = None  # type: ignore
    GreaterThan = None  # type: ignore
    LessThan = None  # type: ignore
    GreaterThanOrEqual = None  # type: ignore
    LessThanOrEqual = None  # type: ignore
    EqualTo = None  # type: ignore
    And = None  # type: ignore
    Or = None  # type: ignore
    In = None  # type: ignore
    IsNull = None  # type: ignore
    IsNaN = None  # type: ignore
    Reference = None  # type: ignore
    AlwaysTrue = None  # type: ignore
    bind = None  # type: ignore


def project_selected_fields(data: Any, selected_fields: Any) -> Any:
    """Mimic a real Iceberg scan's column projection: keep only `selected_fields`, in order, pruning a struct
    root to its requested child field ("b.c" -> root "b" holding only field "c") when that child exists, else
    keeping the root column whole."""
    projected: dict[str, Any] = {}
    for name in selected_fields:
        root, sep, child = name.partition(".")
        if root in projected or root not in data.column_names:
            continue
        if sep and pa.types.is_struct(data[root].type) and child in [f.name for f in data[root].type]:
            child_values = pc.struct_field(data[root], [child]).combine_chunks()
            projected[root] = pa.chunked_array([pa.StructArray.from_arrays([child_values], names=[child])])
        else:
            projected[root] = data[root]
    return pa.table(projected)


def build_mock_iceberg_table(data: Any, schema: Any) -> Mock:
    """Mock IcebergTable whose scan binds row_filter against schema (as a real scan would) and returns data
    projected to `selected_fields` (unfiltered otherwise), as a real scan's `to_arrow()` would."""

    def _scan(*args: Any, **kwargs: Any) -> Mock:
        row_filter = kwargs.get("row_filter", AlwaysTrue())
        bind(schema, row_filter, case_sensitive=True)
        selected_fields = kwargs.get("selected_fields", tuple(field.name for field in schema.fields))
        mock_scan = Mock()
        mock_scan.to_arrow.return_value = project_selected_fields(data, selected_fields)
        return mock_scan

    mock_table = Mock(spec=IcebergTable)
    mock_table.schema.return_value = schema
    mock_table.scan.side_effect = _scan
    return mock_table


class TestIcebergFilterEngine(FilterEngineSuite):
    """Unit tests for the IcebergFilterEngine class."""

    adapter_class = IcebergAdapter
    unsupported_cases = {
        "filter_berlin_utc_bound": (Cause.BACKEND, "Iceberg rejects non-UTC time zones"),
        "filter_berlin_same_zone_bound": (Cause.BACKEND, "Iceberg rejects non-UTC time zones"),
        "filter_plus2_utc_bound": (Cause.BACKEND, "Iceberg rejects non-UTC time zones"),
        "filter_plus2_same_zone_bound": (Cause.BACKEND, "Iceberg rejects non-UTC time zones"),
        "filter_ns_utc_bound": (Cause.BACKEND, "Iceberg v2 tables hold no ns timestamps"),
        "filter_dst": (Cause.BACKEND, "Iceberg rejects non-UTC time zones"),
    }

    @classmethod
    def unsupported_error_types(cls) -> tuple[type[BaseException], ...]:
        return (*super().unsupported_error_types(), UnsupportedPyArrowTypeException)

    @pytest.fixture(autouse=True)
    def _require_iceberg(self) -> None:
        """The mock-based extra tests build no adapter, so they need their own availability guard."""
        pytest.importorskip("pyiceberg")
        pytest.importorskip("pyarrow")

    def per_filter_frame(self, adapter: FrameworkAdapter, frame: Any) -> Any:
        """The do_* methods run on the Arrow table a scan returns; apply_filters gets the real Iceberg table."""
        return cast(IcebergAdapter, adapter).to_table(frame)

    def apply_filters_names(self) -> list[str]:
        # Iceberg's pushdown projects to the feature names, so id and name must be requested.
        return ["id", "age", "name", "category"]

    @pytest.fixture
    def mock_source_data(self) -> Any:
        return pa.table(
            {
                "id": [1, 2, 3, 4, 5],
                "age": [25, 30, 35, 40, 45],
                "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
                "category": ["A", "B", "A", "C", "B"],
            }
        )

    @pytest.fixture
    def sample_schema(self) -> Any:
        return Schema(
            NestedField(1, "id", LongType(), required=False),
            NestedField(2, "age", LongType(), required=False),
            NestedField(3, "name", StringType(), required=False),
            NestedField(4, "category", StringType(), required=False),
        )

    @pytest.fixture
    def mock_iceberg_table(self, mock_source_data: Any, sample_schema: Any) -> Mock:
        """Mock Iceberg table whose scan returns mock_source_data projected to selected_fields, row-unfiltered;
        row filtering happens in the PyArrow re-pass."""
        return build_mock_iceberg_table(mock_source_data, sample_schema)

    @pytest.fixture
    def mock_feature_set(self) -> Mock:
        """Create a mock feature set for testing."""
        mock_feature_set = Mock()
        mock_feature_set.get_all_names.return_value = ["age", "name", "category"]
        mock_feature_set.link_index_columns = frozenset()
        return mock_feature_set

    @pytest.mark.parametrize(
        "filter_type,parameter,expected_expression",
        [
            pytest.param(
                FilterType.EQUAL,
                {"value": 30},
                lambda: EqualTo(Reference("age"), 30),
                id="equal",
            ),
            pytest.param(
                FilterType.MIN,
                {"value": 25},
                lambda: GreaterThanOrEqual(Reference("age"), 25),
                id="min",
            ),
            pytest.param(
                FilterType.MAX,
                {"value": 50},
                lambda: LessThanOrEqual(Reference("age"), 50),
                id="max_simple",
            ),
            pytest.param(
                FilterType.MAX,
                {"max": 50, "max_exclusive": True},
                lambda: LessThanOrEqual(Reference("age"), 50),
                id="max_exclusive_pushed_inclusive",
            ),
            pytest.param(
                FilterType.RANGE,
                {"min": 25, "max": 50, "max_exclusive": False},
                lambda: And(GreaterThanOrEqual(Reference("age"), 25), LessThanOrEqual(Reference("age"), 50)),
                id="range",
            ),
            pytest.param(
                FilterType.RANGE,
                {"min": 25, "max": 50, "max_exclusive": True},
                lambda: And(GreaterThanOrEqual(Reference("age"), 25), LessThanOrEqual(Reference("age"), 50)),
                id="range_exclusive_pushed_inclusive",
            ),
            pytest.param(
                FilterType.CATEGORICAL_INCLUSION,
                {"values": [30, 40]},
                lambda: In(Reference("age"), {30, 40}),
                id="categorical_inclusion",
            ),
            pytest.param(
                FilterType.CATEGORICAL_INCLUSION,
                {"values": [30, None]},
                lambda: Or(In(Reference("age"), {30}), IsNull(Reference("age")), IsNaN(Reference("age"))),
                id="categorical_inclusion_with_none",
            ),
            pytest.param(
                FilterType.CATEGORICAL_INCLUSION,
                {"values": [30.0, float("nan")]},
                lambda: Or(In(Reference("age"), {30.0}), IsNull(Reference("age")), IsNaN(Reference("age"))),
                id="categorical_inclusion_with_nan",
            ),
        ],
    )
    def test_build_iceberg_expression(
        self, filter_type: FilterType, parameter: dict[str, Any], expected_expression: Any
    ) -> None:
        """pyiceberg unbound predicates compare by value, so the exact expression is asserted."""
        feature = Feature("age")
        single_filter = SingleFilter(feature, filter_type, parameter)

        expression = IcebergFilterEngine._build_iceberg_expression(single_filter)

        assert expression == expected_expression()

    def test_build_iceberg_expression_unsupported(self) -> None:
        """Test that an unsupported filter type raises NotImplementedError."""
        feature = Feature("name")
        filter_type = FilterType.REGEX
        parameter = {"value": "^A"}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(NotImplementedError):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_equal_missing_value_raises(self) -> None:
        """EQUAL with no value must raise ValueError, not silently return None."""
        feature = Feature("age")
        filter_type = FilterType.EQUAL
        parameter = {"invalid": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="Filter parameter 'value' not found"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_min_missing_value_raises(self) -> None:
        """MIN with no value must raise ValueError, not silently return None."""
        feature = Feature("age")
        filter_type = FilterType.MIN
        parameter = {"invalid": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="Filter parameter 'value' not found"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_max_missing_value_raises(self) -> None:
        """MAX with neither value nor max must raise ValueError, matching the base engine's message."""
        feature = Feature("age")
        filter_type = FilterType.MAX
        parameter = {"invalid": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="No valid filter parameter found"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_max_with_min_raises(self) -> None:
        """MAX with both min and max present must raise ValueError instead of silently dropping min."""
        feature = Feature("age")
        filter_type = FilterType.MAX
        parameter = {"min": 25, "max": 50}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="not supported as max filter"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_range_missing_both_raises(self) -> None:
        """RANGE with neither min nor max must raise ValueError, not silently return None."""
        feature = Feature("age")
        filter_type = FilterType.RANGE
        parameter = {"invalid": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="not supported"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_range_missing_max_raises(self) -> None:
        """RANGE requires both bounds; a min-only range must raise ValueError."""
        feature = Feature("age")
        filter_type = FilterType.RANGE
        parameter = {"min": 25}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="not supported"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_build_iceberg_expression_range_missing_min_raises(self) -> None:
        """RANGE requires both bounds; a max-only range must raise ValueError."""
        feature = Feature("age")
        filter_type = FilterType.RANGE
        parameter = {"max": 50}
        single_filter = SingleFilter(feature, filter_type, parameter)

        with pytest.raises(ValueError, match="not supported"):
            IcebergFilterEngine._build_iceberg_expression(single_filter)

    def test_extract_parameter_value(self) -> None:
        """Test extracting parameter values."""
        feature = Feature("age")
        filter_type = FilterType.EQUAL
        parameter = {"value": 30}
        single_filter = SingleFilter(feature, filter_type, parameter)

        value = IcebergFilterEngine._extract_parameter_value(single_filter, "value")
        assert value == 30

        # Test missing parameter
        missing_value = IcebergFilterEngine._extract_parameter_value(single_filter, "missing")
        assert missing_value is None

    def test_has_parameter(self) -> None:
        """Test checking if parameter exists."""
        feature = Feature("age")
        filter_type = FilterType.MAX
        parameter = {"max": 50, "max_exclusive": True}
        single_filter = SingleFilter(feature, filter_type, parameter)

        assert IcebergFilterEngine._has_parameter(single_filter, "max") is True
        assert IcebergFilterEngine._has_parameter(single_filter, "max_exclusive") is True
        assert IcebergFilterEngine._has_parameter(single_filter, "missing") is False

    def test_apply_filters_iceberg_table(self, mock_iceberg_table: Mock, mock_feature_set: Mock) -> None:
        """Test applying filters to Iceberg table."""
        # Create filters
        age_filter = SingleFilter(Feature("age"), FilterType.MIN, {"value": 25})
        mock_feature_set.filters = [age_filter]

        # Apply filters
        result = IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        mock_iceberg_table.scan.assert_called_once()
        call_args = mock_iceberg_table.scan.call_args
        assert "row_filter" in call_args.kwargs
        assert call_args.kwargs["row_filter"] == GreaterThanOrEqual(Reference("age"), 25)

        # "id" is an unrelated schema column and must not be selected.
        assert call_args.kwargs["selected_fields"] == ("age", "name", "category")

        # The PyArrow re-pass over the scan result keeps every row (age >= 25 matches all).
        assert result["age"].to_pylist() == [25, 30, 35, 40, 45]
        # "id" was never selected, so the scan result carries no "id" column to leak.
        assert "id" not in result.column_names

    def test_apply_filters_iceberg_table_selected_fields_include_link_index_column(
        self, mock_iceberg_table: Mock, mock_feature_set: Mock
    ) -> None:
        """A link index column present in the schema but not a feature of this step is still selected."""
        age_filter = SingleFilter(Feature("age"), FilterType.MIN, {"value": 25})
        mock_feature_set.filters = [age_filter]
        mock_feature_set.link_index_columns = frozenset({"id"})

        IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        call_args = mock_iceberg_table.scan.call_args
        assert set(call_args.kwargs["selected_fields"]) == {"age", "name", "category", "id"}

    def test_apply_filters_iceberg_table_selected_fields_include_multi_output_columns(
        self, mock_source_data: Any, mock_feature_set: Mock
    ) -> None:
        """A schema column named '<feature>~0' (multi-output) is selected alongside its base feature."""
        age_filter = SingleFilter(Feature("age"), FilterType.MIN, {"value": 25})
        mock_feature_set.filters = [age_filter]

        schema = Schema(
            NestedField(1, "id", LongType(), required=False),
            NestedField(2, "age", LongType(), required=False),
            NestedField(3, "name~0", StringType(), required=False),
            NestedField(4, "category", StringType(), required=False),
        )
        data = mock_source_data.append_column("name~0", mock_source_data["name"])
        mock_iceberg_table = build_mock_iceberg_table(data, schema)

        IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        call_args = mock_iceberg_table.scan.call_args
        # "name~0" is the multi-output column and must be selected too.
        assert set(call_args.kwargs["selected_fields"]) == {"age", "category", "name~0"}
        assert "id" not in call_args.kwargs["selected_fields"]

    def test_apply_filters_non_iceberg_table(self, mock_feature_set: Mock) -> None:
        """Test applying filters to non-Iceberg data falls back to parent method."""
        non_iceberg_data = "not_iceberg_table"
        mock_feature_set.filters = []

        # This should fall back to the parent class method
        with patch.object(IcebergFilterEngine.__bases__[0], "apply_filters") as mock_parent:
            mock_parent.return_value = "filtered_data"
            result = IcebergFilterEngine.apply_filters(non_iceberg_data, mock_feature_set)

            mock_parent.assert_called_once_with(non_iceberg_data, mock_feature_set)
            assert result == "filtered_data"

    def test_apply_filters_no_filters(self, mock_iceberg_table: Mock, mock_feature_set: Mock) -> None:
        """Test applying filters when no filters are present."""
        mock_feature_set.filters = None

        result = IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        # Should return original data without calling scan
        assert result is mock_iceberg_table
        mock_iceberg_table.scan.assert_not_called()

    def test_apply_filters_empty_filters(self, mock_iceberg_table: Mock, mock_feature_set: Mock) -> None:
        """Test applying filters when filter list is empty."""
        mock_feature_set.filters = []

        result = IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        # Should return original data without calling scan
        assert result is mock_iceberg_table
        mock_iceberg_table.scan.assert_not_called()

    def test_apply_filters_multiple_filters(self, mock_iceberg_table: Mock, mock_feature_set: Mock) -> None:
        """Test applying multiple filters."""
        # Create multiple filters
        age_filter = SingleFilter(Feature("age"), FilterType.MIN, {"value": 25})
        name_filter = SingleFilter(Feature("name"), FilterType.EQUAL, {"value": "Alice"})
        mock_feature_set.filters = [age_filter, name_filter]

        # Apply filters
        result = IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        mock_iceberg_table.scan.assert_called_once()
        call_args = mock_iceberg_table.scan.call_args
        assert "row_filter" in call_args.kwargs
        assert call_args.kwargs["row_filter"] == And(
            GreaterThanOrEqual(Reference("age"), 25), EqualTo(Reference("name"), "Alice")
        )
        assert result["age"].to_pylist() == [25]

    def test_apply_filters_filtered_features(self, mock_iceberg_table: Mock, mock_feature_set: Mock) -> None:
        """Test applying filters where some features are not in the feature set."""
        # Create filter for feature not in feature set
        unknown_filter = SingleFilter(Feature("unknown_column"), FilterType.EQUAL, {"value": "test"})
        age_filter = SingleFilter(Feature("age"), FilterType.MIN, {"value": 25})
        mock_feature_set.filters = [unknown_filter, age_filter]

        # Apply filters
        result = IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        # Should only apply the age filter (unknown_column is not in get_all_names)
        mock_iceberg_table.scan.assert_called_once()
        call_args = mock_iceberg_table.scan.call_args
        assert call_args.kwargs["row_filter"] == GreaterThanOrEqual(Reference("age"), 25)
        assert result["age"].to_pylist() == [25, 30, 35, 40, 45]

    @pytest.mark.parametrize(
        "filters,expected_row_filter,expected_ages",
        [
            pytest.param(
                [
                    SingleFilter(Feature("age"), FilterType.MIN, {"value": 30}),
                    SingleFilter(Feature("category"), FilterType.CATEGORICAL_INCLUSION, {"values": ["A", "B"]}),
                ],
                lambda: And(GreaterThanOrEqual(Reference("age"), 30), In(Reference("category"), {"A", "B"})),
                [30, 35, 45],
                id="min_pushed_plus_categorical_inclusion",
            ),
            pytest.param(
                [
                    SingleFilter(Feature("age"), FilterType.MIN, {"value": 30}),
                    SingleFilter(Feature("name"), FilterType.REGEX, {"value": "^[A-C]"}),
                ],
                lambda: GreaterThanOrEqual(Reference("age"), 30),
                [30, 35],
                id="min_pushed_plus_regex",
            ),
            pytest.param(
                [SingleFilter(Feature("category"), FilterType.CATEGORICAL_INCLUSION, {"values": ["A", "B"]})],
                lambda: In(Reference("category"), {"A", "B"}),
                [25, 30, 35, 45],
                id="categorical_inclusion_only_pushed",
            ),
        ],
    )
    def test_apply_filters_non_pushdown_types_via_pyarrow_pass(
        self,
        mock_iceberg_table: Mock,
        mock_feature_set: Mock,
        filters: list[SingleFilter],
        expected_row_filter: Any,
        expected_ages: list[int],
    ) -> None:
        """Categorical inclusion is pushed; regex is not but is applied on the scan result."""
        mock_feature_set.filters = filters

        result = IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        mock_iceberg_table.scan.assert_called_once()
        call_args = mock_iceberg_table.scan.call_args
        assert call_args.kwargs["row_filter"] == expected_row_filter()
        assert result["age"].to_pylist() == expected_ages

    def test_apply_filters_custom_filter_type_raises(self, mock_iceberg_table: Mock, mock_feature_set: Mock) -> None:
        """A filter type with no Iceberg pushdown and no PyArrow method reaches do_custom_filter."""
        custom_filter = SingleFilter(Feature("age"), "custom_op", {"value": 1})
        mock_feature_set.filters = [custom_filter]

        with pytest.raises(NotImplementedError, match="Custom filtering is not supported"):
            IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

    @pytest.mark.parametrize(
        "filter_feature,expected_match",
        [
            pytest.param(
                SingleFilter(Feature("age"), FilterType.EQUAL, {"invalid": 30}),
                "Filter parameter 'value' not found",
                id="equal",
            ),
            pytest.param(
                SingleFilter(Feature("age"), FilterType.MIN, {"min": 30}),
                "Filter parameter 'value' not found",
                id="min_rejects_min_key",
            ),
            pytest.param(
                SingleFilter(Feature("category"), FilterType.CATEGORICAL_INCLUSION, {"invalid": ["A"]}),
                "Filter parameter 'values' not found",
                id="categorical_inclusion",
            ),
        ],
    )
    def test_apply_filters_missing_value_raises(
        self, mock_iceberg_table: Mock, mock_feature_set: Mock, filter_feature: SingleFilter, expected_match: str
    ) -> None:
        """apply_filters must not silently drop a malformed filter and return the unfiltered table."""
        mock_feature_set.filters = [filter_feature]

        with pytest.raises(ValueError, match=expected_match):
            IcebergFilterEngine.apply_filters(mock_iceberg_table, mock_feature_set)

        # An unfiltered scan would indicate the filter was silently dropped instead of raising.
        mock_iceberg_table.scan.assert_not_called()

    @staticmethod
    def _ts_feature_set(filters: list[SingleFilter], names: list[str]) -> Mock:
        feature_set = Mock()
        feature_set.get_all_names.return_value = names
        feature_set.link_index_columns = frozenset()
        feature_set.filters = filters
        return feature_set

    @pytest.mark.parametrize("as_text", [False, True], ids=["datetime", "text"])
    @pytest.mark.parametrize("kind", ["range", "min", "max", "equal", "categorical_inclusion"])
    @pytest.mark.parametrize(
        "column_aware", [True, False], ids=["aware_column_naive_bound", "naive_column_aware_bound"]
    )
    def test_apply_filters_rejects_mismatched_timezone_before_scan(
        self, time_data: Any, naive_time_data: Any, kind: str, column_aware: bool, as_text: bool
    ) -> None:
        frame = time_data if column_aware else naive_time_data
        feature_set = self._ts_feature_set(
            [self._temporal_filter(kind, aware=not column_aware, as_text=as_text)], ["id", "ts"]
        )

        with patch.object(frame, "scan", wraps=frame.scan) as scan_spy:
            with pytest.raises(ValueError, match="incompatible timezone awareness"):
                IcebergFilterEngine.apply_filters(frame, feature_set)

        scan_spy.assert_not_called()

    def test_apply_filters_rejects_non_time_text_bound_before_scan(self, time_data: Any) -> None:
        bad = SingleFilter(Feature("ts"), FilterType.MIN, {"value": "yesterday"})
        feature_set = self._ts_feature_set([bad], ["id", "ts"])

        with patch.object(time_data, "scan", wraps=time_data.scan) as scan_spy:
            with pytest.raises(TimeValueError, match="ts"):
                IcebergFilterEngine.apply_filters(time_data, feature_set)

        scan_spy.assert_not_called()

    @pytest.mark.parametrize("kind", ["range", "min", "max", "equal", "categorical_inclusion"])
    def test_apply_filters_pushes_iso_text_bounds_like_datetime_bounds(self, time_data: Any, kind: str) -> None:
        """An ISO text bound is parsed before pushdown, so it builds the same row filter as a datetime bound."""
        row_filters = []
        for as_text in (True, False):
            feature_set = self._ts_feature_set([self._temporal_filter(kind, aware=True, as_text=as_text)], ["id", "ts"])
            with patch.object(time_data, "scan", wraps=time_data.scan) as scan_spy:
                IcebergFilterEngine.apply_filters(time_data, feature_set)
            row_filters.append(scan_spy.call_args.kwargs["row_filter"])

        assert row_filters[0] == row_filters[1]
        assert row_filters[0] != AlwaysTrue()

    def test_apply_filters_matching_timezone_scans(self, time_data: Any) -> None:
        feature_set = self._ts_feature_set([self._temporal_filter("min", aware=True)], ["id", "ts"])

        with patch.object(time_data, "scan", wraps=time_data.scan) as scan_spy:
            result = IcebergFilterEngine.apply_filters(time_data, feature_set)

        scan_spy.assert_called_once()
        assert sorted(result["id"].to_pylist()) == EXPECTED_IDS_MIN

    @pytest.mark.parametrize(
        ("bound", "match"),
        [
            pytest.param(
                datetime.datetime(2024, 1, 2, tzinfo=datetime.UTC), "incompatible timezone awareness", id="aware"
            ),
            pytest.param(datetime.datetime(2024, 1, 2), "date with a timestamp", id="naive"),
        ],
    )
    def test_apply_filters_rejects_unpushed_datetime_bound_on_date_column_before_scan(
        self, adapter: FrameworkAdapter, bound: datetime.datetime, match: str
    ) -> None:
        dates = [datetime.date(2024, 1, day) for day in (1, 2, 3)]
        frame = self.frame(
            adapter, "date", TypedTestData({"id": (DataType.INT64, [1, 2, 3]), "d": (DataType.DATE, dates)})
        )
        feature_set = self._ts_feature_set(
            [SingleFilter(Feature("d"), FilterType.EQUAL, {"value": bound})], ["id", "d"]
        )

        with patch.object(frame, "scan", wraps=frame.scan) as scan_spy:
            with pytest.raises(ValueError, match=match):
                IcebergFilterEngine.apply_filters(frame, feature_set)

        scan_spy.assert_not_called()

    def test_unsupported_filter_methods(self) -> None:
        """Test that unsupported filter methods raise NotImplementedError."""
        mock_data = Mock()
        mock_filter = Mock()

        with pytest.raises(NotImplementedError, match="Custom filtering is not supported"):
            IcebergFilterEngine.do_custom_filter(mock_data, mock_filter)


@pytest.mark.skipif(
    pyiceberg is None or pa is None, reason="PyIceberg or PyArrow is not installed. Skipping this test."
)
class TestIcebergFilterEngineStructAndTypePinning:
    """Type-exact pushdown decisions and nested-field survival, on one 4-row table."""

    @pytest.fixture
    def struct_schema(self) -> Any:
        return Schema(
            NestedField(1, "l", LongType(), required=False),
            NestedField(2, "x", DoubleType(), required=False),
            NestedField(3, "d", DateType(), required=False),
            NestedField(4, "ts", TimestampType(), required=False),
            NestedField(5, "b", StructType(NestedField(6, "c", LongType(), required=False)), required=False),
            NestedField(7, "f", FloatType(), required=False),
            NestedField(8, "dec", DecimalType(10, 2), required=False),
            NestedField(9, "i", IntegerType(), required=False),
            NestedField(10, "tz", TimestamptzType(), required=False),
            NestedField(11, "bo", BooleanType(), required=False),
        )

    @pytest.fixture
    def struct_data(self) -> Any:
        return pa.table(
            {
                "l": pa.array([1, 2, 3, 4], type=pa.int64()),
                "x": pa.array([1.0, 2.0, float("nan"), None], type=pa.float64()),
                "d": pa.array(
                    [
                        datetime.date(2024, 1, 1),
                        datetime.date(2024, 1, 2),
                        datetime.date(2024, 1, 3),
                        datetime.date(2024, 1, 4),
                    ],
                    type=pa.date32(),
                ),
                "ts": pa.array(
                    [
                        datetime.datetime(2024, 1, 1),
                        datetime.datetime(2024, 1, 2),
                        datetime.datetime(2024, 1, 3),
                        datetime.datetime(2024, 1, 4),
                    ],
                    type=pa.timestamp("us"),
                ),
                "b": pa.array(
                    [{"c": 100}, {"c": 200}, None, {"c": 400}],
                    type=pa.struct([("c", pa.int64())]),
                ),
                "f": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float32()),
                "dec": pa.array(
                    [Decimal("1.00"), Decimal("2.00"), Decimal("3.00"), Decimal("4.00")],
                    type=pa.decimal128(10, 2),
                ),
                "i": pa.array([1, 2, 3, 4], type=pa.int32()),
                "tz": pa.array(
                    [
                        datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC),
                        datetime.datetime(2024, 1, 2, tzinfo=datetime.UTC),
                        datetime.datetime(2024, 1, 3, tzinfo=datetime.UTC),
                        datetime.datetime(2024, 1, 4, tzinfo=datetime.UTC),
                    ],
                    type=pa.timestamp("us", tz="UTC"),
                ),
                "bo": pa.array([True, False, True, False], type=pa.bool_()),
            }
        )

    @pytest.fixture
    def mock_struct_table(self, struct_data: Any, struct_schema: Any) -> Mock:
        return build_mock_iceberg_table(struct_data, struct_schema)

    @pytest.fixture
    def struct_feature_set(self) -> Mock:
        mock_feature_set = Mock()
        mock_feature_set.get_all_names.return_value = ["l", "x", "d", "ts", "b.c", "f", "dec", "i", "tz", "bo"]
        mock_feature_set.link_index_columns = frozenset()
        return mock_feature_set

    @pytest.mark.parametrize(
        "filter_feature,expected_row_filter,expected_l,expected_bc",
        [
            pytest.param(
                lambda: SingleFilter(Feature("l"), FilterType.MIN, {"value": 2.5}),
                lambda: AlwaysTrue(),
                [3, 4],
                [None, 400],
                id="min_float_on_long_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("x"), FilterType.EQUAL, {"value": float("nan")}),
                lambda: AlwaysTrue(),
                [],
                [],
                id="equal_nan_on_double_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("l"), FilterType.EQUAL, {"value": np.int64(2)}),
                lambda: AlwaysTrue(),
                [2],
                [200],
                id="equal_numpy_int64_on_long_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("l"), FilterType.CATEGORICAL_INCLUSION, {"values": [True]}),
                lambda: AlwaysTrue(),
                [1],
                [100],
                id="categorical_bool_on_long_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(
                    Feature("l"), FilterType.CATEGORICAL_INCLUSION, {"values": [np.int64(2), np.int64(3)]}
                ),
                lambda: AlwaysTrue(),
                [2, 3],
                [200, None],
                id="categorical_numpy_int64_on_long_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("x"), FilterType.CATEGORICAL_INCLUSION, {"values": [1.0, None]}),
                lambda: Or(In(Reference("x"), {1.0}), IsNull(Reference("x")), IsNaN(Reference("x"))),
                [1, 3, 4],
                [100, None, 400],
                id="categorical_with_null_on_double_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(
                    Feature("d"),
                    FilterType.RANGE,
                    {"min": datetime.date(2024, 1, 2), "max": datetime.date(2024, 1, 3), "max_exclusive": False},
                ),
                lambda: And(
                    GreaterThanOrEqual(Reference("d"), datetime.date(2024, 1, 2)),
                    LessThanOrEqual(Reference("d"), datetime.date(2024, 1, 3)),
                ),
                [2, 3],
                [200, None],
                id="range_date_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("ts"), FilterType.MIN, {"value": datetime.datetime(2024, 1, 3)}),
                lambda: GreaterThanOrEqual(Reference("ts"), datetime.datetime(2024, 1, 3)),
                [3, 4],
                [None, 400],
                id="min_naive_datetime_on_timestamp_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("b.c"), FilterType.EQUAL, {"value": 200}),
                lambda: EqualTo(Reference("b.c"), 200),
                [2],
                [200],
                id="equal_on_nested_struct_field_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("x"), FilterType.MAX, {"max": 2.0, "max_exclusive": True}),
                lambda: LessThanOrEqual(Reference("x"), 2.0),
                [1],
                [100],
                id="max_exclusive_on_double_pushed_inclusive",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("f"), FilterType.MIN, {"value": 1.5}),
                lambda: AlwaysTrue(),
                [2, 3, 4],
                [200, None, 400],
                id="min_float32_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("dec"), FilterType.MIN, {"value": Decimal("1.50")}),
                lambda: AlwaysTrue(),
                [2, 3, 4],
                [200, None, 400],
                id="min_decimal_not_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("i"), FilterType.EQUAL, {"value": 2}),
                lambda: EqualTo(Reference("i"), 2),
                [2],
                [200],
                id="equal_int32_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(
                    Feature("tz"),
                    FilterType.MIN,
                    {"value": datetime.datetime(2024, 1, 3, tzinfo=datetime.UTC)},
                ),
                lambda: GreaterThanOrEqual(Reference("tz"), datetime.datetime(2024, 1, 3, tzinfo=datetime.UTC)),
                [3, 4],
                [None, 400],
                id="min_aware_datetime_on_timestamptz_pushed",
            ),
            pytest.param(
                lambda: SingleFilter(Feature("bo"), FilterType.EQUAL, {"value": True}),
                lambda: EqualTo(Reference("bo"), True),
                [1, 3],
                [100, None],
                id="equal_bool_pushed",
            ),
        ],
    )
    def test_apply_filters_struct_field_and_type_pinning(
        self,
        mock_struct_table: Mock,
        struct_feature_set: Mock,
        filter_feature: Any,
        expected_row_filter: Any,
        expected_l: list[int],
        expected_bc: list[Any],
    ) -> None:
        """A filter is pushed only on exact-type match; b.c (nested, dropped by the plain scan) is kept when any filter applies."""
        struct_feature_set.filters = [filter_feature()]

        result = IcebergFilterEngine.apply_filters(mock_struct_table, struct_feature_set)

        mock_struct_table.scan.assert_called_once()
        call_args = mock_struct_table.scan.call_args
        assert call_args.kwargs["row_filter"] == expected_row_filter()
        # Schema order, "b" (the struct column itself) excluded since only "b.c" is a requested feature.
        assert call_args.kwargs["selected_fields"] == ("l", "x", "d", "ts", "b.c", "f", "dec", "i", "tz", "bo")
        assert result["l"].to_pylist() == expected_l
        assert result["b.c"].to_pylist() == expected_bc

    def test_apply_filters_struct_selected_fields_include_link_index_column_not_a_feature(
        self, mock_struct_table: Mock, struct_feature_set: Mock
    ) -> None:
        """ "b" (the struct column) is not a feature, but is selected when it is a link index column."""
        struct_feature_set.filters = [SingleFilter(Feature("l"), FilterType.EQUAL, {"value": 2})]
        struct_feature_set.link_index_columns = frozenset({"b"})

        IcebergFilterEngine.apply_filters(mock_struct_table, struct_feature_set)

        call_args = mock_struct_table.scan.call_args
        assert "b" in call_args.kwargs["selected_fields"]


@pytest.mark.skipif(
    pyiceberg is None or pa is None, reason="PyIceberg or PyArrow is not installed. Skipping this test."
)
class TestScanColumnsProjection:
    """scan_columns must return exactly the requested column names, in order, with no pruned struct root."""

    def test_returns_requested_names_only_no_leftover_struct_root(self) -> None:
        def _scan(*args: Any, **kwargs: Any) -> Mock:
            full = pa.table(
                {
                    "id": [1, 2],
                    "b": pa.array([{"c": 10}, {"c": 20}], type=pa.struct([("c", pa.int64())])),
                }
            )
            mock_scan = Mock()
            mock_scan.to_arrow.return_value = project_selected_fields(full, kwargs["selected_fields"])
            return mock_scan

        mock_table = Mock(spec=IcebergTable)
        mock_table.scan.side_effect = _scan

        result = scan_columns(mock_table, ("id", "b.c"))

        assert result.column_names == ["id", "b.c"]

    _COLS = ("s", "l", "st.x")

    @staticmethod
    def _typed_table(rows: int) -> "pa.Table":
        schema = pa.schema([("s", pa.string()), ("l", pa.list_(pa.string())), ("st", pa.struct([("x", pa.string())]))])
        data = {"s": ["a"] * rows, "l": [["p"]] * rows, "st": [{"x": "q"}] * rows}
        return pa.table(data, schema=schema)

    def test_row_filter_matching_nothing_keeps_schema(self, iceberg_adapter: Any) -> None:
        table = iceberg_adapter.from_arrow(self._typed_table(1))
        unfiltered = scan_columns(table, self._COLS)
        filtered = scan_columns(table, self._COLS, row_filter=EqualTo("s", "zzz"))
        assert filtered.num_rows == 0
        assert filtered.schema == unfiltered.schema

    def test_zero_row_table_keeps_schema_of_non_empty_table(self, iceberg_adapter: Any) -> None:
        full = iceberg_adapter.from_arrow(self._typed_table(1))
        empty = iceberg_adapter.from_arrow(self._typed_table(0))
        assert scan_columns(empty, self._COLS).schema == scan_columns(full, self._COLS).schema

    @pytest.mark.parametrize("column", ["ts", "s"])
    def test_classifier_matches_on_iceberg_table_and_arrow_table(self, iceberg_adapter: Any, column: str) -> None:
        from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_framework import IcebergFramework

        arrow = pa.table({"ts": pa.array([1, 2], pa.timestamp("us", tz="UTC")), "s": ["a", "b"]})
        table = iceberg_adapter.from_arrow(arrow)
        on_iceberg = IcebergFramework.column_classifier(table, column)
        assert on_iceberg is not None
        assert on_iceberg == IcebergFramework.column_classifier(arrow, column)
        assert IcebergFilterEngine.column_classifier(table, column) == on_iceberg


@pytest.mark.skipif(
    pyiceberg is not None and pa is not None, reason="PyIceberg and PyArrow are installed. Skipping unavailable test."
)
class TestIcebergFilterEngineUnavailable:
    """Test behavior when PyIceberg expressions are not available."""

    def test_build_iceberg_expression_unavailable(self) -> None:
        """Test building expression when Iceberg expressions are not available."""
        with patch("mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_filter_engine.EqualTo", None):
            feature = Feature("age")
            filter_type = FilterType.EQUAL
            parameter = {"value": 30}
            single_filter = SingleFilter(feature, filter_type, parameter)

            expression = IcebergFilterEngine._build_iceberg_expression(single_filter)
            assert expression is None

from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import copy
from uuid import uuid4

import numpy as np
import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import Feature
from mloda.user import GlobalFilter
from mloda.user import SingleFilter
from mloda.user import FilterType
from mloda.core.filter.filter_parameter import FilterParameterImpl


class TestGlobalFilter:
    def setup_method(self) -> None:
        """Set up test variables."""
        self.global_filter = GlobalFilter()
        self.feature = Feature("age")
        self.filter_type = FilterType.RANGE
        self.parameter = {"min": 25, "max": 50}

    def test_add_single_filter(self) -> None:
        """Test adding a filter to the GlobalFilter config."""
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)

        # Assert that the filter has been added
        assert len(self.global_filter.filters) == 1
        added_filter = next(iter(self.global_filter.filters))  # Get the added SingleFilter
        assert isinstance(added_filter, SingleFilter)
        assert added_filter.filter_feature == self.feature
        assert added_filter.filter_type == "range"
        assert isinstance(added_filter.parameter, FilterParameterImpl)
        assert added_filter.parameter.min_value == 25
        assert added_filter.parameter.max_value == 50

    def test_adding_identical_filters(self) -> None:
        """Test that adding identical filters doesn't duplicate them in the config set."""
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)

        # Assert that only one filter is added due to set behavior
        assert len(self.global_filter.filters) == 1

    def test_adding_different_filters(self) -> None:
        """Test that adding different filters works correctly."""
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)
        self.global_filter.add_filter(Feature("salary"), FilterType.EQUAL, {"value": 50000})

        # Assert that two distinct filters have been added
        assert len(self.global_filter.filters) == 2

    def test_filter_config_empty(self) -> None:
        """Test that the GlobalFilter starts with an empty config."""
        assert len(self.global_filter.filters) == 0


class TestGlobalFilterTimeTravel:
    def setup_method(self) -> None:
        """Set up test variables."""
        self.global_filter = GlobalFilter()
        self.feature = Feature("age")
        self.filter_type = FilterType.RANGE
        self.parameter = {"min": 25, "max": 50}

    def test_add_single_filter(self) -> None:
        """Test adding a filter to the GlobalFilter config."""
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)

        # Assert that the filter has been added
        assert len(self.global_filter.filters) == 1
        added_filter = next(iter(self.global_filter.filters))  # Get the added SingleFilter
        assert isinstance(added_filter, SingleFilter)
        assert added_filter.filter_feature == self.feature
        assert added_filter.filter_type == "range"
        assert isinstance(added_filter.parameter, FilterParameterImpl)
        assert added_filter.parameter.min_value == 25
        assert added_filter.parameter.max_value == 50

    def test_adding_identical_filters(self) -> None:
        """Test that adding identical filters doesn't duplicate them in the config set."""
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)

        # Assert that only one filter is added due to set behavior
        assert len(self.global_filter.filters) == 1

    def test_adding_different_filters(self) -> None:
        """Test that adding different filters works correctly."""
        self.global_filter.add_filter(self.feature, self.filter_type, self.parameter)
        self.global_filter.add_filter(Feature("salary"), FilterType.EQUAL, {"value": 50000})

        # Assert that two distinct filters have been added
        assert len(self.global_filter.filters) == 2

    def test_filter_config_empty(self) -> None:
        """Test that the GlobalFilter starts with an empty config."""
        assert len(self.global_filter.filters) == 0

    def test_add_time_and_time_travel_filters(self) -> None:
        """Test adding time and time-travel filters."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        valid_from = datetime(2022, 1, 1, tzinfo=UTC)
        valid_to = datetime(2022, 12, 31, tzinfo=UTC)

        self.global_filter.add_time_and_time_travel_filters(event_from, event_to, valid_from, valid_to)

        # Assert that two filters have been added
        assert len(self.global_filter.filters) == 2

    def test_add_time_and_time_travel_filters_with_custom_features(self) -> None:
        """Test adding time and time-travel filters with custom feature names."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        valid_from = datetime(2022, 1, 1, tzinfo=UTC)
        valid_to = datetime(2022, 12, 31, tzinfo=UTC)
        event_time_column = "custom_time_filter"
        validity_time_column = "custom_time_travel_filter"

        self.global_filter.add_time_and_time_travel_filters(
            event_from,
            event_to,
            valid_from,
            valid_to,
            event_time_column=event_time_column,
            validity_time_column=validity_time_column,
        )

        # Assert that two filters have been added
        assert len(self.global_filter.filters) == 2

        # Check that the filters have the correct feature names
        filter_features = {f.filter_feature.name for f in self.global_filter.filters}

        assert event_time_column in filter_features
        assert validity_time_column in filter_features

    def test_add_time_filters_with_custom_feature(self) -> None:
        """Test adding time filters with a custom feature name."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        event_time_column = "custom_time_filter"

        self.global_filter.add_time_and_time_travel_filters(event_from, event_to, event_time_column=event_time_column)

        # Assert that one filter has been added
        assert len(self.global_filter.filters) == 1

        # Check that the filter has the correct feature name
        added_filter = next(iter(self.global_filter.filters)).filter_feature
        assert added_filter.name == event_time_column

    def test_add_time_travel_filters_with_custom_feature(self) -> None:
        """Test adding time-travel filters with a custom feature name."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        valid_from = datetime(2022, 1, 1, tzinfo=UTC)
        valid_to = datetime(2022, 12, 31, tzinfo=UTC)
        validity_time_column = "custom_time_travel_filter"

        self.global_filter.add_time_and_time_travel_filters(
            event_from, event_to, valid_from, valid_to, validity_time_column=validity_time_column
        )

        # Assert that two filters have been added
        assert len(self.global_filter.filters) == 2

        # Check that the time-travel filter has the correct feature name
        filter_features = {f.filter_feature.name for f in self.global_filter.filters}
        assert validity_time_column in filter_features

    def test_add_time_filters_without_validity(self) -> None:
        """Test adding time filters without validity period."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)

        self.global_filter.add_time_and_time_travel_filters(event_from, event_to)

        # Assert that one filter has been added
        assert len(self.global_filter.filters) == 1

    def test_add_time_filters_with_invalid_validity(self) -> None:
        """Test adding time filters with invalid validity period."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        valid_from = datetime(2022, 1, 1, tzinfo=UTC)

        with pytest.raises(ValueError):
            self.global_filter.add_time_and_time_travel_filters(event_from, event_to, valid_from)

    @pytest.mark.parametrize("argument", ["event_from", "event_to", "valid_from", "valid_to"])
    @pytest.mark.parametrize(
        "bad", [datetime(2023, 1, 1), "2023-01-01T00:00:00+00:00", ""], ids=["naive", "str", "empty"]
    )
    def test_add_time_filters_raises_time_value_error_for_a_bad_bound(self, argument: str, bad: Any) -> None:
        """A non-aware bound in any argument raises TimeValueError and adds no filter."""
        bounds: dict[str, Any] = {
            "event_from": datetime(2023, 1, 1, tzinfo=UTC),
            "event_to": datetime(2023, 12, 31, tzinfo=UTC),
            "valid_from": datetime(2022, 1, 1, tzinfo=UTC),
            "valid_to": datetime(2022, 12, 31, tzinfo=UTC),
        }
        bounds[argument] = bad

        with pytest.raises(TimeValueError):
            self.global_filter.add_time_and_time_travel_filters(**bounds)

        assert len(self.global_filter.filters) == 0

    def test_normalize_to_utc(self) -> None:
        """Test the _normalize_to_utc method returns a UTC-normalized datetime (not a string)."""
        # Identity case: already-UTC input passes through unchanged.
        time_with_tz = datetime(2023, 1, 1, tzinfo=UTC)
        converted_time = self.global_filter._normalize_to_utc(time_with_tz)
        assert converted_time == datetime(2023, 1, 1, tzinfo=UTC)
        assert converted_time.tzinfo == UTC

        # Conversion case: a non-UTC tz must shift to UTC.
        time_offset = datetime(2023, 1, 1, 12, tzinfo=timezone(timedelta(hours=5)))
        converted_offset = self.global_filter._normalize_to_utc(time_offset)
        assert converted_offset == datetime(2023, 1, 1, 7, tzinfo=UTC)
        assert converted_offset.tzinfo == UTC

    @pytest.mark.parametrize(
        "bad",
        [
            datetime(2023, 1, 1),
            np.datetime64("2023-01-01T00:00:00"),
            "2023-01-01T00:00:00+00:00",
            date(2023, 1, 1),
            None,
        ],
        ids=["naive", "numpy", "str", "date", "none"],
    )
    def test_normalize_to_utc_without_tz(self, bad: Any) -> None:
        """A bound that is not an aware datetime raises TimeValueError."""
        with pytest.raises(TimeValueError):
            self.global_filter._normalize_to_utc(bad)

    def test_normalize_to_utc_sub_microsecond_timestamp_raises(self) -> None:
        """A pandas Timestamp bound with nanosecond digits cannot be held exactly and must raise."""
        pd = pytest.importorskip("pandas")
        stamp = pd.Timestamp("2023-01-01 00:00:00.000000001", tz="UTC")

        with pytest.raises(ValueError, match="sub-microsecond"):
            self.global_filter._normalize_to_utc(stamp)

    def test_add_time_filters_with_event_time_column(self) -> None:
        """Test adding time filters with the new event_time_column parameter name."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        event_time_column = "custom_event_time"

        self.global_filter.add_time_and_time_travel_filters(event_from, event_to, event_time_column=event_time_column)

        # Assert that one filter has been added
        assert len(self.global_filter.filters) == 1

        # Check that the filter has the correct feature name
        added_filter = next(iter(self.global_filter.filters)).filter_feature
        assert added_filter.name == event_time_column

    def test_add_time_filters_with_validity_time_column(self) -> None:
        """Test adding time-travel filters with the new validity_time_column parameter name."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        valid_from = datetime(2022, 1, 1, tzinfo=UTC)
        valid_to = datetime(2022, 12, 31, tzinfo=UTC)
        validity_time_column = "custom_validity_time"

        self.global_filter.add_time_and_time_travel_filters(
            event_from, event_to, valid_from, valid_to, validity_time_column=validity_time_column
        )

        # Assert that two filters have been added
        assert len(self.global_filter.filters) == 2

        # Check that the time-travel filter has the correct feature name
        filter_features = {f.filter_feature.name for f in self.global_filter.filters}
        assert validity_time_column in filter_features

    def test_add_time_filters_with_both_new_parameter_names(self) -> None:
        """Test adding filters with both event_time_column and validity_time_column parameter names."""
        event_from = datetime(2023, 1, 1, tzinfo=UTC)
        event_to = datetime(2023, 12, 31, tzinfo=UTC)
        valid_from = datetime(2022, 1, 1, tzinfo=UTC)
        valid_to = datetime(2022, 12, 31, tzinfo=UTC)
        event_time_column = "custom_event_time"
        validity_time_column = "custom_validity_time"

        self.global_filter.add_time_and_time_travel_filters(
            event_from,
            event_to,
            valid_from,
            valid_to,
            event_time_column=event_time_column,
            validity_time_column=validity_time_column,
        )

        # Assert that two filters have been added
        assert len(self.global_filter.filters) == 2

        # Check that both filters have the correct feature names
        filter_features = {f.filter_feature.name for f in self.global_filter.filters}
        assert event_time_column in filter_features
        assert validity_time_column in filter_features


class TestGlobalFilterCategoricalInclusion:
    """Collection filter values must survive `GlobalFilter.add_filter` (issue #664).

    `add_filter` puts the `SingleFilter` into a `set`, which hashes the parameter. Collection
    values therefore need a hashable internal representation, but the public `values` accessor
    must still hand back a `list` for the filter engines that consume it.
    """

    def setup_method(self) -> None:
        self.global_filter = GlobalFilter()

    def _only_filter(self) -> SingleFilter:
        assert len(self.global_filter.filters) == 1
        return next(iter(self.global_filter.filters))

    def test_add_filter_with_list_value(self) -> None:
        """Test add_filter accepts a list value without raising TypeError: unhashable type."""
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": ["EU", "NA"]})

        added_filter = self._only_filter()
        assert added_filter.filter_type == "categorical_inclusion"
        assert isinstance(added_filter.parameter, FilterParameterImpl)

    def test_add_filter_with_list_value_exposes_values_as_list(self) -> None:
        """Test the value round-trips through add_filter as a list, not a tuple."""
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": ["EU", "NA"]})

        values = self._only_filter().parameter.values
        assert isinstance(values, list)
        assert values == ["EU", "NA"]

    def test_add_filter_with_set_value(self) -> None:
        """Test add_filter accepts a set value and exposes it as a list."""
        parameter: dict[str, Any] = {"values": {"EU", "NA"}}
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, parameter)

        values = self._only_filter().parameter.values
        assert isinstance(values, list)
        assert sorted(values) == ["EU", "NA"]

    def test_add_filter_rejects_string_values(self) -> None:
        """Test a scalar string values argument raises TypeError and nothing is stored."""
        with pytest.raises(TypeError, match="list, tuple, set or frozenset"):
            self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": "EU"})

        assert len(self.global_filter.filters) == 0

    def test_add_filter_deduplicates_list_and_tuple_values(self) -> None:
        """Test list and tuple values normalize to the same filter and deduplicate in the set."""
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": ["EU"]})
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": ("EU",)})

        assert len(self.global_filter.filters) == 1

    def test_add_filter_keeps_distinct_collection_values_apart(self) -> None:
        """Test different collection values still produce distinct filters."""
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": ["EU"]})
        self.global_filter.add_filter("region", FilterType.CATEGORICAL_INCLUSION, {"values": ["NA"]})

        assert len(self.global_filter.filters) == 2


class TestGlobalFilterUnhashableParameter:
    """An unhashable parameter value is rejected by add_filter with a ValueError (issue #925)."""

    def setup_method(self) -> None:
        self.global_filter = GlobalFilter()

    def test_add_filter_rejects_dict_parameter_value(self) -> None:
        """Test a dict value raises ValueError rather than the set insertion's TypeError."""
        parameter: dict[str, Any] = {"value": {"a": 1}}

        with pytest.raises(ValueError, match=r"'value'"):
            self.global_filter.add_filter(Feature("col"), FilterType.EQUAL, parameter)

        assert len(self.global_filter.filters) == 0

    def test_add_filter_rejects_dict_nested_in_list_parameter_value(self) -> None:
        """Test a dict nested in a list value is rejected and nothing is stored."""
        parameter: dict[str, Any] = {"values": [{"a": 1}]}

        with pytest.raises(ValueError, match="values"):
            self.global_filter.add_filter(Feature("col"), FilterType.CATEGORICAL_INCLUSION, parameter)

        assert len(self.global_filter.filters) == 0

    def test_add_filter_rejects_list_nested_in_list_parameter_value(self) -> None:
        """Test a list nested in a list value is rejected and nothing is stored."""
        parameter: dict[str, Any] = {"values": [[1, 2]]}

        with pytest.raises(ValueError, match="values"):
            self.global_filter.add_filter("col", FilterType.CATEGORICAL_INCLUSION, parameter)

        assert len(self.global_filter.filters) == 0

    def test_add_filter_rejection_names_the_offending_key(self) -> None:
        """Test the message names the key holding the unhashable value."""
        parameter: dict[str, Any] = {"min": 25, "payload": {"a": 1}}

        with pytest.raises(ValueError, match="payload"):
            self.global_filter.add_filter(Feature("age"), FilterType.RANGE, parameter)

        assert len(self.global_filter.filters) == 0

    def test_add_filter_rejection_keeps_previously_added_filters(self) -> None:
        """Test a rejected filter leaves the already collected filters intact."""
        self.global_filter.add_filter(Feature("age"), FilterType.RANGE, {"min": 25, "max": 50})
        parameter: dict[str, Any] = {"value": {"a": 1}}

        with pytest.raises(ValueError, match=r"'value'"):
            self.global_filter.add_filter(Feature("col"), FilterType.EQUAL, parameter)

        assert len(self.global_filter.filters) == 1


class TestGlobalFilterNonStringParameterKey:
    """A non-string parameter key is rejected by add_filter with a ValueError (issue #959)."""

    def setup_method(self) -> None:
        self.global_filter = GlobalFilter()

    def test_add_filter_rejects_non_string_parameter_key(self) -> None:
        """Test a mixed-type key dict raises ValueError rather than the sort's TypeError."""
        parameter: dict[Any, Any] = {1: "a", "value": 2}

        with pytest.raises(ValueError, match=r"key 1 is not a string"):
            self.global_filter.add_filter(Feature("col"), FilterType.EQUAL, parameter)

        assert len(self.global_filter.filters) == 0

    def test_add_filter_rejection_names_the_non_string_key(self) -> None:
        """Test the message names the offending key."""
        parameter: dict[Any, Any] = {("tuple", "key"): "a", "value": 2}

        with pytest.raises(ValueError) as excinfo:
            self.global_filter.add_filter(Feature("col"), FilterType.EQUAL, parameter)

        assert "tuple" in str(excinfo.value), str(excinfo.value)
        assert len(self.global_filter.filters) == 0

    def test_add_filter_still_rejects_non_dict_parameter(self) -> None:
        """Test the existing non-dict rejection keeps working."""
        with pytest.raises(ValueError):
            self.global_filter.add_filter(Feature("col"), FilterType.EQUAL, "not_a_dict")  # type: ignore[arg-type]

    def test_add_filter_still_rejects_empty_parameter(self) -> None:
        """Test the existing empty-parameter rejection keeps working."""
        parameter: dict[str, Any] = {}

        with pytest.raises(ValueError):
            self.global_filter.add_filter(Feature("col"), FilterType.EQUAL, parameter)


class _TaggedFilter(GlobalFilter):
    """A GlobalFilter subclass carrying an instance attribute of its own."""

    def __init__(self, tag: str) -> None:
        super().__init__()
        self.tag = tag


def test_copy_for_plan_keeps_the_subclass_and_its_instance_attributes() -> None:
    source = _TaggedFilter("kept")
    source.add_filter("age", FilterType.EQUAL, {"value": 1})

    plan_copy = source.copy_for_plan()

    assert plan_copy is not source
    assert type(plan_copy) is _TaggedFilter
    assert plan_copy.tag == "kept"


def test_copy_for_plan_returns_empty_match_state_even_when_the_source_carries_some() -> None:
    """Match state from direct Engine use must never reach the plan."""
    source = GlobalFilter()
    source.add_filter("age", FilterType.EQUAL, {"value": 1})
    single = next(iter(source.filters))
    source.collection[(DataCreatorFeatureGroup, FeatureName("host"))] = {single}
    source.probes[(DataCreatorFeatureGroup, FeatureName("host"), uuid4())] = {single}
    source.matched_filter_uuids.add(single.uuid)

    plan_copy = source.copy_for_plan()

    assert not plan_copy.collection
    assert not plan_copy.probes
    assert not plan_copy.dropped_filters
    assert not plan_copy.matched_filter_uuids
    assert source.collection and source.probes and source.matched_filter_uuids


def test_copy_for_plan_keeps_declared_uuids_and_gives_each_filter_its_own_feature() -> None:
    source = GlobalFilter()
    source.add_filter("age", FilterType.EQUAL, {"value": 1})
    source.add_filter("size", FilterType.EQUAL, {"value": 2})

    plan_copy = source.copy_for_plan()

    assert {single.uuid for single in plan_copy.filters} == {single.uuid for single in source.filters}
    by_uuid = {single.uuid: single for single in source.filters}
    for single in plan_copy.filters:
        original = by_uuid[single.uuid]
        assert single is not original
        assert single.filter_feature is not original.filter_feature
        assert single.filter_feature == original.filter_feature


def test_a_frozen_global_filter_freezes_idempotently_and_copies_back_writable() -> None:
    source = GlobalFilter()
    source.add_filter("age", FilterType.EQUAL, {"value": 1})
    frozen = source.copy_for_plan()
    frozen.freeze()
    frozen.freeze()

    writable = copy.copy(frozen)
    writable.add_filter("size", FilterType.EQUAL, {"value": 2})
    assert len(writable.filters) == 2
    assert len(frozen.filters) == 1

    deep = copy.deepcopy(frozen)
    deep.add_filter("weight", FilterType.EQUAL, {"value": 3})
    setattr(deep, "note", "writable")
    assert len(deep.filters) == 2
    assert len(frozen.filters) == 1
    with pytest.raises(FrozenPlanError):
        setattr(frozen, "note", "x")

    frozen_single = next(iter(frozen.filters))
    for duplicate in (copy.copy(frozen_single), copy.deepcopy(frozen_single)):
        duplicate.filter_feature.options.add_to_group("k", "v")
        duplicate.filter_feature = Feature("other")

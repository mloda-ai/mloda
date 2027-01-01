"""Where ExecutionPlan places a filter column across option groups, and when a member already makes it."""

import logging
from typing import Any
from uuid import UUID

import pytest

from mloda.core.prepare.execution_plan import ExecutionPlan, _holds_column
from mloda.core.prepare.graph.properties import NodeProperties
from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import DataType, Feature, FeatureName, GlobalFilter, SingleFilter
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)

_PLAN_LOGGER = "mloda.core.prepare.execution_plan"


class _FilterColumnPlacementFG(FeatureGroup):
    """Stand-in feature group; calculate_feature is never invoked."""


def _placement_feature(name: str, data_type: DataType, options: dict[str, Any] | None = None) -> Feature:
    return Feature(name, data_type=data_type, options=options, compute_framework=PythonDictFramework.get_class_name())


def _placement_nodes(*features: Feature) -> dict[UUID, NodeProperties]:
    return {f.uuid: NodeProperties(f, _FilterColumnPlacementFG) for f in features}


def test_a_column_that_is_also_a_link_key_of_its_group_stays_there() -> None:
    column = _placement_feature("placed_column", DataType.STRING)
    keyed = _placement_feature("placed_keyed", DataType.STRING)
    host = _placement_feature("placed_host", DataType.INT64)
    plan = ExecutionPlan(filter_ties=[(host.uuid, column.uuid)], key_ties=[(keyed.uuid, column.uuid)])
    groups = {"column_group": {column, keyed}, "host_group": {host}}

    nodes = _placement_nodes(column, keyed, host)
    placed = plan._place_filter_columns(_FilterColumnPlacementFG, groups, frozenset(), nodes, {})

    assert placed["column_group"] == {column, keyed}
    (made,) = placed["host_group"] - {host}
    assert (made.name, made.data_type) == (column.name, column.data_type)
    assert made.uuid != column.uuid
    assert plan._handed_out == {made.uuid}


def test_a_column_does_not_move_to_a_host_with_other_options(caplog: pytest.LogCaptureFixture) -> None:
    column = _placement_feature("placed_column", DataType.STRING)
    host = _placement_feature("placed_host", DataType.INT64, {"variant": 1})
    plan = ExecutionPlan(filter_ties=[(host.uuid, column.uuid)])
    groups = {"column_group": {column}, "host_group": {host}}

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        nodes = _placement_nodes(column, host)
        placed = plan._place_filter_columns(_FilterColumnPlacementFG, groups, frozenset(), nodes, {})

    assert placed == {"column_group": {column}, "host_group": {host}}
    assert plan._handed_out == set()
    assert [r for r in caplog.records if r.name == _PLAN_LOGGER] == []


def test_placement_leaves_the_warning_to_the_filter_attachment(caplog: pytest.LogCaptureFixture) -> None:
    column = _placement_feature("placed_column", DataType.STRING)
    column.initial_requested_data = True
    host = _placement_feature("placed_host", DataType.INT64)
    plan = ExecutionPlan(filter_ties=[(host.uuid, column.uuid)])
    groups = {"column_group": {column}, "host_group": {host}}

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        nodes = _placement_nodes(column, host)
        placed = plan._place_filter_columns(_FilterColumnPlacementFG, groups, frozenset(), nodes, {})

    assert placed == {"column_group": {column}, "host_group": {host}}
    assert [r for r in caplog.records if r.name == _PLAN_LOGGER] == []


class _SelfFilteringPlacementFG(_FilterColumnPlacementFG):
    @classmethod
    def final_filters(cls) -> bool:
        return False


def _attach_filter(feature_group: type[FeatureGroup], *features: Feature) -> FeatureSet:
    """Attach a filter on "placed_column", matched by "placed_host", to a step of these features."""
    global_filter = GlobalFilter()
    single_filter = SingleFilter("placed_column", "equal", {"value": 1})
    global_filter.add_filter_to_collection(feature_group, FeatureName("placed_host"), single_filter)
    feature_set = FeatureSet()
    for feature in features:
        feature_set.add(feature)
    ExecutionPlan(global_filter).add_single_filters_to_feature_set(feature_group, feature_set)
    assert feature_set.filters == {single_filter}
    return feature_set


@pytest.mark.parametrize(
    "feature_group, names, warned",
    [
        pytest.param(_FilterColumnPlacementFG, ("placed_host", "placed_beside"), True, id="column_not_in_step"),
        pytest.param(_FilterColumnPlacementFG, ("placed_host", "placed_column"), False, id="column_in_step"),
        pytest.param(_SelfFilteringPlacementFG, ("placed_host", "placed_beside"), False, id="group_filters_itself"),
    ],
)
def test_an_attached_filter_that_cannot_apply_is_named_once(
    feature_group: type[FeatureGroup], names: tuple[str, str], warned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    features = [_placement_feature(name, DataType.INT64) for name in names]

    with caplog.at_level(logging.WARNING, logger=_PLAN_LOGGER):
        _attach_filter(feature_group, *features)

    messages = [r.getMessage() for r in caplog.records if r.name == _PLAN_LOGGER]
    assert len(messages) == int(warned), messages
    for message in messages:
        for fragment in ("placed_column", *names, feature_group.__name__, "data type", "options"):
            assert fragment in message


def test_a_copy_of_a_copy_records_the_first_origin() -> None:
    column = _placement_feature("placed_column", DataType.STRING)
    plan = ExecutionPlan()
    nodes = _placement_nodes(column)

    first = plan._copy_member(column, nodes)
    second = plan._copy_member(first, nodes)

    assert plan._copy_origin == {first.uuid: column.uuid, second.uuid: column.uuid}


def _held_feature(name: str, part: str | None = None, absorbed: str | None = None) -> Feature:
    """A part request, or a whole that may have absorbed a part request."""
    feature = Feature(name)
    feature.record_part(part)
    if absorbed is not None:
        feature.absorb_parts(_held_feature(name, absorbed))
    return feature


@pytest.mark.parametrize(
    "member, column, held",
    [
        pytest.param(_held_feature("held", "a"), _held_feature("held"), False, id="part_member_whole_column"),
        pytest.param(_held_feature("held", "a"), _held_feature("held", "a"), True, id="same_part"),
        pytest.param(_held_feature("held", "a"), _held_feature("held", "b"), False, id="other_part"),
        pytest.param(_held_feature("held"), _held_feature("held", "a"), False, id="whole_without_the_part"),
        pytest.param(_held_feature("held", absorbed="a"), _held_feature("held", "a"), True, id="whole_with_the_part"),
        pytest.param(_held_feature("held"), _held_feature("unheld"), False, id="other_name"),
    ],
)
def test_holds_column(member: Feature, column: Feature, held: bool) -> None:
    assert _holds_column(member, column) is held

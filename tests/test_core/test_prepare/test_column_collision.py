"""Plan-time refusals of a column collision that is not forked: raised by prepare and explain, before any read."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any, cast

import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.prepare.column_collision import _data_types_error
from mloda.core.prepare.frame_map import Collision, FrameMap
from mloda.core.prepare.graph.graph import Graph

from mloda.provider import ComputeFramework
from mloda.user import ColumnCollisionError, DataType, Feature, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers import column_twin_groups as groups
from tests.helpers.column_twin_groups import (
    TwinAppend,
    TwinArrowSource,
    TwinConsumer,
    TwinConsumerBoth,
    TwinDiamond,
    TwinHop,
    TwinJoinConsumer,
    TwinJoinedInput,
    TwinKeyedG,
    TwinKeyedH,
    TwinLeft,
    TwinLeftAppend,
    TwinMixConsumer,
    TwinNoSeedHop,
    TwinParts,
    TwinReadA,
    TwinReadB,
    TwinRight,
    TwinSource,
    twin,
    twin_steps,
)
from tests.helpers.shared_compute_frameworks import NoSeedPandasDataFrame, NoSeedPyArrowTable

_ALL = {
    TwinSource,
    TwinAppend,
    TwinParts,
    TwinConsumer,
    TwinConsumerBoth,
    TwinDiamond,
    TwinMixConsumer,
    TwinReadA,
    TwinReadB,
    TwinArrowSource,
    TwinHop,
    TwinLeft,
    TwinRight,
    TwinLeftAppend,
    TwinJoinConsumer,
    TwinJoinedInput,
    TwinKeyedG,
    TwinKeyedH,
}
_INDEX = Index(("idx",))


def _inner_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinLeft, _INDEX), JoinSpec(TwinRight, _INDEX))}


def _asof_link() -> set[Link]:
    return {
        Link.asof(
            JoinSpec(TwinLeft, _INDEX),
            JoinSpec(TwinRight, _INDEX),
            left_time_column="t",
            right_time_column="t",
            tolerance=timedelta(hours=2),
        )
    }


def _right_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinRight, _INDEX), JoinSpec(TwinLeftAppend, _INDEX))}


def _left_append_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinLeftAppend, _INDEX), JoinSpec(TwinRight, _INDEX))}


def _request(
    features: list[Feature],
    frameworks: list[type[ComputeFramework]],
    links: Callable[[], set[Link]] | None = None,
) -> dict[str, Any]:
    return {
        "features": features,
        "compute_frameworks": frameworks,
        "plugin_collector": PluginCollector.enabled_feature_groups(_ALL),
        "links": None if links is None else links(),
    }


SHAPES: dict[str, Callable[[], dict[str, Any]]] = {
    "one_consumer_of_both": lambda: _request([Feature("twin_both")], [PyArrowTable]),
    "join_consumer": lambda: _request([twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _inner_link),
    "asof_join_consumer": lambda: _request([twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _asof_link),
    "join_over_twins_with_a_framework_change": lambda: _request(
        [
            Feature("twin_j", Options(group={"mode": "a"}), compute_framework="PandasDataFrame"),
            Feature("twin_lx", Options(group={"mode": "b"}), compute_framework="PyArrowTable"),
        ],
        [PyArrowTable, PandasDataFrame],
        _left_append_link,
    ),
    "consumer_of_a_twin_and_a_source_column": lambda: _request(
        [twin("twin_mix", "a"), twin("twin_x", "b")], [PyArrowTable]
    ),
    "diamond": lambda: _request([Feature("twin_dia")], [PyArrowTable]),
    "twin_on_the_source_side_of_a_join": lambda: _request(
        [twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _right_link
    ),
    "twins_over_a_joined_input": lambda: _request(
        [twin("twin_jx", "a"), twin("twin_jx", "b")], [PyArrowTable], _inner_link
    ),
}


@pytest.fixture(autouse=True)
def _reset_source_calls() -> None:
    groups.CALLS.clear()


@pytest.mark.parametrize("entry", ["prepare", "explain"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_shape_not_on_the_fork_list_is_refused_before_any_read(shape: str, entry: str) -> None:
    request = SHAPES[shape]()
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError) as raised:
        call(**request)

    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize(
    ("shape", "reader"),
    [("one_consumer_of_both", "twin_both"), ("diamond", "twin_dia")],
)
def test_a_step_reading_two_twin_frames_names_the_reader_and_the_option_key(shape: str, reader: str) -> None:
    with pytest.raises(ColumnCollisionError, match="one step reads one frame") as raised:
        mloda.prepare(**SHAPES[shape]())

    assert reader in str(raised.value)
    assert "mode" in str(raised.value)
    assert groups.CALLS == []


def test_a_consumer_of_a_twin_and_a_source_column_names_the_consumer() -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**SHAPES["consumer_of_a_twin_and_a_source_column"]())

    assert "twin_mix" in str(raised.value)
    assert groups.CALLS == []


@pytest.mark.parametrize("seeded_first", [True, False], ids=["seeded_first", "unseeded_first"])
@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_twins_spanning_a_seeded_and_an_unseeded_framework_are_refused_in_both_orders(
    seeded_first: bool, entry: str
) -> None:
    seeded = Feature("twin_h", Options(group={"mode": "a"}), compute_framework="PyArrowTable")
    unseeded = Feature("twin_h", Options(group={"mode": "b"}), compute_framework="NoSeedPandasDataFrame")
    request = _request(
        [seeded, unseeded] if seeded_first else [unseeded, seeded], [PyArrowTable, NoSeedPandasDataFrame]
    )
    request["plugin_collector"] = PluginCollector.enabled_feature_groups({TwinArrowSource, TwinNoSeedHop})
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match=r"seed_frame"):
        call(**request)

    assert groups.CALLS == []


@pytest.mark.parametrize("shape", ["join_consumer", "asof_join_consumer"])
def test_a_link_on_the_source_group_is_refused_naming_the_twin_group(shape: str) -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**SHAPES[shape]())

    assert "Link" in str(raised.value)
    assert "TwinLeftAppend" in str(raised.value)
    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain", "run_all"])
@pytest.mark.parametrize("shape", ["direct", "consumer"])
def test_framework_without_a_seed_is_refused_before_any_read(entry: str, shape: str) -> None:
    features = {
        "direct": [twin("twin_x", "a"), twin("twin_x", "b")],
        "consumer": [twin("twin_c", "a"), twin("twin_x", "b")],
    }
    request = _request(features[shape], [NoSeedPyArrowTable])
    calls: dict[str, Callable[..., Any]] = {
        "prepare": mloda.prepare,
        "explain": mloda.explain,
        "run_all": mloda.run_all,
    }
    call = calls[entry]

    with pytest.raises(ColumnCollisionError, match=r"ComputeFramework\.seed_frame") as raised:
        call(**request)

    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain"])
@pytest.mark.parametrize("second_mode", ["a", "b"], ids=["same_options", "differing_options"])
def test_two_explicit_data_types_are_refused_with_the_one_type_message(entry: str, second_mode: str) -> None:
    first = Feature("twin_x", Options(group={"mode": "a"}), data_type=DataType.INT64)
    second = Feature("twin_x", Options(group={"mode": second_mode}), data_type=DataType.DOUBLE)
    request = _request([first, second], [PyArrowTable])
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match="request one type") as raised:
        call(**request)

    assert raised.value.reason == "data_types"
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_two_explicit_data_types_of_one_output_part_are_refused_with_the_one_type_message(entry: str) -> None:
    opts = Options(group={"mode": "a"})
    features = [
        Feature("twin_p~n", opts, data_type=DataType.INT64),
        Feature("twin_p~s", opts, data_type=DataType.INT64),
        Feature("twin_p~s", opts, data_type=DataType.DOUBLE),
    ]
    request = _request(features, [PyArrowTable])
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match="request one type") as raised:
        call(**request)

    assert raised.value.reason == "data_types"
    assert groups.CALLS == []


class _StubFeatures:
    def __init__(self, features: list[Feature]) -> None:
        self.features = set(features)
        self._ordered = features

    def get_sorted_features(self) -> list[Feature]:
        return self._ordered


class _StubStep:
    def __init__(self, features: list[Feature]) -> None:
        self.features = _StubFeatures(features)


def _part_feature(data_type: DataType, part: str) -> Feature:
    feature = Feature("x", data_type=data_type)
    feature.record_part(part)
    return feature


@pytest.mark.parametrize("string_first", [True, False], ids=["string_first", "int_first"])
def test_a_data_type_collision_compares_only_the_features_writing_the_colliding_column(string_first: bool) -> None:
    ints, strings = _part_feature(DataType.INT64, "n"), _part_feature(DataType.STRING, "s")
    merged = _StubStep([strings, ints] if string_first else [ints, strings])
    other = _StubStep([_part_feature(DataType.INT64, "n")])
    twins = cast(list[FeatureGroupStep], [merged, other])
    collision = Collision("x~n", tuple(twins), "x")

    assert _data_types_error(collision, twins, cast(Graph, None), cast(FrameMap, None)) is None


def test_diagnose_propagates_the_error() -> None:
    request = _request([twin("twin_x", "a"), twin("twin_x", "b")], [NoSeedPyArrowTable])
    request.pop("links")

    with pytest.raises(ColumnCollisionError):
        mloda.diagnose(**request)


def test_error_carries_its_fields_and_no_option_value() -> None:
    alpha, beta = "zq_alpha_91", "zq_beta_73"
    request = _request([twin("twin_c", alpha), twin("twin_x", beta)], [NoSeedPyArrowTable])

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**request)

    error = raised.value
    assert isinstance(error, ValueError)
    assert error.feature == "twin_x"
    assert error.feature_group == "TwinAppend"
    assert error.option_keys == ("mode",)
    assert error.compute_framework == "NoSeedPyArrowTable"
    assert error.inputs == ("twin_src",)
    assert len(error.resolving_paths) == 2
    assert all(isinstance(path, tuple) for path in error.resolving_paths)
    assert "twin_x" in error.planned_names
    assert error.reason == "options"
    assert alpha not in str(error)
    assert beta not in str(error)
    assert "mode" in str(error)


def test_context_only_twins_on_an_appending_group_are_refused_by_the_engine() -> None:
    first = Feature("twin_x", Options(context={"mode": "a"}))
    second = Feature("twin_x", Options(context={"mode": "b"}))

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**_request([first, second], [PyArrowTable]))

    assert raised.value.reason == "context"
    assert groups.CALLS == []


def test_a_typed_and_an_untyped_request_of_one_name_still_plans() -> None:
    typed = Feature("twin_x", Options(group={"mode": "a"}), data_type=DataType.INT64)

    session = mloda.prepare(**_request([typed, twin("twin_x", "b")], [PyArrowTable]))

    assert session.engine is not None


def test_a_collision_spanning_two_groups_still_forks_the_pair_of_one_group() -> None:
    other = Feature("twin_k", Options(group={"kind": "h"}))
    features = [twin("twin_k", "a"), twin("twin_k", "b"), other]

    arguments = _request(features, [PyArrowTable])
    arguments.pop("features")

    steps = twin_steps(features, TwinKeyedG, **arguments)

    pair = [s for s in steps if not issubclass(s.feature_group, TwinKeyedH)]
    assert len(pair) == 2
    assert all(step.own_frame for step in pair)

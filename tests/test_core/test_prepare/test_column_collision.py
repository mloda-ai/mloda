"""Plan-time refusals of a column collision that is not forked: raised by prepare and explain, before any read."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest

from mloda.core.prepare.column_collision import _listing
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet
from mloda.core.filter.global_filter import GlobalFilter
from mloda.user import ColumnCollisionError, DataType, Feature, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers import column_twin_groups as groups
from tests.helpers.column_twin_groups import (
    DomainPConsumer,
    DomainPSource,
    DomainSSource,
    SalesOnlyConsumer,
    SalesOnlySource,
    SalesSource,
    TwinAppend,
    TwinArrowSource,
    TwinConsumer,
    TwinConsumerBoth,
    TwinConsumerBothContext,
    TwinDiamond,
    TwinFedJoinConsumer,
    TwinFedJoinConsumerSplit,
    TwinHop,
    TwinHopFedJoinReaderSplit,
    TwinJoinConsumer,
    TwinJoinedInput,
    TwinKeyedG,
    TwinKeyedH,
    TwinLeft,
    TwinLeftAppend,
    TwinMixConsumer,
    TwinNoSeedHop,
    TwinAnyParts,
    TwinReadA,
    TwinReadB,
    TwinReplace,
    TwinRight,
    TwinSiblingMix,
    TwinSource,
    context_twin,
    pushed_twin,
    read_column,
    twin,
    twin_steps,
)
from tests.helpers.shared_compute_frameworks import NoSeedPandasDataFrame, NoSeedPyArrowTable
from tests.test_core.test_prepare.link_side_paths_probe import (
    HD_DIAMOND_LINK_GROUPS,
    HD_LINK,
    XP_LINK,
    HdC,
    XpP,
    XpRootA,
    XpRootB,
)

_INDEX = Index(("idx",))


_ALL = {
    TwinSource,
    TwinAppend,
    TwinAnyParts,
    TwinConsumer,
    TwinConsumerBoth,
    TwinConsumerBothContext,
    TwinDiamond,
    TwinMixConsumer,
    TwinSiblingMix,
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
    TwinReplace,
    SalesSource,
    SalesOnlySource,
    SalesOnlyConsumer,
    DomainPSource,
    DomainSSource,
    DomainPConsumer,
}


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
    groups: set[type[FeatureGroup]] = _ALL,
) -> dict[str, Any]:
    return {
        "features": features,
        "compute_frameworks": frameworks,
        "plugin_collector": PluginCollector.enabled_feature_groups(groups),
        "links": None if links is None else links(),
    }


SHAPES: dict[str, Callable[[], dict[str, Any]]] = {
    "one_consumer_of_both": lambda: _request([Feature("twin_both")], [PyArrowTable]),
    "one_consumer_of_both_context": lambda: _request([Feature("twin_both_ctx")], [PyArrowTable]),
    "two_join_consumers_on_the_ancestor": lambda: _request(
        [twin("twin_j", "a"), twin("twin_j", "b")], [PyArrowTable], _inner_link
    ),
    "own_frame_and_root_frame_need_one_join": lambda: _request(
        [twin("twin_j", "a"), Feature("twin_jx"), twin("twin_lx", "b")], [PyArrowTable], _inner_link
    ),
    "join_over_twins_with_a_framework_change": lambda: _request(
        [
            Feature("twin_j", Options(group={"mode": "a"}), compute_framework="PandasDataFrame"),
            Feature("twin_lx", Options(group={"mode": "b"}), compute_framework="PyArrowTable"),
        ],
        [PyArrowTable, PandasDataFrame],
        _left_append_link,
    ),
    "consumer_of_a_twin_and_a_sibling_column": lambda: _request(
        [twin("twin_sm", "a"), twin("twin_x", "b")], [PyArrowTable]
    ),
    "diamond": lambda: _request([Feature("twin_dia")], [PyArrowTable]),
    "twin_on_the_source_side_of_a_join": lambda: _request(
        [twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _right_link
    ),
    "twins_over_a_joined_input": lambda: _request(
        [twin("twin_jx", "a"), twin("twin_jx", "b")], [PyArrowTable], _inner_link
    ),
    "twins_on_a_hop_frame_and_its_join_frame": lambda: _request(
        [twin("hd_ct", "b"), twin("hd_ct", "a")],
        [PyArrowTable, PandasDataFrame],
        lambda: {HD_LINK},
        (HD_DIAMOND_LINK_GROUPS - {HdC}) | {TwinHopFedJoinReaderSplit},
    ),
    "twins_on_a_hop_frame_and_its_join_frame_reversed": lambda: _request(
        [twin("hd_ct", "a"), twin("hd_ct", "b")],
        [PyArrowTable, PandasDataFrame],
        lambda: {HD_LINK},
        (HD_DIAMOND_LINK_GROUPS - {HdC}) | {TwinHopFedJoinReaderSplit},
    ),
    "twins_of_a_join_consumer_one_fed_by_a_hop": lambda: _request(
        [twin("xp_t", "a"), twin("xp_t", "b")],
        [PyArrowTable, PandasDataFrame],
        lambda: {XP_LINK},
        {XpRootA, XpRootB, XpP, TwinFedJoinConsumerSplit},
    ),
    "twins_of_a_join_consumer_fed_by_a_hop": lambda: _request(
        [twin("xp_t", "a"), twin("xp_t", "b")],
        [PyArrowTable, PandasDataFrame],
        lambda: {XP_LINK},
        {XpRootA, XpRootB, XpP, TwinFedJoinConsumer},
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
    ("shape", "reader", "remedy"),
    [
        ("one_consumer_of_both", "twin_both", None),
        ("diamond", "twin_dia", None),
        ("one_consumer_of_both_context", "twin_both_ctx", "Push the key to the input with cascade_context_keys"),
    ],
)
def test_a_step_reading_two_twin_frames_names_the_reader_and_the_option_key(
    shape: str, reader: str, remedy: str | None
) -> None:
    with pytest.raises(ColumnCollisionError, match="one step reads one frame") as raised:
        mloda.prepare(**SHAPES[shape]())

    assert reader in str(raised.value)
    assert "mode" in str(raised.value)
    if remedy is not None:
        assert remedy in str(raised.value)
    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize("seeded_first", [True, False], ids=["seeded_first", "unseeded_first"])
@pytest.mark.parametrize("entry", ["prepare", "explain"])
@pytest.mark.parametrize("kind", ["group", "plain_context", "identical"])
def test_twins_spanning_a_seeded_and_an_unseeded_framework_are_refused_in_both_orders(
    seeded_first: bool, entry: str, kind: str
) -> None:
    def options(mode: str) -> Options:
        return Options(context={"mode": mode}) if kind == "plain_context" else Options(group={"mode": mode})

    seeded = Feature("twin_h", options("a"), compute_framework="PyArrowTable")
    unseeded = Feature(
        "twin_h", options("a" if kind == "identical" else "b"), compute_framework="NoSeedPandasDataFrame"
    )
    request = _request(
        [seeded, unseeded] if seeded_first else [unseeded, seeded], [PyArrowTable, NoSeedPandasDataFrame]
    )
    request["plugin_collector"] = PluginCollector.enabled_feature_groups({TwinArrowSource, TwinNoSeedHop})
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match=r"seed_frame") as raised:
        call(**request)

    assert raised.value.compute_framework == "NoSeedPandasDataFrame, PyArrowTable"
    if kind == "identical":
        assert "requested on the compute frameworks NoSeedPandasDataFrame and PyArrowTable" in str(raised.value)
    else:
        assert "into one frame, with twins on the compute frameworks NoSeedPandasDataFrame and PyArrowTable," in str(
            raised.value
        )
        assert "The steps would write" in str(raised.value)
    assert groups.CALLS == []


@pytest.mark.parametrize(
    ("shape", "remedy"),
    [("two_join_consumers_on_the_ancestor", "separate runs"), ("own_frame_and_root_frame_need_one_join", "Link")],
)
def test_a_join_that_one_own_frame_cannot_serve_alone_stays_refused(shape: str, remedy: str) -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**SHAPES[shape]())

    assert raised.value.reason == "options"
    assert remedy in str(raised.value)
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain", "run_all"])
@pytest.mark.parametrize("shape", ["direct", "consumer", "split_context_direct", "split_context_consumer"])
def test_framework_without_a_seed_is_refused_before_any_read(entry: str, shape: str) -> None:
    features = {
        "direct": [twin("twin_x", "a"), twin("twin_x", "b")],
        "consumer": [twin("twin_c", "a"), twin("twin_x", "b")],
        "split_context_direct": [context_twin("twin_x", "a"), context_twin("twin_x", "b")],
        "split_context_consumer": [pushed_twin("twin_c", "a", "cascade"), context_twin("twin_x", "b", marked=False)],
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
@pytest.mark.parametrize("untyped", ["none", "first", "last"])
def test_two_explicit_data_types_are_refused_with_the_one_type_message(
    entry: str, second_mode: str, untyped: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if untyped != "none":

        def ordered(self: FeatureSet) -> tuple[Feature, ...]:
            sign = 1 if untyped == "first" else -1
            return tuple(sorted(self.features, key=lambda f: (f.name, sign * (f.data_type is not None))))

        # Request order does not decide the order of equal names inside a step.
        monkeypatch.setattr(FeatureSet, "get_sorted_features", ordered)
    first = Feature("twin_x", Options(group={"mode": "a"}), data_type=DataType.INT64)
    second = Feature("twin_x", Options(group={"mode": second_mode}), data_type=DataType.DOUBLE)
    features = (
        [first, second] if untyped == "none" else [first, second, Feature("twin_x", Options(group={"mode": "a"}))]
    )
    request = _request(features, [PyArrowTable])
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match="request one type") as raised:
        call(**request)

    assert raised.value.reason == "data_types"
    assert len(raised.value.resolving_paths) == (2 if untyped == "none" else 3)
    assert groups.CALLS == []


@pytest.mark.parametrize(
    "requests",
    [
        [("twin_p~n", DataType.INT64), ("twin_p~s", DataType.INT64), ("twin_p~s", DataType.DOUBLE)],
        [("twin_p", DataType.INT64), ("twin_p~s", DataType.DOUBLE)],
    ],
    ids=["two_parts", "whole_and_part"],
)
@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_two_explicit_data_types_of_one_output_part_are_refused_with_the_one_type_message(
    entry: str, requests: list[tuple[str, DataType]]
) -> None:
    opts = Options(group={"mode": "a"})
    features = [Feature(name, opts, data_type=data_type) for name, data_type in requests]
    request = _request(features, [PyArrowTable])
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match="request one type") as raised:
        call(**request)

    assert raised.value.reason == "data_types"
    assert groups.CALLS == []


def test_a_data_type_collision_compares_only_the_features_writing_the_colliding_column() -> None:
    first = Options(group={"mode": "a"})
    features = [
        Feature("twin_p~n", first, data_type=DataType.INT64),
        Feature("twin_p~s", first, data_type=DataType.STRING),
        Feature("twin_p~n", Options(group={"mode": "b"}), data_type=DataType.INT64),
    ]
    arguments = _request(features, [PyArrowTable])
    arguments.pop("features")

    steps = twin_steps(features, TwinAnyParts, **arguments)

    assert len(steps) == 2
    assert all(step.own_frame for step in steps)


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
    assert "on NoSeedPyArrowTable" in str(error)


@pytest.mark.parametrize(
    ("names", "expected"), [(["A"], "A"), (["A", "B"], "A and B"), (["A", "B", "C"], "A, B and C")]
)
def test_listing_joins_names_in_the_given_order(names: list[str], expected: str) -> None:
    assert _listing(names) == expected


_CONTEXT_PAIRS: dict[str, Callable[[], tuple[Feature, Feature]]] = {
    "no_domain": lambda: (
        Feature("twin_x", Options(context={"mode": "a"})),
        Feature("twin_x", Options(context={"mode": "b"})),
    ),
    "domain_append": lambda: (
        Feature("twin_x", Options(context={"k": 1}), domain="default_domain"),
        Feature("twin_x", Options(context={"k": 2})),
    ),
    "domain_root": lambda: (
        Feature("twin_src", Options(context={"k": 1}), domain="default_domain"),
        Feature("twin_src", Options(context={"k": 2})),
    ),
}


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
@pytest.mark.parametrize("case", list(_CONTEXT_PAIRS))
def test_context_only_twins_on_an_appending_group_are_refused_by_the_engine(case: str, explicit_first: bool) -> None:
    first, second = _CONTEXT_PAIRS[case]()
    features = [first, second] if explicit_first else [second, first]

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**_request(features, [PyArrowTable]))

    assert raised.value.reason == "context"
    assert groups.CALLS == []


_FORWARD_FALSE_PAIRS: dict[str, Callable[[], tuple[Feature, Feature]]] = {
    "append_cascade": lambda: (pushed_twin("twin_x", "a", "cascade"), pushed_twin("twin_x", "b", "cascade")),
    "append_propagate": lambda: (pushed_twin("twin_x", "a", "propagate"), pushed_twin("twin_x", "b", "propagate")),
    "replace_cascade": lambda: (pushed_twin("twin_r", "a", "cascade"), pushed_twin("twin_r", "b", "cascade")),
    "replace_propagate": lambda: (pushed_twin("twin_r", "a", "propagate"), pushed_twin("twin_r", "b", "propagate")),
    "append_plain_context": lambda: (
        context_twin("twin_x", "a", marked=False),
        context_twin("twin_x", "b", marked=False),
    ),
}


@pytest.mark.parametrize("case", list(_FORWARD_FALSE_PAIRS))
def test_twins_over_a_forward_group_false_input_name_it_and_say_the_push_needs_a_directive_change(case: str) -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**_request(list(_FORWARD_FALSE_PAIRS[case]()), [PyArrowTable]))

    message = str(raised.value)
    assert raised.value.reason == "context"
    assert "twin_src" in message
    assert "forward_group=False" in message
    assert "so the inputs split too" not in message
    assert "forward_group_exclude" in message
    assert "cascade_context_keys" in message
    assert groups.CALLS == []


def test_a_marker_on_a_third_copy_makes_the_unmarked_pair_fork() -> None:
    features = [
        context_twin("twin_x", "a", marked=False),
        context_twin("twin_x", "b", marked=False),
        context_twin("twin_x", "c"),
    ]
    arguments = _request(features, [PyArrowTable])
    arguments.pop("features")

    steps = twin_steps(features, TwinAppend, **arguments)
    results = mloda.run_all(features, **arguments)

    assert len(steps) == 3
    assert all(step.own_frame for step in steps)
    for feature in features:
        assert read_column(results.frame_for(feature), "twin_x") == groups.expected(str(feature.options.get("mode")))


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


def _filter() -> GlobalFilter:
    global_filter = GlobalFilter()
    global_filter.add_filter("twin_src", "min", {"value": 2})
    return global_filter


def _domain_twin(name: str, mode: str, domain: str, **kwargs: Any) -> Feature:
    return Feature(name, Options(group={"mode": mode}), domain=domain, **kwargs)


_BOTH = [PyArrowTable, PandasDataFrame]
# shape -> (explicit twin, plain twin, frameworks, group, column, expected values, request extras)
DOMAIN_PAIRS: dict[
    str,
    Callable[[], tuple[Feature, Feature, list[type[ComputeFramework]], type[FeatureGroup], str, Any, dict[str, Any]]],
] = {
    "append": lambda: (
        _domain_twin("twin_x", "a", "default_domain"),
        twin("twin_x", "a"),
        [PyArrowTable],
        TwinAppend,
        "twin_x",
        groups.expected("a"),
        {},
    ),
    "root": lambda: (
        Feature("twin_src", domain="default_domain"),
        Feature("twin_src"),
        [PyArrowTable],
        TwinSource,
        "twin_src",
        list(groups.SOURCE_VALUES),
        {},
    ),
    "replaces_rows": lambda: (
        _domain_twin("twin_r", "a", "default_domain"),
        twin("twin_r", "a"),
        [PyArrowTable],
        TwinReplace,
        "twin_r",
        groups.expected("a"),
        {},
    ),
    "sales_root": lambda: (
        Feature("twin_sales", domain="Sales"),
        Feature("twin_sales"),
        [PyArrowTable],
        SalesSource,
        "twin_sales",
        list(groups.SOURCE_VALUES),
        {},
    ),
    "append_pinned_framework": lambda: (
        _domain_twin("twin_x", "a", "default_domain", compute_framework="PyArrowTable"),
        twin("twin_x", "a"),
        _BOTH,
        TwinAppend,
        "twin_x",
        groups.expected("a"),
        {},
    ),
    "append_global_filter": lambda: (
        _domain_twin("twin_x", "a", "default_domain"),
        twin("twin_x", "a"),
        [PyArrowTable],
        TwinAppend,
        "twin_x",
        ["a2", "a3"],
        {"global_filter": _filter()},
    ),
}


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
@pytest.mark.parametrize("shape", list(DOMAIN_PAIRS))
def test_a_domain_pair_is_one_feature(shape: str, explicit_first: bool) -> None:
    explicit, plain, frameworks, group, column, values, extras = DOMAIN_PAIRS[shape]()
    features = [explicit, plain] if explicit_first else [plain, explicit]
    request = {**_request(features, frameworks), **extras}
    request.pop("links")
    request_features = request.pop("features")
    groups.CALLS.clear()

    steps = twin_steps(request_features, group, **request)

    assert [len(s.features.features) for s in steps] == [1]
    assert groups.CALLS == []

    results = mloda.run_all(request_features, **request)

    assert len(results) == 1
    assert groups.read_column(results[0], column) == values
    assert len(groups.CALLS) == 1


@pytest.mark.parametrize(
    ("name", "fragment"),
    [
        ("twin_dx", r"No feature groups found for feature name: 'twin_dsrc'.*Requested domain: 'default_domain'"),
        ("twin_pc", r"DomainPSource.*DomainSSource"),
    ],
    ids=["input_only_in_another_domain", "inputs_in_different_groups"],
)
@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
def test_an_unresolvable_domain_twin_is_refused(name: str, fragment: str, explicit_first: bool) -> None:
    explicit = _domain_twin(name, "a", "default_domain")
    plain = twin(name, "a")
    request = _request([explicit, plain] if explicit_first else [plain, explicit], [PyArrowTable])

    with pytest.raises(ValueError, match=fragment):
        mloda.prepare(**request)

    assert groups.CALLS == []


def _column_of(results: list[Any], name: str) -> list[Any]:
    holders = [r for r in results if name in r.column_names]
    assert len(holders) == 1
    return groups.read_column(holders[0], name)


# case -> (requested features, expected result frames, expected values by requested column)
_CHILD_OPTION_TWINS: dict[str, Callable[[], tuple[list[Feature], int, dict[str, list[str]]]]] = {
    "direct_and_consumer": lambda: (
        [Feature("twin_x", Options(group={"mode": "a"}), domain="default_domain"), twin("twin_c", "a")],
        2,
        {"twin_x": ["a1", "a2", "a3"], "twin_c": ["aa1", "aa2", "aa3"]},
    ),
    "two_consumers": lambda: (
        [Feature("twin_ra", domain="default_domain"), twin("twin_c", "a")],
        2,
        {"twin_ra": ["Nonea1", "Nonea2", "Nonea3"], "twin_c": ["aa1", "aa2", "aa3"]},
    ),
}


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
@pytest.mark.parametrize("case", list(_CHILD_OPTION_TWINS))
def test_domain_twins_differing_only_in_child_options_are_one_feature(case: str, explicit_first: bool) -> None:
    features, frames, expected_values = _CHILD_OPTION_TWINS[case]()
    request = _request(features if explicit_first else features[::-1], [PyArrowTable])
    request.pop("links")
    request_features = request.pop("features")

    results = mloda.run_all(request_features, **request)

    assert len(results) == frames
    for column, values in expected_values.items():
        assert _column_of(results, column) == values
    assert groups.CALLS == ["twin_src"]


@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_a_twin_consumer_reading_a_column_from_outside_the_twin_frame_says_so(entry: str) -> None:
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match="reads a column from outside the twins' frame") as raised:
        call(**SHAPES["consumer_of_a_twin_and_a_sibling_column"]())

    assert "'twin_sm'" in str(raised.value)
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_a_join_over_a_twin_consumer_whose_link_misses_the_twin_group_names_that_group(entry: str) -> None:
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(
        ColumnCollisionError,
        match="The join over the twins' consumer needs the Link to name TwinLeftAppend so the join runs on each twin's frame",
    ) as raised:
        call(**SHAPES["own_frame_and_root_frame_need_one_join"]())

    assert raised.value.reason == "options"
    assert groups.CALLS == []

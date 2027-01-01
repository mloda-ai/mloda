"""Plan-time refusals of a column collision that is not forked: raised by prepare and explain, before any read."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.prepare.column_collision import _listing
from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.core.filter.global_filter import GlobalFilter
from mloda.user import (
    ColumnCollisionError,
    DataType,
    Domain,
    Feature,
    FilterType,
    Index,
    JoinSpec,
    Link,
    Options,
    ParallelizationMode,
    PluginCollector,
    mloda,
)
from mloda.user.python_dict import PythonDictFramework
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers import column_twin_groups as groups
from tests.helpers.column_twin_groups import (
    DomainPConsumer,
    DomainPSource,
    DomainSSource,
    FilterJoinConsumer,
    FilterLeftA,
    ReadChain,
    ReadBleed,
    ReadExtra,
    ReadLeftSalesJoined,
    ReadRaw,
    ReadRec,
    ReadSales,
    ReadSalesAndChain,
    ReadSalesAndOther,
    ReadSalesAndRisk,
    SalesOnlyConsumer,
    SalesOnlySource,
    SalesSource,
    ScoreAfterBleed,
    ScoreBleed,
    ScoreChain,
    ScoreClean,
    ScoreClean2,
    ScoreJoinedRisk,
    ScoreJoinedSales,
    ScoreLeftRisk,
    ScoreLeftSales,
    ScoreOther,
    ScorePairA,
    ScorePairB,
    ScoreRaw,
    ScoreRec,
    ScoreRegion,
    ScoreRegionDict,
    ScoreRegionReplace,
    ScoreRepeat,
    ScoreRepeatClean,
    ScoreReport,
    ScoreRisk,
    ScoreSales,
    ScoreThird,
    ScoreViaReader,
    ScoreWithExtra,
    TwinAnyParts,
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
    ScorePairA,
    ScorePairB,
}


def _inner_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinLeft, _INDEX), JoinSpec(TwinRight, _INDEX))}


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


def _typed(name: str, data_type: DataType, mode: str = "a") -> Feature:
    return Feature(name, Options(group={"mode": mode}), data_type=data_type)


_TYPE_CLASHES: dict[str, Callable[[], list[Feature]]] = {
    "two_parts": lambda: [
        _typed("twin_p~n", DataType.INT64),
        _typed("twin_p~s", DataType.INT64),
        _typed("twin_p~s", DataType.DOUBLE),
    ],
    "whole_and_part": lambda: [_typed("twin_p", DataType.INT64), _typed("twin_p~s", DataType.DOUBLE)],
    "pair_beside_another_group": lambda: [
        _typed("twin_k", DataType.INT64),
        _typed("twin_k", DataType.DOUBLE, "b"),
        Feature("twin_k", Options(group={"kind": "h"})),
    ],
}


@pytest.mark.parametrize("case", list(_TYPE_CLASHES))
@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_two_explicit_data_types_of_one_column_are_refused_with_the_one_type_message(entry: str, case: str) -> None:
    request = _request(_TYPE_CLASHES[case](), [PyArrowTable])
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


def test_context_differences_of_a_part_not_writing_the_colliding_column_are_not_reported() -> None:
    def part(name: str, mode: str, note: int) -> Feature:
        return Feature(name, Options(group={"mode": mode}, context={"note": note}))

    features = [part("twin_p~n", "a", 1), part("twin_p~s", "a", 2), part("twin_p~s", "b", 2)]
    request = _request(features, [NoSeedPyArrowTable])

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**request)

    assert raised.value.option_keys == ("mode",)
    assert groups.CALLS == []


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


def _pair(mode: str, domain: str) -> Feature:
    return Feature("score", Options(group={"mode": mode}), domain=domain)


# case -> (features, base group of the writers, column, expected column values of each frame by group)
_SPANNING: dict[str, Callable[[], tuple[list[Feature], type[FeatureGroup], str, dict[str, list[list[str]]]]]] = {
    "one_frame": lambda: (
        [twin("twin_k", "a"), twin("twin_k", "b"), Feature("twin_k", Options(group={"kind": "h"}))],
        TwinKeyedG,
        "twin_k",
        {"TwinKeyedG": [groups.expected("a"), groups.expected("b")], "TwinKeyedH": [groups.expected("None")]},
    ),
    "unrelated_clusters": lambda: (
        [_pair(mode, domain) for domain in ("PairA", "PairB") for mode in ("a", "b")],
        ScorePairA,
        "score",
        {
            name: [[f"{domain}{value}" for value in groups.expected(mode)] for mode in ("a", "b")]
            for name, domain in (("ScorePairA", "PairA"), ("ScorePairB", "PairB"))
        },
    ),
}


@pytest.mark.parametrize("case", list(_SPANNING))
def test_a_collision_spanning_two_groups_forks_every_step(case: str) -> None:
    features, base, column, expected_values = _SPANNING[case]()
    arguments = _request(features, [PyArrowTable])
    arguments.pop("features")

    steps = twin_steps(features, base, **arguments)
    results = mloda.run_all(features, **arguments)

    values: dict[str, list[list[Any]]] = {}
    for step, frame in results.frames():
        values.setdefault(str(step.feature_group_name), []).append(read_column(frame, column))
    assert {name: sorted(columns) for name, columns in values.items()} == expected_values
    assert len(steps) == len(features)
    assert all(step.own_frame for step in steps)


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
    ],
    ids=["input_only_in_another_domain"],
)
@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
def test_an_unresolvable_domain_twin_is_refused(name: str, fragment: str, explicit_first: bool) -> None:
    explicit = _domain_twin(name, "a", "default_domain")
    plain = twin(name, "a")
    request = _request([explicit, plain] if explicit_first else [plain, explicit], [PyArrowTable])

    with pytest.raises(ValueError, match=fragment):
        mloda.prepare(**request)

    assert groups.CALLS == []


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
def test_domain_twins_reading_from_two_groups_compute_apart(explicit_first: bool) -> None:
    explicit = _domain_twin("twin_pc", "a", "default_domain")
    plain = twin("twin_pc", "a")
    request = _request([explicit, plain] if explicit_first else [plain, explicit], [PyArrowTable])
    request.pop("links")
    features = request.pop("features")

    results = mloda.run_all(features, **request)

    assert [groups.read_column(result, "twin_pc") for result in results] == [groups.expected("a")] * 2
    assert groups.CALLS == ["twin_pin", "twin_pin"]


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


_SCORE_GROUPS: set[type[FeatureGroup]] = {
    TwinSource,
    TwinLeft,
    TwinRight,
    ScoreSales,
    ScoreRisk,
    ScoreChain,
    ScoreRaw,
    ScoreClean,
    ScoreJoinedSales,
    ScoreJoinedRisk,
    ReadSales,
    ReadRaw,
    ReadChain,
    ReadSalesAndRisk,
    ReadSalesAndChain,
    ScoreViaReader,
    ScoreThird,
    ScoreOther,
    ReadSalesAndOther,
    ScoreLeftSales,
    ScoreLeftRisk,
    ReadLeftSalesJoined,
    TwinJoinedInput,
    ScoreClean2,
    ScoreReport,
    ScoreRec,
    ReadRec,
    ScoreWithExtra,
    ReadExtra,
    ScoreRegion,
    ScoreRegionDict,
    ScoreRegionReplace,
    ScoreRepeat,
    ScoreRepeatClean,
    ScoreBleed,
    ReadBleed,
    ScoreAfterBleed,
}
_SALES = [10, 20, 30]
_RISK = [7, 14, 21]
_CHAIN = [30, 60, 90]
_RAW = [1, 2, 3]
_CLEAN = [5, 10, 15]
_VIA_READER = [20, 40, 60]
_THIRD = [60, 120, 180]
_REGION = [100, 200, 300]
# key -> ((name, domain), group whose frame holds the column, its values)
_SCORES: dict[str, tuple[tuple[str, str | None], str, list[int]]] = {
    "sales": (("score", "Sales"), "ScoreSales", _SALES),
    "risk": (("score", "Risk"), "ScoreRisk", _RISK),
    "chain": (("score", "Chain"), "ScoreChain", _CHAIN),
    "raw": (("score", "raw"), "ScoreRaw", _RAW),
    "clean": (("score", "Clean"), "ScoreClean", _CLEAN),
    "read_sales": (("read_sales", None), "ReadSales", _SALES),
    "read_raw": (("read_raw", None), "ReadRaw", _RAW),
    "read_chain": (("read_chain", None), "ReadChain", _CHAIN),
    "via_reader": (("score", "ViaReader"), "ScoreViaReader", _VIA_READER),
    "third": (("score", "Third"), "ScoreThird", _THIRD),
    "clean2": (("score", "Clean2"), "ScoreClean2", [7, 14, 21]),
    "report": (("report", None), "ScoreReport", [105, 210, 315]),
    "read_rec": (("read_rec", None), "ReadRec", [3, 4, 5]),
    "with_extra": (("score", "Extra"), "ScoreWithExtra", [2, 4, 6]),
    "read_extra": (("read_extra", None), "ReadExtra", [100, 200, 300]),
    "region": (("score", "Region"), "ScoreRegion", _REGION),
    "region_replace": (("score", "RegionReplace"), "ScoreRegionReplace", _REGION),
    "region_dict": (("score", "RegionDict"), "ScoreRegionDict", _REGION),
    # What a min filter on 'score' leaves.
    "sales_over_15": (("score", "Sales"), "ScoreSales", [20, 30]),
    "risk_over_15": (("score", "Risk"), "ScoreRisk", [21]),
    "joined_sales_over_3": (("score", "JoinedSales"), "ScoreJoinedSales", [3, 3, 3]),
    "joined_risk_over_3": (("score", "JoinedRisk"), "ScoreJoinedRisk", [4, 4, 4, 6, 6, 6]),
}


def _score_features(keys: list[str], frameworks: dict[str, type[ComputeFramework]] | None = None) -> list[Feature]:
    features = []
    for key in keys:
        name, domain = _SCORES[key][0]
        framework = (frameworks or {}).get(key)
        pinned = None if framework is None else framework.get_class_name()
        features.append(Feature(name, domain=domain, compute_framework=pinned))
    return features


def _run_scores(keys: list[str], features: list[Feature], arguments: dict[str, Any]) -> None:
    """Run and compare each requested column in the frame of the group that computes it."""
    results = mloda.run_all(features, **arguments)
    frames = {str(step.feature_group_name): frame for step, frame in results.frames()}

    assert len(results) == len(keys)
    for key in keys:
        (name, _), group, values = _SCORES[key]
        column = read_column(frames[group], name)
        # A join does not promise a row order.
        assert (sorted(column) if arguments["links"] else column) == values, key


def _min_score(value: int) -> GlobalFilter:
    global_filter = GlobalFilter()
    global_filter.add_filter("score", "min", {"value": value})
    return global_filter


def _score_arguments(frameworks: list[type[ComputeFramework]]) -> dict[str, Any]:
    arguments = _request([], frameworks, groups=_SCORE_GROUPS)
    arguments.pop("features")
    return arguments


_SIBLING_CASES = [
    pytest.param(keys, first, second, id=f"{case}-{first.__name__}-{second.__name__}")
    for case, keys, first, second in [
        *(
            (case, keys, framework, framework)
            for case, keys in [("siblings", ["sales", "risk"]), ("one_read", ["read_sales", "risk"])]
            for framework in (PyArrowTable, PandasDataFrame, PythonDictFramework)
        ),
        ("siblings", ["sales", "risk"], PyArrowTable, PandasDataFrame),
        ("siblings", ["sales", "risk"], PandasDataFrame, PyArrowTable),
    ]
]


@pytest.mark.parametrize("reverse", [False, True], ids=["request_order", "reversed"])
@pytest.mark.parametrize(("keys", "first", "second"), _SIBLING_CASES)
def test_same_named_columns_of_two_domains_each_keep_their_own_values(
    keys: list[str], first: type[ComputeFramework], second: type[ComputeFramework], reverse: bool
) -> None:
    frameworks = {keys[0]: first, keys[1]: second}
    features = _score_features(keys[::-1] if reverse else keys, frameworks)
    arguments = _score_arguments(list({first, second}))

    _run_scores(keys, features, arguments)
    assert groups.CALLS == ["twin_src"]

    if first is second:
        steps = [
            *twin_steps(features, ScoreSales, **arguments),
            *twin_steps(features, ScoreRisk, **arguments),
        ]
        assert len(steps) == 2
        assert all(step.own_frame for step in steps)


# case -> (features, framework, links, group names in the error, message fragment)
_REFUSED_SCORES: dict[
    str, Callable[[], tuple[list[Feature], type[ComputeFramework], Callable[[], set[Link]] | None, str, str]]
] = {
    "one_step_reads_both_siblings": lambda: (
        [Feature("read_both")],
        PyArrowTable,
        None,
        "ScoreRisk, ScoreSales",
        "one step reads one frame",
    ),
    "framework_without_seed": lambda: (
        [Feature("score", domain="Sales"), Feature("score", domain="Risk")],
        NoSeedPyArrowTable,
        None,
        "ScoreRisk, ScoreSales",
        r"ComputeFramework.seed_frame",
    ),
    "siblings_on_one_join_frame": lambda: (
        [Feature("score", domain="JoinedSales"), Feature("score", domain="JoinedRisk")],
        PyArrowTable,
        _inner_link,
        "ScoreJoinedRisk, ScoreJoinedSales",
        "cannot fork",
    ),
    "one_step_reads_both_filtered_siblings": lambda: (
        [Feature("read_both")],
        PandasDataFrame,
        None,
        "ScoreRisk, ScoreSales",
        "one step reads one frame",
    ),
    "one_step_reads_inner_and_outer_of_a_chain": lambda: (
        [Feature("read_inner_and_outer")],
        PandasDataFrame,
        None,
        "ScoreChain, ScoreSales",
        "one step reads one frame",
    ),
    "reader_of_a_sibling_and_an_outside_column": lambda: (
        [Feature("read_sales_and_other"), Feature("score", domain="Risk")],
        PyArrowTable,
        None,
        "ScoreRisk, ScoreSales",
        "reads a column from outside the frame of the writing steps",
    ),
    "join_over_a_consumer_of_one_sibling": lambda: (
        # 'twin_jx' reads the root join frame, which the writers' own join frame cannot serve.
        [Feature("read_joined"), Feature("score", domain="LeftRisk"), Feature("twin_jx")],
        PyArrowTable,
        _inner_link,
        "ScoreLeftRisk, ScoreLeftSales",
        "cannot fork",
    ),
}


_REFUSED_FILTERS = {"one_step_reads_both_filtered_siblings": 15}


@pytest.mark.parametrize("entry", ["prepare", "explain"])
@pytest.mark.parametrize("case", list(_REFUSED_SCORES))
def test_columns_of_two_groups_that_cannot_be_separated_are_refused_before_any_read(case: str, entry: str) -> None:
    features, framework, links, names, fragment = _REFUSED_SCORES[case]()
    request = _request(features, [framework], links, _SCORE_GROUPS)
    if case in _REFUSED_FILTERS:
        request["global_filter"] = _min_score(_REFUSED_FILTERS[case])
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match=fragment) as raised:
        call(**request)

    error = raised.value
    assert error.reason == "feature_groups"
    assert error.feature == "score"
    assert error.feature_group == names
    message = str(error)
    assert "'score'" in message
    for name in names.split(", "):
        assert name in message
    assert "twins" not in message
    assert "Link" not in message
    assert groups.CALLS == []


# case -> (requested keys, framework, request extras)
_OWN_VALUES: dict[str, Callable[[], tuple[list[str], type[ComputeFramework], dict[str, Any]]]] = {
    "with_chain_consumer": lambda: (["chain", "read_sales", "read_chain"], PandasDataFrame, {}),
    "root_inner": lambda: (["clean", "read_raw"], PandasDataFrame, {}),
    "siblings_and_chain": lambda: (["sales", "risk", "chain"], PandasDataFrame, {}),
    "one_group_chain": lambda: (["read_rec"], PandasDataFrame, {}),
    # The reader sits on the frame of the one writer it reads, through a column that does not collide.
    "reader_of_a_writers_other_column": lambda: (["sales", "with_extra", "read_extra"], PyArrowTable, {}),
    **{
        f"{'-'.join(keys)}-{framework.__name__}": partial(lambda k, f: (k, f, {}), keys, framework)
        for keys in (["read_raw", "report"], ["report", "read_raw"], ["report", "clean2"])
        for framework in (PandasDataFrame, PyArrowTable)
    },
    **{
        f"filtered_on_one_join_frame-{framework.__name__}": partial(
            lambda f: (
                ["joined_sales_over_3", "joined_risk_over_3"],
                f,
                {"links": _inner_link(), "global_filter": _min_score(3)},
            ),
            framework,
        )
        for framework in (PandasDataFrame, PyArrowTable)
    },
    "filtered_siblings_without_seed": lambda: (
        ["sales_over_15", "risk_over_15"],
        NoSeedPandasDataFrame,
        {"global_filter": _min_score(15)},
    ),
    **{
        f"{'-'.join(keys)}-{framework.__name__}": partial(lambda k, f: (k, f, {}), keys, framework)
        for keys, framework in [
            (["raw", "region"], PandasDataFrame),
            (["raw", "region"], PythonDictFramework),
            (["raw", "region_replace"], PyArrowTable),
            (["raw", "region_dict"], PyArrowTable),
        ]
    },
}


@pytest.mark.parametrize("case", list(_OWN_VALUES))
def test_columns_of_several_writers_keep_their_own_values(case: str) -> None:
    keys, framework, extras = _OWN_VALUES[case]()
    features = _score_features(keys)
    arguments = {**_score_arguments([framework]), **extras}

    roots = twin_steps(features, ScoreRaw, **arguments)
    assert [step.own_frame for step in roots] == [False] * bool({"raw", "clean", "read_raw", "report"} & set(keys))
    _run_scores(keys, features, arguments)


@pytest.mark.parametrize("framework", [NoSeedPandasDataFrame, PythonDictFramework])
@pytest.mark.parametrize(
    "keys",
    [
        ["chain"],
        ["sales", "chain"],
        ["raw", "clean"],
        ["sales", "chain", "read_chain"],
        ["read_sales", "via_reader"],
        ["sales", "chain", "third"],
    ],
    ids=[
        "chain_only",
        "chain_and_base",
        "root_and_cleaning",
        "chain_base_and_consumer",
        "reader_of_the_base_feeds_the_outer",
        "three_writers",
    ],
)
def test_a_safely_ordered_chain_is_not_forked(keys: list[str], framework: type[ComputeFramework]) -> None:
    features = _score_features(keys)
    arguments = _score_arguments([framework])
    session = mloda.prepare(features, **arguments)
    assert session.engine is not None

    assert not any(s.own_frame for s in session.engine.execution_planner if isinstance(s, FeatureGroupStep))
    _run_scores(keys, features, arguments)


@pytest.mark.parametrize("framework", [NoSeedPyArrowTable, NoSeedPandasDataFrame])
def test_an_injected_link_key_in_the_steps_of_two_groups_is_no_collision(framework: type[ComputeFramework]) -> None:
    def links() -> set[Link]:
        return _left_append_link() | {Link.inner(JoinSpec(FilterLeftA, _INDEX), JoinSpec(TwinRight, _INDEX))}

    features = [Feature("twin_j"), Feature("fj")]
    enabled: set[type[FeatureGroup]] = {
        TwinLeft,
        TwinRight,
        TwinLeftAppend,
        TwinJoinConsumer,
        FilterLeftA,
        FilterJoinConsumer,
    }
    arguments = _request(features, [framework], links, enabled)
    arguments.pop("features")

    keyed = [s for group in (TwinLeftAppend, FilterLeftA) for s in twin_steps(features, group, **arguments)]
    assert len(keyed) == 2
    assert all("idx" in {str(f.name) for f in s.features.features} for s in keyed)
    assert not any(s.own_frame for s in keyed)
    assert len(mloda.run_all(features, **arguments)) == 2


def _held(domain: str, *, with_source: bool = False) -> list[Feature]:
    source = [Feature("score", domain="raw")] if with_source else []
    return [*source, Feature("score", domain=domain)]


_SYNC = ParallelizationMode.SYNC
# case -> (features, failing group, what the message says about the held column, mode)
_HELD_COLUMN: dict[str, tuple[Callable[[], list[Feature]], str, str, ParallelizationMode]] = {
    "other_column": (partial(_held, "Region"), "ScoreRegion", "its input comes from 'ScoreRaw'", _SYNC),
    "other_column_with_source": (
        partial(_held, "Region", with_source=True),
        "ScoreRegion",
        "written by 'ScoreRaw'",
        _SYNC,
    ),
    "held_column": (partial(_held, "Repeat"), "ScoreRepeat", "written by 'ScoreRaw'", _SYNC),
    "held_column_multiprocessing": (
        partial(_held, "Repeat"),
        "ScoreRepeat",
        "written by 'ScoreRaw'",
        ParallelizationMode.MULTIPROCESSING,
    ),
    "nearest_writer_of_a_chain": (
        partial(_held, "RepeatClean"),
        "ScoreRepeatClean",
        "written by 'ScoreClean'",
        _SYNC,
    ),
    "written_by_no_ancestor_step_for_that_name": (
        partial(_held, "AfterBleed"),
        "ScoreAfterBleed",
        "its input comes from 'ReadBleed'",
        _SYNC,
    ),
}


@pytest.mark.parametrize("case", list(_HELD_COLUMN))
def test_adding_a_column_the_input_frame_holds_is_refused(case: str, request: pytest.FixtureRequest) -> None:
    features, group, clause, mode = _HELD_COLUMN[case]
    arguments = _request(features(), [PyArrowTable], groups=_SCORE_GROUPS)
    if mode is ParallelizationMode.MULTIPROCESSING:
        arguments["flight_server"] = request.getfixturevalue("flight_server")

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.run_all(parallelization_modes={mode}, **arguments)

    error = raised.value
    assert error.reason == "held_column"
    assert error.feature == "score"
    assert error.feature_group == group
    assert error.compute_framework == "PyArrowTable"
    message = str(error)
    assert (
        f"Feature group '{group}' added the column 'score' to its input frame, which already holds it ({clause})."
        in message
    )
    assert "Replace the column in the returned frame, or return a dict of the group's own columns" in message


class _DomainFilterShop(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"shop_region", "shop_city"}

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("shop")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        all_cols = {"shop_region": ["N", "S"], "shop_city": ["NYC", "LA"]}
        return {name: all_cols[str(name)] for name in features.get_all_names()}


def test_global_filter_on_requested_column_of_domain_group() -> None:
    global_filter = GlobalFilter()
    global_filter.add_filter("shop_region", FilterType.EQUAL, {"value": "S"})
    results = mloda.run_all(
        ["shop_region"],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups({_DomainFilterShop}),
        global_filter=global_filter,
    )
    assert len(results) == 1
    assert list(results[0]["shop_region"]) == ["S"]

    global_filter_pair = GlobalFilter()
    global_filter_pair.add_filter("shop_region", FilterType.EQUAL, {"value": "S"})
    results_pair = mloda.run_all(
        ["shop_region", "shop_city"],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=PluginCollector.enabled_feature_groups({_DomainFilterShop}),
        global_filter=global_filter_pair,
    )
    assert len(results_pair) == 1
    assert list(results_pair[0]["shop_region"]) == ["S"]
    assert list(results_pair[0]["shop_city"]) == ["LA"]

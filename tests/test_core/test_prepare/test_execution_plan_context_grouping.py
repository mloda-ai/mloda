"""Tests for inherited-context-aware FeatureSet grouping in the execution plan.

ExecutionPlan.group_features_by_compute_framework_and_options buckets features
into FeatureSets via Feature.grouping_key(). Features
whose INHERITED context differs (each pulled a different tenant value via
Options.inherit_from with inherit_context_keys, or received it via the consumer
push) must NOT share a FeatureSet, otherwise calculate_feature runs once and one
consumer silently receives the other's data.

Plain author-set context stays metadata: it must NOT affect grouping (the
documented "context does not affect splitting" contract, pinned by the chainer
context suites). Only context entries recorded in options.inherited_context_keys
participate.
"""

import copy
import itertools
from collections.abc import Callable
from typing import Any, cast
from uuid import UUID

import numpy as np
import pytest

from mloda.core.filter.global_filter import GlobalFilter
from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.provider import BaseArtifact, ComputeFramework, FeatureGroup, SourceFeatureGroup
from mloda.user import DataType, Feature, FeatureName, FilterType, Options, SingleFilter
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


def _group(features: set[Feature]) -> dict[Any, set[Feature]]:
    return ExecutionPlan().group_features_by_compute_framework_and_options(features)


def _options_with_inherited_tenant(tenant: Any) -> Options:
    """Child Options whose "tenant" context entry was DELIVERED via inherit_from,
    so options.inherited_context_keys provenance is real."""
    consumer = Options(context={"tenant": tenant})
    child = Options(group={"data_source": "prod"})
    child.inherit_from(consumer, inherit_context_keys=frozenset({"tenant"}))
    return child


def _options_with_propagated_env(env: str) -> Options:
    """Child Options whose "env" context entry was DELIVERED via the caller-side PUSH
    (consumer.propagate_context_keys), so options.inherited_context_keys provenance is real."""
    consumer = Options(context={"env": env}, propagate_context_keys=frozenset({"env"}))
    child = Options(group={"data_source": "prod"})
    child.inherit_from(consumer)
    return child


def test_features_differing_only_in_plain_context_share_one_group() -> None:
    """Regression pin (OLD behavior): plain author-set context does NOT split.

    Context without inherit_from provenance is metadata by contract; features
    differing only in such context keep sharing one FeatureSet."""
    feature_acme = Feature(
        "tenant_scoped_source",
        options=Options(group={"data_source": "prod"}, context={"tenant": "acme"}),
        data_type=DataType.INT32,
    )
    feature_beta = Feature(
        "tenant_scoped_source",
        options=Options(group={"data_source": "prod"}, context={"tenant": "beta"}),
        data_type=DataType.INT32,
    )

    groups = _group({feature_acme, feature_beta})

    assert len(groups) == 1, (
        "Plain (non-inherited) context differences must keep features in ONE FeatureSet; "
        f"only forwarded or declared split keys split. Got {len(groups)} groups: {groups}"
    )


def test_lenient_none_typed_pass_respects_inherited_context() -> None:
    """The second (lenient) pass assigns None-typed features to typed groups by
    the grouping key without data_type. A None-typed feature must only join a typed group whose
    INHERITED context matches; an inherited-context mismatch must open a new group."""
    typed_acme = Feature(
        "tenant_scoped_source",
        options=_options_with_inherited_tenant("acme"),
        data_type=DataType.INT32,
    )
    none_typed_acme = Feature(
        "tenant_scoped_index",
        options=_options_with_inherited_tenant("acme"),
    )
    none_typed_beta = Feature(
        "tenant_scoped_index",
        options=_options_with_inherited_tenant("beta"),
    )

    groups = _group({typed_acme, none_typed_acme, none_typed_beta})

    assert len(groups) == 2, (
        "The lenient None-typed pass must respect inherited context: the beta feature "
        f"must not join the acme group. Expected 2 groups, got {len(groups)}: {groups}"
    )

    acme_group = next(group for group in groups.values() if typed_acme in group)
    assert none_typed_acme in acme_group, (
        "Regression pin: a None-typed feature with MATCHING inherited context must still "
        "join the typed group via the lenient pass."
    )
    assert none_typed_beta not in acme_group, (
        "A None-typed feature whose inherited context differs must not join the typed group."
    )


def test_same_value_via_inherited_and_plain_resolves_to_one_group() -> None:
    """Same effective value delivered via inheritance vs directly must share one FeatureSet."""
    inherited_acme = Feature(
        "tenant_scoped_source",
        options=_options_with_inherited_tenant("acme"),
        data_type=DataType.INT32,
    )
    plain_acme = Feature(
        "tenant_scoped_source",
        options=Options(group={"data_source": "prod"}, context={"tenant": "acme"}),
        data_type=DataType.INT32,
    )

    groups = _group({inherited_acme, plain_acme})

    assert len(groups) == 1, (
        "Identical effective config delivered via inheritance vs directly must share one "
        f"FeatureSet (one computation), not split on provenance. Got {len(groups)}: {groups}"
    )


def test_plain_value_splits_from_inherited_value_when_key_is_a_split_key() -> None:
    """A key inherited by one feature splits every feature in scope by value: a plain
    tenant=beta feature stays isolated from the tenant=acme features. Without the
    split-key union this outcome depends on which duplicate survives dedup."""
    inherited_acme = Feature(
        "tenant_scoped_source",
        options=_options_with_inherited_tenant("acme"),
        data_type=DataType.INT32,
    )
    plain_acme = Feature(
        "tenant_scoped_source",
        options=Options(group={"data_source": "prod"}, context={"tenant": "acme"}),
        data_type=DataType.INT32,
    )
    plain_beta = Feature(
        "tenant_scoped_source",
        options=Options(group={"data_source": "prod"}, context={"tenant": "beta"}),
        data_type=DataType.INT32,
    )

    groups = _group({inherited_acme, plain_acme, plain_beta})

    assert len(groups) == 2, (
        "A split key must isolate by value: the acme features share one FeatureSet and the "
        f"beta feature stays separate. Expected 2 groups, got {len(groups)}: {groups}"
    )
    beta_group = next(group for group in groups.values() if plain_beta in group)
    assert inherited_acme not in beta_group and plain_acme not in beta_group, (
        "The plain tenant=beta feature must not collapse into the tenant=acme FeatureSet."
    )


def test_one_explicit_key_splits_every_feature_in_scope_by_value() -> None:
    marked = Feature("split_context_feature", Options(context={"top_k": 2}), split_context_keys={"top_k"})
    same = Feature("same_value", Options(context={"top_k": 2, "metadata": "other"}))
    different = Feature("different_value", Options(context={"top_k": 3}))

    groups = _group({marked, same, different})

    assert sorted(sorted(str(feature.name) for feature in group) for group in groups.values()) == [
        ["different_value"],
        ["same_value", "split_context_feature"],
    ]


def _equal_repr_arrays() -> tuple[Any, Any]:
    """Two unequal arrays whose truncated reprs are equal."""
    left = np.arange(5000)
    right = left.copy()
    right[2500] = 0
    return left, right


def _holding(holder: str, name: str, value: Any, data_type: DataType | None = DataType.INT32) -> Feature:
    if holder == "input_data_match":
        feature = Feature(name, data_type=data_type)
        feature.input_data_match = (SourceFeatureGroup, value)
        return feature
    options = Options(group={"tenant": value}) if holder == "group" else _options_with_inherited_tenant(value)
    return Feature(name, options=options, data_type=data_type)


COLLIDING_VALUES: dict[str, Callable[[], tuple[Any, Any]]] = {
    "minus-one-two": lambda: (-1, -2),
    "dict-items": lambda: ({"a": 1}, (("a", 1),)),
    "equal-repr-arrays": _equal_repr_arrays,
    "list-tuple": lambda: ([1, 2], (1, 2)),
}


@pytest.mark.parametrize(
    "holder, values",
    [
        *itertools.product(
            ["group", "inherited_context", "input_data_match"], ["minus-one-two", "dict-items", "equal-repr-arrays"]
        ),
        ("group", "list-tuple"),
    ],
)
def test_unequal_values_with_equal_hashes_land_in_different_groups(holder: str, values: str) -> None:
    first, second = COLLIDING_VALUES[values]()

    groups = _group({_holding(holder, "first", first), _holding(holder, "second", second)})

    assert _names_per_group(groups) == [["first"], ["second"]]


@pytest.mark.parametrize("holder", ["group", "inherited_context", "input_data_match"])
@pytest.mark.parametrize(
    "first_type, second_type",
    [(DataType.INT32, None), (None, None)],
    ids=["second-untyped", "both-untyped"],
)
def test_an_untyped_feature_does_not_join_a_group_with_a_colliding_value(
    holder: str, first_type: DataType | None, second_type: DataType | None
) -> None:
    groups = _group({_holding(holder, "first", -1, first_type), _holding(holder, "second", -2, second_type)})

    assert _names_per_group(groups) == [["first"], ["second"]]


EQUAL_ARRAYS: dict[str, Callable[[], tuple[Any, Any]]] = {
    "distinct": lambda: (np.arange(3), np.arange(3)),
    "strided-vs-copy": lambda: (np.arange(6)[::2], np.arange(6)[::2].copy()),
    "nan": lambda: (np.array([np.nan]), np.array([np.nan])),
}


@pytest.mark.parametrize(
    "holder, arrays",
    [
        ("group", "distinct"),
        ("inherited_context", "distinct"),
        ("input_data_match", "distinct"),
        ("group", "strided-vs-copy"),
        ("group", "nan"),
    ],
)
def test_equal_distinct_arrays_share_one_group(holder: str, arrays: str) -> None:
    first, second = EQUAL_ARRAYS[arrays]()

    groups = _group({_holding(holder, "first", first), _holding(holder, "second", second)})

    assert _names_per_group(groups) == [["first", "second"]]


def _float_beside_int32() -> tuple[Feature, Feature, Feature]:
    lowest, other, untyped = (
        Feature("tenant_scoped_source", options=_options_with_inherited_tenant("acme"), data_type=data_type)
        for data_type in (DataType.FLOAT, DataType.INT32, None)
    )
    return lowest, other, untyped


def _whole_beside_two_typed_parts() -> tuple[Feature, Feature, Feature]:
    return _part("x", "n", DataType.INT64), _part("x", "s", DataType.STRING), _chosen(Feature("x"))


@pytest.mark.parametrize(
    "build", [_float_beside_int32, _whole_beside_two_typed_parts], ids=["same-name", "typed-parts"]
)
def test_an_untyped_feature_joins_the_lowest_data_type_name_in_every_order(
    build: Callable[[], tuple[Feature, Feature, Feature]],
) -> None:
    lowest, other, untyped = build()

    for order in itertools.permutations((lowest, other, untyped)):
        # A tuple, because inserting into a real set in another order barely changes its iteration order.
        groups = list(_group(cast(set[Feature], order)).values())

        assert len(groups) == 2
        assert {lowest, untyped} in groups, f"order {[f.data_type for f in order]} gave {groups}"
        assert {other} in groups


def test_two_none_typed_features_without_typed_group_share_one_group() -> None:
    """Characterization pin (issue #622): a newly created None-typed group is reused.

    When two None-typed features have identical base properties and there is NO matching
    typed group, the first opens a new group keyed by its base key and the second must
    join that same group. Expect a single group holding both features.
    """
    none_typed_a = Feature(
        "tenant_scoped_source",
        options=_options_with_inherited_tenant("acme"),
    )
    none_typed_b = Feature(
        "tenant_scoped_index",
        options=_options_with_inherited_tenant("acme"),
    )

    groups = _group({none_typed_a, none_typed_b})

    assert len(groups) == 1, (
        "Two None-typed features with identical base properties and no typed group must share one "
        f"group (the newly created None-typed group is reused). Got {len(groups)}: {groups}"
    )
    only_group = next(iter(groups.values()))
    assert none_typed_a in only_group and none_typed_b in only_group


def test_split_context_hashable_empty_cases_return_empty_tuple() -> None:
    """Characterization pin (issue #622): the empty split-context canonicalizes to ().

    The optimization introduces an empty-case short-circuit; this pins its expected value.
    With EMPTY split_keys the result is the empty-tuple canonical value (), and for a feature
    carrying context that contains NONE of the split keys the result is also ()."""
    feature = Feature(
        "tenant_scoped_source",
        options=Options(group={"data_source": "prod"}, context={"tenant": "acme"}),
    )

    assert feature._split_context_hashable(frozenset()) == (), (
        "Empty split_keys must canonicalize to the empty tuple ()."
    )
    assert feature._split_context_hashable(frozenset({"region"})) == (), (
        "A feature carrying none of the split keys in its context must canonicalize to ()."
    )


def test_features_differing_in_propagated_context_land_in_different_groups() -> None:
    """Same name, group options, compute framework, and data_type but different PROPAGATED
    (pushed via consumer.propagate_context_keys) context must produce two separate groups."""
    feature_prod = Feature(
        "env_scoped_source",
        options=_options_with_propagated_env("prod"),
        data_type=DataType.INT32,
    )
    feature_staging = Feature(
        "env_scoped_source",
        options=_options_with_propagated_env("staging"),
        data_type=DataType.INT32,
    )

    groups = _group({feature_prod, feature_staging})

    assert len(groups) == 2, (
        "Features differing in PROPAGATED (pushed) context must not share a FeatureSet. "
        f"Expected 2 groups, got {len(groups)}: {groups}"
    )
    for group in groups.values():
        assert len(group) == 1


def test_features_with_identical_propagated_context_share_one_group() -> None:
    """Regression pin: identical group options and identical PROPAGATED context still group
    together (equal propagated values share one computation)."""
    feature_a = Feature(
        "env_scoped_source",
        options=_options_with_propagated_env("prod"),
        data_type=DataType.INT32,
    )
    feature_b = Feature(
        "env_scoped_other",
        options=_options_with_propagated_env("prod"),
        data_type=DataType.INT32,
    )

    groups = _group({feature_a, feature_b})

    assert len(groups) == 1, (
        "Features with identical group options and identical propagated context must share one "
        f"FeatureSet. Got {len(groups)} groups: {groups}"
    )


@pytest.mark.parametrize(
    "first, second, differing",
    [
        (Options(group={"k": [1, 2]}), Options(group={"k": (1, 2)}), {"k"}),
        (Options(group={"k": [[1]]}), Options(group={"k": [(1,)]}), {"k"}),
        (Options(context={"k": [1, 2]}), Options(context={"k": (1, 2)}), set()),
        (Options(context={"k": [[1]]}), Options(context={"k": ((1,),)}), set()),
        (Options(group={"k": [1, 2]}), Options(context={"k": [1, 2]}), set()),
        (Options(context={"k": (1, 2)}), Options(group={"k": [1, 2]}), {"k"}),
        (Options(group={"k": {"a": 1}}), Options(group={"k": (("a", 1),)}), {"k"}),
        (Options(group={"k": 1}), Options(), {"k"}),
        (Options(context={"k": [1, 2]}), Options(context={"k": (1, 3)}), {"k"}),
        (Options(context={"k": 1}), Options(context={"k": np.array([1])}), {"k"}),
        (Options(group={"k": b"a"}), Options(group={"k": bytearray(b"a")}), {"k"}),
    ],
    ids=[
        "group",
        "group-nested",
        "split-context",
        "split-context-nested",
        "group-vs-split-context",
        "split-context-vs-group",
        "group-dict-items",
        "group-vs-absent",
        "split-context-unequal",
        "split-context-int-vs-array",
        "group-bytes-vs-bytearray",
    ],
)
def test_differing_option_keys_compare_values_like_grouping(
    first: Options, second: Options, differing: set[str]
) -> None:
    representatives = [Feature("m", first), Feature("m", second)]

    assert ExecutionPlan()._differing_option_keys(representatives, frozenset({"k"})) == differing


def test_grouping_is_callable_on_the_class() -> None:
    features = {Feature("static_grouping_a", data_type=DataType.INT32), Feature("static_grouping_b")}

    groups = ExecutionPlan.group_features_by_compute_framework_and_options(features)

    assert sum(len(group) for group in groups.values()) == 2


class MergeProbeFG(FeatureGroup):
    """Plain feature group (no artifact) for the same-framework merge helper tests."""


class MergeArtifactProbeFG(FeatureGroup):
    """Feature group with an artifact, which must never merge."""

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        return BaseArtifact


def _chosen(feature: Feature, framework: type[ComputeFramework] = PyArrowTable) -> Feature:
    feature.chosen_compute_framework = framework
    return feature


def _merge(
    groups: dict[Any, set[Feature]],
    feature_group: type[FeatureGroup] = MergeProbeFG,
    global_filter: GlobalFilter | None = None,
    can_merge: Callable[[set[Feature]], bool] | None = None,
) -> dict[Any, set[Feature]]:
    return ExecutionPlan._merge_same_framework_groups(feature_group, groups, global_filter, can_merge)


def _names_per_group(groups: dict[Any, set[Feature]]) -> list[list[str]]:
    return sorted(sorted(str(f.name) for f in group) for group in groups.values())


MergeCase = tuple[dict[Any, set[Feature]], dict[str, Any]]


def _case(*features: Feature, **merge_kwargs: Any) -> MergeCase:
    return _group(set(features)), merge_kwargs


def _merges_data_types() -> MergeCase:
    return _case(_chosen(Feature("m_a", data_type=DataType.INT32)), _chosen(Feature("m_b", data_type=DataType.INT64)))


def _merges_allowed_sets() -> MergeCase:
    return _case(_chosen(Feature("m_a", compute_framework="PyArrowTable")), _chosen(Feature("m_b")))


def _merges_typed_and_untyped() -> MergeCase:
    return _case(
        _chosen(Feature("m_a", data_type=DataType.INT32)), _chosen(Feature("m_b", compute_framework="PyArrowTable"))
    )


def _filtered(second: Callable[[SingleFilter], SingleFilter] | None = None) -> MergeCase:
    """m_a holds one declaration, m_b what `second` makes of it, or nothing."""
    global_filter = GlobalFilter()
    single_filter = SingleFilter(Feature("merge_col"), FilterType.EQUAL, {"value": 1})
    global_filter.add_filter_to_collection(MergeProbeFG, FeatureName("m_a"), single_filter)
    if second is not None:
        global_filter.add_filter_to_collection(MergeProbeFG, FeatureName("m_b"), second(single_filter))
    return _case(
        _chosen(Feature("m_a", data_type=DataType.INT32)),
        _chosen(Feature("m_b", data_type=DataType.INT64)),
        global_filter=global_filter,
    )


def _merges_identical_filters() -> MergeCase:
    def from_another_host(single_filter: SingleFilter) -> SingleFilter:
        # Same uuid, unequal object: a match takes the frameworks its host allows.
        match = copy.copy(single_filter)
        match.filter_feature.compute_frameworks = {PyArrowTable}
        return match

    return _filtered(from_another_host)


def _merges_when_can_merge_accepts() -> MergeCase:
    return _case(
        _chosen(Feature("m_a", data_type=DataType.INT32)),
        _chosen(Feature("m_b", data_type=DataType.INT64)),
        can_merge=lambda members: True,
    )


def _keeps_same_name_variants() -> MergeCase:
    return _case(_chosen(Feature("m_a", data_type=DataType.INT32)), _chosen(Feature("m_a", data_type=DataType.INT64)))


def _keeps_different_frameworks() -> MergeCase:
    return _case(
        _chosen(Feature("m_a", data_type=DataType.INT32), PyArrowTable),
        _chosen(Feature("m_b", data_type=DataType.INT64), PandasDataFrame),
    )


def _keeps_different_options() -> MergeCase:
    return _case(
        _chosen(Feature("m_a", options={"unit": "x"}, data_type=DataType.INT32)),
        _chosen(Feature("m_b", options={"unit": "y"}, data_type=DataType.INT64)),
    )


def _keeps_held(holder: str, first: Any, second: Any) -> MergeCase:
    return _case(
        _chosen(_holding(holder, "m_a", first, DataType.INT32)),
        _chosen(_holding(holder, "m_b", second, DataType.INT64)),
    )


def _keeps_different_split_context() -> MergeCase:
    return _keeps_held("inherited_context", "acme", "beta")


def _keeps_dict_and_items_split_context() -> MergeCase:
    return _keeps_held("inherited_context", *COLLIDING_VALUES["dict-items"]())


def _keeps_equal_repr_arrays_split_context() -> MergeCase:
    return _keeps_held("inherited_context", *_equal_repr_arrays())


def _keeps_different_input_data_match() -> MergeCase:
    return _keeps_held("input_data_match", *COLLIDING_VALUES["dict-items"]())


def _keeps_list_and_array_split_context() -> MergeCase:
    return _keeps_held("inherited_context", [1], np.array([1]))


def _keeps_int_and_array_input_data_match() -> MergeCase:
    return _keeps_held("input_data_match", 1, np.array([1]))


def _keeps_differing_filters() -> MergeCase:
    return _filtered()


def _keeps_one_declaration_on_differing_columns() -> MergeCase:
    def renamed(single_filter: SingleFilter) -> SingleFilter:
        match = copy.copy(single_filter)
        match.filter_feature.name = FeatureName("merge_col_other")
        return match

    return _filtered(renamed)


def _keeps_two_declarations_on_one_column() -> MergeCase:
    return _filtered(lambda _: SingleFilter(Feature("merge_col"), FilterType.EQUAL, {"value": 2}))


def _keeps_when_can_merge_rejects() -> MergeCase:
    return _case(
        _chosen(Feature("m_a", data_type=DataType.INT32)),
        _chosen(Feature("m_b", data_type=DataType.INT64)),
        can_merge=lambda members: False,
    )


def _part(name: str, part: str, data_type: DataType, context: dict[str, Any] | None = None) -> Feature:
    feature = Feature(name, options=Options(context=context), data_type=data_type)
    feature.record_part(part)
    return _chosen(feature)


def _merges_disjoint_parts_of_one_name() -> MergeCase:
    return _case(_part("x", "n", DataType.INT64), _part("x", "s", DataType.STRING))


def _keeps_disjoint_parts_with_differing_plain_context() -> MergeCase:
    return _case(
        _part("x", "n", DataType.INT64, {"tenant": "acme"}), _part("x", "s", DataType.STRING, {"tenant": "beta"})
    )


def _keeps_same_part_two_types() -> MergeCase:
    return _case(_part("x", "n", DataType.INT64), _part("x", "n", DataType.STRING))


def _keeps_untyped_whole_beside_two_typed_parts() -> MergeCase:
    groups, kwargs = _case(_part("x", "n", DataType.INT64), _chosen(Feature("x")), _part("x", "s", DataType.STRING))
    assert len(groups) == 2
    return groups, kwargs


@pytest.mark.parametrize(
    "build, expected",
    [
        (_merges_data_types, [["m_a", "m_b"]]),
        (_merges_allowed_sets, [["m_a", "m_b"]]),
        (_merges_typed_and_untyped, [["m_a", "m_b"]]),
        (_merges_identical_filters, [["m_a", "m_b"]]),
        (_merges_when_can_merge_accepts, [["m_a", "m_b"]]),
        (_merges_disjoint_parts_of_one_name, [["x", "x"]]),
    ],
)
def test_merge_same_framework_groups_merges(build: Callable[[], MergeCase], expected: list[list[str]]) -> None:
    groups, kwargs = build()
    assert len(groups) == 2

    merged = _merge(groups, **kwargs)

    assert _names_per_group(merged) == expected


@pytest.mark.parametrize(
    "build, expected",
    [
        (_keeps_same_name_variants, [["m_a"], ["m_a"]]),
        (_keeps_different_frameworks, [["m_a"], ["m_b"]]),
        (_keeps_different_options, [["m_a"], ["m_b"]]),
        (_keeps_different_split_context, [["m_a"], ["m_b"]]),
        (_keeps_dict_and_items_split_context, [["m_a"], ["m_b"]]),
        (_keeps_equal_repr_arrays_split_context, [["m_a"], ["m_b"]]),
        (_keeps_different_input_data_match, [["m_a"], ["m_b"]]),
        (_keeps_list_and_array_split_context, [["m_a"], ["m_b"]]),
        (_keeps_int_and_array_input_data_match, [["m_a"], ["m_b"]]),
        (_keeps_differing_filters, [["m_a"], ["m_b"]]),
        (_keeps_one_declaration_on_differing_columns, [["m_a"], ["m_b"]]),
        (_keeps_two_declarations_on_one_column, [["m_a"], ["m_b"]]),
        (_keeps_when_can_merge_rejects, [["m_a"], ["m_b"]]),
        (_keeps_disjoint_parts_with_differing_plain_context, [["x"], ["x"]]),
        (_keeps_same_part_two_types, [["x"], ["x"]]),
        (_keeps_untyped_whole_beside_two_typed_parts, [["x"], ["x", "x"]]),
    ],
)
def test_merge_same_framework_groups_keeps_separate(build: Callable[[], MergeCase], expected: list[list[str]]) -> None:
    groups, kwargs = build()

    merged = _merge(groups, **kwargs)

    assert _names_per_group(merged) == expected


def test_merge_three_groups_is_deterministic_across_input_orders() -> None:
    x32 = _chosen(Feature("merge_x", data_type=DataType.INT32))
    x64 = _chosen(Feature("merge_x", data_type=DataType.INT64))
    y = _chosen(Feature("merge_y", compute_framework="PyArrowTable"))
    items = list(_group({x32, x64, y}).items())
    assert len(items) == 3

    outcomes = set()
    for order in itertools.permutations(items):
        merged = _merge(dict(order))
        assert len(merged) == 2
        with_y = next(group for group in merged.values() if y in group)
        outcomes.add(next(f.data_type for f in with_y if f.name == FeatureName("merge_x")))

    assert len(outcomes) == 1


def _artifact_data_types() -> tuple[Feature, Feature, Feature]:
    return (
        _chosen(Feature("m_a", data_type=DataType.INT32)),
        _chosen(Feature("m_b", data_type=DataType.INT64)),
        _chosen(Feature("m_c", data_type=DataType.STRING)),
    )


def _artifact_options() -> tuple[Feature, Feature, Feature]:
    return (
        _chosen(Feature("m_a", options={"unit": "x"})),
        _chosen(Feature("m_a", options={"unit": "y"})),
        _chosen(Feature("m_a", options={"unit": "z"})),
    )


@pytest.mark.parametrize("build", [_artifact_data_types, _artifact_options], ids=["data-types", "options"])
def test_artifact_groups_keep_apart_in_one_content_order(
    build: Callable[[], tuple[Feature, Feature, Feature]],
) -> None:
    features = build()
    groups = _group(set(features))
    assert len(groups) == 3

    for order in itertools.permutations(groups.items()):
        merged = _merge(dict(order), feature_group=MergeArtifactProbeFG)

        assert list(merged.values()) == [{f} for f in features]
        assert merged == groups


def test_merge_tie_on_allowed_framework_sets_is_deterministic() -> None:
    """Same-name groups differing only in allowed frameworks: y merges with the first sorted set."""
    for _ in range(20):
        x_pandas = _chosen(Feature("merge_x", compute_framework="PandasDataFrame"))
        x_arrow = _chosen(Feature("merge_x", compute_framework="PyArrowTable"))
        y = _chosen(Feature("merge_y"))
        groups = _group({x_pandas, x_arrow, y})
        assert len(groups) == 3

        merged = _merge(groups)

        assert len(merged) == 2
        with_y = next(group for group in merged.values() if y in group)
        assert x_pandas in with_y
        assert x_arrow not in with_y


def test_merge_orders_same_name_groups_by_input_data_match_not_uuid() -> None:
    """Groups differing only in input_data_match order by the match content, not by random uuid."""
    first = _chosen(_holding("input_data_match", "merge_x", SourceMatch(source="z"), DataType.INT32))
    second = _chosen(_holding("input_data_match", "merge_x", SourceMatch(source="a"), DataType.INT32))
    first.uuid = UUID(int=1)
    second.uuid = UUID(int=2)
    groups = _group({first, second})
    assert len(groups) == 2

    merged = _merge(groups)

    assert list(merged.values()) == [{second}, {first}]

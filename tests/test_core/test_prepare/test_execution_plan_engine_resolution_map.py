"""ExecutionPlan takes the engine's input_features() resolution keyed by feature uuid and unions it
onto each step's FeatureSet; a plan built without one keeps the runtime fallback; Feature itself
carries no engine bookkeeping.
"""

from uuid import uuid4

import pytest

from mloda.core.abstract_plugins.components.feature_set import merge_input_feature_edges
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.graph.properties import NodeProperties
from mloda.core.prepare.resolve_links import LinkTrekker
from mloda.provider import FeatureGroup
from mloda.user import Feature, Options
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)


class _ResolutionMapFeatureGroup(FeatureGroup):
    """Stand-in feature group; calculate_feature is never invoked by these tests."""


class TestExecutionPlanEngineResolutionMap:
    """The plan's per-step resolution comes from the engine map by uuid, never from the Feature object."""

    def test_step_unions_engine_resolution_and_ignores_unresolved_members(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        resolved = Feature("resolved", compute_framework=framework_name)
        root = Feature("root", compute_framework=framework_name)
        injected = Feature("injected", compute_framework=framework_name)

        plan = ExecutionPlan(
            resolved_input_feature_names={
                resolved.uuid: frozenset({"engine_parent"}),
                root.uuid: None,
            }
        )
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {resolved, root, injected}),
            parent_to_children_mapping={},
            child_links={},
        )

        assert len(fg_steps) == 1, f"Expected all features batched into a single step, got: {fg_steps}"
        feature_set = next(iter(fg_steps.values())).features
        assert resolved in feature_set.features
        assert root in feature_set.features
        assert injected in feature_set.features

        assert feature_set.declared_input_feature_names == frozenset({"engine_parent"}), (
            "A step's declared_input_feature_names must be the union of the engine map entries of its members; "
            "a None entry (root feature) and a missing entry (injected feature) contribute nothing."
        )
        assert feature_set.declared_input_features_resolved is True, (
            "A plan given the engine's resolution map must mark every step's FeatureSet resolved."
        )

    def test_step_builds_edges_from_engine_resolution_keyed_by_feature_name(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        first = Feature("first", compute_framework=framework_name)
        second = Feature("second", compute_framework=framework_name)
        root = Feature("root", compute_framework=framework_name)
        injected = Feature("injected", compute_framework=framework_name)

        plan = ExecutionPlan(
            resolved_input_feature_names={
                first.uuid: frozenset({"src_b", "src_a"}),
                second.uuid: frozenset({"src_c"}),
                root.uuid: None,
            }
        )
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {first, second, root, injected}),
            parent_to_children_mapping={},
            child_links={},
        )

        feature_set = next(iter(fg_steps.values())).features

        assert feature_set.declared_input_feature_edges == {"first": ("src_a", "src_b"), "second": ("src_c",)}, (
            "Edges are keyed by str(feature.name) with sorted plain-str values; a None entry (root) and a "
            "missing entry (injected) are absent from the mapping."
        )
        assert feature_set.declared_input_feature_names == frozenset({"src_a", "src_b", "src_c"})

    def test_edges_of_features_sharing_a_name_are_union_merged_sorted(self) -> None:
        edges = merge_input_feature_edges(
            [
                ("twin", frozenset({"src_b", "src_a"})),
                ("twin", frozenset({"src_c", "src_a"})),
                ("other", ["src_z"]),
                ("root", frozenset()),
            ]
        )

        assert edges == {"twin": ("src_a", "src_b", "src_c"), "other": ("src_z",)}, (
            "Same-named pairs are union-merged into a sorted tuple; a pair with no declared inputs is absent."
        )
        assert edges is not None
        assert all(type(key) is str for key in edges)
        assert all(type(name) is str for names in edges.values() for name in names)

    def test_merge_input_feature_edges_returns_none_when_nothing_declared(self) -> None:
        assert merge_input_feature_edges([]) is None
        assert merge_input_feature_edges([("root", frozenset())]) is None

    def test_different_options_twins_carry_their_own_edges_in_separate_steps(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        twin_one = Feature("twin", compute_framework=framework_name, options={"variant": 1})
        twin_two = Feature("twin", compute_framework=framework_name, options={"variant": 2})

        plan = ExecutionPlan(
            resolved_input_feature_names={
                twin_one.uuid: frozenset({"src_b", "src_a"}),
                twin_two.uuid: frozenset({"src_c", "src_a"}),
            }
        )
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {twin_one, twin_two}),
            parent_to_children_mapping={},
            child_links={},
        )

        step_edges = [step.features.declared_input_feature_edges for step in fg_steps.values()]

        assert len(fg_steps) == 2, f"Different options must split into separate steps, got: {fg_steps}"
        assert sorted(step_edges, key=str) == [{"twin": ("src_a", "src_b")}, {"twin": ("src_a", "src_c")}]

    def test_step_without_any_engine_entries_has_no_edges(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        root = Feature("root", compute_framework=framework_name)
        injected = Feature("injected", compute_framework=framework_name)

        plan = ExecutionPlan(resolved_input_feature_names={root.uuid: None})
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {root, injected}),
            parent_to_children_mapping={},
            child_links={},
        )

        feature_set = next(iter(fg_steps.values())).features

        assert feature_set.declared_input_feature_edges is None

    def test_plan_without_engine_map_leaves_runtime_fallback(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        first = Feature("first", compute_framework=framework_name)
        second = Feature("second", compute_framework=framework_name)

        plan = ExecutionPlan()
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {first, second}),
            parent_to_children_mapping={},
            child_links={},
        )

        assert len(fg_steps) == 1, f"Expected both features batched into a single step, got: {fg_steps}"
        feature_set = next(iter(fg_steps.values())).features

        assert feature_set.declared_input_features_resolved is False, (
            "A plan built without an engine resolution map must leave the FeatureSet un-resolved so "
            "ComputeFramework._declared_input_feature_names's runtime fallback runs."
        )
        assert feature_set.declared_input_feature_names is None
        assert feature_set.declared_input_feature_edges is None
        assert feature_set.declared_input_columns is None

    def test_same_named_features_in_one_step_merge_their_columns(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        first = Feature("twin", options=Options(context={"variant": 1}), compute_framework=framework_name)
        second = Feature("twin", options=Options(context={"variant": 2}), compute_framework=framework_name)
        other = Feature("other", compute_framework=framework_name)
        injected = Feature("injected", compute_framework=framework_name)

        plan = ExecutionPlan(
            input_feature_columns={
                first.uuid: ("src_b", "src_a"),
                second.uuid: ("src_c", "src_a"),
                other.uuid: ("src_z",),
            },
        )
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {first, second, other, injected}),
            parent_to_children_mapping={},
            child_links={},
        )

        feature_set = next(iter(fg_steps.values())).features
        assert feature_set.declared_input_columns == {
            "twin": ("src_a", "src_b", "src_c"),
            "other": ("src_z",),
        }

    def test_step_without_column_entries_has_no_declared_input_columns(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        root = Feature("root", compute_framework=framework_name)

        plan = ExecutionPlan(resolved_input_feature_names={root.uuid: None}, input_feature_columns={})
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {root}),
            parent_to_children_mapping={},
            child_links={},
        )

        assert next(iter(fg_steps.values())).features.declared_input_columns is None

    def test_plan_drops_the_columns_map_after_build(self) -> None:
        plan = ExecutionPlan(input_feature_columns={Feature("x").uuid: ("src",)})

        graph = Graph()
        graph.adjacency_list[uuid4()].append(uuid4())

        plan.create_execution_plan([], graph, LinkTrekker())

        assert plan.input_feature_columns is None
        assert not plan._edge_parents

    def test_feature_carries_no_engine_bookkeeping(self) -> None:
        feature = Feature("plain_feature")

        assert not hasattr(feature, "declared_input_feature_names"), (
            "Feature must not carry the engine's input_features() resolution; it lives on the engine keyed by uuid."
        )
        assert not hasattr(feature, "declared_input_feature_names_resolved"), (
            "Feature must not carry an engine resolution flag; it lives on the engine keyed by uuid."
        )


@pytest.mark.parametrize("tie", ["filter_ties", "key_ties"])
def test_a_copy_of_a_tied_feature_is_stamped_and_ordered_like_its_origin(tie: str) -> None:
    framework_name = PythonDictFramework.get_class_name()

    def feature(name: str) -> Feature:
        return Feature(name, compute_framework=framework_name)

    val_a, val_b, flag, own_flag = feature("val_a"), feature("val_b"), feature("flag"), feature("flag")
    host_a, host_b, tied = feature("host_a"), feature("host_b"), feature("tied")
    # tied reads the flag step through another feature than the hosts do, so only the origin's inputs name it.
    inputs = {host_a.uuid: {val_a.uuid, flag.uuid}, host_b.uuid: {val_b.uuid, flag.uuid}, tied.uuid: {own_flag.uuid}}
    ties = [(host_a.uuid, tied.uuid), (host_b.uuid, tied.uuid)]
    plan = ExecutionPlan(
        resolved_input_feature_names={tied.uuid: frozenset({"flag"})},
        input_feature_columns={tied.uuid: ("flag",)},
        specialized_from={tied.uuid: ("pkg.mod.A",)},
        filter_ties=ties if tie == "filter_ties" else (),
        key_ties=ties if tie == "key_ties" else (),
    )
    plan.feature_set_collections = [{flag.uuid, own_flag.uuid}, {val_a.uuid}, {val_b.uuid}]
    plan._edge_parents = inputs
    nodes = {
        f.uuid: NodeProperties(f, _ResolutionMapFeatureGroup)
        for f in (val_a, val_b, flag, own_flag, host_a, host_b, tied)
    }

    fg_steps = plan.run_feature_group(
        (_ResolutionMapFeatureGroup, {host_a, host_b, tied}),
        parent_to_children_mapping=inputs,
        child_links={},
        nodes=nodes,
    )

    holding = [s for s in fg_steps.values() if "tied" in {str(n) for n in s.features.get_all_names()}]
    assert len(holding) == 3, "the tied feature has its own call and a copy in the call of each host"
    for step in holding:
        assert own_flag.uuid in step.required_uuids
        assert (step.features.declared_input_feature_edges or {})["tied"] == ("flag",)
        assert (step.features.declared_input_columns or {})["tied"] == ("flag",)
        assert step.features.specialized_from == ("pkg.mod.A",)


def test_a_column_without_inputs_in_two_versions_keeps_its_own_source() -> None:
    old, new = Feature.int32_of("versioned"), Feature.int64_of("versioned")
    single = Feature("single")
    reads_old, reads_new, reads_single = Feature("reads_old"), Feature("reads_new"), Feature("reads_single")
    plan = ExecutionPlan()
    plan._edge_parents = {reads_old.uuid: {old.uuid}, reads_new.uuid: {new.uuid}, reads_single.uuid: {single.uuid}}
    features = {old, new, single, reads_old, reads_new, reads_single}
    nodes = {f.uuid: NodeProperties(f, _ResolutionMapFeatureGroup) for f in features}

    calls = plan._split_by_sources(features, plan._edge_parents, nodes)

    readers = [{str(f.name) for f in call if f.uuid in plan._edge_parents} for call in calls]
    assert sorted(sorted(call) for call in readers) == [["reads_new"], ["reads_old"], ["reads_single"]]


class TestExecutionPlanSpecializedFromStamping:
    """The engine's preformatted specialized_from map is stamped per step by feature uuid, then dropped."""

    def test_step_unions_replaced_parents_of_its_members_sorted(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        first = Feature("first", compute_framework=framework_name)
        second = Feature("second", compute_framework=framework_name)
        plain = Feature("plain", compute_framework=framework_name)

        plan = ExecutionPlan(
            specialized_from={
                first.uuid: ("pkg.mod.B", "pkg.mod.A"),
                second.uuid: ("pkg.mod.A",),
            }
        )
        fg_steps = plan.run_feature_group(
            (_ResolutionMapFeatureGroup, {first, second, plain}),
            parent_to_children_mapping={},
            child_links={},
        )

        feature_set = next(iter(fg_steps.values())).features
        assert feature_set.specialized_from == ("pkg.mod.A", "pkg.mod.B")

    def test_step_without_entries_and_plan_without_map_default_to_empty(self) -> None:
        framework_name = PythonDictFramework.get_class_name()
        feature = Feature("plain", compute_framework=framework_name)

        for plan in (ExecutionPlan(specialized_from={}), ExecutionPlan()):
            fg_steps = plan.run_feature_group(
                (_ResolutionMapFeatureGroup, {feature}),
                parent_to_children_mapping={},
                child_links={},
            )
            assert next(iter(fg_steps.values())).features.specialized_from == ()

    def test_plan_drops_the_engine_map_after_build(self) -> None:
        plan = ExecutionPlan(specialized_from={Feature("x").uuid: ("pkg.mod.A",)})

        plan.create_execution_plan([], Graph(), LinkTrekker())

        assert plan.specialized_from is None

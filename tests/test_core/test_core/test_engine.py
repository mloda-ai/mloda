from typing import Any
import pytest
from unittest.mock import patch
from mloda.user import DataType

from mloda.user import Feature
from mloda.user import Options
from mloda.user import FeatureName
from mloda.core.core.engine import Engine
from mloda.core.prepare.accessible_plugins import PreFilterPlugins
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.user import Features
from mloda.user import Index
from mloda.user import Link, JoinSpec

from tests.test_core.test_abstract_plugins.test_abstract_compute_framework import (
    BaseTestComputeFramework1,
    BaseTestComputeFramework2,
)
from tests.test_core.test_setup.test_graph_builder import BaseTestGraphFeatureGroup3
from tests.test_core.test_setup.test_link_resolver import BaseLinkTestFeatureGroup1
from tests.test_core.test_abstract_plugins.test_abstract_feature_group import (
    BaseTestFeatureGroup1,
    BaseTestFeatureGroup2,
)


class TestEngine:
    def test_init_engine(self) -> None:
        with (
            patch(
                "mloda.core.prepare.accessible_plugins.PreFilterPlugins.resolve_feature_group_compute_framework_limitations"
            ) as mocked_derived_accessible_plugins,
            patch("mloda.core.core.engine.Engine.create_setup_execution_plan"),
        ):
            mocked_derived_accessible_plugins.return_value = {
                BaseTestFeatureGroup1: [BaseTestComputeFramework1, BaseTestComputeFramework2],
                BaseTestFeatureGroup2: [BaseTestComputeFramework1],
            }

            compute_framework = {BaseTestComputeFramework1, BaseTestComputeFramework2}
            features = Features(["BaseTestFeature1", "BaseTestFeature2"])
            links = {
                Link.inner(
                    JoinSpec(BaseLinkTestFeatureGroup1, Index(tuple(["Index1"]))),
                    JoinSpec(BaseTestGraphFeatureGroup3, Index(tuple(["Index1"]))),
                )
            }
            Engine(features, compute_framework, links)

    def test_setup_features_recursion(self) -> None:
        with (
            patch(
                "mloda.core.prepare.accessible_plugins.PreFilterPlugins.resolve_feature_group_compute_framework_limitations"
            ) as mocked_derived_accessible_plugins,
            patch("mloda.core.core.engine.Engine.create_setup_execution_plan"),
        ):
            # setup
            mocked_derived_accessible_plugins.return_value = {
                BaseTestFeatureGroup1: [BaseTestComputeFramework1, BaseTestComputeFramework2],
                BaseTestFeatureGroup2: [BaseTestComputeFramework1],
            }

            features = Features(["BaseTestFeature1", "BaseTestFeature2", Feature.int32_of("BaseTestFeature1")])
            compute_framework = {BaseTestComputeFramework1, BaseTestComputeFramework2}

            # test init
            engine = Engine(features, compute_framework, None)
            mocked_derived_accessible_plugins.assert_called_once()
            assert engine.feature_group_collection == {}

            # run
            engine.setup_features_recursion(features)

            type_result: Any = []
            for feature_group_class, set_feature in engine.feature_group_collection.items():
                if feature_group_class == BaseTestFeatureGroup1:
                    assert len(set_feature) == 3
                    type_result.extend(feature.data_type for feature in set_feature)
                elif feature_group_class == BaseTestFeatureGroup2:
                    assert len(set_feature) == 1
                    assert next(iter(set_feature)).data_type == DataType.STRING

            assert None in type_result
            assert DataType.STRING in type_result
            assert DataType.INT32 in type_result

    def test_create_setup_execution_plan(self) -> None:
        with patch(
            "mloda.core.prepare.accessible_plugins.PreFilterPlugins.resolve_feature_group_compute_framework_limitations"
        ) as mocked_derived_accessible_plugins:
            # setup
            mocked_derived_accessible_plugins.return_value = {
                BaseTestFeatureGroup1: {BaseTestComputeFramework1, BaseTestComputeFramework2},
                BaseTestFeatureGroup2: {BaseTestComputeFramework2},
            }

            features = Features(["BaseTestFeature1", "BaseTestFeature2", Feature.int32_of("BaseTestFeature1")])
            compute_framework = {BaseTestComputeFramework1, BaseTestComputeFramework2}

            links = {
                Link.inner(
                    JoinSpec(BaseLinkTestFeatureGroup1, Index(tuple(["Index1"]))),
                    JoinSpec(BaseTestFeatureGroup2, Index(tuple(["Index1"]))),
                )
            }

            engine = Engine(features, compute_framework, links)

            # run
            data_types = set()

            for step in engine.execution_planner:
                if isinstance(step, FeatureGroupStep):
                    for f in step.features.features:
                        if f.name == FeatureName("BaseTestFeature1"):
                            data_types.add(f.data_type)

                        if f.name == FeatureName("BaseTestFeature1"):
                            assert not step.required_uuids
                        else:
                            assert step.required_uuids

            assert len(data_types) == 3
            assert isinstance(engine.execution_planner, ExecutionPlan)

    def test_compute_returns_independent_execution_planner_state(self) -> None:
        """Done state lives on each orchestrator (real-run no-leak is pinned by TestConcurrentRunsOnOneSession)."""
        with patch(
            "mloda.core.prepare.accessible_plugins.PreFilterPlugins.resolve_feature_group_compute_framework_limitations"
        ) as mocked_derived_accessible_plugins:
            mocked_derived_accessible_plugins.return_value = {
                BaseTestFeatureGroup1: {BaseTestComputeFramework1, BaseTestComputeFramework2},
                BaseTestFeatureGroup2: {BaseTestComputeFramework2},
            }

            features = Features(["BaseTestFeature1", "BaseTestFeature2", Feature.int32_of("BaseTestFeature1")])
            compute_framework = {BaseTestComputeFramework1, BaseTestComputeFramework2}

            links = {
                Link.inner(
                    JoinSpec(BaseLinkTestFeatureGroup1, Index(tuple(["Index1"]))),
                    JoinSpec(BaseTestFeatureGroup2, Index(tuple(["Index1"]))),
                )
            }

            engine = Engine(features, compute_framework, links)

            steps = list(engine.execution_planner)
            assert len(steps) > 0, "Execution plan must have at least one step"
            for step in steps:
                assert not hasattr(step, "step_is_done")

            orchestrator1 = engine.compute()
            orchestrator2 = engine.compute()
            assert isinstance(orchestrator1, ExecutionOrchestrator)
            assert isinstance(orchestrator2, ExecutionOrchestrator)
            assert orchestrator1.execution_planner is orchestrator2.execution_planner
            for orchestrator in (orchestrator1, orchestrator2):
                assert orchestrator.data_lifecycle_manager.transformer is engine.transformer
                assert orchestrator.transformer is engine.transformer

            # Mark every step done in orchestrator1's run state only.
            for step in orchestrator1.execution_planner:
                orchestrator1.worker_manager.result_uuids_collection.add(step.uuid)

            for step in orchestrator2.execution_planner:
                assert step.uuid not in orchestrator2.worker_manager.result_uuids_collection
                assert not hasattr(step, "step_is_done")

    def test_setup_features_recursion_does_not_recreate_prefilter_plugins(self) -> None:
        """PreFilterPlugins should be created once in __init__, not per feature in setup_features_recursion."""
        original_init = PreFilterPlugins.__init__

        init_call_count = 0

        def tracking_init(self_pfp: Any, *args: Any, **kwargs: Any) -> None:
            nonlocal init_call_count
            init_call_count += 1
            original_init(self_pfp, *args, **kwargs)

        with (
            patch.object(PreFilterPlugins, "__init__", tracking_init),
            patch("mloda.core.core.engine.Engine.create_setup_execution_plan"),
        ):
            features = Features(["BaseTestFeature1", "BaseTestFeature2"])
            compute_framework = {BaseTestComputeFramework1, BaseTestComputeFramework2}

            engine = Engine(features, compute_framework, None)

            # Reset counter after __init__ to isolate setup_features_recursion calls
            assert init_call_count == 1, (
                f"PreFilterPlugins should be instantiated exactly once during Engine.__init__, "
                f"but was instantiated {init_call_count} times"
            )

            init_call_count = 0
            engine.setup_features_recursion(features)

            assert init_call_count == 0, (
                f"PreFilterPlugins should not be instantiated during setup_features_recursion, "
                f"but was instantiated {init_call_count} time(s). "
                f"setup_features_recursion should reuse self.accessible_plugins from __init__"
            )

    def test_setup_features_recursion_does_not_mutate_callers_links_set(self) -> None:
        """Engine.__init__ stores the caller's links set by reference (self.links = links); the
        per-batch pre-pass in setup_features_recursion must not add into that same object, or a
        caller reusing its own links set across runs would see it grow with every run."""
        with (
            patch(
                "mloda.core.prepare.accessible_plugins.PreFilterPlugins.resolve_feature_group_compute_framework_limitations"
            ) as mocked_derived_accessible_plugins,
            patch("mloda.core.core.engine.Engine.create_setup_execution_plan"),
        ):
            mocked_derived_accessible_plugins.return_value = {
                BaseTestFeatureGroup1: [BaseTestComputeFramework1, BaseTestComputeFramework2],
                BaseTestFeatureGroup2: [BaseTestComputeFramework1],
            }

            link = Link.inner(
                JoinSpec(BaseLinkTestFeatureGroup1, Index(tuple(["Index1"]))),
                JoinSpec(BaseTestGraphFeatureGroup3, Index(tuple(["Index1"]))),
            )
            links: set[Link] = set()
            features = Features([Feature("BaseTestFeature1", link=link), "BaseTestFeature2"])
            compute_framework = {BaseTestComputeFramework1, BaseTestComputeFramework2}

            engine = Engine(features, compute_framework, links)
            engine.setup_features_recursion(features)

            assert links == set(), "Engine must not mutate the caller's own links set object"


def _plan_input_engine(plan_object: Feature, alias: Feature | None) -> Engine:
    engine = Engine.__new__(Engine)
    engine._requested = {id(plan_object): plan_object}
    if alias is not None:
        engine._requested[id(alias)] = plan_object
    engine._snapshots = {}
    return engine


_NO_STUCK: frozenset[str] = frozenset()


class TestConsumersFirst:
    @pytest.mark.parametrize(
        "names, naming, expected, stuck",
        [
            ("abc", {}, "abc", _NO_STUCK),
            ("tx", {"x": "t"}, "xt", _NO_STUCK),
            ("abcd", {"d": "ab", "c": "b"}, "cdab", _NO_STUCK),
            ("bcde", {"c": "b", "d": "b", "e": "c"}, "ecdb", _NO_STUCK),
            ("txy", {"x": "t", "y": "tx"}, "yxt", _NO_STUCK),
            ("txmyz", {"x": "t", "m": "tx", "y": "t", "z": "x"}, "mzxyt", _NO_STUCK),
            ("xpqyTS", {"x": "S", "p": "T", "q": "Tx", "y": "pS"}, "ypqxTS", _NO_STUCK),
            ("tuxwy", {"x": "wt", "w": "x", "y": "tu"}, "yutxw", frozenset("txw")),
        ],
    )
    def test_orders_consumers_ahead_of_the_requests_they_name(
        self, names: str, naming: dict[str, str], expected: str, stuck: frozenset[str]
    ) -> None:
        meta: dict[str, list[Feature]] = {n: [] for n in names}
        by_name = {n: Feature(f"consumers_first_{n}", options=Options(context={"meta": meta[n]})) for n in names}
        for consumer, named in naming.items():
            meta[consumer].extend(by_name[n] for n in named)
        features = list(by_name.values())
        engine = Engine.__new__(Engine)
        engine._requested = {id(f): f for f in features}

        ordered = [str(f.name).removeprefix("consumers_first_") for f in engine._consumers_first(Features(features))]

        assert "".join(ordered) == expected
        for consumer, named in naming.items():
            for target in named:
                if consumer in stuck and target in stuck:
                    continue
                assert ordered.index(consumer) < ordered.index(target)

    def test_many_consumers_of_several_shared_features_plan_in_listed_order(self) -> None:
        bases = [Feature(f"consumers_first_base{i}") for i in range(2)]
        consumers = [
            Feature(f"consumers_first_consumer{i}", options=Options(context={"meta": list(bases)})) for i in range(300)
        ]
        features = [*bases, *consumers]
        engine = Engine.__new__(Engine)
        engine._requested = {id(f): f for f in features}

        ordered = list(engine._consumers_first(Features(features)))

        assert [f.name for f in ordered] == [f.name for f in [*consumers, *bases]]


class TestPlanInput:
    @pytest.mark.parametrize("second_alias", [False, True])
    @pytest.mark.parametrize("first_alias", [False, True])
    def test_first_reach_returns_the_plan_object_and_the_next_a_clean_copy(
        self, first_alias: bool, second_alias: bool
    ) -> None:
        plan_object = Feature("plan_input_x", initial_requested_data=True)
        alias = Feature("plan_input_x")
        engine = _plan_input_engine(plan_object, alias)
        first = alias if first_alias else plan_object
        second = alias if second_alias else plan_object

        assert engine._plan_input(first) is plan_object
        plan_object.options.add_to_context("late", "value")
        again = engine._plan_input(second)

        assert isinstance(again, Feature)
        assert again is not plan_object
        assert again.name == plan_object.name
        assert again.options.get("late") is None
        assert again.initial_requested_data is False

    def test_unseeded_feature_and_str_are_returned_unchanged(self) -> None:
        engine = _plan_input_engine(Feature("plan_input_z"), None)
        other = Feature("plan_input_other")
        assert engine._plan_input(other) is other
        assert engine._plan_input("plain") == "plain"

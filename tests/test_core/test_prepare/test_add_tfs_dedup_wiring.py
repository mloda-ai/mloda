"""Regression coverage for add_tfs: each JoinStep of one link owns its own hop, keyed by the join
token (Scenario A), and two same-shaped hops from genuinely different parents must not dedup
into one (Scenario B).
"""

from typing import Any, NamedTuple
from uuid import UUID, uuid4

import pytest

from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda.core.prepare.execution_plan import ExecutionPlan, _LineageMemo
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.graph.properties import NodeProperties
from mloda.provider import ComputeFramework
from mloda.provider import FeatureGroup
from mloda.provider import FeatureSet
from mloda.user import DataType
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.user import JoinSpec
from mloda.user import Link
from mloda.user import Options
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)


class DedupBaseFG(FeatureGroup):
    """Unmatchable base so a leaked subclass stays invisible to feature resolution."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return False

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class DedupLeftFG(DedupBaseFG):
    pass


class DedupRightFG(DedupBaseFG):
    pass


class DedupUpstreamFG(DedupBaseFG):
    pass


class DedupDestFG(DedupBaseFG):
    pass


def _feature(name: str, cfw: type[ComputeFramework]) -> Feature:
    feature = Feature(name)
    feature.compute_frameworks = {cfw}
    return feature


# ---------------------------------------------------------------------------
# Scenario A: add_tfs's JoinStep branch
# ---------------------------------------------------------------------------


class JoinStepsOfOneLink(NamedTuple):
    js1: JoinStep
    js2: JoinStep
    graph: Graph


def _join_step(link: Link, source_framework_uuid: UUID, destination_framework_uuid: UUID) -> JoinStep:
    return JoinStep(
        link=link,
        destination_framework=PandasDataFrame,
        source_framework=PyArrowTable,
        required_uuids=set(),
        destination_framework_uuids={destination_framework_uuid},
        source_framework_uuids={source_framework_uuid},
    )


def _two_join_steps_of_one_link() -> JoinStepsOfOneLink:
    """Two JoinSteps over the same link, frameworks, and orientation, so ``fill_tfs_by_joinstep``
    would build two equal hops, but each join owns its own. Each carries its own distinct, non-empty
    source/destination framework uuids, as real JoinSteps do."""
    link = Link.inner(JoinSpec(DedupLeftFG, "id"), JoinSpec(DedupRightFG, "id"))
    js1 = _join_step(link, uuid4(), uuid4())
    js2 = _join_step(link, uuid4(), uuid4())
    return JoinStepsOfOneLink(js1, js2, Graph())


def test_each_joinstep_of_one_link_owns_its_own_transform_hop() -> None:
    scenario = _two_join_steps_of_one_link()

    new_plan = ExecutionPlan().add_tfs([scenario.js1, scenario.js2], scenario.graph)

    tfs_steps = [step for step in new_plan if isinstance(step, TransformFrameworkStep)]
    assert len(tfs_steps) == 2, f"expected one hop per join, got: {tfs_steps}"

    for join_step in (scenario.js1, scenario.js2):
        hop = next(step for step in tfs_steps if step.link_id == join_step.uuid)
        assert join_step.required_uuids == {hop.uuid}
        assert hop.source_framework_uuid == next(iter(join_step.source_framework_uuids))


# ---------------------------------------------------------------------------
# Scenario B: add_tfs's FeatureGroupStep branch
# ---------------------------------------------------------------------------


class FeatureGroupStepDedupScenario(NamedTuple):
    step_a: FeatureGroupStep
    step_b: FeatureGroupStep
    parent_a: Feature
    parent_b: Feature
    producers: list[FeatureGroupStep]
    graph: Graph


def _root_node(graph: Graph, feature: Feature, fg: type[FeatureGroup]) -> None:
    # Graph.add_node is a plain dict assignment and this reset always assigns the same value, so
    # calling this twice for the same feature (the same_parent=True scenario below) is harmless.
    graph.add_node(feature.uuid, NodeProperties(feature, fg))
    graph.parent_to_children_mapping[feature.uuid] = set()


def _dest_step(
    fg: type[FeatureGroup],
    dest_feature: Feature,
    cfw: type[ComputeFramework],
    parent_uuid: UUID,
    graph: Graph,
) -> FeatureGroupStep:
    feature_set = FeatureSet()
    feature_set.add(dest_feature)
    graph.parent_to_children_mapping[dest_feature.uuid] = {parent_uuid}
    return FeatureGroupStep(fg, feature_set, set(), cfw)


def _producer_step(fg: type[FeatureGroup], feature: Feature, cfw: type[ComputeFramework]) -> FeatureGroupStep:
    feature_set = FeatureSet()
    feature_set.add(feature)
    return FeatureGroupStep(fg, feature_set, set(), cfw)


def _feature_group_step_dedup_scenario(same_parent: bool) -> FeatureGroupStepDedupScenario:
    """Two FeatureGroupSteps whose built ``TransformFrameworkStep``s share from/to framework and
    feature-group shape. ``same_parent=True`` pulls both from the same upstream feature (must
    dedup); ``same_parent=False`` pulls from different upstream features (must not dedup).

    Each parent is also produced by a ``FeatureGroupStep`` (``producers``), so the built hops key
    on ``owning_step_of`` for real instead of falling back to the raw parent uuid."""
    graph = Graph()

    parent_a = _feature("dedup_upstream_a", PyArrowTable)
    parent_b = parent_a if same_parent else _feature("dedup_upstream_b", PyArrowTable)
    _root_node(graph, parent_a, DedupUpstreamFG)
    _root_node(graph, parent_b, DedupUpstreamFG)

    producer_a = _producer_step(DedupUpstreamFG, parent_a, PyArrowTable)
    producer_b = producer_a if same_parent else _producer_step(DedupUpstreamFG, parent_b, PyArrowTable)
    producers = [producer_a] if same_parent else [producer_a, producer_b]

    dest_feature_a = _feature("dedup_dest_a", PandasDataFrame)
    dest_feature_b = _feature("dedup_dest_b", PandasDataFrame)
    step_a = _dest_step(DedupDestFG, dest_feature_a, PandasDataFrame, parent_a.uuid, graph)
    step_b = _dest_step(DedupDestFG, dest_feature_b, PandasDataFrame, parent_b.uuid, graph)

    return FeatureGroupStepDedupScenario(step_a, step_b, parent_a, parent_b, producers, graph)


def test_two_feature_group_steps_with_the_same_parent_and_shape_dedup_into_one_transform_step() -> None:
    """Guard against an overly-broad fix: genuinely shared parents must still dedup to one hop."""
    scenario = _feature_group_step_dedup_scenario(same_parent=True)

    new_plan = ExecutionPlan().add_tfs([*scenario.producers, scenario.step_a, scenario.step_b], scenario.graph)

    tfs_steps = [step for step in new_plan if isinstance(step, TransformFrameworkStep)]
    assert len(tfs_steps) == 1, f"expected the two same-parent hops to dedup into one, got: {tfs_steps}"
    tfs_uuid = tfs_steps[0].uuid

    assert scenario.step_a.tfs_ids == {tfs_uuid}
    assert scenario.step_b.tfs_ids == {tfs_uuid}

    assert tfs_uuid in scenario.step_a.required_uuids
    assert tfs_uuid in scenario.step_b.required_uuids


def test_two_feature_group_steps_with_different_parents_get_separate_transform_hops() -> None:
    """A hop only ever moves one physical source's data (execute() takes a single from_cfw), so
    collapsing two different-parent hops into one would starve whichever step's uuid lost the
    dedup of its own source data."""
    scenario = _feature_group_step_dedup_scenario(same_parent=False)
    producer_a, producer_b = scenario.producers

    new_plan = ExecutionPlan().add_tfs([*scenario.producers, scenario.step_a, scenario.step_b], scenario.graph)

    tfs_steps = [step for step in new_plan if isinstance(step, TransformFrameworkStep)]
    assert len(tfs_steps) == 2, (
        f"two feature-group steps with genuinely different parents must NOT collapse into one "
        f"transform hop, got: {[(s.uuid, s.required_uuids) for s in tfs_steps]}"
    )

    hop_a = next(step for step in tfs_steps if scenario.parent_a.uuid in step.required_uuids)
    hop_b = next(step for step in tfs_steps if scenario.parent_b.uuid in step.required_uuids)
    assert hop_a.uuid != hop_b.uuid
    assert hop_a.required_uuids == {scenario.parent_a.uuid}
    assert hop_b.required_uuids == {scenario.parent_b.uuid}

    # Pins the owning-step keying itself, not just its fallback: each hop's source_step_uuid is
    # the producing FeatureGroupStep's uuid, not the raw parent uuid.
    assert hop_a.source_step_uuid == producer_a.uuid
    assert hop_b.source_step_uuid == producer_b.uuid

    assert scenario.step_a.tfs_ids == {hop_a.uuid}
    assert scenario.step_b.tfs_ids == {hop_b.uuid}
    assert scenario.step_a.required_uuids == {hop_a.uuid}
    assert scenario.step_b.required_uuids == {hop_b.uuid}


# ---------------------------------------------------------------------------
# Bug A / Bug B regression coverage
# ---------------------------------------------------------------------------


def _split_root_steps_scenario(
    name_a: str,
    name_b: str,
    *,
    data_type_a: DataType | None = None,
    data_type_b: DataType | None = None,
    options_a: dict[str, Any] | Options | None = None,
    options_b: dict[str, Any] | Options | None = None,
    separate_consumers: bool = False,
    extra_name: str | None = None,
    source_b: type[FeatureGroup] = DedupUpstreamFG,
) -> tuple[list[FeatureGroupStep], FeatureGroupStep, Graph]:
    """Root steps of one class feeding one consumer step, each providing the given feature name.

    With ``separate_consumers`` each of the two parents is read by its own consumer feature in the
    dest step; ``extra_name`` adds a third parent, read by the first consumer feature; ``source_b`` is the
    feature group class of the second parent."""
    graph = Graph()

    parent_a = Feature(name_a, options=options_a, data_type=data_type_a)
    parent_a.compute_frameworks = {PyArrowTable}
    parent_b = Feature(name_b, options=options_b, data_type=data_type_b)
    parent_b.compute_frameworks = {PyArrowTable}
    parents = [parent_a, parent_b]
    if extra_name is not None:
        parents.append(_feature(extra_name, PyArrowTable))

    producers = []
    for parent in parents:
        source = source_b if parent is parent_b else DedupUpstreamFG
        _root_node(graph, parent, source)
        producers.append(_producer_step(source, parent, PyArrowTable))

    dest_feature = _feature("dedup_dest_multi", PandasDataFrame)
    feature_set = FeatureSet()
    feature_set.add(dest_feature)
    if separate_consumers:
        other_dest_feature = _feature("dedup_dest_multi_other", PandasDataFrame)
        feature_set.add(other_dest_feature)
        graph.parent_to_children_mapping[dest_feature.uuid] = {
            parent.uuid for parent in parents if parent is not parent_b
        }
        graph.parent_to_children_mapping[other_dest_feature.uuid] = {parent_b.uuid}
    else:
        graph.parent_to_children_mapping[dest_feature.uuid] = {parent.uuid for parent in parents}
    dest_step = FeatureGroupStep(DedupDestFG, feature_set, set(), PandasDataFrame)

    return producers, dest_step, graph


def _forwarded_context(value: str) -> Options:
    options = Options(context={"fwd_key": value})
    options.inherited_context_keys = frozenset({"fwd_key"})
    return options


class _SameNameCase(NamedTuple):
    kwargs: dict[str, Any]
    fragments: list[str]


_SAME_NAME_RAISE_CASES = {
    "option_differs": _SameNameCase({"options_a": {"unit": "x"}}, ["unit"]),
    "data_type_differs": _SameNameCase(
        {"data_type_a": DataType.INT32, "data_type_b": DataType.INT64}, ["INT32", "INT64"]
    ),
    "forwarded_context_differs": _SameNameCase(
        {"options_a": _forwarded_context("x"), "options_b": _forwarded_context("y")}, ["fwd_key"]
    ),
    "conflict_plus_different_name_split": _SameNameCase(
        {"options_a": {"unit": "x"}, "extra_name": "dedup_shared_other"}, ["unit"]
    ),
    "separate_consumers_option_differs": _SameNameCase(
        {"options_a": {"unit": "x"}, "separate_consumers": True}, ["unit"]
    ),
}


@pytest.mark.parametrize("case", list(_SAME_NAME_RAISE_CASES.values()), ids=list(_SAME_NAME_RAISE_CASES))
def test_one_consumer_reading_one_name_in_two_unlinked_variants_raises(case: _SameNameCase) -> None:
    """A single consumer feature reading the same name from two unlinked same-class steps with differing
    data type or group options would silently use one variant for both, so planning must reject it."""
    producers, dest_step, graph = _split_root_steps_scenario("dedup_shared", "dedup_shared", **case.kwargs)

    with pytest.raises(ValueError) as exc_info:
        ExecutionPlan().add_tfs([*producers, dest_step], graph)

    message = str(exc_info.value)
    for fragment in ["DedupDestFG", "DedupUpstreamFG", "dedup_shared", *case.fragments]:
        assert fragment in message
    assert "Link.inner" not in message
    assert "missing Links" not in message


def test_one_consumer_reading_one_name_from_two_different_classes_raises_missing_links() -> None:
    """Differently-classed sources are a missing Link, not the same-name variant conflict."""
    producers, dest_step, graph = _split_root_steps_scenario(
        "dedup_shared", "dedup_shared", options_a={"unit": "x"}, source_b=DedupLeftFG
    )

    with pytest.raises(ValueError, match="unlinked sources \\(missing Links\\)") as exc_info:
        ExecutionPlan().add_tfs([*producers, dest_step], graph)

    assert "differ in" not in str(exc_info.value)


def test_two_hops_from_the_same_feature_group_class_do_not_raise() -> None:
    """Two root steps of one class that provide the same feature name feed one consumer: either
    step supplies every needed column, so this must not be mistaken for the missing-Link case."""
    producers, dest_step, graph = _split_root_steps_scenario("dedup_shared", "dedup_shared")

    new_plan = ExecutionPlan().add_tfs([*producers, dest_step], graph)

    tfs_steps = [step for step in new_plan if isinstance(step, TransformFrameworkStep)]
    assert len(tfs_steps) == 2, f"expected two distinct hops (different producer instances), got: {tfs_steps}"
    assert dest_step.tfs_ids == {step.uuid for step in tfs_steps}


def test_two_non_root_steps_of_one_class_over_one_shared_root_step_do_not_raise() -> None:
    """Split non-root steps (different names) that descend from one shared root step stay linked."""
    graph = Graph()

    root = _feature("dedup_shared_root", PyArrowTable)
    _root_node(graph, root, DedupLeftFG)
    producer_root = _producer_step(DedupLeftFG, root, PyArrowTable)

    mid_a = _feature("dedup_mid_a", PyArrowTable)
    mid_b = _feature("dedup_mid_b", PyArrowTable)
    graph.add_node(mid_a.uuid, NodeProperties(mid_a, DedupUpstreamFG))
    graph.add_node(mid_b.uuid, NodeProperties(mid_b, DedupUpstreamFG))
    graph.parent_to_children_mapping[mid_a.uuid] = {root.uuid}
    graph.parent_to_children_mapping[mid_b.uuid] = {root.uuid}
    producer_a = _producer_step(DedupUpstreamFG, mid_a, PyArrowTable)
    producer_b = _producer_step(DedupUpstreamFG, mid_b, PyArrowTable)

    dest_feature = _feature("dedup_dest_non_root", PyArrowTable)
    feature_set = FeatureSet()
    feature_set.add(dest_feature)
    graph.parent_to_children_mapping[dest_feature.uuid] = {mid_a.uuid, mid_b.uuid}
    dest_step = FeatureGroupStep(DedupDestFG, feature_set, set(), PyArrowTable)

    ExecutionPlan().add_tfs([producer_root, producer_a, producer_b, dest_step], graph)


def test_two_root_steps_of_one_class_providing_different_names_raise_missing_links() -> None:
    """Only one of the split steps is ever bound, so a consumer reading a different name from each loses a column."""
    producers, dest_step, graph = _split_root_steps_scenario("dedup_shared_a", "dedup_shared_b")

    with pytest.raises(ValueError, match="unlinked sources \\(missing Links\\)") as exc_info:
        ExecutionPlan().add_tfs([*producers, dest_step], graph)

    assert "DedupUpstreamFG" in str(exc_info.value)


def test_parents_linked_by_join_requires_genuine_opposite_sides() -> None:
    """required_uuids on a JoinStep holds every parent of its consumers, not just its own two
    sides; two parents merely co-occurring there must not read as linked. Each side is also
    widened to its own graph ancestors first (see _parents_linked_by_join's own docstring), so a
    populated parent_to_children_mapping (ancestor set) needs its own coverage: an ancestor that
    genuinely bridges to a join side must resolve True, and a populated-but-unrelated ancestor set
    must still resolve False, not over-widen."""
    a, b, dest, src, unrelated = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
    link = Link.inner(JoinSpec(DedupLeftFG, "id"), JoinSpec(DedupRightFG, "id"))
    join_step = JoinStep(
        link=link,
        destination_framework=PandasDataFrame,
        source_framework=PyArrowTable,
        required_uuids={a, b, unrelated, dest, src},
        destination_framework_uuids={dest},
        source_framework_uuids={src},
    )

    graph = Graph()
    _assert_linked_both_orders(a, b, join_step, graph, expected=False)
    _assert_linked_both_orders(dest, src, join_step, graph, expected=True)

    # (a) A derived feature's own ancestor is a genuine join side (src); widening must bridge it
    # to the join's other genuine side (dest) through that ancestor, not just through its own uuid.
    derived = uuid4()
    graph.parent_to_children_mapping[derived] = {src}
    _assert_linked_both_orders(derived, dest, join_step, graph, expected=True)

    # (b) Both sides have a populated, but genuinely unrelated, ancestor set: widening must not
    # over-widen a link out of thin air.
    unrelated_a, unrelated_a_ancestor = uuid4(), uuid4()
    unrelated_b, unrelated_b_ancestor = uuid4(), uuid4()
    graph.parent_to_children_mapping[unrelated_a] = {unrelated_a_ancestor}
    graph.parent_to_children_mapping[unrelated_b] = {unrelated_b_ancestor}
    _assert_linked_both_orders(unrelated_a, unrelated_b, join_step, graph, expected=False)


def _assert_linked_both_orders(a: UUID, b: UUID, join_step: JoinStep, graph: Graph, expected: bool) -> None:
    adjacency = ExecutionPlan._join_adjacency({join_step})
    assert ExecutionPlan._parents_linked_by_join(a, b, adjacency, graph) is expected
    assert ExecutionPlan._parents_linked_by_join(b, a, adjacency, graph) is expected


def _framework_graph(*nodes: tuple[UUID, str, type[ComputeFramework]]) -> Graph:
    graph = Graph()
    for uuid, name, cfw in nodes:
        graph.add_node(uuid, NodeProperties(_feature(name, cfw), DedupUpstreamFG))
    return graph


def _pandas_join(dest: UUID, src: UUID) -> JoinStep:
    return JoinStep(
        link=Link.inner(JoinSpec(DedupLeftFG, "id"), JoinSpec(DedupRightFG, "id")),
        destination_framework=PandasDataFrame,
        source_framework=PandasDataFrame,
        required_uuids={dest, src},
        destination_framework_uuids={dest},
        source_framework_uuids={src},
    )


def test_parent_reaching_a_join_side_only_through_a_framework_hop_is_not_linked() -> None:
    """A hop reads its parent into a new frame, so lineage behind it is not join-bridged."""
    dest, src, hop, same_frame = uuid4(), uuid4(), uuid4(), uuid4()
    graph = _framework_graph(
        (dest, "fh_dest", PandasDataFrame),
        (src, "fh_src", PandasDataFrame),
        (hop, "fh_hop", PyArrowTable),
        (same_frame, "fh_same", PandasDataFrame),
    )
    graph.parent_to_children_mapping[hop] = {src}
    graph.parent_to_children_mapping[same_frame] = {dest}

    _assert_linked_both_orders(hop, same_frame, _pandas_join(dest, src), graph, expected=False)


def test_parents_sharing_an_ancestor_without_a_join_path_are_not_linked() -> None:
    """Sharing an ancestor is not a join bridge."""
    dest, src, shared, a, b = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
    graph = _framework_graph(
        (dest, "so_dest", PandasDataFrame),
        (src, "so_src", PandasDataFrame),
        (shared, "so_shared", PandasDataFrame),
        (a, "so_a", PandasDataFrame),
        (b, "so_b", PandasDataFrame),
    )
    graph.parent_to_children_mapping[a] = {shared}
    graph.parent_to_children_mapping[b] = {shared}

    _assert_linked_both_orders(a, b, _pandas_join(dest, src), graph, expected=False)


def test_linked_answer_does_not_depend_on_which_side_already_holds_a_join_side() -> None:
    """One lineage holds both join sides, the other only one: the join between them still links both ways."""
    dest, src, both, only_src = uuid4(), uuid4(), uuid4(), uuid4()
    graph = _framework_graph(
        (dest, "as_dest", PandasDataFrame),
        (src, "as_src", PandasDataFrame),
        (both, "as_both", PandasDataFrame),
        (only_src, "as_only_src", PandasDataFrame),
    )
    graph.parent_to_children_mapping[both] = {dest, src}
    graph.parent_to_children_mapping[only_src] = {src}

    _assert_linked_both_orders(both, only_src, _pandas_join(dest, src), graph, expected=True)


# ---------------------------------------------------------------------------
# A parent matching more than one JoinStep must not depend on set iteration order
# ---------------------------------------------------------------------------


class MatchedJsHubFG(DedupBaseFG):
    """A hub genuinely joined to two different sides, so its uuid is a real side of two JoinSteps."""


class MatchedJsAFG(DedupBaseFG):
    pass


class MatchedJsYFG(DedupBaseFG):
    pass


class MatchedJsConsumerFG(DedupBaseFG):
    pass


def _hub_matches_two_joins_scenario(
    hub_link_token: UUID, other_link_token: UUID
) -> tuple[list[JoinStep | FeatureGroupStep], Graph]:
    """Hub parent P genuinely matches both JoinSteps; only the token order differs between calls. Q is the
    genuine source-side member of ``hub_join_step`` (what ``decide_link_joins`` actually produces: source uuids
    narrowed to genuine declared-side members), so P and Q are linked via real uuid adjacency, not merely
    by sharing a declared-side class."""
    graph = Graph()

    p = _feature("matched_js_hub_p", PandasDataFrame)
    q = _feature("matched_js_a_q", PyArrowTable)
    graph.add_node(p.uuid, NodeProperties(p, MatchedJsHubFG))
    graph.add_node(q.uuid, NodeProperties(q, MatchedJsAFG))
    graph.parent_to_children_mapping[p.uuid] = set()
    graph.parent_to_children_mapping[q.uuid] = set()

    hub_link = Link.inner(JoinSpec(MatchedJsAFG, "id"), JoinSpec(MatchedJsHubFG, "id"))
    other_link = Link.inner(JoinSpec(MatchedJsHubFG, "id2"), JoinSpec(MatchedJsYFG, "id2"))

    hub_join_step = JoinStep(
        link=hub_link,
        destination_framework=PandasDataFrame,
        source_framework=PyArrowTable,
        required_uuids=set(),
        destination_framework_uuids={p.uuid},
        source_framework_uuids={q.uuid},
        token=hub_link_token,
    )
    other_join_step = JoinStep(
        link=other_link,
        destination_framework=PandasDataFrame,
        source_framework=PythonDictFramework,
        required_uuids=set(),
        destination_framework_uuids={p.uuid},
        source_framework_uuids={uuid4()},
        token=other_link_token,
    )

    consumer = _feature("matched_js_consumer", PandasDataFrame)
    feature_set = FeatureSet()
    feature_set.add(consumer)
    graph.parent_to_children_mapping[consumer.uuid] = {p.uuid, q.uuid}
    consumer_step = FeatureGroupStep(MatchedJsConsumerFG, feature_set, {p.uuid, q.uuid}, PandasDataFrame)

    return [hub_join_step, other_join_step, consumer_step], graph


@pytest.mark.parametrize(
    "hub_link_token, other_link_token",
    [(UUID(int=1), UUID(int=2)), (UUID(int=2), UUID(int=1))],
    ids=["hub_link_lower_token", "other_link_lower_token"],
)
def test_parent_matching_two_join_steps_does_not_raise_regardless_of_token_order(
    hub_link_token: UUID, other_link_token: UUID
) -> None:
    execution_plan, graph = _hub_matches_two_joins_scenario(hub_link_token, other_link_token)

    ExecutionPlan().add_tfs(execution_plan, graph)


# ---------------------------------------------------------------------------
# A join-served parent bridging two otherwise-unlinked explicit hops
# ---------------------------------------------------------------------------


class BridgeXFG(DedupBaseFG):
    pass


class BridgeYFG(DedupBaseFG):
    pass


class BridgeUnrelatedFG(DedupBaseFG):
    pass


class BridgeConsumerFG(DedupBaseFG):
    pass


class BridgeScenario(NamedTuple):
    producer_x: FeatureGroupStep
    producer_y: FeatureGroupStep
    join_step: JoinStep
    dest_step: FeatureGroupStep
    graph: Graph


def _bridge_scenario(bridged: bool) -> BridgeScenario:
    """Two genuinely unlinked explicit hops (producer_x, class BridgeXFG on PandasDataFrame;
    producer_y, class BridgeYFG on PyArrowTable) feed one consumer on PythonDictFramework, plus
    join-served parents whose class is an exact match for a hop's own class, on PythonDictFramework
    (what ``decide_link_joins`` actually produces: destination/source uuids are narrowed to genuine
    declared-side members). ``bridged=True`` gives BOTH hops a join-served counterpart, and the two
    counterparts sit on opposite sides of the same JoinStep, so they are themselves genuinely
    linked; this ties both explicit hops into one group. ``bridged=False`` gives only the left hop
    a counterpart, and the link's right side names an unrelated class, so the right hop stays
    genuinely unlinked."""
    graph = Graph()

    parent_x = _feature("bridge_parent_x", PandasDataFrame)
    parent_y = _feature("bridge_parent_y", PyArrowTable)
    bridge_left = _feature("bridge_left_served", PythonDictFramework)
    _root_node(graph, parent_x, BridgeXFG)
    _root_node(graph, parent_y, BridgeYFG)
    _root_node(graph, bridge_left, BridgeXFG)

    producer_x = _producer_step(BridgeXFG, parent_x, PandasDataFrame)
    producer_y = _producer_step(BridgeYFG, parent_y, PyArrowTable)

    right_side = BridgeYFG if bridged else BridgeUnrelatedFG
    link = Link.inner(JoinSpec(BridgeXFG, "id"), JoinSpec(right_side, "id"))

    destination_framework_uuids = {bridge_left.uuid}
    source_framework_uuids: set[UUID] = set()
    dest_parents = {parent_x.uuid, parent_y.uuid, bridge_left.uuid}

    if bridged:
        bridge_right = _feature("bridge_right_served", PythonDictFramework)
        _root_node(graph, bridge_right, BridgeYFG)
        source_framework_uuids = {bridge_right.uuid}
        dest_parents.add(bridge_right.uuid)

    join_step = JoinStep(
        link=link,
        destination_framework=PythonDictFramework,
        source_framework=PythonDictFramework,
        required_uuids=set(),
        destination_framework_uuids=destination_framework_uuids,
        source_framework_uuids=source_framework_uuids,
    )

    dest_feature = _feature("bridge_dest", PythonDictFramework)
    feature_set = FeatureSet()
    feature_set.add(dest_feature)
    graph.parent_to_children_mapping[dest_feature.uuid] = dest_parents
    dest_step = FeatureGroupStep(BridgeConsumerFG, feature_set, set(dest_parents), PythonDictFramework)

    return BridgeScenario(producer_x, producer_y, join_step, dest_step, graph)


def test_join_served_parent_genuinely_bridging_two_hops_does_not_raise() -> None:
    """Two join-served parents, each an exact-class match for one explicit hop and genuinely
    adjacent to each other on the same JoinStep, must merge both hops into one group instead of
    tripping the missing-Links check on the bound-entries-only grouping pass."""
    scenario = _bridge_scenario(bridged=True)

    ExecutionPlan().add_tfs(
        [scenario.producer_x, scenario.producer_y, scenario.join_step, scenario.dest_step], scenario.graph
    )


def test_join_served_parent_linked_to_only_one_hop_still_raises() -> None:
    """Guard against an overly-broad fix: a join-served parent must genuinely bridge BOTH hops,
    not merely be present, for the missing-Links check to stand down."""
    scenario = _bridge_scenario(bridged=False)

    with pytest.raises(ValueError, match="depends on parents from .* unlinked sources \\(missing Links\\)"):
        ExecutionPlan().add_tfs(
            [scenario.producer_x, scenario.producer_y, scenario.join_step, scenario.dest_step], scenario.graph
        )


# ---------------------------------------------------------------------------
# A join-served parent must not bridge two hops that are merely siblings under a
# shared declared-side ancestor, with no genuine join between them
# ---------------------------------------------------------------------------


class SiblingBroadFG(DedupBaseFG):
    """The class a link declares on one side; two unrelated sibling subclasses share it."""


class SiblingS1FG(SiblingBroadFG):
    pass


class SiblingS2FG(SiblingBroadFG):
    pass


class SiblingRightFG(DedupBaseFG):
    pass


class SiblingConsumerFG(DedupBaseFG):
    pass


class SiblingBridgeScenario(NamedTuple):
    producer_s1: FeatureGroupStep
    producer_s2: FeatureGroupStep
    join_step: JoinStep
    consumer_step: FeatureGroupStep
    graph: Graph


def _sibling_bridge_scenario() -> SiblingBridgeScenario:
    """Consumer (PythonDict) pulls from S1 (Pandas) and S2 (PyArrow), two sibling subclasses of a
    link's declared left side with no Link between them, plus a genuinely join-served third parent
    whose class equals S1's exactly (a real declared-side member, as ``decide_link_joins`` narrows
    destination/source uuids to declared-side members only). The join-served parent legitimately
    binds to the S1 hop; it must not also bridge the unrelated S2 hop just because S2 happens to
    descend from the same declared-side base class."""
    graph = Graph()

    p_s1 = _feature("sibling_s1_pandas", PandasDataFrame)
    p_s2 = _feature("sibling_s2_pyarrow", PyArrowTable)
    p_served = _feature("sibling_s1_dict_served", PythonDictFramework)
    _root_node(graph, p_s1, SiblingS1FG)
    _root_node(graph, p_s2, SiblingS2FG)
    _root_node(graph, p_served, SiblingS1FG)

    producer_s1 = _producer_step(SiblingS1FG, p_s1, PandasDataFrame)
    producer_s2 = _producer_step(SiblingS2FG, p_s2, PyArrowTable)

    link = Link.inner(JoinSpec(SiblingBroadFG, "id"), JoinSpec(SiblingRightFG, "id"))
    right_parent = _feature("sibling_right_dict", PythonDictFramework)
    _root_node(graph, right_parent, SiblingRightFG)
    join_step = JoinStep(
        link=link,
        destination_framework=PythonDictFramework,
        source_framework=PythonDictFramework,
        required_uuids=set(),
        destination_framework_uuids={p_served.uuid, right_parent.uuid},
        source_framework_uuids={p_served.uuid, right_parent.uuid},
    )

    consumer = _feature("sibling_consumer", PythonDictFramework)
    feature_set = FeatureSet()
    feature_set.add(consumer)
    parents = {p_s1.uuid, p_s2.uuid, p_served.uuid}
    graph.parent_to_children_mapping[consumer.uuid] = set(parents)
    consumer_step = FeatureGroupStep(SiblingConsumerFG, feature_set, parents, PythonDictFramework)

    return SiblingBridgeScenario(producer_s1, producer_s2, join_step, consumer_step, graph)


def test_join_served_sibling_parent_does_not_bridge_two_unrelated_declared_side_subclasses() -> None:
    """A join-served parent classed as one declared-side subclass must not silently merge an
    unrelated sibling subclass's hop into its group; the two hops share no genuine Link."""
    scenario = _sibling_bridge_scenario()

    with pytest.raises(ValueError, match="depends on parents from .* unlinked sources \\(missing Links\\)"):
        ExecutionPlan().add_tfs(
            [scenario.producer_s1, scenario.producer_s2, scenario.join_step, scenario.consumer_step],
            scenario.graph,
        )


# ---------------------------------------------------------------------------
# _same_framework_lineage with a shared _LineageMemo
# ---------------------------------------------------------------------------


class _CountingMapping(dict[UUID, set[UUID]]):
    """Counts every ``get`` and ``__getitem__`` lookup."""

    lookups = 0

    def get(self, key: UUID, default: Any = None) -> Any:
        self.lookups += 1
        return super().get(key, default)

    def __getitem__(self, key: UUID) -> set[UUID]:
        self.lookups += 1
        return super().__getitem__(key)


def test_same_framework_lineage_lookups_stay_quadratic_on_a_chain_with_a_framework_boundary() -> None:
    size, boundary = 40, 20
    nodes = [uuid4() for _ in range(size)]
    graph = _framework_graph(
        *((node, f"chain_{i}", PyArrowTable if i == boundary else PandasDataFrame) for i, node in enumerate(nodes))
    )
    mapping = _CountingMapping({node: set(nodes[i + 1 :]) for i, node in enumerate(nodes)})
    graph.parent_to_children_mapping = mapping

    memo = _LineageMemo()
    lineages = {node: ExecutionPlan._same_framework_lineage(node, graph, memo) for node in reversed(nodes)}

    for i, node in enumerate(nodes):
        if i < boundary:
            expected = set(nodes[i:boundary])
        elif i == boundary:
            expected = {node}
        else:
            expected = set(nodes[i:])
        assert lineages[node] == expected, f"wrong lineage for chain node {i}"

    assert mapping.lookups <= size * size, (
        f"{mapping.lookups} ancestor lookups for a chain of {size} nodes, expected at most {size * size}"
    )


def test_same_framework_lineage_on_a_diamond_with_a_shared_memo() -> None:
    leaf, left, right, root = uuid4(), uuid4(), uuid4(), uuid4()
    graph = _framework_graph(
        (leaf, "dm_leaf", PandasDataFrame),
        (left, "dm_left", PandasDataFrame),
        (right, "dm_right", PandasDataFrame),
        (root, "dm_root", PandasDataFrame),
    )
    graph.parent_to_children_mapping = {leaf: {left, right, root}, left: {root}, right: {root}, root: set()}

    memo = _LineageMemo()
    assert ExecutionPlan._same_framework_lineage(leaf, graph, memo) == {leaf, left, right, root}
    assert ExecutionPlan._same_framework_lineage(left, graph, memo) == {left, root}
    assert ExecutionPlan._same_framework_lineage(right, graph, memo) == {right, root}
    assert ExecutionPlan._same_framework_lineage(root, graph, memo) == {root}

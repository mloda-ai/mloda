"""ChooseComputeFrameworks as a unit: hard rules, conversion cost, tie order, determinism.
Graphs are built by hand; no run or Engine is involved.
"""

import inspect
import itertools
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NamedTuple
from uuid import UUID

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.link import JoinSpec, Link
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.implementation import Implementation
from mloda.provider import Cause, Divergence, DivergenceKind, FeatureSet
from mloda.provider import OperationFeatureGroup, SubtypeDeclaration, property_spec
from mloda.core.prepare import choose_compute_frameworks
from mloda.core.prepare.choose_compute_frameworks import ChooseComputeFrameworks
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.graph.properties import EdgeProperties, NodeProperties
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from tests.helpers.probe_runner import run_probes

P = PandasDataFrame
A = PyArrowTable
D = PythonDictFramework

# Reason texts are a plan-lock contract, so the tests spell them out instead of importing the constants.
PINNED = "pinned"
ONLY_ALLOWED = "only allowed framework"
RULES = "rules exclude preferred frameworks"
LIST_ORDER = "your list order"
DEFAULT_ORDER = "default order"
SAVES_ONE = "saves 1 conversion"
SAVES_TWO = "saves 2 conversions"
SAVES_THREE = "saves 3 conversions"
SAVES_FIVE = "saves 5 conversions"
CONVERTS_LATER = "converts later"
READS_IN_PLACE = "reads in place"
LOADS_NATIVELY = "loads natively"
PREFERS_MATCHING = "prefers a matching version"
SUM_DIFFERS = "skips NaN in sum"
SUM_TAG = "; runs a version that differs: " + SUM_DIFFERS

_PROBE = Path(__file__).with_name("choose_probe.py")
_PROBE_EXPECTED = {
    "x": "PandasDataFrame",
    "y": "PandasDataFrame",
    "kp": "PandasDataFrame",
    "ka": "PyArrowTable",
    "reason_x": "default order",
    "reason_y": "default order",
    "reason_kp": "only allowed framework",
    "reason_ka": "only allowed framework",
}


class ChooserRootFG(FeatureGroup):
    pass


class ChooserLeafFG(FeatureGroup):
    pass


class ChooserOtherLeafFG(FeatureGroup):
    pass


class ChooserSinkFG(FeatureGroup):
    pass


class ChooserOtherSinkFG(FeatureGroup):
    pass


class ChooserLeftFG(FeatureGroup):
    pass


class ChooserRightFG(FeatureGroup):
    pass


class ChooserChildFG(FeatureGroup):
    pass


class ChooserHostFG(FeatureGroup):
    pass


class ChooserFilterFG(FeatureGroup):
    pass


class ChooserLayerFG(FeatureGroup):
    pass


OP_KEY = "chooser_op_kind"


class ChooserOpFG(OperationFeatureGroup):
    SUBTYPES = SubtypeDeclaration(key=OP_KEY)
    PROPERTY_MAPPING = {
        OP_KEY: property_spec("Chooser toy kind.", strict=True, allowed_values={"sum": "Sum", "median": "Median"}),
    }

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name).startswith("chooser_op_")

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChooserOpPandas(Implementation[ChooserOpFG]):
    feature_group = ChooserOpFG
    compute_framework = PandasDataFrame
    divergences = (
        Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, subtypes=frozenset({"sum"}), reason=SUM_DIFFERS),
    )

    @classmethod
    def calculate(
        cls, group: type[ChooserOpFG], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return data


class ChooserOpPyArrow(Implementation[ChooserOpFG]):
    feature_group = ChooserOpFG
    compute_framework = PyArrowTable

    @classmethod
    def calculate(
        cls, group: type[ChooserOpFG], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return data


OP_IMPLEMENTATIONS: list[type[Implementation[Any]]] = [ChooserOpPandas, ChooserOpPyArrow]


class _HomeConn:
    """Sentinel connection only ChooserHomeFramework accepts."""


class ChooserHomeFramework(ComputeFramework):
    @staticmethod
    def is_available() -> bool:
        return False

    @classmethod
    def expected_data_framework(cls) -> type:
        table: type = pa.Table
        return table

    @classmethod
    def _connection_matches(cls, conn: Any) -> bool:
        return isinstance(conn, _HomeConn)


class ChooserHomeFG(SourceFeatureGroup):
    @classmethod
    def find_sources(
        cls, route: Any, feature_name: str, options: Options, data_access_collection: DataAccessCollection | None
    ) -> list[SourceMatch]:
        return []

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return None

    @classmethod
    def match_connection(cls, match: SourceMatch) -> Any | None:
        return match.access


class ChooserHomeImpl(Implementation[ChooserHomeFG]):
    feature_group = ChooserHomeFG
    compute_framework = ChooserHomeFramework

    @classmethod
    def calculate(cls, serving: Any, match: Any, features: Any, framework: Any) -> Any:
        return None


class ChooserNeutralFG(ChooserHomeFG):
    @classmethod
    def neutral_type(cls, match: SourceMatch) -> type | None:
        return dict


class ChooserGenericNeutralFG(ChooserNeutralFG):
    @classmethod
    def neutral_type(cls, match: SourceMatch) -> Any:
        return dict[str, list[Any]]


H = ChooserHomeFramework


class _Net:
    """Hand-built plan input: graph, FG buckets, link occurrences and filter ties."""

    def __init__(self) -> None:
        self.graph = Graph()
        self.nodes: dict[type[FeatureGroup], set[Feature]] = {}
        self.fg_of: dict[UUID, type[FeatureGroup]] = {}
        self.features: list[Feature] = []
        self.occurrences: list[tuple[Link, UUID, UUID, UUID]] = []
        self.ties: list[tuple[UUID, UUID]] = []
        self.implementations: list[type[Implementation[Any]]] | None = None

    def add(
        self,
        fg: type[FeatureGroup],
        name: str,
        allowed: set[type[ComputeFramework]] | None,
        options: dict[str, Any] | Options | None = None,
        data_type: DataType | None = None,
        pinned: bool = False,
        requested: bool = False,
    ) -> Feature:
        feature = Feature(name, options=options, data_type=data_type)
        feature.initial_requested_data = requested
        feature.framework_pinned = pinned
        feature.compute_frameworks = None if allowed is None else set(allowed)
        self.graph.add_node(feature.uuid, NodeProperties(feature, fg))
        self.nodes.setdefault(fg, set()).add(feature)
        self.fg_of[feature.uuid] = fg
        self.features.append(feature)
        return feature

    def edge(self, parent: Feature, child: Feature) -> None:
        props = EdgeProperties(self.fg_of[parent.uuid], self.fg_of[child.uuid])
        self.graph.add_edge(parent.uuid, child.uuid, props)

    def join(self, link: Link, left: Feature, right: Feature, child: Feature) -> None:
        self.edge(left, child)
        if right is not left:
            self.edge(right, child)
        self.occurrences.append((link, left.uuid, right.uuid, child.uuid))

    def tie(self, host: Feature, filter_feature: Feature) -> None:
        self.ties.append((host.uuid, filter_feature.uuid))

    def orphan(self, fg: type[FeatureGroup], name: str, allowed: set[type[ComputeFramework]]) -> Feature:
        """A graph node the FG buckets do not list."""
        feature = Feature(name)
        feature.compute_frameworks = set(allowed)
        self.graph.add_node(feature.uuid, NodeProperties(feature, fg))
        return feature

    def chooser(
        self,
        positions: Mapping[type[ComputeFramework], int] | None = None,
        chooser_class: type[ChooseComputeFrameworks] = ChooseComputeFrameworks,
        output_framework: type[ComputeFramework] | None = None,
    ) -> ChooseComputeFrameworks:
        extra: dict[str, Any] = {} if self.implementations is None else {"implementations": self.implementations}
        return chooser_class(
            self.graph,
            self.nodes,
            self.occurrences,
            self.ties,
            dict(positions) if positions else {},
            output_framework=output_framework,
            **extra,
        )

    def choose(
        self,
        positions: Mapping[type[ComputeFramework], int] | None = None,
        chooser_class: type[ChooseComputeFrameworks] = ChooseComputeFrameworks,
        output_framework: type[ComputeFramework] | None = None,
    ) -> None:
        self.chooser(positions, chooser_class, output_framework).choose()

    def conversions(self) -> int:
        """Graph edges whose ends ended up on different frameworks."""
        by_uuid = {feature.uuid: feature for feature in self.features}
        return sum(
            1
            for parent, child in self.graph.edges
            if by_uuid[parent].chosen_compute_framework is not by_uuid[child].chosen_compute_framework
        )


def _link(factory: Callable[[JoinSpec, JoinSpec], Link], left: type[FeatureGroup], right: type[FeatureGroup]) -> Link:
    return factory(JoinSpec(left, "idx"), JoinSpec(right, "idx"))


def _throwaway_pair(shared_expected: bool) -> tuple[type[ComputeFramework], type[ComputeFramework]]:
    """Unavailable frameworks with no transformer path unless they share expected_data_framework."""

    class _ExpectedOne:
        pass

    class _ExpectedTwo:
        pass

    class ZzPathOneThrowawayFramework(ComputeFramework):
        @staticmethod
        def is_available() -> bool:
            return False

        @classmethod
        def expected_data_framework(cls) -> type:
            return _ExpectedOne

    class ZzPathTwoThrowawayFramework(ComputeFramework):
        @staticmethod
        def is_available() -> bool:
            return False

        @classmethod
        def expected_data_framework(cls) -> type:
            return _ExpectedOne if shared_expected else _ExpectedTwo

    return ZzPathOneThrowawayFramework, ZzPathTwoThrowawayFramework


# --- output contract and tie order ------------------------------------------------------------------------


def test_choose_sets_a_framework_on_every_feature() -> None:
    net = _Net()
    root = net.add(ChooserRootFG, "choose_every_root", {P, A})
    leaf = net.add(ChooserLeafFG, "choose_every_leaf", {P, A})
    net.edge(root, leaf)

    net.choose()

    assert root.chosen_compute_framework is not None
    assert leaf.chosen_compute_framework is not None


@pytest.mark.parametrize(
    ("positions", "expected", "reason"),
    [
        (None, P, DEFAULT_ORDER),
        ({A: 0}, A, LIST_ORDER),
        ({D: 0, A: 1}, D, LIST_ORDER),
        ({A: 0, D: 1}, A, LIST_ORDER),
    ],
    ids=["default_order", "list_first", "list_first_of_three", "listed_before_unlisted"],
)
def test_a_free_feature_follows_positions_then_default_order(
    positions: dict[type[ComputeFramework], int] | None, expected: type[ComputeFramework], reason: str
) -> None:
    net = _Net()
    feature = net.add(ChooserRootFG, "tie_order_feature", {P, A, D})

    net.choose(positions)

    assert feature.chosen_compute_framework is expected
    assert feature.chosen_compute_framework_reason == reason


def test_connected_free_blocks_share_one_framework() -> None:
    net = _Net()
    root = net.add(ChooserRootFG, "connected_root", {P, A, D})
    leaf = net.add(ChooserLeafFG, "connected_leaf", {P, A, D})
    net.edge(root, leaf)

    net.choose({D: 0})

    assert root.chosen_compute_framework is D
    assert leaf.chosen_compute_framework is D
    assert net.conversions() == 0


# --- rule a and the P1 / P3 shapes -----------------------------------------------------------------------


def test_value_stays_inside_the_allowed_set() -> None:
    net = _Net()
    feature = net.add(ChooserRootFG, "domain_feature", {A, D})

    net.choose({P: 0})

    assert feature.chosen_compute_framework in {A, D}


def test_consumer_pulls_an_unrestricted_source_onto_its_framework() -> None:
    net = _Net()
    root = net.add(ChooserRootFG, "p1_root", {P, A})
    consumer = net.add(ChooserLeafFG, "p1_consumer", {A})
    net.edge(root, consumer)

    net.choose()

    assert root.chosen_compute_framework is A
    assert consumer.chosen_compute_framework is A
    assert net.conversions() == 0
    assert root.chosen_compute_framework_reason == SAVES_ONE
    assert consumer.chosen_compute_framework_reason == ONLY_ALLOWED


def test_restricted_source_pulls_an_unrestricted_consumer_onto_its_framework() -> None:
    net = _Net()
    source = net.add(ChooserRootFG, "p3_source", {A})
    consumer = net.add(ChooserLeafFG, "p3_consumer", {P, A})
    net.edge(source, consumer)

    net.choose()

    assert source.chosen_compute_framework is A
    assert consumer.chosen_compute_framework is A
    assert net.conversions() == 0
    assert source.chosen_compute_framework_reason == ONLY_ALLOWED
    assert consumer.chosen_compute_framework_reason == SAVES_ONE


def test_a_restricted_consumer_of_two_free_roots_pulls_a_link_onto_its_framework() -> None:
    net = _Net()
    left = net.add(ChooserLeftFG, "p2_left", {P, A})
    right = net.add(ChooserRightFG, "p2_right", {P, A})
    child = net.add(ChooserChildFG, "p2_child", {A})
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left, right, child)

    net.choose()

    assert {left.chosen_compute_framework, right.chosen_compute_framework, child.chosen_compute_framework} == {A}


# --- rule b: join agreement ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "left_fw", "right_fw", "positions", "expected"),
    [
        (Link.inner, P, A, None, P),
        (Link.inner, P, A, {A: 0}, A),
        (Link.inner, A, P, None, P),
        (Link.left, P, A, None, P),
        (Link.outer, P, A, {A: 0}, A),
        (Link.right, P, A, None, A),
        (Link.right, A, P, {A: 0}, P),
        (Link.append, P, A, {A: 0}, P),
        (Link.append, A, P, None, A),
        (Link.union, P, A, {A: 0}, P),
        (Link.union, A, P, None, A),
    ],
    ids=[
        "inner_tie_default",
        "inner_tie_positions",
        "inner_swapped_tie_default",
        "left_tie_default",
        "outer_tie_positions",
        "right_is_right_side",
        "right_beats_positions",
        "append_is_left_side",
        "append_swapped",
        "union_is_left_side",
        "union_swapped",
    ],
)
def test_child_framework_follows_the_join_rule(
    factory: Callable[[JoinSpec, JoinSpec], Link],
    left_fw: type[ComputeFramework],
    right_fw: type[ComputeFramework],
    positions: dict[type[ComputeFramework], int] | None,
    expected: type[ComputeFramework],
) -> None:
    net = _Net()
    left = net.add(ChooserLeftFG, "join_rule_left", {left_fw})
    right = net.add(ChooserRightFG, "join_rule_right", {right_fw})
    child = net.add(ChooserChildFG, "join_rule_child", {P, A, D})
    net.join(_link(factory, ChooserLeftFG, ChooserRightFG), left, right, child)

    net.choose(positions)

    assert left.chosen_compute_framework is left_fw
    assert right.chosen_compute_framework is right_fw
    assert child.chosen_compute_framework is expected


def test_a_child_outside_both_join_sides_is_infeasible() -> None:
    net = _Net()
    left = net.add(ChooserLeftFG, "outside_left", {P})
    right = net.add(ChooserRightFG, "outside_right", {A})
    child = net.add(ChooserChildFG, "outside_child", {D})
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left, right, child)

    with pytest.raises(ValueError, match="outside_child"):
        net.choose()


def _side_path_net(mid_allowed: set[type[ComputeFramework]]) -> tuple[_Net, Feature, Feature]:
    net = _Net()
    left = net.add(ChooserLeftFG, "side_path_left", {A})
    right = net.add(ChooserRightFG, "side_path_right", {A})
    mid = net.add(ChooserLayerFG, "side_path_mid", mid_allowed)
    child = net.add(ChooserChildFG, "side_path_child", {A})
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left, right, child)
    net.edge(left, mid)
    net.edge(mid, child)
    return net, left, mid


def test_a_mid_pinned_off_a_link_sides_framework_is_feasible() -> None:
    net, left, mid = _side_path_net({P})

    net.choose()

    assert left.chosen_compute_framework is A
    assert mid.chosen_compute_framework is P


def _side_path_net_mid_below_side_parent() -> _Net:
    net, _, mid = _side_path_net({P})
    left = next(f for f in net.features if f.name == "side_path_left")
    child = next(f for f in net.features if f.name == "side_path_child")
    below = net.add(ChooserHostFG, "side_path_below", {A})
    net.edge(mid, below)
    net.edge(below, child)
    net.edge(left, child)
    return net


def _side_path_net_two_frames_into_one_consumer() -> _Net:
    net, left, _ = _side_path_net({P})
    child = next(f for f in net.features if f.name == "side_path_child")
    other = net.add(ChooserHostFG, "side_path_other", {A})
    net.edge(left, other)
    net.edge(other, child)
    return net


@pytest.mark.parametrize(
    "build, names",
    [
        pytest.param(
            _side_path_net_mid_below_side_parent,
            ("side_path_mid", "side_path_left"),
            id="mid_below_a_side_framework_parent",
        ),
        pytest.param(
            _side_path_net_two_frames_into_one_consumer,
            ("side_path_other", "side_path_mid"),
            id="one_consumer_two_frames_of_one_side",
        ),
    ],
)
def test_a_side_path_the_chooser_cannot_bridge_is_infeasible(build: Callable[[], _Net], names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="ChooserLayerFG") as error:
        build().choose()

    assert all(name in str(error.value) for name in names)
    assert "missing Links" not in str(error.value)


def test_a_free_mid_between_a_link_side_and_its_consumer_runs_on_the_sides_framework() -> None:
    net, left, mid = _side_path_net({P, A})

    net.choose({P: 0, A: 1})

    assert left.chosen_compute_framework is A
    assert mid.chosen_compute_framework is A


def test_a_link_side_derived_from_the_other_side_keeps_its_own_framework() -> None:
    net = _Net()
    left = net.add(ChooserLeftFG, "derived_side_left", {P})
    right = net.add(ChooserRightFG, "derived_side_right", {A})
    child = net.add(ChooserChildFG, "derived_side_child", {P, A})
    net.edge(left, right)
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left, right, child)

    net.choose()

    assert left.chosen_compute_framework is P
    assert right.chosen_compute_framework is A


def test_a_deep_chain_with_a_link_is_chosen_without_recursion_errors() -> None:
    net = _Net()
    chain = [net.add(ChooserLayerFG, "deep_layer", {A}, {"layer": index}) for index in range(2000)]
    for parent, child in reversed(list(zip(chain, chain[1:]))):
        net.edge(parent, child)
    link = _link(Link.inner, ChooserLayerFG, ChooserLayerFG)
    net.occurrences.append((link, chain[0].uuid, chain[1].uuid, chain[-1].uuid))

    net.choose()

    assert chain[-1].chosen_compute_framework is A


@pytest.mark.parametrize(
    ("factory", "child_allowed", "self_join"),
    [
        (Link.right, {P}, True),
        (Link.append, {A}, False),
        (Link.union, {A}, False),
    ],
    ids=["right_self_join_needs_right_side", "append_needs_left_side", "union_needs_left_side"],
)
def test_a_non_flippable_join_rejects_the_other_side(
    factory: Callable[[JoinSpec, JoinSpec], Link], child_allowed: set[type[ComputeFramework]], self_join: bool
) -> None:
    net = _Net()
    right_fg = ChooserLeftFG if self_join else ChooserRightFG
    left = net.add(ChooserLeftFG, "rigid_left", {P}, {"side": 1})
    right = net.add(right_fg, "rigid_right", {A}, {"side": 2})
    child = net.add(ChooserChildFG, "rigid_child", child_allowed)
    net.join(_link(factory, ChooserLeftFG, right_fg), left, right, child)

    with pytest.raises(ValueError, match="rigid_child"):
        net.choose()


def test_a_right_join_of_distinct_groups_runs_on_the_left_when_the_consumer_cannot_reach_the_right() -> None:
    net = _Net()
    left = net.add(ChooserLeftFG, "rigid_left", {P})
    right = net.add(ChooserRightFG, "rigid_right", {A})
    child = net.add(ChooserChildFG, "rigid_child", {P})
    net.join(_link(Link.right, ChooserLeftFG, ChooserRightFG), left, right, child)

    net.choose()

    assert child.chosen_compute_framework is P


@pytest.mark.parametrize(
    "first_allowed, second_allowed, expected",
    [({P}, {P, A}, P), ({P, A}, {P, A}, A)],
    ids=["flexible_sibling_follows_rigid_consumer_left", "flexible_consumers_stay_right"],
)
def test_consumers_of_one_right_link_share_a_framework(
    first_allowed: set[type[ComputeFramework]],
    second_allowed: set[type[ComputeFramework]],
    expected: type[ComputeFramework],
) -> None:
    link = _link(Link.right, ChooserLeftFG, ChooserRightFG)
    net = _Net()
    left = net.add(ChooserLeftFG, "sib_left", {P})
    right = net.add(ChooserRightFG, "sib_right", {A})
    first = net.add(ChooserChildFG, "sib_first", first_allowed, {"n": 1})
    second = net.add(ChooserChildFG, "sib_second", second_allowed, {"n": 2})
    net.join(link, left, right, first)
    net.join(link, left, right, second)

    net.choose()

    assert first.chosen_compute_framework is expected
    assert second.chosen_compute_framework is expected


def test_a_right_link_with_swapped_side_domains_keeps_its_flexible_consumer_on_its_own_right() -> None:
    link = _link(Link.right, ChooserLeftFG, ChooserRightFG)
    net = _Net()
    left_one = net.add(ChooserLeftFG, "var_left", {P}, {"n": 1})
    right_one = net.add(ChooserRightFG, "var_right", {A}, {"n": 1})
    left_two = net.add(ChooserLeftFG, "var_left", {A}, {"n": 2})
    right_two = net.add(ChooserRightFG, "var_right", {P}, {"n": 2})
    rigid = net.add(ChooserChildFG, "var_rigid", {P}, {"n": 1})
    flexible = net.add(ChooserChildFG, "var_flexible", {P, A}, {"n": 2})
    net.join(link, left_one, right_one, rigid)
    net.join(link, left_two, right_two, flexible)

    net.choose({A: 0})

    assert rigid.chosen_compute_framework is P
    assert flexible.chosen_compute_framework is P


def test_a_right_link_keeps_a_consumer_on_its_own_right_when_no_left_only_sibling_shares_its_sides() -> None:
    link = _link(Link.right, ChooserLeftFG, ChooserRightFG)
    net = _Net()
    l1 = net.add(ChooserLeftFG, "pair_left", {P, A}, {"n": 1})
    l2 = net.add(ChooserLeftFG, "pair_left", {P, A}, {"n": 2})
    r1 = net.add(ChooserRightFG, "pair_right", {D}, {"n": 1})
    r2 = net.add(ChooserRightFG, "pair_right", {D}, {"n": 2})
    c1 = net.add(ChooserChildFG, "pair_child", {P}, {"n": 1})
    c2 = net.add(ChooserChildFG, "pair_child", {A, D}, {"n": 2})
    net.join(link, l1, r1, c1)
    net.join(link, l2, r2, c2)

    net.choose({A: 0, D: 1, P: 2})

    assert c1.chosen_compute_framework is P
    assert c2.chosen_compute_framework is D


def test_a_right_link_consumer_that_also_consumes_an_inner_link_resolves_as_a_chained_hop() -> None:
    right_link = _link(Link.right, ChooserLeftFG, ChooserRightFG)
    inner_link = _link(Link.inner, ChooserLeafFG, ChooserOtherLeafFG)
    net = _Net()
    left = net.add(ChooserLeftFG, "hop_left", {P})
    right = net.add(ChooserRightFG, "hop_right", {A})
    leaf = net.add(ChooserLeafFG, "hop_leaf", {D})
    other_leaf = net.add(ChooserOtherLeafFG, "hop_other_leaf", {D})
    y = net.add(ChooserChildFG, "hop_y", {P}, {"n": 1})
    x = net.add(ChooserChildFG, "hop_x", {A, D}, {"n": 2})
    net.join(right_link, left, right, y)
    net.join(right_link, left, right, x)
    net.join(inner_link, leaf, other_leaf, x)

    net.choose()

    assert y.chosen_compute_framework is P
    assert x.chosen_compute_framework is D


@pytest.mark.parametrize(
    ("factory", "expected"),
    [(Link.inner, P), (Link.right, A), (Link.append, P)],
    ids=["inner", "right", "append"],
)
def test_a_self_join_follows_the_same_rule(
    factory: Callable[[JoinSpec, JoinSpec], Link], expected: type[ComputeFramework]
) -> None:
    net = _Net()
    left = net.add(ChooserLeftFG, "self_join_left", {P}, {"side": 1})
    right = net.add(ChooserLeftFG, "self_join_right", {A}, {"side": 2})
    child = net.add(ChooserChildFG, "self_join_child", {P, A})
    net.join(_link(factory, ChooserLeftFG, ChooserLeftFG), left, right, child)

    net.choose()

    assert child.chosen_compute_framework is expected


# --- rule c: side agreement ------------------------------------------------------------------------------


def test_children_of_one_link_with_the_same_side_pair_pick_the_same_side() -> None:
    link = _link(Link.inner, ChooserLeftFG, ChooserRightFG)
    net = _Net()
    left_one = net.add(ChooserLeftFG, "side_left", {P}, {"n": 1})
    left_two = net.add(ChooserLeftFG, "side_left", {P}, {"n": 2})
    right_one = net.add(ChooserRightFG, "side_right", {A}, {"n": 1})
    right_two = net.add(ChooserRightFG, "side_right", {A}, {"n": 2})
    child_one = net.add(ChooserChildFG, "side_child", {P, A}, {"n": 1})
    child_two = net.add(ChooserChildFG, "side_child", {P, A}, {"n": 2})
    sink_one = net.add(ChooserSinkFG, "side_sink", {A})
    sink_two = net.add(ChooserOtherSinkFG, "side_other_sink", {P})
    net.join(link, left_one, right_one, child_one)
    net.join(link, left_two, right_two, child_two)
    net.edge(child_one, sink_one)
    net.edge(child_two, sink_two)

    net.choose()

    assert child_one.chosen_compute_framework is child_two.chosen_compute_framework


# --- rule d: filter ties ---------------------------------------------------------------------------------


def test_a_pinned_filter_pulls_its_host_onto_the_pin() -> None:
    net = _Net()
    host = net.add(ChooserHostFG, "filter_pull_host", {P, A})
    pinned = net.add(ChooserFilterFG, "filter_pull_filter", {A}, pinned=True)
    net.tie(host, pinned)

    net.choose()

    assert host.chosen_compute_framework is A
    assert pinned.chosen_compute_framework is A
    assert pinned.chosen_compute_framework_reason == PINNED
    assert host.chosen_compute_framework_reason == RULES


@pytest.mark.parametrize(
    ("host_allowed", "filter_allowed", "positions", "expected"),
    [
        ({P, A}, {P, A, D}, {A: 0}, A),
        ({P, A}, {A, D}, None, A),
        ({P, A, D}, {D, A}, {D: 0}, D),
    ],
    ids=["wider_filter", "narrower_overlap", "positions_inside_overlap"],
)
def test_an_unpinned_filter_stays_with_its_host(
    host_allowed: set[type[ComputeFramework]],
    filter_allowed: set[type[ComputeFramework]],
    positions: dict[type[ComputeFramework], int] | None,
    expected: type[ComputeFramework],
) -> None:
    net = _Net()
    host = net.add(ChooserHostFG, "filter_tie_host", host_allowed)
    filter_feature = net.add(ChooserFilterFG, "filter_tie_filter", filter_allowed)
    net.tie(host, filter_feature)

    net.choose(positions)

    assert host.chosen_compute_framework is expected
    assert filter_feature.chosen_compute_framework is expected


def test_a_filter_pin_outside_the_host_domain_is_infeasible() -> None:
    net = _Net()
    host = net.add(ChooserHostFG, "filter_outside_host", {P})
    pinned = net.add(ChooserFilterFG, "filter_outside_filter", {A})
    net.tie(host, pinned)

    with pytest.raises(ValueError, match="filter_outside_host"):
        net.choose()


def test_two_hosts_of_one_block_tied_to_differently_pinned_filters_are_infeasible() -> None:
    net = _Net()
    host_one = net.add(ChooserHostFG, "one_block_host_one", {P, A})
    host_two = net.add(ChooserHostFG, "one_block_host_two", {P, A})
    pinned_p = net.add(ChooserFilterFG, "one_block_filter_p", {P})
    pinned_a = net.add(ChooserFilterFG, "one_block_filter_a", {A})
    net.tie(host_one, pinned_p)
    net.tie(host_two, pinned_a)

    with pytest.raises(ValueError, match="one_block_host_one"):
        net.choose()


# --- rule e: transformer paths ---------------------------------------------------------------------------


def test_an_edge_without_a_transformer_path_is_infeasible() -> None:
    one, two = _throwaway_pair(shared_expected=False)
    net = _Net()
    root = net.add(ChooserRootFG, "no_path_root", {one})
    leaf = net.add(ChooserLeafFG, "no_path_leaf", {two})
    net.edge(root, leaf)

    with pytest.raises(ValueError, match="no_path_root"):
        net.choose()


def test_a_free_child_avoids_the_missing_path() -> None:
    one, two = _throwaway_pair(shared_expected=False)
    net = _Net()
    root = net.add(ChooserRootFG, "avoid_path_root", {one})
    leaf = net.add(ChooserLeafFG, "avoid_path_leaf", {two, one})
    net.edge(root, leaf)

    net.choose()

    assert leaf.chosen_compute_framework is one


def test_the_same_expected_data_framework_needs_no_path() -> None:
    one, two = _throwaway_pair(shared_expected=True)
    net = _Net()
    root = net.add(ChooserRootFG, "twin_root", {one})
    leaf = net.add(ChooserLeafFG, "twin_leaf", {two})
    net.edge(root, leaf)

    net.choose()

    assert root.chosen_compute_framework is one
    assert leaf.chosen_compute_framework is two


# --- cost ------------------------------------------------------------------------------------------------


def test_one_parent_feeding_two_consumer_groups_on_another_framework_costs_two_conversions() -> None:
    net = _Net()
    root = net.add(ChooserRootFG, "cost_two_root", {P, A})
    leaf_one = net.add(ChooserLeafFG, "cost_two_leaf", {P})
    leaf_two = net.add(ChooserOtherLeafFG, "cost_two_other_leaf", {P})
    sink = net.add(ChooserSinkFG, "cost_two_sink", {A})
    for child in (leaf_one, leaf_two, sink):
        net.edge(root, child)

    net.choose({A: 0})

    assert root.chosen_compute_framework is P


def test_one_parent_feeding_two_blocks_of_one_group_on_another_framework_costs_one_conversion() -> None:
    net = _Net()
    root = net.add(ChooserRootFG, "cost_one_root", {P, A})
    leaf_one = net.add(ChooserLeafFG, "cost_one_leaf", {P}, {"n": 1})
    leaf_two = net.add(ChooserLeafFG, "cost_one_leaf", {P}, {"n": 2})
    sink = net.add(ChooserSinkFG, "cost_one_sink", {A})
    for child in (leaf_one, leaf_two, sink):
        net.edge(root, child)

    net.choose({A: 0})

    assert root.chosen_compute_framework is A


# --- blocks ----------------------------------------------------------------------------------------------


def test_features_of_one_group_with_equal_options_and_allowed_set_get_one_framework() -> None:
    net = _Net()
    first = net.add(ChooserRootFG, "block_first", {P, A, D})
    second = net.add(ChooserRootFG, "block_second", {P, A, D})
    sink_a = net.add(ChooserSinkFG, "block_sink_a", {A})
    sink_d = net.add(ChooserOtherSinkFG, "block_sink_d", {D})
    net.edge(first, sink_a)
    net.edge(second, sink_d)

    net.choose()

    assert first.chosen_compute_framework is second.chosen_compute_framework


# --- output framework ------------------------------------------------------------------------------------


def test_a_free_requested_block_moves_to_the_output_framework() -> None:
    net = _Net()
    feature = net.add(ChooserRootFG, "output_pull_feature", {P, A}, requested=True)

    net.choose({P: 0, A: 1}, output_framework=A)

    assert feature.chosen_compute_framework is A
    assert feature.chosen_compute_framework_reason == SAVES_ONE


def test_an_unrequested_block_is_not_pulled_to_the_output_framework() -> None:
    net = _Net()
    feature = net.add(ChooserRootFG, "output_unrequested_feature", {P, A})

    net.choose({P: 0, A: 1}, output_framework=A)

    assert feature.chosen_compute_framework is P


def test_a_requested_block_without_a_path_to_the_output_is_pruned_to_a_framework_with_one() -> None:
    one, two = _throwaway_pair(shared_expected=False)
    net = _Net()
    feature = net.add(ChooserRootFG, "output_pruned_feature", {one, two}, requested=True)

    net.choose({one: 0, two: 1}, output_framework=two)

    assert feature.chosen_compute_framework is two


def test_a_requested_block_with_no_path_to_the_output_is_infeasible() -> None:
    one, two = _throwaway_pair(shared_expected=False)
    net = _Net()
    net.add(ChooserRootFG, "output_infeasible_feature", {one}, requested=True)

    with pytest.raises(ValueError, match="output_infeasible_feature"):
        net.choose(output_framework=two)


def test_a_pinned_requested_block_with_no_path_to_the_output_is_infeasible() -> None:
    one, two = _throwaway_pair(shared_expected=False)
    net = _Net()
    net.add(ChooserRootFG, "output_pinned_feature", {one}, pinned=True, requested=True)

    with pytest.raises(ValueError, match="output_pinned_feature"):
        net.choose(output_framework=two)


def test_a_framework_sharing_the_outputs_expected_data_framework_costs_nothing() -> None:
    one, two = _throwaway_pair(shared_expected=True)
    net = _Net()
    feature = net.add(ChooserRootFG, "output_twin_feature", {one, two}, requested=True)

    net.choose({one: 0, two: 1}, output_framework=two)

    assert feature.chosen_compute_framework is one
    assert feature.chosen_compute_framework_reason == LIST_ORDER


# --- reasons ---------------------------------------------------------------------------------------------


def test_the_reason_texts_are_the_pinned_lock_contract() -> None:
    assert choose_compute_frameworks.PINNED == PINNED
    assert choose_compute_frameworks.ONLY_ALLOWED == ONLY_ALLOWED
    assert choose_compute_frameworks.RULES == RULES
    assert choose_compute_frameworks.LIST_ORDER == LIST_ORDER
    assert choose_compute_frameworks.DEFAULT_ORDER == DEFAULT_ORDER
    assert choose_compute_frameworks.CONVERTS_LATER == CONVERTS_LATER
    assert choose_compute_frameworks.READS_IN_PLACE == READS_IN_PLACE
    assert choose_compute_frameworks.LOADS_NATIVELY == LOADS_NATIVELY
    assert choose_compute_frameworks.PREFERS_MATCHING == PREFERS_MATCHING
    assert choose_compute_frameworks.DIFFERS == "runs a version that differs"
    assert choose_compute_frameworks.saves_conversions(1) == SAVES_ONE
    assert choose_compute_frameworks.saves_conversions(2) == SAVES_TWO
    assert choose_compute_frameworks.saves_conversions(7) == "saves 7 conversions"


def _reason_pinned(net: _Net) -> list[Feature]:
    return [net.add(ChooserRootFG, "reason_pinned", {P, A}, pinned=True)]


def _reason_saves_two(net: _Net) -> list[Feature]:
    root = net.add(ChooserRootFG, "reason_two_root", {P, A})
    for fg, name in [(ChooserLeafFG, "reason_two_leaf"), (ChooserOtherLeafFG, "reason_two_other_leaf")]:
        net.edge(root, net.add(fg, name, {A}))
    return [root]


def _reason_rules_via_join(net: _Net) -> list[Feature]:
    left = net.add(ChooserLeftFG, "reason_join_left", {P})
    right = net.add(ChooserRightFG, "reason_join_right", {A})
    child = net.add(ChooserChildFG, "reason_join_child", {P, A, D})
    net.join(_link(Link.right, ChooserLeftFG, ChooserRightFG), left, right, child)
    return [child]


def _reason_equal_cost_tie(net: _Net) -> list[Feature]:
    root = net.add(ChooserRootFG, "reason_tie_root", {P, A})
    net.edge(root, net.add(ChooserLeafFG, "reason_tie_leaf_p", {P}))
    net.edge(root, net.add(ChooserOtherLeafFG, "reason_tie_leaf_a", {A}))
    return [root]


def _reason_shared_list_position(net: _Net) -> list[Feature]:
    return [net.add(ChooserRootFG, "reason_shared_position", {P, A})]


def _reason_output_converts_later(net: _Net) -> list[Feature]:
    source = net.add(ChooserRootFG, "reason_out_source", {D})
    consumer = net.add(ChooserLeafFG, "reason_out_consumer", {P, D}, requested=True)
    net.edge(source, consumer)
    return [consumer]


def _reason_chain_converts_later(net: _Net) -> list[Feature]:
    source = net.add(ChooserRootFG, "reason_chain_source", {D})
    mid = net.add(ChooserLeafFG, "reason_chain_mid", {P, D})
    sink = net.add(ChooserSinkFG, "reason_chain_sink", {P})
    net.edge(source, mid)
    net.edge(mid, sink)
    return [mid]


def _reason_two_free_blocks(net: _Net) -> list[Feature]:
    source = net.add(ChooserRootFG, "reason_two_free_source", {D})
    mid_one = net.add(ChooserLeafFG, "reason_two_free_mid_one", {P, D})
    mid_two = net.add(ChooserOtherLeafFG, "reason_two_free_mid_two", {P, D})
    request = net.add(ChooserSinkFG, "reason_two_free_request", {P}, requested=True)
    net.edge(source, mid_one)
    net.edge(mid_one, mid_two)
    net.edge(mid_two, request)
    return [mid_one, mid_two]


def _reason_non_db_converts_at_the_end(net: _Net) -> list[Feature]:
    source = net.add(ChooserRootFG, "reason_end_source", {P})
    consumer = net.add(ChooserLeafFG, "reason_end_consumer", {P, A}, requested=True)
    net.edge(source, consumer)
    return [consumer]


def _reason_fan_in_no_signal(net: _Net) -> list[Feature]:
    left = net.add(ChooserLeftFG, "reason_fan_left", {P})
    right = net.add(ChooserRightFG, "reason_fan_right", {A})
    child = net.add(ChooserChildFG, "reason_fan_child", {P, A})
    extra = net.add(ChooserLeafFG, "reason_fan_extra", {P})
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left, right, child)
    net.edge(left, extra)
    return [child]


def _reason_mixed_depth_block(net: _Net) -> list[Feature]:
    x_shallow = net.add(ChooserRootFG, "reason_mixed_shallow", {D})
    layers = [net.add(ChooserLayerFG, "reason_mixed_layer", {D}, {"layer": index}) for index in range(3)]
    net.edge(layers[0], layers[1])
    net.edge(layers[1], layers[2])
    x_deep = net.add(ChooserRootFG, "reason_mixed_deep", {D})
    net.edge(layers[2], x_deep)
    mid = net.add(ChooserLeafFG, "reason_mixed_mid", {P, D})
    sink = net.add(ChooserSinkFG, "reason_mixed_sink", {P})
    net.edge(x_shallow, mid)
    net.edge(mid, sink)
    return [mid]


def _op(net: _Net, name: str, allowed: set[type[ComputeFramework]], kind: str = "sum", **kwargs: Any) -> Feature:
    net.implementations = OP_IMPLEMENTATIONS
    return net.add(ChooserOpFG, name, allowed, Options(context={OP_KEY: kind}), **kwargs)


def _fresh_op(
    pandas_records: tuple[Divergence, ...], group_records: tuple[Divergence, ...] = ()
) -> tuple[type[OperationFeatureGroup], list[type[Implementation[Any]]]]:
    """A fresh toy group per call so registry leaks stay parallel-safe."""

    class FreshDivFG(OperationFeatureGroup):
        SUBTYPES = SubtypeDeclaration(key=OP_KEY)
        PROPERTY_MAPPING = {
            OP_KEY: property_spec("Toy kind.", strict=True, allowed_values={"sum": "Sum", "median": "Median"}),
        }
        DIVERGENCES = group_records

        @classmethod
        def match_feature_group_criteria(
            cls,
            feature_name: FeatureName | str,
            options: Options,
            data_access_collection: DataAccessCollection | None = None,
        ) -> bool:
            return str(feature_name).startswith("chooser_div_")

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return None

    def calculate(cls: Any, group: Any, data: Any, features: Any, framework: Any) -> Any:
        return data

    pandas_impl = type(
        "FreshDivPandas",
        (Implementation,),
        {
            "feature_group": FreshDivFG,
            "compute_framework": PandasDataFrame,
            "divergences": pandas_records,
            "calculate": classmethod(calculate),
        },
    )
    arrow_impl = type(
        "FreshDivPyArrow",
        (Implementation,),
        {"feature_group": FreshDivFG, "compute_framework": PyArrowTable, "calculate": classmethod(calculate)},
    )
    return FreshDivFG, [pandas_impl, arrow_impl]


def _fresh_div_net(
    net: _Net,
    pandas_records: tuple[Divergence, ...],
    allowed: set[type[ComputeFramework]],
    group_records: tuple[Divergence, ...] = (),
) -> list[Feature]:
    group, impls = _fresh_op(pandas_records, group_records)
    net.implementations = impls
    return [net.add(group, "chooser_div_feature", allowed, Options(context={OP_KEY: "sum"}))]


def _record(kind: DivergenceKind = DivergenceKind.VALUE, reason: str = SUM_DIFFERS, **kwargs: Any) -> Divergence:
    return Divergence(kind=kind, cause=kwargs.pop("cause", Cause.BACKEND), reason=reason, **kwargs)


def _reason_gap_record_does_not_penalize(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (_record(DivergenceKind.GAP, "no sum on pandas", subtypes=frozenset({"sum"})),), {P, A})


def _reason_whole_plugin_record_penalizes(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (_record(),), {P})


def _reason_outputs_record_penalizes_a_whole_feature_request(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (_record(outputs=frozenset({"a"})),), {P})


def _reason_outputs_record_skips_a_request_for_another_part(net: _Net) -> list[Feature]:
    features = _fresh_div_net(net, (_record(outputs=frozenset({"a"})),), {P})
    features[0].record_part("b")
    return features


def _reason_outputs_record_penalizes_a_request_for_its_part(net: _Net) -> list[Feature]:
    features = _fresh_div_net(net, (_record(outputs=frozenset({"a"})),), {P})
    features[0].record_part("a")
    return features


def _reason_whole_plugin_record_prefers_the_matching_version(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (_record(),), {P, A})


def _reason_group_divergences_do_not_change_the_choice(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (), {P, A}, group_records=(_record(subtypes=frozenset({"sum"})),))


def _reason_group_divergences_add_no_tag(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (), {P}, group_records=(_record(),))


def _reason_reasonless_not_implemented(net: _Net) -> list[Feature]:
    record = Divergence(kind=DivergenceKind.GAP, cause=Cause.NOT_IMPLEMENTED)
    other = Divergence(kind=DivergenceKind.VALUE, cause=Cause.NOT_IMPLEMENTED)
    return _fresh_div_net(net, (record, other), {P})


def _reason_equal_texts_render_once(net: _Net) -> list[Feature]:
    records = (_record(subtypes=frozenset({"sum"})), _record(DivergenceKind.TYPE))
    return _fresh_div_net(net, records, {P})


def _reason_credential_reason_is_scrubbed(net: _Net) -> list[Feature]:
    return _fresh_div_net(net, (_record(reason="uses password=hunter2 here"),), {P})


def _reason_prefers_matching(net: _Net) -> list[Feature]:
    return [_op(net, "chooser_op_free", {P, A})]


def _reason_prefers_matching_over_a_conversion(net: _Net) -> list[Feature]:
    source = net.add(ChooserRootFG, "chooser_op_source", {P})
    block = _op(net, "chooser_op_costly", {P, A})
    net.edge(source, block)
    return [block]


def _reason_matching_listed_first_without_changing_the_outcome(net: _Net) -> list[Feature]:
    source = net.add(ChooserRootFG, "chooser_op_dict_source", {D})
    block = _op(net, "chooser_op_listed_first", {P, A})
    net.edge(source, block)
    return [block]


def _reason_only_allowed_divergent(net: _Net) -> list[Feature]:
    return [_op(net, "chooser_op_only", {P})]


def _reason_pinned_divergent(net: _Net) -> list[Feature]:
    return [_op(net, "chooser_op_pinned", {P}, pinned=True)]


def _reason_matching_kind_is_not_divergent(net: _Net) -> list[Feature]:
    return [_op(net, "chooser_op_median", {P, A}, kind="median")]


def _reason_rules_force_divergent(net: _Net) -> list[Feature]:
    left = net.add(ChooserLeftFG, "chooser_op_rules_left", {P})
    right = net.add(ChooserRightFG, "chooser_op_rules_right", {A})
    child = _op(net, "chooser_op_rules_child", {P, D})
    net.join(_link(Link.right, ChooserLeftFG, ChooserRightFG), left, right, child)
    return [child]


def _reason_mixed_members_only_divergent(net: _Net) -> list[Feature]:
    return [_op(net, "chooser_op_sum_member", {P}), _op(net, "chooser_op_median_member", {P}, kind="median")]


def _reason_mixed_members_prefer_matching(net: _Net) -> list[Feature]:
    return [_op(net, "chooser_op_sum_member", {P, A}), _op(net, "chooser_op_median_member", {P, A}, kind="median")]


_HOME_ACCESS = object()


def _home_root(
    net: _Net,
    name: str,
    allowed: set[type[ComputeFramework]],
    pinned: bool = False,
    *,
    fg: type[ChooserHomeFG] = ChooserHomeFG,
    access: Any = _HOME_ACCESS,
    implementations: tuple[type[Implementation[Any]], ...] = (ChooserHomeImpl,),
) -> Feature:
    if implementations:
        net.implementations = list(implementations)
    root = net.add(fg, name, allowed, pinned=pinned, requested=True)
    root.input_data_match = (fg, SourceMatch(source=name, access=_HomeConn() if access is _HOME_ACCESS else access))
    return root


def _reason_home_requested_directly(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_home_direct", {A, H})]


def _reason_home_feeds_a_matching_consumer(net: _Net) -> list[Feature]:
    root = _home_root(net, "reason_home_matching", {A, H})
    net.edge(root, net.add(ChooserLeafFG, "reason_home_matching_consumer", {A, H}, requested=True))
    return [root]


def _reason_home_with_one_off_home_consumer(net: _Net) -> list[Feature]:
    root = _home_root(net, "reason_home_one_off", {A, H})
    net.edge(root, net.add(ChooserLeafFG, "reason_home_one_off_consumer", {A}, requested=True))
    return [root]


def _reason_home_with_two_off_home_consumers(net: _Net) -> list[Feature]:
    root = _home_root(net, "reason_home_two_off", {A, H})
    for fg, name in [(ChooserLeafFG, "reason_home_two_leaf"), (ChooserOtherLeafFG, "reason_home_two_other_leaf")]:
        net.edge(root, net.add(fg, name, {A}, requested=True))
    return [root]


def _reason_home_pinned_off_home(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_home_pinned", {A}, pinned=True)]


def _reason_neutral_alone(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_neutral_alone", {P, A, D}, fg=ChooserNeutralFG, access=None, implementations=())]


def _reason_neutral_feeds_a_consumer(net: _Net) -> list[Feature]:
    root = _home_root(
        net, "reason_neutral_consumer_source", {P, A, D}, fg=ChooserNeutralFG, access=None, implementations=()
    )
    consumer = net.add(ChooserLeafFG, "reason_neutral_consumer", {P, A, D}, requested=True)
    net.edge(root, consumer)
    return [root, consumer]


def _reason_neutral_feeds_a_consumer_that_only_runs_on_pandas(net: _Net) -> list[Feature]:
    root = _home_root(
        net, "reason_neutral_pandas_source", {P, A, D}, fg=ChooserNeutralFG, access=None, implementations=()
    )
    net.edge(root, net.add(ChooserLeafFG, "reason_neutral_pandas_consumer", {P}, requested=True))
    return [root]


def _reason_neutral_pinned_off_native(net: _Net) -> list[Feature]:
    return [
        _home_root(net, "reason_neutral_pinned", {A}, pinned=True, fg=ChooserNeutralFG, access=None, implementations=())
    ]


def _reason_neutral_without_a_native_framework(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_neutral_no_native", {P, A}, fg=ChooserNeutralFG, access=None, implementations=())]


def _reason_neutral_beats_a_first_sorted_non_native(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_neutral_over_home", {D, H}, fg=ChooserNeutralFG, access=None, implementations=())]


def _reason_neutral_implementation_framework_takes_no_charge(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_neutral_impl", {D, H}, fg=ChooserNeutralFG, access=None)]


def _reason_neutral_parameterized_generic(net: _Net) -> list[Feature]:
    return [
        _home_root(
            net, "reason_neutral_generic", {P, A, D}, fg=ChooserGenericNeutralFG, access=None, implementations=()
        )
    ]


def _reason_neutral_with_a_connection_no_framework_accepts(net: _Net) -> list[Feature]:
    return [_home_root(net, "reason_neutral_unmatched_conn", {P, A, D}, fg=ChooserNeutralFG, implementations=())]


def _reason_neutral_without_native_moved_by_a_connection_home(net: _Net) -> list[Feature]:
    neutral = _home_root(
        net, "reason_neutral_moved_source", {P, A}, fg=ChooserNeutralFG, access=None, implementations=()
    )
    home = _home_root(net, "reason_neutral_moved_home", {A, H})
    consumer = net.add(ChooserLeafFG, "reason_neutral_moved_consumer", {A, P}, requested=True)
    net.edge(neutral, consumer)
    net.edge(home, consumer)
    return [neutral, home, consumer]


@pytest.mark.parametrize(
    ("build", "positions", "output", "expected", "frameworks"),
    [
        (_reason_pinned, None, None, [PINNED], [None]),
        (_reason_saves_two, None, None, [SAVES_TWO], [None]),
        (_reason_rules_via_join, None, None, [RULES], [None]),
        (_reason_equal_cost_tie, None, None, [DEFAULT_ORDER], [None]),
        (_reason_equal_cost_tie, {A: 0}, None, [LIST_ORDER], [None]),
        (_reason_shared_list_position, {D: 0}, None, [DEFAULT_ORDER], [None]),
        (_reason_output_converts_later, None, P, [CONVERTS_LATER], [D]),
        (_reason_chain_converts_later, None, None, [CONVERTS_LATER], [D]),
        (_reason_two_free_blocks, None, P, [SAVES_TWO, CONVERTS_LATER], [D, D]),
        (_reason_non_db_converts_at_the_end, {A: 0}, A, [CONVERTS_LATER], [P]),
        (_reason_fan_in_no_signal, {A: 0}, None, [LIST_ORDER], [A]),
        (_reason_mixed_depth_block, None, None, [CONVERTS_LATER], [D]),
        (_reason_prefers_matching, None, None, [PREFERS_MATCHING], [A]),
        (_reason_prefers_matching_over_a_conversion, None, None, [PREFERS_MATCHING], [A]),
        (
            _reason_matching_listed_first_without_changing_the_outcome,
            {A: 0, P: 1, D: 2},
            None,
            [LIST_ORDER],
            [A],
        ),
        (_reason_only_allowed_divergent, None, None, [ONLY_ALLOWED + SUM_TAG], [P]),
        (_reason_pinned_divergent, None, None, [PINNED + SUM_TAG], [P]),
        (_reason_matching_kind_is_not_divergent, None, None, [DEFAULT_ORDER], [P]),
        (_reason_rules_force_divergent, None, None, [RULES + SUM_TAG], [P]),
        (_reason_mixed_members_only_divergent, None, None, [ONLY_ALLOWED + SUM_TAG] * 2, [P, P]),
        (_reason_mixed_members_prefer_matching, None, None, [PREFERS_MATCHING] * 2, [A, A]),
        (_reason_gap_record_does_not_penalize, None, None, [DEFAULT_ORDER], [P]),
        (_reason_whole_plugin_record_penalizes, None, None, [ONLY_ALLOWED + SUM_TAG], [P]),
        (_reason_outputs_record_penalizes_a_whole_feature_request, None, None, [ONLY_ALLOWED + SUM_TAG], [P]),
        (_reason_outputs_record_skips_a_request_for_another_part, None, None, [ONLY_ALLOWED], [P]),
        (_reason_outputs_record_penalizes_a_request_for_its_part, None, None, [ONLY_ALLOWED + SUM_TAG], [P]),
        (_reason_whole_plugin_record_prefers_the_matching_version, None, None, [PREFERS_MATCHING], [A]),
        (_reason_group_divergences_do_not_change_the_choice, None, None, [DEFAULT_ORDER], [P]),
        (_reason_group_divergences_add_no_tag, None, None, [ONLY_ALLOWED], [P]),
        (
            _reason_reasonless_not_implemented,
            None,
            None,
            [ONLY_ALLOWED + "; runs a version that differs: not implemented"],
            [P],
        ),
        (_reason_equal_texts_render_once, None, None, [ONLY_ALLOWED + SUM_TAG], [P]),
        (
            _reason_credential_reason_is_scrubbed,
            None,
            None,
            [ONLY_ALLOWED + "; runs a version that differs: uses password=*** here"],
            [P],
        ),
        (_reason_home_requested_directly, {A: 0, H: 1}, None, [READS_IN_PLACE], [H]),
        (_reason_home_feeds_a_matching_consumer, {A: 0, H: 1}, None, [READS_IN_PLACE], [H]),
        (_reason_home_with_one_off_home_consumer, {A: 0, H: 1}, None, [READS_IN_PLACE], [H]),
        (_reason_home_with_two_off_home_consumers, {H: 0, A: 1}, None, [SAVES_TWO], [A]),
        (_reason_home_pinned_off_home, {H: 0, A: 1}, None, [PINNED], [A]),
        (_reason_neutral_alone, None, None, [LOADS_NATIVELY], [D]),
        (_reason_neutral_feeds_a_consumer, None, None, [LOADS_NATIVELY, LOADS_NATIVELY], [D, D]),
        (_reason_neutral_alone, {A: 0, D: 1}, None, [LIST_ORDER], [A]),
        (_reason_neutral_pinned_off_native, None, None, [PINNED], [A]),
        (_reason_neutral_without_a_native_framework, None, None, [DEFAULT_ORDER], [P]),
        (_reason_neutral_beats_a_first_sorted_non_native, None, None, [LOADS_NATIVELY], [D]),
        (_reason_neutral_implementation_framework_takes_no_charge, None, None, [DEFAULT_ORDER], [H]),
        (_reason_neutral_feeds_a_consumer_that_only_runs_on_pandas, None, None, [LOADS_NATIVELY], [D]),
        (_reason_neutral_parameterized_generic, None, None, [LOADS_NATIVELY], [D]),
        (_reason_neutral_with_a_connection_no_framework_accepts, None, None, [LOADS_NATIVELY], [D]),
        (
            _reason_neutral_without_native_moved_by_a_connection_home,
            None,
            None,
            [READS_IN_PLACE] * 3,
            [P, H, P],
        ),
    ],
    ids=[
        "pinned",
        "saves_two",
        "rules_via_join",
        "tie_default_order",
        "tie_list_order",
        "shared_list_position",
        "output_converts_later",
        "chain_converts_later",
        "two_free_blocks",
        "non_db_converts_at_the_end",
        "fan_in_no_signal",
        "mixed_depth_block",
        "prefers_matching",
        "prefers_matching_over_a_conversion",
        "matching_listed_first_does_not_change_the_outcome",
        "only_allowed_divergent",
        "pinned_divergent",
        "matching_kind_is_not_divergent",
        "rules_force_divergent",
        "mixed_members_only_divergent",
        "mixed_members_prefer_matching",
        "gap_record_does_not_penalize",
        "whole_plugin_record_penalizes",
        "outputs_record_penalizes_a_whole_feature_request",
        "outputs_record_skips_a_request_for_another_part",
        "outputs_record_penalizes_a_request_for_its_part",
        "whole_plugin_record_prefers_the_matching_version",
        "group_divergences_do_not_change_the_choice",
        "group_divergences_add_no_tag",
        "reasonless_not_implemented",
        "equal_texts_render_once",
        "credential_reason_is_scrubbed",
        "home_requested_directly",
        "home_feeds_a_matching_consumer",
        "home_with_one_off_home_consumer",
        "home_with_two_off_home_consumers_leaves",
        "home_pinned_off_home",
        "neutral_alone",
        "neutral_feeds_a_consumer",
        "neutral_with_a_list_keeps_list_order",
        "neutral_pinned_off_native",
        "neutral_without_a_native_framework",
        "neutral_beats_a_first_sorted_non_native",
        "neutral_implementation_framework_takes_no_charge",
        "neutral_feeds_a_consumer_that_only_runs_on_pandas",
        "neutral_parameterized_generic",
        "neutral_with_a_connection_no_framework_accepts",
        "neutral_without_native_moved_by_a_connection_home",
    ],
)
def test_the_reason_names_why_the_framework_was_chosen(
    build: Callable[[_Net], list[Feature]],
    positions: dict[type[ComputeFramework], int] | None,
    output: type[ComputeFramework] | None,
    expected: list[str],
    frameworks: list[type[ComputeFramework] | None],
) -> None:
    net = _Net()
    judged = build(net)

    net.choose(positions, output_framework=output)

    assert [f.chosen_compute_framework_reason for f in judged] == expected
    for feature, framework in zip(judged, frameworks):
        if framework is not None:
            assert feature.chosen_compute_framework is framework


def test_an_implementation_pin_keeps_the_divergent_framework_and_tags_the_reason() -> None:
    net = _Net()
    block = _op(net, "chooser_op_impl_pinned", {P, A})
    chooser = ChooseComputeFrameworks(
        net.graph,
        net.nodes,
        net.occurrences,
        net.ties,
        {},
        pin_frameworks={block.uuid: frozenset({P})},
        pinned={block.uuid},
        implementations=OP_IMPLEMENTATIONS,
    )

    chooser.choose()

    assert block.chosen_compute_framework is P
    assert block.chosen_compute_framework_reason == PINNED + SUM_TAG


def test_a_child_on_the_swapped_side_of_one_inner_link_reports_rules() -> None:
    link = _link(Link.inner, ChooserLeftFG, ChooserRightFG)
    net = _Net()
    children = []
    for index, (left_fw, right_fw) in enumerate([(P, A), (A, P)]):
        left = net.add(ChooserLeftFG, "swap_left", {left_fw}, {"n": index})
        right = net.add(ChooserRightFG, "swap_right", {right_fw}, {"n": index})
        children.append(net.add(ChooserChildFG, "swap_child", {P, A}, {"n": index}))
        net.join(link, left, right, children[-1])

    net.choose()

    on_a = [child for child in children if child.chosen_compute_framework is A]
    assert len(on_a) == 1
    assert on_a[0].chosen_compute_framework_reason == RULES


def test_a_host_tied_to_a_top_ranked_pinned_filter_reports_rules() -> None:
    net = _Net()
    host = net.add(ChooserHostFG, "top_pin_host", {P, A})
    pinned = net.add(ChooserFilterFG, "top_pin_filter", {P}, pinned=True)
    net.tie(host, pinned)

    net.choose()

    assert host.chosen_compute_framework is P
    assert host.chosen_compute_framework_reason == RULES


def test_every_member_of_a_block_gets_the_blocks_reason() -> None:
    net = _Net()
    first = net.add(ChooserRootFG, "member_first", {P, A}, pinned=True)
    second = net.add(ChooserRootFG, "member_second", {P, A})

    net.choose()

    assert first.chosen_compute_framework_reason == PINNED
    assert second.chosen_compute_framework_reason == PINNED


# --- determinism and scale -------------------------------------------------------------------------------


# Fresh interpreters cost roughly a second each, so this one needs more than the suite-wide per-test budget.
@pytest.mark.timeout(60)
def test_fresh_interpreters_choose_the_same_frameworks() -> None:
    seeds = [1, 2]
    outputs = run_probes(_PROBE, len(seeds), seeds=seeds)

    assert len(outputs) == len(seeds)
    for position, output in enumerate(outputs):
        plain = {key: value for key, value in output.items() if not key.startswith("addr_")}
        assert plain == _PROBE_EXPECTED, f"probe {position} chose {plain}, expected {_PROBE_EXPECTED}"
    assert outputs[0] == outputs[1], "blocks equal but for an option object's address chose differently per process"


@pytest.mark.parametrize("positions", [{A: 0, D: 1}, None], ids=["list_order", "no_positions"])
def test_a_thirty_block_component_with_a_tied_optimum_solves_quickly(
    positions: dict[type[ComputeFramework], int] | None,
) -> None:
    net = _Net()
    pins: dict[int, type[ComputeFramework]] = {0: A, 10: D, 20: A, 29: D}
    layers = [
        net.add(ChooserLayerFG, "layer", {pins[index]} if index in pins else {P, A, D}, {"layer": index})
        for index in range(30)
    ]
    for parent, child in zip(layers, layers[1:]):
        net.edge(parent, child)

    chooser = net.chooser(positions)  # built before the timer: construction carries one-time cold setup
    started = time.thread_time()
    chooser.choose()
    elapsed = time.thread_time() - started

    assert elapsed < 5.0, f"choosing took {elapsed:.1f}s"
    assert net.conversions() == 3
    for index, framework in pins.items():
        assert layers[index].chosen_compute_framework is framework


@pytest.mark.parametrize("positions", [{A: 0, D: 1}, None], ids=["list_order", "no_positions"])
def test_an_empty_implementations_collection_reproduces_passing_none(
    positions: dict[type[ComputeFramework], int] | None,
) -> None:
    outcomes = []
    for implementations in (None, list[type[Implementation[Any]]]()):
        net = _Net()
        net.implementations = implementations
        pins: dict[int, type[ComputeFramework]] = {0: A, 10: D, 20: A, 29: D}
        layers = [
            net.add(ChooserLayerFG, "layer", {pins[i]} if i in pins else {P, A, D}, {"layer": i}) for i in range(30)
        ]
        for parent, child in zip(layers, layers[1:]):
            net.edge(parent, child)
        net.choose(positions)
        outcomes.append([(f.chosen_compute_framework, f.chosen_compute_framework_reason) for f in layers])

    assert outcomes[0] == outcomes[1]


# --- search scale (F2) -----------------------------------------------------------------------------------


def test_an_infeasible_chain_raises_quickly_and_names_the_failing_block() -> None:
    one, _two = _throwaway_pair(shared_expected=False)
    net = _Net()
    layers = [net.add(ChooserLayerFG, "blowup_layer", {P, A, D}, {"layer": index}) for index in range(16)]
    sink = net.add(ChooserSinkFG, "blowup_sink", {one})
    for parent, child in zip(layers, layers[1:]):
        net.edge(parent, child)
    net.edge(layers[-1], sink)

    chooser = net.chooser()
    started = time.thread_time()
    with pytest.raises(ValueError, match="blowup_sink") as raised:
        chooser.choose()
    elapsed = time.thread_time() - started

    assert elapsed < 1.0, f"raising took {elapsed:.1f}s"
    assert "blowup_layer" not in str(raised.value), "the message must name the emptied block, not the whole component"
    assert "transform path" in str(raised.value)


class _AllConvertibleChooser(ChooseComputeFrameworks):
    """Every framework pair converts, so throwaway frameworks need no registered transformers."""

    def _convertible(self, source: type[ComputeFramework], target: type[ComputeFramework]) -> bool:
        return True


def _six_frameworks() -> list[type[ComputeFramework]]:
    def make(name: str) -> type[ComputeFramework]:
        return type(name, (ComputeFramework,), {"is_available": staticmethod(lambda: False)})

    return [make(f"ZzScale{letter}ThrowawayFramework") for letter in "ABCDEF"]


def test_a_twenty_five_block_six_framework_component_with_a_forced_conversion_solves_quickly() -> None:
    fws = _six_frameworks()
    everything = set(fws)
    pins = [fws[5]] * 5 + [fws[4]] * 2 + fws[:2]
    net = _Net()
    hub = net.add(ChooserHostFG, "scale_hub", everything)
    leaves = []
    for index, pin in enumerate(pins):
        leaf_fg = type(f"ChooserScaleLeaf{index}FG", (FeatureGroup,), {})
        leaves.append(net.add(leaf_fg, f"scale_leaf_{index}", {pin}))
        net.edge(hub, leaves[-1])
    fillers = [net.add(ChooserLayerFG, "scale_filler", everything, {"layer": index}) for index in range(15)]
    for parent, child in zip([hub, *fillers], fillers):
        net.edge(parent, child)
    assert len(net.features) == 25

    chooser = net.chooser(chooser_class=_AllConvertibleChooser)
    started = time.thread_time()
    chooser.choose()
    elapsed = time.thread_time() - started

    assert elapsed < 0.2, f"choosing took {elapsed:.1f}s"
    assert hub.chosen_compute_framework is fws[5]
    assert {f.chosen_compute_framework for f in fillers} == {fws[5]}
    assert [leaf.chosen_compute_framework for leaf in leaves] == pins
    assert net.conversions() == 4


def _fan_child(net: _Net, name: str, parents: list[Feature]) -> Feature:
    child = net.add(type(f"Fan{name}FG", (FeatureGroup,), {}), name, {P, A, D}, requested=True)
    for parent in parents:
        net.edge(parent, child)
    return child


def _fan_flat(net: _Net, size: int) -> list[tuple[list[Feature], str, type[ComputeFramework]]]:
    root = net.add(ChooserRootFG, "fan_root", {D})
    children = [_fan_child(net, f"fan_flat_{i}", [root]) for i in range(size)]
    return [([root], ONLY_ALLOWED, D), (children, CONVERTS_LATER, D)]


def _fan_tree(net: _Net, levels: int) -> list[tuple[list[Feature], str, type[ComputeFramework]]]:
    root = net.add(ChooserRootFG, "fan_root", {D})
    expected: list[tuple[list[Feature], str, type[ComputeFramework]]] = [([root], ONLY_ALLOWED, D)]
    saves = [SAVES_THREE, SAVES_FIVE, SAVES_TWO]
    layer = [root]
    for level in range(levels):
        layer = [_fan_child(net, f"fan_tree_{level}_{i}", [layer[i // 3]]) for i in range(len(layer) * 3)]
        expected.append((layer, saves[level], P))
    return expected


def _fan_two_parents(net: _Net, size: int) -> list[tuple[list[Feature], str, type[ComputeFramework]]]:
    root = net.add(ChooserRootFG, "fan_root", {D})
    root2 = net.add(ChooserLeafFG, "fan_root2", {P})
    children = [_fan_child(net, f"fan_two_{i}", [root, root2]) for i in range(size)]
    return [([root], ONLY_ALLOWED, D), ([root2], ONLY_ALLOWED, P), (children, SAVES_ONE, P)]


_FAN_POSITIONS = {D: 0, A: 1, P: 2}


@pytest.mark.parametrize(
    ("build", "size", "positions"),
    [(_fan_flat, 16, None), (_fan_tree, 3, _FAN_POSITIONS), (_fan_two_parents, 16, _FAN_POSITIONS)],
    ids=["flat", "tree", "two_parents"],
)
def test_one_fixed_parent_feeding_many_free_children_is_chosen_quickly(
    build: Callable[[_Net, int], list[tuple[list[Feature], str, type[ComputeFramework]]]],
    size: int,
    positions: dict[type[ComputeFramework], int] | None,
) -> None:
    net = _Net()
    expected = build(net, size)
    chooser = net.chooser(positions, output_framework=P)  # built before the timer
    started = time.thread_time()
    chooser.choose()
    elapsed = time.thread_time() - started

    assert elapsed < 1.0, f"choosing took {elapsed:.1f}s"
    for features, reason, framework in expected:
        assert {f.chosen_compute_framework for f in features} == {framework}
        assert {f.chosen_compute_framework_reason for f in features} == {reason}


def test_a_long_chain_of_separating_blocks_is_chosen_within_a_low_recursion_limit() -> None:
    net = _Net()
    chain = [net.add(ChooserLayerFG, "sep_chain", {A}, {"layer": i}) for i in range(200)]
    leaves = [net.add(ChooserLeafFG, "sep_leaf", {P, A, D}, {"leaf": i}, requested=True) for i in range(200)]
    for i, (block, leaf) in enumerate(zip(chain, leaves)):
        net.edge(block, leaf)
        if i + 1 < len(chain):
            net.edge(block, chain[i + 1])
    chooser = net.chooser(output_framework=P)

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 100)
    try:
        chooser.choose()
    finally:
        sys.setrecursionlimit(limit)

    assert {f.chosen_compute_framework for f in leaves} == {A}
    assert {f.chosen_compute_framework_reason for f in leaves} == {CONVERTS_LATER}


def _separator_net(
    child_allowed: Callable[[list[type[ComputeFramework]]], set[type[ComputeFramework]]],
) -> tuple[_Net, list[type[ComputeFramework]], list[Feature]]:
    fws = _six_frameworks()
    net = _Net()
    sep = net.add(ChooserChildFG, "split_sep", {fws[4], fws[0]})
    right = net.add(ChooserRightFG, "split_right", {fws[2], fws[3]})
    child = net.add(ChooserRootFG, "split_child", child_allowed(fws))
    other = net.add(ChooserOtherLeafFG, "split_other", {fws[0], fws[4]})
    net.join(_link(Link.inner, ChooserChildFG, ChooserRightFG), sep, right, child)
    tail0 = net.add(ChooserLayerFG, "split_tail0", {fws[0], fws[4]}, {"layer": 0})
    tail1 = net.add(ChooserLayerFG, "split_tail1", {fws[0], fws[4]}, {"layer": 1})
    net.edge(sep, other)
    net.edge(other, tail0)
    net.edge(tail0, tail1)
    return net, fws, [sep, right, child, other, tail0, tail1]


def test_a_separator_value_that_leaves_one_part_infeasible_is_undone() -> None:
    net, fws, features = _separator_net(lambda f: {f[0], f[1]})

    net.choose({fws[4]: 0, fws[0]: 1}, chooser_class=_AllConvertibleChooser)

    assert [f.chosen_compute_framework for f in features] == [fws[0], fws[2], fws[0], fws[0], fws[0], fws[0]]
    assert [f.chosen_compute_framework_reason for f in features] == [
        RULES,
        DEFAULT_ORDER,
        RULES,
        SAVES_TWO,
        SAVES_TWO,
        SAVES_ONE,
    ]


def test_a_fully_infeasible_split_plan_names_its_features() -> None:
    net, fws, _features = _separator_net(lambda f: {f[1]})

    with pytest.raises(ValueError, match="^No compute framework assignment satisfies the hard rules") as raised:
        net.choose({fws[4]: 0, fws[0]: 1}, chooser_class=_AllConvertibleChooser)

    for name in ("split_sep", "split_right", "split_child", "split_other", "split_tail0", "split_tail1"):
        assert name in str(raised.value)


def _infeasible_join_message(tail_allowed: set[type[ComputeFramework]]) -> str:
    net = _Net()
    left = net.add(ChooserLeftFG, "listed_left", {P})
    right = net.add(ChooserRightFG, "listed_right", {A})
    child = net.add(ChooserChildFG, "listed_child", {D})
    tail = net.add(ChooserSinkFG, "listed_tail", tail_allowed)
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left, right, child)
    net.edge(child, tail)
    with pytest.raises(ValueError, match="^No compute framework assignment satisfies the hard rules") as raised:
        net.choose(chooser_class=_AllConvertibleChooser)
    return str(raised.value)


def test_a_satisfied_rule_over_single_framework_blocks_is_not_listed_as_involved() -> None:
    message = _infeasible_join_message({D})

    assert "join inner" in message
    assert "transform path ChooserChildFG -> ChooserSinkFG" not in message


def test_a_satisfied_looking_rule_over_a_block_with_two_frameworks_is_still_listed() -> None:
    message = _infeasible_join_message({D, P})

    assert "join inner" in message
    assert "transform path ChooserChildFG -> ChooserSinkFG" in message


_Expected = list[tuple[list[Feature], str, type[ComputeFramework]]]


def _many_chain(net: _Net) -> _Expected:
    chain = [net.add(ChooserLayerFG, "layer", {P}, {"layer": index}) for index in range(2000)]
    for parent, child in zip(chain, chain[1:]):
        net.edge(parent, child)
    leaves = []
    for index, block in enumerate(chain):
        leaves.append(net.add(ChooserLeafFG, "leaf", {P, A}, {"layer": index}, requested=True))
        net.edge(block, leaves[-1])
    return [(chain, ONLY_ALLOWED, P), (leaves, DEFAULT_ORDER, P)]


def _many_single(net: _Net) -> _Expected:
    leaves = [net.add(ChooserLeafFG, "leaf", {P, A}, {"component": i}, requested=True) for i in range(3000)]
    return [(leaves, DEFAULT_ORDER, P)]


def _many_pair(net: _Net) -> _Expected:
    roots, leaves = [], []
    for i in range(3000):
        roots.append(net.add(ChooserRootFG, "root", {D}, {"component": i}))
        leaves.append(net.add(ChooserLeafFG, "leaf", {P, A, D}, {"component": i}, requested=True))
        net.edge(roots[-1], leaves[-1])
    return [(roots, ONLY_ALLOWED, D), (leaves, CONVERTS_LATER, D)]


# Timed on thread CPU time, so waiting for a CPU does not count; setup plus choose can still exceed the default timeout.
@pytest.mark.timeout(30)
@pytest.mark.parametrize("build", [_many_chain, _many_single, _many_pair], ids=["chain", "single", "pair"])
def test_many_blocks_or_components_are_chosen_quickly(build: Callable[[_Net], _Expected]) -> None:
    net = _Net()
    expected = build(net)
    chooser = net.chooser(output_framework=P)  # built before the timer
    started = time.thread_time()
    chooser.choose()
    elapsed = time.thread_time() - started

    assert elapsed < 6.0, f"choosing took {elapsed:.1f}s"
    for features, reason, framework in expected:
        assert {(f.chosen_compute_framework, f.chosen_compute_framework_reason) for f in features} == {
            (framework, reason)
        }


# --- RIGHT self-merge guard (F4) -------------------------------------------------------------------------


def test_a_right_link_whose_sides_share_a_framework_the_child_is_not_on_is_infeasible() -> None:
    net = _Net()
    left_one = net.add(ChooserLeftFG, "guard_left_one", {P})
    right_one = net.add(ChooserRightFG, "guard_right_one", {A})
    left_two = net.add(ChooserLeafFG, "guard_left_two", {D})
    right_two = net.add(ChooserOtherLeafFG, "guard_right_two", {D})
    child = net.add(ChooserChildFG, "guard_child", {P, A})
    net.join(_link(Link.inner, ChooserLeftFG, ChooserRightFG), left_one, right_one, child)
    net.join(_link(Link.right, ChooserLeafFG, ChooserOtherLeafFG), left_two, right_two, child)

    with pytest.raises(ValueError, match="guard_child"):
        net.choose()


# --- block order determinism (F6) ------------------------------------------------------------------------


class _AddressRepr:
    """Option value whose repr carries a chosen address, as a default object repr does."""

    def __init__(self, address: int) -> None:
        self.address = address

    def __repr__(self) -> str:
        return f"<_AddressRepr object at 0x{self.address:x}>"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _AddressRepr) and other.address == self.address

    def __hash__(self) -> int:
        return hash(self.address)


def _choose_with_addresses(addresses: tuple[int, ...]) -> list[str]:
    everything = {P, A, D}
    net = _Net()
    objs = [net.add(ChooserLayerFG, "addr_o", everything, {"o": _AddressRepr(a)}) for a in addresses]
    src = net.add(ChooserRootFG, "addr_src", {P})
    snk = net.add(ChooserSinkFG, "addr_snk", {D})
    leaf = net.add(ChooserLeafFG, "addr_leaf", {A})
    for parent, child in [
        (objs[0], objs[1]),
        (objs[0], src),
        (objs[0], leaf),
        (objs[1], objs[2]),
        (objs[1], snk),
        (objs[2], snk),
        (objs[2], leaf),
    ]:
        net.edge(parent, child)

    net.choose()

    return [f.get_class_name() for f in (c.chosen_compute_framework for c in net.features) if f is not None]


def test_blocks_equal_but_for_an_address_in_an_option_repr_choose_the_same_whatever_the_addresses() -> None:
    outcomes = {tuple(_choose_with_addresses(p)) for p in itertools.permutations((0x1000, 0x2000, 0x3000))}

    assert len(outcomes) == 1, f"the address order changed the assignment: {outcomes}"


def _text_in_both_orders(build: Callable[[tuple[Any, Any]], Any], first: Any, second: Any) -> tuple[str, str]:
    return (
        choose_compute_frameworks.stable_text(build((first, second))),
        choose_compute_frameworks.stable_text(build((second, first))),
    )


def test_set_iteration_differs_for_the_small_ints_used_below() -> None:
    assert list({1, 9}) != list({9, 1})


@pytest.mark.parametrize(
    "build",
    [
        lambda v: Options(group={"k": set(v)}),
        lambda v: Options(group={"k": frozenset(v)}),
        lambda v: Options(group={"k": [{"inner": set(v)}]}),
        lambda v: Options(group={"k": {"inner": [frozenset(v)]}}),
    ],
    ids=["set", "frozenset", "set_in_list_in_dict", "frozenset_in_dict_in_list"],
)
def test_stable_text_of_a_set_option_value_ignores_insertion_order(build: Callable[[tuple[Any, Any]], Any]) -> None:
    one, other = _text_in_both_orders(build, 1, 9)

    assert one == other


@pytest.mark.parametrize("argument", ["propagate_context_keys", "cascade_context_keys"])
def test_stable_text_of_propagate_context_keys_ignores_insertion_order(argument: str) -> None:
    names = [f"key_{i}" for i in range(200)]
    first, second = next((a, b) for a in names for b in names if a < b and list({a, b}) != list({b, a}))

    def build(pair: tuple[str, str]) -> Options:
        if argument == "cascade_context_keys":
            return Options(context={first: 1, second: 2}, cascade_context_keys=frozenset(pair))
        return Options(context={first: 1, second: 2}, propagate_context_keys=frozenset(pair))

    one, other = _text_in_both_orders(build, first, second)

    assert one == other
    assert f"{argument}=" in one
    assert first in one
    assert second in one


def test_stable_text_keeps_a_reader_tuple_option_redacted() -> None:
    class _Reader:
        @classmethod
        def data_access_name(cls) -> str:
            return "reader"

    options = Options(group={"access": (_Reader, {"dsn": "dsn-marker-text"})})

    assert "dsn-marker-text" not in choose_compute_frameworks.stable_text(options)


def test_stable_text_keeps_a_mapping_pointer_raw_so_ordering_keys_differ() -> None:
    first = Options({"SqliteFG": {"sqlite": "a.db"}})
    second = Options({"SqliteFG": {"sqlite": "b.db"}})

    assert choose_compute_frameworks.stable_text(first) != choose_compute_frameworks.stable_text(second)


class _IndexHolder(NamedTuple):
    key: Index


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("1", 1),
        (["None"], [None]),
        (["a, b"], ["a", "b"]),
        ({"in": frozenset({Feature("a")})}, {"in": frozenset({Feature("b")})}),
        (Feature("a", {"k": 1}), Feature("a", {"k": 2})),
        (Feature("a", Options(context={"k": 1})), Feature("a", Options(context={"k": 2}))),
        (Feature("a"), Feature("a", data_type=DataType.INT32)),
        (Feature("a", domain="x"), Feature("a", domain="y")),
        (Feature("a", compute_framework="PandasDataFrame"), Feature("a", compute_framework="PyArrowTable")),
        (Feature("a", implementation="impl_a"), Feature("a", implementation="impl_b")),
        (Index(("a",)), Index(("b",))),
        (Domain("x"), Domain("y")),
        (_IndexHolder(Index(("a",))), _IndexHolder(Index(("b",)))),
        (datetime(2025, 6, 1, 8), datetime(2025, 6, 1, 8, tzinfo=UTC)),
        (date(2025, 6, 1), datetime(2025, 6, 1)),
        ("2025-06-01T08:00:00", datetime(2025, 6, 1, 8)),
    ],
    ids=[
        "str_vs_int",
        "none_text_vs_none",
        "joined_vs_split",
        "feature_in_set",
        "feature_options",
        "feature_context_options",
        "feature_data_type",
        "feature_domain",
        "feature_compute_framework_pin",
        "feature_implementation_pin",
        "index",
        "domain",
        "namedtuple_index",
        "naive_vs_aware_same_wall_clock",
        "date_vs_midnight_datetime",
        "iso_str_vs_datetime",
    ],
)
def test_stable_text_keeps_distinct_values_distinct(a: Any, b: Any) -> None:
    assert choose_compute_frameworks.stable_text(Options(group={"k": a})) != choose_compute_frameworks.stable_text(
        Options(group={"k": b})
    )


_PLUS_TWO = timezone(timedelta(hours=2))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (datetime(2025, 6, 1, 8, tzinfo=UTC), datetime(2025, 6, 1, 10, tzinfo=_PLUS_TWO)),
        (pd.Timestamp("2025-06-01T08:00:00"), datetime(2025, 6, 1, 8)),
        (np.datetime64("2025-06-01T08:00:00", "us"), datetime(2025, 6, 1, 8)),
    ],
    ids=["utc_vs_offset", "pandas_vs_datetime", "numpy_vs_datetime"],
)
def test_stable_text_renders_equal_time_values_alike(a: Any, b: Any) -> None:
    assert choose_compute_frameworks.stable_text(Options(group={"k": a})) == choose_compute_frameworks.stable_text(
        Options(group={"k": b})
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (datetime(2025, 6, 1, 10, tzinfo=_PLUS_TWO), "2025-06-01T08:00:00+00:00"),
        (datetime(2025, 6, 1, 8), "2025-06-01T08:00:00"),
        (date(2025, 6, 1), "2025-06-01"),
    ],
    ids=["aware_as_utc", "naive", "date"],
)
def test_stable_text_pins_the_iso_text_of_a_time_value(value: Any, expected: Any) -> None:
    assert expected in choose_compute_frameworks.stable_text(Options(group={"k": value}))


@pytest.mark.parametrize(
    "value",
    [
        pd.Timestamp("2025-06-01T08:00:00.000000001"),
        datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1))),
        np.datetime64("2025-06-01T08:00:00.000000001"),
        np.datetime64("NaT"),
        pd.NaT,
    ],
    ids=["pandas_ns", "aware_out_of_range", "numpy_sub_microsecond", "numpy_nat", "pandas_nat"],
)
def test_stable_text_keeps_the_repr_of_an_unrenderable_time_value(value: Any) -> None:
    assert repr(value) in choose_compute_frameworks.stable_text(Options(group={"k": value}))


def test_stable_text_strips_the_address_of_a_nested_dict_key() -> None:
    class _Obj:
        pass

    one = choose_compute_frameworks.stable_text(Options(group={"k": {_Obj(): 1}}))
    other = choose_compute_frameworks.stable_text(Options(group={"k": {_Obj(): 1}}))

    assert one == other


def test_stable_text_ignores_nested_dict_key_order() -> None:
    one = choose_compute_frameworks.stable_text(Options(group={"k": {"a": 1, "b": 2}}))
    other = choose_compute_frameworks.stable_text(Options(group={"k": {"b": 2, "a": 1}}))

    assert one == other


def test_stable_text_matches_str_for_plain_options() -> None:
    options = Options(group={"a": "x", "b": 2, "c": [1, "y"]}, context={"d": 3})

    assert choose_compute_frameworks.stable_text(options) == str(options)


def test_stable_text_pins_the_text_of_a_feature_by_content() -> None:
    options = Options(group={"k": 1}, context={"c": 2})

    assert choose_compute_frameworks.stable_text(Feature("a", options, data_type=DataType.INT32)) == (
        "Feature(name='a', options=Options(group={'k': 1}, context={'c': 2}), "
        "data_type=<DataType.INT32: 'INT32'>, domain=None, compute_frameworks=None, implementation=None)"
    )


def _block_data_types(types: list[DataType]) -> list[str]:
    net = _Net()
    for data_type in types:
        net.add(ChooserRootFG, "typed", {P, A}, None, data_type)
    return [block.features[0].data_type.value for block in net.chooser()._blocks() if block.features[0].data_type]


def test_blocks_differing_only_in_data_type_are_ordered_by_data_type_name() -> None:
    types = [DataType.STRING, DataType.INT32, DataType.DOUBLE, DataType.BOOLEAN, DataType.DATE, DataType.BINARY]

    assert _block_data_types(types) == sorted(t.value for t in types)
    assert _block_data_types(types[::-1]) == sorted(t.value for t in types)


# --- empty domains (F7) ----------------------------------------------------------------------------------


@pytest.mark.parametrize("allowed", [set(), None], ids=["empty_set", "none"])
def test_a_block_without_any_allowed_framework_raises_the_unresolved_frameworks_error(
    allowed: set[type[ComputeFramework]] | None,
) -> None:
    net = _Net()
    net.add(ChooserRootFG, "no_framework_feature", allowed)

    with pytest.raises(ValueError, match="no_framework_feature does not have any compute framework"):
        net.choose()


# --- completeness guard (F8) -----------------------------------------------------------------------------


def test_every_graph_node_ends_with_a_chosen_framework() -> None:
    """Regression guard: holds today because every graph node is bucketed."""
    net = _Net()
    root = net.add(ChooserRootFG, "complete_root", {P, A})
    leaf = net.add(ChooserLeafFG, "complete_leaf", {A})
    net.edge(root, leaf)

    net.choose()

    for node in net.graph.nodes:
        assert net.graph.nodes[node].feature.chosen_compute_framework is not None


def test_a_graph_node_the_chooser_never_sees_raises() -> None:
    net = _Net()
    net.add(ChooserRootFG, "seen_root", {P})
    net.orphan(ChooserLeafFG, "unseen_orphan", {P})

    with pytest.raises(ValueError, match="unseen_orphan"):
        net.choose()

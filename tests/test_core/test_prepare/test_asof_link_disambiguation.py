"""Link disambiguation in ``ResolveLinks``: several links that fit one pair of groups must raise.

PART A calls ``_find_matching_links`` directly, PART B runs ``mloda.run_all`` with the link on the left input.
"""

from typing import Any, Literal

import pytest

from mloda.core.abstract_plugins.components.link import Link
from mloda.core.prepare.graph.graph import Graph
from mloda.core.prepare.graph.properties import NodeProperties
from mloda.core.prepare.resolve_links import ResolveLinks
from mloda.provider import DataCreatorFeatureGroup
from mloda.provider import FeatureGroup
from mloda.provider import FeatureSet
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.user import Index
from mloda.user import JoinSpec
from mloda.user import Options
from mloda.user import ParallelizationMode
from mloda.user import PluginCollector
from mloda.user import mloda

# Importing the framework registers it as a ComputeFramework subclass, so
# ``compute_frameworks=["PandasDataFrame"]`` resolves even when this module runs
# in isolation.
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import (  # noqa: F401
    PandasDataFrame,
)


# ============================================================================
# Mock feature groups
# ============================================================================
class AsofFGa(FeatureGroup):
    """Mock left feature group with a single by-key index column 'k'."""

    def input_features(self, _options: Options, _feature_name: FeatureName) -> set[Any] | None:
        return None

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("k",))]


class AsofFGb(FeatureGroup):
    """Mock right feature group with a single by-key index column 'k'."""

    def input_features(self, _options: Options, _feature_name: FeatureName) -> set[Any] | None:
        return None

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("k",))]


class AsofFGaSubOne(AsofFGa):
    """First subclass of the mock left feature group."""


class AsofFGaSubTwo(AsofFGa):
    """Second subclass of the mock left feature group."""


def _link_backward() -> Link:
    return Link.asof(
        JoinSpec(AsofFGa, "k"),
        JoinSpec(AsofFGb, "k"),
        left_time_column="t",
        right_time_column="t",
        direction="backward",
    )


def _link_forward() -> Link:
    return Link.asof(
        JoinSpec(AsofFGa, "k"),
        JoinSpec(AsofFGb, "k"),
        left_time_column="t",
        right_time_column="t",
        direction="forward",
    )


# ============================================================================
# PART A - unit tests on ResolveLinks._find_matching_links
# ============================================================================
class TestLinkDisambiguationUnit:
    def test_unpinned_ambiguous_raises(self) -> None:
        """Two ASOF links over the same pair and right index, differing in direction, must raise."""
        resolver = ResolveLinks(Graph(), {_link_backward(), _link_forward()})

        with pytest.raises(ValueError, match="link="):
            resolver._find_matching_links(AsofFGa, AsofFGb, right_index=Index(("k",)))

    @pytest.mark.parametrize("right_index", [Index(("k",)), None], ids=["with_index", "without_index"])
    def test_given_link_selects_one(self, right_index: Index | None) -> None:
        """Only the passed links are considered, not every link of the resolver."""
        l_back = _link_backward()
        resolver = ResolveLinks(Graph(), {l_back, _link_forward()})

        matched = resolver._find_matching_links(AsofFGa, AsofFGb, links={_link_backward()}, right_index=right_index)

        assert matched == [l_back]

    def test_single_asof_link_still_returns_it(self) -> None:
        l_back = _link_backward()
        resolver = ResolveLinks(Graph(), {l_back})

        matched = resolver._find_matching_links(AsofFGa, AsofFGb, right_index=Index(("k",)))

        assert matched == [l_back]

    def test_several_inner_links_raise(self) -> None:
        l_inner_k = Link.inner(JoinSpec(AsofFGa, "k"), JoinSpec(AsofFGb, "k"))
        l_inner_k2 = Link.inner(JoinSpec(AsofFGa, "k2"), JoinSpec(AsofFGb, "k2"))
        resolver = ResolveLinks(Graph(), {l_inner_k, l_inner_k2})

        with pytest.raises(ValueError, match="link="):
            resolver._find_matching_links(AsofFGa, AsofFGb)

    def test_several_links_over_one_class_do_not_raise(self) -> None:
        """Index chains over one class are legitimate."""
        l_inner_k = Link.inner(JoinSpec(AsofFGa, "k"), JoinSpec(AsofFGa, "k2"))
        l_inner_k2 = Link.inner(JoinSpec(AsofFGa, "k2"), JoinSpec(AsofFGa, "k3"))
        resolver = ResolveLinks(Graph(), {l_inner_k, l_inner_k2})

        matched = resolver._find_matching_links(AsofFGa, AsofFGa)

        assert len(matched) == 2
        assert set(matched) == {l_inner_k, l_inner_k2}

    def test_two_asof_links_over_one_class_raise(self) -> None:
        directions: tuple[Literal["backward", "forward"], ...] = ("backward", "forward")
        links = {
            Link.asof(
                JoinSpec(AsofFGa, "k"),
                JoinSpec(AsofFGa, "k"),
                left_time_column="t",
                right_time_column="t",
                direction=direction,
            )
            for direction in directions
        }
        resolver = ResolveLinks(Graph(), links)

        with pytest.raises(ValueError, match="link="):
            resolver._find_matching_links(AsofFGa, AsofFGa)

    def test_option_variants_that_both_request_the_key_both_fit(self) -> None:
        link = Link.inner(JoinSpec(AsofFGa, "k"), JoinSpec(AsofFGb, "k"))
        nodes: list[tuple[Feature, type[FeatureGroup]]] = [
            (Feature("lv"), AsofFGa),
            (Feature("k", options={"variant": 1}), AsofFGb),
            (Feature("k", options={"variant": 2}), AsofFGb),
        ]
        graph = Graph()
        for feature, feature_group in nodes:
            graph.add_node(feature.uuid, NodeProperties(feature, feature_group))
        left, one, two = (feature.uuid for feature, _ in nodes)
        resolver = ResolveLinks(graph, {link})

        assert resolver._fits(link, left, one, {left, one, two})
        assert resolver._fits(link, left, two, {left, one, two})

    @pytest.mark.parametrize(
        "other_right_key, right_index",
        [("k2", None), ("k", Index(("k",)))],
        ids=["left_index_only", "same_right_key"],
    )
    def test_left_index_selects_one(self, other_right_key: str, right_index: Index | None) -> None:
        first = Link.inner(JoinSpec(AsofFGa, "k"), JoinSpec(AsofFGb, "k"))
        second = Link.inner(JoinSpec(AsofFGa, "k2"), JoinSpec(AsofFGb, other_right_key))
        resolver = ResolveLinks(Graph(), {first, second})

        for link, column in ((first, "k"), (second, "k2")):
            matched = resolver._find_matching_links(
                AsofFGa, AsofFGb, left_index=Index((column,)), right_index=right_index
            )

            assert matched == [link]

    def test_base_class_self_join_does_not_fit_two_subclasses(self) -> None:
        link = Link.inner(JoinSpec(AsofFGa, "k"), JoinSpec(AsofFGa, "k2"))
        nodes: list[tuple[Feature, type[FeatureGroup]]] = [
            (Feature("k"), AsofFGaSubOne),
            (Feature("k2", options={"side": "same"}), AsofFGaSubOne),
            (Feature("k2"), AsofFGaSubTwo),
        ]
        graph = Graph()
        for feature, feature_group in nodes:
            graph.add_node(feature.uuid, NodeProperties(feature, feature_group))
        left, same, other = (feature.uuid for feature, _ in nodes)
        resolver = ResolveLinks(graph, {link})

        assert resolver._fits(link, left, same, {left, same})
        assert not resolver._fits(link, left, other, {left, other})


# ============================================================================
# PART B - integration through mloda.run_all (link pinned on the LEFT feature)
# ============================================================================
# Small data where forward vs backward give DIFFERENT (and non-null) matches so
# the two pin tests cannot both pass by accident.
#   left:  (k,t) = (1,10), (1,20), (2,15)
#   right: (k,t,rv) = (1,5,1), (1,18,2), (1,25,5), (2,5,3), (2,30,4)
# backward: (1,10)->rv1, (1,20)->rv2, (2,15)->rv3   => ["1|10|1","1|20|2","2|15|3"]
# forward:  (1,10)->rv2, (1,20)->rv5, (2,15)->rv4   => ["1|10|2","1|20|5","2|15|4"]
_LEFT_ROWS = {"k": [1, 1, 2], "t": [10, 20, 15], "lv": [100, 200, 300]}
_RIGHT_ROWS = {"k": [1, 1, 1, 2, 2], "t": [5, 18, 25, 5, 30], "rv": [1, 2, 5, 3, 4]}

_EXPECTED_BACKWARD = sorted(["1|10|1", "1|20|2", "2|15|3"])
_EXPECTED_FORWARD = sorted(["1|10|2", "1|20|5", "2|15|4"])


def _disambig_link_backward() -> Link:
    return Link.asof(
        JoinSpec(DisambigLeftFeature, Index(("k",))),
        JoinSpec(DisambigRightFeature, Index(("k",))),
        left_time_column="t",
        right_time_column="t",
        direction="backward",
    )


def _disambig_link_forward() -> Link:
    return Link.asof(
        JoinSpec(DisambigLeftFeature, Index(("k",))),
        JoinSpec(DisambigRightFeature, Index(("k",))),
        left_time_column="t",
        right_time_column="t",
        direction="forward",
    )


class DisambigLeftFeature(DataCreatorFeatureGroup):
    """Left side: emits by-key ``k``, time ``t`` and value ``lv``."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"k", "t", "lv"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return dict(_LEFT_ROWS)


class DisambigRightFeature(DataCreatorFeatureGroup):
    """Right side: emits by-key ``k``, time ``t`` and value ``rv``."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"k", "t", "rv"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return dict(_RIGHT_ROWS)


class DisambigBackwardJoinedFeature(FeatureGroup):
    """Parent FG pinning the BACKWARD link on the joining ``lv`` feature."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="lv", link=_disambig_link_backward(), index=Index(("k",))),
            Feature(name="rv", index=Index(("k",))),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        records = data.to_dict("records")
        return {cls.get_class_name(): [f"{r['k']}|{r['t']}|{r['rv']}" for r in records]}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class DisambigForwardJoinedFeature(FeatureGroup):
    """Parent FG pinning the FORWARD link on the joining ``lv`` feature."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(name="lv", link=_disambig_link_forward(), index=Index(("k",))),
            Feature(name="rv", index=Index(("k",))),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        records = data.to_dict("records")
        return {cls.get_class_name(): [f"{r['k']}|{r['t']}|{r['rv']}" for r in records]}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


_ENABLED = PluginCollector.enabled_feature_groups(
    {
        DisambigLeftFeature,
        DisambigRightFeature,
        DisambigBackwardJoinedFeature,
        DisambigForwardJoinedFeature,
    }
)

# Both ASOF links are registered; only the pin on the joined FG's left feature
# should decide which one fires.
_BOTH_LINKS = {_disambig_link_backward(), _disambig_link_forward()}


def _run_joined(joined_fg: type[FeatureGroup], flight_server: Any) -> list[str]:
    result = mloda.run_all(
        [Feature(name=joined_fg.get_class_name())],
        links=_BOTH_LINKS,
        compute_frameworks=["PandasDataFrame"],
        plugin_collector=_ENABLED,
        flight_server=flight_server,
        parallelization_modes={ParallelizationMode.SYNC},
    )
    assert len(result) == 1
    records = result[0].to_dict("records")
    return sorted(str(r[joined_fg.get_class_name()]) for r in records)


class TestAsofLinkDisambiguationRunAll:
    def test_pinned_backward_selects_backward(self, flight_server: Any) -> None:
        """Pinning the backward link on the left feature must yield backward rows."""
        assert _run_joined(DisambigBackwardJoinedFeature, flight_server) == _EXPECTED_BACKWARD

    def test_pinned_forward_selects_forward(self, flight_server: Any) -> None:
        """Pinning the forward link on the left feature must yield forward rows."""
        assert _run_joined(DisambigForwardJoinedFeature, flight_server) == _EXPECTED_FORWARD

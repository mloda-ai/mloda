"""Discriminator-aware index-key injection for same-class links with distinct join-key column names."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from mloda.core.core.engine import Engine
from mloda.core.core.step.join_step import JoinStep
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup, LinkValidator
from mloda.user import Feature, FeatureName, Features, Index, JoinSpec, Link, Options, PluginCollector
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


_SCLK_ELECTION = {"sclk_nr": [1, 2, 3, 4], "sclk_votes": [10, 20, 30, 40], "sclk_year": [1, 2, 3, 4]}
_SCLK_REGION = {"sclk_code": [2, 3, 4, 5], "sclk_pop": [200, 300, 400, 500], "sclk_term": [2, 3, 4, 5]}
_SCLK_DATA = {"election": _SCLK_ELECTION, "region": _SCLK_REGION}


class SclkSourceFG(DataCreatorFeatureGroup):
    """Root FG with no declared index_columns: injection runs through _add_index_feature_from_links."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"sclk_nr", "sclk_votes", "sclk_code", "sclk_pop", "sclk_year", "sclk_term"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source = features.get_options_key("sclk_source")
        return {name: _SCLK_DATA[source][name] for name in features.get_all_names()}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class SclkIndexedSourceFG(SclkSourceFG):
    """Same shape, but declares index_columns so injection runs through _process_index_feature."""

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("sclk_nr",)), Index(("sclk_code",))]


class SclkOtherFG(DataCreatorFeatureGroup):
    """Distinct class used as the right side of a different-class link."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"sclk_other_key", "sclk_other_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"sclk_other_key": [2, 3, 4, 5], "sclk_other_val": [1, 1, 1, 1]}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class SclkJoinedFG(FeatureGroup):
    """Consumer used only to build a real execution plan for the join-step count."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_pop", options={"sclk_source": "region"}),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


def _link_a() -> Link:
    return Link.inner(
        JoinSpec(SclkSourceFG, "sclk_nr"),
        JoinSpec(SclkSourceFG, "sclk_code"),
        left_discriminator={"sclk_source": "election"},
        right_discriminator={"sclk_source": "region"},
    )


def _link_b() -> Link:
    return Link.inner(
        JoinSpec(SclkIndexedSourceFG, "sclk_nr"),
        JoinSpec(SclkIndexedSourceFG, "sclk_code"),
        left_discriminator={"sclk_source": "election"},
        right_discriminator={"sclk_source": "region"},
    )


def _build_engine(features: Features, links: set[Link] | None, enabled: set[type[FeatureGroup]]) -> Engine:
    with patch("mloda.core.core.engine.Engine.create_setup_execution_plan"):
        engine = Engine(
            features, {PyArrowTable}, links, plugin_collector=PluginCollector.enabled_feature_groups(enabled)
        )
        engine.setup_features_recursion(features)
    return engine


def _group_names(engine: Engine, feature_group: type[FeatureGroup], key: str, value: str) -> set[str]:
    return {
        str(feature.name)
        for feature in engine.feature_group_collection[feature_group]
        if feature.options.get(key) == value
    }


def test_same_class_link_injects_only_the_matching_side_key() -> None:
    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_pop", options={"sclk_source": "region"}),
        ]
    )
    engine = _build_engine(features, {_link_a()}, {SclkSourceFG})

    election = _group_names(engine, SclkSourceFG, "sclk_source", "election")
    region = _group_names(engine, SclkSourceFG, "sclk_source", "region")

    assert election == {"sclk_votes", "sclk_nr"}
    assert region == {"sclk_pop", "sclk_code"}


def test_same_class_feature_link_only_injects_both_sides_regardless_of_batch_order() -> None:
    for reversed_order in (False, True):
        linked = Feature("sclk_votes", options={"sclk_source": "election"}, link=_link_a())
        plain = Feature("sclk_pop", options={"sclk_source": "region"})
        ordered: list[Feature | str] = [plain, linked] if reversed_order else [linked, plain]
        engine = _build_engine(Features(ordered), None, {SclkSourceFG})

        election = _group_names(engine, SclkSourceFG, "sclk_source", "election")
        region = _group_names(engine, SclkSourceFG, "sclk_source", "region")

        assert election == {"sclk_votes", "sclk_nr"}
        assert region == {"sclk_pop", "sclk_code"}


def test_same_class_link_with_index_columns_injects_only_the_matching_side_key() -> None:
    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_pop", options={"sclk_source": "region"}),
        ]
    )
    engine = _build_engine(features, {_link_b()}, {SclkIndexedSourceFG})

    election = _group_names(engine, SclkIndexedSourceFG, "sclk_source", "election")
    region = _group_names(engine, SclkIndexedSourceFG, "sclk_source", "region")

    assert election == {"sclk_votes", "sclk_nr"}
    assert region == {"sclk_pop", "sclk_code"}


def test_same_class_feature_link_only_with_index_columns_injects_both_sides_regardless_of_batch_order() -> None:
    for reversed_order in (False, True):
        linked = Feature("sclk_votes", options={"sclk_source": "election"}, link=_link_b())
        plain = Feature("sclk_pop", options={"sclk_source": "region"})
        ordered: list[Feature | str] = [plain, linked] if reversed_order else [linked, plain]
        engine = _build_engine(Features(ordered), None, {SclkIndexedSourceFG})

        election = _group_names(engine, SclkIndexedSourceFG, "sclk_source", "election")
        region = _group_names(engine, SclkIndexedSourceFG, "sclk_source", "region")

        assert election == {"sclk_votes", "sclk_nr"}
        assert region == {"sclk_pop", "sclk_code"}


class SclkPairIndexedSourceFG(SclkSourceFG):
    """Declares one two-column index per side."""

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("sclk_nr", "sclk_year")), Index(("sclk_code", "sclk_term"))]


@pytest.mark.parametrize("source", [SclkSourceFG, SclkPairIndexedSourceFG], ids=["no_index_columns", "index_columns"])
def test_same_class_two_column_link_injects_each_sides_own_columns(source: type[FeatureGroup]) -> None:
    link = Link.inner(
        JoinSpec(source, ("sclk_nr", "sclk_year")),
        JoinSpec(source, ("sclk_code", "sclk_term")),
        left_discriminator={"sclk_source": "election"},
        right_discriminator={"sclk_source": "region"},
    )
    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_pop", options={"sclk_source": "region"}),
        ]
    )
    engine = _build_engine(features, {link}, {source})

    election = _group_names(engine, source, "sclk_source", "election")
    region = _group_names(engine, source, "sclk_source", "region")

    assert election == {"sclk_votes", "sclk_nr", "sclk_year"}
    assert region == {"sclk_pop", "sclk_code", "sclk_term"}


def test_same_class_link_without_discriminators_injects_both_keys_into_both_batches() -> None:
    link = Link.inner(JoinSpec(SclkSourceFG, "sclk_nr"), JoinSpec(SclkSourceFG, "sclk_code"))
    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_pop", options={"sclk_source": "region"}),
        ]
    )
    engine = _build_engine(features, {link}, {SclkSourceFG})

    election = _group_names(engine, SclkSourceFG, "sclk_source", "election")
    region = _group_names(engine, SclkSourceFG, "sclk_source", "region")

    assert election == {"sclk_votes", "sclk_nr", "sclk_code"}
    assert region == {"sclk_pop", "sclk_nr", "sclk_code"}


def test_different_class_link_with_discriminators_injects_by_class_only() -> None:
    link = Link.inner(
        JoinSpec(SclkSourceFG, "sclk_nr"),
        JoinSpec(SclkOtherFG, "sclk_other_key"),
        left_discriminator={"sclk_source": "election"},
        right_discriminator={"sclk_source": "region"},
    )
    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_other_val", options={"sclk_source": "region"}),
        ]
    )
    engine = _build_engine(features, {link}, {SclkSourceFG, SclkOtherFG})

    source_names = {str(feature.name) for feature in engine.feature_group_collection[SclkSourceFG]}
    other_names = {str(feature.name) for feature in engine.feature_group_collection[SclkOtherFG]}

    assert "sclk_nr" in source_names
    assert "sclk_other_key" in other_names


def test_region_side_feature_named_after_the_other_sides_key_still_gets_its_own_key() -> None:
    """sclk_pop is omitted on purpose: if present, its own processing would inject sclk_code anyway and mask the bug."""
    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}),
            Feature("sclk_nr", options={"sclk_source": "region"}),
        ]
    )
    engine = _build_engine(features, {_link_a()}, {SclkSourceFG})

    region = _group_names(engine, SclkSourceFG, "sclk_source", "region")

    assert "sclk_code" in region


class SclkWrapperFG(FeatureGroup):
    """Sole child carries .link one level below the top-level batch, inside input_features()."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("sclk_pop", options={"sclk_source": "region"}, link=_link_a())}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="setup_features_recursion's per-batch pre-pass only registers a sibling's own .link, missing "
    "one nested inside a co-sibling's input_features() subtree, so a sibling processed first permanently "
    "skips index injection.",
)
def test_same_class_feature_link_nested_in_co_siblings_input_features_is_not_seen_in_time() -> None:
    plain = Feature("sclk_votes", options={"sclk_source": "election"})
    wrapper = Feature(SclkWrapperFG.get_class_name())
    # order is load-bearing: reversing to [wrapper, plain] registers the link first and would XPASS (fails strict=True)
    engine = _build_engine(Features([plain, wrapper]), None, {SclkSourceFG, SclkWrapperFG})

    election = _group_names(engine, SclkSourceFG, "sclk_source", "election")
    region = _group_names(engine, SclkSourceFG, "sclk_source", "region")

    assert election == {"sclk_votes", "sclk_nr"}
    assert region == {"sclk_pop", "sclk_code"}


def test_scenario_a_plans_exactly_one_join_step() -> None:
    engine = Engine(
        Features([Feature(SclkJoinedFG.get_class_name())]),
        {PyArrowTable},
        {_link_a()},
        plugin_collector=PluginCollector.enabled_feature_groups({SclkSourceFG, SclkJoinedFG}),
    )

    join_steps = [step for step in engine.execution_planner if isinstance(step, JoinStep)]
    assert len(join_steps) == 1


def _unrelated_link() -> Link:
    """A same-class link on SclkOtherFG whose index names never match SclkIndexedSourceFG's own."""
    return Link.inner(JoinSpec(SclkOtherFG, "sclk_other_key"), JoinSpec(SclkOtherFG, "sclk_other_val"))


def test_feature_link_is_visible_to_its_own_resolution_links_gate() -> None:
    """A Feature's own .link must be visible to its OWN feature-group resolution's links gate
    (_filter_feature_group_by_links), not only to index injection: an unrelated top-level link must
    not eliminate SclkIndexedSourceFG as a candidate for the very feature carrying the matching link."""
    linked = Feature("sclk_votes", options={"sclk_source": "election"}, link=_link_b())
    plain = Feature("sclk_pop", options={"sclk_source": "region"})
    engine = _build_engine(Features([linked, plain]), {_unrelated_link()}, {SclkIndexedSourceFG})

    election = _group_names(engine, SclkIndexedSourceFG, "sclk_source", "election")
    region = _group_names(engine, SclkIndexedSourceFG, "sclk_source", "region")

    assert election == {"sclk_votes", "sclk_nr"}
    assert region == {"sclk_pop", "sclk_code"}


def test_feature_link_double_join_pair_raises_like_top_level_links() -> None:
    """A double-join pair via Feature.link must raise like top-level links=; without the fix it silently passes."""
    link1 = Link.inner(JoinSpec(SclkSourceFG, "sclk_nr"), JoinSpec(SclkOtherFG, "sclk_other_key"))
    link2 = Link.inner(JoinSpec(SclkOtherFG, "sclk_other_key"), JoinSpec(SclkSourceFG, "sclk_nr"))

    # Sanity: the equivalent top-level links= case already raises via LinkValidator.
    with pytest.raises(ValueError, match="at least two different defined joins"):
        LinkValidator.validate_links({link1, link2})

    features = Features(
        [
            Feature("sclk_votes", options={"sclk_source": "election"}, link=link1),
            Feature("sclk_other_val", link=link2),
        ]
    )

    with pytest.raises(ValueError, match="at least two different defined joins"):
        Engine(
            features,
            {PyArrowTable},
            None,
            plugin_collector=PluginCollector.enabled_feature_groups({SclkSourceFG, SclkOtherFG}),
        )


def test_valid_feature_link_still_registers_in_engine_links() -> None:
    """A valid Feature-attached link must still register in engine.links."""
    link = _link_a()
    linked = Feature("sclk_votes", options={"sclk_source": "election"}, link=link)
    plain = Feature("sclk_pop", options={"sclk_source": "region"})
    engine = _build_engine(Features([linked, plain]), None, {SclkSourceFG})

    assert engine.links is not None
    assert link in engine.links


class TwinRootA(DataCreatorFeatureGroup):
    """Root on the left side of a link joining on twin_rid."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_a", "twin_rid"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {name: [1, 2, 3] for name in features.get_all_names()}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class TwinRootB(TwinRootA):
    """Root on the right side of the same link."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_b", "twin_rid"}


def _twin_reader(name: str, inputs: list[str]) -> type[FeatureGroup]:
    class _Reader(FeatureGroup):
        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return [Feature(input_name) for input_name in inputs]  # type: ignore[return-value]

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return data

        @classmethod
        def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
            return {PyArrowTable}

    _Reader.__name__ = name
    _Reader.__qualname__ = name
    return _Reader


TwinY = _twin_reader("TwinY", ["twin_a"])
TwinZ = _twin_reader("TwinZ", ["twin_a", "twin_b"])
TwinCForward = _twin_reader("TwinCForward", ["TwinY", "TwinZ"])
TwinCReversed = _twin_reader("TwinCReversed", ["TwinZ", "TwinY"])


def _all_link_parents(engine: Engine) -> set[Any]:
    return {parent for parents in engine.feature_link_parents.values() for parent in parents}


@pytest.mark.parametrize("consumer", [TwinCForward, TwinCReversed])
def test_a_join_sides_index_twin_is_never_a_graph_parent_whatever_the_sibling_order(
    consumer: type[FeatureGroup],
) -> None:
    link = Link.inner(JoinSpec(TwinRootA, "twin_rid"), JoinSpec(TwinRootB, "twin_rid"))
    enabled: set[type[FeatureGroup]] = {TwinRootA, TwinRootB, TwinY, TwinZ, consumer}
    engine = _build_engine(Features([Feature(consumer.get_class_name())]), {link}, enabled)

    twins = {
        feature.uuid
        for group in (TwinRootA, TwinRootB)
        for feature in engine.feature_group_collection[group]
        if str(feature.name) == "twin_rid"
    }

    assert len(twins) == 2
    assert not twins & _all_link_parents(engine)


class SclkElectionReaderFG(FeatureGroup):
    """Reads only the election side of the same-class link."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("sclk_votes", options={"sclk_source": "election"})}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class SclkSecondElectionReaderFG(SclkElectionReaderFG):
    """A second reader of the same election side."""


@pytest.mark.parametrize("reversed_order", [False, True])
def test_a_self_joins_index_twin_is_never_a_graph_parent_of_two_readers_of_one_side(reversed_order: bool) -> None:
    readers: list[type[FeatureGroup]] = [SclkElectionReaderFG, SclkSecondElectionReaderFG]
    if reversed_order:
        readers.reverse()
    features = Features([Feature(reader.get_class_name()) for reader in readers])
    enabled: set[type[FeatureGroup]] = {SclkSourceFG, SclkElectionReaderFG, SclkSecondElectionReaderFG}
    engine = _build_engine(features, {_link_a()}, enabled)

    twins = {
        feature.uuid for feature in engine.feature_group_collection[SclkSourceFG] if str(feature.name) == "sclk_nr"
    }

    assert len(twins) == 1
    assert not twins & _all_link_parents(engine)

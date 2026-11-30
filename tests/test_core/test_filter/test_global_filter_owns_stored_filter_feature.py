"""GlobalFilter must own the filter Feature it stores, not the queue object the planner rewrites."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest

from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.components.plan_freeze import FrozenPlanError
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.filter.single_filter import SingleFilter
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import FeatureName, FilterType, GlobalFilter, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework


# The gfo_ prefix keeps these names unique repo-wide.
GFO_HOST = "gfo_owned_host"
GFO_FILTER_ONLY = "gfo_owned_filter_only"


class GfoOwnedRoot(DataCreatorFeatureGroup):
    """Root serving the requested host column plus a column only a filter ever reaches."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {GFO_HOST, GFO_FILTER_ONLY}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {GFO_HOST: [1], GFO_FILTER_ONLY: [1]}


_ENABLED = PluginCollector.enabled_feature_groups({GfoOwnedRoot})
_COLLECTION_KEY = (GfoOwnedRoot, FeatureName(GFO_HOST))


def _prepared() -> tuple[set[Feature], GlobalFilter]:
    """Plan one request whose only filter targets a column that is never requested."""
    global_filter = GlobalFilter()
    global_filter.add_filter(GFO_FILTER_ONLY, FilterType.EQUAL, {"value": 1})

    session = mloda.prepare(
        [GFO_HOST],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=_ENABLED,
        global_filter=global_filter,
    )

    engine = session.engine
    assert engine is not None, "prepare must build an engine"
    assert session.global_filter is not None
    assert engine.global_filter is session.global_filter, "the session must plan against its own GlobalFilter"
    return engine.feature_group_collection[GfoOwnedRoot], session.global_filter


def _stored_filter(global_filter: GlobalFilter) -> SingleFilter:
    stored = global_filter.collection[_COLLECTION_KEY]
    assert len(stored) == 1, f"exactly one filter must attach to the host: {stored!r}"
    return next(iter(stored))


def _probe_key(global_filter: GlobalFilter) -> tuple[type[FeatureGroup], FeatureName, UUID]:
    """The probe key for the host feature: its uuid only exists after planning."""
    keys = [key for key in global_filter.probes if key[0] is GfoOwnedRoot and key[1] == GFO_HOST]
    assert len(keys) == 1, f"exactly one probe must be recorded for the host: {list(global_filter.probes)!r}"
    return keys[0]


def test_the_stored_filter_feature_is_not_the_queue_feature() -> None:
    queue, global_filter = _prepared()
    stored_feature = _stored_filter(global_filter).filter_feature

    assert not any(feature is stored_feature for feature in queue), (
        "the stored filter feature must not be the queue Feature the planner rewrites"
    )
    assert any(feature == stored_feature for feature in queue), (
        "the stored filter feature must stay value-equal to its queue twin"
    )


def test_a_framework_rewrite_of_the_queue_twin_does_not_strand_the_stored_filter() -> None:
    """The stored filter stays findable after the rewrite, without any rehash step."""
    queue, global_filter = _prepared()
    stored = _stored_filter(global_filter)

    twins = [feature for feature in queue if feature == stored.filter_feature]
    assert len(twins) == 1, f"exactly one queue Feature must equal the stored filter feature: {twins!r}"
    # What ResolveComputeFrameworks.links does to a queue Feature; the planned twin is frozen, so it must refuse.
    twin = twins[0]
    stored_hash = hash(stored.filter_feature)
    twin_hash = hash(twin)
    with pytest.raises(FrozenPlanError):
        twin.compute_frameworks = {PyArrowTable}
    assert hash(twin) == twin_hash
    assert twin is not stored.filter_feature
    assert hash(stored.filter_feature) == stored_hash

    assert stored in global_filter.collection[_COLLECTION_KEY], (
        "the rewrite must not lose the stored filter from its own collection set"
    )
    assert stored in global_filter.probes[_probe_key(global_filter)], (
        "the rewrite must not lose the stored filter from its own probes set"
    )


def test_the_filter_still_attaches_to_the_host_feature() -> None:
    """Guard: without a matched filter the other tests would pass vacuously."""
    _, global_filter = _prepared()

    collected = {single_filter.name for single_filter in global_filter.collection[_COLLECTION_KEY]}
    probed = {single_filter.name for single_filter in global_filter.probes[_probe_key(global_filter)]}

    assert collected == {GFO_FILTER_ONLY}, f"the collection must name the resolved filter feature: {collected!r}"
    assert probed == {GFO_FILTER_ONLY}, f"the probes must name the resolved filter feature: {probed!r}"


class _GfoTaggedFilter(GlobalFilter):
    """A GlobalFilter subclass carrying an instance attribute of its own."""

    def __init__(self, tag: str) -> None:
        super().__init__()
        self.tag = tag


def test_copy_for_plan_keeps_the_subclass_and_its_instance_attributes() -> None:
    source = _GfoTaggedFilter("kept")
    source.add_filter(GFO_FILTER_ONLY, FilterType.EQUAL, {"value": 1})

    copy = source.copy_for_plan()

    assert copy is not source
    assert type(copy) is _GfoTaggedFilter
    assert copy.tag == "kept"


def test_copy_for_plan_returns_empty_match_state_even_when_the_source_carries_some() -> None:
    """Match state from direct Engine use must never reach the plan."""
    session = mloda.prepare(
        [GFO_HOST],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=_ENABLED,
        global_filter=_filtered(),
    )
    carrying = session.global_filter
    assert carrying is not None
    assert carrying.collection and carrying.probes and carrying.matched_filter_uuids, "the source must carry state"

    # A writable stand-in for a caller's object that direct Engine use wrote into.
    source = GlobalFilter()
    source.add_filter(GFO_FILTER_ONLY, FilterType.EQUAL, {"value": 1})
    for collection_key, collected in carrying.collection.items():
        source.collection[collection_key] = set(collected)
    for probe_key, probed in carrying.probes.items():
        source.probes[probe_key] = set(probed)
    source.matched_filter_uuids.update(carrying.matched_filter_uuids)
    assert source.collection and source.probes and source.matched_filter_uuids

    copy = source.copy_for_plan()

    assert not copy.collection
    assert not copy.probes
    assert not copy.dropped_filters
    assert not copy.matched_filter_uuids


def test_copy_for_plan_keeps_declared_uuids_and_gives_each_filter_its_own_feature() -> None:
    source = GlobalFilter()
    source.add_filter(GFO_FILTER_ONLY, FilterType.EQUAL, {"value": 1})
    source.add_filter(GFO_HOST, FilterType.EQUAL, {"value": 2})

    copy = source.copy_for_plan()

    assert {single.uuid for single in copy.filters} == {single.uuid for single in source.filters}
    by_uuid = {single.uuid: single for single in source.filters}
    for single in copy.filters:
        original = by_uuid[single.uuid]
        assert single is not original
        assert single.filter_feature is not original.filter_feature
        assert single.filter_feature == original.filter_feature


def _filtered() -> GlobalFilter:
    global_filter = GlobalFilter()
    global_filter.add_filter(GFO_FILTER_ONLY, FilterType.EQUAL, {"value": 1})
    return global_filter

"""Regression tests for keeping global filters scoped to features that actually matched them (#3755)."""

from __future__ import annotations

from itertools import permutations
import logging
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import (
    DataType,
    Feature,
    FeatureName,
    FilterType,
    GlobalFilter,
    Options,
    PluginCollector,
    mloda,
)
from mloda.core.filter.single_filter import SingleFilter
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame


EP_LOGGER_NAME = "mloda.core.prepare.execution_plan"


def _make_orders_group(
    recorded_steps: list[tuple[tuple[str, ...], tuple[str, ...]]],
    *,
    apply_filters: bool = False,
) -> type[FeatureGroup]:
    class Orders(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"sales", "region", "flag"}

        @classmethod
        def match_feature_group_criteria(
            cls,
            feature_name: Any,
            options: Any,
            data_access_collection: Any = None,
        ) -> bool:
            if str(feature_name) == "flag" and options.get("k") != 1:
                return False
            return bool(super().match_feature_group_criteria(feature_name, options, data_access_collection))

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            names = tuple(sorted(features.get_all_names()))
            filters = tuple(sorted(f.name for f in features.filters or ()))
            recorded_steps.append((names, filters))
            rows: dict[str, list[Any]] = {"sales": [1, 2, 3], "region": ["N", "S", "S"], "flag": [1, 1, 0]}
            if apply_filters and features.filters:
                keep = [i for i, v in enumerate(rows["flag"]) if v == 1]
                return {col: [vals[i] for i in keep] for col, vals in rows.items()}
            return rows

    return Orders


@pytest.mark.parametrize("order", list(permutations(["region", "region_k"])))
def test_same_named_feature_does_not_inherit_filter_from_other_options(
    order: tuple[str, ...], caplog: pytest.LogCaptureFixture
) -> None:
    """Plain ``region`` must receive no filter when only ``region`` with ``k=1`` matched ``flag``."""
    recorded_steps: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    orders = _make_orders_group(recorded_steps)
    global_filter = GlobalFilter()
    global_filter.add_filter("flag", FilterType.EQUAL, {"value": 1})

    features: list[Feature | str] = [
        Feature("region", options=Options(group={"k": 1})) if name == "region_k" else name for name in order
    ]
    with caplog.at_level(logging.WARNING, logger=EP_LOGGER_NAME):
        mloda.run_all(
            features,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({orders}),
            global_filter=global_filter,
        )

    assert sorted(recorded_steps) == [
        (("flag", "region"), ("flag",)),
        (("region",), ()),
    ]
    warnings = [r.getMessage() for r in caplog.records if r.name == EP_LOGGER_NAME and r.levelno == logging.WARNING]
    assert warnings == []

    caplog.clear()
    del orders, global_filter, recorded_steps


def test_merge_same_framework_groups_uses_probe_matches() -> None:
    """Merge signatures must follow probed matches rather than merging on a same-named feature's collection entry."""

    class MergeProbeFG(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"region", "other", "matched_other", "flag"}

    def chosen(feature: Feature) -> Feature:
        feature.compute_frameworks = {PandasDataFrame}
        return feature

    region_filtered = chosen(Feature("region", options=Options(group={"k": 1}), data_type=DataType.INT32))
    region_plain = chosen(Feature("region", data_type=DataType.INT32))
    other_plain = chosen(Feature("other", data_type=DataType.INT64))
    other_filtered = chosen(Feature("matched_other", data_type=DataType.STRING))

    single_filter = SingleFilter(Feature("flag"), FilterType.EQUAL, {"value": 1})
    global_filter = GlobalFilter()
    global_filter.filters.add(single_filter)
    global_filter.add_filter_to_collection(MergeProbeFG, FeatureName("region"), single_filter)
    global_filter.add_filter_to_collection(MergeProbeFG, FeatureName("matched_other"), single_filter)
    global_filter.record_probe(MergeProbeFG, FeatureName("region"), region_filtered.uuid, {single_filter})
    global_filter.record_probe(MergeProbeFG, FeatureName("region"), region_plain.uuid, set())
    global_filter.record_probe(MergeProbeFG, FeatureName("other"), other_plain.uuid, set())
    global_filter.record_probe(MergeProbeFG, FeatureName("matched_other"), other_filtered.uuid, {single_filter})

    groups = ExecutionPlan.group_features_by_compute_framework_and_options({region_plain, other_plain, other_filtered})
    merged = ExecutionPlan._merge_same_framework_groups(MergeProbeFG, groups, global_filter)

    assert sorted(sorted(str(f.name) for f in group) for group in merged.values()) == [
        ["matched_other"],
        ["other", "region"],
    ]

    del MergeProbeFG, global_filter, groups, merged


def test_unprobed_feature_falls_back_to_collection_filters() -> None:
    """An unprobed feature keeps falling back to collection filters (e.g. merged injected twins)."""

    class UnprobedFG(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"region", "flag"}

    probed_filtered = Feature("region", options=Options(group={"k": 1}))
    unprobed_plain = Feature("region")
    single_filter = SingleFilter(Feature("flag"), FilterType.EQUAL, {"value": 1})
    global_filter = GlobalFilter()
    global_filter.filters.add(single_filter)
    global_filter.add_filter_to_collection(UnprobedFG, FeatureName("region"), single_filter)
    global_filter.record_probe(UnprobedFG, FeatureName("region"), probed_filtered.uuid, {single_filter})

    plan = ExecutionPlan(global_filter=global_filter)
    feature_set = FeatureSet({unprobed_plain})
    plan.add_single_filters_to_feature_set(UnprobedFG, feature_set)

    assert feature_set.filters == {single_filter}

    del UnprobedFG, global_filter, plan, feature_set

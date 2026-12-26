"""A global filter must still attach to a config-created chained feature.

The filter column matches no PREFIX_PATTERN, so its match runs the option path, where an absent required
in_features key is a non-match until unify_options supplies it.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.provider import ComputeFramework, DefaultOptionKeys, FeatureSet, DataCreatorFeatureGroup
from mloda.user import Feature, FilterType, GlobalFilter, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pandas import (
    PandasAggregation as PandasAggregation,
)

# The cfa_ prefix keeps these names unique repo-wide.
CFA_SOURCE = "cfa_sales"
CFA_FILTER_COLUMN = "cfa_region"
CFA_HOST = "cfa_sum_sales"


class CfaRoot(DataCreatorFeatureGroup):
    """Root serving the aggregation source column and the column only the filter ever names."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {CFA_SOURCE, CFA_FILTER_COLUMN}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({CFA_SOURCE: [1, 2, 3], CFA_FILTER_COLUMN: [1, 2, 3]})


_CFA_ENABLED = PluginCollector.enabled_feature_groups({CfaRoot, AggregatedFeatureGroup})


def _planned(filter_feature: Feature | str) -> GlobalFilter:
    """Plan one options-only aggregation, no source encoded in its name, under one filter."""
    global_filter = GlobalFilter()
    global_filter.add_filter(filter_feature, FilterType.MIN, {"value": 2})

    session = mloda.prepare(
        [
            Feature(
                CFA_HOST,
                Options(
                    context={
                        AggregatedFeatureGroup.AGGREGATION_TYPE: "sum",
                        DefaultOptionKeys.in_features.value: CFA_SOURCE,
                    }
                ),
            )
        ],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_CFA_ENABLED,
        global_filter=global_filter,
    )
    assert session.global_filter is not None
    return session.global_filter


def test_the_filter_attaches_to_the_config_created_feature() -> None:
    """Without the host's in_features key the filter feature cannot match the aggregation group at all."""
    global_filter = _planned(Feature(CFA_FILTER_COLUMN, feature_group=AggregatedFeatureGroup))

    attached = {
        str(name): sorted(single.name for single in stored)
        for (group, name), stored in global_filter.collection.items()
        if group is AggregatedFeatureGroup
    }
    assert attached == {CFA_HOST: [CFA_FILTER_COLUMN]}, f"the filter must reach the aggregation step: {attached!r}"


def test_the_plain_filter_on_the_root_and_the_aggregation_is_refused() -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        _planned(CFA_FILTER_COLUMN)

    message = str(raised.value)
    root_line = f'Feature("{CFA_FILTER_COLUMN}", feature_group={CfaRoot.__name__})'
    host_line = f'Feature("{CFA_FILTER_COLUMN}", feature_group={AggregatedFeatureGroup.__name__})'
    assert root_line in message
    assert host_line in message
    assert message.index(root_line) < message.index(host_line)
    assert raised.value.feature_group == f"{AggregatedFeatureGroup.__name__}, {CfaRoot.__name__}"
    assert raised.value.reason == "filter"

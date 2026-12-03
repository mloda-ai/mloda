"""Prints the plan-lock text a fresh interpreter produces, for the hash-seed stability test.
Also prints the explain order with framework names and reasons."""

import dataclasses
import json
from typing import Any, NamedTuple

import pandas as pd
import pyarrow as pa

from mloda.core.api.plan_lock import _lock_text
from mloda.provider import ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup
from mloda.steward import Extender, ExtenderHook, plan_content_hash, plan_structure_hash
from mloda.user import Feature, FeatureName, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable


class LockProbeLeftPandas(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"lock_probe_jid", "lock_probe_left_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"lock_probe_jid": [1, 2, 3], "lock_probe_left_val": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("lock_probe_jid",))]


class LockProbeRightArrow(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"lock_probe_jid", "lock_probe_right_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"lock_probe_jid": [1, 2, 3], "lock_probe_right_val": [1.5, 2.5, 3.5]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("lock_probe_jid",))]


class LockProbeConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("lock_probe_left_val"), Feature("lock_probe_right_val")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["LockProbeConsumer"] = data["lock_probe_left_val"] * data["lock_probe_right_val"]
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class LockProbeAnyFramework(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"lock_probe_any_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"lock_probe_any_value": [1, 2, 3]})


_WORDS = frozenset({"alpha", "beta", "gamma", "delta", "epsilon", "zeta"})


@dataclasses.dataclass(frozen=True)
class LockProbeHolder:
    words: frozenset[str]


class LockProbeNamed(NamedTuple):
    words: frozenset[str]


def _features(tag: str) -> list[Feature | str]:
    return [
        Feature(
            "LockProbeConsumer",
            options=Options(
                group={
                    "probe_set": {"alpha", "beta", "gamma", "delta", "epsilon"},
                    "probe_dict": {"x": {"q", "r", "s"}, "y": 2, "z": 3},
                },
                context={
                    "probe_ctx_set": {"alpha", "beta", "gamma", "delta", "epsilon"},
                    "probe_ctx_frame": pd.DataFrame({"a": range(100), "b": [str(i) for i in range(100)]}),
                    "probe_ctx_feature": Feature("lock_probe_ctx_inner"),
                    "probe_ctx_opaque": LockProbeHolder(_WORDS),
                    "probe_ctx_named": LockProbeNamed(_WORDS),
                    "probe_ctx_tag": tag,
                },
            ),
        ),
        Feature("lock_probe_any_value", compute_framework="PandasDataFrame"),
        Feature("lock_probe_any_value", compute_framework="PyArrowTable"),
        Feature("lock_probe_any_value", compute_framework="PandasDataFrame", options={"lock_probe_twin": "b"}),
    ]


def collect() -> dict[str, str]:
    link = Link.inner(JoinSpec(LockProbeLeftPandas, "lock_probe_jid"), JoinSpec(LockProbeRightArrow, "lock_probe_jid"))
    plugins = PluginCollector.enabled_feature_groups(
        {LockProbeLeftPandas, LockProbeRightArrow, LockProbeConsumer, LockProbeAnyFramework}
    )
    features = _features("one")
    plan = mloda.explain(
        features,
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links={link},
        plugin_collector=plugins,
    )
    changed = mloda.explain(
        _features("two"),
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links={link},
        plugin_collector=plugins,
    )
    order = [
        [step.step_kind, step.feature_group_name, step.compute_framework_name, step.compute_framework_reason]
        for step in plan
    ]

    twin_keys = [
        [
            step.feature_group_name,
            step.compute_framework_name,
            sorted(step.feature_names),
            step.twin_key,
        ]
        for step in plan
        if step.step_kind == "compute"
    ]

    class NoOp(Extender):
        def wraps(self) -> set[ExtenderHook]:
            return set()

        def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

    session = mloda.prepare(
        features,
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links={link},
        plugin_collector=plugins,
        function_extender={NoOp()},
    )
    return {
        "lock": _lock_text(plan),
        "order": json.dumps(order),
        "twin_keys": json.dumps(twin_keys),
        "structure_hash": str(session.plan_context.structure_hash),
        "expected_structure_hash": plan_structure_hash(session.resolved_plan()),
        "plan_content_hash": plan_content_hash(plan),
        "changed_context_hash": plan_content_hash(changed),
        "content_hash": str(session.plan_context.content_hash),
        "expected_content_hash": plan_content_hash(session.resolved_plan()),
    }


if __name__ == "__main__":
    print(json.dumps(collect()))

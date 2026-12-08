"""Tests for the public resolved-execution-plan API (issue #647).

Contract under test:
  * ``mloda.core.api.plan_info.PlanStep`` is a frozen dataclass describing one step of the
    resolved execution plan: ``step_kind``, ``feature_names``, ``feature_group``,
    ``compute_framework``, ``source_feature_group``, ``source_compute_framework``, ``join_type``
    plus the convenience properties ``feature_group_name``, ``compute_framework_name``,
    ``source_feature_group_name`` and ``source_compute_framework_name``.
  * ``step_kind`` is typed ``Literal["compute", "join", "transform"]``.
  * Join steps are not blank records: ``feature_group``/``source_feature_group`` are the link's
    declared left/right feature groups, ``compute_framework`` is the merge destination framework
    and ``source_compute_framework`` the framework merged in, ``join_type`` the link's join type.
  * ``PlanStep`` also carries ``requested_feature_names`` and ``injected_feature_names``, both
    defaulting to ``()``. On compute steps they partition ``feature_names`` into the names the user
    asked for (``initial_requested_data`` is True) and the names the engine injected (chained
    sources, link index features). Join and transform steps keep both empty.
  * ``PlanStep.input_feature_names`` is the prepare-time twin of ``HookContext.input_features``: on a
    compute step the sorted, deduplicated names its feature group declares as input, read from the
    step's ``FeatureSet.declared_input_feature_names``. A root group (no declared inputs) and every
    join and transform step report ``()``. The step's own feature names are not subtracted.
  * Join steps also expose the resolved orientation: ``join_destination_side`` ("left"/"right") and
    ``join_token`` are dataclass fields; ``join_inverted`` is a derived read-only property
    (``join_destination_side == "right"``, or None without a side). Both default to None on
    compute/transform steps and wherever ``build_plan_steps`` gets no ``resolved_join_plan``.
    ``join_token`` is minted fresh per planning run, so it stays out of equality.
  * Join steps also expose ``declared_left_frameworks``/``declared_right_frameworks``: sorted class
    tuples of each declared side's candidate compute frameworks, plus
    ``declared_left_framework_names``/``declared_right_framework_names`` string mirrors. Both class
    tuples default to ``()`` without a resolved join plan. ``build_plan_steps`` takes an explicit
    ``resolved_join_plan`` argument; a bare ``ExecutionPlan`` or list carries none.
  * ``build_plan_steps`` raises ``ValueError`` on a step it does not know, instead of dropping it.
  * Compute steps carry ``feature_set_options`` (a deep-copied, group-only snapshot of the step's
    ``FeatureSet.options``) and ``step_uuid``; both stay out of equality.
  * ``PlanStep`` has no ``reader_data_access``; the matched pair never leaves the plan.
  * ``PlanStep.data_access_identity`` is a read-only ``str | None`` property, computed at plan build from
    the step's reader match (a private ``compare=False`` field): the credential-free projection of the
    access, ``None`` when there is none.
  * ``mlodaAPI.resolved_plan()`` returns ``list[PlanStep]`` on a prepared session, both before
    and after ``run()``, in dependency order (independent steps sorted by content), and matches the plan that actually executed.
  * ``mlodaAPI.explain(features, ...)`` mirrors the ``prepare`` parameter shape with keyword-only
    parameters after ``features``, prepares without executing and returns the same records as
    ``prepare(...).resolved_plan()``.
  * ``PlanStep.specialized_from`` lists the parent feature groups a compute step's winner replaced, else ``()``.
  * ``PlanStep`` is exported from both ``mloda.user`` and ``mloda.steward``.

A caller must reach all of this without importing anything from the internal execution-step
package; ``TestCallerNeedsNoInternalImport`` locks that in for this module itself.

Root feature names in this module carry a ``plan_info_`` prefix on purpose: a ``DataCreatorFeatureGroup``
claim is registry-wide, so generic names like ``sales`` would leak into every other test.
"""

import ast
import copy
import dataclasses
import importlib
import itertools
import json
import sqlite3
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Literal, cast, get_args, get_origin
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

# Aliased: a bare ``import mloda.user`` would bind the name ``mloda`` to the package and collide
# with the ``mloda`` mlodaAPI alias imported below.
import mloda.steward as mloda_steward
import mloda.user as mloda_user
from mloda.core.api.plan_info import _dependency_order, _twin_digest, _twin_key_text, build_plan_steps
from mloda.core.abstract_plugins.components.options import RESERVED_READER_OPTION_KEY
from mloda.core.abstract_plugins.implementation_pin_error import ImplementationPinError
from mloda.core.api.plan_lock import _lock_text
from mloda.core.prepare.resolved_join import ResolvedJoinPlan
from mloda.provider import (
    BaseFeatureGroupVersion,
    Cause,
    ClaimRoute,
    ComputeFramework,
    Divergence,
    DivergenceKind,
    FeatureGroup,
    FeatureSet,
    DataCreatorFeatureGroup,
    Implementation,
    NamePolicy,
    OperationFeatureGroup,
    PropertySpec,
    SourceMatch,
)
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_worker_implementation import ToyWorkerFG
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_worker_implementation_impl import (
    ToyWorkerPythonDict,
)
from tests.mixins.neutral_csv_source import neutral_csv_group
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
    ToyBoundedNeutralDictFG,
    ToySourceBase,
    toy_dac,
)
from mloda.steward import (
    Extender,
    ExtenderHook,
    HookContext,
    PlanLockMismatchError,
    check_plan_lock,
    plan_content_hash,
    plan_structure_hash,
    write_plan_lock,
)
from tests.helpers.column_twin_groups import TwinReplace, TwinSource
from tests.helpers.probe_runner import run_probes
from tests.test_core.test_tooling.runner_recorder import record_runners
from mloda.user import (
    FeatureResolutionError,
    Credential,
    DataAccessCollection,
    Feature,
    FeatureName,
    Index,
    JoinSpec,
    Link,
    Options,
    PlanStep,
    PluginCollector,
    mloda,
    mlodaAPI,
)
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pandas import PandasAggregation
from mloda.core.abstract_plugins.components.credential import RegisteredCredential
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_framework import SqliteFramework
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
from mloda_plugins.feature_group.input_data.file_formats.parquet_fg import ParquetFG

# ---------------------------------------------------------------------------
# Test feature groups
# ---------------------------------------------------------------------------


class _TruthyNanFramework(PyArrowTable):
    """A plugin whose nan_is_null returns a truthy non-bool."""

    @classmethod
    def nan_is_null(cls) -> bool:
        return 1  # type: ignore[return-value]


class PlanInfoPandasSource(DataCreatorFeatureGroup):
    """Pandas root source feeding the chained aggregation request."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_sales", "plan_info_price"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"plan_info_sales": [100, 200, 300], "plan_info_price": [1.0, 2.0, 3.0]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class PlanInfoArrowSource(DataCreatorFeatureGroup):
    """PyArrow root source: forces a transform step into the pandas aggregation group."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_arrow_sales"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"plan_info_arrow_sales": [100, 200, 300]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class PlanInfoNeverExecutes(DataCreatorFeatureGroup):
    """Plans fine, but blows up if anything actually executes it.

    ``explain()`` must never reach ``calculate_feature``, so a successful explain call over this
    feature group proves that explain does not execute the plan.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_never_executed"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        raise RuntimeError("explain() must not execute the plan: calculate_feature was called")

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class PlanInfoLeftSource(DataCreatorFeatureGroup):
    """Left side of the single-framework join scenario."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_jid", "plan_info_left_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"plan_info_jid": [1, 2, 3], "plan_info_left_val": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("plan_info_jid",))]


class PlanInfoRightSource(DataCreatorFeatureGroup):
    """Right side of the single-framework join scenario."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_jid", "plan_info_right_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"plan_info_jid": [1, 2, 3], "plan_info_right_val": [1.5, 2.5, 3.5]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("plan_info_jid",))]


class PlanInfoJoinConsumer(FeatureGroup):
    """Consumes features from both join sides, which forces a join step into the plan."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_info_left_val"), Feature("plan_info_right_val")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["PlanInfoJoinConsumer"] = data["plan_info_left_val"] * data["plan_info_right_val"]
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class PlanInfoCrossLeftPandas(DataCreatorFeatureGroup):
    """Left side of the cross-framework join scenario: pandas."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_xjid", "plan_info_xleft_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"plan_info_xjid": [1, 2, 3], "plan_info_xleft_val": [10, 20, 30]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("plan_info_xjid",))]


class PlanInfoCrossRightArrow(DataCreatorFeatureGroup):
    """Right side of the cross-framework join scenario: pyarrow.

    Distinct framework from the left side, so a left/right swap in the plan records is
    detectable instead of being hidden behind two identical frameworks.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_xjid", "plan_info_xright_val"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"plan_info_xjid": [1, 2, 3], "plan_info_xright_val": [1.5, 2.5, 3.5]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index(("plan_info_xjid",))]


class PlanInfoCrossConsumer(FeatureGroup):
    """Consumes one feature per side of the cross-framework join."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_info_xleft_val"), Feature("plan_info_xright_val")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["PlanInfoCrossConsumer"] = data["plan_info_xleft_val"] * data["plan_info_xright_val"]
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class PlanInfoInvertedConsumer(FeatureGroup):
    """Consumes the same two join sides on PyArrow, which puts the merge destination on the declared right side."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_info_xleft_val"), Feature("plan_info_xright_val")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        product = pc.multiply(data["plan_info_xleft_val"], data["plan_info_xright_val"])
        return data.append_column("PlanInfoInvertedConsumer", product)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class PlanInfoNestedOptionsSource(DataCreatorFeatureGroup):
    """Root source whose values depend on a nested dict inside a group option."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_nested_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        assert features.options is not None
        nested = features.options.get("plan_info_nested")
        values = {"A": [1, 2, 3], "mutated": [999, 999, 999]}
        return pd.DataFrame({"plan_info_nested_value": values[nested["table"]]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class PlanInfoParentSource(DataCreatorFeatureGroup):
    """Parent root source; its subclass PlanInfoChildSource replaces it during resolution."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_specialized_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"plan_info_specialized_value": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class PlanInfoChildSource(PlanInfoParentSource):
    """Subclass matching the same feature name as its parent."""


class PlanInfoScopedSpecializedConsumer(FeatureGroup):
    """Consumes the specialized feature scoped to the child, so the parent is gated out."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_info_specialized_value", feature_group=PlanInfoChildSource)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = data["plan_info_specialized_value"]
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


class PlanInfoPlainSpecializedConsumer(PlanInfoScopedSpecializedConsumer):
    """Consumes the same feature unscoped, so the child replaces the parent."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_info_specialized_value")}


class PlanInfoAnyFrameworkSource(DataCreatorFeatureGroup):
    """Root source without a compute_framework_rule, so the framework choice is the planner's."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"plan_info_any_framework_value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"plan_info_any_framework_value": [1, 2, 3]}


class PlanInfoUnknownStep:
    """Not a FeatureGroupStep/TransformFrameworkStep/JoinStep: build_plan_steps must reject it."""


class PlanInfoCalculateHookRecorder(Extender):
    """Records the HookContext of every calculate hook, keyed by feature group class and feature names."""

    def __init__(self) -> None:
        self.captured: list[HookContext] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        context = HookContext.current()
        assert context is not None
        self.captured.append(context)
        return result

    def input_features_by_step(self) -> dict[tuple[str | None, tuple[str, ...]], frozenset[str]]:
        return {
            (context.feature_group_class, context.feature_names): context.input_features or frozenset()
            for context in self.captured
        }

    def step_uuid_by_step(self) -> dict[tuple[str | None, tuple[str, ...]], UUID | None]:
        return {(context.feature_group_class, context.feature_names): context.step_uuid for context in self.captured}

    def input_feature_edges_by_step(self) -> dict[tuple[str | None, tuple[str, ...]], dict[str, tuple[str, ...]]]:
        return {
            (context.feature_group_class, context.feature_names): dict(context.input_feature_edges or {})
            for context in self.captured
        }


class PlanInfoOptionsRecorder(Extender):
    """Records str(options) and the pointer value type each calculate hook sees."""

    def __init__(self, pointer_key: str) -> None:
        self.pointer_key = pointer_key
        self.options_text: list[str] = []
        self.pointer_types: list[type] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        options = Extender.feature_options(args)
        assert options is not None
        self.options_text.append(str(options))
        self.pointer_types.append(type(options.get(self.pointer_key)))
        return func(*args, **kwargs)


class PlanInfoPointerConsumer(FeatureGroup):
    """Consumes the SqliteFG column, so the pointer option forwards to this step."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_info_pointer_col")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {**data, cls.get_class_name(): data["plan_info_pointer_col"]}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name()}


_AGGREGATION_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoPandasSource, AggregatedFeatureGroup})
_TRANSFORM_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoArrowSource, AggregatedFeatureGroup})
_NEVER_EXECUTES_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoNeverExecutes})
_JOIN_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoLeftSource, PlanInfoRightSource, PlanInfoJoinConsumer})
_CROSS_JOIN_PLUGINS = PluginCollector.enabled_feature_groups(
    {PlanInfoCrossLeftPandas, PlanInfoCrossRightArrow, PlanInfoCrossConsumer}
)
_INVERTED_JOIN_PLUGINS = PluginCollector.enabled_feature_groups(
    {PlanInfoCrossLeftPandas, PlanInfoCrossRightArrow, PlanInfoInvertedConsumer}
)
_NESTED_OPTIONS_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoNestedOptionsSource})
_ANY_FRAMEWORK_PLUGINS = PluginCollector.enabled_feature_groups({PlanInfoAnyFrameworkSource})
_PLAN_LOCK_PROBE = Path(__file__).with_name("plan_lock_probe.py")
_SPECIALIZED_PLUGINS = PluginCollector.enabled_feature_groups(
    {PlanInfoParentSource, PlanInfoChildSource, PlanInfoScopedSpecializedConsumer, PlanInfoPlainSpecializedConsumer}
)

# The chained request from the issue: an aggregated feature over a source feature.
_CHAINED_FEATURES: list[Feature | str] = ["plan_info_sales__mean_aggr"]
# Pinned to the Pandas implementation: with PyArrow enabled too, the free request would run on PyArrow.
_PANDAS_CHAINED_FEATURES: list[Feature | str] = [
    Feature("plan_info_sales__mean_aggr", implementation=PandasAggregation)
]


def _prepare_chained_session() -> mlodaAPI:
    return mloda.prepare(
        _CHAINED_FEATURES,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_AGGREGATION_PLUGINS,
    )


def _prepare_chained_session_with(recorder: PlanInfoCalculateHookRecorder) -> mlodaAPI:
    return mloda.prepare(
        _CHAINED_FEATURES,
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_AGGREGATION_PLUGINS,
        function_extender={recorder},
    )


def _prepare_single_framework_join_session() -> mlodaAPI:
    link = Link.inner(JoinSpec(PlanInfoLeftSource, "plan_info_jid"), JoinSpec(PlanInfoRightSource, "plan_info_jid"))

    return mloda.prepare(
        ["PlanInfoJoinConsumer"],
        compute_frameworks=[PandasDataFrame],
        links={link},
        plugin_collector=_JOIN_PLUGINS,
    )


def _cross_link() -> Link:
    return Link.inner(
        JoinSpec(PlanInfoCrossLeftPandas, "plan_info_xjid"),
        JoinSpec(PlanInfoCrossRightArrow, "plan_info_xjid"),
    )


def _prepare_cross_join(consumer: str, plugins: PluginCollector) -> mlodaAPI:
    return mloda.prepare(
        [consumer],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        links={_cross_link()},
        plugin_collector=plugins,
    )


def _prepare_cross_framework_join_session() -> mlodaAPI:
    return _prepare_cross_join("PlanInfoCrossConsumer", _CROSS_JOIN_PLUGINS)


def _prepare_inverted_cross_framework_join_session() -> mlodaAPI:
    """Same link, PyArrow consumer: the join runs in the declared right side's framework."""
    return _prepare_cross_join("PlanInfoInvertedConsumer", _INVERTED_JOIN_PLUGINS)


def _prepare_nested_options_session() -> mlodaAPI:
    return mloda.prepare(
        [Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "A"}})],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_NESTED_OPTIONS_PLUGINS,
    )


def _raw_steps_by_kind(session: mlodaAPI) -> dict[str, list[Any]]:
    """Group a prepared session's raw execution-plan steps by the kind build_plan_steps gives them.

    Keeps this module free of internal execution-step imports while still reaching the raw steps.
    """
    assert session.engine is not None
    raw_steps: list[Any] = list(session.engine.execution_planner)

    grouped: dict[str, list[Any]] = {"compute": [], "join": [], "transform": []}
    for raw_step in raw_steps:
        grouped[build_plan_steps([raw_step])[0].step_kind].append(raw_step)
    return grouped


# ---------------------------------------------------------------------------
# PlanStep dataclass
# ---------------------------------------------------------------------------


class TestPlanStepDataclass:
    """PlanStep is a frozen dataclass with the documented fields and name properties."""

    def test_plan_step_is_a_dataclass(self) -> None:
        # Kept apart from the frozen check: is_dataclass() narrows PlanStep for mypy, which
        # would make every later PlanStep(...) construction in the same function untyped.
        assert dataclasses.is_dataclass(PlanStep)

    def test_plan_step_is_frozen(self) -> None:
        step = PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales__mean_aggr",),
            feature_group=AggregatedFeatureGroup,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

        with pytest.raises(dataclasses.FrozenInstanceError):
            step.step_kind = "join"  # type: ignore[misc]

    def test_plan_step_exposes_documented_fields(self) -> None:
        fields = dataclasses.fields(PlanStep)
        field_names = [field.name for field in fields if not field.name.startswith("_")]
        assert all(field.compare is False for field in fields if field.name.startswith("_"))

        assert field_names == [
            "step_kind",
            "feature_names",
            "feature_group",
            "compute_framework",
            "source_feature_group",
            "source_compute_framework",
            "join_type",
            "requested_feature_names",
            "injected_feature_names",
            "input_feature_names",
            "join_destination_side",
            "join_token",
            "declared_left_frameworks",
            "declared_right_frameworks",
            "feature_set_options",
            "step_uuid",
            "input_feature_edges",
            "specialized_from",
            "compute_framework_reason",
            "result_framework",
            "join_keys",
            "implementation",
            "implementation_version",
            "implementation_hash",
            "implementation_specialized_from",
            "feature_group_version",
            "feature_group_hash",
            "leaves_connection",
            "credential_handles",
            "runtime_parameters",
            "divergences",
            "contract_version",
            "bound_credential_handle",
            "allowed_variants",
            "api_data_set",
            "artifact_inputs",
            "twin_key",
        ]

    def test_join_keys_defaults_to_none(self) -> None:
        field = {f.name: f for f in dataclasses.fields(PlanStep)}["join_keys"]

        assert field.default is None

    def test_join_and_transform_steps_carry_the_defaults(self) -> None:
        others = [s for s in _prepare_cross_framework_join_session().resolved_plan() if s.step_kind != "compute"]
        assert others
        for step in others:
            assert step.divergences == ()
            assert step.contract_version is None

    def test_join_type_defaults_to_none(self) -> None:
        """Compute and transform steps must not need to pass join_type."""
        step = PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales",),
            feature_group=PlanInfoPandasSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

        assert step.join_type is None

        join_type_field = {field.name: field for field in dataclasses.fields(PlanStep)}["join_type"]
        assert join_type_field.default is None

    def test_step_kind_is_a_literal_of_the_three_kinds(self) -> None:
        """step_kind is typed, so a caller can exhaustively match on it."""
        annotation = PlanStep.__annotations__["step_kind"]

        # Annotated as Any: typeshed's get_origin overloads cannot express `is Literal`,
        # so a precisely typed operand would trip mypy's strict_equality check.
        origin: Any = get_origin(annotation)
        assert origin is Literal, f"step_kind must be a Literal, got {annotation!r}"
        assert set(get_args(annotation)) == {"compute", "join", "transform"}

    def test_name_properties_return_class_names(self) -> None:
        step = PlanStep(
            step_kind="transform",
            feature_names=(),
            feature_group=AggregatedFeatureGroup,
            compute_framework=PandasDataFrame,
            source_feature_group=PlanInfoArrowSource,
            source_compute_framework=PyArrowTable,
        )

        assert step.feature_group_name == "AggregatedFeatureGroup"
        assert step.compute_framework_name == "PandasDataFrame"
        assert step.source_feature_group_name == "PlanInfoArrowSource"
        assert step.source_compute_framework_name == "PyArrowTable"

    def test_name_properties_are_none_when_class_is_none(self) -> None:
        step = PlanStep(
            step_kind="compute",
            feature_names=(),
            feature_group=None,
            compute_framework=None,
            source_feature_group=None,
            source_compute_framework=None,
        )

        assert step.feature_group_name is None
        assert step.compute_framework_name is None
        assert step.source_feature_group_name is None
        assert step.source_compute_framework_name is None

    def test_plan_steps_compare_by_value(self) -> None:
        """Records must be value-comparable so callers can diff two plans."""
        first = PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales",),
            feature_group=PlanInfoPandasSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )
        second = PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales",),
            feature_group=PlanInfoPandasSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

        assert first == second

    def test_join_type_participates_in_equality(self) -> None:
        """Two otherwise identical join records with different join types must not compare equal."""
        inner = PlanStep(
            step_kind="join",
            feature_names=(),
            feature_group=PlanInfoLeftSource,
            compute_framework=PandasDataFrame,
            source_feature_group=PlanInfoRightSource,
            source_compute_framework=PandasDataFrame,
            join_type="inner",
        )
        outer = dataclasses.replace(inner, join_type="outer")

        assert inner != outer


class TestPlanStepRequestedAndInjectedFields:
    """PlanStep splits feature_names into user-requested and engine-injected names."""

    @staticmethod
    def _compute_step() -> PlanStep:
        return PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales",),
            feature_group=PlanInfoPandasSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

    def test_requested_and_injected_default_to_empty_tuples(self) -> None:
        """A caller constructing a PlanStep by hand must not need to pass either field."""
        step = self._compute_step()

        assert step.requested_feature_names == ()
        assert step.injected_feature_names == ()

        fields_by_name = {field.name: field for field in dataclasses.fields(PlanStep)}
        assert fields_by_name["requested_feature_names"].default == ()
        assert fields_by_name["injected_feature_names"].default == ()

    def test_requested_and_injected_participate_in_equality(self) -> None:
        """Two records that only differ in the requested/injected split must not compare equal."""
        base = self._compute_step()
        with_requested = dataclasses.replace(base, requested_feature_names=("plan_info_sales",))
        with_injected = dataclasses.replace(base, injected_feature_names=("plan_info_sales",))

        assert base != with_requested
        assert base != with_injected
        assert with_requested != with_injected


class TestPlanStepInputFeatureNamesField:
    """input_feature_names is an optional tuple[str, ...] field sitting next to the other name tuples."""

    @staticmethod
    def _compute_step() -> PlanStep:
        return PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales__mean_aggr",),
            feature_group=AggregatedFeatureGroup,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

    def test_input_feature_names_defaults_to_an_empty_tuple(self) -> None:
        step = self._compute_step()

        assert step.input_feature_names == ()

        fields_by_name = {field.name: field for field in dataclasses.fields(PlanStep)}
        assert fields_by_name["input_feature_names"].default == ()

    def test_input_feature_names_is_annotated_as_a_tuple_of_strings(self) -> None:
        annotation = PlanStep.__annotations__["input_feature_names"]

        # Annotated as Any for the same reason as step_kind's Literal check above: typeshed's
        # get_origin overloads make a precisely typed operand trip mypy's strict_equality check.
        origin: Any = get_origin(annotation)
        assert origin is tuple, f"input_feature_names must be a tuple type, got {annotation!r}"
        assert get_args(annotation) == (str, Ellipsis)

    def test_input_feature_names_follows_injected_feature_names(self) -> None:
        """Positional construction order: the third name tuple sits directly behind the other two."""
        field_names = [field.name for field in dataclasses.fields(PlanStep)]

        assert field_names.index("input_feature_names") == field_names.index("injected_feature_names") + 1

    def test_input_feature_names_participates_in_equality(self) -> None:
        base = self._compute_step()
        with_inputs = dataclasses.replace(base, input_feature_names=("plan_info_sales",))

        assert base != with_inputs
        assert with_inputs == dataclasses.replace(base, input_feature_names=("plan_info_sales",))


class TestPlanStepSpecializedFromField:
    """specialized_from is an optional tuple of replaced parent classes, last on the dataclass."""

    @staticmethod
    def _compute_step() -> PlanStep:
        return PlanStep(
            step_kind="compute",
            feature_names=("plan_info_specialized_value",),
            feature_group=PlanInfoChildSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

    def test_specialized_from_defaults_to_an_empty_tuple(self) -> None:
        assert self._compute_step().specialized_from == ()

        fields_by_name = {field.name: field for field in dataclasses.fields(PlanStep)}
        assert fields_by_name["specialized_from"].default == ()

    def test_specialized_from_participates_in_equality(self) -> None:
        base = self._compute_step()
        replaced = dataclasses.replace(base, specialized_from=(PlanInfoParentSource,))

        assert base != replaced
        assert replaced == dataclasses.replace(base, specialized_from=(PlanInfoParentSource,))


def _explain_toy_group(group: type[FeatureGroup]) -> PlanStep:
    steps = mloda.explain(
        ["toyfmt_ld"],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({group}),
        data_access_collection=toy_dac(h1={"toyfmt_ld": [1, 2]}),
    )
    compute = [step for step in steps if step.step_kind == "compute"]
    assert len(compute) == 1
    return compute[0]


_PANDAS_TEMPORAL_LIMITS = [r.name or "" for r in PandasDataFrame.divergence_records() if r.name != "nan_is_null"]
_PYTHON_DICT_TEMPORAL_LIMITS = [r.name or "" for r in PythonDictFramework.divergence_records()]
_PYARROW_TEMPORAL_LIMITS = [r.name or "" for r in PyArrowTable.divergence_records()]


class TestPlanStepImplementation:
    """A compute step records the Implementation that serves it, its versions and the parents it replaced."""

    def test_step_reports_the_implementation_its_path_version_and_hash(self) -> None:
        impl = ToyWorkerPythonDict

        step = _explain_toy_group(ToyWorkerFG)

        assert step.implementation is impl
        assert step.implementation_path == _class_path(impl)
        assert step.implementation_path != step.compute_framework_name
        assert step.implementation_version == impl.version()
        assert step.implementation_hash == BaseFeatureGroupVersion.first_party_hash(impl)
        assert step.implementation_hash != BaseFeatureGroupVersion.implementation_hash(impl)
        assert step.implementation_specialized_from == ()
        assert step.feature_group_version == ToyWorkerFG.version()
        assert step.feature_group_hash is None

    @pytest.mark.parametrize(
        "framework_name, impl_name", [("PandasDataFrame", "OpToyPandas"), ("PyArrowTable", "OpToyPyArrow")]
    )
    def test_an_operation_step_reports_the_serving_implementation(self, framework_name: str, impl_name: str) -> None:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        impl: Any = getattr(toy, impl_name)

        steps = mloda.explain(
            [Feature(toy.OPTOY_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework=framework_name)],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyFG}),
        )
        step = next(s for s in steps if s.step_kind == "compute")

        assert step.implementation_path == _class_path(impl)
        assert step.implementation_version == impl.version()
        assert step.implementation is impl

    @pytest.mark.parametrize(
        "framework_name, expected",
        [
            (
                "PandasDataFrame",
                [
                    ("feature_group", None, "group returns floats"),
                    ("implementation", "PandasDataFrame", "skips NaN in sum"),
                    ("compute_framework", "PandasDataFrame", "nan_is_null"),
                    *[("compute_framework", "PandasDataFrame", n) for n in _PANDAS_TEMPORAL_LIMITS],
                ],
            ),
            (
                "PyArrowTable",
                [
                    ("feature_group", None, "group returns floats"),
                    *[("compute_framework", "PyArrowTable", n) for n in _PYARROW_TEMPORAL_LIMITS],
                ],
            ),
        ],
    )
    def test_an_operation_step_carries_its_divergence_records_and_contract_version(
        self, framework_name: str, expected: list[tuple[str, str | None, str]]
    ) -> None:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        steps = mloda.explain(
            [Feature(toy.OPTOY_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework=framework_name)],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyFG}),
        )
        step = next(s for s in steps if s.step_kind == "compute")

        assert step.contract_version == 3
        found = sorted(
            (r.source.value if r.source else None, r.framework, r.name or r.reason) for r in step.divergences
        )
        assert found == sorted(expected)
        assert all(r.kind.value in ("type", "value", "gap") and r.cause.value == "backend" for r in step.divergences)
        assert step.allowed_variants == ()
        assert step.compute_framework_name == framework_name

    def test_a_pandas_source_step_feeding_an_operation_step_carries_the_framework_record(self) -> None:
        steps = self._explain_chain([PandasDataFrame, PyArrowTable])

        computes = [s for s in steps if s.step_kind == "compute"]
        assert {s.feature_group_name for s in computes} == {"OpToyChainSourceFG", "OpToyChainFG"}
        source = next(s for s in computes if s.feature_group_name == "OpToyChainSourceFG")
        assert source.compute_framework_name == "PandasDataFrame"
        assert [(r.source.value if r.source else None, r.framework, r.name) for r in source.divergences] == [
            ("compute_framework", "PandasDataFrame", "nan_is_null"),
            *[("compute_framework", "PandasDataFrame", n) for n in _PANDAS_TEMPORAL_LIMITS],
        ]

    @staticmethod
    def _explain_chain(frameworks: list[type[ComputeFramework]]) -> list[PlanStep]:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        return list(
            mloda.explain(
                [Feature(toy.OPTOY_CHAIN_SRC + toy.OPTOY_CHAIN_SUFFIX)],
                compute_frameworks=frameworks,
                plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyChainSourceFG, toy.OpToyChainFG}),
            )
        )

    def test_the_framework_record_does_not_change_the_routing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def routing() -> list[tuple[str | None, str | None]]:
            steps = self._explain_chain([PandasDataFrame, PyArrowTable])
            return [(s.compute_framework_name, s.compute_framework_reason) for s in steps if s.step_kind == "compute"]

        with_record = routing()
        monkeypatch.setattr(PandasDataFrame, "nan_is_null", classmethod(lambda cls: False))
        without_record = routing()

        assert with_record == without_record
        assert with_record

    def test_a_plain_group_step_carries_only_the_frameworks_records_and_no_contract_version(self) -> None:
        step = _explain_toy_group(ToyWorkerFG)

        assert [(r.source.value if r.source else None, r.name) for r in step.divergences] == [
            ("compute_framework", n) for n in _PYTHON_DICT_TEMPORAL_LIMITS
        ]
        assert step.contract_version is None

    def test_divergences_and_contract_version_are_compared(self) -> None:
        step = _explain_toy_group(ToyWorkerFG)
        record = Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="r")

        assert dataclasses.replace(step, divergences=(record,)) != step
        assert dataclasses.replace(step, contract_version=2) != step

    @staticmethod
    def _explain_op_toy_child() -> tuple[Any, PlanStep]:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        steps = mloda.explain(
            [Feature(toy.OPTOY_CHILD_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework="PyArrowTable")],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyChildFG}),
        )
        return toy, next(s for s in steps if s.step_kind == "compute")

    def test_a_subclass_group_served_by_an_inherited_implementation_reports_its_own_hash(self) -> None:
        toy, step = self._explain_op_toy_child()

        child: Any = toy.OpToyChildFG
        expected = BaseFeatureGroupVersion.first_party_hash(child)
        assert step.feature_group is child
        assert step.implementation is not None
        assert step.implementation.feature_group is not child
        assert step.feature_group_hash == expected

    def test_a_group_hash_failure_degrades_to_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        real = BaseFeatureGroupVersion.first_party_hash.__func__  # type: ignore[attr-defined]

        def selective(cls: Any, target_class: Any) -> str:
            if target_class is toy.OpToyChildFG:
                raise OSError("no source")
            return cast(str, real(cls, target_class))

        monkeypatch.setattr(BaseFeatureGroupVersion, "first_party_hash", classmethod(selective))

        _, step = self._explain_op_toy_child()

        assert step.feature_group_hash == "unavailable"
        assert step.implementation_hash != "unavailable"

    def test_a_source_step_without_an_implementation_is_neutral(self, tmp_path: Path) -> None:
        group = neutral_csv_group(tmp_path / "n.csv")
        step = _explain_toy_group(group)

        assert step.implementation is None
        assert step.implementation_path == "neutral"
        assert step.feature_group_hash == BaseFeatureGroupVersion.first_party_hash(group)
        assert step.implementation_version is None
        assert step.implementation_hash is None

    def test_plain_readers_and_non_compute_steps_have_no_implementation(self) -> None:
        reader_step = next(
            s for s in _prepare_chained_session().resolved_plan() if s.feature_group is PlanInfoPandasSource
        )
        others = [s for s in _prepare_cross_framework_join_session().resolved_plan() if s.step_kind != "compute"]
        assert others

        for step in [reader_step, *others]:
            assert step.implementation is None
            assert step.implementation_path is None
            assert step.implementation_version is None
            assert step.implementation_hash is None
            assert step.implementation_specialized_from == ()
        assert reader_step.feature_group_version == PlanInfoPandasSource.version()
        assert all(step.feature_group_version is None for step in others)

    def test_replaced_implementation_parents_are_sorted_by_path(self, tmp_path: Path, make_implementation: Any) -> None:
        group = neutral_csv_group(tmp_path / "n.csv")
        first = make_implementation(group, PythonDictFramework, name="PlanInfoAImpl")
        second = make_implementation(group, PythonDictFramework, base=first, name="PlanInfoBImpl")
        winner = make_implementation(group, PythonDictFramework, base=second, name="PlanInfoCImpl")

        step = _explain_toy_group(group)

        assert step.implementation is winner
        assert step.implementation_specialized_from == (first, second)

    def test_implementation_is_compared_but_versions_and_hash_are_not(
        self, tmp_path: Path, make_implementation: Any
    ) -> None:
        group = neutral_csv_group(tmp_path / "n.csv")
        parent = make_implementation(group, PythonDictFramework, name="PlanInfoEqualImpl")
        child = make_implementation(group, PythonDictFramework, base=parent, name="PlanInfoOtherImpl")
        step = _explain_toy_group(group)
        other = parent

        assert issubclass(child, parent)
        assert dataclasses.replace(step, implementation=other) != step
        assert dataclasses.replace(step, implementation_specialized_from=()) != step
        assert (
            dataclasses.replace(step, implementation_version="v", implementation_hash="h", feature_group_version="g")
            == step
        )
        assert dataclasses.replace(step, feature_group_hash="g") == step

    def test_a_non_str_version_degrades_to_none_like_the_hook_context(
        self, tmp_path: Path, make_implementation: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _IntVersion(Implementation[Any]):
            @classmethod
            def version(cls) -> Any:
                return 7

        group = neutral_csv_group(tmp_path / "n.csv")
        impl = make_implementation(group, PythonDictFramework, base=_IntVersion, name="PlanInfoIntVersionImpl")
        monkeypatch.setattr(group, "version", classmethod(lambda cls: 3))

        step = _explain_toy_group(group)

        assert step.implementation is impl
        assert step.implementation_version is None
        assert step.feature_group_version is None

    def test_a_hash_failure_degrades_to_unavailable_and_planning_still_hashes(
        self, tmp_path: Path, make_implementation: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        group = neutral_csv_group(tmp_path / "n.csv")
        impl = make_implementation(group, PythonDictFramework, name="PlanInfoUnhashableImpl")

        def boom(cls: Any, target_class: Any) -> str:
            raise OSError("no source")

        monkeypatch.setattr(BaseFeatureGroupVersion, "implementation_hash", classmethod(boom))

        step = _explain_toy_group(group)

        assert step.implementation is impl
        assert step.implementation_hash == "unavailable"
        assert step.implementation_version is None
        assert len(plan_structure_hash([step])) == 64


class TestPlanStepVariantAllowOption:
    """A rule variant is followed only when the feature allows it; the default implementation wins otherwise."""

    TOY = "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"

    def _explain(self, **kwargs: Any) -> PlanStep:
        toy = importlib.import_module(self.TOY)
        options: dict[str, Any] = {toy.OPTOY_KEY: "sum"}
        allow = kwargs.pop("allow", None)
        if allow is not None:
            options["allow_variants"] = allow
        steps = mloda.explain(
            [Feature(toy.OPTOY_VARIANT_FEATURE, options, **kwargs)],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyVariantFG}),
        )
        return next(s for s in steps if s.step_kind == "compute")

    def _explain_group(self, group: str, feature: str, **kwargs: Any) -> list[PlanStep]:
        toy = importlib.import_module(self.TOY)
        allow = kwargs.pop("allow", None)
        options: dict[str, Any] = {toy.OPTOY_KEY: kwargs.pop("kind", "sum")}
        if allow is not None:
            options["allow_variants"] = allow
        return mloda.explain(
            [Feature(feature, options, **kwargs)],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({getattr(toy, g) for g in group.split(",")}),
        )

    def _copyable_line(self) -> str:
        toy = importlib.import_module(self.TOY)
        return (
            f"{toy.OpToyVariantPandas.__name__} on PandasDataFrame follows variant 'skip_nan', "
            "which this feature does not allow; to allow it add "
            '{"allow_variants": ("skip_nan",)} to the feature\'s options'
        )

    def test_without_the_option_the_default_implementation_is_chosen(self) -> None:
        toy = importlib.import_module(self.TOY)
        step = self._explain()

        assert step.compute_framework is PyArrowTable
        assert step.implementation is toy.OpToyVariantPyArrow
        assert step.allowed_variants == ()

    def test_a_framework_pin_on_the_variant_framework_without_the_option_fails_with_the_copyable_line(self) -> None:
        with pytest.raises(FeatureResolutionError) as caught:
            self._explain(compute_framework="PandasDataFrame")

        assert self._copyable_line() in str(caught.value)
        assert "rule variant" in str(caught.value)

    def test_an_implementation_pin_on_the_variant_implementation_without_the_option_fails_the_same_way(self) -> None:
        toy = importlib.import_module(self.TOY)
        with pytest.raises(FeatureResolutionError) as caught:
            self._explain(implementation=toy.OpToyVariantPandas)

        assert self._copyable_line() in str(caught.value)

    def test_a_framework_pin_with_the_option_chooses_the_variant_and_carries_it(self) -> None:
        toy = importlib.import_module(self.TOY)
        step = self._explain(compute_framework="PandasDataFrame", allow="skip_nan")

        assert step.compute_framework is PandasDataFrame
        assert step.implementation is toy.OpToyVariantPandas
        assert step.allowed_variants == ("skip_nan",)

    def test_with_the_option_and_both_frameworks_the_default_still_wins(self) -> None:
        step = self._explain(allow=("skip_nan",))

        assert step.compute_framework is PyArrowTable
        assert step.allowed_variants == ("skip_nan",)

    def test_a_pin_on_the_default_implementation_needs_no_option(self) -> None:
        step = self._explain(compute_framework="PyArrowTable")

        assert step.compute_framework is PyArrowTable

    def test_a_malformed_option_raises_a_type_error_naming_the_key(self) -> None:
        with pytest.raises(TypeError, match="allow_variants"):
            self._explain(allow=3)

    def test_a_malformed_option_error_does_not_echo_the_value(self) -> None:
        with pytest.raises(TypeError) as caught:
            self._explain(allow=["s3cr3t-value", 1])

        assert "s3cr3t-value" not in str(caught.value)

    @pytest.mark.parametrize(
        "group, feature, allow",
        [
            ("OpToyVariantEmptyFG", "optoyvar_empty", None),
            ("OpToyVariantOtherFG", "optoyvar_other", "skip_nan"),
        ],
    )
    def test_a_variant_the_group_does_not_list_can_never_be_allowed(
        self, group: str, feature: str, allow: str | None
    ) -> None:
        with pytest.raises(FeatureResolutionError) as caught:
            self._explain_group(group, feature, allow=allow, compute_framework="PandasDataFrame")

        text = str(caught.value)
        assert (
            f"OpToyVariantPandas on PandasDataFrame follows variant 'skip_nan', which {group}.VARIANTS "
            "does not list, so it cannot be allowed"
        ) in text
        assert "to allow it add" not in text

    def test_a_bare_name_implementation_pin_without_the_option_fails_with_the_copyable_line(self) -> None:
        with pytest.raises(FeatureResolutionError) as caught:
            self._explain(implementation="OpToyVariantPandas")

        assert self._copyable_line() in str(caught.value)

    def test_the_suggestion_lists_only_listed_variants_never_raw_user_values(self) -> None:
        with pytest.raises(FeatureResolutionError) as caught:
            self._explain(compute_framework="PandasDataFrame", allow="skipnan")

        assert self._copyable_line() in str(caught.value)
        assert "skipnan" not in str(caught.value)

    def test_a_subtype_the_variant_record_does_not_cover_runs_on_the_variant_framework(self) -> None:
        toy = importlib.import_module(self.TOY)
        steps = self._explain_group(
            "OpToyVariantFG", toy.OPTOY_VARIANT_FEATURE, kind="median", compute_framework="PandasDataFrame"
        )
        step = next(s for s in steps if s.step_kind == "compute")

        assert step.compute_framework is PandasDataFrame

    def test_the_consumer_option_reaches_a_variant_input_pinned_to_the_variant_framework(self) -> None:
        toy = importlib.import_module(self.TOY)
        groups = "OpToyVariantFG,OpToyVariantConsumerFG"
        steps = self._explain_group(groups, toy.OPTOY_VARIANT_CONSUMER, allow="skip_nan")

        assert any(s.implementation is toy.OpToyVariantPandas for s in steps)
        with pytest.raises(FeatureResolutionError, match="rule variant"):
            self._explain_group(groups, toy.OPTOY_VARIANT_CONSUMER)

    def _chained_pin(self, group: str, name: str, **kwargs: Any) -> list[PlanStep]:
        return self._explain_group(f"OpToyVariantFG,{group}", name, **kwargs, implementation="OpToyVariantPandas")

    _PIN_ROOT_GROUPS = "OpToyVariantFG,OpToyVariantOpenConsumerFG,OpToyVariantPinRootFG"

    @pytest.mark.parametrize("input_pin", [False, True], ids=["root_pin", "input_pin"])
    def test_a_chained_pin_on_the_variant_implementation_fails_with_the_copyable_line(self, input_pin: bool) -> None:
        toy = importlib.import_module(self.TOY)
        with pytest.raises(ImplementationPinError) as caught:
            if input_pin:
                self._explain_group(self._PIN_ROOT_GROUPS, toy.OPTOY_VARIANT_PIN_ROOT)
            else:
                self._chained_pin("OpToyVariantOpenConsumerFG", toy.OPTOY_VARIANT_OPEN_CONSUMER)

        requested = toy.OPTOY_VARIANT_PIN_ROOT if input_pin else toy.OPTOY_VARIANT_OPEN_CONSUMER
        advice = self._copyable_line().replace("the feature's options", f"the options of {requested}")
        assert advice in str(caught.value)
        if input_pin:
            assert f"the options of {toy.OPTOY_VARIANT_OPEN_CONSUMER}" not in str(caught.value)

    @pytest.mark.parametrize("input_pin", [False, True], ids=["root_pin", "input_pin"])
    def test_a_chained_pin_error_carries_the_variant_block_attributes(self, input_pin: bool) -> None:
        from mloda.core.abstract_plugins.implementation_pin_error import VariantBlockedPinError

        toy = importlib.import_module(self.TOY)
        with pytest.raises(VariantBlockedPinError) as caught:
            if input_pin:
                self._explain_group(
                    "OpToyVariantFG,OpToyVariantOpenConsumerFG,OpToyVariantPinRootFG", toy.OPTOY_VARIANT_PIN_ROOT
                )
            else:
                self._chained_pin("OpToyVariantOpenConsumerFG", toy.OPTOY_VARIANT_OPEN_CONSUMER)

        assert isinstance(caught.value, ImplementationPinError)
        assert caught.value.feature == toy.OPTOY_VARIANT_OPEN_CONSUMER
        assert caught.value.resolving_path == ((toy.OPTOY_VARIANT_PIN_ROOT,) if input_pin else ())
        assert caught.value.feature_group == "OpToyVariantFG"
        assert caught.value.variants == (toy.OPTOY_VARIANT,)
        assert caught.value.allow_variants == (toy.OPTOY_VARIANT,)
        requested = toy.OPTOY_VARIANT_PIN_ROOT if input_pin else toy.OPTOY_VARIANT_OPEN_CONSUMER
        assert {requested, toy.OPTOY_VARIANT_OPEN_CONSUMER, toy.OPTOY_VARIANT_FEATURE} <= set(
            caught.value.planned_names
        )

    def test_diagnose_on_a_consumer_over_a_blocked_input_reports_the_resolving_path(self) -> None:
        toy = importlib.import_module(self.TOY)
        diagnosis = mloda.diagnose(
            [Feature(toy.OPTOY_VARIANT_CONSUMER, {toy.OPTOY_KEY: "sum"})],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyVariantFG, toy.OpToyVariantConsumerFG}),
        )

        assert diagnosis.resolving_path == (toy.OPTOY_VARIANT_CONSUMER,)

    @pytest.mark.parametrize("input_pin", [False, True], ids=["root_pin", "input_pin"])
    def test_the_chained_pin_advice_works_when_followed(self, input_pin: bool) -> None:
        toy = importlib.import_module(self.TOY)
        if input_pin:
            steps = self._explain_group(self._PIN_ROOT_GROUPS, toy.OPTOY_VARIANT_PIN_ROOT, allow="skip_nan")
        else:
            steps = self._chained_pin("OpToyVariantOpenConsumerFG", toy.OPTOY_VARIANT_OPEN_CONSUMER, allow="skip_nan")

        assert any(s.implementation is toy.OpToyVariantPandas for s in steps)

    def test_a_chained_pin_on_an_unlisted_variant_says_it_cannot_be_allowed(self) -> None:
        toy = importlib.import_module(self.TOY)
        with pytest.raises(ImplementationPinError) as caught:
            self._chained_pin("OpToyVariantEmptyConsumerFG,OpToyVariantEmptyFG", toy.OPTOY_VARIANT_EMPTY_CONSUMER)

        assert "OpToyVariantEmptyFG.VARIANTS does not list, so it cannot be allowed" in str(caught.value)
        assert "to allow it add" not in str(caught.value)

    def test_a_chained_pin_dropped_for_a_non_variant_reason_gives_no_allow_variants_hint(self) -> None:
        toy = importlib.import_module(self.TOY)
        with pytest.raises(ImplementationPinError) as caught:
            self._chained_pin("OpToyVariantNarrowConsumerFG,OpToyVariantNarrowFG", toy.OPTOY_VARIANT_NARROW_CONSUMER)

        assert "allow_variants" not in str(caught.value)
        assert "served by no compute framework enabled for this run" in str(caught.value)


class TestPlanStepInputFeatureEdgesField:
    """input_feature_edges is an optional per-output-feature mapping appended after step_uuid."""

    @staticmethod
    def _compute_step() -> PlanStep:
        return PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales__mean_aggr",),
            feature_group=AggregatedFeatureGroup,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )

    def test_input_feature_edges_defaults_to_an_empty_mapping(self) -> None:
        step = self._compute_step()

        assert step.input_feature_edges == {}

        fields_by_name = {field.name: field for field in dataclasses.fields(PlanStep)}
        assert fields_by_name["input_feature_edges"].default_factory is not dataclasses.MISSING

    def test_input_feature_edges_default_is_not_shared_between_steps(self) -> None:
        first = self._compute_step()
        second = self._compute_step()

        assert first.input_feature_edges is not second.input_feature_edges

    def test_input_feature_edges_is_annotated_as_a_mapping_of_string_tuples(self) -> None:
        annotation = PlanStep.__annotations__["input_feature_edges"]

        origin: Any = get_origin(annotation)
        assert origin is Mapping, f"input_feature_edges must be a Mapping type, got {annotation!r}"
        assert get_args(annotation) == (str, tuple[str, ...])

    def test_input_feature_edges_follows_step_uuid(self) -> None:
        field_names = [field.name for field in dataclasses.fields(PlanStep)]

        assert field_names.index("input_feature_edges") == field_names.index("step_uuid") + 1

    def test_input_feature_edges_participates_in_equality_but_not_hashing(self) -> None:
        base = self._compute_step()
        replaced = dataclasses.replace(base, input_feature_edges={"plan_info_sales__mean_aggr": ("plan_info_sales",)})

        assert base != replaced
        assert replaced == dataclasses.replace(
            base, input_feature_edges={"plan_info_sales__mean_aggr": ("plan_info_sales",)}
        )
        assert hash(base) == hash(replaced)


class TestJoinOrientationFieldsOnTheDataclass:
    """join_destination_side, join_token, declared_left_frameworks and declared_right_frameworks are
    optional, typed dataclass fields; join_inverted is a derived read-only property, not a field."""

    @staticmethod
    def _join_step() -> PlanStep:
        return PlanStep(
            step_kind="join",
            feature_names=(),
            feature_group=PlanInfoLeftSource,
            compute_framework=PandasDataFrame,
            source_feature_group=PlanInfoRightSource,
            source_compute_framework=PandasDataFrame,
            join_type="inner",
        )

    def test_join_orientation_fields_default_to_none(self) -> None:
        step = self._join_step()

        assert step.join_destination_side is None
        assert step.join_token is None
        assert step.declared_left_frameworks == ()
        assert step.declared_right_frameworks == ()
        assert step.join_inverted is None

        fields_by_name = {field.name: field for field in dataclasses.fields(PlanStep)}
        assert fields_by_name["join_destination_side"].default is None
        assert fields_by_name["join_token"].default is None
        assert fields_by_name["declared_left_frameworks"].default == ()
        assert fields_by_name["declared_right_frameworks"].default == ()

    def test_join_orientation_fields_are_optional_scalars(self) -> None:
        annotations = PlanStep.__annotations__

        side, none_type = get_args(annotations["join_destination_side"])
        assert none_type is type(None)
        assert set(get_args(side)) == {"left", "right"}
        assert set(get_args(annotations["join_token"])) == {UUID, type(None)}

        assert "join_inverted" not in annotations
        assert "join_inverted" not in {field.name for field in dataclasses.fields(PlanStep)}

    def test_the_sides_and_declared_frameworks_compare_and_the_token_does_not(self) -> None:
        """The sides and declared frameworks are stable planner answers; the token is a fresh uuid per run."""
        base = self._join_step()
        token = UUID("00000000-0000-4000-8000-000000000001")

        assert base != dataclasses.replace(base, join_destination_side="right")
        assert base != dataclasses.replace(base, declared_left_frameworks=(PandasDataFrame,))
        assert base != dataclasses.replace(base, declared_right_frameworks=(PyArrowTable,))
        assert base == dataclasses.replace(base, join_token=token)
        assert hash(base) == hash(dataclasses.replace(base, join_token=token))
        assert hash(base) != hash(dataclasses.replace(base, declared_left_frameworks=(PandasDataFrame,)))

    def test_join_inverted_cannot_be_set_via_replace(self) -> None:
        """join_inverted is a derived property, so dataclasses.replace must reject it as a field."""
        base = self._join_step()

        with pytest.raises(TypeError):
            dataclasses.replace(base, join_inverted=True)  # type: ignore[call-arg]

    def test_join_inverted_is_derived_from_the_destination_side(self) -> None:
        base = self._join_step()

        assert base.join_inverted is None
        assert dataclasses.replace(base, join_destination_side="left").join_inverted is False
        assert dataclasses.replace(base, join_destination_side="right").join_inverted is True

    def test_a_plan_step_round_trips_positionally(self) -> None:
        step = dataclasses.replace(
            self._join_step(),
            input_feature_names=("plan_info_left_val",),
            join_destination_side="left",
            join_token=UUID("00000000-0000-4000-8000-000000000001"),
            declared_left_frameworks=(PandasDataFrame,),
            declared_right_frameworks=(PyArrowTable,),
        )

        assert PlanStep(*dataclasses.astuple(step)) == step
        assert PlanStep(*[getattr(step, field.name) for field in dataclasses.fields(PlanStep)]) == step

    def test_declared_framework_name_properties_mirror_the_classes(self) -> None:
        base = self._join_step()

        assert base.declared_left_framework_names == ()
        assert base.declared_right_framework_names == ()

        step = dataclasses.replace(
            base, declared_left_frameworks=(PandasDataFrame,), declared_right_frameworks=(PyArrowTable,)
        )

        assert step.declared_left_framework_names == ("PandasDataFrame",)
        assert step.declared_right_framework_names == ("PyArrowTable",)


# ---------------------------------------------------------------------------
# feature_set_options
# ---------------------------------------------------------------------------


class TestPlanStepFeatureSetOptions:
    """feature_set_options is a decoupled snapshot that stays out of equality."""

    def test_mutating_a_nested_group_value_does_not_change_what_a_subsequent_run_computes(self) -> None:
        session = _prepare_nested_options_session()

        step = next(s for s in session.resolved_plan() if s.feature_group is PlanInfoNestedOptionsSource)
        assert step.feature_set_options is not None
        step.feature_set_options.group["plan_info_nested"]["table"] = "mutated"

        results = session.run()
        assert results[0]["plan_info_nested_value"].tolist() == [1, 2, 3]

    def test_a_nested_group_value_reaches_the_content_hash_and_the_snapshot_masks_only_secret_keys(self) -> None:
        def explain(table: str) -> list[PlanStep]:
            return mloda.explain(
                [
                    Feature(
                        "plan_info_nested_value",
                        options={"plan_info_nested": {"table": table, "api_key": "plan-info-nested-key"}},
                    )
                ],
                compute_frameworks=[PandasDataFrame],
                plugin_collector=_NESTED_OPTIONS_PLUGINS,
            )

        plan_a, plan_b = explain("A"), explain("B")

        assert plan_content_hash(plan_a) != plan_content_hash(plan_b)
        step = next(s for s in plan_a if s.feature_group is PlanInfoNestedOptionsSource)
        assert step.feature_set_options is not None
        assert step.feature_set_options.group["plan_info_nested"] == {"table": "A", "api_key": "***"}

    def test_the_snapshot_masks_a_top_level_credential_key(self) -> None:
        explained = mloda.explain(
            [
                Feature(
                    "plan_info_nested_value", options={"plan_info_nested": {"table": "A"}, "api_key": "plan-top-key"}
                )
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_NESTED_OPTIONS_PLUGINS,
        )

        step = next(s for s in explained if s.feature_group is PlanInfoNestedOptionsSource)
        assert step.feature_set_options is not None
        assert step.feature_set_options.group["api_key"] == "***"
        assert "plan-top-key" not in str(step.feature_set_options)

    def test_snapshot_group_keeps_a_declared_handle_str_and_masks_everything_else(self) -> None:
        from mloda.core.api.plan_info import snapshot_group

        group = {"chs_vault_token": "chs-vault-main", "chs_signing_secret": "chs-raw-secret-1"}

        assert snapshot_group(group)["chs_vault_token"] == "***"
        shown = snapshot_group(group, handle_keys=frozenset({"chs_vault_token"}))
        assert shown == {"chs_vault_token": "chs-vault-main", "chs_signing_secret": "***"}
        nested = snapshot_group(
            {"chs_vault_token": {"password": "chs-nested-secret-1"}}, handle_keys=frozenset({"chs_vault_token"})
        )
        assert "chs-nested-secret-1" not in str(nested)

    @pytest.mark.parametrize("container", [list, tuple])
    def test_the_snapshot_masks_a_credential_key_inside_a_sequence_of_mappings(self, container: type) -> None:
        sources = container([{"password": "plan-seq-secret", "host": "h"}])  # nosec B105
        explained = mloda.explain(
            [Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "A"}, "sources": sources})],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_NESTED_OPTIONS_PLUGINS,
        )

        step = next(s for s in explained if s.feature_group is PlanInfoNestedOptionsSource)
        assert step.feature_set_options is not None
        assert step.feature_set_options.group["sources"] == container([{"password": "***", "host": "h"}])  # nosec B105
        assert "plan-seq-secret" not in str(step.feature_set_options)
        assert sources[0]["password"] == "plan-seq-secret"  # nosec B105

    @pytest.mark.parametrize("in_list", [True, False], ids=["in-list", "top-level"])
    def test_the_snapshot_masks_a_credential_key_inside_a_feature_option_value(self, in_list: bool) -> None:
        from mloda.core.prepare.stable_text import stable_text

        inner = Feature("inner", options={"password": "plan-feat-secret", "host": "h"})  # nosec B106
        explained = mloda.explain(
            [
                Feature(
                    "plan_info_nested_value",
                    options={"plan_info_nested": {"table": "A"}, "sources": [inner] if in_list else inner},
                )
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_NESTED_OPTIONS_PLUGINS,
        )

        step = next(s for s in explained if s.feature_group is PlanInfoNestedOptionsSource)
        assert step.feature_set_options is not None
        assert "plan-feat-secret" not in stable_text(step.feature_set_options)
        assert inner.options.group["password"] == "plan-feat-secret"  # nosec B105

    @pytest.mark.parametrize(
        "weights",
        [np.array([1, 2, 3]), pd.DataFrame({"a": [1, 2]})],
        ids=["numpy_array", "dataframe"],
    )
    def test_an_array_like_group_option_plans_and_runs(self, weights: Any) -> None:
        feature = Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "A"}, "weights": weights})

        explained = mloda.explain(
            [feature], compute_frameworks=[PandasDataFrame], plugin_collector=_NESTED_OPTIONS_PLUGINS
        )
        results = mloda.run_all(
            [feature], compute_frameworks=[PandasDataFrame], plugin_collector=_NESTED_OPTIONS_PLUGINS
        )

        assert any(s.feature_group is PlanInfoNestedOptionsSource for s in explained)
        assert results[0]["plan_info_nested_value"].tolist() == [1, 2, 3]

    def test_feature_set_options_is_excluded_from_equality(self) -> None:
        """Excluded like step_uuid, so a non-scalar group value cannot make plan comparison raise."""
        step = PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales",),
            feature_group=PlanInfoPandasSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
            feature_set_options=Options(group={"weights": np.array([1.0, 2.0])}),
        )
        without_options = dataclasses.replace(step, feature_set_options=None)

        assert step == copy.deepcopy(step)
        assert step == without_options
        assert hash(step) == hash(without_options)


class TestPlanStepTwinKey:
    """twin_key is a 12-hex pseudonym of what tells twins of one name apart; it stays out of equality."""

    @staticmethod
    def _twins(tables: list[str]) -> list[PlanStep]:
        features = [Feature("plan_info_nested_value", options={"plan_info_nested": {"table": t}}) for t in tables]
        plan = mloda.explain(features, compute_frameworks=[PandasDataFrame], plugin_collector=_NESTED_OPTIONS_PLUGINS)
        return [s for s in plan if s.feature_group is PlanInfoNestedOptionsSource]

    @staticmethod
    def _table(step: PlanStep) -> str:
        assert step.feature_set_options is not None
        return str(step.feature_set_options.group["plan_info_nested"]["table"])

    def test_compute_steps_carry_a_12_hex_key_and_join_and_transform_steps_none(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        assert {s.step_kind for s in plan} >= {"compute", "join", "transform"}
        for step in plan:
            if step.step_kind == "compute":
                assert step.twin_key is not None
                assert len(step.twin_key) == 12
                assert set(step.twin_key) <= set("0123456789abcdef")
            else:
                assert step.twin_key is None

    def test_twin_key_is_excluded_from_equality(self) -> None:
        step = TestPlanStepRequestedAndInjectedFields._compute_step()

        assert step == dataclasses.replace(step, twin_key="0123456789ab")
        assert hash(step) == hash(dataclasses.replace(step, twin_key="0123456789ab"))

    def test_option_sets_ab_and_ac_split_the_second_key_and_keep_the_lock_text(self) -> None:
        plan_ab, plan_ac = self._twins(["A", "B"]), self._twins(["A", "C"])
        keys_ab = {self._table(s): s.twin_key for s in plan_ab}
        keys_ac = {self._table(s): s.twin_key for s in plan_ac}

        assert keys_ab["A"] is not None
        assert keys_ab["A"] == keys_ac["A"]
        assert keys_ab["B"] != keys_ac["C"]
        assert keys_ab["A"] != keys_ab["B"]
        assert _lock_text(plan_ab) == _lock_text(plan_ac)
        records = json.loads(_lock_text(plan_ab))["compute"]
        assert len(records) == 2
        assert records[0] != records[1]

    def test_twins_that_differ_only_in_a_secret_value_plan_share_a_key_and_hide_the_secret(self) -> None:
        plan = mloda.explain(
            [
                Feature(
                    "plan_info_nested_value",
                    options={"plan_info_nested": {"table": "A"}, "api_key": f"twin-secret-{n}"},
                )
                for n in ("one", "two")
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_NESTED_OPTIONS_PLUGINS,
        )
        twins = [s for s in plan if s.feature_group is PlanInfoNestedOptionsSource]

        assert len(twins) == 2
        assert twins[0].twin_key is not None
        assert twins[0].twin_key == twins[1].twin_key

    @pytest.mark.parametrize(
        ("twin", "sibling", "plugins", "marked", "declared"),
        [
            ("twin_src", "twin_other", {TwinSource}, True, False),
            ("twin_src", "twin_other", {TwinSource}, False, False),
            ("twin_r", "twin_r2", {TwinSource, TwinReplace}, False, False),
            ("twin_src", "twin_other", {TwinSource}, False, True),
        ],
        ids=["twins", "sibling", "replaces_rows_sibling", "declared"],
    )
    def test_context_twins_with_a_split_context_key_get_different_keys(
        self,
        twin: str,
        sibling: str,
        plugins: set[type[FeatureGroup]],
        marked: bool,
        declared: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if declared:
            mapping = {"top_k": PropertySpec("The split value.", context=True, split_key=True)}
            monkeypatch.setattr(TwinSource, "PROPERTY_MAPPING", mapping, raising=False)
        keys = {"top_k"} if marked else set()
        sibling_keys = set() if declared else {"top_k"}
        features = [Feature(twin, Options(context={"top_k": k}), split_context_keys=keys) for k in (1, 2)]
        features.append(Feature(sibling, Options(context={"top_k": 3}), split_context_keys=sibling_keys))

        plan = mloda.explain(
            features,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(plugins),
        )
        twins = [s for s in plan if twin in s.feature_names]

        assert len(twins) == 2
        assert all(s.feature_names == (twin,) for s in twins)
        assert twins[0].twin_key != twins[1].twin_key

    def test_the_input_data_match_enters_the_key(self) -> None:
        group = {"table": "A"}
        first = _twin_key_text(("n",), group, {"top_k": 1}, ("pkg.mod:Source", "identity-one"))
        second = _twin_key_text(("n",), group, {"top_k": 1}, ("pkg.mod:Source", "identity-two"))

        assert first != second
        assert _twin_digest(first) != _twin_digest(second)

    def test_the_key_helper_accepts_no_group_and_an_empty_context(self) -> None:
        key = _twin_digest(_twin_key_text(("n",), None, {}, None))

        assert len(key) == 12
        assert set(key) <= set("0123456789abcdef")

    def test_a_key_collision_between_twins_raises_the_internal_invariant_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("mloda.core.api.plan_info._twin_digest", lambda text: "0" * 12)

        with pytest.raises(ValueError, match="Internal error") as raised:
            self._twins(["twin-val-alpha", "twin-val-beta"])

        message = str(raised.value)
        assert "plan_info_nested_value" in message
        assert "0" * 12 in message
        assert "twin-val" not in message


# ---------------------------------------------------------------------------
# data_access_identity
# ---------------------------------------------------------------------------


class PlanInfoTypeNameIdentitySource(ToySourceBase):
    """Source group serving only its unique name whose identity is the type name of the match."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("plan_info_type_name", NamePolicy.CHECKED, True),)

    @classmethod
    def columns(cls, match: SourceMatch) -> list[str]:
        return [column for column in match.access if column == "plan_info_type_name_col"]

    @classmethod
    def data_access_identity(cls, match: SourceMatch) -> str:
        return type(match).__name__


class TestPlanStepDataAccessIdentity:
    """The reader match stays inside the plan; data_access_identity is computed at plan build and never compared."""

    @staticmethod
    def _explain_parquet(tmp_path: Path, name: str, column: str) -> PlanStep:
        file_path = tmp_path / name
        file_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({column: [1, 2, 3]}), str(file_path))
        explained = mloda.explain(
            [column],
            compute_frameworks=[PyArrowTable],
            data_access_collection=DataAccessCollection(files={str(file_path)}),
        )
        compute_steps = [step for step in explained if step.step_kind == "compute"]
        assert len(compute_steps) == 1
        return compute_steps[0]

    def test_compute_step_reading_a_file_reports_identity_and_no_reader_pair(self, tmp_path: Path) -> None:
        step = self._explain_parquet(tmp_path, "plan_info_rows.parquet", "plan_info_rows_a")

        assert step.feature_group is ParquetFG
        assert not hasattr(step, "reader_data_access")
        assert "reader_data_access" not in {field.name for field in dataclasses.fields(PlanStep)}
        assert step.feature_set_options is not None
        assert RESERVED_READER_OPTION_KEY not in step.feature_set_options.group
        assert step.data_access_identity == str(tmp_path / "plan_info_rows.parquet")
        assert step.data_access_identity_is_fallback is False

    def test_identity_stays_out_of_equality_and_hash(self, tmp_path: Path) -> None:
        first = self._explain_parquet(tmp_path / "a", "plan_info_same.parquet", "plan_info_same_col")
        second = self._explain_parquet(tmp_path / "b", "plan_info_same.parquet", "plan_info_same_col")

        assert first.data_access_identity != second.data_access_identity
        assert first == second
        assert hash(first) == hash(second)

    def test_identity_properties_are_not_public_dataclass_fields(self) -> None:
        public = {field.name for field in dataclasses.fields(PlanStep) if not field.name.startswith("_")}
        assert "data_access_identity" not in public
        assert "data_access_identity_is_fallback" not in public

    def test_a_bare_step_has_no_identity(self) -> None:
        step = PlanStep(
            step_kind="compute",
            feature_names=("plan_info_sales",),
            feature_group=PlanInfoPandasSource,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )
        assert step.data_access_identity is None
        assert step.data_access_identity_is_fallback is None

    def test_data_creator_backed_compute_step_reports_none(self) -> None:
        session = _prepare_chained_session()
        step = next(s for s in session.resolved_plan() if s.feature_group is PlanInfoPandasSource)
        assert step.data_access_identity is None
        assert step.data_access_identity_is_fallback is None

    def test_join_and_transform_steps_report_none(self) -> None:
        prepared = _prepare_cross_framework_join_session().resolved_plan()
        non_compute_steps = [step for step in prepared if step.step_kind in ("join", "transform")]
        assert non_compute_steps, "the fixture must plan a join or transform step"
        for step in non_compute_steps:
            assert step.data_access_identity is None
            assert step.data_access_identity_is_fallback is None

    @staticmethod
    def _explain_sqlite_plan(tmp_path: Path) -> tuple[str, list[PlanStep]]:
        db = str(tmp_path / "plan_info.db")
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE t (plan_info_db_col INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.commit()
        conn.close()
        dac = DataAccessCollection(credentials=Credential(sqlite=db, password="hunter2"))  # nosec B106

        explained = mloda.explain(
            ["plan_info_db_col"],
            compute_frameworks=[PythonDictFramework],
            data_access_collection=dac,
            plugin_collector=PluginCollector.enabled_feature_groups({SqliteFG}),
        )
        return db, explained

    def test_sqlite_password_stays_out_of_the_safe_fields(self, tmp_path: Path) -> None:
        db, explained = self._explain_sqlite_plan(tmp_path)

        step = next(s for s in explained if s.step_kind == "compute" and s.data_access_identity is not None)
        assert step.feature_group is SqliteFG
        assert "hunter2" not in repr(step)
        assert step.data_access_identity == f"{db}::t"
        assert step.data_access_identity_is_fallback is False

        safe = {
            f.name: getattr(step, f.name)
            for f in dataclasses.fields(step)
            if f.name != "feature_set_options" and not f.name.startswith("_")
        }
        safe["data_access_identity"] = step.data_access_identity
        assert "hunter2" not in json.dumps(safe, default=str)

    def test_a_steward_secret_key_keeps_its_value_out_of_the_identity(self, tmp_path: Path) -> None:
        db = str(tmp_path / "plan_info_steward.db")
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE t (plan_info_steward_col INTEGER)")
        conn.commit()
        conn.close()
        dac = DataAccessCollection(credentials=Credential(sqlite=db), secret_credential_keys={"sqlite"})

        explained = mloda.explain(
            ["plan_info_steward_col"],
            compute_frameworks=[PythonDictFramework],
            data_access_collection=dac,
            plugin_collector=PluginCollector.enabled_feature_groups({SqliteFG}),
        )

        step = next(s for s in explained if s.step_kind == "compute" and s.data_access_identity is not None)
        assert step.data_access_identity is not None
        assert db not in step.data_access_identity

    def test_sqlite_plan_lock_keeps_credentials_and_path_out_and_has_no_reader_entry(self, tmp_path: Path) -> None:
        db, explained = self._explain_sqlite_plan(tmp_path)

        text = _lock_text(explained)

        assert "hunter2" not in text
        assert db not in text
        records = json.loads(text)["compute"]
        assert [record["feature_group"] for record in records] == [f"{SqliteFG.__module__}:{SqliteFG.__qualname__}"]
        assert all("reader" not in record for record in records)

    @staticmethod
    def _pointer_db(tmp_path: Path) -> str:
        db = str(tmp_path / "pointer.db")
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE t (plan_info_pointer_col INTEGER)")
        conn.execute("INSERT INTO t VALUES (1)")
        conn.commit()
        conn.close()
        return db

    @pytest.mark.parametrize("in_context", [False, True], ids=["group", "context"])
    def test_a_plain_dict_pointer_secret_stays_out_of_the_plan_step(self, tmp_path: Path, in_context: bool) -> None:
        db = self._pointer_db(tmp_path)
        secret = "plan-info-pointer-secret"  # nosec B105
        pointer = {"sqlite": db, "password": secret}
        options = Options(context={"SqliteFG": pointer}) if in_context else {"SqliteFG": pointer}
        plugins = PluginCollector.enabled_feature_groups({SqliteFG})

        explained = mloda.explain(
            [Feature("plan_info_pointer_col", options=options)],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=plugins,
        )

        step = next(s for s in explained if s.step_kind == "compute")
        assert step.feature_group is SqliteFG
        for text in (str(step), repr(step), str(step.feature_set_options), repr(dataclasses.asdict(step))):
            assert secret not in text
        assert pointer == {"sqlite": db, "password": secret}

        recorder = PlanInfoOptionsRecorder("SqliteFG")
        mloda.run_all(
            [Feature("plan_info_pointer_col", options=options)],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=plugins,
            function_extender={recorder},
        )

        assert recorder.pointer_types == [RegisteredCredential]
        assert all(secret not in text for text in recorder.options_text)
        assert type(pointer) is dict
        assert pointer == {"sqlite": db, "password": secret}

    def test_a_forwarded_pointer_secret_stays_out_of_every_compute_step_snapshot(self, tmp_path: Path) -> None:
        db = self._pointer_db(tmp_path)
        secret = "plan-info-pointer-secret"  # nosec B105

        explained = mloda.explain(
            [Feature("PlanInfoPointerConsumer", options={"SqliteFG": {"sqlite": db, "password": secret}})],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({SqliteFG, PlanInfoPointerConsumer}),
        )

        steps = [s for s in explained if s.step_kind == "compute"]
        assert {s.feature_group for s in steps} == {SqliteFG, PlanInfoPointerConsumer}
        for step in steps:
            assert step.feature_set_options is not None
            assert secret not in str(step.feature_set_options)
            assert db not in str(step.feature_set_options)

        feature = Feature("PlanInfoPointerConsumer", options={"SqliteFG": {"sqlite": db, "password": secret}})
        recorder = PlanInfoOptionsRecorder("SqliteFG")
        result = mloda.run_all(
            [feature],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({SqliteFG, PlanInfoPointerConsumer}),
            function_extender={recorder},
        )

        assert len(recorder.options_text) == 2
        assert all(secret not in text and db not in text for text in recorder.options_text)
        assert result.frame_for(feature)["PlanInfoPointerConsumer"] == [1]

    def test_frame_for_tells_two_plain_dict_pointers_to_different_files_apart(self, tmp_path: Path) -> None:
        dbs = []
        for name, value in (("a", 1), ("b", 2)):
            db = str(tmp_path / f"{name}.db")
            conn = sqlite3.connect(db)
            conn.execute("CREATE TABLE t (plan_info_pointer_col INTEGER)")
            conn.execute("INSERT INTO t VALUES (?)", (value,))
            conn.commit()
            conn.close()
            dbs.append(db)
        features = [Feature("plan_info_pointer_col", options={"SqliteFG": {"sqlite": db}}) for db in dbs]

        result = mloda.run_all(
            features,
            compute_frameworks=[PythonDictFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({SqliteFG}),
        )

        assert result.frame_for(features[0])["plan_info_pointer_col"] == [1]
        assert result.frame_for(features[1])["plan_info_pointer_col"] == [2]
        for step in result.plan:
            assert all(db not in str(step.feature_set_options) for db in dbs)

    def test_a_source_group_identity_naming_no_source_is_flagged_as_fallback(self) -> None:
        pointer = {PlanInfoTypeNameIdentitySource.__name__: {"plan_info_type_name_col": [1]}}
        explained = mloda.explain(
            [Feature("plan_info_type_name_col", options=pointer)],
            compute_frameworks=[PythonDictFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({PlanInfoTypeNameIdentitySource}),
        )
        step = next(s for s in explained if s.step_kind == "compute")
        assert step.data_access_identity == "SourceMatch"
        assert step.data_access_identity_is_fallback is True


# ---------------------------------------------------------------------------
# build_plan_steps rejects unknown steps
# ---------------------------------------------------------------------------


class TestBuildPlanStepsRejectsUnknownSteps:
    """An unmapped step must be loud, not silently dropped: a plan missing a step is a lie."""

    def test_unknown_step_raises_value_error(self) -> None:
        unknown_plan: Any = [PlanInfoUnknownStep()]

        with pytest.raises(ValueError, match="PlanInfoUnknownStep"):
            build_plan_steps(unknown_plan)

    def test_unknown_step_raises_even_when_mixed_with_known_steps(self) -> None:
        session = _prepare_chained_session()
        assert session.engine is not None

        mixed_plan: Any = [*session.engine.execution_planner, PlanInfoUnknownStep()]

        with pytest.raises(ValueError):
            build_plan_steps(mixed_plan)


# ---------------------------------------------------------------------------
# Definition of done: chained aggregated feature
# ---------------------------------------------------------------------------


class TestResolvedPlanForChainedFeature:
    """DoD: requesting a chained ``*__mean_aggr`` feature exposes the concrete aggregation
    FeatureGroup implementation on the selected compute framework."""

    def test_resolved_plan_reports_source_and_aggregation_compute_steps(self) -> None:
        session = _prepare_chained_session()

        plan = session.resolved_plan()

        assert isinstance(plan, list)
        assert all(isinstance(step, PlanStep) for step in plan)

        compute_steps = [step for step in plan if step.step_kind == "compute"]
        assert len(compute_steps) == 2, f"expected two compute steps, got {[s.step_kind for s in plan]}"

        source_step, aggregation_step = compute_steps

        # The root source feature the aggregation chains off.
        assert source_step.feature_names == ("plan_info_sales",)
        assert source_step.feature_group is PlanInfoPandasSource
        assert source_step.compute_framework is PandasDataFrame

        # The concrete aggregation implementation on the selected framework.
        assert aggregation_step.feature_names == ("plan_info_sales__mean_aggr",)
        assert aggregation_step.feature_group is AggregatedFeatureGroup
        assert aggregation_step.compute_framework is PandasDataFrame

        assert aggregation_step.feature_group_name == "AggregatedFeatureGroup"
        assert aggregation_step.implementation is PandasAggregation
        assert aggregation_step.implementation_path == _class_path(PandasAggregation)
        assert aggregation_step.compute_framework_name == "PandasDataFrame"

        assert all(step.specialized_from == () for step in plan)

    def test_compute_steps_carry_no_source_or_join_fields(self) -> None:
        """source_* and join_type are transform/join specific and stay None on compute steps."""
        plan = _prepare_chained_session().resolved_plan()

        for step in (step for step in plan if step.step_kind == "compute"):
            assert step.source_feature_group is None
            assert step.source_compute_framework is None
            assert step.join_type is None

    def test_feature_names_are_strings_and_sorted(self) -> None:
        """feature_names mirrors FeatureSet.get_all_names(): a sorted tuple of strings.

        Requested as ["plan_info_sales", "plan_info_price"], reported sorted.
        """
        session = mloda.prepare(
            ["plan_info_sales", "plan_info_price"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_AGGREGATION_PLUGINS,
        )

        plan = session.resolved_plan()
        source_steps = [step for step in plan if step.feature_group is PlanInfoPandasSource]
        assert len(source_steps) == 1

        names = source_steps[0].feature_names
        assert isinstance(names, tuple)
        assert all(isinstance(name, str) for name in names)
        assert names == ("plan_info_price", "plan_info_sales")
        assert list(names) == sorted(names)

    def test_plan_is_in_dependency_order(self) -> None:
        """Every step comes after the steps it needs; independent steps are sorted by content."""
        plan = _prepare_chained_session().resolved_plan()

        groups = [step.feature_group for step in plan if step.step_kind == "compute"]
        assert groups.index(PlanInfoPandasSource) < groups.index(AggregatedFeatureGroup)


# ---------------------------------------------------------------------------
# resolved_plan() before and after run()
# ---------------------------------------------------------------------------


class TestResolvedPlanBeforeAndAfterRun:
    def test_resolved_plan_available_after_prepare_without_running(self) -> None:
        session = _prepare_chained_session()

        plan = session.resolved_plan()

        assert len(plan) > 0

    def test_resolved_plan_is_unchanged_by_run(self) -> None:
        session = _prepare_chained_session()

        before_run = session.resolved_plan()
        results = session.run()
        after_run = session.resolved_plan()

        assert after_run == before_run

        # Sanity check that the session really did execute.
        assert len(results) == 1
        assert "plan_info_sales__mean_aggr" in results[0].columns

    def test_resolved_plan_matches_the_plan_that_actually_executed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The reported plan must be the plan that ran.

        ``resolved_plan()`` reads the engine's planner, while ``Engine.compute`` deep-copies that
        planner before executing. Comparing against the runner's copy is what proves the reported
        records describe the executed steps, not a plan that was silently rewritten on the way in.
        """
        runners = record_runners(monkeypatch)
        session = _prepare_chained_session()

        session.run()

        executed_plan = build_plan_steps(runners[0].execution_planner)

        assert executed_plan == session.resolved_plan()

    def test_join_plan_matches_the_plan_that_actually_executed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Same claim on a plan that contains a join step."""
        runners = record_runners(monkeypatch)
        session = _prepare_single_framework_join_session()

        session.run()

        executed_plan = build_plan_steps(runners[0].execution_planner, runners[0].execution_planner.resolved_join_plan)

        assert executed_plan == session.resolved_plan()


# ---------------------------------------------------------------------------
# explain()
# ---------------------------------------------------------------------------


class TestExplain:
    def test_explain_matches_prepare_resolved_plan(self) -> None:
        explained = mlodaAPI.explain(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_AGGREGATION_PLUGINS,
        )
        prepared = _prepare_chained_session().resolved_plan()

        assert explained == prepared

    def test_explain_matches_prepare_resolved_plan_for_a_join_request(self) -> None:
        """The order is dependency order with independent steps sorted by content, so two sessions match."""
        explained = mlodaAPI.explain(
            ["PlanInfoCrossConsumer"],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            links={_cross_link()},
            plugin_collector=_CROSS_JOIN_PLUGINS,
        )
        prepared = _prepare_cross_framework_join_session().resolved_plan()

        assert [step for step in explained if step.step_kind == "join"], "the fixture must plan a join"
        assert explained == prepared

    def test_pinned_steps_report_pinned_and_free_steps_report_a_reason(self) -> None:
        pinned = mlodaAPI.explain(
            [Feature("plan_info_any_framework_value", compute_framework="PyArrowTable")],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=_ANY_FRAMEWORK_PLUGINS,
        )
        assert [step.compute_framework_reason for step in pinned] == ["pinned"]

        free = mlodaAPI.explain(
            ["plan_info_any_framework_value"],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=_ANY_FRAMEWORK_PLUGINS,
        )
        assert [step.compute_framework_reason for step in free] == ["your list order"]

    def test_a_cross_framework_join_plan_is_in_dependency_order(self) -> None:
        cross = mlodaAPI.explain(
            ["PlanInfoCrossConsumer"],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            links={_cross_link()},
            plugin_collector=_CROSS_JOIN_PLUGINS,
        )
        kinds = [step.step_kind for step in cross]
        consumer = max(i for i, step in enumerate(cross) if step.feature_group is PlanInfoCrossConsumer)
        sources = [
            i
            for i, step in enumerate(cross)
            if step.feature_group in (PlanInfoCrossLeftPandas, PlanInfoCrossRightArrow) and step.step_kind == "compute"
        ]
        assert len(sources) == 2
        for i, kind in enumerate(kinds):
            if kind in ("join", "transform"):
                assert i > min(sources)
                assert i < consumer
        assert all(i < consumer for i in sources)
        assert all(i < kinds.index("join") for i in sources)

    def test_independent_steps_are_ordered_the_same_whichever_pin_is_requested_first(self) -> None:
        def independent(first: str, second: str) -> list[tuple[str | None, str | None]]:
            steps = mlodaAPI.explain(
                [
                    Feature("plan_info_any_framework_value", compute_framework=first),
                    Feature("plan_info_any_framework_value", compute_framework=second),
                ],
                compute_frameworks=[PandasDataFrame, PyArrowTable],
                plugin_collector=_ANY_FRAMEWORK_PLUGINS,
            )
            return [(step.compute_framework_name, step.compute_framework_reason) for step in steps]

        assert independent("PandasDataFrame", "PyArrowTable") == independent("PyArrowTable", "PandasDataFrame")

    def test_explain_returns_plan_steps(self) -> None:
        explained = mlodaAPI.explain(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_AGGREGATION_PLUGINS,
        )

        assert isinstance(explained, list)
        assert all(isinstance(step, PlanStep) for step in explained)
        assert [step.feature_group for step in explained] == [PlanInfoPandasSource, AggregatedFeatureGroup]

    def test_explain_reports_the_parent_a_subclass_winner_replaced(self) -> None:
        explained = mlodaAPI.explain(
            ["plan_info_specialized_value"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_SPECIALIZED_PLUGINS,
        )

        compute_steps = [step for step in explained if step.step_kind == "compute"]
        assert len(compute_steps) == 1
        assert compute_steps[0].feature_group is PlanInfoChildSource
        assert compute_steps[0].specialized_from == (PlanInfoParentSource,)

    @pytest.mark.parametrize(
        "consumers",
        [
            pytest.param(["PlanInfoScopedSpecializedConsumer", "PlanInfoPlainSpecializedConsumer"], id="scoped_first"),
            pytest.param(["PlanInfoPlainSpecializedConsumer", "PlanInfoScopedSpecializedConsumer"], id="plain_first"),
        ],
    )
    def test_merged_input_features_keep_specialized_from_in_either_request_order(
        self, consumers: list[Feature | str]
    ) -> None:
        explained = mlodaAPI.explain(
            consumers,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_SPECIALIZED_PLUGINS,
        )

        source_steps = [step for step in explained if step.feature_group is PlanInfoChildSource]
        assert len(source_steps) == 1
        assert source_steps[0].specialized_from == (PlanInfoParentSource,)

    def test_explain_does_not_execute_the_plan(self) -> None:
        """PlanInfoNeverExecutes.calculate_feature raises. explain() must still succeed."""
        explained = mlodaAPI.explain(
            ["plan_info_never_executed"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_NEVER_EXECUTES_PLUGINS,
        )

        assert len(explained) == 1
        assert explained[0].feature_group is PlanInfoNeverExecutes
        assert explained[0].feature_names == ("plan_info_never_executed",)

    def test_explain_is_reachable_from_the_mloda_alias(self) -> None:
        explained = mloda.explain(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_AGGREGATION_PLUGINS,
        )

        assert all(isinstance(step, PlanStep) for step in explained)

    def test_explain_takes_only_features_positionally(self) -> None:
        """Everything after ``features`` is keyword-only.

        ``run_all`` and ``explain`` have different parameter orders (``run_all``'s 5th positional
        is ``parallelization_modes``, ``explain``'s would be ``global_filter``). A caller who
        reshapes a ``run_all`` call into an ``explain`` call must get a TypeError, not a plan
        silently built from misassigned arguments.
        """
        # Typed as Any on purpose: the point is the runtime signature, not what mypy allows.
        explain: Any = mlodaAPI.explain

        with pytest.raises(TypeError):
            explain(_CHAINED_FEATURES, {PandasDataFrame})

    def test_explain_still_accepts_its_parameters_by_keyword(self) -> None:
        explained = mlodaAPI.explain(
            _CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_AGGREGATION_PLUGINS,
        )

        assert len(explained) == 2


# ---------------------------------------------------------------------------
# plan lock
# ---------------------------------------------------------------------------


def _class_path(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _explain_any_framework(frameworks: list[type[ComputeFramework]]) -> list[PlanStep]:
    return mloda.explain(
        ["plan_info_any_framework_value"],
        compute_frameworks=frameworks,
        plugin_collector=_ANY_FRAMEWORK_PLUGINS,
    )


def _explain_nested_options_twice() -> list[PlanStep]:
    return mloda.explain(
        [
            Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "A"}}),
            Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "mutated"}}),
        ],
        compute_frameworks=[PandasDataFrame],
        plugin_collector=_NESTED_OPTIONS_PLUGINS,
    )


def _explain_any_framework_twice() -> list[PlanStep]:
    return mloda.explain(
        [
            Feature("plan_info_any_framework_value", compute_framework="PandasDataFrame"),
            Feature("plan_info_any_framework_value", compute_framework="PyArrowTable"),
        ],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        plugin_collector=_ANY_FRAMEWORK_PLUGINS,
    )


class TestPlanLock:
    def test_a_specialization_change_is_caught(self, tmp_path: Path) -> None:
        lock = tmp_path / "plan.lock"
        parent_only = mloda.explain(
            ["plan_info_specialized_value"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({PlanInfoParentSource}),
        )
        specialized = mloda.explain(
            ["plan_info_specialized_value"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_SPECIALIZED_PLUGINS,
        )
        write_plan_lock(parent_only, lock)

        assert [record["specialized_from"] for record in json.loads(lock.read_text())["compute"]] == [[]]
        assert json.loads(_lock_text(specialized))["compute"][0]["specialized_from"] == [
            _class_path(PlanInfoParentSource)
        ]

        with pytest.raises(PlanLockMismatchError) as excinfo:
            check_plan_lock(specialized, lock)

        assert "PlanInfoChildSource" in str(excinfo.value)
        assert "PlanInfoParentSource" in str(excinfo.value)

    def test_a_framework_tie_break_change_is_caught(self, tmp_path: Path) -> None:
        lock = tmp_path / "plan.lock"
        write_plan_lock(_explain_any_framework([PyArrowTable]), lock)

        both = _explain_any_framework([PandasDataFrame, PyArrowTable])
        assert [step.compute_framework for step in both] == [PandasDataFrame], "the tie-break must pick pandas"

        with pytest.raises(PlanLockMismatchError, match="PandasDataFrame"):
            check_plan_lock(both, lock)

    @pytest.mark.parametrize("kind", ["join", "transform"])
    def test_a_join_or_transform_framework_swap_is_caught(self, tmp_path: Path, kind: str) -> None:
        lock = tmp_path / "plan.lock"
        plan = _prepare_cross_framework_join_session().resolved_plan()
        write_plan_lock(plan, lock)
        swapped = [
            dataclasses.replace(step, compute_framework=PyArrowTable) if step.step_kind == kind else step
            for step in plan
        ]
        assert swapped != plan

        with pytest.raises(PlanLockMismatchError):
            check_plan_lock(swapped, lock)

    def test_a_fresh_session_of_the_same_request_passes(self, tmp_path: Path) -> None:
        lock = tmp_path / "plan.lock"
        first = _prepare_cross_framework_join_session().resolved_plan()
        second = _prepare_cross_framework_join_session().resolved_plan()
        write_plan_lock(first, lock)

        first_token = next(step.join_token for step in first if step.step_kind == "join")
        second_token = next(step.join_token for step in second if step.step_kind == "join")
        assert first_token != second_token

        check_plan_lock(second, lock)

        assert plan_structure_hash(first) == plan_structure_hash(second)
        assert plan_content_hash(first) == plan_content_hash(second)

    @pytest.mark.parametrize(
        ("explain_plan", "differing_key"),
        [
            pytest.param(_explain_nested_options_twice, None, id="options"),
            pytest.param(_explain_any_framework_twice, "compute_framework", id="framework"),
        ],
    )
    def test_duplicate_steps_keep_one_record_each(
        self, tmp_path: Path, explain_plan: Callable[[], list[PlanStep]], differing_key: str | None
    ) -> None:
        lock = tmp_path / "plan.lock"
        plan = explain_plan()
        write_plan_lock(plan, lock)

        records = json.loads(lock.read_text())["compute"]
        assert len(records) == 2
        assert sorted(r["twin_ordinal"] for r in records) == ["1 of 2", "2 of 2"]
        if differing_key is not None:
            assert records[0][differing_key] != records[1][differing_key]

        check_plan_lock(explain_plan(), lock)

    # Fresh interpreters are slow, so this needs more than the suite-wide timeout.
    @pytest.mark.timeout(60)
    def test_plan_lock_text_is_stable_across_hash_seeds(self) -> None:
        outputs = run_probes(_PLAN_LOCK_PROBE, 0, seeds=[0, 1, 2])

        assert len(outputs) == 3
        assert outputs[0] == outputs[1] == outputs[2]

        order = json.loads(outputs[0]["order"])
        assert [row[3] for row in order if row[0] == "compute" and row[2] in ("PandasDataFrame", "PyArrowTable")]
        assert all(row[3] is not None for row in order if row[0] == "compute")
        assert [row for row in order if row[1] == "LockProbeAnyFramework"] == sorted(
            row for row in order if row[1] == "LockProbeAnyFramework"
        )
        assert {row[3] for row in order if row[1] == "LockProbeAnyFramework"} == {"pinned"}

        twin_keys = json.loads(outputs[0]["twin_keys"])
        assert twin_keys
        assert all(isinstance(row[3], str) and len(row[3]) == 12 for row in twin_keys)
        assert all(set(row[3]) <= set("0123456789abcdef") for row in twin_keys)
        any_rows = [row for row in twin_keys if row[0] == "LockProbeAnyFramework"]
        assert len(any_rows) == 3
        pandas_keys = [row[3] for row in any_rows if row[1] == "PandasDataFrame"]
        assert len(pandas_keys) == 2
        assert len(set(pandas_keys)) == 2
        arrow_key = next(row[3] for row in any_rows if row[1] == "PyArrowTable")
        assert arrow_key in pandas_keys

        content = json.loads(outputs[0]["lock"])
        assert len(content["compute"]) > 1
        assert len(content["joins"]) >= 1
        assert len(content["transforms"]) >= 1
        consumer_edges = [
            record["input_feature_edges"]
            for record in content["compute"]
            if "LockProbeConsumer" in record["input_feature_edges"]
        ]
        assert consumer_edges
        assert consumer_edges[0]["LockProbeConsumer"] == ["lock_probe_left_val", "lock_probe_right_val"]
        assert all(record["join_keys"] == ["lock_probe_jid=lock_probe_jid"] for record in content["joins"])
        for record in content["compute"]:
            is_any = record["feature_group"].endswith(":LockProbeAnyFramework")
            assert ("twin_ordinal" in record) == is_any
        ordinals = sorted(r["twin_ordinal"] for r in content["compute"] if "twin_ordinal" in r)
        assert ordinals == ["1 of 3", "2 of 3", "3 of 3"]

        assert outputs[0]["structure_hash"] != "None"
        assert outputs[0]["structure_hash"] == outputs[0]["expected_structure_hash"]

        assert outputs[0]["content_hash"] != "None"
        assert outputs[0]["content_hash"] == outputs[0]["expected_content_hash"]
        assert outputs[0]["content_hash"] != outputs[0]["structure_hash"]
        assert outputs[0]["content_hash"] != outputs[0]["changed_context_hash"]
        assert len({output["content_hash"] for output in outputs}) == 1
        assert len({output["plan_content_hash"] for output in outputs}) == 1


# ---------------------------------------------------------------------------
# transform and join step mapping
# ---------------------------------------------------------------------------


class LeaveSqliteRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_src"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"leave_src": [1, 2, 3]}


class LeaveDictRoot(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_dict_src"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"leave_dict_src": [1, 2, 3]}


class LeaveDictConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        handle = options.get("src_handle")
        return {Feature("leave_src", options={"connection_handle": handle} if handle else {})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_out"}


class LeaveSqliteConsumer(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("leave_dict_src")}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_sql_out"}


class LeaveSqliteChain(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        handle = options.get("src_handle")
        return {Feature("leave_src", options={"connection_handle": handle} if handle else {})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_chain_out"}


class LeaveDictOverChain(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("leave_chain_out", options={"src_handle": options.get("src_handle")})}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_over_chain_out"}


class LeaveMarkerRoot(FeatureGroup):
    """SQLite root; the caller pins the connection that holds the marker table."""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {SqliteFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"leave_marker_src": [1, 2, 3]}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"leave_marker_src"}


def requested_plan(
    feature: Feature,
    groups: set[type[FeatureGroup]],
    frameworks: list[type[ComputeFramework]],
    dac: DataAccessCollection,
) -> list[PlanStep]:
    return mloda.explain(
        [feature],
        compute_frameworks=frameworks,
        plugin_collector=PluginCollector.enabled_feature_groups(groups),
        data_access_collection=dac,
    )


def _computes(plan: list[PlanStep]) -> list[PlanStep]:
    return [s for s in plan if s.step_kind == "compute"]


def marker_plan(
    marker_first: bool, in_context: bool = False, extra_context: dict[str, Any] | None = None
) -> list[PlanStep]:
    marked = sqlite3.connect(":memory:")
    marked.execute("CREATE TABLE marker (x INTEGER)")
    plain = sqlite3.connect(":memory:")
    try:
        conns = [marked, plain] if marker_first else [plain, marked]
        dac = DataAccessCollection(connections=conns)
        handle = next(h for h, c in dac.connections.items() if c is marked)
        return requested_plan(
            Feature(
                "leave_marker_src",
                options=Options(context={"connection_handle": handle, **(extra_context or {})})
                if in_context
                else {"connection_handle": handle},
            ),
            {LeaveMarkerRoot},
            [SqliteFramework],
            dac,
        )
    finally:
        marked.close()
        plain.close()


def forwarded_handle_plan() -> list[PlanStep]:
    """A PythonDict root feeding a SQLite consumer that names the handle; the root never declares it."""
    conn = sqlite3.connect(":memory:")
    try:
        return mloda.explain(
            [Feature("leave_sql_out", options={"connection_handle": "mine"})],
            compute_frameworks=[PythonDictFramework, SqliteFramework],
            plugin_collector=PluginCollector.enabled_feature_groups({LeaveDictRoot, LeaveSqliteConsumer}),
            data_access_collection=DataAccessCollection(connections={"mine": conn}),
        )
    finally:
        conn.close()


def leave_plan(*, auto: bool = False, handle: str | None = None, dict_root: bool = False) -> list[PlanStep]:
    """Plan a SQLite root feeding a PythonDict consumer (or a PythonDict root) with the connection chosen by the args.

    ``handle`` names the connection; ``auto`` selects the handle the DAC gave a bare connection; neither leaves
    it implicit. The consumer never names a handle (a PythonDict hop into one would raise); its input does.
    """
    conn = sqlite3.connect(":memory:")
    try:
        dac = DataAccessCollection({conn})
        chosen: str | None = None
        if handle is not None:
            dac = DataAccessCollection(connections={handle: conn})
            chosen = handle
        elif auto:
            chosen = next(iter(dac.connections))
        if dict_root:
            feature = Feature("leave_dict_src", options={"connection_handle": chosen} if chosen else {})
        else:
            feature = Feature("leave_out", options={"src_handle": chosen} if chosen else {})
        return mloda.explain(
            [feature],
            compute_frameworks=[PythonDictFramework, SqliteFramework],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {LeaveSqliteRoot, LeaveDictRoot, LeaveDictConsumer}
            ),
            data_access_collection=dac,
        )
    finally:
        conn.close()


class TestTransformStepMapping:
    """A PyArrow source feeding the pandas aggregation group produces a transform step."""

    def test_transform_step_maps_from_and_to_group_and_framework(self) -> None:
        session = mloda.prepare(
            [Feature("plan_info_arrow_sales__mean_aggr", implementation=PandasAggregation)],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=_TRANSFORM_PLUGINS,
        )

        plan = session.resolved_plan()

        transform_steps = [step for step in plan if step.step_kind == "transform"]
        assert len(transform_steps) == 1, f"expected one transform step, got {[s.step_kind for s in plan]}"

        transform = transform_steps[0]

        # transform: feature_group/compute_framework are the destination, source_* the origin.
        assert transform.feature_names == ()
        assert transform.feature_group is AggregatedFeatureGroup
        assert transform.compute_framework is PandasDataFrame
        assert transform.source_feature_group is PlanInfoArrowSource
        assert transform.source_compute_framework is PyArrowTable
        assert transform.join_type is None

        assert transform.source_feature_group_name == "PlanInfoArrowSource"
        assert transform.source_compute_framework_name == "PyArrowTable"
        assert plan[-1].step_kind == "compute"
        assert plan[-1].implementation is PandasAggregation

    def test_a_real_requested_result_conversion_is_marked_and_a_plain_pyarrow_compute_is_not(self) -> None:
        def compute_step(**options: Any) -> PlanStep:
            plan = mloda.explain(
                ["plan_info_arrow_sales"],
                compute_frameworks=[PandasDataFrame, PyArrowTable],
                plugin_collector=_TRANSFORM_PLUGINS,
                **options,
            )
            (step,) = [s for s in plan if s.step_kind == "compute"]
            assert step.compute_framework is PyArrowTable
            return step

        assert compute_step(output_framework=PandasDataFrame).potential_nan_null_loss is True
        assert compute_step().potential_nan_null_loss is False

    @pytest.mark.parametrize(
        ("kind", "framework", "source", "result", "neutral", "expected"),
        [
            ("transform", PandasDataFrame, PyArrowTable, None, False, True),
            ("transform", SqliteFramework, PyArrowTable, None, False, True),
            ("transform", PandasDataFrame, PolarsDataFrame, None, False, True),
            ("transform", SqliteFramework, PandasDataFrame, None, False, False),
            ("transform", PandasDataFrame, SqliteFramework, None, False, False),
            ("transform", PyArrowTable, PandasDataFrame, None, False, False),
            ("transform", _TruthyNanFramework, PyArrowTable, None, False, True),
            ("transform", PandasDataFrame, PandasDataFrame, None, False, False),
            ("transform", PyArrowTable, PyArrowTable, None, False, False),
            ("compute", PyArrowTable, None, PandasDataFrame, False, True),
            ("compute", PyArrowTable, None, SqliteFramework, False, True),
            ("compute", PandasDataFrame, None, PyArrowTable, False, False),
            ("compute", PandasDataFrame, None, PandasDataFrame, False, False),
            ("compute", SqliteFramework, None, PandasDataFrame, False, False),
            ("compute", PandasDataFrame, None, None, False, False),
            ("compute", PandasDataFrame, None, None, True, False),
            ("compute", SqliteFramework, None, None, True, False),
            ("compute", PyArrowTable, None, None, True, False),
            ("join", PandasDataFrame, PyArrowTable, None, False, False),
            ("join", PyArrowTable, PandasDataFrame, None, False, False),
            ("join", SqliteFramework, PyArrowTable, None, False, False),
        ],
    )
    def test_potential_nan_null_loss_follows_the_framework_pair(
        self,
        kind: Literal["compute", "join", "transform"],
        framework: type[ComputeFramework],
        source: type[ComputeFramework] | None,
        result: type[ComputeFramework] | None,
        neutral: bool,
        expected: bool,
    ) -> None:
        step = PlanStep(
            step_kind=kind,
            feature_names=(),
            feature_group=None,
            compute_framework=framework,
            source_feature_group=None,
            source_compute_framework=source,
            result_framework=result,
            _neutral=neutral,
        )

        assert step.potential_nan_null_loss is expected

    def test_transform_step_sits_between_its_compute_steps(self) -> None:
        session = mloda.prepare(
            [Feature("plan_info_arrow_sales__mean_aggr", implementation=PandasAggregation)],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=_TRANSFORM_PLUGINS,
        )

        kinds = [step.step_kind for step in session.resolved_plan()]

        assert kinds == ["compute", "transform", "compute"]


class TestLeavesConnection:
    """PlanStep.leaves_connection names the handle whose connection the rows leave."""

    def test_a_plan_with_no_explicit_handle_leaves_no_connection(self) -> None:
        plan = leave_plan()

        assert "transform" in [s.step_kind for s in plan]
        assert len(plan) >= 3
        assert [s.leaves_connection for s in plan] == [None] * len(plan)

    def test_a_root_read_away_from_its_named_connection_records_the_handle(self) -> None:
        plan = leave_plan(handle="mine", dict_root=True)

        computes = [s for s in plan if s.step_kind == "compute"]
        assert [s.compute_framework for s in computes] == [PythonDictFramework]
        assert computes[0].leaves_connection == "mine"

    def test_a_transform_out_of_a_named_connection_records_the_handle(self) -> None:
        plan = leave_plan(handle="mine")

        transforms = [s for s in plan if s.step_kind == "transform"]
        assert [(s.source_compute_framework, s.compute_framework) for s in transforms] == [
            (SqliteFramework, PythonDictFramework)
        ]
        assert transforms[0].leaves_connection == "mine"

    def test_a_transform_out_of_a_python_dict_root_records_none_never_the_string_none(self) -> None:
        plan = forwarded_handle_plan()

        transforms = [s for s in plan if s.step_kind == "transform"]
        assert [(s.source_compute_framework, s.compute_framework) for s in transforms] == [
            (PythonDictFramework, SqliteFramework)
        ]
        assert transforms[0].leaves_connection is None
        assert "None" not in [s.leaves_connection for s in plan]

    def test_a_root_given_its_handle_by_a_consumer_records_none(self) -> None:
        plan = forwarded_handle_plan()

        roots = [s for s in plan if s.step_kind == "compute" and s.compute_framework is PythonDictFramework]
        assert len(roots) == 1
        assert roots[0].leaves_connection is None

    def test_a_connection_feature_on_a_python_dict_root_records_the_unnamed_token(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            plan = mloda.explain(
                [Feature("leave_dict_src", connection=conn)],
                compute_frameworks=[PythonDictFramework, SqliteFramework],
                plugin_collector=PluginCollector.enabled_feature_groups({LeaveDictRoot}),
            )
        finally:
            conn.close()
        computes = [s for s in plan if s.step_kind == "compute"]
        assert [s.leaves_connection for s in computes] == ["<unnamed>"]

    def test_an_auto_named_connection_records_the_unnamed_token(self, tmp_path: Path) -> None:
        plan = leave_plan(auto=True)

        transforms = [s for s in plan if s.step_kind == "transform"]
        assert [s.leaves_connection for s in transforms] == ["<unnamed>"]
        assert "_auto_connection_" not in _lock_text(plan)

        lock = tmp_path / "plan.lock"
        write_plan_lock(plan, lock)
        text = lock.read_text(encoding="utf-8")
        assert "_auto_connection_" not in text
        assert json.loads(text)["transforms"][0]["leaves_connection"] == "<unnamed>"

    def test_leaves_connection_is_recorded_on_compute_and_transform_records_and_a_change_fails_check(
        self, tmp_path: Path
    ) -> None:
        base = leave_plan(handle="mine")

        def variant(compute: str | None, transform: str | None) -> list[PlanStep]:
            leaves = {"compute": compute, "transform": transform}
            return [
                dataclasses.replace(s, leaves_connection=leaves[s.step_kind]) if s.step_kind in leaves else s
                for s in base
            ]

        lock = tmp_path / "plan.lock"
        plan = variant("mine", "mine")
        write_plan_lock(plan, lock)

        content = json.loads(lock.read_text(encoding="utf-8"))
        assert content["compute"] and all(r["leaves_connection"] == "mine" for r in content["compute"])
        assert content["transforms"][0]["leaves_connection"] == "mine"
        check_plan_lock(plan, lock)
        with pytest.raises(PlanLockMismatchError):
            check_plan_lock(variant("other", "mine"), lock)
        with pytest.raises(PlanLockMismatchError):
            check_plan_lock(variant("mine", None), lock)


class TestLeavesConnectionOnImplicitConsumerTransform:
    def test_a_transform_out_of_an_implicit_consumer_of_an_explicit_root_records_the_handle(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            plan = requested_plan(
                Feature("leave_over_chain_out", options={"src_handle": "mine"}),
                {LeaveSqliteRoot, LeaveSqliteChain, LeaveDictOverChain},
                [SqliteFramework, PythonDictFramework],
                DataAccessCollection(connections={"mine": conn}),
            )
        finally:
            conn.close()

        transforms = [s for s in plan if s.step_kind == "transform"]
        assert [s.source_feature_group for s in transforms] == [LeaveSqliteChain]
        assert [s.leaves_connection for s in transforms] == ["mine"]


class TestLeavesConnectionOnResult:
    """A requested step records the handle when its result leaves the connection's framework."""

    @staticmethod
    def _root_plan(handle: str | None, output_framework: type[ComputeFramework] | None = None) -> list[PlanStep]:
        conn = sqlite3.connect(":memory:")
        try:
            dac = DataAccessCollection(connections={handle: conn}) if handle else DataAccessCollection({conn})
            chosen = handle or next(iter(dac.connections))
            options = {"connection_handle": chosen} if handle or output_framework is None else {}
            return mloda.explain(
                [Feature("leave_src", options=options)],
                compute_frameworks=[SqliteFramework, PythonDictFramework],
                plugin_collector=PluginCollector.enabled_feature_groups({LeaveSqliteRoot}),
                data_access_collection=dac,
                output_framework=output_framework,
            )
        finally:
            conn.close()

    def test_a_requested_root_converted_to_the_result_framework_records_the_handle(self) -> None:
        computes = _computes(self._root_plan("mine"))

        assert [s.result_framework for s in computes] == [PyArrowTable]
        assert [s.leaves_connection for s in computes] == ["mine"]

    def test_a_result_framework_equal_to_the_compute_framework_records_none(self) -> None:
        computes = _computes(self._root_plan("mine", output_framework=SqliteFramework))

        assert [s.leaves_connection for s in computes] == [None]

    def test_an_output_framework_off_the_connection_records_the_handle(self) -> None:
        computes = _computes(self._root_plan("mine", output_framework=PythonDictFramework))

        assert [s.leaves_connection for s in computes] == ["mine"]

    def test_an_auto_handle_result_conversion_records_the_unnamed_token(self) -> None:
        computes = _computes(self._root_plan(None))

        assert [s.leaves_connection for s in computes] == ["<unnamed>"]

    def test_an_implicit_single_match_with_no_explicit_ancestor_records_none(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            plan = requested_plan(
                Feature("leave_src"),
                {LeaveSqliteRoot},
                [SqliteFramework, PythonDictFramework],
                DataAccessCollection({conn}),
            )
        finally:
            conn.close()

        assert [s.leaves_connection for s in _computes(plan)] == [None]

    def test_an_implicit_consumer_of_an_explicit_root_lives_on_its_handle(self) -> None:
        conn = sqlite3.connect(":memory:")
        try:
            plan = requested_plan(
                Feature("leave_chain_out", options={"src_handle": "mine"}),
                {LeaveSqliteRoot, LeaveSqliteChain},
                [SqliteFramework, PythonDictFramework],
                DataAccessCollection(connections={"mine": conn}),
            )
        finally:
            conn.close()

        requested = [s for s in plan if s.step_kind == "compute" and s.requested_feature_names]
        assert [s.feature_group for s in requested] == [LeaveSqliteChain]
        assert [s.leaves_connection for s in requested] == ["mine"]


def test_a_default_plan_reports_the_framework_a_neutral_source_loads_natively() -> None:
    plan = mloda.explain(
        [Feature("toyfmt_plan_nat")],
        plugin_collector=PluginCollector.enabled_feature_groups({ToyBoundedNeutralDictFG}),
        data_access_collection=toy_dac(h1={"toyfmt_plan_nat": [1]}),
    )
    step = next(s for s in plan if s.step_kind == "compute")

    assert step.compute_framework is PythonDictFramework
    assert step.compute_framework_reason == "loads natively"


class DuckSourceOpFG(OperationFeatureGroup):
    """Reads plan_duck_col; served by identical DuckDB and PyArrow implementations."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) == "plan_duck_col__duckop"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("plan_duck_col", options={"connection_handle": "mine"})}


class DuckSourceOpDuckDB(Implementation[DuckSourceOpFG]):
    feature_group = DuckSourceOpFG
    compute_framework = DuckDBFramework

    @classmethod
    def calculate(
        cls, group: type[DuckSourceOpFG], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return data


class DuckSourceOpPyArrow(Implementation[DuckSourceOpFG]):
    feature_group = DuckSourceOpFG
    compute_framework = PyArrowTable

    @classmethod
    def calculate(
        cls, group: type[DuckSourceOpFG], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return data


class TestLeavesConnectionOnDuckdbSource:
    """A requested DuckdbFG column records its handle where its rows leave the connection."""

    def test_a_consumer_with_matching_implementations_stays_on_duckdb_ahead_of_list_order(self) -> None:
        from mloda_plugins.feature_group.input_data.db_sources.duckdb_fg import DuckdbFG

        duckdb = pytest.importorskip("duckdb")
        conn = duckdb.connect()
        try:
            conn.execute("CREATE TABLE plan_duck (plan_duck_col INTEGER)")
            plan = requested_plan(
                Feature("plan_duck_col__duckop", options={"connection_handle": "mine"}),
                {DuckdbFG, DuckSourceOpFG},
                [PyArrowTable, DuckDBFramework],
                DataAccessCollection(connections={"mine": conn}),
            )
        finally:
            conn.close()
        steps = {s.feature_group: s for s in plan if s.step_kind == "compute"}

        assert steps[DuckSourceOpFG].compute_framework is DuckDBFramework
        assert "reads in place" in (steps[DuckSourceOpFG].compute_framework_reason or "")
        assert steps[DuckSourceOpFG].leaves_connection == "mine"
        assert steps[DuckdbFG].leaves_connection is None

    def test_with_two_connections_a_consumer_naming_no_handle_records_its_parents_handle(self) -> None:
        from mloda_plugins.feature_group.input_data.db_sources.duckdb_fg import DuckdbFG

        duckdb = pytest.importorskip("duckdb")
        mine, other = duckdb.connect(), duckdb.connect()
        try:
            mine.execute("CREATE TABLE plan_duck (plan_duck_col INTEGER)")
            plan = requested_plan(
                Feature("plan_duck_col__duckop"),
                {DuckdbFG, DuckSourceOpFG},
                [PyArrowTable, DuckDBFramework],
                DataAccessCollection(connections={"mine": mine, "other": other}),
            )
        finally:
            mine.close()
            other.close()
        steps = {s.feature_group: s for s in plan if s.step_kind == "compute"}

        assert steps[DuckSourceOpFG].compute_framework is DuckDBFramework
        assert steps[DuckSourceOpFG].leaves_connection == "mine"

    def test_two_handles_on_one_connection_record_none_when_no_rows_leave(self) -> None:
        from mloda_plugins.feature_group.input_data.db_sources.duckdb_fg import DuckdbFG

        duckdb = pytest.importorskip("duckdb")
        conn = duckdb.connect()
        try:
            conn.execute("CREATE TABLE plan_duck (plan_duck_col INTEGER)")
            plan = mloda.explain(
                [Feature("plan_duck_col", options={"connection_handle": "b"})],
                compute_frameworks=[DuckDBFramework],
                plugin_collector=PluginCollector.enabled_feature_groups({DuckdbFG}),
                data_access_collection=DataAccessCollection(connections={"a": conn, "b": conn}),
                output_framework=DuckDBFramework,
            )
        finally:
            conn.close()

        assert [s.leaves_connection for s in _computes(plan)] == [None]

    @staticmethod
    def _duck_plan(pinned: str | None) -> list[PlanStep]:
        from mloda_plugins.feature_group.input_data.db_sources.duckdb_fg import DuckdbFG

        duckdb = pytest.importorskip("duckdb")
        conn = duckdb.connect()
        try:
            conn.execute("CREATE TABLE plan_duck (plan_duck_col INTEGER)")
            plan = requested_plan(
                Feature("plan_duck_col", options={"connection_handle": "mine"}, compute_framework=pinned),
                {DuckdbFG},
                [DuckDBFramework, PyArrowTable],
                DataAccessCollection(connections={"mine": conn}),
            )
        finally:
            conn.close()
        return _computes(plan)

    def test_on_duckdb_the_final_conversion_records_the_handle(self) -> None:
        computes = self._duck_plan(None)

        assert [(s.compute_framework, s.result_framework) for s in computes] == [(DuckDBFramework, PyArrowTable)]
        assert [s.leaves_connection for s in computes] == ["mine"]

    def test_pinned_to_pyarrow_the_read_records_the_handle(self) -> None:
        computes = self._duck_plan("PyArrowTable")

        assert [s.compute_framework for s in computes] == [PyArrowTable]
        assert [s.leaves_connection for s in computes] == ["mine"]


class TestAutoHandleContentHash:
    """An auto connection handle is collection-order noise: the content hash renders it as <unnamed>."""

    def test_the_content_hash_and_step_order_ignore_the_collection_order(self) -> None:
        first = marker_plan(marker_first=True)
        second = marker_plan(marker_first=False)

        assert plan_content_hash(first) == plan_content_hash(second)
        assert [(s.step_kind, s.feature_names) for s in first] == [(s.step_kind, s.feature_names) for s in second]

    def test_a_handle_held_in_context_hashes_as_unnamed_whatever_the_collection_order(self) -> None:
        first = marker_plan(marker_first=True, in_context=True)
        second = marker_plan(marker_first=False, in_context=True)

        assert plan_content_hash(first) == plan_content_hash(second)
        assert plan_content_hash(first) != plan_content_hash(
            marker_plan(marker_first=True, in_context=True, extra_context={"marker_extra": 1})
        )

    def test_explain_keeps_the_real_handle_in_the_step_options(self) -> None:
        plan = marker_plan(marker_first=True)

        options = [s.feature_set_options for s in plan if s.step_kind == "compute"]
        assert all(o is not None and "_auto_connection_" in str(o.get("connection_handle")) for o in options)


class TestJoinStepMapping:
    """Two linked pandas sources consumed by one feature group produce a join step."""

    def test_join_step_reports_the_linked_feature_groups_and_join_type(self) -> None:
        plan = _prepare_single_framework_join_session().resolved_plan()

        join_steps = [step for step in plan if step.step_kind == "join"]
        assert len(join_steps) == 1, f"expected one join step, got {[s.step_kind for s in plan]}"

        join = join_steps[0]

        # A join record is not blank: it names the link's declared sides and its join type.
        assert join.feature_names == ()
        assert join.feature_group is PlanInfoLeftSource
        assert join.source_feature_group is PlanInfoRightSource
        assert join.join_type == "inner"
        assert join.join_keys == ("plan_info_jid=plan_info_jid",)
        assert all(step.join_keys is None for step in plan if step.step_kind != "join")

        assert join.feature_group_name == "PlanInfoLeftSource"
        assert join.source_feature_group_name == "PlanInfoRightSource"

        # Both sides live on pandas here; the cross-framework test below is the one with teeth.
        assert join.compute_framework is PandasDataFrame
        assert join.source_compute_framework is PandasDataFrame

    def test_join_plan_contains_both_sources_and_the_consumer(self) -> None:
        plan = _prepare_single_framework_join_session().resolved_plan()

        compute_groups = {step.feature_group for step in plan if step.step_kind == "compute"}
        assert compute_groups == {PlanInfoLeftSource, PlanInfoRightSource, PlanInfoJoinConsumer}

        # The join must be planned before the consumer that depends on it.
        kinds = [step.step_kind for step in plan]
        last_compute = len(kinds) - 1 - kinds[::-1].index("compute")
        assert kinds.index("join") < last_compute


class TestCrossFrameworkJoinStepMapping:
    """The join sides live on different frameworks, so left/right cannot be confused.

    ``ExecutionPlan.decide_link_joins`` picks the merge destination, which may be the link's declared right
    side. The record's frameworks are therefore the destination and the merged-in source, while
    ``feature_group``/``source_feature_group`` stay the link's declared sides.
    """

    def test_join_step_frameworks_are_destination_and_source(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        join_steps = [step for step in plan if step.step_kind == "join"]
        assert len(join_steps) == 1, f"expected one join step, got {[s.step_kind for s in plan]}"

        join = join_steps[0]

        # Distinct classes: swapping them would flip these assertions.
        assert join.compute_framework is PandasDataFrame
        assert join.source_compute_framework is PyArrowTable
        assert join.compute_framework_name == "PandasDataFrame"
        assert join.source_compute_framework_name == "PyArrowTable"

        # The link's declared sides, independent of any framework swap.
        assert join.feature_names == ()
        assert join.feature_group is PlanInfoCrossLeftPandas
        assert join.source_feature_group is PlanInfoCrossRightArrow
        assert join.join_type == "inner"
        assert join.join_keys == ("plan_info_xjid=plan_info_xjid",)

    def test_cross_framework_join_plan_has_a_transform_into_the_join_destination(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        transform_steps = [step for step in plan if step.step_kind == "transform"]
        assert len(transform_steps) == 1, f"expected one transform step, got {[s.step_kind for s in plan]}"

        transform = transform_steps[0]

        assert transform.feature_names == ()
        assert transform.compute_framework is PandasDataFrame
        assert transform.source_compute_framework is PyArrowTable
        assert transform.feature_group is PlanInfoCrossLeftPandas
        assert transform.source_feature_group is PlanInfoCrossRightArrow
        assert transform.join_type is None
        assert transform.potential_nan_null_loss is True
        assert next(step for step in plan if step.step_kind == "join").potential_nan_null_loss is False

    def test_cross_framework_join_plan_shape(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        kinds = [step.step_kind for step in plan]
        assert kinds.count("join") == 1
        assert kinds.count("transform") == 1
        assert kinds.count("compute") == 3

        # The two sources are computed on their own frameworks before the join merges them.
        left_step = next(step for step in plan if step.feature_group is PlanInfoCrossLeftPandas)
        assert left_step.step_kind == "compute"
        assert left_step.compute_framework is PandasDataFrame
        assert set(left_step.feature_names) == {"plan_info_xjid", "plan_info_xleft_val"}

        right_step = next(step for step in plan if step.feature_group is PlanInfoCrossRightArrow)
        assert right_step.step_kind == "compute"
        assert right_step.compute_framework is PyArrowTable
        assert set(right_step.feature_names) == {"plan_info_xjid", "plan_info_xright_val"}

        assert kinds.index("join") < kinds.index("compute", kinds.index("join"))
        consumer_index = [step.feature_group for step in plan].index(PlanInfoCrossConsumer)
        assert kinds.index("join") < consumer_index


class TestJoinOrientationOnResolvedPlans:
    """A join step reports which declared side holds the merge destination, and its completion token."""

    def test_join_step_reports_a_left_destination(self) -> None:
        session = _prepare_cross_framework_join_session()
        assert session.engine is not None
        records = session.engine.execution_planner.resolved_join_plan.records
        assert len(records) == 1, "the fixture must plan exactly one join for this to say anything"
        join_steps = session.engine.execution_planner.joinstep_collection.collection
        assert len(join_steps) == 1

        join = next(step for step in session.resolved_plan() if step.step_kind == "join")

        assert join.join_destination_side == "left"
        assert join.join_inverted is False
        assert join.join_token == records[0].token
        assert join.join_token == next(iter(join_steps)).uuid

    def test_join_step_reports_the_declared_frameworks_per_side(self) -> None:
        """The left side is pandas-only, the right side pyarrow-only, per the fixture's declarations."""
        plan = _prepare_cross_framework_join_session().resolved_plan()
        join = next(step for step in plan if step.step_kind == "join")

        assert join.declared_left_frameworks == (PandasDataFrame,)
        assert join.declared_right_frameworks == (PyArrowTable,)
        assert join.declared_left_framework_names == ("PandasDataFrame",)
        assert join.declared_right_framework_names == ("PyArrowTable",)
        assert join.compute_framework in join.declared_left_frameworks

    def test_compute_and_transform_steps_carry_no_join_orientation(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        non_join_steps = [step for step in plan if step.step_kind != "join"]
        assert {step.step_kind for step in non_join_steps} == {"compute", "transform"}

        for step in non_join_steps:
            assert step.join_destination_side is None
            assert step.join_inverted is None
            assert step.join_token is None
            assert step.declared_left_frameworks == ()
            assert step.declared_right_frameworks == ()

    def test_join_orientation_is_none_without_a_resolved_join_plan(self) -> None:
        """build_plan_steps also takes a bare list of steps, which carries no ResolvedJoinPlan to read."""
        session = _prepare_cross_framework_join_session()
        assert session.engine is not None

        plan = build_plan_steps(list(session.engine.execution_planner))

        join = next(step for step in plan if step.step_kind == "join")
        assert join.join_destination_side is None
        assert join.join_inverted is None
        assert join.join_token is None
        assert join.declared_left_frameworks == ()
        assert join.declared_right_frameworks == ()

    def test_an_execution_plan_alone_carries_no_orientation_either(self) -> None:
        """A bare ExecutionPlan, with no explicit resolved_join_plan argument, behaves like a bare list."""
        session = _prepare_cross_framework_join_session()
        assert session.engine is not None

        plan = build_plan_steps(session.engine.execution_planner)

        join = next(step for step in plan if step.step_kind == "join")
        assert join.join_destination_side is None
        assert join.join_inverted is None
        assert join.join_token is None
        assert join.declared_left_frameworks == ()
        assert join.declared_right_frameworks == ()

    def test_a_given_resolved_join_plan_fills_the_orientation(self) -> None:
        session = _prepare_cross_framework_join_session()
        assert session.engine is not None
        planner = session.engine.execution_planner
        records = planner.resolved_join_plan.records
        assert len(records) == 1, "the fixture must plan exactly one join for this to say anything"

        plan = build_plan_steps(list(planner), planner.resolved_join_plan)

        join = next(step for step in plan if step.step_kind == "join")
        assert join.join_destination_side == "left"
        assert join.join_token == records[0].token
        assert join.declared_left_frameworks == (PandasDataFrame,)
        assert join.declared_right_frameworks == (PyArrowTable,)

    def test_a_join_step_missing_from_the_given_plan_raises(self) -> None:
        session = _prepare_cross_framework_join_session()
        assert session.engine is not None
        planner = session.engine.execution_planner

        with pytest.raises(ValueError, match="no resolved join record"):
            build_plan_steps(list(planner), ResolvedJoinPlan((), ()))


class TestInvertedCrossFrameworkJoin:
    """A PyArrow consumer puts the merge destination on the link's declared right side."""

    def test_join_step_reports_a_right_destination(self) -> None:
        session = _prepare_inverted_cross_framework_join_session()
        assert session.engine is not None
        records = session.engine.execution_planner.resolved_join_plan.records
        assert len(records) == 1, "the fixture must plan exactly one join for this to say anything"

        join = next(step for step in session.resolved_plan() if step.step_kind == "join")

        assert join.join_destination_side == "right"
        assert join.join_inverted is True
        assert join.join_token == records[0].token

        # The declared sides stay declared, whichever side the destination landed on.
        assert join.feature_group is PlanInfoCrossLeftPandas
        assert join.source_feature_group is PlanInfoCrossRightArrow
        assert join.compute_framework is PyArrowTable
        assert join.source_compute_framework is PandasDataFrame

        # The declared sides' candidate frameworks stay fixed by the Link, regardless of
        # which side the destination lands on.
        assert join.declared_left_frameworks == (PandasDataFrame,)
        assert join.declared_right_frameworks == (PyArrowTable,)
        assert join.compute_framework in join.declared_right_frameworks

    def test_the_hop_into_an_inverted_join_names_the_destination_side(self) -> None:
        """The hop moves the declared left side into the declared right one, which holds the destination."""
        plan = _prepare_inverted_cross_framework_join_session().resolved_plan()

        kinds = [step.step_kind for step in plan]
        assert kinds.count("join") == 1
        assert kinds.count("transform") == 1

        transform_steps = [step for step in plan if step.step_kind == "transform"]
        assert len(transform_steps) == 1, f"expected one transform step, got {kinds}"

        transform = transform_steps[0]

        assert transform.feature_group is PlanInfoCrossRightArrow
        assert transform.source_feature_group is PlanInfoCrossLeftPandas
        assert transform.compute_framework is PyArrowTable
        assert transform.source_compute_framework is PandasDataFrame
        assert transform.potential_nan_null_loss is False


# ---------------------------------------------------------------------------
# requested vs engine-injected feature names
# ---------------------------------------------------------------------------


class TestRequestedAndInjectedForChainedFeature:
    """Only the chained ``*__mean_aggr`` name was requested: the source it chains off is injected."""

    def test_source_step_features_are_all_injected(self) -> None:
        plan = _prepare_chained_session().resolved_plan()

        source_step = next(step for step in plan if step.feature_group is PlanInfoPandasSource)

        assert source_step.requested_feature_names == ()
        assert source_step.injected_feature_names == source_step.feature_names
        assert source_step.injected_feature_names == ("plan_info_sales",)

    def test_aggregation_step_features_are_all_requested(self) -> None:
        plan = _prepare_chained_session().resolved_plan()

        aggregation_step = next(step for step in plan if step.feature_group is AggregatedFeatureGroup)

        assert aggregation_step.requested_feature_names == aggregation_step.feature_names
        assert aggregation_step.requested_feature_names == ("plan_info_sales__mean_aggr",)
        assert aggregation_step.injected_feature_names == ()


class TestRequestedAndInjectedForJoinPlans:
    """Join and transform steps carry no names; compute steps partition feature_names exactly."""

    def test_join_and_transform_steps_keep_both_fields_empty(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        non_compute_steps = [step for step in plan if step.step_kind != "compute"]
        assert {step.step_kind for step in non_compute_steps} == {"join", "transform"}

        for step in non_compute_steps:
            assert step.requested_feature_names == ()
            assert step.injected_feature_names == ()

    def test_compute_steps_partition_feature_names_disjointly(self) -> None:
        """requested and injected are disjoint, sorted, and their union is feature_names exactly."""
        plans = [
            _prepare_single_framework_join_session().resolved_plan(),
            _prepare_cross_framework_join_session().resolved_plan(),
        ]

        for plan in plans:
            for step in (step for step in plan if step.step_kind == "compute"):
                requested = set(step.requested_feature_names)
                injected = set(step.injected_feature_names)

                assert requested.isdisjoint(injected)
                assert tuple(sorted(requested | injected)) == step.feature_names
                assert list(step.requested_feature_names) == sorted(requested)
                assert list(step.injected_feature_names) == sorted(injected)

    def test_link_index_feature_is_injected_not_requested(self) -> None:
        """Only ``PlanInfoCrossConsumer`` was requested: the link's index feature on the source
        compute step is engine-injected, and the consumer's own name is the requested one."""
        plan = _prepare_cross_framework_join_session().resolved_plan()

        left_step = next(step for step in plan if step.feature_group is PlanInfoCrossLeftPandas)
        assert left_step.requested_feature_names == ()
        assert "plan_info_xjid" in left_step.injected_feature_names
        assert "plan_info_xjid" not in left_step.requested_feature_names
        assert left_step.injected_feature_names == left_step.feature_names

        consumer_step = next(step for step in plan if step.feature_group is PlanInfoCrossConsumer)
        assert consumer_step.requested_feature_names == ("PlanInfoCrossConsumer",)
        assert consumer_step.injected_feature_names == ()


# ---------------------------------------------------------------------------
# declared input feature names
# ---------------------------------------------------------------------------


class _Stub:
    def __init__(self, token: UUID, requires: set[UUID]) -> None:
        self._token = token
        self.required_uuids = requires

    def get_uuids(self) -> set[UUID]:
        return {self._token}


def _compute(name: str) -> PlanStep:
    return PlanStep("compute", (name,), FeatureGroup, PandasDataFrame, None, None)


def _join(left: tuple[type[ComputeFramework], ...] = ()) -> PlanStep:
    return PlanStep(
        "join",
        (),
        FeatureGroup,
        PandasDataFrame,
        FeatureGroup,
        PyArrowTable,
        join_type="inner",
        declared_left_frameworks=left,
    )


def _orders(nodes: dict[str, tuple[PlanStep, set[str]]], project: Callable[[PlanStep], Any]) -> set[tuple[Any, ...]]:
    tokens = {name: uuid4() for name in nodes}
    pairs = [(_Stub(tokens[n], {tokens[r] for r in reqs}), record) for n, (record, reqs) in nodes.items()]
    return {
        tuple(project(r) for r in _dependency_order([s for s, _ in perm], [r for _, r in perm]))
        for perm in itertools.permutations(pairs)
    }


class TestBuildPlanStepsInputFeatureNames:
    """build_plan_steps reads a compute step's FeatureSet.declared_input_feature_names, sorted."""

    @staticmethod
    def _source_compute_step() -> Any:
        """The root source's raw FeatureGroupStep, from a session nobody else shares."""
        compute_steps = _raw_steps_by_kind(_prepare_chained_session())["compute"]
        planned = next(step for step in compute_steps if step.feature_group is PlanInfoPandasSource)
        # The prepared plan is frozen; tests mutate a writable copy of the step, its FeatureSet and Features.
        step = copy.copy(planned)
        step.features = copy.copy(planned.features)
        step.features.features = {copy.copy(feature) for feature in planned.features.features}
        return step

    def test_declared_input_names_are_reported_sorted(self) -> None:
        step = self._source_compute_step()
        step.features.declared_input_feature_names = frozenset({"b", "a"})

        assert build_plan_steps([step])[0].input_feature_names == ("a", "b")

    def test_undeclared_input_names_yield_an_empty_tuple(self) -> None:
        step = self._source_compute_step()
        step.features.declared_input_feature_names = None

        assert build_plan_steps([step])[0].input_feature_names == ()

    def test_a_root_feature_group_step_is_planned_without_declared_inputs(self) -> None:
        """PlanInfoPandasSource is a root group, so the planner leaves its declared inputs at None."""
        step = self._source_compute_step()

        assert step.features.declared_input_feature_names is None
        assert build_plan_steps([step])[0].input_feature_names == ()

    def test_the_steps_own_feature_names_are_not_subtracted(self) -> None:
        step = self._source_compute_step()
        step.features.declared_input_feature_names = frozenset({"plan_info_sales", "plan_info_price"})

        record = build_plan_steps([step])[0]

        assert record.feature_names == ("plan_info_sales",)
        assert record.input_feature_names == ("plan_info_price", "plan_info_sales")

    def test_join_and_transform_steps_report_no_input_features(self) -> None:
        raw_steps = _raw_steps_by_kind(_prepare_cross_framework_join_session())
        assert raw_steps["join"], "the fixture must plan a join"
        assert raw_steps["transform"], "the fixture must plan a transform"

        for step in raw_steps["join"] + raw_steps["transform"]:
            assert build_plan_steps([step])[0].input_feature_names == ()
            assert build_plan_steps([step])[0].input_feature_edges == {}

    def test_equal_content_steps_with_different_inputs_keep_one_order_whichever_raw_order(self) -> None:
        first = self._source_compute_step()
        second = self._source_compute_step()
        first.features.declared_input_feature_names = frozenset({"x"})
        second.features.declared_input_feature_names = frozenset({"y"})

        forward = [step.step_uuid for step in build_plan_steps([first, second])]
        backward = [step.step_uuid for step in build_plan_steps([second, first])]

        assert forward == backward

    def test_dependency_order_with_tied_content_is_independent_of_raw_order(self) -> None:
        tokens = {name: uuid4() for name in ("r1", "r2", "j1", "j2", "w1", "w2")}
        pairs = [
            (_Stub(tokens["r1"], set()), _compute("r1")),
            (_Stub(tokens["r2"], set()), _compute("r2")),
            (_Stub(tokens["j1"], {tokens["r1"]}), _join()),
            (_Stub(tokens["j2"], {tokens["r2"]}), _join()),
            (_Stub(tokens["w1"], {tokens["j1"]}), _compute("w1")),
            (_Stub(tokens["w2"], {tokens["j2"]}), _compute("w2")),
        ]

        orders = set()
        for permutation in itertools.permutations(pairs):
            raw_steps = [stub for stub, _ in permutation]
            plan = [record for _, record in permutation]
            orders.add(tuple((r.step_kind, r.feature_names) for r in _dependency_order(raw_steps, plan)))

        assert len(orders) == 1

    def test_tied_joins_differing_only_in_declared_frameworks_get_one_order(self) -> None:
        nodes = {
            "r": (_compute("r"), set()),
            "j1": (_join((PandasDataFrame,)), {"r"}),
            "j2": (_join((PyArrowTable,)), {"r"}),
            "w1": (_compute("w"), {"j1"}),
            "w2": (_compute("w"), {"j2"}),
        }

        orders = _orders(nodes, lambda r: (r.step_kind, r.feature_names, r.declared_left_frameworks))

        assert len(orders) == 1

    def test_edge_direction_separates_joins_with_mirrored_neighbours(self) -> None:
        nodes = {
            "x1": (_compute("x"), set()),
            "y2": (_compute("y"), set()),
            "a": (_join(), {"x1"}),
            "b": (_join(), {"y2"}),
            "y1": (_compute("y"), {"a"}),
            "x2": (_compute("x"), {"b"}),
        }

        orders = _orders(nodes, lambda r: (r.step_kind, r.feature_names))

        assert len(orders) == 1


class TestBuildPlanStepsReason:
    """build_plan_steps joins a compute step's distinct feature reasons, sorted, with "; "."""

    @pytest.mark.parametrize(
        ("reasons", "expected"),
        [
            (("default order",), "default order"),
            (("saves 1 conversion", "pinned"), "pinned; saves 1 conversion"),
        ],
    )
    def test_reasons_are_reported_sorted_and_joined(self, reasons: tuple[str, ...], expected: str) -> None:
        step = TestBuildPlanStepsInputFeatureNames._source_compute_step()
        first = next(iter(step.features.features))
        features = [first, Feature("plan_info_price")][: len(reasons)]
        step.features.features = set(features)
        for feature, reason in zip(features, reasons):
            feature.chosen_compute_framework = step.compute_framework
            feature.chosen_compute_framework_reason = reason

        assert build_plan_steps([step])[0].compute_framework_reason == expected

    def test_no_reasons_yield_none_and_join_steps_carry_none(self) -> None:
        step = TestBuildPlanStepsInputFeatureNames._source_compute_step()
        for feature in step.features.features:
            feature.chosen_compute_framework_reason = None

        assert build_plan_steps([step])[0].compute_framework_reason is None
        for raw in _raw_steps_by_kind(_prepare_cross_framework_join_session())["join"]:
            assert build_plan_steps([raw])[0].compute_framework_reason is None


class TestBuildPlanStepsInputFeatureEdges:
    """build_plan_steps copies a compute step's FeatureSet.declared_input_feature_edges."""

    def test_declared_edges_are_reported(self) -> None:
        step = TestBuildPlanStepsInputFeatureNames._source_compute_step()
        step.features.declared_input_feature_edges = {"plan_info_sales": ("a", "b")}

        assert build_plan_steps([step])[0].input_feature_edges == {"plan_info_sales": ("a", "b")}

    def test_edge_values_are_reported_sorted(self) -> None:
        step = TestBuildPlanStepsInputFeatureNames._source_compute_step()
        step.features.declared_input_feature_edges = {"plan_info_sales": ("b", "a")}

        assert build_plan_steps([step])[0].input_feature_edges == {"plan_info_sales": ("a", "b")}

    def test_edges_are_copied_and_mutation_does_not_leak(self) -> None:
        step = TestBuildPlanStepsInputFeatureNames._source_compute_step()
        original = {"plan_info_sales": ("a",)}
        step.features.declared_input_feature_edges = original

        record = build_plan_steps([step])[0]
        assert record.input_feature_edges is not original
        record.input_feature_edges["mutated"] = ("x",)  # type: ignore[index]

        assert "mutated" not in original
        assert "mutated" not in build_plan_steps([step])[0].input_feature_edges

    def test_root_or_undeclared_edges_yield_an_empty_mapping(self) -> None:
        """PlanInfoPandasSource is a root group, so the planner leaves its declared edges at None."""
        step = TestBuildPlanStepsInputFeatureNames._source_compute_step()

        assert getattr(step.features, "declared_input_feature_edges", None) is None
        assert build_plan_steps([step])[0].input_feature_edges == {}

        step.features.declared_input_feature_edges = None

        assert build_plan_steps([step])[0].input_feature_edges == {}


class TestInputFeatureNamesForChainedFeature:
    """The aggregation step names the source it chains off; the root source names nothing."""

    def test_derived_step_reports_the_source_feature_it_declares(self) -> None:
        plan = _prepare_chained_session().resolved_plan()

        aggregation_step = next(step for step in plan if step.feature_group is AggregatedFeatureGroup)

        assert aggregation_step.input_feature_names == ("plan_info_sales",)
        assert aggregation_step.input_feature_edges == {"plan_info_sales__mean_aggr": ("plan_info_sales",)}

    def test_root_step_reports_no_input_features(self) -> None:
        plan = _prepare_chained_session().resolved_plan()

        source_step = next(step for step in plan if step.feature_group is PlanInfoPandasSource)

        assert source_step.input_feature_names == ()
        assert source_step.input_feature_edges == {}

    def test_input_feature_names_are_unchanged_by_run(self) -> None:
        session = _prepare_chained_session()

        before_run = [step.input_feature_names for step in session.resolved_plan()]
        edges_before_run = [dict(step.input_feature_edges) for step in session.resolved_plan()]
        session.run()
        after_run = [step.input_feature_names for step in session.resolved_plan()]
        edges_after_run = [dict(step.input_feature_edges) for step in session.resolved_plan()]

        assert after_run == before_run
        assert ("plan_info_sales",) in after_run
        assert edges_after_run == edges_before_run
        assert {"plan_info_sales__mean_aggr": ("plan_info_sales",)} in edges_after_run


class TestInputFeatureNamesMatchTheRuntimeHookContext:
    """input_feature_names is the prepare-time twin of the run-time HookContext.input_features."""

    def test_every_compute_step_matches_its_calculate_hook_context(self) -> None:
        recorder = PlanInfoCalculateHookRecorder()
        session = _prepare_chained_session_with(recorder)

        session.run()

        compute_steps = [step for step in session.resolved_plan() if step.step_kind == "compute"]
        assert len(compute_steps) == 2
        assert any(step.input_feature_names for step in compute_steps), "an all-empty comparison proves nothing"
        assert any(step.input_feature_edges for step in compute_steps), "an all-empty comparison proves nothing"

        hook_inputs = recorder.input_features_by_step()
        hook_edges = recorder.input_feature_edges_by_step()
        hook_uuids = recorder.step_uuid_by_step()
        assert len(hook_inputs) == len(compute_steps), "every compute step must be hooked exactly once"

        for step in compute_steps:
            assert step.feature_group is not None
            key = (f"{step.feature_group.__module__}.{step.feature_group.__qualname__}", step.feature_names)
            assert key in hook_inputs, f"no calculate hook captured for {key}"
            assert frozenset(step.input_feature_names) == hook_inputs[key]
            assert dict(step.input_feature_edges) == hook_edges[key]
            assert step.step_uuid is not None
            assert hook_uuids[key] is not None
            assert hook_uuids[key] == step.step_uuid

    def test_nested_options_steps_get_distinct_uuids_mapping_one_to_one_onto_the_plan(self) -> None:
        recorder = PlanInfoCalculateHookRecorder()
        session = mloda.prepare(
            [
                Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "A"}}),
                Feature("plan_info_nested_value", options={"plan_info_nested": {"table": "mutated"}}),
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_NESTED_OPTIONS_PLUGINS,
            function_extender={recorder},
        )

        session.run()

        compute_steps = [step for step in session.resolved_plan() if step.step_kind == "compute"]
        assert len(compute_steps) == 2
        plan_uuids = [step.step_uuid for step in compute_steps]
        hook_uuids = [context.step_uuid for context in recorder.captured]
        assert len(hook_uuids) == 2
        assert all(u is not None for u in plan_uuids)
        assert all(u is not None for u in hook_uuids)
        assert len(set(hook_uuids)) == 2
        assert set(hook_uuids) == set(plan_uuids)
        plan_keys = {step.step_uuid: step.twin_key for step in compute_steps}
        assert all(key is not None for key in plan_keys.values())
        assert len(set(plan_keys.values())) == 2
        assert {context.step_uuid: context.twin_key for context in recorder.captured} == plan_keys


class TestInputFeatureEdgesExcludeInjectedFeatures:
    """Injected link-index features have no engine entry: absent from the edges, union unchanged."""

    def test_link_index_feature_is_absent_from_the_edges(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        left_step = next(step for step in plan if step.feature_group is PlanInfoCrossLeftPandas)
        assert "plan_info_xjid" in left_step.injected_feature_names
        assert "plan_info_xjid" not in left_step.input_feature_edges

        consumer_step = next(step for step in plan if step.feature_group is PlanInfoCrossConsumer)
        assert consumer_step.input_feature_edges == {
            "PlanInfoCrossConsumer": ("plan_info_xleft_val", "plan_info_xright_val")
        }
        for step in plan:
            assert "plan_info_xjid" not in step.input_feature_edges
            assert all("plan_info_xjid" not in inputs for inputs in step.input_feature_edges.values())

    def test_union_of_declared_inputs_is_still_present(self) -> None:
        plan = _prepare_cross_framework_join_session().resolved_plan()

        consumer_step = next(step for step in plan if step.feature_group is PlanInfoCrossConsumer)

        assert consumer_step.input_feature_names == ("plan_info_xleft_val", "plan_info_xright_val")
        assert consumer_step.input_feature_edges  # non-vacuity


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


class TestPlanStepIsPubliclyExported:
    def test_plan_step_exported_from_user_and_steward(self) -> None:
        assert "PlanStep" in mloda_user.__all__
        assert "PlanStep" in mloda_steward.__all__

    def test_user_and_steward_export_the_same_object(self) -> None:
        assert mloda_user.PlanStep is mloda_steward.PlanStep
        assert mloda_user.PlanStep is PlanStep


class TestCallerNeedsNoInternalImport:
    """The whole public plan API must be reachable without touching internal execution steps."""

    def test_this_module_imports_nothing_from_the_internal_core_package(self) -> None:
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))

        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)

        internal = "mloda.core.core"
        offenders = sorted(name for name in imported if name == internal or name.startswith(f"{internal}."))

        assert not offenders, f"the public plan API must not require {internal} imports, found: {offenders}"

    def test_public_entry_points_exist_on_the_public_api(self) -> None:
        assert hasattr(mlodaAPI, "resolved_plan")
        assert hasattr(mlodaAPI, "explain")


class TestPlanStepResultFramework:
    """result_framework is the type a step's requested output comes back in."""

    @staticmethod
    def _chained_plan(**options: Any) -> list[PlanStep]:
        return mloda.explain(
            _PANDAS_CHAINED_FEATURES,
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            plugin_collector=_AGGREGATION_PLUGINS,
            **options,
        )

    def test_result_framework_name_is_the_class_name(self) -> None:
        step = PlanStep(
            step_kind="compute",
            feature_names=(),
            feature_group=None,
            compute_framework=PandasDataFrame,
            source_feature_group=None,
            source_compute_framework=None,
        )
        assert step.result_framework is None
        assert step.result_framework_name is None

        assert dataclasses.replace(step, result_framework=PyArrowTable).result_framework_name == "PyArrowTable"

    def test_without_the_option_a_requested_step_reports_its_own_framework(self) -> None:
        source, requested = [step for step in self._chained_plan() if step.step_kind == "compute"]

        assert requested.result_framework is requested.compute_framework
        assert source.result_framework is None

    @pytest.mark.parametrize(
        ("output_framework", "expected"),
        [(None, PythonDictFramework), ("PyArrowTable", PyArrowTable), ("PandasDataFrame", PandasDataFrame)],
        ids=["declared", "option_other", "option_own"],
    )
    def test_a_declared_result_framework_is_reported_and_the_option_still_wins(
        self, monkeypatch: pytest.MonkeyPatch, output_framework: str | None, expected: type[ComputeFramework]
    ) -> None:
        monkeypatch.setattr(
            PandasDataFrame, "result_framework", classmethod(lambda cls: PythonDictFramework), raising=False
        )
        options = {} if output_framework is None else {"output_framework": output_framework}

        source, requested = [step for step in self._chained_plan(**options) if step.step_kind == "compute"]

        assert requested.result_framework is expected
        assert source.result_framework is None

    @pytest.mark.parametrize("via", ["explain", "resolved_plan"])
    def test_the_option_sets_result_framework_on_requested_steps_only(self, via: str) -> None:
        if via == "explain":
            plan = self._chained_plan(output_framework="PyArrowTable")
        else:
            session = mloda.prepare(
                _PANDAS_CHAINED_FEATURES,
                compute_frameworks=[PandasDataFrame, PyArrowTable],
                plugin_collector=_AGGREGATION_PLUGINS,
                output_framework="PyArrowTable",
            )
            plan = session.resolved_plan()
        source, requested = [step for step in plan if step.step_kind == "compute"]

        assert requested.result_framework is PyArrowTable
        assert source.result_framework is None

    def test_join_and_transform_steps_report_no_result_framework(self) -> None:
        plan = mloda.explain(
            ["PlanInfoCrossConsumer"],
            compute_frameworks=[PandasDataFrame, PyArrowTable],
            links={_cross_link()},
            plugin_collector=_CROSS_JOIN_PLUGINS,
            output_framework=PandasDataFrame,
        )

        assert {step.step_kind for step in plan} >= {"join", "compute"}
        assert all(step.result_framework is None for step in plan if step.step_kind != "compute")

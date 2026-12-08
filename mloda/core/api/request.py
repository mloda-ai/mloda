import contextvars
import logging
from copy import copy, deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Generator, NoReturn, cast
from uuid import UUID

from mloda.core.abstract_plugins.components.credential_scrub import (
    _SECRET_KEY,
    _mask_secret_keys,
    _reraise_forms,
    _with_escaped,
    redact_escaping_exception,
    registered_secrets_scope,
    scrub_credentials,
)
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import FeatureChainParser
from mloda.core.api.run_boundary import run_boundary
from mloda.core.abstract_plugins.components.utils import contained_raise_log_level, safe_value_text
from mloda.core.abstract_plugins.components.var_scope import VarScope
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourcePointerError
from mloda.core.abstract_plugins.components.plugin_option.plugin_collector import PluginCollector

# Explicit alias re-exports Engine under no_implicit_reexport so tests can patch mloda.core.api.request.Engine.
from mloda.core.core.engine import Engine as Engine
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.abstract_plugins.components.feature_set import ArtifactBinding, FeatureSet
from mloda.core.abstract_plugins.components.input_data.api_data_scope import ApiDataRef
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.api.plan_info import PlanStep, build_plan_steps, source_of
from mloda.core.api.plan_lock import plan_content_hash, plan_structure_hash
from mloda.core.prepare.identify_feature_group import (
    ComputeFrameworkPinError,
    FeatureResolutionError,
)
from mloda.core.prepare.resolution_types import (
    ResolutionDiagnosis,
    ResolutionRecord,
)
from mloda.core.api.run_surface import RunSurface
from mloda.core.api.run_result import ResultStream, RunResult, _StreamOutcome, request_indices
from mloda.core.api.prepare.setup_compute_framework import SetupComputeFramework
from mloda.core.prepare.accessible_plugins import (
    EnvironmentPreconditionError,
    FrameworkDeclarationError,
    RedefinitionConflictError,
    filter_extenders_by_strict_mode,
)
from mloda.core.filter.global_filter import GlobalFilter
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.function_extender import (
    Extender,
    ExtenderHook,
    GateBypassError,
    LifecycleOutcome,
    call_contained_hook,
    call_run_complete_hook,
    call_run_start_hook,
    error_outcome,
    note_mloda_id,
    reject_old_run_complete_signature,
)
from mloda.core.abstract_plugins.plan_context import PlanContext, PlanOrigin
from mloda.core.abstract_plugins.run_context import RunContext, RunInputs
from mloda.core.abstract_plugins.verified_context import current_verified_context
from mloda.core.abstract_plugins.components.credential_handle import validate_credential_handles
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.property_spec import (
    PropertySpec,
    element_admitted,
    runtime_parameter_keys,
    scalar_refuses,
)
from mloda.core.abstract_plugins.components.read_only_dict import _frozen_dict
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.abstract_plugins.components.feature_collection import Features
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.link import Link
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.runtime.run_id import generate_run_id


_PLAN_ORIGIN: contextvars.ContextVar[PlanOrigin | None] = contextvars.ContextVar("_PLAN_ORIGIN", default=None)


def _plan_origin(origin: PlanOrigin | None) -> VarScope[PlanOrigin | None]:
    return VarScope(_PLAN_ORIGIN, origin)


def _log_run_value_raise(key: str) -> Callable[[Exception], None]:
    def log(exc: Exception) -> None:
        logger.log(
            contained_raise_log_level(exc),
            "value check for '%s' raised %s; treating as rejected.",
            key,
            type(exc).__name__,
        )

    return log


def _scrub_leaves(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_credentials(value)
    if isinstance(value, Mapping):
        return {k: _scrub_leaves(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_leaves(v) for v in value]
    return value


def _record_value(key: str, value: Any) -> Any:
    """Masked form of a run value for the stored record: scalars raw, mappings masked, others as text."""
    if _SECRET_KEY.fullmatch(key):
        return "***"
    if isinstance(value, str):
        return scrub_credentials(value)
    if value is None or type(value) in (int, float, bool):
        return value
    if isinstance(value, Mapping):
        return _frozen_dict(_scrub_leaves(_mask_secret_keys(value)))
    return safe_value_text(value)


logger = logging.getLogger(__name__)


class _CredentialRedaction:
    """Mask secret literals, close the credential read window (a class: see registered_secrets_scope)."""

    def __init__(self, literals: frozenset[str], identity: frozenset[str] | None = None) -> None:
        self._forms = _with_escaped(literals)
        self._scope = registered_secrets_scope(literals, identity)
        self._boundary = run_boundary()

    def __enter__(self) -> None:
        self._scope.__enter__()
        self._boundary.__enter__()

    def __exit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        try:
            if exc is not None:
                _reraise_forms(exc, self._forms)
        finally:
            self._boundary.__exit__(exc_type, exc, tb)
            self._scope.__exit__(exc_type, exc, tb)


_PLAN_TIME_HOOKS = (ExtenderHook.FEATURE_GROUP_MATCHED, ExtenderHook.INPUT_DATA_MATCH)


class SetupConfigurationError(ValueError):
    """Invalid mlodaAPI setup argument, raised before any feature resolution runs."""


class mlodaAPI:
    """Main API for executing mloda feature requests.

    Two usage patterns:
        Batch: ``mlodaAPI.run_all(features, ...)`` — configure and execute in one call.
        Two-phase: ``session = mlodaAPI.prepare(features, ...)`` then ``session.run(api_data=...)``
        — reuse the same session with different data (e.g. realtime inference).

    For JSON-based feature configuration, see ``load_features_from_config()``.
    """

    def __init__(
        self,
        requested_features: Features | Sequence[Feature | str],
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        global_filter: GlobalFilter | None = None,
        api_data: dict[str, dict[str, Any]] | None = None,
        plugin_collector: PluginCollector | None = None,
        copy_features: bool = True,
        strict_type_enforcement: bool = False,
        column_ordering: str | None = None,
        parallelization_modes: set[ParallelizationMode] | None = None,
        function_extender: set[Extender] | None = None,
        output_framework: str | type[ComputeFramework] | None = None,
    ) -> None:
        # The whole constructor is the redaction boundary for the caller's collection secrets.
        literals = frozenset() if data_access_collection is None else data_access_collection.secret_literals()
        with _CredentialRedaction(literals, frozenset()):
            self.engine: None | Engine = None
            self._prepared_modes: frozenset[ParallelizationMode] | None = (
                None if parallelization_modes is None else frozenset(parallelization_modes)
            )
            self.function_extender = function_extender
            self.plugin_collector = plugin_collector
            filtered = filter_extenders_by_strict_mode(function_extender, plugin_collector)
            self._extenders: set[Extender] = set(filtered) if filtered is not None else set()
            reject_old_run_complete_signature(self._extenders)
            self._plan_steps: tuple[PlanStep, ...] = ()
            self._artifact_steps: tuple[tuple[UUID, FeatureSet], ...] = ()
            verified = current_verified_context()
            self.plan_context = PlanContext(
                plan_id=generate_run_id(),
                tenant_id=verified.tenant_id if verified else None,
                project_id=verified.project_id if verified else None,
                principal=verified.principal if verified else None,
                created_at=datetime.now(UTC),
                origin=_PLAN_ORIGIN.get() or "prepare",
            )
            self.plan_id = self.plan_context.plan_id

            with _plan_origin(None):
                call_contained_hook(self._extenders, "on_plan_start", self.plan_context)
                plan_outcome = LifecycleOutcome("succeeded")
                try:
                    with redact_escaping_exception():
                        self._plan(
                            requested_features,
                            compute_frameworks,
                            links,
                            data_access_collection,
                            global_filter,
                            api_data,
                            copy_features,
                            strict_type_enforcement,
                            column_ordering,
                            parallelization_modes,
                            output_framework,
                        )
                        self._plan_steps = tuple(self._resolve_plan_steps())
                        twin_keys: dict[UUID, str] = {
                            step.step_uuid: step.twin_key
                            for step in self._plan_steps
                            if step.step_kind == "compute" and step.step_uuid is not None and step.twin_key is not None
                        }
                        engine = cast(Engine, self.engine)
                        engine.run_context = replace(engine.run_context, _twin_keys=twin_keys)
                        # A prepared FeatureSet skips the compute-boundary defaults fill, so no materialized stamp is needed.
                        self._artifact_steps = tuple(
                            (step.uuid, step.features)
                            for step in self._execution_plan()
                            if isinstance(step, FeatureGroupStep) and step.feature_group.artifact() is not None
                        )
                        if self._extenders:
                            self._stamp_structure_hash()
                except BaseException as error:
                    plan_outcome = error_outcome(error)
                    if self._extenders:
                        note_mloda_id(error, "plan_id", self.plan_context.plan_id)
                    raise
                finally:
                    call_contained_hook(self._extenders, "on_plan_complete", self.plan_context, plan_outcome)

    def _stamp_structure_hash(self) -> None:
        if self.engine is None:
            raise ValueError("Internal error: engine not initialized. This is likely a bug in mloda.")
        self.plan_context = replace(
            self.plan_context,
            structure_hash=plan_structure_hash(self._plan_steps),
            content_hash=plan_content_hash(self._plan_steps),
        )
        self.engine.plan_context = self.plan_context

    def _plan(
        self,
        requested_features: Features | Sequence[Feature | str],
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None,
        links: set[Link] | None,
        data_access_collection: DataAccessCollection | None,
        global_filter: GlobalFilter | None,
        api_data: dict[str, dict[str, Any]] | None,
        copy_features: bool,
        strict_type_enforcement: bool,
        column_ordering: str | None,
        parallelization_modes: set[ParallelizationMode] | None,
        output_framework: str | type[ComputeFramework] | None,
    ) -> None:
        # Setup boundary: any invalid request argument surfaces as the typed error before planning.
        try:
            if column_ordering is not None and column_ordering not in ("alphabetical", "request_order"):
                raise SetupConfigurationError(
                    f"column_ordering must be None, 'alphabetical', or 'request_order', got '{column_ordering}'"
                )
            self.column_ordering = column_ordering
            # The features object is potentially changed during the run, so we need to deepcopy it by default, so that follow up runs with the same object are not affected.
            # Set copy_features=False to disable deep copying for use cases where features contain non-copyable objects.
            # Feature objects are then shallow-copied, so the plan never writes into the caller's Features.
            if not copy_features and not isinstance(requested_features, (Features, str, list, tuple)):
                requested_features = list(requested_features)
            _requested_features = (
                deepcopy(requested_features) if copy_features else self._shallow_copy_features(requested_features)
            )

            data_access_collection, self._connection_handles = self._bind_feature_connections(
                _requested_features, data_access_collection
            )
            aliases = self._request_aliases(requested_features, _requested_features, copy_features)

            self._api_data_columns = self._api_data_spec(api_data)
            self._api_data_types = self._api_data_type_spec(api_data)
            if self._api_data_columns:
                data_access_collection = (
                    DataAccessCollection() if data_access_collection is None else data_access_collection
                ).with_api_data_columns(self._api_data_columns, self._api_data_types)

            self.strict_type_enforcement = strict_type_enforcement
            self.features = self._process_features(_requested_features)
            setup_compute_framework = SetupComputeFramework(
                compute_frameworks,
                self.features,
                parallelization_modes=parallelization_modes,
                output_framework=output_framework,
            )
            self.compute_framework = setup_compute_framework.compute_frameworks
            self.framework_preference = setup_compute_framework.framework_preference
            self.links = links
            self.data_access_collection = (
                None if data_access_collection is None else data_access_collection.with_copied_credentials()
            )
            self.global_filter = None if global_filter is None else global_filter.copy_for_plan()
            self.api_data = api_data
            self.output_framework = setup_compute_framework.output_framework
        except SetupConfigurationError:
            raise
        except ValueError as error:
            raise SetupConfigurationError(str(error)) from error

        with self._credential_redaction():
            self.engine = self._create_engine(aliases)
        if self.global_filter is not None:
            self.global_filter.freeze()
        self._api_data_types = self._native_api_data_types()

    @staticmethod
    def _api_data_spec(api_data: dict[str, dict[str, Any]] | None) -> dict[str, tuple[str, ...]]:
        """Column names per api_data set; a column may belong to one set only."""
        spec: dict[str, tuple[str, ...]] = {}
        column_owner: dict[str, str] = {}
        for key_name, key_data in (api_data or {}).items():
            if not isinstance(key_data, Mapping):
                raise ValueError(
                    f"api_data set '{key_name}' must be a mapping of column to values, got {type(key_data).__name__}."
                )
            for column in key_data:
                if column in column_owner:
                    raise ValueError(
                        f"Column '{column}' appears in api_data sets '{column_owner[column]}' and "
                        f"'{key_name}'; column names must be unique across sets."
                    )
                column_owner[column] = key_name
            spec[key_name] = tuple(key_data)
        return spec

    def _native_api_data_types(self) -> dict[str, type]:
        """The recorded types of the sets whose step runs on a framework taking the neutral type as is."""
        native: dict[str, type] = {}
        for step in self._execution_plan():
            if not isinstance(step, FeatureGroupStep):
                continue
            match = step.features.input_data_match
            if match is None or not isinstance(match[1].access, ApiDataRef):
                continue
            if step.compute_framework._takes_as_is(match[0].neutral_type(match[1])):
                native[match[1].access.key] = dict
        return native

    @staticmethod
    def _api_data_type_spec(api_data: dict[str, dict[str, Any]] | None) -> dict[str, type]:
        """The type of each api_data set given as a dict whose column values are all lists."""
        return {
            key: dict
            for key, values in (api_data or {}).items()
            if isinstance(values, dict) and all(isinstance(column_values, list) for column_values in values.values())
        }

    @property
    def artifact_inputs(self) -> frozenset[str]:
        """Feature names that accept a ``run(artifacts=...)`` value in this plan."""
        return frozenset(name for _, features in self._artifact_steps for name in features.get_all_names())

    def _artifact_bindings(self, artifacts: Mapping[str, Any] | None) -> dict[UUID, ArtifactBinding]:
        """Refuse unknown or conflicting run artifacts, then bind each artifact step's value."""
        if not artifacts:
            return {}
        accepted = self.artifact_inputs
        unknown = sorted(key for key in artifacts if key not in accepted)
        if unknown:
            for step in self._execution_plan():
                if isinstance(step, FeatureGroupStep):
                    step.features.reject_part_keyed_artifacts(unknown)
            raise ValueError(
                f"run(artifacts=...) keys {unknown} are not artifact inputs of this plan; accepted: {sorted(accepted)}."
            )
        bindings: dict[UUID, ArtifactBinding] = {}
        for step_uuid, features in self._artifact_steps:
            binding = features.runtime_artifact_binding(artifacts)
            if binding is not None:
                bindings[step_uuid] = binding
        return bindings

    def _declared_runtime_parameters(self) -> dict[str, list[tuple[type[FeatureGroup], PropertySpec]]]:
        """Runtime keys mapped to their declaring (group, spec) pairs, built once (the plan is frozen)."""
        cached = getattr(self, "_declared_runtime_cache", None)
        if cached is None:
            cached = {}
            for step in self._execution_plan():
                if isinstance(step, FeatureGroupStep):
                    for key, spec in runtime_parameter_keys(step.feature_group).items():
                        entry = (step.feature_group, spec)
                        if entry not in cached.setdefault(key, []):
                            cached[key].append(entry)
            self._declared_runtime_cache = cached
        return cached

    @staticmethod
    def _refuse_run_value(key: str, value: Any, group: type[FeatureGroup], reason: str = "") -> NoReturn:
        shown = "***" if _SECRET_KEY.fullmatch(key) else safe_value_text(value)
        raise ValueError(f"run(parameters=...) value {shown} for '{key}' is rejected by {group.__name__}{reason}.")

    def _run_parameters(self, parameters: Mapping[str, Any] | None) -> Mapping[str, Any]:
        """Refuse unknown keys and values a declaring group rejects; return one read-only mapping."""
        if parameters is None:
            return cast(Mapping[str, Any], _frozen_dict({}))
        if not isinstance(parameters, Mapping):
            raise TypeError(f"run(parameters=...) must be a mapping, got {type(parameters).__name__}.")
        declared = self._declared_runtime_parameters()
        for key, value in parameters.items():
            if not isinstance(key, str):
                raise TypeError(f"run(parameters=...) keys must be str, got {type(key).__name__}.")
            if key not in declared:
                raise ValueError(
                    f"run(parameters=...) key '{key}' is not a runtime parameter of this plan; "
                    f"declared: {sorted(declared)}."
                )
            for group, spec in declared[key]:
                if value is None and not spec.allow_explicit_none:
                    self._refuse_run_value(key, value, group)
                if scalar_refuses(spec, value):
                    self._refuse_run_value(key, value, group, f": must be a scalar, got a {type(value).__name__}")
                if spec.strict_validation and value is not None:
                    for element in FeatureChainParser._unpack_property_value(value):
                        if not element_admitted(spec, element, _log_run_value_raise(key)):
                            self._refuse_run_value(key, value, group)
        return cast(Mapping[str, Any], _frozen_dict(dict(parameters)))

    def _validate_run_api_data(self, api_data: dict[str, Any] | None) -> None:
        """Refuse run data whose sets or column names differ from the ones prepared."""
        if api_data is None:
            return
        prepared = self._api_data_columns
        for key, values in api_data.items():
            if not isinstance(values, Mapping):
                raise ValueError(
                    f"api_data set '{key}' must be a mapping of column to values, got {type(values).__name__}."
                )
        if set(api_data) != set(prepared):
            raise ValueError(
                f"api_data sets {sorted(map(str, api_data))} differ from the prepared sets "
                f"{sorted(map(str, prepared))}: missing {sorted(map(str, set(prepared) - set(api_data)))}, "
                f"unexpected {sorted(map(str, set(api_data) - set(prepared)))}."
            )
        for key, columns in prepared.items():
            if set(api_data[key]) != set(columns):
                raise ValueError(
                    f"api_data set '{key}' differs from the prepared columns: "
                    f"missing {sorted(map(str, set(columns) - set(api_data[key])))}, "
                    f"unexpected {sorted(map(str, set(api_data[key]) - set(columns)))}."
                )
        for key in self._api_data_types:
            values = api_data[key]
            if not isinstance(values, dict):
                raise ValueError(
                    f"api_data set '{key}' must be a dict like the prepared set, got {type(values).__name__}."
                )
            for column, column_values in values.items():
                if not isinstance(column_values, list):
                    raise ValueError(
                        f"api_data set '{key}' column '{column}' must be a list like the prepared set, "
                        f"got {type(column_values).__name__}."
                    )

    def _secret_literals(self, run_dac: DataAccessCollection | None = None) -> frozenset[str]:
        dac = getattr(self, "data_access_collection", None)
        prepared = frozenset() if dac is None else dac.secret_literals()
        return prepared if run_dac is None else prepared | run_dac.secret_literals()

    def _identity_literals(self, run_dac: DataAccessCollection | None = None) -> frozenset[str]:
        dac = getattr(self, "data_access_collection", None)
        prepared = frozenset() if dac is None else dac.identity_literals()
        return prepared if run_dac is None else prepared | run_dac.identity_literals()

    def _credential_redaction(
        self, literals: frozenset[str] | None = None, identity: frozenset[str] | None = None
    ) -> "_CredentialRedaction":
        return _CredentialRedaction(
            self._secret_literals() if literals is None else literals,
            self._identity_literals() if identity is None else identity,
        )

    @staticmethod
    def _shallow_copy_features(requested_features: Any) -> Any:
        """Shallow-copy every Feature in the request, keeping strings and the container type."""
        if isinstance(requested_features, Features):
            features_copy = copy(requested_features)
            features_copy.collection = [f.copy_for_plan() for f in requested_features.collection]
            features_copy.parent_uuids = set(requested_features.parent_uuids)
            features_copy.requested = dict(requested_features.requested)
            return features_copy
        if isinstance(requested_features, str):
            return requested_features
        copies = [f.copy_for_plan() if isinstance(f, Feature) else f for f in requested_features]
        return tuple(copies) if isinstance(requested_features, tuple) else copies

    @staticmethod
    def _request_aliases(original: Any, copied: Any, copy_features: bool) -> list[tuple[Feature, Feature]]:
        """Pair each caller object with its plan copy; the engine keys the plan objects itself."""
        if copy_features or isinstance(original, str):
            return []
        originals = original.collection if isinstance(original, Features) else original
        planned = copied.collection if isinstance(copied, Features) else copied
        return [(o, p) for o, p in zip(originals, planned, strict=True) if isinstance(p, Feature)]

    @staticmethod
    def _bind_feature_connections(
        requested_features: Features | Sequence[Feature | str],
        data_access_collection: DataAccessCollection | None,
    ) -> tuple[DataAccessCollection | None, dict[int, str]]:
        """Register each Feature(connection=) on a copy of the collection; return it and the id-to-handle map."""
        entries = requested_features.collection if isinstance(requested_features, Features) else requested_features
        bound = [f for f in entries if isinstance(f, Feature) and f.connection is not None]
        if not bound:
            return data_access_collection, {}
        dac = DataAccessCollection() if data_access_collection is None else data_access_collection.copy()
        handles: dict[int, str] = {}
        for feature in bound:
            connection = feature.connection
            if id(connection) not in handles:
                named = [h for h, c in dac.connections.items() if c is connection and h not in dac.auto_handles]
                if named:
                    handles[id(connection)] = named[0]
                else:
                    index = len(handles)
                    while f"_feature_connection_{index}" in dac.handles():
                        index += 1
                    handles[id(connection)] = f"_feature_connection_{index}"
                    dac.bind_auto_connection(connection, handles[id(connection)])
            feature.options = copy(feature.options)
            feature.options.set(CONNECTION_HANDLE_OPTION, handles[id(connection)])
        return dac, handles

    def _process_features(
        self,
        requested_features: Features | Sequence[Feature | str],
    ) -> Features:
        """Processes the requested features, ensuring they are in the correct format."""
        features = requested_features if isinstance(requested_features, Features) else Features(requested_features)

        for feature in features:
            feature.initial_requested_data = True
            # Framework stamps below are never the feature's own declaration.
            feature.options.lock_own_keys()
            # Propagate strict_type_enforcement to typed features only
            if self.strict_type_enforcement and feature.data_type is not None:
                feature.options.add_to_group(DefaultOptionKeys.strict_type_enforcement, True)

        return features

    @classmethod
    def run_all(
        cls,
        features: Features | Sequence[Feature | str],
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        parallelization_modes: set[ParallelizationMode] = {ParallelizationMode.SYNC},
        flight_server: Any | None = None,
        function_extender: set[Extender] | None = None,
        global_filter: GlobalFilter | None = None,
        api_data: dict[str, dict[str, Any]] | None = None,
        plugin_collector: PluginCollector | None = None,
        copy_features: bool = True,
        strict_type_enforcement: bool = False,
        column_ordering: str | None = None,
        carrier: dict[str, str] | None = None,
        child_bootstrap: Callable[[], None] | None = None,
        graceful_shutdown_timeout: float = 2.0,
        output_framework: str | type[ComputeFramework] | None = None,
    ) -> RunResult:
        """
        Run feature computation in one step.

        Args:
            features: Features to compute.
            compute_frameworks: Ordered list of compute frameworks to use; cheapest plan first, then list order.
            links: Links between feature groups.
            data_access_collection: Data access configuration.
            parallelization_modes: Parallelization modes.
            flight_server: Flight server for distributed processing.
            function_extender: Function extenders.
            global_filter: Global filter configuration.
            api_data: Runtime API data as ``{"KeyName": {"column": [values]}}``.
                KeyName is an arbitrary label grouping related columns into
                one input source (e.g. ``"CustomerData"``). During feature
                resolution, columns listed under a KeyName are matched to
                requested features by name. Multiple KeyNames allow passing
                independent datasets in a single call. Each set returns its own
                result frame (order not guaranteed); a column name shared by two
                sets raises ``SetupConfigurationError``.
            plugin_collector: Plugin collector.
            copy_features: Deep copy features (default True); False shallow-copies each Feature.
            strict_type_enforcement: If True, enforce strict type matching for typed features.
            carrier: Opaque W3C trace-context carrier dict, forwarded to every ``HookContext``.
            child_bootstrap: Picklable, no-argument callable run once in a spawned
                MULTIPROCESSING worker before it processes its first command.
            graceful_shutdown_timeout: Seconds a MULTIPROCESSING worker gets to run its
                extenders' close() before being terminated, shared across every extender in
                that worker. Also the longest a cancelled THREADING run waits for step threads.

        Returns:
            ``RunResult``, a list of computed results, one per step that produced requested output, in
            ``result.plan`` order with twins in request order. Each element is a compute-framework object
            (e.g. ``pd.DataFrame``, ``pa.Table``) containing only the columns
            for the requested features resolved by that group. When all
            requested features resolve to a single group, the list has one
            element. ``result.plan`` exposes the resolved plan of this run, and
            ``result.frames()`` pairs each result with the ``PlanStep`` that produced it.
            ``result.run_id``/``result.plan_id`` are the run's ``HookContext`` ids.

        Example:
            result = mloda.run_all(
                features,
                api_data={"UserQuery": {"row_index": [0], "query": ["hello"]}}
            )
        """
        with _plan_origin("run_all"):
            session = cls.prepare(
                features,
                compute_frameworks,
                links,
                data_access_collection,
                global_filter,
                api_data=api_data,
                plugin_collector=plugin_collector,
                copy_features=copy_features,
                strict_type_enforcement=strict_type_enforcement,
                column_ordering=column_ordering,
                parallelization_modes=parallelization_modes,
                function_extender=function_extender,
                output_framework=output_framework,
            )
        return session.run(
            api_data=api_data,
            parallelization_modes=parallelization_modes,
            flight_server=flight_server,
            carrier=carrier,
            child_bootstrap=child_bootstrap,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
        )

    @classmethod
    def stream_all(
        cls,
        features: Features | Sequence[Feature | str],
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        parallelization_modes: set[ParallelizationMode] = {ParallelizationMode.SYNC},
        flight_server: Any | None = None,
        function_extender: set[Extender] | None = None,
        global_filter: GlobalFilter | None = None,
        api_data: dict[str, dict[str, Any]] | None = None,
        plugin_collector: PluginCollector | None = None,
        copy_features: bool = True,
        strict_type_enforcement: bool = False,
        column_ordering: str | None = None,
        carrier: dict[str, str] | None = None,
        child_bootstrap: Callable[[], None] | None = None,
        graceful_shutdown_timeout: float = 2.0,
        output_framework: str | type[ComputeFramework] | None = None,
    ) -> ResultStream:
        """Stream results at feature-group granularity.

        Like ``run_all`` but yields each feature group's result as it completes.
        ``list(stream_all(...))`` carries the same elements as ``run_all(...)``. Planning happens
        eagerly at the call; the returned ``ResultStream`` exposes ``plan`` before iteration.
        ``carrier``/``child_bootstrap``/``graceful_shutdown_timeout`` behave as in ``run_all``. Unlike
        ``run_all``, it yields in completion order, which can differ from ``run_all``'s list order.

        Returns:
            ``ResultStream`` yielding one complete result per feature group; ``stream.frames()`` pairs each
            result with the ``PlanStep`` that produced it. ``stream.run_id``/``stream.plan_id`` are the run's
            ``HookContext`` ids, set before iteration.
        """
        with _plan_origin("stream_all"):
            session = cls.prepare(
                features,
                compute_frameworks,
                links,
                data_access_collection,
                global_filter,
                api_data=api_data,
                plugin_collector=plugin_collector,
                copy_features=copy_features,
                strict_type_enforcement=strict_type_enforcement,
                column_ordering=column_ordering,
                parallelization_modes=parallelization_modes,
                function_extender=function_extender,
                output_framework=output_framework,
            )
        return session.stream_run(
            api_data=api_data,
            parallelization_modes=parallelization_modes,
            flight_server=flight_server,
            carrier=carrier,
            child_bootstrap=child_bootstrap,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
        )

    @classmethod
    def prepare(
        cls,
        features: Features | Sequence[Feature | str],
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        global_filter: GlobalFilter | None = None,
        api_data: dict[str, dict[str, Any]] | None = None,
        plugin_collector: PluginCollector | None = None,
        copy_features: bool = True,
        strict_type_enforcement: bool = False,
        column_ordering: str | None = None,
        parallelization_modes: set[ParallelizationMode] | None = None,
        function_extender: set[Extender] | None = None,
        output_framework: str | type[ComputeFramework] | None = None,
    ) -> "mlodaAPI":
        """Build an execution plan without running it.

        Returns a configured mlodaAPI session. Call ``session.run()`` to execute,
        optionally passing fresh ``api_data`` each time. ``parallelization_modes`` are also the
        default for ``run()``/``stream_run()``.
        """
        return cls(
            features,
            compute_frameworks,
            links,
            data_access_collection,
            global_filter,
            api_data=api_data,
            plugin_collector=plugin_collector,
            copy_features=copy_features,
            strict_type_enforcement=strict_type_enforcement,
            column_ordering=column_ordering,
            parallelization_modes=parallelization_modes,
            function_extender=function_extender,
            output_framework=output_framework,
        )

    @classmethod
    def explain(
        cls,
        features: Features | Sequence[Feature | str],
        *,
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        global_filter: GlobalFilter | None = None,
        api_data: dict[str, dict[str, Any]] | None = None,
        plugin_collector: PluginCollector | None = None,
        copy_features: bool = True,
        strict_type_enforcement: bool = False,
        column_ordering: str | None = None,
        parallelization_modes: set[ParallelizationMode] | None = None,
        function_extender: set[Extender] | None = None,
        output_framework: str | type[ComputeFramework] | None = None,
    ) -> list[PlanStep]:
        """Resolve the execution plan without executing it.

        Same as ``prepare(...).resolved_plan()``: no feature is computed. The plan is re-resolved
        from scratch, so this answers "what would this request resolve to", not "what did a previous
        ``run_all`` execute". To mirror a ``run_all`` resolution, pass the same
        ``parallelization_modes``: ``run_all`` defaults to ``{ParallelizationMode.SYNC}`` while
        ``prepare``/``explain`` default to None, and ``SetupComputeFramework`` filters compute
        frameworks by mode.

        Every parameter after ``features`` is keyword-only.
        """
        with _plan_origin("explain"):
            session = cls.prepare(
                features,
                compute_frameworks,
                links,
                data_access_collection,
                global_filter,
                api_data=api_data,
                plugin_collector=plugin_collector,
                copy_features=copy_features,
                strict_type_enforcement=strict_type_enforcement,
                column_ordering=column_ordering,
                parallelization_modes=parallelization_modes,
                function_extender=function_extender,
                output_framework=output_framework,
            )
        return session.resolved_plan()

    @classmethod
    def diagnose(
        cls,
        features: Features | Sequence[Feature | str],
        *,
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None = None,
        links: set[Link] | None = None,
        data_access_collection: DataAccessCollection | None = None,
        global_filter: GlobalFilter | None = None,
        api_data: dict[str, dict[str, Any]] | None = None,
        plugin_collector: PluginCollector | None = None,
        copy_features: bool = True,
        strict_type_enforcement: bool = False,
        column_ordering: str | None = None,
        parallelization_modes: set[ParallelizationMode] | None = None,
        function_extender: set[Extender] | None = None,
        output_framework: str | type[ComputeFramework] | None = None,
    ) -> ResolutionDiagnosis:
        """Whole-request resolution preflight that does not raise on resolution or setup failures.

        Runs the same eager planning as prepare() but projects the outcome instead of raising: on success
        records equals resolution_report() with complete True; on a resolution failure records holds the
        features resolved before the failing one (from the error payload, capped at PARTIAL_RECORDS_CAP on
        huge requests) plus that feature's EvaluationResult and rendered message. A SetupConfigurationError
        (any invalid request argument caught during session setup, before planning, for example an invalid
        column_ordering or an unknown compute framework name) yields only the message. Environment-build
        failures (EnvironmentPreconditionError, RedefinitionConflictError, FrameworkDeclarationError),
        compute-framework pin misuse (ComputeFrameworkPinError) and SourcePointerError are likewise projected into
        the diagnosis instead of raising (an environment failure found after planning, a missing connection, also
        carries the resolved records); any other error propagates, including an exception a breaking extender
        raises unless it is one of the types above. Every parameter after features is keyword-only.
        The message is credential-scrubbed; an escaping exception has collection secrets masked.
        """
        literals = frozenset() if data_access_collection is None else data_access_collection.secret_literals()
        # identity stays empty so plan identities and hashes match prepare() (session redaction registers identity)
        with registered_secrets_scope(literals, frozenset()), redact_escaping_exception():
            diagnosis = cls._diagnose(
                features,
                compute_frameworks=compute_frameworks,
                links=links,
                data_access_collection=data_access_collection,
                global_filter=global_filter,
                api_data=api_data,
                plugin_collector=plugin_collector,
                copy_features=copy_features,
                strict_type_enforcement=strict_type_enforcement,
                column_ordering=column_ordering,
                parallelization_modes=parallelization_modes,
                function_extender=function_extender,
                output_framework=output_framework,
            )
            if diagnosis.message is None:
                return diagnosis
            return replace(diagnosis, message=scrub_credentials(diagnosis.message))

    @classmethod
    def _diagnose(
        cls,
        features: Features | Sequence[Feature | str],
        *,
        compute_frameworks: Sequence[str | type[ComputeFramework]] | None,
        links: set[Link] | None,
        data_access_collection: DataAccessCollection | None,
        global_filter: GlobalFilter | None,
        api_data: dict[str, dict[str, Any]] | None,
        plugin_collector: PluginCollector | None,
        copy_features: bool,
        strict_type_enforcement: bool,
        column_ordering: str | None,
        parallelization_modes: set[ParallelizationMode] | None,
        function_extender: set[Extender] | None,
        output_framework: str | type[ComputeFramework] | None,
    ) -> ResolutionDiagnosis:
        try:
            with _plan_origin("diagnose"):
                session = cls(
                    features,
                    compute_frameworks,
                    links,
                    data_access_collection,
                    global_filter,
                    api_data=api_data,
                    plugin_collector=plugin_collector,
                    copy_features=copy_features,
                    strict_type_enforcement=strict_type_enforcement,
                    column_ordering=column_ordering,
                    parallelization_modes=parallelization_modes,
                    function_extender=function_extender,
                    output_framework=output_framework,
                )
        except FeatureResolutionError as error:
            return ResolutionDiagnosis(
                records=list(error.partial_records),
                complete=False,
                feature_name=error.feature_name,
                failed_result=deepcopy(error.result),
                message=str(error),
                resolving_path=error.resolving_path,
            )
        except (
            ComputeFrameworkPinError,
            SourcePointerError,
            RedefinitionConflictError,
            FrameworkDeclarationError,
        ) as error:
            return ResolutionDiagnosis(records=[], complete=False, message=str(error))
        except EnvironmentPreconditionError as error:
            return ResolutionDiagnosis(records=list(error.partial_records), complete=False, message=str(error))
        except SetupConfigurationError as error:
            return ResolutionDiagnosis(records=[], complete=False, message=str(error))
        return ResolutionDiagnosis(records=session.resolution_report(), complete=True)

    def resolved_plan(self) -> list[PlanStep]:
        """Return the resolved execution plan of this session as ``PlanStep`` records.

        Available after ``prepare()`` and unchanged by ``run()``. Steps are in dependency order,
        independent ones sorted by content.
        """
        return list(self._plan_steps)

    def _resolve_plan_steps(self) -> list[PlanStep]:
        with self._credential_redaction():
            execution_plan = self._execution_plan()
            engine = cast(Engine, self.engine)
            return build_plan_steps(
                execution_plan,
                execution_plan.resolved_join_plan,
                specialized_from=engine.specialized_from,
                output_framework=engine.output_framework,
                auto_handles=(
                    () if engine.data_access_collection is None else engine.data_access_collection.auto_handles
                ),
            )

    def describe_columns(self, step: PlanStep) -> dict[str, DataType | None]:
        """Read the step's source columns from this session, so the PlanStep stays credential-free.

        Opens the source outside a run (no input-data-load hooks).
        """
        with self._credential_redaction():
            group, match, _, options = source_of(self._execution_plan(), step)
            return group.describe_columns(match, options=options)

    def count_rows(self, step: PlanStep) -> int | None:
        """Count the step's source rows from this session, so the PlanStep stays credential-free.

        Opens the source outside a run (no input-data-load hooks).
        """
        with self._credential_redaction():
            group, match, compute_framework, options = source_of(self._execution_plan(), step)
            return group.count_rows(match, compute_framework, options=options)

    def _execution_plan(self) -> ExecutionPlan:
        if self.engine is None:
            raise ValueError("Internal error: engine not initialized. This is likely a bug in mloda.")
        return self.engine.execution_planner

    def resolution_report(self) -> list[ResolutionRecord]:
        """Return this session's per-feature resolution records, captured during planning.

        Available after ``prepare()`` and unchanged by ``run()``. Mirrors ``resolved_plan()``.
        """
        if self.engine is None:
            raise ValueError("Internal error: engine not initialized. This is likely a bug in mloda.")
        return deepcopy(self.engine.resolution_records)

    def _credential_handle_scope(self) -> tuple[list[FeatureGroupStep], set[str], set[str]]:
        """The plan's steps, the handles they declare and the handles a source step binds at prepare."""
        plan = self._execution_plan()
        steps = [s for s in plan if isinstance(s, FeatureGroupStep)]
        return (
            steps,
            {h for s in steps for h in s.credential_handles},
            set(plan.source_bound_handles(self.data_access_collection)),
        )

    @property
    def run_surface(self) -> RunSurface:
        """What ``run()`` accepts: api_data columns, artifact inputs, runtime parameters and credential handles."""
        with self._credential_redaction():
            _, declared, bound = self._credential_handle_scope()
            groups = {
                key: {group.__name__ for group, _ in entries}
                for key, entries in self._declared_runtime_parameters().items()
            }
            return RunSurface(
                api_data={name: tuple(sorted(columns)) for name, columns in self._api_data_columns.items()},
                artifacts=self.artifact_inputs,
                parameters={key: tuple(sorted(names)) for key, names in groups.items()},
                credentials=tuple(sorted(declared - bound)),
            )

    def _run_collection(
        self, credentials: Mapping[str, Any] | None
    ) -> tuple[DataAccessCollection | None, tuple[str, ...]]:
        """Refuse bad per-run credentials; return the collection copy with them applied (None: no change) and names."""
        if credentials is not None and not isinstance(credentials, Mapping):
            raise ValueError(
                f"credentials must be a mapping of {{handle: credential}}, got {type(credentials).__name__}."
            )
        for handle in credentials or ():
            if not isinstance(handle, str):
                raise ValueError(f"credentials keys must be str handle names, got {type(handle).__name__}.")
        if not credentials:
            return None, ()
        steps, declared, bound = self._credential_handle_scope()
        for handle in credentials:
            if handle in bound:
                raise ValueError(
                    f"Credential handle '{handle}' is bound by a source step when the session is prepared, so it "
                    f"cannot take a per-run value. Prepare a new session to change it."
                )
            if handle not in declared:
                raise ValueError(
                    f"Credential handle '{handle}' is not declared by any step of this session. "
                    f"Declared handles: {sorted(declared)}."
                )
        base = self.data_access_collection or DataAccessCollection()
        merged = base.with_credentials(credentials)
        for step in steps:
            if set(step.credential_handles) & set(credentials):
                validate_credential_handles(step.feature_group, step.features.options or Options(), merged)
        return merged, tuple(sorted(credentials))

    def _run_inputs(
        self,
        api_data: dict[str, dict[str, Any]] | None,
        artifacts: Mapping[str, Any] | None,
        run_parameters: Mapping[str, Any],
        credentials: tuple[str, ...],
    ) -> RunInputs:
        """Names and masked parameter values of this run's inputs."""
        effective = api_data if api_data is not None else self.api_data
        return RunInputs(
            api_data=tuple(sorted(map(str, effective or ()))),
            artifacts=tuple(sorted(artifacts or ())),
            parameters={key: _record_value(key, value) for key, value in run_parameters.items()},
            credentials=credentials,
        )

    def _build_run_context(
        self,
        carrier: dict[str, str] | None,
        child_bootstrap: Callable[[], None] | None,
        graceful_shutdown_timeout: float = 2.0,
        run_inputs: RunInputs | None = None,
    ) -> RunContext:
        """Derive this run's context from the engine's plan-time base."""
        if self.engine is None:
            raise ValueError("Internal error: engine not initialized. This is likely a bug in mloda.")
        identity = current_verified_context() or self.plan_context
        return replace(
            self.engine.run_context,
            run_id=generate_run_id(),
            started_at=datetime.now(UTC),
            carrier=carrier,
            child_bootstrap=child_bootstrap,
            graceful_shutdown_timeout=graceful_shutdown_timeout,
            tenant_id=identity.tenant_id,
            project_id=identity.project_id,
            principal=identity.principal,
            run_inputs=run_inputs or RunInputs(),
            structure_hash=self.plan_context.structure_hash,
            content_hash=self.plan_context.content_hash,
        )

    def _run_modes(self, modes: set[ParallelizationMode] | None) -> set[ParallelizationMode]:
        if modes is not None:
            return modes
        if self._prepared_modes is not None:
            return set(self._prepared_modes)
        return {ParallelizationMode.SYNC}

    def run(
        self,
        api_data: dict[str, dict[str, Any]] | None = None,
        parallelization_modes: set[ParallelizationMode] | None = None,
        flight_server: Any | None = None,
        artifacts: dict[str, Any] | None = None,
        carrier: dict[str, str] | None = None,
        child_bootstrap: Callable[[], None] | None = None,
        graceful_shutdown_timeout: float = 2.0,
        credentials: Mapping[str, Any] | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> RunResult:
        """Run the prepared session; return a ``RunResult`` (plan order, twins in request order, run/plan ids).

        Can be called multiple times on the same session with different ``api_data``
        and/or ``artifacts`` to re-run the execution plan against new inputs.

        Args:
            api_data: Fresh runtime data, replacing any data from prepare().
            parallelization_modes: Defaults to the modes given to prepare(), else SYNC; a passed set overrides
                them for this run.
            flight_server: Flight server for MULTIPROCESSING data transfer, required when a step runs in a
                worker process; ignored otherwise.
            artifacts: A previous run's ``RunResult.artifacts``; keys must be artifact inputs of this
                plan (see ``artifact_inputs``). When provided, feature groups with matching artifact names
                switch to load mode for this run, enabling train-then-predict
                workflows without re-preparing.
            carrier/child_bootstrap: See ``run_all``. Like ``run_id`` (minted per
                call), ``carrier`` may differ on each ``run()`` call.
            graceful_shutdown_timeout: Seconds a MULTIPROCESSING worker gets to run its
                extenders' ``close()`` before being terminated, shared across every extender in
                that worker. Also the longest a cancelled THREADING run waits for step threads.
            credentials: ``{handle: Credential | dict}`` replacing declared handles' values for this run only.
            parameters: ``{key: value}`` replacing declared runtime parameters for this run only.
        """
        modes = self._run_modes(parallelization_modes)
        with run_boundary():
            with self._credential_redaction():
                run_dac, names = self._run_collection(credentials)
            with self._credential_redaction(self._secret_literals(run_dac), self._identity_literals(run_dac)):
                run_parameters = self._run_parameters(parameters)
                run_inputs = self._run_inputs(api_data, artifacts, run_parameters, names)
                run_context = self._build_run_context(carrier, child_bootstrap, graceful_shutdown_timeout, run_inputs)
                plan = list(self._plan_snapshot())
                runner = self._batch_run(
                    modes,
                    flight_server,
                    api_data=api_data,
                    artifacts=artifacts,
                    run_context=run_context,
                    run_dac=run_dac,
                    run_parameters=run_parameters,
                )
                items = self._plan_ordered_items(runner, plan)
            return RunResult(
                [r for _, r in items],
                plan,
                items,
                run_id=run_context.run_id,
                plan_id=self.plan_id,
                connection_handles=dict(self._connection_handles),
                outcome=runner.outcome,
            )

    def stream_run(
        self,
        api_data: dict[str, dict[str, Any]] | None = None,
        parallelization_modes: set[ParallelizationMode] | None = None,
        flight_server: Any | None = None,
        artifacts: dict[str, Any] | None = None,
        carrier: dict[str, str] | None = None,
        child_bootstrap: Callable[[], None] | None = None,
        graceful_shutdown_timeout: float = 2.0,
        credentials: Mapping[str, Any] | None = None,
        parameters: Mapping[str, Any] | None = None,
    ) -> ResultStream:
        """Execute the prepared session and stream each feature group's result as it completes.

        Returns a ``ResultStream`` carrying the run's ``run_id``/``plan_id``. carrier/child_bootstrap and the
        active verified_context() scope are read here, at call time, not at first iteration: a function whose
        body itself contains ``yield`` only starts executing on first iteration, which would defer that read
        past the caller's intended scope. ``parallelization_modes``, ``flight_server``, ``credentials`` and
        ``parameters`` are as in ``run()``; credentials and parameters are refused, and MULTIPROCESSING preflights
        raise, at the call.
        """
        modes = self._run_modes(parallelization_modes)
        with run_boundary():
            with self._credential_redaction():
                run_dac, names = self._run_collection(credentials)
            with self._credential_redaction(self._secret_literals(run_dac), self._identity_literals(run_dac)):
                run_parameters = self._run_parameters(parameters)
                run_inputs = self._run_inputs(api_data, artifacts, run_parameters, names)
                run_context = self._build_run_context(carrier, child_bootstrap, graceful_shutdown_timeout, run_inputs)
                plan = list(self._plan_snapshot())
            stream_outcome = _StreamOutcome()
            stream = self._start_stream(
                api_data,
                modes,
                flight_server,
                artifacts,
                run_context,
                run_dac,
                stream_outcome,
                run_parameters,
            )
        return ResultStream(stream, plan, run_id=run_context.run_id, plan_id=self.plan_id, outcome=stream_outcome)

    def _start_stream(
        self,
        api_data: dict[str, dict[str, Any]] | None,
        parallelization_modes: set[ParallelizationMode],
        flight_server: Any | None,
        artifacts: dict[str, Any] | None,
        run_context: RunContext,
        run_dac: DataAccessCollection | None,
        stream_outcome: _StreamOutcome,
        run_parameters: Mapping[str, Any],
    ) -> Generator[Any, None, None]:
        """Callers build ``run_context`` at call time; no yield here, so a refusal at run start raises at the call."""
        _api_data = api_data if api_data is not None else self.api_data
        with self._credential_redaction(self._secret_literals(run_dac), self._identity_literals(run_dac)):
            self._validate_run_api_data(_api_data)
            artifact_bindings = self._artifact_bindings(artifacts)
        stream = self._stream_run_results(
            flight_server,
            parallelization_modes,
            _api_data,
            artifact_bindings,
            run_context,
            run_dac,
            stream_outcome,
            run_parameters,
        )
        # Primes the generator so a refusal at run start raises here, not on first iteration.
        next(stream)
        return stream

    def _start_run(self, run_context: RunContext) -> None:
        """Refuse an unguarded identity change, then fire on_run_start."""
        if not self._extenders:
            return
        plan = self.plan_context
        identity_changed = (run_context.tenant_id, run_context.project_id, run_context.principal) != (
            plan.tenant_id,
            plan.project_id,
            plan.principal,
        )
        if identity_changed:
            gates = [e for e in self._extenders if e.never_fall_back and any(h in e.wraps() for h in _PLAN_TIME_HOOKS)]
            if gates and not any(type(gate).on_run_start is not Extender.on_run_start for gate in gates):
                raise GateBypassError(
                    "The run identity differs from the plan identity and no never_fall_back extender "
                    "overrides on_run_start to check it."
                )
        call_run_start_hook(self._extenders, run_context, plan, self._plan_snapshot())

    def _plan_snapshot(self) -> tuple[PlanStep, ...]:
        return self._plan_steps

    def _complete_run(self, run_context: RunContext, outcome: LifecycleOutcome) -> None:
        call_run_complete_hook(self._extenders, run_context, outcome)

    def _stream_run_results(
        self,
        flight_server: Any | None,
        parallelization_modes: set[ParallelizationMode],
        api_data: dict[str, dict[str, Any]] | None,
        artifact_bindings: dict[UUID, ArtifactBinding],
        run_context: RunContext,
        run_dac: DataAccessCollection | None,
        stream_outcome: _StreamOutcome,
        run_parameters: Mapping[str, Any],
    ) -> Generator[Any, None, None]:
        """Deferred half of ``stream_run``: the priming yield separates run start from computation."""
        outcome = LifecycleOutcome("succeeded")
        literals = self._secret_literals(run_dac)
        identity = self._identity_literals(run_dac)
        try:
            with self._credential_redaction(literals, identity):
                self._start_run(run_context)
                runner = self._setup_engine_runner(parallelization_modes, flight_server, run_dac)
                runner.preflight_multiprocessing(parallelization_modes, self._prepared_extenders(), run_context)
            yield None
            try:
                with self._credential_redaction(literals, identity):
                    self._enter_runner_context(
                        runner,
                        parallelization_modes,
                        api_data,
                        artifact_bindings=artifact_bindings,
                        run_context=run_context,
                        run_parameters=run_parameters,
                    )
                stream = runner.compute_stream()
                try:
                    while True:
                        # The scope never spans the yield, so it cannot leak into the caller between items.
                        with self._credential_redaction(literals, identity):
                            item = next(stream, None)
                        if item is None:
                            break
                        yield item
                finally:
                    with self._credential_redaction(literals, identity):
                        stream.close()
            finally:
                with self._credential_redaction(literals, identity):
                    self._exit_runner_context(runner)
                    stream_outcome.value = runner.outcome
        except GeneratorExit:
            outcome = LifecycleOutcome("cancelled")
            raise
        except BaseException as error:
            outcome = error_outcome(error)
            if self._extenders:
                note_mloda_id(error, "run_id", run_context.run_id)
            raise
        finally:
            with self._credential_redaction(literals, identity):
                self._complete_run(run_context, outcome)

    def _batch_run(
        self,
        parallelization_modes: set[ParallelizationMode] = {ParallelizationMode.SYNC},
        flight_server: Any | None = None,
        api_data: dict[str, Any] | None = None,
        artifacts: dict[str, Any] | None = None,
        run_context: RunContext | None = None,
        run_dac: DataAccessCollection | None = None,
        run_parameters: Mapping[str, Any] | None = None,
    ) -> ExecutionOrchestrator:
        """Sets up the engine runner and runs the engine computation."""
        # Use stored api_data if not explicitly provided
        _api_data = api_data if api_data is not None else self.api_data
        self._validate_run_api_data(_api_data)
        artifact_bindings = self._artifact_bindings(artifacts)
        if run_context is None:
            run_context = self._build_run_context(None, None)
        outcome = LifecycleOutcome("succeeded")
        try:
            self._start_run(run_context)
            runner = self._setup_engine_runner(parallelization_modes, flight_server, run_dac)
            self._run_engine_computation(
                runner,
                parallelization_modes,
                _api_data,
                artifact_bindings=artifact_bindings,
                run_context=run_context,
                run_parameters=run_parameters,
            )
            return runner
        except BaseException as error:
            outcome = error_outcome(error)
            if self._extenders:
                note_mloda_id(error, "run_id", run_context.run_id)
            raise
        finally:
            self._complete_run(run_context, outcome)

    def _run_engine_computation(
        self,
        runner: ExecutionOrchestrator,
        parallelization_modes: set[ParallelizationMode] = {ParallelizationMode.SYNC},
        api_data: dict[str, Any] | None = None,
        artifact_bindings: dict[UUID, ArtifactBinding] | None = None,
        run_context: RunContext | None = None,
        run_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Runs the engine computation within a context manager."""
        if not isinstance(runner, ExecutionOrchestrator):
            raise ValueError("Internal error: execution orchestrator not initialized. This is likely a bug in mloda.")

        try:
            self._enter_runner_context(
                runner,
                parallelization_modes,
                api_data,
                artifact_bindings=artifact_bindings,
                run_context=run_context,
                run_parameters=run_parameters,
            )
            runner.compute()
        finally:
            self._exit_runner_context(runner)

    def _prepared_extenders(self) -> set[Extender] | None:
        """The engine's prepare-time extender set, or None when empty."""
        if self.engine is None:
            raise ValueError("Internal error: engine not initialized. This is likely a bug in mloda.")
        return self.engine.function_extender or None

    def _enter_runner_context(
        self,
        runner: ExecutionOrchestrator,
        parallelization_modes: set[ParallelizationMode],
        api_data: dict[str, Any] | None,
        artifact_bindings: dict[UUID, ArtifactBinding] | None = None,
        run_context: RunContext | None = None,
        run_parameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Passes the runner the engine's prepare-time extender set."""
        function_extender = self._prepared_extenders()
        if run_context is None:
            run_context = self._build_run_context(None, None)
        runner.__enter__(
            parallelization_modes, function_extender, api_data, artifact_bindings, run_context, run_parameters
        )

    def _exit_runner_context(self, runner: ExecutionOrchestrator) -> None:
        """Exits the runner context."""
        runner.__exit__(None, None, None)
        # Drop the per-run collection so a kept runner never holds a fresh credential.
        runner.data_access_collection = None
        if hasattr(runner, "executor"):
            runner.executor.data_access_collection = None

    def _create_engine(self, request_aliases: Sequence[tuple[Feature, Feature]] = ()) -> Engine:
        engine = Engine(
            self.features,
            self.compute_framework,
            self.links,
            self.data_access_collection,
            self.global_filter,
            self.plugin_collector,
            column_ordering=self.column_ordering,
            function_extender=self._extenders,
            plan_context=self.plan_context,
            framework_preference=self.framework_preference,
            output_framework=self.output_framework,
            request_aliases=request_aliases,
        )
        if not isinstance(engine, Engine):
            raise ValueError("Engine initialization failed.")
        return engine

    def _setup_engine_runner(
        self,
        parallelization_modes: set[ParallelizationMode] = {ParallelizationMode.SYNC},
        flight_server: Any | None = None,
        run_dac: DataAccessCollection | None = None,
    ) -> ExecutionOrchestrator:
        """Sets up the engine runner based on parallelization mode."""
        if self.engine is None:
            raise ValueError("Internal error: engine not initialized. This is likely a bug in mloda.")

        runner = (
            self.engine.compute(flight_server, run_dac)
            if ParallelizationMode.MULTIPROCESSING in parallelization_modes
            else self.engine.compute(data_access_collection=run_dac)
        )

        if not isinstance(runner, ExecutionOrchestrator):
            raise ValueError("ExecutionOrchestrator initialization failed.")

        return runner

    def _plan_ordered_items(self, runner: Any, plan: list[PlanStep]) -> list[tuple[UUID, Any]]:
        """Plan order, except that the slots of twin steps (sharing a requested name) are refilled in request order."""
        position = {step.step_uuid: index for index, step in enumerate(plan)}
        items = sorted(runner.get_result_items(), key=lambda item: position.get(item[0], len(position)))
        steps = {step.step_uuid: step for step in plan}
        known = [item for item in items if item[0] in steps]

        bases = {item[0]: {name.split("~")[0] for name in steps[item[0]].requested_feature_names} for item in known}
        users: dict[str, set[UUID]] = defaultdict(set)
        for uuid, names in bases.items():
            for name in names:
                users[name].add(uuid)
        twins = [item for item in known if any(users[n] != {item[0]} for n in bases[item[0]])]
        if len(twins) < 2:
            return items
        handles = dict(self._connection_handles)

        indices = request_indices(list(self.features.collection), [steps[o[0]] for o in twins], handles, strict=True)

        def request_index(item: tuple[UUID, Any]) -> int:
            return min(indices.get(item[0], (len(self.features.collection),)))

        refill = iter(sorted(twins, key=request_index))
        twin_ids = {id(item) for item in twins}
        return [next(refill) if id(item) in twin_ids else item for item in items]

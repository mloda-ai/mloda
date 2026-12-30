import contextlib
import contextvars
import functools
import pickle  # nosec B403
import time
from abc import ABC
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from typing import Any, ClassVar, NamedTuple, NoReturn, final, get_origin
from uuid import UUID, uuid4
from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnClassifier,
    ColumnSemantics,
    classify,
)
from mloda.core.abstract_plugins.components.connection_requirement import ConnectionRequirement
from mloda.core.abstract_plugins.components.credential_access import (
    CredentialFieldMissing,
    CredentialReadRefused,
    hidden_credentials,
    readable,
)
from mloda.core.abstract_plugins.components.credential_handle import unset_credential_handle_options
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.divergence import (
    Cause,
    Divergence,
    DivergenceKind,
    DivergenceSource,
    TemporalLimit,
    stamped,
)
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.components.framework_transformer.cfw_transformer import (
    ComputeFrameworkTransformer,
)
from mloda.core.abstract_plugins.components.merge.base_merge_engine import BaseMergeEngine
from mloda.core.abstract_plugins.components.declared_attributes import read_declared_attributes
from mloda.core.abstract_plugins.components.read_only_dict import _frozen_dict
from mloda.core.abstract_plugins.components.subclass_registry import SubclassRegistry
from mloda.core.abstract_plugins.components.utils import as_str, is_nominal_subclass, safe_field
from mloda.core.abstract_plugins.components.var_scope import VarScope
from mloda.core.abstract_plugins.components.validators.missing_input_validator import (
    InputCheck,
    MissingInputFeatureError,
)
from mloda.core.abstract_plugins.function_extender import (
    Extender,
    ExtenderHook,
    _invoke_extender,
    build_hook_extenders,
)
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.input_data.input_data_descriptor import InputDataDescriptor
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.abstract_plugins.input_data_load_marker import InputDataLoadMarker, current_input_data_load_marker
from mloda.core.abstract_plugins.hook_context import (
    HookContext,
    OutputSchema,
    _HookContextTemplates,
    _no_rows,
    input_data_load_gate_scope,
    instrument,
)
from mloda.core.abstract_plugins.run_context import RunContext
from mloda.core.filter.filter_engine import BaseFilterEngine
from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.optional_dependency import loaded, require
from mloda.core.runtime.flight.flight_server import FlightServer

_PYARROW_REASON = "this operation"

_DEGRADED: Any = object()

_registry: SubclassRegistry[type["ComputeFramework"]] = SubclassRegistry()

_current_compute_framework: ContextVar["ComputeFramework | None"] = ContextVar(
    "_current_compute_framework", default=None
)


class _StepFacts(NamedTuple):
    """Per-step facts fixed before the feature group's code runs."""

    step_uuid: UUID | None
    credential_handles: tuple[str, ...]
    bound_credential_handle: str | None
    feature_names: tuple[str, ...]
    specialized_from: tuple[str, ...]
    implementation: Any
    input_data_match: Any
    divergences: Any
    allowed_variants: tuple[str, ...]
    declared_inputs: tuple[frozenset[str] | None, Any] | None
    templates: _HookContextTemplates | None = None

    @classmethod
    def of(cls, features: Any, templates: _HookContextTemplates | None = None) -> "_StepFacts":
        declared_inputs = None
        if features.prepared and features.declared_input_features_resolved:
            edges = features.declared_input_feature_edges
            declared_inputs = (
                features.declared_input_feature_names,
                _frozen_dict(edges) if edges is not None else None,
            )
        return cls(
            features.step_uuid,
            features.credential_handles,
            features.bound_credential_handle,
            tuple(str(name) for name in features.get_all_names()),
            getattr(features, "specialized_from", ()),
            features.implementation,
            features.input_data_match,
            features.divergences,
            features.allowed_variants,
            declared_inputs,
            templates,
        )


def _hook_run_fields(
    framework: Any, feature_group_cls: Any, input_check: InputCheck | None, step_uuid: UUID | None
) -> dict[str, Any]:
    """The per-call HookContext fields, shared by the cold build and the template hit path."""
    return {
        "rows_in": safe_field(lambda: framework._row_count(framework.data), None),
        "input_check": input_check,
        "run_id": framework.run_context.run_id,
        "plan_id": framework.run_context.plan_id,
        "structure_hash": framework.run_context.structure_hash,
        "content_hash": framework.run_context.content_hash,
        "twin_key": framework.run_context._twin_keys.get(step_uuid) if step_uuid is not None else None,
        "carrier": framework.run_context.carrier,
        "tenant_id": framework.run_context.tenant_id,
        "project_id": framework.run_context.project_id,
        "principal": framework.run_context.principal,
        "worker_index": framework.worker_index,
        "plugin_version": (framework.run_context.plugin_versions or {}).get(feature_group_cls.__module__),
    }


def _timed(method: Callable[..., Any], features: Any) -> Callable[..., Any]:
    """Wrap ``method`` to stamp its wall-clock seconds on ``features`` after a successful return."""

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = method(*args, **kwargs)
        features._calculate_seconds = time.perf_counter() - start
        return result

    return wrapper


def _then_save(
    method: Callable[..., Any], after_calculate: Callable[[], None], saving: list[bool]
) -> Callable[..., Any]:
    """Wrap ``method`` to run ``after_calculate`` right after it returns, holding ``saving`` set only while it runs."""

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        saving[0] = False
        result = method(*args, **kwargs)
        saving[0] = True
        after_calculate()
        # stays set when the saver raises, so the outer except re-raises it unchanged
        saving[0] = False
        return result

    return wrapper


def framework_rank_key(
    positions: Mapping[type["ComputeFramework"], int],
) -> Callable[[type["ComputeFramework"]], tuple[int, int, str, str, str]]:
    """Total-order key: listed position, connection rank, then class name, module, qualname."""
    unlisted = max(positions.values(), default=-1) + 1

    def key(framework: type["ComputeFramework"]) -> tuple[int, int, str, str, str]:
        return (
            positions.get(framework, unlisted),
            _CONNECTION_RANK[framework.connection_requirement()],
            framework.get_class_name(),
            framework.__module__,
            framework.__qualname__,
        )

    return key


def _python_dtype(values: Any) -> str | None:
    """Type name of the first non-None value in a column; None when every value is None."""
    for value in values:
        if value is not None:
            return type(value).__name__
    return None


def _dict_output_schema(data: dict[Any, Any]) -> OutputSchema | None:
    """Schema of the dict interchange shape; a column whose values cannot be iterated keeps a None dtype."""
    if not data:
        return None
    return tuple((str(key), safe_field(lambda: _python_dtype(data[key]), None)) for key in sorted(data, key=str))


_SEAL_FLAG = "_run_context_sealed"
_SEALED_ATTRS = frozenset(
    {
        "run_context",
        "worker_index",
        "function_extender",
        "_hook_extenders",
        "_calculate_context",
        "_calculating",
        _SEAL_FLAG,
    }
)


class EmptyResultError(ValueError):
    """Raised when a final requested feature's result carries no schema (zero columns);
    zero rows with a schema is valid."""


_CONNECTION_RANK = {
    ConnectionRequirement.NONE: 0,
    ConnectionRequirement.SELF_MANAGED: 1,
    ConnectionRequirement.REQUIRED: 2,
}


class ComputeFramework(ABC):
    """
    Documentation ComputeFramework:

    This class is used to define the compute framework.

    A compute framework must be in the namespace of the python project and must inherit from this class.
    This way, we can run feature computation on multiple frameworks.
    Use cases:
    - Online and Offline computation
    - Testing
    - Migrations from one framework to another

    As you can have multiple compute frameworks, you can define a feature group to be computed on multiple compute frameworks.
    However, in the space of a run, it is necessary that there is only exactly one way to compute a feature of feature group,
    we can limit the compute framework from three sides:
    1) feature definition - only one compute framework can be set for one feature
    2) feature group definition - compute frameworks that can be used for the feature group
    3) from api request side - limits compute frameworks which can be used

    Of course, for migrations, we allow multiple definitions of the same feature group on different compute frameworks.
    This use case, however, is currently not supported, as one could just run the module twice and compare the result datasets for now.

    A subclass that defines `__init_subclass__` must call `super().__init_subclass__()`, since that call
    is what registers it as a known compute framework.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _registry.add(cls)

    INSTALL_HINT: ClassVar[str | None] = None  # command that installs this framework's libraries

    column_classifier: ClassVar[ColumnClassifier | None] = None

    @classmethod
    def column_semantics(cls, data: Any, column: str) -> ColumnSemantics | None:
        """Semantics of a column via the framework's column_classifier; raises TimeValueError without one."""
        return classify(cls.column_classifier, cls.__name__, data, column)

    # Class-level default so the attribute exists even when a subclass's __getstate__
    # returns a filtered dict that omits it (e.g. dropping unpicklable live state).
    _pending_extender_payload: bytes | None = None
    _hook_extenders: dict[ExtenderHook, Extender] | None = None
    _pinned_frame: Any = None
    _calculate_context: HookContext | None = None
    _calculating: bool = False

    def __init__(
        self,
        mode: ParallelizationMode = ParallelizationMode.SYNC,
        children_if_root: frozenset[UUID] = frozenset(),
        uuid: UUID | None = None,
        function_extender: set[Extender] | None = None,
    ) -> None:
        """This class is initialized for step execution."""
        self.mode = mode
        self.data: Any = None
        self._pinned_frame = None
        self.children_if_root = children_if_root
        self.already_calculated_children_tracker: set[UUID] = set()
        self.keep_alive: set[UUID] = set()
        self.column_names: set[str] = set()
        self._dropped_by: dict[str, str] = {}
        self.function_extender: AbstractSet[Extender] = function_extender if function_extender is not None else set()
        # Raw pickled payload attached by the worker dispatch path; materialized into
        # function_extender only by __setstate__, i.e. only on the actual unpickle in the worker.
        self._pending_extender_payload: bytes | None = None
        # Set post-construction so a subclass's fixed __init__ signature isn't broken.
        # RunContext is exported from mloda.steward for on_run_start/on_run_complete.
        self.run_context: RunContext = RunContext()
        self.worker_index: int | None = None

        self.uuid = uuid or uuid4()

        # collects all datasets which were created based on this feature group except if it is the !final! feature
        self.object_ids: list[str] = []

        # connection object for frameworks that need persistent connections (e.g., DuckDB, Spark)
        self.framework_connection_object: Any | None = None
        # Implicit DataAccessCollection connection, used only when this framework must build native data itself.
        self.fallback_connection_object: Any | None = None

    @property
    def transformer(self) -> ComputeFrameworkTransformer:
        """Built on first read: most runs never transform."""
        if "_transformer" not in self.__dict__:
            object.__setattr__(self, "_transformer", ComputeFrameworkTransformer())
        built: ComputeFrameworkTransformer = self.__dict__["_transformer"]
        return built

    @transformer.setter
    def transformer(self, value: ComputeFrameworkTransformer) -> None:
        object.__setattr__(self, "_transformer", value)

    @final
    def __setattr__(self, name: str, value: Any) -> None:
        if name in _SEALED_ATTRS and self.__dict__.get(_SEAL_FLAG):
            raise AttributeError(f"{name!r} cannot be reassigned on a framework attached to a run")
        object.__setattr__(self, name, value)

    @final
    def __delattr__(self, name: str) -> None:
        if name in _SEALED_ATTRS and self.__dict__.get(_SEAL_FLAG):
            raise AttributeError(f"{name!r} cannot be deleted on a framework attached to a run")
        object.__delattr__(self, name)

    @final
    def __setstate__(self, state: dict[str, Any]) -> None:
        """Materialize a deferred worker extender payload on the actual unpickle, so an
        extender's own __setstate__ (e.g. building a live handle) fires in the worker's pid."""
        if self.__dict__.get(_SEAL_FLAG):
            raise AttributeError("__setstate__ cannot be called on a framework attached to a run")
        self.__dict__.update(state)
        restored = self.__dict__.get("run_context")
        if restored is not None and restored.run_id:
            object.__setattr__(self, _SEAL_FLAG, True)
        if self._pending_extender_payload is not None:
            extender, hooks = pickle.loads(self._pending_extender_payload)  # nosec B301
            object.__setattr__(self, "function_extender", extender)
            object.__setattr__(self, "_hook_extenders", hooks)
            self._pending_extender_payload = None
        if self.__dict__.get(_SEAL_FLAG):
            self._seal_extenders()

    @final
    def _seal_extenders(self) -> None:
        """Seal on read-only copies, so neither the session's set nor the shared hook table is aliased."""
        if "function_extender" in self.__dict__:
            object.__setattr__(self, "function_extender", frozenset(self.__dict__["function_extender"] or ()))
        hooks = self.__dict__.get("_hook_extenders")
        if hooks is not None:
            object.__setattr__(self, "_hook_extenders", _frozen_dict(hooks))
        object.__setattr__(self, _SEAL_FLAG, True)

    @classmethod
    def expected_data_framework(cls) -> Any:
        """
        This function should return the expected data framework for the compute framework.
        However, we only need to set it if we really want to be sure that the datatype is correct.
        """
        return None

    @classmethod
    def result_framework(cls) -> type["ComputeFramework"]:
        """The framework whose data type select_data_by_column_names returns."""
        return cls

    @classmethod
    def nan_is_null(cls) -> bool:
        """True when the framework holds NaN as null, so it cannot tell the two apart."""
        return False

    @classmethod
    def temporal_limits(cls) -> Mapping[TemporalLimit, str]:
        """The temporal limits the framework has, each with a one-line reason; none by default."""
        return {}

    @classmethod
    def divergence_records(cls) -> tuple[Divergence, ...]:
        """The stamped records this framework declares about how it holds data: NaN as null, temporal limits."""
        docs = "https://mloda-ai.github.io/mloda/in_depth/divergence-records/"
        framework = cls.get_class_name()
        records: list[Divergence] = []
        if bool(cls.nan_is_null()):
            records.append(
                Divergence(
                    kind=DivergenceKind.GAP,
                    cause=Cause.BACKEND,
                    name="nan_is_null",
                    reason="holds NaN as null: a float column that holds both reads them as one",
                    docs=docs,
                )
            )
        limits = cls.temporal_limits()
        if not isinstance(limits, Mapping):
            raise TypeError(f"{framework}.temporal_limits() must return a Mapping, got {type(limits).__name__}")
        for key, reason in limits.items():
            if not isinstance(key, TemporalLimit):
                raise TypeError(f"{framework} temporal_limits keys must be TemporalLimit, got {key!r}")
            if not isinstance(reason, str) or not reason:
                raise TypeError(f"{framework} temporal_limits reason for {key.name} must be a non-empty str")
        for limit in TemporalLimit:
            if limit in limits:
                records.append(
                    Divergence(
                        kind=DivergenceKind.GAP, cause=Cause.BACKEND, name=limit.value, reason=limits[limit], docs=docs
                    )
                )
        return tuple(stamped(r, DivergenceSource.COMPUTE_FRAMEWORK, framework) for r in records)

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        """
        This function should return the filtered data.
        The BaseFilterEngine should be overwritten by the appropriate ComputeFramework if needed
        """
        raise NotImplementedError

    @classmethod
    def mask_engine(cls) -> type[BaseMaskEngine] | None:
        """Return the mask engine for building boolean masks inside calculate_feature().

        Override in framework plugins that support masking.
        Returns None by default (mask support is optional).
        """
        return None

    def transform(
        self,
        data: Any,
        feature_names: Sequence[str],
    ) -> Any:
        """This function should be used to transform the data.
        The idea here is that we can transform the data to a common format.
        At the end, this format is represented by the expected_data_framework
        and thus, defined by the compute framework abstraction.

        If you wish not to transform the data, you can leave this.
        This is not relevant if you stay in one compute framework as you don't need to switch it.
        """

        transformed_data = self.apply_compute_framework_transformer(data)
        if transformed_data is not None:
            return transformed_data
        return data

    def validate_native_data(self, data: Any) -> None:
        """Hook: validate that an already-native result satisfies the framework's contract.

        Called when transform() is skipped because the result is already the expected type.
        Default no-op; frameworks whose native type is too loose to be self-validating override it.
        """
        return None

    @final
    def apply_compute_framework_transformer(self, data: Any) -> Any:
        """
        This part is also refactored to be more readable.

        The part, where we add single columns etc is not done yet.
        """
        _from_fw = type(data)
        _to_fw = self.expected_data_framework()

        # Same native type: nothing to transform. Guard here so the chain search does not
        # discover a spurious self-loop (e.g. dict -> pa.Table -> dict) through PyArrow.
        if _from_fw == _to_fw:
            return None

        # A direct transformer always applies (e.g. FileSource -> pa.Table, FileSource -> dict).
        direct = self.transformer.direct_transformer(_from_fw, _to_fw)
        if direct is not None:
            return direct.transform(_from_fw, _to_fw, data, self.framework_connection_object)

        # A multi-hop chain (through pa.Table) is only valid for a descriptor input that has no
        # native framework form. A plain dict is not a descriptor, so it returns None and the
        # framework's native transform() branch handles it.
        if isinstance(data, InputDataDescriptor):
            return self._materialize_descriptor(data, _from_fw, _to_fw)

        return None

    @staticmethod
    def descriptor_reaches(transformer: ComputeFrameworkTransformer, _from_fw: type[Any], _to_fw: Any) -> bool:
        """True when a transformer or chain leads from the descriptor type to the target."""
        return transformer.get_transformation_chain(_from_fw, _to_fw) is not None

    @staticmethod
    def no_transformer_reason(_from_fw: type[Any], _to_fw: Any) -> str:
        """The missing-transformer text; _to_fw may be a non-class (expected_data_framework defaults to None)."""
        target_name = getattr(_to_fw, "__name__", None) or str(_to_fw)
        return (
            f"no transformer is registered from {_from_fw.__name__} to {target_name}. "
            f"Register a compute-framework transformer for this pair to enable it."
        )

    def _materialize_descriptor(self, data: Any, _from_fw: type[Any], _to_fw: Any) -> Any:
        chain = self.transformer.get_transformation_chain(_from_fw, _to_fw)
        if chain is None:
            raise ValueError(
                f"Cannot materialize {_from_fw.__name__} into {type(self).__name__}: "
                f"{self.no_transformer_reason(_from_fw, _to_fw)}"
            )
        return self.transformer.apply_chain(_from_fw, _to_fw, chain, data, self.framework_connection_object)

    def select_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        """
        If you only want to store the requested features, implement this functionality depending on your framework.

        e.g. if you are using pyarrow, you can use the following code:
        return data.select([f.name for f in selected_feature_names])

        request_feature_order: Optional ordered feature names driving 'request_order' output sequence
        """
        return data

    def select_native_data_by_column_names(
        self,
        data: Any,
        selected_feature_names: Sequence[FeatureName],
        column_ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> Any:
        """The selected columns in `expected_data_framework()`, used when that type is the run's `output_framework`."""
        return self.select_data_by_column_names(
            data, selected_feature_names, column_ordering=column_ordering, request_feature_order=request_feature_order
        )

    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        """
        This function should return a subclass of the BaseMergeEngine.
        With this, we can merge data from the same compute framework.

        This implementation is optional.
        """
        raise NotImplementedError(f"Merge functionality is for this compute framework not implemented {cls.__name__}.")

    def set_framework_connection_object(self, framework_connection_object: Any | None = None) -> None:
        """
        Some compute frameworks (e.g., DuckDB, Spark) require sharing their connection
        with merge engines to ensure data consistency. Override this method in
        subclasses that need to provide a connection object.
        """
        self.framework_connection_object = None

    @classmethod
    def connection_requirement(cls) -> ConnectionRequirement:
        """Whether this framework runs on its own, manages its own session, or needs a supplied connection."""
        return ConnectionRequirement.NONE

    @classmethod
    def _connection_matches(cls, conn: Any) -> bool:
        """Return True if `conn` is a connection this framework can adopt.

        Default returns False. SQL frameworks override with a single isinstance check;
        the surrounding fail-fast policy lives in `pick_connection_from_dac`.
        """
        return False

    @classmethod
    def seed_frame(cls, data: Any) -> Any | None:
        """Return a frame sharing data with `data`, isolated from later changes on either side, or None for no seed.

        The seed keeps the source's rows and their order.
        Mutable objects held in cells (Python dict column lists, pandas object cells) stay shared.
        """
        return None

    @classmethod
    def _takes_as_is(cls, neutral: Any) -> bool:
        """True when the framework takes a source's neutral type, or its generic origin, as is."""
        neutral = get_origin(neutral) or neutral
        expected = cls.expected_data_framework()
        return isinstance(neutral, type) and isinstance(expected, type) and issubclass(neutral, expected)

    @classmethod
    def _column_list(cls, data: Any) -> Sequence[str] | None:
        """Names of native `data` in order, repeats included; None means no repeat check."""
        return None

    @staticmethod
    def _held_name_fold(data: Any) -> Callable[[str], str]:
        """Compare held columns using the frame's identifier rules."""
        return lambda name: name

    @classmethod
    def _is_native_frame(cls, data: Any) -> bool:
        expected = cls.expected_data_framework()
        return isinstance(expected, type) and isinstance(data, expected)

    @classmethod
    def _held_check_names(cls, data: Any) -> list[str]:
        # None first: a root step must not ask for the expected data framework here
        if data is None or not cls._is_native_frame(data):
            return []
        return [name for name in cls._column_list(data) or () if isinstance(name, str)]

    @classmethod
    def connection_of(cls, data: Any) -> Any | None:
        """The connection carried by native `data`, or None."""
        return None

    @classmethod
    def pick_connection_from_dac(cls, data_access_collection: Any, options: Any | None = None) -> Any | None:
        """Pick this framework's connection from the DataAccessCollection, or None if none match.

        Called at Engine setup. Raises ValueError if several connections match and neither
        ``connection_handle`` nor ``data_access_handle`` in the options picks one.
        """
        from mloda.core.abstract_plugins.components.data_access_collection import resolve_connection_handle

        handle, explicit, reason = resolve_connection_handle(cls, data_access_collection, options)
        if handle is None:
            if reason is not None and not explicit:
                raise ValueError(f"{cls.get_class_name()}: Ambiguous resolve for kind 'connection': {reason}")
            return None
        return data_access_collection.connections[handle]

    @final
    def get_framework_connection_object(self) -> Any:
        """This method retrieves the connection object set by `set_framework_connection_object`."""
        return self.framework_connection_object

    def set_column_names(self) -> None:
        self.column_names = self._extract_column_names(self.data)

    @staticmethod
    def is_available() -> bool:
        """
        Check if the compute framework's dependencies are available.
        Subclasses should override this to check for their specific dependencies if needed.

        Returns:
            bool: True if all required dependencies are installed, False otherwise
        """
        return True  # Default implementation assumes no external dependencies

    @classmethod
    def supported_parallelization_modes(cls) -> set[ParallelizationMode]:
        """Returns parallelization modes this framework supports. Override to restrict."""
        return {ParallelizationMode.SYNC, ParallelizationMode.THREADING, ParallelizationMode.MULTIPROCESSING}

    @final
    def run_calculation(
        self,
        feature_group: Any,
        features: Any,
        location: str | None,
        data: Any | None = None,
        after_calculate: Callable[[], None] | None = None,
        templates: _HookContextTemplates | None = None,
        held_by: Mapping[str, str] | None = None,
    ) -> Any | None:
        from mloda.core.abstract_plugins.components.feature_set import FeatureSet

        object.__setattr__(self, "_calculate_context", None)
        facts = _StepFacts.of(features, templates) if isinstance(features, FeatureSet) else None
        # A worker passes its resident frame back to the next step. Its cached columns
        # still apply, but a different frame would require resolving its schema early.
        incoming_columns = set(self.column_names) if data is None or data is self.data else set()
        # case multiprocessing or case base api input feature
        if data is not None:
            self.data = data

        self.run_validate_input_features(feature_group, features, facts)

        # every one does this
        features = self.set_filter_engine(features)
        features = self.set_mask_engine(features)
        self._adopt_connection(self.data)
        # listed before calculate, which may change the input frame in place
        input_columns = self._held_check_names(self.data)
        # spans to set_column_names: a lazy frame may first resolve its schema in filter validation or there
        saving = [False]
        try:
            data = self.run_calculate_feature(
                feature_group, features, facts, after_calculate=after_calculate, saving=saving
            )
            data = self._append_dict_to_frame(feature_group, data)

            names = features.get_all_names()

            if not isinstance(data, self.expected_data_framework()):
                if data is None:
                    raise ValueError(
                        f"{feature_group.get_class_name()}: calculate_feature is missing or returned None. "
                        "It must return the data."
                    )
                # if data is not in the expected data framework, we need to transform it and for this, we may need the framework connection object
                if self.framework_connection_object is None:
                    self.set_framework_connection_object(self.fallback_connection_object)
                data = self.transform(data, names)
                self._pinned_frame = data
            else:
                self._adopt_connection(data)
                # already the native type: transform is skipped, so enforce the framework's
                # native-representation contract here before it is stored / filtered.
                self.validate_native_data(data)

            self._raise_on_held_column(feature_group, names, input_columns, data, held_by)

            # filter runs on the normalized native representation, not the raw FG output
            was_pinned = data is self._pinned_frame
            data = self.run_final_filter(data, features, feature_group)
            self._pinned_frame = data if was_pinned else None
            self.data = data

            self.set_column_names()
            dropped = incoming_columns - self.column_names
            if dropped and not feature_group.replaces_rows():
                # a replaces_rows() group owns its frame, so its drops are expected
                tracked = self.__dict__.setdefault("_dropped_by", {})
                for col in dropped:
                    tracked[col] = feature_group.get_class_name()
            if "_dropped_by" in self.__dict__:
                for col in self.column_names:
                    self._dropped_by.pop(col, None)
        except Exception as e:
            if saving[0] or not self.is_missing_column_error(e):
                raise
            self._raise_helpful_missing_column_error(feature_group, e)

        self.run_validate_output_features(feature_group, features, facts)

        # only a worker-resident instance hands its data on through the flight server
        if not location or self.mode is not ParallelizationMode.MULTIPROCESSING:
            return None

        # worker-resident: return data to be used in next step of this framework in this process
        if len(self.children_if_root) > len(self.already_calculated_children_tracker) + len(features.features):
            return self.data

        # a consumer kept alive by a join sharing its frame may still read it in this process
        computed = {feature.uuid for feature in features.features}
        if self.keep_alive - self.already_calculated_children_tracker - computed:
            return self.data

        # upload finished dataset to flight server
        self.data = self.upload_finished_data(location)
        return self.data

    def _raise_on_held_column(
        self,
        feature_group: Any,
        names: Iterable[str],
        input_columns: Sequence[str],
        data: Any,
        held_by: Mapping[str, str] | None,
    ) -> None:
        """Refuse a result holding one of the step's columns more often than its input frame did."""
        if not input_columns:
            return
        fold = self._held_name_fold(data)
        output_columns = self._held_check_names(data)
        held = Counter(map(fold, input_columns))
        for key, count in Counter(map(fold, output_columns)).items():
            if not 0 < held[key] < count:
                continue
            for name in sorted(str(n) for n in names):
                feature_key = fold(name)
                if key != feature_key and not key.startswith(f"{feature_key}~"):
                    continue
                # A projection can put the new column before the one it repeats.
                added = Counter(output_columns) - Counter(input_columns)
                column = next(c for c in added if fold(c) == key)
                existing = next(c for c in input_columns if fold(c) == key)
                original = "it" if existing == column else f"'{existing}'"
                group = feature_group.get_class_name()
                source = (held_by or {}).get(name)
                raise ColumnCollisionError(
                    f"Feature group '{group}' added the column '{column}' to its input frame, "
                    f"which already holds {original}"
                    f"{f' ({source})' if source else ''}. Replace the column in the returned frame, or return a dict "
                    "of the group's own columns (this drops the frame's other columns).",
                    feature=name,
                    feature_group=group,
                    compute_framework=self.get_class_name(),
                    reason="held_column",
                )

    def _adopt_connection(self, data: Any) -> None:
        carried = self.connection_of(data)
        if carried is None:
            return
        if self.framework_connection_object is None:
            self.set_framework_connection_object(carried)
        elif carried is not self.framework_connection_object:
            raise ValueError(
                f"{self.__class__.__name__} received data on another connection than the bound one. The data must "
                f"live on the connection selected by the step's {CONNECTION_HANDLE_OPTION} in the DataAccessCollection."
            )

    @final
    def run_final_filter(self, data: Any, features: Any, feature_group: Any = None) -> Any:
        if not features.filters_reapplied(feature_group):
            return data

        self._validate_filter_columns(data, features, feature_group)
        filter_engine = features.filter_engine()
        return filter_engine.apply_filters(data, features)

    def _validate_filter_columns(self, data: Any, features: Any, feature_group: Any) -> None:
        """Validate that filter columns exist and have compatible dtypes before row elimination.

        Called on every path where the framework will apply filters, regardless of
        whether the FeatureGroup or the FilterEngine requested elimination.
        Uses filter_engine.applicable_filters() to determine which columns will
        be processed, so this check and apply_filters() share the same gate.
        """
        filter_engine_cls = features.filter_engine()
        applicable = filter_engine_cls.applicable_filters(features)
        if not applicable:
            return

        data_columns = self._extract_column_names(data)
        # Skip only the framework's schema-less empty representation (framework-owned hook);
        # non-empty data without visible columns must still fail loudly.
        if not data_columns and self._is_schemaless_empty(data):
            return

        fg_name = feature_group.get_class_name() if feature_group is not None else "Unknown"
        for single_filter in applicable:
            col = single_filter.filter_feature.name
            if col not in data_columns:
                raise ValueError(
                    f"{fg_name} output is missing filter column '{col}' "
                    f"required for row elimination. "
                    f"This is a bug in the FeatureGroup, not in your filter. "
                    f"Available columns: {sorted(data_columns)}"
                )
            self._validate_filter_dtype_compatibility(data, single_filter, fg_name)

    def _validate_filter_dtype_compatibility(self, data: Any, single_filter: Any, fg_name: str) -> None:
        """Check that the filter column dtype is compatible with the filter value type."""
        col = single_filter.filter_feature.name
        col_dtype = self._extract_column_dtype(data, col)
        if col_dtype is None:
            return

        filter_values = self._collect_filter_values(single_filter)
        if not filter_values:
            return

        col_dtype_str = str(col_dtype).lower()
        col_is_string = self._is_string_dtype(col_dtype_str)
        col_is_numeric = self._is_numeric_dtype(col_dtype_str)

        for val in filter_values:
            if isinstance(val, str) and col_is_numeric:
                raise ValueError(
                    f"Filter on '{col}' expects string comparison but column has type {col_dtype}. "
                    f"This usually means the FeatureGroup '{fg_name}' modified the filter "
                    f"column's type during calculation."
                )
            if isinstance(val, (int, float)) and col_is_string:
                raise ValueError(
                    f"Filter on '{col}' expects numeric comparison but column has type {col_dtype}. "
                    f"This usually means the FeatureGroup '{fg_name}' modified the filter "
                    f"column's type during calculation."
                )

    @staticmethod
    def _collect_filter_values(single_filter: Any) -> list[Any]:
        """Extract all comparable values from a filter's parameters."""
        values: list[Any] = []
        param = single_filter.parameter
        if param.value is not None:
            values.append(param.value)
        if param.values is not None:
            values.extend(param.values)
        if param.min_value is not None:
            values.append(param.min_value)
        if param.max_value is not None:
            values.append(param.max_value)
        return values

    _STRING_TYPES: frozenset[str] = frozenset(
        {
            "str",
            "string",
            "utf8",
            "large_utf8",
            "large_string",
            "object",
            "varchar",
            "nvarchar",
            "text",
            "ntext",
            # Spark
            "stringtype()",
        }
    )

    _NUMERIC_TYPES: frozenset[str] = frozenset(
        {
            # Python / generic
            "int",
            "float",
            "double",
            "long",
            "short",
            "byte",
            # PyArrow / Pandas / Polars sized types
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "float16",
            "float32",
            "float64",
            # SQL types
            "integer",
            "bigint",
            "smallint",
            "tinyint",
            "hugeint",
            "ubigint",
            "uinteger",
            "usmallint",
            "utinyint",
            "uhugeint",
            "real",
            "numeric",
            "number",
            # Spark types
            "longtype()",
            "integertype()",
            "shorttype()",
            "bytetype()",
            "floattype()",
            "doubletype()",
        }
    )

    _NUMERIC_PREFIXES: tuple[str, ...] = ("decimal",)

    @staticmethod
    def _is_string_dtype(dtype_str: str) -> bool:
        """Classify whether a dtype string represents a string/text type."""
        return dtype_str in ComputeFramework._STRING_TYPES

    @staticmethod
    def _is_numeric_dtype(dtype_str: str) -> bool:
        """Classify whether a dtype string represents a numeric type."""
        if dtype_str in ComputeFramework._NUMERIC_TYPES:
            return True
        return any(dtype_str.startswith(p) for p in ComputeFramework._NUMERIC_PREFIXES)

    @classmethod
    def extract_column_names(cls, data: Any) -> set[str]:
        """Column names of framework-native data, callable without an instance."""
        names = cls._column_list(data)
        if names is None:
            raise NotImplementedError(
                f"{cls.__name__} must implement the extract_column_names classmethod (or _column_list)"
            )
        return set(names)

    @classmethod
    def is_missing_column_error(cls, error: Exception) -> bool:
        """True if error is this framework's undeclared-column read error; must not raise."""
        return False

    def _extract_column_names(self, data: Any) -> set[str]:
        """Extract column names from the framework's data after transform.

        Also called via _output_schema with a non-dict raw calculate_feature result, where a raise degrades to None.
        """
        return type(self).extract_column_names(data)

    def _is_schemaless_empty(self, data: Any) -> bool:
        """Framework-representational hook: return True only when ``data`` is this
        framework's schema-less EMPTY representation (an empty result that cannot
        carry a schema).

        Used by ``_validate_filter_columns`` to skip the filter-column check, since
        filtering an empty result is a no-op. Judging whether emptiness is acceptable
        stays with the output guard in ``run_validate_output_features``.
        """
        return False

    def _extract_column_dtype(self, data: Any, column_name: str) -> str | None:
        """Extract the dtype of a specific column as a human-readable string.

        Returns None when the framework does not support dtype extraction.
        Subclasses should override to return dtype strings like "int64", "string", etc.
        """
        return None

    def _extract_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        """Resolve a column's native dtype to the unified DataType enum.

        Default: return None. Frameworks must override to convert their native
        type system (pa.DataType, pd.api.types, polars.DataType, pyiceberg types,
        pyspark types, duckdb types) directly to DataType, no string round-trip.
        Returning None means the validator skips that column (graceful no-op).
        """
        return None

    def _exact_column_data_type(self, data: Any, column_name: str) -> DataType | None:
        """The DataType whose native form the column has exactly; None for a missing, untyped or inexact column."""
        return None

    def _row_count(self, data: Any) -> int | None:
        """Best-effort row count for observability; override when __len__ is missing, wrong,
        or would materialize/query."""
        return HookContext.row_count(data)

    def _append_columns(self, data: Any, columns: dict[str, Any]) -> Any | None:
        """Returns data with columns appended positionally, None when the row counts differ."""
        return None

    @classmethod
    def _positional_append_needs_pinned_frame(cls) -> bool:
        """True when the held frame is a lazy plan whose row order can change between executions."""
        return False

    @final
    def _require_pinned_frame_for_column(self, feature_name: str) -> None:
        if self._positional_append_needs_pinned_frame() and self.data is not self._pinned_frame:
            raise ValueError(
                f"Feature '{feature_name}' returned a single column or a dict of columns, but the "
                f"{self.__class__.__name__} frame was not pinned by mloda (not built from a dict, converted by "
                "mloda, or appended onto a pinned frame; a join result is not pinned either), so its row order is "
                "not guaranteed between executions and the column could land on the wrong rows. Return the column "
                "inside the frame the feature group received, in the framework's own data type (lazy Polars "
                "with_columns, a DuckDB relation projection, Spark withColumn). A group whose result is meant to "
                "replace the frame can declare replaces_rows()."
            )

    def _append_dict_to_frame(self, feature_group: Any, result: Any) -> Any:
        if not isinstance(result, dict) or not result or self.data is None:
            return result
        from mloda.core.abstract_plugins.data_creator_feature_group import DataCreatorFeatureGroup

        if is_nominal_subclass(feature_group, DataCreatorFeatureGroup):
            return result
        existing = self._extract_column_names(self.data)
        if not existing:
            return result  # a zero-column frame drops nothing
        replaces = feature_group.replaces_rows()
        if any(key in existing for key in result):
            if not replaces:
                self._raise_on_other_row_count(feature_group, result)
            return result
        pinned = not self._positional_append_needs_pinned_frame() or self.data is self._pinned_frame
        appended = self._append_columns(self.data, result) if pinned else None
        if appended is not None:
            self._pinned_frame = appended
            return appended
        if replaces:
            return result
        self._raise_on_other_row_count(feature_group, result)
        if not pinned:
            self._require_pinned_frame_for_column(feature_group.get_class_name())
        return result

    def _exact_row_count(self, data: Any) -> int | None:
        """Exact row count; may run a query."""
        return self._row_count(data)

    @final
    def _raise_on_other_row_count(self, feature_group: Any, result: dict[str, Any]) -> None:
        frame_rows = self._exact_row_count(self.data)
        if frame_rows is None:
            return
        columns = [v for v in result.values() if not isinstance(v, str | bytes | dict)]
        counts = {count for count in (HookContext.row_count(v) for v in columns) if count is not None}
        if all(count == frame_rows for count in counts):
            return
        raise ValueError(
            f"Feature group '{feature_group.get_class_name()}' returned a dict with columns {sorted(result)} of "
            f"{sorted(counts)} row(s), but the frame has {frame_rows} row(s). A group returning other rows than "
            "its input must override replaces_rows() to return True."
        )

    def _output_schema(self, data: Any) -> OutputSchema | None:
        """Best-effort (column, dtype) pairs sorted by name; the dict interchange shape is read directly.

        None when no columns can be read; a failed dtype read keeps None; override if reading materializes or queries.
        """
        if isinstance(data, dict):
            return _dict_output_schema(data)
        names = self._extract_column_names(data)
        if not names:
            return None
        return tuple(
            (str(name), safe_field(lambda: self._extract_column_dtype(data, name), None))
            for name in sorted(names, key=str)
        )

    @final
    def set_filter_engine(self, features: Any) -> Any:
        """We set the filter engine of the feature set here.
        With this, we can run filters on the data during the calculate process.

        This is needed as we have different times when we want to apply filters.

        -   We can apply filters on final data sets e.g. reading csv like pandas
        -   We can apply filters on the data during read e.g. reading from a database
        -   We can apply filters on the data during the calculation process e.g. pyarrow
        """
        try:
            features.filter_engine = self.filter_engine

            if not is_nominal_subclass(features.filter_engine(), BaseFilterEngine):
                raise ValueError(f"Filter engine {self.filter_engine} not supported by {self.__class__.__name__}")

        except NotImplementedError:
            pass

        return features

    @final
    def set_mask_engine(self, features: Any) -> Any:
        """Wire the mask engine onto the FeatureSet.

        The mask engine provides boolean mask primitives for use during
        calculate_feature(). It is set here so that FeatureGroups can access
        it via features.mask_engine.
        """
        engine = self.mask_engine()
        if engine is not None:
            features.mask_engine = engine
        return features

    @classmethod
    def current(cls) -> "ComputeFramework | None":
        """Return the ComputeFramework active in the current activate() scope, else None."""
        return _current_compute_framework.get()

    def activate(self) -> VarScope["ComputeFramework"]:
        """Make this instance the current() compute framework for the scope, restoring the previous one on exit."""
        return VarScope(_current_compute_framework, self)

    @final
    def _run_hook(
        self,
        hook: ExtenderHook,
        feature_group: Any,
        method: Callable[..., Any],
        features: Any,
        facts: _StepFacts | None = None,
    ) -> Any:
        """Dispatch method through hook's extender (if any), instrumenting the call with a HookContext.
        For FEATURE_GROUP_CALCULATE_FEATURE, also activates self so a nested source group load call can find it via ComputeFramework.current()."""
        extender = self.get_function_extender(hook)
        if hook is not ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE:
            if extender is None:
                return method(self.data, features)
            context = self._build_hook_context(hook, feature_group, features, facts)

            def _output_schema_reader(_: Any) -> OutputSchema | None:
                # VALIDATE_OUTPUT_FEATURE's return value carries no schema, so this reads self.data
                # the same way rows_in does, but only once the call returns without raising (rows_in
                # is captured before the call, so it is also present when the call raises).
                if hook is ExtenderHook.VALIDATE_OUTPUT_FEATURE:
                    return self._output_schema(self.data)
                return None

            with context.activate():
                return _invoke_extender(
                    extender,
                    instrument(context, method, row_count=_no_rows, output_schema=_output_schema_reader),
                    self.data,
                    features,
                )

        fetch_extender = self.get_function_extender(ExtenderHook.INPUT_DATA_LOAD)
        gated = fetch_extender is not None and fetch_extender.never_fall_back
        marker = InputDataLoadMarker(gated)
        from mloda.core.abstract_plugins.components.feature_set import FeatureSet

        stamped = isinstance(features, FeatureSet)
        prior_marker = features._load_marker if stamped else None
        if stamped:
            features._load_marker = marker
        marker.framework = self
        token = current_input_data_load_marker.set(marker)
        prior_calculating = self._calculating
        try:
            if extender is None and fetch_extender is None:
                with hidden_credentials():
                    marker.context = contextvars.copy_context()
                return method(self.data, features)

            context = self._build_hook_context(hook, feature_group, features, facts)
            object.__setattr__(self, "_calculate_context", context)
            object.__setattr__(self, "_calculating", True)
            with (
                self.activate(),
                context.activate(),
                input_data_load_gate_scope() if gated else contextlib.nullcontext(),
            ):
                # Taken after the framework is active, with credentials hidden even inside an outer open window.
                with hidden_credentials():
                    marker.context = contextvars.copy_context()
                if extender is None:
                    return method(self.data, features)
                return _invoke_extender(
                    extender,
                    instrument(context, method, row_count=self._row_count, output_schema=self._output_schema),
                    self.data,
                    features,
                )
        finally:
            object.__setattr__(self, "_calculating", prior_calculating)
            marker.context = None
            marker.framework = None
            current_input_data_load_marker.reset(token)
            if stamped and prior_marker is not None and prior_marker.context is not None:
                features._load_marker = prior_marker

    @final
    def run_validate_input_features(self, feature_group: Any, features: Any, facts: _StepFacts | None = None) -> None:
        self._check_declared_inputs(feature_group, features)
        if self.data is None:
            return

        self._run_hook(
            ExtenderHook.VALIDATE_INPUT_FEATURE,
            feature_group,
            feature_group.validate_input_features,
            features,
            facts,
        )

    @final
    def _check_declared_inputs(self, feature_group: Any, features: Any) -> None:
        """Every input a feature declares must be a column of the incoming data; runs before any extender."""
        from mloda.core.abstract_plugins.components.feature_set import FeatureSet
        from mloda.core.abstract_plugins.feature_group import FeatureGroup

        if not isinstance(features, FeatureSet):
            return
        if self.data is None:
            features.input_check = "skipped_source"
            return
        if not features.declared_input_features_resolved and self.run_context.run_id:
            raise ValueError(
                "Internal invariant violated: a planned step must carry resolved declared_input state "
                f"(declared_input_features_resolved) before running {feature_group.get_class_name()}."
            )

        feature_group_cls: Any = feature_group if isinstance(feature_group, type) else type(feature_group)
        self._declared_input_feature_names(feature_group_cls, features)
        bound = features.declared_input_columns
        if not bound:
            features.input_check = "checked"
            return

        columns = self._extract_column_names(self.data)
        if not columns and self._is_schemaless_empty(self.data):
            features.input_check = "skipped_empty"
            return
        features.input_check = "checked"
        for name in sorted(bound):
            missing = tuple(
                sorted(
                    c
                    for c in bound[name]
                    if not any(col in columns for col in FeatureGroup.resolve_multi_column_feature(c, columns))
                )
            )
            if missing:
                tracked = getattr(self, "_dropped_by", {})
                raise MissingInputFeatureError(
                    feature_group=feature_group.get_class_name(),
                    feature=name,
                    missing_inputs=missing,
                    available_columns=tuple(sorted(columns)),
                    dropped_by=tuple((c, tracked[c]) for c in missing if c in tracked),
                )

    def _validate_requested_parts(self, features: Any) -> None:
        """Every asked `<base>~<part>` column must exist in the result."""
        for feature in sorted(features.features, key=lambda f: str(f.name)):
            for part in sorted(feature.requested_parts):
                column = f"{feature.name}~{part}"
                if column not in self.column_names:
                    produced = sorted(c for c in self.column_names if c.startswith(f"{feature.name}~"))
                    raise ValueError(
                        f"Requested output part column '{column}' was not produced by the feature group; "
                        f"produced columns: {produced}."
                    )

    def _validate_produced_features(self, feature_group: Any, features: Any) -> None:
        """Every feature in the FeatureSet must resolve to a produced column."""
        from mloda.core.abstract_plugins.feature_group import FeatureGroup

        columns = set(self.column_names)
        names = {f.name for f in features.features if not f.link_key_only}
        missing = sorted(
            str(name)
            for name in names
            if not any(c in columns for c in FeatureGroup.resolve_multi_column_feature(str(name), columns))
        )
        if missing:
            raise ValueError(
                f"Feature group {feature_group.get_class_name()} did not produce the feature(s) {missing}: "
                "calculate_feature must return a column for every feature in the FeatureSet."
            )

    @final
    def run_validate_output_features(self, feature_group: Any, features: Any, facts: _StepFacts | None = None) -> None:
        if self.data is None:
            return

        requested = features.get_initial_requested_features()
        if requested and not self.column_names:
            example = ", ".join(f'"{name}": []' for name in requested)
            raise EmptyResultError(
                f"Result carries no schema (no columns): {feature_group.get_class_name()}. "
                "A feature must return a schema; zero rows is a valid result, zero columns is not. "
                f"Return your feature names with empty lists (e.g. {{{example}}}) "
                "to express an empty result."
            )

        self._validate_requested_parts(features)
        self._validate_produced_features(feature_group, features)

        from mloda.core.abstract_plugins.components.validators.datatype_validator import DataTypeValidator

        DataTypeValidator.validate(
            features,
            lambda col_name: self._extract_column_data_type(self.data, col_name),
        )

        self._run_hook(
            ExtenderHook.VALIDATE_OUTPUT_FEATURE,
            feature_group,
            feature_group.validate_output_features,
            features,
            facts,
        )

    @final
    def get_column_names(self) -> set[str]:
        return self.column_names

    @classmethod
    @final
    def get_class_name(cls) -> str:
        return cls.__name__

    @final
    def __eq__(self, other: object) -> bool:
        if not is_nominal_subclass(type(other), ComputeFramework):
            return False
        return type(self) is type(other) and self.children_if_root == other.children_if_root

    @final
    def __hash__(self) -> int:
        return hash((id(type(self)), self.children_if_root))

    def validate_expected_framework(self, location: str | None = None) -> None:
        """
        Validates that the data is in the expected framework.
        Only touch this if your framework supports multiple data frameworks.
        """
        if self.expected_data_framework() is None:
            return

        if self.data is None:
            return

        # If location is a string, it means it is a uuid of the object in arrow flight.
        if isinstance(location, str) and self.data is not None:
            return

        if not isinstance(self.data, self.expected_data_framework()):
            expected = self.expected_data_framework()
            raise ValueError(
                f"Data type {type(self.data).__name__} is not supported by {self.__class__.__name__}.\n"
                f"Expected type: {expected.__name__ if expected else 'not specified'}.\n"
                "Ensure your FeatureGroup's calculate_feature returns data in the "
                "framework's expected format, or register a ComputeFrameworkTransformer "
                "to convert between formats."
            )

    @final
    def add_already_calculated_children_and_drop_if_possible(
        self, children: set[UUID], location: str | None = None
    ) -> bool | frozenset[UUID]:
        self.already_calculated_children_tracker.update(children)

        outstanding = (self.children_if_root | self.keep_alive) - self.already_calculated_children_tracker
        if not outstanding:
            self.drop_last_data(location)
            return True

        if len(self.object_ids) > 0:
            # Only the members still outstanding: a caller tracking this externally (e.g. against
            # a set of step uuids that will eventually all complete) must not be handed a member
            # that already-arrived children can never re-supply, such as a link uuid that is not
            # itself any step's own completion token.
            return frozenset(outstanding)

        return False

    @final
    def get_function_extender(self, wrapper_function_enum: ExtenderHook) -> Extender | None:
        # Built once on first lookup (or attached by the executor); not rebuilt if function_extender is reassigned.
        hooks = self._hook_extenders
        if hooks is None:
            hooks = build_hook_extenders(self.function_extender)
            if self.__dict__.get(_SEAL_FLAG):
                hooks = _frozen_dict(hooks)
            object.__setattr__(self, "_hook_extenders", hooks)
        return hooks.get(wrapper_function_enum)

    @final
    def _load_calculate_context(self, ambient: HookContext) -> HookContext | None:
        """The calculate context an INPUT_DATA_LOAD context inherits from: core's own on an attached framework."""
        if not self.__dict__.get(_SEAL_FLAG):
            return ambient
        marker = current_input_data_load_marker.get()
        if (marker is not None and marker.context is None) or not self._calculating:
            return None
        return self._calculate_context

    @final
    def _build_hook_context(
        self, hook: ExtenderHook, feature_group: Any, features: Any, facts: _StepFacts | None = None
    ) -> HookContext:
        from mloda.core.abstract_plugins.components.feature_set import FeatureSet
        from mloda.core.abstract_plugins.components.input_data.source_feature_group import implementation_path

        # feature_group is a class in production; normalize since test doubles may pass an instance.
        feature_group_cls: Any = feature_group if isinstance(feature_group, type) else type(feature_group)

        feature_group_class = f"{feature_group_cls.__module__}.{feature_group_cls.__qualname__}"

        templates = facts.templates if facts is not None and isinstance(features, FeatureSet) else None
        key = (hook, feature_group_cls, type(self), facts.step_uuid if facts is not None else None)
        template = templates.get(key) if templates is not None else None
        if templates is not None and template is not None:
            run_fields = _hook_run_fields(self, feature_group_cls, features.input_check, template["step_uuid"])
            if not templates.matches_baseline(features):
                run_fields["declared_attributes"] = safe_field(
                    lambda: read_declared_attributes(feature_group_cls, features),
                    None,
                    field=f"{feature_group_class}.declared_attributes",
                    warn_once_for=feature_group_cls,
                )
            return HookContext._from_template(template, **run_fields)

        feature_names: tuple[str, ...] = ()
        input_features: frozenset[str] | None = None
        input_feature_edges: dict[str, tuple[str, ...]] | None = None
        input_check: InputCheck | None = None
        specialized_from: tuple[str, ...] = ()
        step_uuid: UUID | None = None
        impl_degraded = False
        credential_handles: tuple[str, ...] = ()
        bound_credential_handle: str | None = None
        implementation: str | None = None
        implementation_version: str | None = None
        divergences: tuple[Divergence, ...] = ()
        allowed_variants: tuple[str, ...] = ()
        if isinstance(features, FeatureSet):
            # no snapshot (direct run_* call): read the live FeatureSet
            if facts is None:
                facts = _StepFacts.of(features)
            divergences = facts.divergences
            allowed_variants = facts.allowed_variants
            impl = facts.implementation
            implementation = implementation_path(feature_group_cls, impl, facts.input_data_match)
            if impl is not None:
                implementation_version = safe_field(
                    lambda: as_str(impl.version()), None, field=f"{implementation}.version", warn_once_for=impl
                )
                impl_degraded = implementation_version is None
            step_uuid = facts.step_uuid
            credential_handles = facts.credential_handles
            bound_credential_handle = facts.bound_credential_handle
            feature_names = facts.feature_names
            if facts.declared_inputs is None:
                input_features = self._declared_input_feature_names(feature_group_cls, features)
                input_feature_edges = getattr(features, "declared_input_feature_edges", None)
            else:
                input_features, input_feature_edges = facts.declared_inputs
            input_check = features.input_check
            specialized_from = facts.specialized_from

        run_fields = _hook_run_fields(self, feature_group_cls, input_check, step_uuid)
        feature_group_version = safe_field(
            lambda: as_str(feature_group_cls.version()),
            _DEGRADED,
            field=f"{feature_group_class}.version",
            warn_once_for=feature_group_cls,
        )
        declared_attributes = safe_field(
            lambda: read_declared_attributes(feature_group_cls, features),
            _DEGRADED,
            field=f"{feature_group_class}.declared_attributes",
            warn_once_for=feature_group_cls,
        )
        version_ok = feature_group_version is not _DEGRADED
        attributes_ok = declared_attributes is not _DEGRADED

        context = HookContext(
            hook=hook,
            feature_group_class=feature_group_class,
            feature_group_version=feature_group_version if version_ok else "unavailable",
            declared_attributes=declared_attributes if attributes_ok else None,
            feature_names=feature_names,
            specialized_from=specialized_from,
            input_features=input_features,
            input_feature_edges=input_feature_edges,
            compute_framework_name=self.get_class_name(),
            step_uuid=step_uuid,
            credential_handles=credential_handles,
            bound_credential_handle=bound_credential_handle,
            implementation=implementation,
            implementation_version=implementation_version,
            divergences=divergences,
            contract_version=getattr(feature_group_cls, "CONTRACT_VERSION", None),
            allowed_variants=allowed_variants,
            **run_fields,
        )
        if (
            templates is not None
            and version_ok
            and attributes_ok
            and not impl_degraded
            and templates.matches_baseline(features)
        ):
            templates.put(key, HookContext._snapshot(context, run_fields.keys()))
        return context

    @staticmethod
    @final
    def _declared_input_feature_names(feature_group: Any, features: Any) -> frozenset[str] | None:
        """Feature names feature_group declares as input, memoized on the FeatureSet.

        A root feature group or an unreadable options/instance degrades silently to None.
        """
        from mloda.core.abstract_plugins.components.feature_set import merge_input_feature_edges

        resolved: bool = getattr(features, "declared_input_features_resolved", False)
        memoized: frozenset[str] | None = getattr(features, "declared_input_feature_names", None)
        if resolved:
            return memoized

        result: frozenset[str] | None = None
        pairs: list[tuple[str, list[str]]] = []
        if features.options is not None:
            instance = safe_field(lambda: feature_group(), None)
            if instance is not None:
                names: set[str] = set()
                for feature in features.features:

                    def _read(feature: Any = feature) -> Any:
                        return instance.input_features(
                            feature.options if feature.options is not None else features.options, feature.name
                        )

                    declared = safe_field(_read, None)
                    if declared:
                        entries = [str(entry) if isinstance(entry, str) else str(entry.name) for entry in declared]
                        names.update(entries)
                        pairs.append((str(feature.name), entries))
                result = frozenset(names) or None

        features.declared_input_feature_names = result
        features.declared_input_feature_edges = merge_input_feature_edges(pairs)
        features.declared_input_columns = merge_input_feature_edges(pairs)
        features.declared_input_features_resolved = True
        return result

    @final
    def run_calculate_feature(
        self,
        feature_group: Any,
        features: Any,
        facts: _StepFacts | None = None,
        after_calculate: Callable[[], None] | None = None,
        saving: list[bool] | None = None,
    ) -> Any:
        # Local import: feature_set -> feature -> compute_framework would cycle at module level.
        from mloda.core.abstract_plugins.components.feature_set import FeatureSet

        # Tests pass non-FeatureSet stand-ins for features; only a real FeatureSet is materialized (#796).
        if isinstance(features, FeatureSet) and not features.prepared:
            features.materialize_option_defaults(feature_group)

        unset: tuple[str, ...] = ()
        if isinstance(features, FeatureSet) and features.options is not None:
            unset = unset_credential_handle_options(feature_group, features.options)
        method = readable(feature_group.calculate_feature, unset)
        if isinstance(features, FeatureSet):
            method = _timed(method, features)
        if after_calculate is not None:
            saving = [False] if saving is None else saving
            method = _then_save(method, after_calculate, saving)
        try:
            return self._run_hook(
                ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
                feature_group,
                method,
                features,
                facts,
            )
        except (CredentialReadRefused, CredentialFieldMissing):
            raise
        except KeyError as e:
            if saving is not None and saving[0]:
                raise
            # Provide helpful error message for missing columns
            self._raise_helpful_missing_column_error(feature_group, e)

    def _raise_helpful_missing_column_error(self, feature_group: Any, error: Exception) -> NoReturn:
        """Raises a ValueError explaining that the error may come from an undeclared column read."""
        feature_name = feature_group.get_class_name()
        error_message = (
            f"Feature '{feature_name}' failed with a {type(error).__name__}: {error}\n"
            "If it names a column, declare it in input_features(); calculate_feature may only read declared columns."
        )
        raise ValueError(error_message) from error

    @final
    def _set_pinned_data(self, data: Any) -> None:
        self.data = data
        self._pinned_frame = data

    @final
    def set_data(self, data: Any) -> None:
        if data is not self._pinned_frame:
            self._pinned_frame = None
        self.data = data

    @final
    def get_data(self) -> Any:
        return self.data

    @final
    def get_object_ids(self) -> list[str]:
        return self.object_ids

    @final
    def upload_finished_data(self, location: str) -> str:
        """Uploads the table under its run-scoped key."""
        return self.upload_table(location, self.uuid)

    @final
    def flight_table_key(self, object_id: UUID) -> str:
        """Flight table key of an object, scoped by the run id when this framework has one."""
        run_id = self.run_context.run_id
        return f"{run_id}:{object_id}" if run_id else str(object_id)

    @final
    def upload_table(self, location: str, object_id: UUID | None = None) -> str:
        pa = require("pyarrow", _PYARROW_REASON)
        if object_id is None:
            object_id = uuid4()
        _object_id = self.flight_table_key(object_id)

        # transform to pa.Table for better parquet support
        table = self.data
        if not isinstance(table, pa.Table):
            _from_fw = type(table)
            _to_fw = pa.Table

            transformer_cls = self.transformer.direct_transformer(_from_fw, _to_fw)
            if transformer_cls is not None:
                table = transformer_cls.transform(_from_fw, _to_fw, table, self.framework_connection_object)

        FlightServer.upload_table(location, table, _object_id)
        self.object_ids.append(_object_id)
        return _object_id

    @final
    @classmethod
    def convert_flight_server_data_back(cls, data: Any, transformer: ComputeFrameworkTransformer) -> Any:
        # Hot path: if pyarrow is not already loaded, data cannot be a pa.Table, so never import it.
        pa = loaded("pyarrow")
        if pa is None:
            return data

        if not isinstance(data, pa.Table):
            return data
        if isinstance(data, cls.expected_data_framework()):
            return data

        _from_fw = type(data)
        _to_fw = cls.expected_data_framework()

        transformer_cls = transformer.direct_transformer(_from_fw, _to_fw)
        if transformer_cls is not None:
            return transformer_cls.transform(_from_fw, _to_fw, data, None)

        raise ValueError(
            f"Conversion from {type(data)} to {cls.expected_data_framework()} is not supported. This can happen when a FlightServer was used."
        )

    @final
    def download_frame(self, location: str, object_id: UUID | str) -> Any:
        """Downloads a flight table (a UUID is run-scoped, a str is an uploaded key) as the native type."""
        key = self.flight_table_key(object_id) if isinstance(object_id, UUID) else object_id
        return self.convert_flight_server_data_back(FlightServer.download_table(location, key), self.transformer)

    @final
    def drop_data(self, table_keys: set[str], location: str) -> None:
        FlightServer.drop_tables(location, table_keys)

    @final
    def drop_last_data(self, location: str | None = None) -> None:
        """Drops every table this cfw ever uploaded, tracked in `object_ids`, not just a
        string held in `self.data` (a restored-to-native cfw.data never is one)."""
        if location and self.object_ids:
            self.drop_data(set(self.object_ids), location)

        self.object_ids = []
        self.data = None
        self._pinned_frame = None

    @final
    def get_uuid(self) -> UUID:
        if self.uuid is None:
            raise ValueError(f"UUID is not set on compute framework {self.__class__.__name__}")
        return self.uuid

    @final
    def identify_naming_convention(
        self,
        selected_feature_names: Sequence[FeatureName],
        column_names: set[str],
        ordering: str | None = None,
        request_feature_order: list[str] | None = None,
    ) -> list[str]:
        """
        Identifies columns that match feature names or follow the naming convention pattern.

        This method supports the multiple result columns pattern, where a feature group can
        return multiple related columns using the naming convention 'feature_name~column_suffix'.

        Args:
            selected_feature_names: A sequence of FeatureName objects representing the requested features
            column_names: A set of strings representing the available column names in the data
            ordering: Optional ordering mode - None for sorted, "alphabetical" or "request_order" for List
            request_feature_order: Optional ordered feature names driving 'request_order' output sequence

        Returns:
            A list of column names, sorted by name when ordering is None

        Raises:
            ValueError: If no matching columns are found or invalid ordering value

        Example:
            If selected_feature_names contains 'Temperature' and column_names contains
            'Temperature~mean', 'Temperature~max', 'Temperature~min', this method will return
            all three columns as they follow the naming convention.
        """
        if ordering is not None and ordering not in ("alphabetical", "request_order"):
            raise ValueError(f"Invalid ordering value: '{ordering}'. Must be None, 'alphabetical', or 'request_order'.")

        feature_name_strings = {str(f) for f in selected_feature_names}
        _selected_feature_names: set[str] = set()

        for col in column_names:
            for feature_name in feature_name_strings:
                if col == feature_name:
                    _selected_feature_names.add(col)
                    continue

                if col.startswith(f"{feature_name}~"):
                    _selected_feature_names.add(col)

        if not _selected_feature_names:
            raise ValueError(
                f"No columns found that match feature names {feature_name_strings} or follow the naming convention 'feature_name~column_name'"
            )

        if ordering is None or ordering == "alphabetical":
            return sorted(_selected_feature_names)

        # ordering == "request_order"
        order_source = request_feature_order if request_feature_order else [str(f) for f in selected_feature_names]
        result: list[str] = []
        appended: set[str] = set()
        for name in dict.fromkeys(order_source):
            matching_cols = []
            for col in _selected_feature_names:
                if col in appended:
                    continue
                if col == name or col.startswith(f"{name}~"):
                    matching_cols.append(col)
            matching_cols.sort()
            result.extend(matching_cols)
            appended.update(matching_cols)
        # Fallback: never drop a matched column not covered by order_source.
        result.extend(sorted(_selected_feature_names - appended))
        return result


def compute_framework_subclasses() -> set[type[ComputeFramework]]:
    """Every live ComputeFramework subclass, without walking the class tree."""
    return _registry.members()


def unavailable_framework_message(framework: type[ComputeFramework]) -> str:
    name = framework.get_class_name()
    if framework.INSTALL_HINT is None:
        return f"{name} is not available in this environment."
    return f"{name} is not available: its library is not installed. Install it with: {framework.INSTALL_HINT}"


def unregistered_frameworks_hint(candidates: Iterable[object]) -> str | None:
    """Hint naming ComputeFramework subclasses that never reached the registry, else None."""
    registered = compute_framework_subclasses()
    names = sorted(
        c.__name__
        for c in candidates
        if is_nominal_subclass(c, ComputeFramework) and c is not ComputeFramework and c not in registered
    )
    if not names:
        return None
    return (
        f"{names} subclass ComputeFramework without reaching ComputeFramework.__init_subclass__: "
        "an __init_subclass__ override must call super().__init_subclass__()."
    )

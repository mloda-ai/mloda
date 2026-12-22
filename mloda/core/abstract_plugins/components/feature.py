from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from mloda.core.abstract_plugins.components.data_types import DataType

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.components.input_data.claim_route import DataAccessReader
    from mloda.core.abstract_plugins.feature_group import FeatureGroup

from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.hashable_dict import (
    _CYCLE,
    HashableDict,
    SequencesAlikeDict,
    _deep_equal,
    _deep_hashable,
    _reduce_dict_items,
)
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import Link
from mloda.core.abstract_plugins.compute_framework import ComputeFramework, compute_framework_subclasses
from mloda.core.abstract_plugins.components.options import (
    Options,
    reject_reserved_reader_key,
    validate_forwarding_directives,
)
from mloda.core.abstract_plugins.components.property_spec import unforwarded_keys
from mloda.core.abstract_plugins.components.plan_freeze import ReadOnlySet, attribute_write_error
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass, safe_field
from mloda.core.abstract_plugins.components.validators.feature_validator import FeatureValidator
from mloda.core.abstract_plugins.components.validators.options_validator import OptionsValidator


def normalize_feature_group_scope(
    feature_group: str | type[FeatureGroup] | None,
) -> str | type[FeatureGroup] | None:
    """Normalize a feature_group scope value, raising TypeError for invalid forms."""
    if feature_group is None:
        return None
    from mloda.core.abstract_plugins.feature_group import FeatureGroup

    root_rejection = "feature_group cannot be the root FeatureGroup base class; a concrete subclass is required"
    if isinstance(feature_group, str):
        stripped = feature_group.strip()
        # The root names no feature group family; rejected here as in the class-object form below.
        if stripped == FeatureGroup.get_class_name():
            raise TypeError(root_rejection)
        return stripped or None
    if feature_group is FeatureGroup:
        raise TypeError(root_rejection)
    if is_nominal_subclass(feature_group, FeatureGroup):
        return feature_group
    raise TypeError(
        f"feature_group must be a FeatureGroup subclass, a class-name string, or None, "
        f"got {type(feature_group).__name__}"
    )


_FROZEN_KEYS = ("_frozen", "_frozen_hash")


class _ConnectionHolder:
    """Holds a live connection by identity: deepcopy returns the holder itself."""

    def __init__(self, connection: Any) -> None:
        self.connection = connection

    def __deepcopy__(self, memo: dict[int, Any]) -> _ConnectionHolder:
        return self

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _ConnectionHolder) and self.connection is other.connection

    def __hash__(self) -> int:
        return id(self.connection)


class Feature:
    """Represents a raw feature.

    Attributes:
        name (FeatureName): The name of the feature.
        options (Options): The options associated with the feature.
        domain (str | Domain | None): The domain of the feature.
        compute_frameworks (set[type[ComputeFramework]] | None): The compute frameworks supported by the feature.
        data_type (DataType | None): The data type of the feature.
        initial_requested_data (bool): Whether the data was initially requested.
        link (Link | None): The link associated with the feature.
        index (Index | None): The index associated with the feature.
        keep_index (bool): Keep the key columns (index, else the group's index_columns) next to this requested
            feature in its result frame; excluded from identity.
        feature_group_scope (str | type[FeatureGroup] | None): Read by feature resolution and filter
            matching; excluded from identity.
        required_declarations (dict[str, str | int | float | bool | None] | None): Declared attributes a
            candidate must offer for this feature (None value: any); excluded from identity.

    Quick start (recommended progression)::

        # 1. Bare strings -- simplest, no options or types
        mloda.run_all(["income", "age"])

        # 2. Feature() -- when you need options
        mloda.run_all([Feature("income", {"data_source": "prod"})])

        # 3. Typed helpers -- when you need type enforcement
        mloda.run_all([Feature.int32_of("age"), Feature.double_of("income")])

        # 4. Explicit Options with group/context -- advanced
        mloda.run_all([Feature("income", Options(
            group={"data_source": "prod"},
            context={"debug": True},
        ))])

    Options passed as a plain dict go into ``Options.group`` (affects
    feature group resolution). Use ``Options(context={...})`` for metadata
    that should not affect grouping.

    ``split_context_keys`` marks context keys whose values split the feature group's copies; nothing is forwarded.

    Class Methods (Convenience):
        not_typed(name, options): Creates a Feature instance without specifying a data type.
        str_of(name, options): Creates a Feature instance with STRING data type.
        int32_of(name, options): Creates a Feature instance with INT32 data type.
        int64_of(name, options): Creates a Feature instance with INT64 data type.
        float_of(name, options): Creates a Feature instance with FLOAT data type.
        double_of(name, options): Creates a Feature instance with DOUBLE data type.
        boolean_of(name, options): Creates a Feature instance with BOOLEAN data type.
        binary_of(name, options): Creates a Feature instance with BINARY data type.
        date_of(name, options): Creates a Feature instance with DATE data type.
        timestamp_millis_of(name, options): Creates a Feature instance with TIMESTAMP_MILLIS data type.
        timestamp_micros_of(name, options): Creates a Feature instance with TIMESTAMP_MICROS data type.
        decimal_of(name, options): Creates a Feature instance with DECIMAL data type.
    """

    def __init__(
        self,
        name: str | FeatureName,
        options: dict[str, Any] | Options | None = None,
        domain: str | Domain | None = None,
        compute_framework: str | None = None,
        data_type: DataType | str | None = None,
        initial_requested_data: bool = False,
        link: Link | None = None,
        index: Index | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        forward_group: frozenset[str] | set[str] | list[str] | tuple[str, ...] | bool | None = None,
        forward_group_exclude: frozenset[str] | set[str] | list[str] | tuple[str, ...] | None = None,
        inherit_context_keys: frozenset[str] | set[str] | list[str] | tuple[str, ...] = frozenset(),
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
        keep_index: bool = False,
        implementation: str | type | Sequence[str | type] | None = None,
        connection: Any = None,
        split_context_keys: frozenset[str] | set[str] | list[str] | tuple[str, ...] = frozenset(),
    ):
        if options is None:
            options = {}
        self.name = FeatureName(name) if isinstance(name, str) else name
        self.options = Options(options) if isinstance(options, dict) else options
        reject_reserved_reader_key(self.options)
        if connection is not None and self.options.get(CONNECTION_HANDLE_OPTION) is not None:
            raise ValueError(
                f"Feature(connection=...) cannot be combined with a '{CONNECTION_HANDLE_OPTION}' option; use one."
            )
        self._connection_holder = None if connection is None else _ConnectionHolder(connection)
        self.domain = self._set_domain(domain, self.options.get("domain"))
        if "domain" in self.options.group:
            # Copy first: options may be a caller-owned Options instance, not a private dict.
            self.options = copy(self.options)
            self.options.group.pop("domain", None)

        cf = self._set_compute_framework(compute_framework, self.options.get("compute_framework"))
        self.compute_frameworks = {cf} if cf else None

        self.uuid = uuid4()
        self.framework_pinned = cf is not None
        self.chosen_compute_framework: type[ComputeFramework] | None = None
        self.chosen_compute_framework_reason: str | None = None

        # Names of the Implementation classes this request pins; part of eq/hash since it changes what runs.
        self.implementation_pin = self._normalize_implementation_pin(implementation)

        self.data_type = None
        if data_type is not None:
            if isinstance(data_type, DataType):
                self.data_type = data_type
            elif isinstance(data_type, str):
                self.data_type = DataType(data_type)
            else:
                raise TypeError(
                    f"data_type must be a DataType enum or a string matching a DataType member value, "
                    f"got {type(data_type).__name__}"
                )

        # Engine-stamped consumer metadata; in equality/hash via cycle-safe _child_options_key (#608).
        self.child_options: Options | None = None

        self.initial_requested_data = initial_requested_data

        # LINK and INDEX are excluded from equality and hash, because this way, we can define a single feature of a group with these properties.
        self.link = link
        self.index = index  # Key of the feature: join side binding and the columns keep_index returns.

        # Excluded from equality and hash like index.
        self.keep_index = keep_index
        # Engine-stamped key columns kept in the result frame; not in eq/hash.
        self.result_index_columns: tuple[str, ...] = ()

        # feature_group_scope is read by feature resolution and by filter matching,
        # excluded from equality and hash like link/index.
        self.feature_group_scope = self._set_feature_group_scope(feature_group)

        # Resolution-only metadata stamped by the engine: one (consumer class name, consumer
        # PROPERTY_MAPPING keys) entry appended per consumer feature group that declares this
        # feature as an input feature; excluded from equality and hash like link/index. Also
        # unioned in when value-equal requests merge at intake; membership is order-independent.
        # Never reset: accumulates across runs on a reused instance, so the dual-option warning
        # may read stale entries.
        self.consumer_attributions: list[tuple[str, frozenset[str]]] = []

        # Consumer resolving this feature, overwritten by the engine (None for a request);
        # excluded from equality and hash.
        self.resolving_consumer: str | None = None

        # Feature names from the request down to this input's consumer, overwritten by the engine
        # (empty for a request); excluded from equality and hash.
        self.resolving_path: tuple[str, ...] = ()

        # (reader class, data access) the engine matched for this feature; credential-free key in equality/hash.
        self.input_data_match: tuple[DataAccessReader, Any] | None = None

        # Group keys forwarded onto this input feature, set by Features.merge_options; excluded
        # from equality and hash like link/index.
        self.forwarded_group_keys: frozenset[str] = frozenset()

        # Excluded from equality and hash like feature_group_scope; each request is checked during its own
        # resolution, before intake merges twins.
        self.required_declarations = self._normalize_required_declarations(required_declarations)

        # Engine-stamped output parts (requested, selected by the initial request, parts-only); not in eq/hash.
        self.requested_parts: frozenset[str] = frozenset()
        self.result_parts: frozenset[str] | None = None
        # Engine-stamped: added only as a link's join key; the planner, not the output check, owns its presence.
        self.link_key_only: bool = False
        self.parts_only: bool = False

        # forward_group, forward_group_exclude and inherit_context_keys are merge directives
        # for input features with forward-by-default semantics (None/True inherit all consumer
        # group options, False isolates, an allowlist restricts, exclude subtracts),
        # excluded from equality and hash like link/index.
        # Only the literal False triggers the contradiction guard with a non-empty
        # forward_group_exclude; an EMPTY allowlist frozenset combined with an exclude stays
        # legal because allowlists may be computed dynamically.
        self.forward_group: frozenset[str] | bool | None = (
            forward_group
            if forward_group is None or isinstance(forward_group, bool)
            else self._normalize_allowlist(forward_group, "forward_group")
        )
        self.forward_group_exclude: frozenset[str] = (
            frozenset()
            if forward_group_exclude is None
            else self._normalize_allowlist(forward_group_exclude, "forward_group_exclude")
        )
        validate_forwarding_directives(self.forward_group, self.forward_group_exclude)
        self.inherit_context_keys = self._normalize_allowlist(inherit_context_keys, "inherit_context_keys")
        # Excluded from eq/hash; only the keys passed here (options.split_context_keys adds inherited and twin keys).
        self.split_context_keys: frozenset[str] = self._normalize_allowlist(split_context_keys, "split_context_keys")
        OptionsValidator.validate_propagate_keys_in_context(
            self.split_context_keys, self.options.context, "split_context_keys"
        )
        if self.split_context_keys:
            self.options = self.options._fork()
            self.options.explicit_split_context_keys |= self.split_context_keys

    def _inherit_consumer_options(
        self, target: Options, consumer: Options, consumer_local_keys: frozenset[str]
    ) -> frozenset[str]:
        """Apply this feature's forwarding directives, copying consumer options onto target."""
        return target.inherit_from(
            consumer,
            forward_group=self.forward_group,
            forward_group_exclude=self.forward_group_exclude,
            inherit_context_keys=self.inherit_context_keys,
            owner=str(self.name),
            consumer_local_keys=consumer_local_keys,
        )

    def options_forwarded_from(self, consumer: Options, consumer_group: type[FeatureGroup]) -> Options:
        """Copy of these options as core forwards `consumer` into them; nothing is mutated, a conflict raises as in planning.
        `consumer_group` is the consumer's class (`type(self)`); its PROPERTY_MAPPING decides the consumer-local keys."""
        fork = self.options._fork()
        self._inherit_consumer_options(fork, consumer, unforwarded_keys(consumer_group.PROPERTY_MAPPING))
        return fork

    @property
    def connection(self) -> Any:
        """The live connection passed as ``connection=``, or None."""
        return None if self._connection_holder is None else self._connection_holder.connection

    def add_consumer_attribution(self, name: str, keys: frozenset[str]) -> None:
        """Record a consumer attribution, skipping an identical (name, keys) entry.

        Appended per consumer feature group that declares this feature as an input feature.
        Idempotent, which bounds growth on an instance reused across runs but not staleness.
        Also called by the engine to union a merged twin's entries in.
        """
        entry = (name, keys)
        if entry not in self.consumer_attributions:
            self.consumer_attributions.append(entry)

    def record_part(self, part: str | None) -> None:
        """Record the output part this intake asked for (None: the whole feature)."""
        if part is not None:
            self.requested_parts = frozenset({part})
            self.result_parts = frozenset({part})
            self.parts_only = True

    def absorb_parts(self, other: Feature) -> None:
        """Union a merged twin's parts in; call before the initial_requested_data flags merge."""
        self.requested_parts |= other.requested_parts
        self.parts_only = self.parts_only and other.parts_only
        if other.initial_requested_data and not self.initial_requested_data:
            self.result_parts = other.result_parts
        elif other.initial_requested_data:
            if self.result_parts is not None and other.result_parts is not None:
                self.result_parts |= other.result_parts
            else:
                self.result_parts = None

    def absorb_result_index_columns(self, other: Feature) -> None:
        """Union a merged twin's kept key columns in, order kept."""
        self.result_index_columns += tuple(c for c in other.result_index_columns if c not in self.result_index_columns)

    @staticmethod
    def _normalize_allowlist(
        value: frozenset[str] | set[str] | list[str] | tuple[str, ...], param_name: str
    ) -> frozenset[str]:
        if isinstance(value, str) or not isinstance(value, (frozenset, set, list, tuple)):
            raise TypeError(f"{param_name} must be a set, frozenset, list, or tuple of str, got {type(value).__name__}")
        for element in value:
            if not isinstance(element, str):
                raise TypeError(f"{param_name} elements must be str, got {type(element).__name__}")
        return frozenset(value)

    @staticmethod
    def _normalize_required_declarations(
        required: Mapping[str, str | int | float | bool | None] | None,
    ) -> dict[str, str | int | float | bool | None] | None:
        if required is None:
            return None
        if not isinstance(required, Mapping):
            raise TypeError(f"required_declarations must be a Mapping, got {type(required).__name__}")
        result: dict[str, str | int | float | bool | None] = {}
        for key, value in required.items():
            if not isinstance(key, str):
                raise TypeError(f"required_declarations keys must be str, got {type(key).__name__}")
            if value is None:
                result[key] = None
            elif isinstance(value, bool):
                result[key] = bool(value)
            elif isinstance(value, int):
                result[key] = int(value)
            elif isinstance(value, float):
                result[key] = float(value)
            elif isinstance(value, str):
                result[key] = str.__str__(value)
            else:
                raise TypeError(
                    f"required_declarations values must be str, int, float, bool or None, got {type(value).__name__}"
                )
        return result or None

    def _set_feature_group_scope(
        self, feature_group: str | type[FeatureGroup] | None
    ) -> str | type[FeatureGroup] | None:
        return normalize_feature_group_scope(feature_group)

    @classmethod
    def not_typed(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> Feature:
        if options is None:
            options = {}
        name = FeatureName(name) if isinstance(name, str) else name
        return cls(name=name, options=options, feature_group=feature_group, required_declarations=required_declarations)

    @classmethod
    def str_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> Feature:
        return cls._typed_of(name, DataType.STRING, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def int32_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> Feature:
        return cls._typed_of(name, DataType.INT32, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def int64_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(name, DataType.INT64, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def float_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(name, DataType.FLOAT, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def double_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(name, DataType.DOUBLE, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def boolean_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(
            name, DataType.BOOLEAN, options, feature_group, required_declarations=required_declarations
        )

    @classmethod
    def binary_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(name, DataType.BINARY, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def date_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(name, DataType.DATE, options, feature_group, required_declarations=required_declarations)

    @classmethod
    def timestamp_millis_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(
            name, DataType.TIMESTAMP_MILLIS, options, feature_group, required_declarations=required_declarations
        )

    @classmethod
    def timestamp_micros_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(
            name, DataType.TIMESTAMP_MICROS, options, feature_group, required_declarations=required_declarations
        )

    @classmethod
    def decimal_of(
        cls,
        name: str | FeatureName,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> "Feature":
        return cls._typed_of(
            name, DataType.DECIMAL, options, feature_group, required_declarations=required_declarations
        )

    @classmethod
    def _typed_of(
        cls,
        name: str | FeatureName,
        data_type: DataType,
        options: dict[str, Any] | None = None,
        feature_group: str | type[FeatureGroup] | None = None,
        required_declarations: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> Feature:
        if options is None:
            options = {}
        name = FeatureName(name) if isinstance(name, str) else name
        return cls(
            name=name,
            data_type=data_type,
            options=options,
            feature_group=feature_group,
            required_declarations=required_declarations,
        )

    def __eq__(self, other: Any) -> bool:
        return self._equals(other, True)

    def equals_ignoring_compute_frameworks(self, other: Any) -> bool:
        return self._equals(other, False)

    def equals_ignoring_child_options(self, other: Any, *, include_data_type: bool = True) -> bool:
        return self._equals(other, True, include_child_options=False, include_data_type=include_data_type)

    def child_options_differ(self, other: "Feature") -> bool:
        return bool(self._child_options_key() != other._child_options_key())

    def _equals(
        self,
        other: Any,
        include_compute_frameworks: bool,
        include_child_options: bool = True,
        include_data_type: bool = True,
        include_domain: bool = True,
    ) -> bool:
        if not isinstance(other, Feature):
            return False
        return (
            self.name == other.name
            and self.options == other.options
            # __hash__ excludes context, so this probe meets cyclic contexts and needs the cycle-safe walk.
            and _deep_equal(self.options.context, other.options.context)
            and (not include_domain or self.domain == other.domain)
            and (not include_compute_frameworks or self.compute_frameworks == other.compute_frameworks)
            and (not include_data_type or self.data_type == other.data_type)
            and self.implementation_pin == other.implementation_pin
            and self._connection_holder == other._connection_holder
            and (not include_child_options or self._child_options_key() == other._child_options_key())
            and self._input_data_match_key() == other._input_data_match_key()
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_frozen"):
            raise attribute_write_error("Feature", name)
        object.__setattr__(self, name, value)

    def freeze(self) -> None:
        """Make options read-only and store the hash; the top level of copies is writable."""
        if self.__dict__.get("_frozen"):
            return
        self.options.freeze()
        self.consumer_attributions = tuple(self.consumer_attributions)  # type: ignore[assignment]
        if self.child_options is not None:
            self.child_options.freeze()
        if self.compute_frameworks is not None:
            self.compute_frameworks = ReadOnlySet(self.compute_frameworks, "compute_frameworks")
        self.__dict__["_frozen_hash"] = self._hash(True)
        self.__dict__["_frozen"] = True

    def copy_for_plan(self) -> Feature:
        """Copy that keeps the Options subclass (and its fields) of options and child_options."""
        fresh = copy(self)
        fresh.options = self.options._fork()
        if self.child_options is not None:
            fresh.child_options = self.child_options._fork()
        return fresh

    def __getstate__(self) -> dict[str, Any]:
        """The stored hash is not pickled: string hash seeds differ across processes."""
        return {k: v for k, v in self.__dict__.items() if k != "_frozen_hash"}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __deepcopy__(self, memo: dict[int, Any]) -> Feature:
        duplicate = self.__class__.__new__(self.__class__)
        memo[id(self)] = duplicate
        for key, value in self.__dict__.items():
            if key not in _FROZEN_KEYS:
                duplicate.__dict__[key] = deepcopy(value, memo)
        duplicate.consumer_attributions = list(duplicate.consumer_attributions)
        return duplicate

    def __hash__(self) -> int:
        stored = self.__dict__.get("_frozen_hash")
        if stored is not None:
            return int(stored)
        computed = self._hash(True)
        if self.__dict__.get("_frozen"):
            self.__dict__["_frozen_hash"] = computed
        return computed

    def _hash(
        self, include_compute_frameworks: bool, include_child_options: bool = True, include_data_type: bool = True
    ) -> int:
        compute_frameworks_hashable = (
            frozenset(self.compute_frameworks)
            if include_compute_frameworks and self.compute_frameworks is not None
            else None
        )

        return hash(
            (
                self.name,
                self.options,
                self.domain,
                compute_frameworks_hashable,
                self.data_type if include_data_type else None,
                self.implementation_pin,
                self._connection_holder,
                self._child_options_key() if include_child_options else None,
                self._input_data_match_key(),
            )
        )

    @staticmethod
    def _normalize_implementation_pin(
        implementation: str | type | Sequence[str | type] | None,
    ) -> tuple[str, ...] | None:
        if implementation is None:
            return None
        items = (
            implementation
            if isinstance(implementation, Sequence) and not isinstance(implementation, str)
            else [implementation]
        )
        if len(items) == 0:
            raise ValueError("An implementation pin needs at least one name or Implementation class.")
        names: list[str] = []
        for item in items:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, type):
                names.append(f"{item.__module__}:{item.__qualname__}")
            else:
                raise TypeError(
                    f"An implementation pin must be a name or an Implementation class, got {type(item).__name__}."
                )
        return tuple(names)

    @property
    def input_data_match(self) -> tuple[DataAccessReader, Any] | None:
        return self._input_data_match

    @input_data_match.setter
    def input_data_match(self, value: tuple[DataAccessReader, Any] | None) -> None:
        self._input_data_match = value
        self._input_data_match_cached_key: tuple[DataAccessReader, str] | None = None
        if value is not None:
            reader, access = value
            fallback = type(access).__name__
            identity = safe_field(lambda: reader.data_access_identity(access), fallback)
            self._input_data_match_cached_key = (reader, identity)

    def _input_data_match_key(self) -> tuple[DataAccessReader, str] | None:
        return self._input_data_match_cached_key

    def __copy__(self) -> Feature:
        """A value-equal Feature owning the mutable containers __eq__/__hash__ read (#910).

        options and child_options are rebuilt while every option VALUE stays shared by reference:
        _deep_hashable falls back to repr() for an unhashable non-container leaf and the default repr
        embeds the object address, so deep-copying a value would silently shift this Feature's hash and
        break the very dedup the copy protects. Both containers are written in place by the engine
        (intake forwarding, strict_type_enforcement, matcher writes), which is what the copy stops.

        compute_frameworks is hashed too, so it is owned for the same reason. A shallow set() copy is
        enough: its elements are classes, not option values with a repr/address hazard.

        consumer_attributions is owned too, since the engine appends to it in place.
        """
        # One level: a Feature nested inside child_options.group keeps sharing its own options, the
        # documented limitation class of _isolate_forwarded_value.
        duplicate = self.__class__.__new__(self.__class__)
        duplicate.__dict__.update(self.__dict__)
        for key in _FROZEN_KEYS:
            duplicate.__dict__.pop(key, None)
        duplicate.options = copy(self.options)
        if self.child_options is not None:
            duplicate.child_options = copy(self.child_options)
        if self.compute_frameworks is not None:
            duplicate.compute_frameworks = set(self.compute_frameworks)
        duplicate.consumer_attributions = list(self.consumer_attributions)
        return duplicate

    def _child_options_key(self) -> Any:
        """Cycle-safe identity view of child_options for __eq__/__hash__ (#608).

        child_options can hold features value-equal to self, so a deep compare recurses
        forever. _reduce mirrors the Feature.__eq__/Options.__eq__ fields, with an id()
        visited guard that collapses an already-seen feature to its name to terminate.
        """
        if self.child_options is None:
            return None
        return self._reduce(self.child_options.group, frozenset())

    @staticmethod
    def _reduce(value: Any, seen: frozenset[int]) -> Any:
        if isinstance(value, Feature):
            if id(value) in seen:
                return ("feature", value.name)
            seen = seen | {id(value)}
            compute_frameworks = frozenset(value.compute_frameworks) if value.compute_frameworks is not None else None
            child_group = Feature._reduce(value.child_options.group, seen) if value.child_options is not None else None
            return (
                "feature",
                value.name,
                Feature._reduce(value.options.group, seen),
                Feature._reduce(value.options.context, seen),
                value.domain,
                compute_frameworks,
                value.data_type,
                child_group,
            )
        if isinstance(value, Options):
            return ("options", Feature._reduce(value.group, seen))
        if isinstance(value, HashableDict):
            # _reduce's output is an equality key, so a node keeps its type tag here.
            return ("hashable_dict", Feature._reduce(value.data, seen))
        if isinstance(value, (dict, list, tuple, frozenset, set)):
            # _reduce handles containers itself, so it needs the same cycle guard as _deep_hashable.
            if id(value) in seen:
                return _CYCLE
            seen = seen | {id(value)}
        if isinstance(value, dict):
            items = [(key, Feature._reduce(val, seen)) for key, val in value.items()]
            # Same canonical reduction as _deep_hashable uses.
            return _reduce_dict_items(items)
        if isinstance(value, (frozenset, set)):
            return frozenset(Feature._reduce(item, seen) for item in value)
        if isinstance(value, (list, tuple)):
            return tuple(Feature._reduce(item, seen) for item in value)
        return _deep_hashable(value)

    def _split_context_hashable(self, split_keys: frozenset[str]) -> Any:
        """Order-independent view of this feature's context values for the split keys."""
        if not split_keys:
            return ()
        context = self.options.context
        relevant = {key: context[key] for key in split_keys if key in context}
        if not relevant:
            return ()
        return SequencesAlikeDict(relevant)

    def _input_data_match_part(self) -> HashableDict | None:
        """The raw input data match as a grouping key part, compared by equality."""
        return None if self.input_data_match is None else HashableDict({"match": self.input_data_match})

    def grouping_key(self, split_keys: frozenset[str] | None, include_data_type: bool) -> tuple[Any, ...]:
        """Dict key for grouping: features share a group only when the parts are equal, not just their hashes."""
        keys = self.options.split_context_keys if split_keys is None else split_keys
        compute_frameworks_hashable = (
            frozenset(self.compute_frameworks) if self.compute_frameworks is not None else None
        )
        split_context = self._split_context_hashable(keys)
        match = self._input_data_match_part()
        if include_data_type and self.data_type is not None:
            return (self.options, compute_frameworks_hashable, split_context, match, self.data_type)
        return (self.options, compute_frameworks_hashable, split_context, match)

    def similarity_hash(self, split_keys: frozenset[str] | None = None) -> int:
        """Hash of grouping_key: options, compute framework, split-key context values, input data match, data type.

        Step building later re-merges groups that differ only in data type
        (ExecutionPlan._merge_same_framework_groups), except artifact groups, overlapping written
        columns (a name, or a shared part of it), same-named features differing in context, filtered or read by
        differing same-named features (in that merge only), differing filters or a variant conflict.

        When split_keys is None it falls back to THIS feature's own options.split_context_keys, a
        per-feature convenience. Production grouping in
        ExecutionPlan.group_features_by_compute_framework_and_options passes the resolution-wide
        union of every in-scope feature's split_context_keys plus the group's split_key keys; any caller
        performing grouping must pass that resolution-wide split_keys rather than relying on the per-feature default.
        data_type is excluded when None so None-typed features can join typed groups.
        """
        return hash(self.grouping_key(split_keys, include_data_type=True))

    def base_similarity_hash(self, split_keys: frozenset[str] | None = None) -> int:
        """similarity_hash without data_type, for lenient grouping of None-typed features.

        split_keys follows the same rule as similarity_hash: None falls back to THIS feature's own
        options.split_context_keys (a per-feature convenience), whereas production grouping in
        ExecutionPlan.group_features_by_compute_framework_and_options passes the resolution-wide
        union of every in-scope feature's split_context_keys plus the group's split_key keys. Any caller
        performing grouping must pass that resolution-wide split_keys rather than relying on the per-feature default.
        """
        return hash(self.grouping_key(split_keys, include_data_type=False))

    def _set_domain(self, domain: str | Domain | None, domain_options: str | Domain | None) -> None | Domain:
        if domain:
            return domain if isinstance(domain, Domain) else Domain(domain)
        elif domain_options:
            return domain_options if isinstance(domain_options, Domain) else Domain(domain_options)
        return None

    def _set_compute_framework(
        self, compute_framework: str | None, compute_framework_options: str | None
    ) -> type[ComputeFramework] | None:
        if compute_framework:
            return FeatureValidator.validate_and_resolve_compute_framework(
                compute_framework, compute_framework_subclasses(), "parameter"
            )
        elif compute_framework_options:
            return FeatureValidator.validate_and_resolve_compute_framework(
                compute_framework_options, compute_framework_subclasses(), "options"
            )
        return None

    def get_compute_framework(self) -> type[ComputeFramework]:
        if self.chosen_compute_framework is not None:
            return self.chosen_compute_framework
        FeatureValidator.validate_compute_frameworks_resolved(self.compute_frameworks, str(self.name))
        assert self.compute_frameworks is not None
        if len(self.compute_frameworks) != 1:
            raise ValueError(
                f"Feature {self.name} has no chosen compute framework and allows {len(self.compute_frameworks)}: "
                f"{sorted(c.get_class_name() for c in self.compute_frameworks)}."
            )
        return next(iter(self.compute_frameworks))

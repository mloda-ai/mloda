from __future__ import annotations

import inspect
import logging
from collections.abc import Collection, Mapping
from types import MappingProxyType
from typing import Any, ClassVar, Callable, cast, final
from abc import ABC, ABCMeta
from weakref import WeakSet

from mloda.core.abstract_plugins.components.base_artifact import BaseArtifact
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.data_types import DataType

from mloda.core.abstract_plugins.components.credential_leaves import public_key_names
from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.base_feature_group_version import (
    BaseFeatureGroupVersion,
    ThirdPartyVersionMode,
)
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_author_guards import (
    install_name_path_presence_guard,
    install_required_when_guard,
    validate_name_binding,
    warn_captureless_without_binding,
)
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import (
    CHAIN_SEPARATOR,
    COLUMN_SEPARATOR,
    FeatureChainParser,
    option_key_is_present,
)
from mloda.core.abstract_plugins.components.property_spec import PropertySpec, is_no_default
from mloda.core.abstract_plugins.components.subclass_registry import SubclassRegistry
from mloda.core.abstract_plugins.components.subtype_declaration import SubtypeDeclaration
from mloda.core.abstract_plugins.components.divergence import (
    Divergence,
    DivergenceSource,
    checked_names,
    stamped,
    validate_divergences,
)
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.match_rejection import CoreDeclineCode, record_match_rejection
from mloda.core.abstract_plugins.compute_framework import ComputeFramework, compute_framework_subclasses
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.components.options import Options, _isolate_forwarded_value
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.utils import (
    contained_raise_reason,
    is_match_abort,
    is_nominal_subclass,
    safe_field,
)

logger = logging.getLogger(__name__)

_registry: SubclassRegistry[type["FeatureGroup"]] = SubclassRegistry()


_INSTANCE_SHELLS: dict[type, type] = {}


def _instance_shell(cls: type) -> type:
    """A non-FeatureGroup class whose instances can take cls as their __class__."""
    # __class__ assignment needs the same base below the first class adding __dict__ (ABC or object in practice).
    layout = cls
    while layout.__base__ is not None and not (layout.__dictoffset__ and not layout.__base__.__dictoffset__):
        layout = layout.__base__
    root = layout.__base__ or object
    if root not in _INSTANCE_SHELLS:
        _INSTANCE_SHELLS[root] = type("_InstanceShell", (root,), {})
    return _INSTANCE_SHELLS[root]


_FROZEN_DECLARATIONS = frozenset({"PROPERTY_MAPPING", "PUBLIC_CREDENTIAL_KEYS"})
_frozen_groups: WeakSet[type] = WeakSet()


def _owner_is_unfrozen(cls: type, name: str) -> bool:
    owner = next(c for c in cls.__mro__ if name in c.__dict__)
    return owner not in _frozen_groups


def _freeze_declarations(cls: type[FeatureGroup], credential_keys: tuple[str, ...]) -> None:
    """Make PROPERTY_MAPPING a read-only copy and refuse later reassignment of the frozen declarations."""
    # Deliberate: the per-generation key caches read these once, so a later edit would go unseen.
    # If you need them changeable after registration, raise an issue at https://github.com/mloda-ai/mloda/issues
    mapping = cls.PROPERTY_MAPPING
    if isinstance(mapping, Mapping) and _owner_is_unfrozen(cls, "PROPERTY_MAPPING"):
        cls.PROPERTY_MAPPING = MappingProxyType(dict(mapping))
    if _owner_is_unfrozen(cls, "PUBLIC_CREDENTIAL_KEYS"):
        cls.PUBLIC_CREDENTIAL_KEYS = credential_keys
    _frozen_groups.add(cls)


def _refuse_frozen_declaration(cls: type, name: str) -> None:
    if name in _FROZEN_DECLARATIONS and cls in _frozen_groups:
        raise TypeError(
            f"{cls.__name__}.{name} is frozen once the class registers: declare it in the class body (or set it in "
            f"__init_subclass__ before super().__init_subclass__()). If you need it changeable after registration, "
            f"raise an issue at https://github.com/mloda-ai/mloda/issues"
        )


class _FeatureGroupMeta(ABCMeta):
    """Metaclass that refuses reassigning or deleting a registered group's frozen declarations."""

    def __setattr__(cls, name: str, value: Any) -> None:
        _refuse_frozen_declaration(cls, name)
        super().__setattr__(name, value)

    def __delattr__(cls, name: str) -> None:
        _refuse_frozen_declaration(cls, name)
        super().__delattr__(name)


class FeatureGroup(ABC, metaclass=_FeatureGroupMeta):
    """Base class for all feature groups.

    A subclass that defines `__init_subclass__` must call `super().__init_subclass__()`, since that call
    is what registers it as a known feature group.

    Feature groups that derive new features from existing ones (chained
    features) should also inherit from ``FeatureChainParserMixin``. The mixin
    handles feature name parsing via ``PREFIX_PATTERN``/``SUFFIX_PATTERN``,
    ``PROPERTY_MAPPING`` validation, and provides a default ``input_features``
    implementation::

        from mloda.provider import FeatureChainParserMixin, FeatureGroup, PropertySpec

        class MyFeatureGroup(FeatureChainParserMixin, FeatureGroup):
            PREFIX_PATTERN = r".*__(?P<operation_type>[\\w]+)_my_op$"
            PROPERTY_MAPPING = {
                "operation_type": PropertySpec(
                    "Operation to apply.",
                    allowed_values={"add": "Addition", "sub": "Subtraction"},
                    strict_validation=True,
                ),
            }

            @classmethod
            def calculate_feature(cls, data, features):
                ...

    Subclass ``FeatureGroup`` directly (without the mixin) for primary-source
    feature groups that load raw data and have no input features. In that case,
    implement ``input_features`` (return ``None`` to mark as root) and
    ``match_feature_group_criteria``.

    Optional overrides (with defaults):
        - ``match_feature_group_criteria``: default matches the class name
        - ``domain``: default is the default domain
        - ``compute_framework_rule``: default allows all compute frameworks
        - ``index_columns``: default is None
        - ``return_data_type_rule``: default is None

    See ``FeatureChainParserMixin`` and ``docs/in_depth/property-mapping.md``
    for the full PROPERTY_MAPPING reference.
    """

    OUTPUT_PARTS: ClassVar[tuple[str, ...] | None] = None
    """Parts of `<feature>~<part>` this group returns; ANY_OUTPUT_PART names them at run time. None declares none."""

    PROPERTY_MAPPING: ClassVar[Mapping[str, PropertySpec] | None] = None
    """Override in subclasses to declare configurable parameters.

    Each key is a parameter name. Each value is a ``PropertySpec`` carrying the
    explanation, the value space (``allowed_values``), flags (``context``,
    ``strict_validation``), and optional validators. See
    ``docs/in_depth/property-mapping.md`` for the full specification.
    """

    PUBLIC_CREDENTIAL_KEYS: ClassVar[tuple[str, ...]] = ()
    """Credential keys whose values this group declares non-secret, so they print unmasked."""

    NOT_SECRET_OPTIONS: ClassVar[Mapping[str, str]] = MappingProxyType({})
    """Option keys the secret-shaped option check skips, each with the reason it holds no secret."""

    SUBTYPES: ClassVar[SubtypeDeclaration | None] = None
    """Declarative subtype dimension of the family; ``None`` means no subtype dimension.
    The derived accessors below are ``@final`` (type-checker enforced) and derived from SUBTYPES."""

    DIVERGENCES: ClassVar[tuple[Divergence, ...]] = ()
    """Declared differences of this group from its reference contract; not used when choosing implementations."""

    CONTRACT_VERSION: ClassVar[int | None] = None
    """Version of the reference contract this group follows; None when it declares none."""

    VARIANTS: ClassVar[frozenset[str]] = frozenset()
    """Variant names the contract allows; an Implementation's VARIANT records must name one of them."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls.VARIANTS = checked_names(f"{cls.__name__}.VARIANTS", cls.VARIANTS)
        if "contract_version" in cls.__dict__:
            raise TypeError(f"{cls.__name__} declares 'contract_version'; a FeatureGroup spells it CONTRACT_VERSION.")
        version = cls.CONTRACT_VERSION
        if version is not None:
            if isinstance(version, bool) or not isinstance(version, int):
                raise TypeError(f"{cls.__name__}.CONTRACT_VERSION must be None or an int, got {version!r}")
            if version < 1:
                raise ValueError(f"{cls.__name__}.CONTRACT_VERSION must be at least 1, got {version}")
        if "divergences" in cls.__dict__:
            raise TypeError(f"{cls.__name__} declares 'divergences'; a FeatureGroup spells it DIVERGENCES.")
        FeatureChainParser.validate_property_mapping_defaults(cls.__name__, cls.PROPERTY_MAPPING)
        credential_keys = public_key_names(cls.__name__, cls.PUBLIC_CREDENTIAL_KEYS)
        validate_name_binding(cls)
        warn_captureless_without_binding(cls)
        install_name_path_presence_guard(cls)
        install_required_when_guard(cls)
        cls._validate_subtype_declaration()
        validate_divergences(
            cls.__name__, cls.DIVERGENCES, cls.subtype_universe, cls.OUTPUT_PARTS, variants=cls.VARIANTS
        )
        _freeze_declarations(cls, credential_keys)
        _registry.add(cls)

    @classmethod
    def divergence_records(cls) -> tuple[Divergence, ...]:
        """The declared DIVERGENCES, stamped with the feature group source."""
        return tuple(stamped(r, DivergenceSource.FEATURE_GROUP, None) for r in cls.DIVERGENCES)

    @classmethod
    def _overrides(cls, method_name: str) -> bool:
        """True when cls replaces the FeatureGroup base classmethod."""
        own = getattr(getattr(cls, method_name), "__func__", None)
        base = getattr(getattr(FeatureGroup, method_name), "__func__", None)
        return own is not base

    @classmethod
    def _validate_subtype_declaration(cls) -> None:
        """Enforce the shape-A class-dependent checks of SUBTYPES at class-definition time."""
        declaration = cls.SUBTYPES
        if declaration is None or declaration.key is None:
            return

        if declaration.key not in cls.declared_option_keys():
            raise ValueError(
                f"{cls.__name__} declares subtype key '{declaration.key}', "
                f"which is not a declared PROPERTY_MAPPING key."
            )

        declared_values = cls.declared_option_values(declaration.key)
        if not declared_values:
            raise ValueError(
                f"{cls.__name__} declares subtype key '{declaration.key}' without an enumerable value space; "
                f"predicate-validated keys must declare an explicit universe with a resolver instead."
            )

        colliding = declaration.family_names() & declared_values
        if colliding:
            raise ValueError(
                f"{cls.__name__} declares parametric families {sorted(colliding)} that collide "
                f"with declared values of subtype key '{declaration.key}'."
            )

        if declaration.supported is not None:
            universe = declared_values | declaration.family_names()
            for framework_name, values in declaration.supported.items():
                overreach = frozenset(values) - universe
                if overreach:
                    raise ValueError(
                        f"{cls.__name__} declares supported subtypes {sorted(overreach)} on "
                        f"{framework_name} that are outside its subtype universe."
                    )

    @classmethod
    def declared_option_keys(cls) -> frozenset[str]:
        """Return the top-level parameter names declared in ``PROPERTY_MAPPING``."""
        if cls.PROPERTY_MAPPING is None:
            return frozenset()
        return frozenset(str(key) for key in cls.PROPERTY_MAPPING)

    @final
    @classmethod
    def declared_option_values(cls, key: str) -> frozenset[str]:
        """Return the stringified enumerable value space of a ``PROPERTY_MAPPING`` key;
        predicate-only and absent keys yield an empty set."""
        if cls.PROPERTY_MAPPING is None or key not in cls.PROPERTY_MAPPING:
            return frozenset()
        extracted = FeatureChainParser.extract_property_values(cls.PROPERTY_MAPPING[key])
        if not isinstance(extracted, (Mapping, Collection)) or isinstance(extracted, (str, bytes)):
            return frozenset()
        return frozenset(str(value) for value in extracted)

    @final
    @classmethod
    def subtype_universe(cls) -> frozenset[str]:
        """Every subtype this family declares: declared values or literals plus family names."""
        cached: frozenset[str] | None = cls.__dict__.get("_subtype_universe_cache")
        if cached is not None:
            return cached
        declaration = cls.SUBTYPES
        if declaration is None:
            universe: frozenset[str] = frozenset()
        elif declaration.key is not None:
            universe = cls.declared_option_values(declaration.key) | declaration.family_names()
        else:
            universe = frozenset(declaration.universe or ()) | declaration.family_names()
        setattr(cls, "_subtype_universe_cache", universe)
        return universe

    @final
    @classmethod
    def supported_subtypes(cls, compute_framework: type[ComputeFramework]) -> frozenset[str]:
        """Subtypes supported on a compute framework; ``supported`` is a sparse override, so
        frameworks absent from it keep the full universe."""
        declaration = cls.SUBTYPES
        if declaration is None:
            return frozenset()
        if declaration.supported is not None:
            framework_name = compute_framework.get_class_name()
            if framework_name in declaration.supported:
                return frozenset(declaration.supported[framework_name])
        return cls.subtype_universe()

    @final
    @classmethod
    def resolve_subtype(cls, feature_name: FeatureName | str, options: Options) -> str | None:
        """Resolve the raw subtype of a concrete feature: name parsing first, then options; never raises."""
        declaration = cls.SUBTYPES
        if declaration is None:
            return None

        name = str(feature_name)
        resolver = declaration.resolver
        if resolver is not None:
            resolved = safe_field(lambda: resolver(name, options), None)
            if resolved is None:
                return None
            return str(resolved)
        if declaration.key is None:
            return None

        key = declaration.key
        source, separator, _ = name.rpartition(CHAIN_SEPARATOR)
        if separator and source:
            patterns: list[Any] = safe_field(cls._get_prefix_patterns, [])
            if patterns:
                # Malformed patterns degrade to the options fallback instead of raising.
                parsed = safe_field(
                    lambda: FeatureChainParser.resolve_name(name, patterns, cls.PROPERTY_MAPPING).value_for(key),
                    None,
                )
                if parsed is not None:
                    return parsed

        spec = (cls.PROPERTY_MAPPING or {}).get(key)
        value = cls.options_with_defaults(options).get(key)
        if value is None:
            return None
        if spec is not None:
            # Mirror matcher normalization: unwrap singleton containers and validate.
            normalized = safe_field(lambda: FeatureChainParser._process_found_property_value(value, key, spec), None)
            if normalized is not None and len(normalized) == 1:
                return str(next(iter(normalized)))
        return str(value)

    @classmethod
    def _get_prefix_patterns(cls) -> list[Any]:
        """Collect name patterns for groups without the chain parser mixin."""
        return FeatureChainParser.prefix_patterns_of(cls)

    @final
    @classmethod
    def name_bindings(cls, feature_name: FeatureName | str) -> dict[str, Any]:
        """Option values the feature name binds (after name_converter); empty without patterns or if they cannot read it."""
        patterns: list[Any] = safe_field(cls._get_prefix_patterns, [])
        if not patterns:
            return {}
        resolution = safe_field(
            lambda: FeatureChainParser.resolve_name(feature_name, patterns, cls.PROPERTY_MAPPING),
            None,
        )
        if resolution is None:
            return {}
        return dict(resolution.bindings)

    @final
    @classmethod
    def options_with_defaults(
        cls, options: Options, bindings: dict[str, Any] | None = None, *, fill_bindings: bool = True
    ) -> Options:
        """Return an Options with every absent PROPERTY_MAPPING key that declares a concrete default
        materialized from its spec (context or group per the spec); present values are never overridden.
        A key in bindings never gets a default; with fill_bindings an absent one gets its bound value."""
        mapping = cls.PROPERTY_MAPPING or {}
        bindings = bindings or {}
        memo: dict[int, Any] = {}
        fills_group: dict[str, Any] = {}
        fills_context: dict[str, Any] = {}
        for key, spec in mapping.items():
            # An opted-in spec honors an explicit None: presence, not non-None-ness, gates the fill.
            present = option_key_is_present(spec, key, options)
            if present:
                continue
            if key in bindings:
                if not fill_bindings:
                    continue
                value = bindings[key]
                # Context, not group: the Options hash is group-only, so a bound fill never changes identity.
                to_context = key not in options.group
            else:
                if is_no_default(spec.default) or spec.default is None:
                    continue
                # Isolate the class-level default so a compute-time mutation cannot corrupt the spec.
                value = _isolate_forwarded_value(spec.default, memo)
                to_context = key not in options.group and (key in options.context or bool(spec.context))
            # Fill where the key already sits (present-as-None), else per the spec's classification.
            if to_context:
                fills_context[key] = value
            else:
                fills_group[key] = value
        if not fills_group and not fills_context:
            return options
        return options.rebuild(group={**options.group, **fills_group}, context={**options.context, **fills_context})

    @final
    @classmethod
    def read_option(cls, key: str, options: Options, feature_name: FeatureName | str | None = None) -> Any:
        """A declared key's value (present option, else name-bound value, else default); raises if undeclared."""
        if key not in (cls.PROPERTY_MAPPING or {}):
            raise ValueError(f"{cls.__name__} reads option '{key}', which its PROPERTY_MAPPING does not declare.")
        bindings = cls.name_bindings(feature_name) if feature_name is not None else None
        return cls.options_with_defaults(options, bindings).get(key)

    @final
    @classmethod
    def canonical_subtype(cls, subtype: str) -> str:
        """Collapse a parametric instance ``<family>_<digits>`` to its family name, else identity;
        a declared universe member never collapses."""
        declaration = cls.SUBTYPES
        if declaration is None:
            return subtype
        if subtype in cls.subtype_universe():
            return subtype
        stem, separator, tail = subtype.rpartition("_")
        if separator and tail.isdigit() and stem in declaration.family_names():
            return stem
        return subtype

    @final
    @classmethod
    def subtype_support_matrix(cls) -> dict[str, frozenset[str]]:
        """Supported subtypes per declared compute framework; empty for abstract classes and
        families without a subtype dimension. For an operation group it is the implementations' ``supported``
        intersected with the group's ``SUBTYPES.supported``; ``accepts`` is not reflected.
        Raises ValueError when ``supports_compute_framework`` is hand-overridden or a ``supported`` key names
        no declared compute framework."""
        if inspect.isabstract(cls):
            return {}

        universe = cls.subtype_universe()
        if not universe:
            return {}

        if cls._overrides("supports_compute_framework"):
            raise ValueError(
                f"{cls.get_class_name()} overrides supports_compute_framework, so the hand-written hook makes "
                f"the declared subtype support matrix unverifiable; the declaration is not authoritative."
            )

        declaration = cls.SUBTYPES
        if declaration is not None and declaration.supported is not None:
            declared_frameworks = {cfw.get_class_name() for cfw in cls.compute_framework_definition()}
            unmatched = sorted(set(declaration.supported) - declared_frameworks)
            if unmatched:
                raise ValueError(
                    f"{cls.get_class_name()} declares supported subtypes for {unmatched}, "
                    f"which name no declared compute framework of the class."
                )

        implemented = cls._implemented_subtype_matrix()
        if implemented is not None:
            return implemented

        return {
            compute_framework.get_class_name(): cls.supported_subtypes(compute_framework)
            for compute_framework in cls.compute_framework_definition()
        }

    @classmethod
    def _implemented_frameworks(cls) -> set[type[ComputeFramework]] | None:
        """Frameworks served by Implementations; None for groups that do not delegate to them."""
        return None

    @classmethod
    def _implemented_subtype_matrix(cls) -> dict[str, frozenset[str]] | None:
        """Subtype matrix read from Implementations; None for groups that do not delegate to them."""
        return None

    def __init__(self) -> None:
        pass

    @classmethod
    def description(cls) -> str:
        """
        Returns a description for this feature group.

        The method returns the class's own docstring if it has been overridden from
        the base class's docstring. Otherwise, it falls back to the class name.
        This behavior allows subclasses to easily customize their description.
        """
        base_doc = (FeatureGroup.__doc__ or "").strip()
        current_doc = (cls.__doc__ or "").strip()

        if current_doc and current_doc != base_doc:
            return current_doc
        return cls.get_class_name()

    @classmethod
    def version(cls) -> str:
        """
        Version: mloda version, module name, and a hash of the code this class runs (first-party MRO classes, reachable
        functions, classes and constants; third-party per version_third_party_mode()). Override version() to customize.
        """
        return BaseFeatureGroupVersion.version(cls)

    @classmethod
    def version_third_party_mode(cls) -> ThirdPartyVersionMode:
        """Whether version()'s hash reacts to reachable third-party dependency versions; INCLUDE by default."""
        return ThirdPartyVersionMode.INCLUDE

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> Mapping[str, str | int | float | bool]:
        """Scalar attributes this group declares on its extender hooks; empty by default."""
        return {}

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        """
        Validate the input data before feature calculation.

        Override this method to implement custom input validation logic.
        Raise a ValueError with a descriptive message if validation fails.
        If the method returns without raising, validation is considered passed.
        """
        return None

    @classmethod
    def validate_output_features(cls, data: Any, features: FeatureSet) -> None:
        """
        Validate the output data after feature calculation.

        Override this method to implement custom output validation logic.
        Raise a ValueError with a descriptive message if validation fails.
        If the method returns without raising, validation is considered passed.
        """
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        """
        This function should be used to calculate the feature.
        """
        return None

    @classmethod
    def replaces_rows(cls) -> bool:
        """True when calculate_feature returns a new frame with other rows than its input; each step then
        writes its own frame and must not mutate the input in place."""
        return False

    @staticmethod
    def artifact() -> type[BaseArtifact] | None:
        """
        Returns the artifact associated with this feature group.

        Artifacts are data generated by a feature group and can be used by other feature groups.
        This is necessary for scenarios such as embeddings, where the output of one feature group
        serves as an input for another, enabling complex data transformations and feature engineering
        workflows.

        This method should be overridden by subclasses to provide the specific artifact
        that the feature group generates or uses. If no artifact is associated with the
        feature group, this method should return None.
        """
        return None

    @final
    @classmethod
    def load_artifact(cls, features: FeatureSet) -> Any:
        """
        Convenience function to load an artifact associated with the given FeatureSet.

        This method utilizes the `artifact` method to retrieve the specific artifact class
        associated with the feature group. It then calls the `load` method of the artifact class
        to load the artifact data.
        """
        artifact = cls.artifact()
        if artifact is None:
            raise ValueError(f"Artifact load is called, but not implemented: {cls.get_class_name()}.")
        return artifact.load(features)

    def set_feature_name(self, config: Options, feature_name: FeatureName) -> FeatureName:
        """
        Allows modification of the feature name based on configuration.

        This method provides a hook for subclasses to modify the feature name based on the
        provided options and the initial feature name. The default implementation simply
        returns the original feature name, but subclasses can override this method to implement
        custom logic for feature name modification.

        For sub-column requests (e.g., "base_feature~1"), the feature name is normalized
        to the base feature name if it matches a supported feature via the base name.
        """
        base_name = self.get_column_base_feature(str(feature_name))
        if base_name != str(feature_name) and base_name in self.feature_names_supported():
            return FeatureName(base_name)
        return feature_name

    @classmethod
    def output_parts(cls, feature_name: str, options: Options) -> tuple[str, ...] | None:
        """The declared output parts for this feature; override when they depend on the name or options."""
        return cls.OUTPUT_PARTS

    @staticmethod
    def split_output_part(name: str) -> tuple[str, str] | None:
        """Split `<base>~<part>` on the first `~` of the last chain segment; None when there is no well-formed part."""
        prefix, chain_separator, segment = name.rpartition(CHAIN_SEPARATOR)
        base_tail, separator, part = segment.partition(COLUMN_SEPARATOR)
        base = prefix + chain_separator + base_tail
        if not separator or not base_tail:
            return None
        if (
            not part.split(COLUMN_SEPARATOR)[0]
            or part != part.strip()
            or any(char.isspace() and char != " " for char in part)
        ):
            return None
        return base, part

    @classmethod
    def matches_whole_name(cls, name: str) -> bool:
        """True when a match of `name` is the whole name, not a `<base>~<part>` read of a base."""
        split = cls.split_output_part(name)
        return split is None or cls.get_column_base_feature(name) != split[0]

    @staticmethod
    def apply_naming_convention(
        result: Any, feature_name: str, suffix_generator: Callable[[int], str] | None = None
    ) -> dict[str, Any]:
        """
        Maps a 2D multi-column result (more than 1 column) to {feature_name~0: col0, ...}; returns {} otherwise.

        A custom suffix_generator producing non-digit suffixes won't be stripped by get_column_base_feature.
        """
        if hasattr(result, "shape") and len(result.shape) > 1 and result.shape[1] > 1:
            output = {}
            for col_idx in range(result.shape[1]):
                suffix = suffix_generator(col_idx) if suffix_generator else str(col_idx)
                col_name = f"{feature_name}~{suffix}"
                output[col_name] = result[:, col_idx]
            return output
        return {}

    @staticmethod
    def get_column_base_feature(column_name: str) -> str:
        """
        Strips a trailing ~N (digits-only) suffix, matching the last separator, not the first.

        Returns the name unchanged if there is no such trailing digit suffix, or nothing precedes
        the separator (e.g. "~5").
        """
        base, separator, suffix = column_name.rpartition(COLUMN_SEPARATOR)
        if separator and base and suffix.isdecimal():
            return base
        return column_name

    @staticmethod
    def expand_feature_columns(feature_name: str, num_columns: int) -> list[str]:
        """
        Generates a list of column names with ~N suffixes.

        Returns a list of column names following the pattern: ["feature~0", "feature~1", ...]
        """
        return [f"{feature_name}~{i}" for i in range(num_columns)]

    @staticmethod
    def resolve_multi_column_feature(feature_name: str, available_columns: set[str]) -> list[str]:
        """
        Resolves a feature name to its corresponding column(s) in the available columns.

        If the exact feature_name exists in available_columns, returns [feature_name].
        Otherwise, finds all columns matching the pattern {feature_name}~* and returns them sorted.
        If no matches found, returns [feature_name] (caller will handle the error).
        """
        if feature_name in available_columns:
            return [feature_name]

        matching_columns = [col for col in available_columns if col.startswith(f"{feature_name}~")]

        if matching_columns:
            return sorted(matching_columns)

        return [feature_name]

    @classmethod
    def return_data_type_rule(cls, feature: Feature) -> DataType | None:
        """
        Specifies a fixed return data type for this feature group, if applicable.

        If this feature group always returns a specific data type, this method should
        return that data type. Otherwise, it should return None, indicating that the
        data type is not fixed and may vary depending on the input or computation.
        It types the feature's own column only, never its `~` parts.
        feature.options holds declared defaults and name-bound values, not per-run parameters.
        Treat feature as read-only: writes may not be kept.
        """
        return None

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        """
        Defines the input features required by this feature group.

        If this feature depends on other features as input, this method should return a set
        containing those features. If it does not depend on any other features (i.e., it is
        a root feature), it should return None.

        The specific input features may depend on the provided options and the feature name.
        """
        # Contained: this is the root-feature protocol signal, which is_root reads as "this IS a root" (#845).
        raise NotImplementedError

    @final
    @classmethod
    def declared_input_features(cls, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        """`input_features` resolved from the class, usable on an abstract base without subclassing."""
        if not inspect.isabstract(cls):
            return cls().input_features(options, feature_name)
        instance = cast(FeatureGroup, object.__new__(_instance_shell(cls)))
        instance.__class__ = cls
        cls.__init__(instance)
        return instance.input_features(options, feature_name)

    @classmethod
    def index_columns(cls) -> list[Index] | None:
        """
        Specifies the index columns used for merging or joining data.

        This method should return a list of Index objects representing the columns to be
        used as indices for merging or joining dataframes. The indices can be defined by
        name, by user-set index, or by the features themselves.

        This method also provides an opportunity to validate given indices against the
        aforementioned sources, if implemented.
        """
        return None

    @classmethod
    def supports_index(cls, index: Index) -> bool | None:
        """
        Check if this feature group supports the given index.

        This method checks the index against the feature group's supported index columns.
        If no index columns are defined, any index is accepted.

        Args:
            index: The index to check for support.

        Returns:
            None: No index constraint defined (accepts any index)
            True: Index is supported
            False: Index is not supported
        """
        supported_index_columns = cls.index_columns()

        if supported_index_columns is None:
            return None

        for supported_index_column in supported_index_columns:
            if index.is_a_part_of(supported_index_column):
                return True

        return False

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        """
        Determines whether this feature group matches the given criteria.

        This method returns True if the feature_name matches the criteria defined by this
        feature group, and False otherwise. The criteria may include the feature name,
        options, and data access collection.

        Every caller reads the return for truthiness, so any falsy value is a non-match and any truthy a match.

        The if statement contains the rules. Each case has different use cases.
        You can disallow them by removing them. However, often you can just use the default.
        If you want to implement a concrete implementation, e.g. just accept specific names,
        then you can overwrite this function.

        The options view depends on the caller. Feature resolution passes declared (pre-default)
        options. GlobalFilter matches a filter feature after intake, passing that feature's own
        options enriched from the resolved feature's effective (post-default) ones: a key the filter
        feature declares itself keeps its declared value, an omitted key arrives materialized.
        Matching logic that reads option values can therefore see different values on the two paths.
        See ``docs/in_depth/property-mapping.md`` ("Applying declared defaults").

        Writes to ``options`` reach the feature only if this candidate wins.

        A matched candidate must also pass the value validation and ``match_guard`` of its PROPERTY_MAPPING;
        a widening override keeps them via ``cls.passes_option_declarations(options)``.
        """
        if not cls._matches_by_default_rules(feature_name, options, data_access_collection):
            return False

        return cls.passes_option_declarations(options)

    @classmethod
    def _matches_by_default_rules(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> bool:
        """The name rules of the default matcher."""
        base_feature_name = cls.get_column_base_feature(feature_name)

        if cls.feature_name_equal_to_class_name(base_feature_name):
            return True

        if cls.feature_name_contains_class_name_as_prefix(base_feature_name):
            return True

        if base_feature_name in cls.feature_names_supported():
            return True

        return False

    @classmethod
    def passes_option_declarations(cls, options: Options) -> bool:
        """Run the PROPERTY_MAPPING value checks and ``match_guard`` on ``options`` without the name rules.

        Lets a widening override keep them, e.g.
        ``str(feature_name).endswith("_score") and cls.passes_option_declarations(options)``.
        Options are checked as passed; values carried by the feature name are not merged in.
        """
        property_mapping = cls.PROPERTY_MAPPING
        if not property_mapping:
            return True

        # A marked abort crosses the containment; an unmarked rejection is this candidate's non-match.
        try:
            FeatureChainParser._validate_present_option_values(options, property_mapping)
        except ValueError as exc:
            if is_match_abort(exc):
                raise
            record_match_rejection(cls.__name__, str(exc), code=CoreDeclineCode.OPTION_VALUE_REJECTED)
            return False

        return FeatureChainParser._validate_match_guards(cls.__name__, options, property_mapping)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        """
        Returns a set of feature names that are explicitly supported by this feature group.

        This method provides a way to specify a set of feature names that this feature group
        is designed to handle. It can be used to add custom feature names to the feature
        group in a simple manner.

        This function is a convenience functionality. It is not necessary to implement this function.
        """
        return set()

    @classmethod
    def feature_name_equal_to_class_name(cls, feature_name: str) -> bool:
        """
        Checks if the given feature name is equal to the class name of this feature group.

        This functionality is useful in cases where the feature name directly corresponds
        to the class name, such as with scores or very specific implementations for
        embeddings.
        """
        return feature_name == cls.get_class_name()

    @classmethod
    def feature_name_contains_class_name_as_prefix(cls, feature_name: str) -> bool:
        """
        Checks if the given feature name starts with the class name of this feature group
        as a prefix.
        """
        return feature_name.startswith(cls.prefix())

    @classmethod
    def get_domain(cls) -> Domain:
        """
        Returns the domain for this feature group.
        """
        return Domain.get_default_domain()

    @classmethod
    def final_filters(cls) -> bool | None:
        """Controls whether the framework applies post-calculation row elimination.

        This method is independent of inline filter reading. ``features.filters``
        is set regardless of what this method returns, but it may be ``None`` or an
        empty set, so guard with ``if features.filters:``. A FeatureGroup may read
        filters inline (e.g. for conditional masking or predicate pushdown) and
        still request row elimination by returning ``True``.

        Returns:
            None:  Defer to the FilterEngine (default).
            False: Skip row elimination (the FeatureGroup handles filters itself).
            True:  Force row elimination after calculation.
        """
        return None

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        """
        Defines which compute frameworks this feature group supports.

        Return ``None`` (the default) to support all available frameworks.
        Return a set of specific ``ComputeFramework`` subclasses to restrict support.
        """
        return None

    @final
    @classmethod
    def compute_framework_definition(cls) -> set[type[ComputeFramework]]:
        """
        Determines the set of compute frameworks supported by this feature group based on the
        `compute_framework_rule`.
        """
        rule = cls.compute_framework_rule()

        if rule is not None and not isinstance(rule, set):
            raise ValueError(
                f"compute_framework_rule() of {cls.__name__} must return None or a set of "
                f"ComputeFramework subclasses, got {type(rule).__name__}."
            )
        implemented = cls._implemented_frameworks()
        if implemented is not None:
            return implemented if rule is None else implemented & rule
        if rule is None:
            return compute_framework_subclasses()
        return rule

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        """Per-feature, per-framework capability check evaluated at match time.

        ``part`` is the requested declared output part, None for the whole. ``feature_name`` is the base name
        when ``part`` is set, otherwise the requested name (a ``~`` name can arrive whole).
        ``subtype_support_matrix`` reflects base-name capability only.

        Returns ``True`` (the default) to allow the framework. Override to declare
        that a specific operation (encoded in ``feature_name``/``options``) is
        unsupported on ``compute_framework`` -- return ``False`` and the matcher
        removes that framework from the candidate set for this feature only.
        Unlike ``compute_framework_rule`` (a static class-level set), this hook sees
        the concrete feature, so it can reject an op on one backend while allowing
        others. If every candidate framework is rejected, the matcher surfaces a
        distinguishable error instead of a generic "no feature group" message.
        Filter matching consults the same hook and narrows the frameworks an
        attached filter feature rides.

        The default gates a declared canonical subtype by ``supported_subtypes()``;
        everything else (no subtype dimension, unresolved or undeclared subtype) stays open.
        """
        universe = cls.subtype_universe()
        if not universe:
            return True

        subtype = cls.resolve_subtype(feature_name, options)
        if subtype is None:
            return True

        canonical = cls.canonical_subtype(subtype)
        if canonical not in universe:
            return True

        return canonical in cls.supported_subtypes(compute_framework)

    @final
    @classmethod
    def get_class_name(cls) -> str:
        """
        Returns the name of the class.
        """
        return cls.__name__

    def __eq__(self, another: Any) -> bool:
        """
        Checks if this feature group is equal to another object.
        """
        if is_nominal_subclass(type(another), FeatureGroup):
            return type(self) is type(another)
        return NotImplemented

    def __hash__(self) -> int:
        """
        Returns the hash code for this feature group.
        """
        return id(type(self))

    @final
    def is_root(self, options: Options, feature_name: str | FeatureName) -> bool:
        """
        Determines whether this feature is a root feature (i.e., does not depend on any
        other features).
        """
        try:
            if not isinstance(feature_name, FeatureName):
                feature_name = FeatureName(feature_name)

            if self.input_features(options, feature_name) is None:
                # No input features declared, so this is a root feature.
                return True
        # An unimplemented input_features is the documented way to declare a root feature, but this handler
        # sits above the abort check below it, so a marked raise has to cross it first.
        except NotImplementedError as exc:
            if is_match_abort(exc):
                raise
            return True
        except Exception as exc:
            # Errors in input_features (e.g. validation failures for this feature name)
            # mean the feature group does not match, so it is not a root.
            if is_match_abort(exc):
                raise
            # Text, not exc: a retained record must not pin the traceback, its frames and the plugin class.
            logger.debug(
                "%s.input_features %s for feature '%s'; treating it as a non-root.",
                type(self).__name__,
                contained_raise_reason(exc),
                feature_name,
            )
        return False

    @classmethod
    def prefix(cls) -> str:
        """
        Returns the prefix used for feature names associated with this feature group.

        This is a convention, which means we can refer to a class via this.
        """
        return f"{cls.get_class_name()}_"


_frozen_groups.add(FeatureGroup)


def feature_group_subclasses() -> set[type[FeatureGroup]]:
    """Every live FeatureGroup subclass, without walking the class tree."""
    return _registry.members()


def feature_group_generation() -> tuple[int, int]:
    """Changes whenever a FeatureGroup subclass is loaded or collected."""
    return _registry.generation()


_generation_cache: dict[str, tuple[tuple[int, int], frozenset[str]]] = {}


def per_feature_group_generation(slot: str, walk: Callable[[], frozenset[str]]) -> frozenset[str]:
    """walk()'s result under slot (one slot per walk), rewalked only after a feature group is loaded or collected."""
    generation = feature_group_generation()  # read before the walk, so a change during it forces a rewalk
    cached = _generation_cache.get(slot)
    if cached is not None and cached[0] == generation:
        return cached[1]
    keys = walk()
    _generation_cache[slot] = (generation, keys)
    return keys


def format_feature_group_class(fg_class: type[FeatureGroup]) -> str:
    """Format a single FeatureGroup class for error messages."""
    return f"{fg_class.__name__} ({fg_class.__module__})"

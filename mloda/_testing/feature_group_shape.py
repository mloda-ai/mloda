"""Shape check for a FeatureGroup: names, foreign names, inputs, required, strict and secret-shaped options."""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, NamedTuple

from mloda._testing.framework_adapter import FrameworkAdapter, PythonDictAdapter, to_arrow_table
from mloda._testing.result import CheckResult
from mloda._testing.suite import assert_passed
from mloda._testing.typed_data import TypedTestData
from mloda._testing.value_fit import value_fits
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.components.credential_handle import CredentialHandleSpec
from mloda.core.abstract_plugins.components.credential_leaves import iter_credential_leaves
from mloda.core.abstract_plugins.components.credential_scrub import (
    _KEYWORD_PATTERN,
    _keyword_repl,
    _SECRET_KEY,
    scrub_credentials,
    strip_uri_userinfo,
)
from mloda.core.abstract_plugins.components.data_access_collection import (
    DataAccessCollection,
    credential_handle_of,
)
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys
from mloda.core.abstract_plugins.components.divergence import Divergence, DivergenceKind
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import (
    ANY_OUTPUT_PART,
    FeatureChainParser,
)
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser_mixin import FeatureChainParserMixin
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.components.match_hook import probe_match_criteria
from mloda.core.abstract_plugins.components.match_rejection import CoreDeclineCode
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.abstract_plugins.components.property_spec import (
    PropertySpec,
    group_only_keys,
    is_no_default,
    runtime_parameter_keys,
)
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass, safe_field_with_error
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.implementation import (
    Implementation,
    current_implementations,
    unallowed_variants,
    variant_block_reason,
)
from mloda.core.abstract_plugins.operation_feature_group import OperationFeatureGroup
from mloda.core.prepare.identify_feature_group import IdentifyFeatureGroupClass

__all__ = [
    "assert_feature_group_shape",
    "check_feature_group_result_types",
    "check_feature_group_secrets",
    "check_feature_group_shape",
]

_FOREIGN_NAME = "conformance_foreign_feature"
_UNKNOWN_VALUE = "conformance_unknown_value"


def _mapping(cls: type[FeatureGroup]) -> dict[str, PropertySpec]:
    return {k: v for k, v in (cls.PROPERTY_MAPPING or {}).items() if isinstance(v, PropertySpec)}


def _required_keys(cls: type[FeatureGroup]) -> list[str]:
    return FeatureChainParser._name_path_missing_required_keys(Options(), _mapping(cls))


def _first_value(cls: type[FeatureGroup], key: str, spec: PropertySpec) -> Any:
    if not is_no_default(spec.default) and spec.default is not None:
        return spec.default
    if spec.allowed_values:
        return next(iter(spec.allowed_values))
    values = sorted(cls.declared_option_values(key))
    return values[0] if values else None


def _name_bound_keys(cls: type[FeatureGroup], name: str, options: Options | None = None) -> frozenset[str] | None:
    """Keys that the name, or its declared part's base, binds on an owning mixin group; else None, also on error."""
    group = cls  # keeps the FeatureGroup type past the mixin narrowing
    if not is_nominal_subclass(cls, FeatureChainParserMixin):
        return None

    def bound() -> frozenset[str] | None:
        resolution = cls.resolve_feature_name(name)
        split = group.split_output_part(name)
        if not resolution.owned and split is not None:
            parts = group.output_parts(split[0], options or Options())
            if parts is not None and (ANY_OUTPUT_PART in parts or split[1] in parts):
                resolution = cls.resolve_feature_name(split[0])
        return frozenset(resolution.bindings) if resolution.owned else None

    return safe_field_with_error(bound, None)[0]


def _base_options(cls: type[FeatureGroup], bound_keys: Mapping[str, frozenset[str]] = {}) -> Options | None:
    """Required keys only, as the engine passes no declared default at resolution."""
    mapping = _mapping(cls)
    runtime = runtime_parameter_keys(cls)
    group: dict[str, Any] = {}
    context: dict[str, Any] = {}
    bound = frozenset[str]().union(*bound_keys.values())
    for key in _required_keys(cls):
        if key in bound:
            continue
        value = _first_value(cls, key, mapping[key])
        if value is None:
            return None
        (context if key in runtime else group)[key] = value
    return Options(group=group, context=context)


def _without_key(options: Options, key: str) -> Options:
    return Options(
        group={k: v for k, v in options.group.items() if k != key},
        context={k: v for k, v in options.context.items() if k != key},
    )


def _with_value(cls: type[FeatureGroup], options: Options, key: str, value: Any) -> Options:
    """Sets key in context if runtime, or if not in group and context-held or declared context=True; else group."""
    placed = {key: value}
    spec = _mapping(cls).get(key)
    in_context = key in runtime_parameter_keys(cls) or (
        key not in options.group and (key in options.context or (spec is not None and spec.context))
    )
    return Options(
        group={**{k: v for k, v in options.group.items() if k != key}, **({} if in_context else placed)},
        context={**{k: v for k, v in options.context.items() if k != key}, **(placed if in_context else {})},
    )


class _Probe(NamedTuple):
    matched: bool
    rejection: Any
    aborted: str | None
    written: Any = None
    part: tuple[str, str] | None = None


def _probe(cls: type[FeatureGroup], name: str, options: Options, dac: DataAccessCollection | None = None) -> _Probe:
    outcome, error = safe_field_with_error(
        lambda: probe_match_criteria(cls, name, options, dac, resolve_parts=True), None
    )
    if outcome is None:
        return _Probe(False, None, error if dac is None or error is None else dac.redact(error))
    return _Probe(outcome.matched, outcome.rejection, None, outcome.written, outcome.part)


def _engine_name(
    cls: type[FeatureGroup], name: str, options: Options, dac: DataAccessCollection | None = None
) -> tuple[str, str | None]:
    """(base, part) when the engine reads name as a declared output part, else (name, None)."""
    if cls.split_output_part(name) is None:
        return name, None
    return _probe(cls, name, options._fork(), dac).part or (name, None)


def _part_written_bases(cls: type[FeatureGroup], names: list[str], options: Options, columns: set[str]) -> set[str]:
    """The bases of part requests whose part column is in columns."""
    split = (_engine_name(cls, name, options) for name in names)
    return {base for base, part in split if part is not None and f"{base}~{part}" in columns}


def _foreign_name(cls: type[FeatureGroup]) -> str:
    name = _FOREIGN_NAME
    supported = cls.feature_names_supported()
    while name == cls.get_class_name() or name.startswith(cls.prefix()) or name in supported:
        name = "x" + name
    return name


def _check_names(
    cls: type[FeatureGroup],
    names: list[str],
    base: Options,
    requested: bool = False,
    dac: DataAccessCollection | None = None,
) -> list[str]:
    failures = []
    verb = "requested" if requested else "declared"
    for name in names:
        probe = _probe(cls, name, base, dac)
        if probe.aborted is not None:
            failures.append(f"names: matching '{name}' aborted: {probe.aborted}")
        elif not probe.matched:
            failures.append(f"names: '{name}' is {verb} but {cls.__name__} does not match it")
    return failures


def _on_config_path(cls: type[FeatureGroup], base: Options) -> bool:
    in_features = DefaultOptionKeys.in_features
    return bool(
        is_nominal_subclass(cls, FeatureChainParserMixin)
        and not cls.NAME_ONLY_MATCH
        and (in_features in base.group or in_features in base.context)
    )


def _check_foreign(
    cls: type[FeatureGroup], base: Options, dac: DataAccessCollection | None = None
) -> tuple[list[str], list[str]]:
    name = _foreign_name(cls)
    undeclared = "conformance_undeclared_key"
    while undeclared in cls.declared_option_keys():
        undeclared = "x" + undeclared
    failures = []
    notes = []
    base_label = "base options"
    foreign_base = base
    in_features = DefaultOptionKeys.in_features
    if _on_config_path(cls, base):
        foreign_base = _without_key(base, in_features)
        base_label = "base options without in_features"
        notes.append(
            f"foreign: in_features puts a mixin group on its configuration path, so '{name}' was probed without it"
        )
    for label, options in ((base_label, foreign_base), ("an undeclared option", Options(group={undeclared: "1"}))):
        matched, rejection, aborted, *_ = _probe(cls, name, options, dac)
        if aborted is not None:
            failures.append(f"foreign: matching '{name}' with {label} aborted: {aborted}")
        elif matched:
            failures.append(f"foreign: matches the undeclared name '{name}' with {label}")
        elif rejection is not None and rejection.code is None:
            failures.append(f"foreign: rejection of '{name}' with {label} carries no decline code")
    return failures, notes


def _check_inputs(
    cls: type[FeatureGroup], names: list[str], base: Options, dac: DataAccessCollection | None = None
) -> list[str]:
    failures: list[str] = []
    # A group keeping the default input_features is a root and declares no inputs.
    if cls.input_features is FeatureGroup.input_features:
        return failures
    for name in names:
        engine_name = _engine_name(cls, name, base, dac)[0]
        declared, error = safe_field_with_error(
            lambda: cls.declared_input_features(base, FeatureName(engine_name)), None
        )
        if error is not None:
            failures.append(f"inputs: '{name}' input_features raised: {error}")
            continue
        if declared is None:
            continue
        if not isinstance(declared, set) or not all(isinstance(f, Feature) for f in declared):
            failures.append(f"inputs: '{name}' declares inputs that are not a set of Feature")
            continue
        for feature in declared:
            input_name = str(feature.name)
            if not input_name:
                failures.append(f"inputs: '{name}' declares an input with an empty name")
            elif input_name in (name, engine_name):
                failures.append(f"inputs: '{name}' declares itself as an input")
    return failures


def _check_required(
    cls: type[FeatureGroup],
    names: list[str],
    base: Options,
    bound_keys: Mapping[str, frozenset[str]],
    dac: DataAccessCollection | None = None,
) -> tuple[list[str], list[str]]:
    """Dropping a required key must record a rejection naming it; an unowned config-path name may defer to resolution."""
    failures = []
    notes: list[str] = []
    config_path = _on_config_path(cls, base)
    owned = {n: _name_bound_keys(cls, n, base) is not None for n in names}
    for name, key in product(names, _required_keys(cls)):
        if key in bound_keys.get(name, frozenset()):
            continue
        reduced = _without_key(base, key)
        matched, rejection, aborted, *_ = _probe(cls, name, reduced, dac)
        if aborted is not None:
            failures.append(f"required: matching '{name}' without '{key}' aborted: {aborted}")
        elif matched:
            failures.append(f"required: matches without required option '{key}'")
        elif rejection is None:
            if (
                config_path
                and not owned[name]
                and not IdentifyFeatureGroupClass._selects_by_required_own_key(cls, reduced)
            ):
                note = (
                    f"required: without '{key}' the request no longer selects {cls.__name__} on its "
                    "configuration path, so its decline is silent (nothing to check)"
                )
                if note not in notes:
                    notes.append(note)
                continue
            reason = (
                IdentifyFeatureGroupClass.config_path_absent_required_reason(cls, name, reduced)
                if config_path and not owned[name]
                else None
            )
            if reason is None:
                failures.append(f"required: no rejection recorded without required option '{key}'")
        elif rejection.code != CoreDeclineCode.REQUIRED_OPTION_ABSENT:
            failures.append(
                f"required: rejection without '{key}' has code {rejection.code}, not required_option_absent"
            )
        elif key not in rejection.reason:
            failures.append(f"required: rejection reason does not name the absent option '{key}'")
    return failures, notes


def _check_strict(
    cls: type[FeatureGroup], names: list[str], base: Options, dac: DataAccessCollection | None = None
) -> list[str]:
    failures = []
    strict = [(k, v) for k, v in _mapping(cls).items() if v.strict_validation and v.allowed_values]
    for name, (key, _) in product(names, strict):
        matched, rejection, aborted, *_ = _probe(cls, name, _with_value(cls, base, key, _UNKNOWN_VALUE), dac)
        if aborted is not None:
            failures.append(f"strict: matching '{name}' with an unknown '{key}' value aborted: {aborted}")
        elif matched:
            failures.append(f"strict: matches an unknown value for strict option '{key}'")
        elif rejection is None or rejection.code != CoreDeclineCode.OPTION_VALUE_REJECTED:
            failures.append(f"strict: rejection of an unknown '{key}' value lacks code option_value_rejected")
    return failures


def _shown(dac: DataAccessCollection, handle: str) -> str:
    return "<unnamed>" if handle in dac.auto_handles else handle


def _held_handles(dac: DataAccessCollection, access: Any) -> list[str]:
    """The registered handles whose entry is, by identity, access, a dict value, a tuple or list item, or an attribute."""
    candidates = [access]
    if isinstance(access, dict):
        candidates.extend(access.values())
    if isinstance(access, (tuple, list)):
        candidates.extend(access)
    if hasattr(access, "__dict__"):
        candidates.extend(vars(access).values())
    handles = (credential_handle_of(dac, candidate) for candidate in candidates)
    return [handle for handle in handles if handle is not None]


def _credential_dependencies(
    cls: type[SourceFeatureGroup], name: str, base: Options, dac: DataAccessCollection, match: Any
) -> list[str]:
    """The registered handles whose removal changes or loses the match of name, or that its access holds."""
    found = []
    for handle in list(dac.credentials):
        reduced = dac.copy()
        del reduced.credentials[handle]
        probe = _probe(cls, name, base, reduced)
        if not probe.matched or probe.written is None or probe.written[1].source != match.source:
            found.append(handle)
    return list(dict.fromkeys([*found, *_held_handles(dac, match.access)]))


def _check_credentials(
    cls: type[SourceFeatureGroup], names: list[str], base: Options, dac: DataAccessCollection
) -> list[str]:
    """A source whose match reads a registered credential must return it from match_credentials."""
    failures = []
    for name in names:
        probe = _probe(cls, name, base, dac)
        if not probe.matched or probe.written is None:
            continue
        match = probe.written[1]
        dependencies = _credential_dependencies(cls, name, base, dac, match)
        if not dependencies:
            continue
        returned, error = safe_field_with_error(lambda: cls.match_credentials(match), None)
        if error is not None:
            failures.append(f"credentials: match_credentials raised for '{name}': {dac.redact(error)}")
        elif credential_handle_of(dac, returned) not in dependencies:
            shown = ", ".join(f"'{_shown(dac, h)}'" for h in dependencies)
            failures.append(
                f"credentials: '{name}' reads handle(s) {shown} at match time but match_credentials does not "
                "return that credential; override match_credentials to return it"
            )
    return failures


_ENV_VAR_TEXT = re.compile(r"\benv(?:ironment)?[ _-]?var(?:iable)?s?\b", re.IGNORECASE)


def _masked_default(default: Any) -> bool:
    for leaf in iter_credential_leaves(default):
        s = leaf.leaf
        if leaf.shaped and (s.strip() if isinstance(s, str) else isinstance(s, (bytes, bytearray)) and s):
            return True
        if not isinstance(s, str):
            continue
        bare = _KEYWORD_PATTERN.sub("", s)
        if scrub_credentials(bare).count("***") > bare.count("***") or strip_uri_userinfo(s) != s:
            return True
        for m in _KEYWORD_PATTERN.finditer(s):
            if m["value"] and m["value"] != "***" and _keyword_repl(m) != m[0]:
                return True
    return False


def _check_secrets(cls: type[FeatureGroup]) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    notes: list[str] = []
    mapping = _mapping(cls)
    silenced: dict[str, str] = {}
    not_secret = cls.NOT_SECRET_OPTIONS
    if not isinstance(not_secret, Mapping):
        failures.append("secrets: NOT_SECRET_OPTIONS must be a mapping of option key to reason")
        not_secret = {}
    for key, reason in not_secret.items():
        if key not in (cls.PROPERTY_MAPPING or {}):
            failures.append(f"secrets: NOT_SECRET_OPTIONS names undeclared option '{key}'")
        elif not isinstance(reason, str) or not reason.strip():
            failures.append(f"secrets: NOT_SECRET_OPTIONS['{key}'] gives no reason")
        else:
            silenced[key] = reason
    for key, spec in mapping.items():
        if key in silenced:
            notes.append(f"secrets: '{key}' is not checked: {silenced[key]}")
            continue
        source = is_nominal_subclass(cls, SourceFeatureGroup)
        if _SECRET_KEY.fullmatch(key) and not isinstance(spec, CredentialHandleSpec):
            if source:
                failures.append(
                    f"secrets: option '{key}' has a credential-shaped name; register a Credential in the "
                    "DataAccessCollection and bind it at match time in find_sources"
                )
            else:
                failures.append(
                    f"secrets: option '{key}' has a credential-shaped name; declare '{key}_handle' with "
                    "credential_handle_spec and read the credential with read_credential"
                )
        if not is_no_default(spec.default) and spec.default is not None and _masked_default(spec.default):
            failures.append(
                f"secrets: option '{key}' has a default the credential scrubber masks; "
                "register the secret and name its handle instead"
            )
        if key.lower().endswith("_env") and _ENV_VAR_TEXT.search(spec.explanation):
            if source:
                failures.append(
                    f"secrets: option '{key}' names an environment variable; read the environment in the caller, "
                    "register a Credential in the DataAccessCollection and bind it at match time in find_sources"
                )
            else:
                failures.append(
                    f"secrets: option '{key}' names an environment variable; read the environment in the caller, "
                    f"register a Credential and declare '{key[: -len('_env')]}_handle' with credential_handle_spec"
                )
    return failures, notes


def _check_declarations(cls: type[FeatureGroup]) -> tuple[list[str], list[str], bool]:
    """(failures, notes, rule_valid)."""
    failures: list[str] = []
    notes: list[str] = []
    overridden = inspect.getattr_static(cls, "version") is not inspect.getattr_static(FeatureGroup, "version")
    version, error = safe_field_with_error(lambda: cls.version(), None)
    if error is not None:
        if overridden:
            failures.append(f"declaration: version() raised: {error}")
        else:
            notes.append(f"declaration: inherited version() raised: {error}")
    elif overridden and (not isinstance(version, str) or not version.strip()):
        failures.append("declaration: version() must return a non-empty str")
    rule, error = safe_field_with_error(lambda: cls.compute_framework_rule(), None)
    if error is not None:
        failures.append(f"declaration: compute_framework_rule() raised: {error}")
    elif rule is not None and (
        not isinstance(rule, set)
        or not all(isinstance(f, type) and is_nominal_subclass(f, ComputeFramework) for f in rule)
    ):
        failures.append(
            "declaration: compute_framework_rule() must return None or a set of ComputeFramework subclasses, "
            f"got {type(rule).__name__}"
        )
        return failures, notes, False
    return failures, notes, error is None


def _cell_same(x: Any, y: Any) -> bool:
    if x is y:
        return True
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return bool((x == y) is True)


def _same(a: list[Any], b: list[Any]) -> bool:
    return len(a) == len(b) and all(_cell_same(x, y) for x, y in zip(a, b))


def _serving_implementation(cls: type[FeatureGroup], adapter: FrameworkAdapter) -> type[Implementation[Any]] | None:
    """The Implementation an operation group runs through on the adapter's framework; None for any other group."""
    if not is_nominal_subclass(cls, OperationFeatureGroup):
        return None
    return cls.select_implementation(adapter.compute_framework(), list(current_implementations()))


def _run(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    arrow_types: Mapping[str, Any] | None = None,
    frame: Any = None,
) -> tuple[Any, str | None]:
    """Run through the adapter's ComputeFramework like a feature group step, then validate the output."""

    def go() -> Any:
        features = FeatureSet()
        features.implementation = _serving_implementation(cls, adapter)
        requested: dict[str, Feature] = {}
        for name in names:
            engine_name, part = _engine_name(cls, name, base)
            feature = Feature(engine_name, options=base)
            feature.record_part(part)
            if engine_name in requested:
                requested[engine_name].absorb_parts(feature)
            else:
                requested[engine_name] = feature
        for feature in requested.values():
            features.add(feature)
        features.runtime_parameters = tuple(sorted(runtime_parameter_keys(cls)))
        features.materialize_option_defaults(cls)
        cfw = adapter.compute_framework()(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        cfw.run_calculation(cls, features, None, adapter.from_typed(data, arrow_types) if frame is None else frame)
        cls.validate_output_features(cfw.data, features)
        return cfw.data

    return safe_field_with_error(go, None)


def _compared(columns: list[str], names: list[str]) -> list[tuple[str, str, frozenset[str]]]:
    unique = list(dict.fromkeys(names))
    found = []
    for column in columns:
        if column in unique:
            found.append((column, column, frozenset[str]()))
            continue
        prefixed = [n for n in unique if column.startswith(f"{n}~")]
        if prefixed:
            name = max(prefixed, key=len)
            found.append((column, name, frozenset({column[len(name) + 1 :]})))
    return found


def _written(
    adapter: FrameworkAdapter, data: TypedTestData, result: Any, names: list[str]
) -> list[tuple[str, str, frozenset[str]]]:
    """The result columns mapped to a requested name; columns that came in with input_data never count."""
    return _compared([c for c in adapter.column_names(result) if c not in data.types], names)


def _concrete_parts(cls: type[FeatureGroup], name: str, base: Options) -> tuple[str, ...] | None:
    """The declared output parts when they are a concrete tuple; None when undeclared or named at run time."""
    if cls.split_output_part(name) is not None:
        return None
    parts, _ = safe_field_with_error(lambda: cls.output_parts(name, base), None)
    return None if parts is None or ANY_OUTPUT_PART in parts else tuple(parts)


def _run_time_part_bases(cls: type[FeatureGroup], names: list[str], base: Options) -> list[str]:
    """The bases of part requests whose parts are named at run time."""
    found = []
    for name in names:
        engine_name, part = _engine_name(cls, name, base)
        if part is not None and _concrete_parts(cls, engine_name, base) is None:
            found.append(engine_name)
    return found


def _declared_inputs(cls: type[FeatureGroup], names: list[str], base: Options) -> set[str]:
    if cls.input_features is FeatureGroup.input_features:
        return set()
    found: set[str] = set()
    for name in names:
        engine_name = _engine_name(cls, name, base)[0]
        declared, _ = safe_field_with_error(lambda: cls.declared_input_features(base, FeatureName(engine_name)), None)
        found |= {str(f.name) for f in declared or ()}
    return found


def _expected_types(cls: type[FeatureGroup], names: list[str], base: Options) -> dict[str, DataType]:
    types = {}

    def type_rule(name: str) -> DataType | None:
        # The engine renames a part request to its base first.
        name = _engine_name(cls, name, base)[0]
        return cls.return_data_type_rule(
            Feature(name, options=cls.options_with_defaults(base, cls.name_bindings(name)))
        )

    for name in names:
        rule, _ = safe_field_with_error(lambda: type_rule(name), None)
        if rule is not None:
            types[name] = rule
    return types


def _check_outputs(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    result: Any,
) -> list[str]:
    present = adapter.column_names(result)
    found = _written(adapter, data, result, names)
    columns = {c for c, _, _ in found}
    written = {n for _, n, _ in found}
    # A base requested next to its part counts as written by the part columns.
    written |= _part_written_bases(cls, names, base, columns)
    failures = [f"outputs: '{n}' is missing from the result" for n in names if n not in written]
    for name in names:
        if name in columns:
            continue
        for part in _concrete_parts(cls, name, base) or ():
            if f"{name}~{part}" not in columns:
                failures.append(f"outputs: declared part '{name}~{part}' is missing from the result")
    if cls.replaces_rows():
        return failures
    result_rows = adapter.row_count(result)
    if data.types and result_rows != data.row_count:
        failures.append(
            f"outputs: {result_rows} rows came back for {data.row_count} input rows; "
            "declare replaces_rows() when the group changes the row count"
        )
        return failures
    readback: Any = None
    for column, values in data.to_python_dict().items():
        if column in names or column not in present:
            continue
        if _same(adapter.column_values(result, column), values):
            continue
        # unchanged if the result matches the adapter's own readback of the input
        if readback is None:
            readback = adapter.from_typed(data)
        if not _same(adapter.column_values(result, column), adapter.column_values(readback, column)):
            failures.append(f"outputs: input column '{column}' was changed")
    return failures


@dataclass(eq=False)
class _Declared:
    owner: str
    record: Divergence
    from_implementation: bool


_Coverage = dict[str, list[_Declared]]


def _declared_records(cls: type[FeatureGroup], adapter: FrameworkAdapter) -> list[_Declared]:
    found = [_Declared(cls.__name__, r, False) for r in cls.divergence_records()]
    impl = _serving_implementation(cls, adapter)
    if impl is not None:
        found += [_Declared(impl.__name__, r, True) for r in impl.divergence_records()]
    return [d for d in found if d.record.kind in (DivergenceKind.TYPE, DivergenceKind.GAP)]


def _coverage(
    cls: type[FeatureGroup], base: Options, records: list[_Declared], written: list[tuple[str, str, frozenset[str]]]
) -> _Coverage:
    if not records:
        return {}
    subtypes: dict[str, str | None] = {}
    covering: _Coverage = {}
    for column, name, parts in written:
        split = cls.split_output_part(name) if not parts else None
        if split is not None:
            name, parts = split[0], frozenset({split[1]})
        if name not in subtypes:
            subtypes[name], _ = safe_field_with_error(lambda: Implementation.canonical_subtype(cls, name, base), None)
        covering[column] = [d for d in records if d.record.applies_to(subtypes[name], parts)]
    return covering


def _excused(text: str, covering: list[_Declared], used: set[_Declared], kind: DivergenceKind) -> str | None:
    """The type note that replaces a failure when the first covering record of kind covers its column; marks it used."""
    declared = next((d for d in covering if d.record.kind == kind), None)
    if declared is None:
        return None
    used.add(declared)
    record = declared.record
    return f"type: {text}; declared {record.kind.value} divergence on {declared.owner}: {record.describe()}"


def _check_types(
    adapter: FrameworkAdapter,
    expected: dict[str, DataType],
    result: Any,
    notes: list[str],
    covering: _Coverage,
    used: set[_Declared],
) -> list[str]:
    failures = []

    def fail(name: str, text: str, kind: DivergenceKind = DivergenceKind.TYPE) -> None:
        note = _excused(text, covering.get(name, []), used, kind)
        if note is None:
            failures.append(f"type: {text}")
        else:
            notes.append(note)

    readback = adapter._exact_instance(result) is not None
    for name, data_type in expected.items():
        if name not in adapter.column_names(result):
            continue
        exact = adapter.has_type(result, name, data_type)
        if exact is True:
            continue
        if exact is False:
            if adapter.lost_type(result, name):
                fail(name, f"'{name}' lost its type")
            else:
                fail(name, f"'{name}' is {adapter.column_type(result, name)}, expected {data_type.name}")
            continue
        if not all(value_fits(data_type, v) for v in adapter.column_values(result, name)):
            fail(name, f"'{name}' holds values that do not fit {data_type.name}")
        if readback:
            text = (
                f"'{name}' does not resolve to an exact {data_type.name} type on {type(adapter).__name__}, "
                "checked by value only"
            )
            fail(name, text, DivergenceKind.GAP)
        elif adapter.capabilities.typed_columns:
            notes.append(
                f"type: '{name}' checked by value only, {type(adapter).__name__} has no exact {data_type.name} type"
            )
    return failures


def _retyped(adapter: FrameworkAdapter, a: Any, b: Any, column: str) -> bool:
    if adapter.column_type(a, column) == adapter.column_type(b, column):
        return False
    # a nullable dtype and its numpy twin are the same exact type
    twin = adapter.exact_type(a, column)
    return twin is None or twin != adapter.exact_type(b, column)


def _reframed_arrow_types(adapter: FrameworkAdapter, data: TypedTestData, full: Any, zero: Any) -> dict[str, Any]:
    """Arrow types for the inputs the adapter frames differently by row count, as it frames them with rows."""
    found: dict[str, Any] = {}
    for column in data.types:
        if not _retyped(adapter, full, zero, column):
            continue
        exact = adapter.exact_type(full, column)
        if exact is not None and exact not in (DataType.LIST, DataType.TIMESTAMP_MICROS_TZ):
            found[column] = DataType.to_arrow_type(exact)
    return found


def _check_zero_rows(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    result: Any,
    expected: dict[str, DataType],
    notes: list[str],
    covering: _Coverage,
    used: set[_Declared],
) -> tuple[list[str], set[str]]:
    """The failures and the declared-type columns compared on zero rows without a type change."""
    empty = TypedTestData({n: (t, []) for n, t in data.types.items()})
    list_columns = [n for n, t in data.types.items() if t == DataType.LIST]
    arrow_types = None
    if list_columns and adapter.capabilities.typed_columns:
        schema = to_arrow_table(data).schema
        arrow_types = {n: schema.field(n).type for n in list_columns}
    out, error = _run(cls, adapter, empty, names, base, arrow_types)
    if error is not None:
        return [f"zero_rows: run on zero rows raised: {error}"], set()
    failures = []
    unchanged: set[str] = set()
    if adapter.row_count(out) != 0:
        failures.append(f"zero_rows: {adapter.row_count(out)} rows came back for zero input rows")
    run_time = {n for n in names if _concrete_parts(cls, n, base) is None}
    open_prefixes = tuple(f"{b}~" for b in _run_time_part_bases(cls, names, base))

    def named(frame: Any) -> list[str]:
        columns = adapter.column_names(frame)
        hidden = {c for c, n, parts in _compared(columns, names) if parts and n in run_time}
        hidden |= {c for c in columns if c.startswith(open_prefixes)}
        return sorted(c for c in columns if c not in hidden)

    columns = adapter.column_names(result)
    out_columns = adapter.column_names(out)
    if named(out) != named(result):
        differing = sorted(c for c in set(named(out)) ^ set(named(result)) if _compared([c], names))
        listed = f": {differing}" if differing else ""
        failures.append(f"zero_rows: column names differ from the run with rows{listed}")
    elif adapter.capabilities.typed_columns:
        frames: tuple[Any, Any] | None = None
        production: Any = None
        rerun: tuple[Any] | None = None

        def framed() -> tuple[Any, Any]:
            nonlocal frames
            if frames is None:
                frames = (adapter.from_typed(data), adapter.from_typed(empty, arrow_types))
            return frames

        def rerun_frame() -> Any:
            """Zero-row run fed the with-rows types of reframed inputs; None if there are none or it raised."""
            nonlocal rerun
            if rerun is None:
                extra = _reframed_arrow_types(adapter, data, *framed())
                rerun = (
                    _run(cls, adapter, empty, names, base, {**(arrow_types or {}), **extra})[0] if extra else None,
                )
            return rerun[0]

        for column in (c for c in columns if c in out_columns):
            mapped = _compared([column], names)
            data_type = expected.get(mapped[0][1]) if mapped else None
            exact = None if data_type is None else adapter.has_type(result, column, data_type)
            if exact is False:
                continue

            def differs(frame: Any) -> bool:
                if exact is True and data_type is not None:
                    if data_type in (DataType.LIST, DataType.TIMESTAMP_MICROS_TZ):
                        return bool(adapter.column_type(frame, column) != adapter.column_type(result, column))
                    return adapter.has_type(frame, column, data_type) is not True
                return _retyped(adapter, result, frame, column)

            changed = differs(out)
            if not (exact is True and data_type is not None):
                if changed and column in data.types:
                    full, zero = framed()
                    # excused only when the adapter frames it differently by row count, the result is the
                    # framework's own framing and the group kept the zero-row type
                    if adapter.column_type(full, column) != adapter.column_type(zero, column):
                        if production is None:
                            cfw = adapter.compute_framework()(
                                mode=ParallelizationMode.SYNC, children_if_root=frozenset()
                            )
                            production = cfw.transform(to_arrow_table(data), [])
                        changed = _retyped(adapter, zero, out, column) or _retyped(adapter, production, result, column)
            text = f"column '{column}' changes type on zero rows"
            note = _excused(text, covering.get(column, []), used, DivergenceKind.TYPE) if changed else None
            if note is not None:
                notes.append(note)
            elif (
                changed
                and column not in data.types
                and (frame := rerun_frame()) is not None
                and column in adapter.column_names(frame)
                and not differs(frame)
            ):
                continue
            elif changed:
                failures.append(f"zero_rows: {text}")
            elif exact is True and data_type is not None:
                unchanged.add(column)
    return failures, unchanged


def _check_error_values(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    notes: list[str],
) -> list[str]:
    """A raise on perturbed string cells must not echo a fixture cell; only raises we trigger are seen."""
    types = data.types
    columns = data.to_python_dict()
    strings = {n for n, t in types.items() if t == DataType.STRING}
    cells = {str(v) for n in strings for v in columns[n] if v is not None and len(str(v)) >= 4}
    perturbed: dict[str, tuple[DataType, list[Any]]] = {}
    inserted: set[str] = set()
    for n, t in types.items():
        values = columns[n]
        if n in strings:
            values = [None if v is None else f"perturbed_{n}_{i}" for i, v in enumerate(values)]
            inserted |= {v for v in values if v is not None}
        perturbed[n] = (t, values)
    _, error = _run(cls, adapter, TypedTestData(perturbed), names, base)
    if error is None:
        notes.append("error_values: the perturbed run did not raise, nothing to inspect")
        return []
    return [f"error_values: the error text echoes the input cell '{c}'" for c in sorted(cells | inserted) if c in error]


def _check_determinism(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    result: Any,
) -> list[str]:
    again, error = _run(cls, adapter, data, names, base)
    if error is not None:
        return [f"determinism: second run raised: {error}"]
    first = {c for c, _, _ in _written(adapter, data, result, names)}
    second = {c for c, _, _ in _written(adapter, data, again, names)}
    failures = []
    for column in sorted(first | second):
        if column not in first or column not in second:
            failures.append(f"determinism: '{column}' is written in only one of two runs")
        elif not _same(adapter.column_values(result, column), adapter.column_values(again, column)):
            failures.append(f"determinism: '{column}' differs between two runs")
    return failures


def _not_applicable_reason(cls: type[FeatureGroup]) -> str | None:
    if is_nominal_subclass(cls, SourceFeatureGroup):
        return "not applicable to source groups"
    if inspect.getattr_static(cls, "calculate_feature") is inspect.getattr_static(FeatureGroup, "calculate_feature"):
        return "not applicable, the group has no calculate_feature"
    return None


def _rule_reason(cls: type[FeatureGroup], adapter: FrameworkAdapter) -> str | None:
    framework = adapter.compute_framework()
    rule = cls.compute_framework_rule()
    if rule is not None and framework not in rule:
        return f"{framework.__name__} excluded by compute_framework_rule"
    return None


def _availability_reason(adapter: FrameworkAdapter) -> str | None:
    if not adapter.is_available():
        framework = adapter.compute_framework()
        return f"{framework.__name__} is not available"
    return None


def _no_implementation_reason(cls: type[FeatureGroup], adapter: FrameworkAdapter) -> str | None:
    if is_nominal_subclass(cls, OperationFeatureGroup) and _serving_implementation(cls, adapter) is None:
        return f"no implementation of {cls.__name__} serves {adapter.compute_framework().__name__}"
    return None


def _route_block(
    cls: type[FeatureGroup], adapter: FrameworkAdapter, name: str, options: Options
) -> tuple[str | None, str | None]:
    """(block, raised): why the planner would not route name to the adapter's framework; a raising hook is not a block."""
    framework = adapter.compute_framework()
    matched = options._fork()
    outcome, abort = safe_field_with_error(lambda: probe_match_criteria(cls, name, matched, resolve_parts=True), None)
    if outcome is None:
        return None, f"'{name}' on {cls.__name__}: matching aborted: {abort}"
    split = outcome.part
    hook_name, part = split if split is not None else (name, None)
    routed, error = safe_field_with_error(
        lambda: cls.supports_compute_framework(hook_name, matched, framework, part=part), True
    )
    if error is not None:
        return None, f"'{name}' on {cls.__name__}: supports_compute_framework or accepts raised: {error}"
    if not routed:
        return f"'{name}' is not routed to {framework.__name__} by {cls.__name__}", None
    impl = _serving_implementation(cls, adapter)
    found, error = safe_field_with_error(
        lambda: unallowed_variants(cls, impl, hook_name, matched, part), tuple[Divergence, ...]()
    )
    if error is not None:
        return None, f"'{name}' on {cls.__name__}: variant check raised: {error}"
    if found:
        return f"'{name}': {variant_block_reason(cls, {framework: found}, {framework: impl}, matched)}", None
    return None, None


def _input_problems(cls: type[FeatureGroup], names: list[str], base: Options, data: TypedTestData) -> list[str]:
    missing = sorted(_declared_inputs(cls, names, base) - set(data.types))
    if missing:
        return [f"declared input '{m}' is missing from input_data" for m in missing]
    return [f"requested name '{n}' is already in input_data" for n in names if n in data.types]


class _FirstRun(NamedTuple):
    failures: list[str]
    names: list[str]
    result: Any
    ran: bool


def _first_run(
    cls: type[FeatureGroup],
    names: list[str],
    base: Options,
    data: TypedTestData,
    adapter: FrameworkAdapter,
    notes: list[str],
    require_run: bool,
) -> _FirstRun:
    """The run preamble: applicability, routing and input checks, then one run and its output checks."""
    failures: list[str] = []
    skipped = failures if require_run else notes

    reason = _not_applicable_reason(cls) or _availability_reason(adapter)
    if reason is not None:
        notes.append(f"run: {reason}")
        return _FirstRun([], names, None, False)
    reason = _rule_reason(cls, adapter) or _no_implementation_reason(cls, adapter)
    if reason is not None:
        skipped.append(f"run: {reason}")
        return _FirstRun(failures, names, None, False)
    remaining = []
    for name in names:
        block, raised = _route_block(cls, adapter, name, base)
        if raised is not None:
            failures.append(f"run: {raised}")
        elif block is not None:
            skipped.append(f"run: {block}")
        else:
            remaining.append(name)
    if not remaining:
        return _FirstRun(failures, remaining, None, False)
    problems = _input_problems(cls, remaining, base, data)
    if problems:
        return _FirstRun(failures + [f"outputs: {p}" for p in problems], remaining, None, False)

    def build() -> tuple[Any, dict[str, list[Any]], int]:
        built = adapter.from_typed(data)
        values = _snapshot(adapter, built, data)
        return built, values, adapter.row_count(built) if values else 0

    no_frame: tuple[Any, dict[str, list[Any]], int] = (None, {}, 0)
    built, error = safe_field_with_error(build, no_frame)
    if error is not None:
        return _FirstRun([*failures, f"outputs: run raised: {error}"], remaining, None, False)
    frame, before, rows = built
    result, error = _run(cls, adapter, data, remaining, base, frame=frame)
    if error is not None:
        original = data.to_python_dict()
        in_place, _ = safe_field_with_error(
            lambda: _in_place_failures(cls, adapter, frame, rows, before, original, []), list[str]()
        )
        run_raised = [f"outputs: run raised: {error}"]
        if any("changed the frame it received from" in f for f in in_place):
            run_raised = []
        return _FirstRun([*failures, *in_place, *run_raised], remaining, None, False)

    def inspect_run() -> list[str]:
        reported = _check_outputs(cls, adapter, data, remaining, base, result)
        return [*reported, *_in_place_failures(cls, adapter, frame, rows, before, data.to_python_dict(), reported)]

    found, error = safe_field_with_error(inspect_run, list[str]())
    if error is not None:
        return _FirstRun([*failures, f"outputs: run raised: {error}"], remaining, None, False)
    return _FirstRun([*failures, *found], remaining, result, True)


def _snapshot(adapter: FrameworkAdapter, frame: Any, data: TypedTestData) -> dict[str, list[Any]]:
    return {c: adapter.column_values(frame, c) for c in data.types}


def _changed_columns(
    adapter: FrameworkAdapter, frame: Any, before: dict[str, list[Any]], original: dict[str, list[Any]]
) -> list[str]:
    """Columns of a received frame that were removed or changed; restored values count as unchanged."""
    present = adapter.column_names(frame)
    return [
        column
        for column, values in before.items()
        if column not in present
        or not (
            _same(adapter.column_values(frame, column), values)
            or _same(adapter.column_values(frame, column), original[column])
        )
    ]


def _in_place_failures(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    frame: Any,
    rows: int,
    before: dict[str, list[Any]],
    original: dict[str, list[Any]],
    reported: list[str],
) -> list[str]:
    """Outputs failures for a changed received frame, minus what _check_outputs reported; restored values pass."""
    if not before:
        return []
    replaces = cls.replaces_rows()
    now = adapter.row_count(frame)
    if now != rows:
        if replaces or not any("rows came back for" in f for f in reported):
            return [
                f"outputs: the group changed the frame it received from {rows} to {now} rows; "
                "return a new frame instead"
            ]
        return []
    failures = []
    present = adapter.column_names(frame)
    for column, values in before.items():
        if column not in present:
            failures.append(f"outputs: input column '{column}' was removed in place")
        elif not (
            _same(adapter.column_values(frame, column), values)
            or _same(adapter.column_values(frame, column), original[column])
        ):
            if replaces or f"outputs: input column '{column}' was changed" not in reported:
                failures.append(f"outputs: input column '{column}' was changed in place")
    return failures


def _overlaid(base: Options, overlay: Options) -> Options:
    keys = set(overlay.group) | set(overlay.context)
    return Options(
        group={**{k: v for k, v in base.group.items() if k not in keys}, **overlay.group},
        context={**{k: v for k, v in base.context.items() if k not in keys}, **overlay.context},
    )


def _twin_options(
    cls: type[FeatureGroup],
    base: Options,
    names: list[str],
    bound_keys: Mapping[str, frozenset[str]],
    twin_options: Options | None,
    adapter: FrameworkAdapter,
    data: TypedTestData,
    dac: DataAccessCollection | None,
) -> tuple[Options | None, str | None]:
    """The second option set and its source ("caller" or "auto"); None when no candidate qualifies."""
    if twin_options is not None:
        return _overlaid(base, twin_options), "caller"
    bound = frozenset[str]().union(*bound_keys.values())
    for key, spec in _mapping(cls).items():
        if not spec.allowed_values or key == DefaultOptionKeys.in_features.value or key in bound:
            continue
        current = base.get(key)
        if current is None and not is_no_default(spec.default):
            current = spec.default
        for value in sorted(spec.allowed_values, key=repr):
            if isinstance(current, (list, tuple, frozenset)):
                value = type(current)((value,))
            if value == current:
                continue
            candidate = _with_value(cls, base, key, value)
            if (
                all(_probe(cls, n, candidate, dac).matched for n in names)
                and all(_route_block(cls, adapter, n, candidate) == (None, None) for n in names)
                and not _input_problems(cls, names, candidate, data)
            ):
                return candidate, "auto"
    return None, None


def _check_twins(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    result: Any,
    notes: list[str],
    bound_keys: Mapping[str, frozenset[str]],
    twin_options: Options | None,
    dac: DataAccessCollection | None,
    *,
    first_run_failed: bool,
    determinism_failed: bool,
) -> list[str]:
    """Run the group under two option sets on seeds of one frame; each must equal its own run alone."""
    if first_run_failed:
        notes.append("twins: not checked: the first run failed")
        return []
    if determinism_failed:
        notes.append("twins: not checked: the determinism check failed")
        return []

    def shown(error: str) -> str:
        return error if dac is None else dac.redact(error)

    if twin_options is not None:
        unmatched = [n for n in names if not _probe(cls, n, _overlaid(base, twin_options), dac).matched]
        if unmatched:
            return [f"twins: twin_options do not match '{n}'" for n in unmatched[:1]]
    framework = adapter.compute_framework()
    frame, error = safe_field_with_error(lambda: adapter.from_typed(data), None)
    if error is not None:
        return [f"twins: building the input frame raised: {shown(error)}"]
    seeds = [framework.seed_frame(frame), framework.seed_frame(frame)]
    if seeds[0] is None or seeds[1] is None:
        notes.append(f"twins: not checked: {framework.__name__} has no seed_frame")
        return []
    twin, source = _twin_options(cls, base, names, bound_keys, twin_options, adapter, data, dac)
    if twin is None:
        notes.append("twins: not checked: no second option set; pass twin_options")
        return []
    twin_alone, error = _run(cls, adapter, data, names, twin)
    if error is not None:
        if source == "caller":
            return [f"twins: the run alone under twin_options raised: {shown(error)}"]
        notes.append("twins: not checked: the run alone under the twin options raised")
        return []
    original = data.to_python_dict()

    def paired_run(label: str, options: Options, seed: Any) -> tuple[Any, list[str], str | None]:
        before, error = safe_field_with_error(lambda: _snapshot(adapter, seed, data), dict[str, list[Any]]())
        if error is not None:
            return None, [], f"twins: reading the input frame under the {label} options raised: {shown(error)}"
        out, error = _run(cls, adapter, data, names, options, frame=seed)
        if error is not None:
            return None, [], f"twins: the run under the {label} options raised: {shown(error)}"
        changed, error = safe_field_with_error(lambda: _changed_columns(adapter, seed, before, original), list[str]())
        if error is not None:
            return None, [], f"twins: reading the input frame under the {label} options raised: {shown(error)}"
        return out, [f"twins: input column '{c}' was changed in place under the {label} options" for c in changed], None

    paired = []
    failures: list[str] = []
    for label, options, seed in (("base", base, seeds[0]), ("twin", twin, seeds[1])):
        out, moved, problem = paired_run(label, options, seed)
        if problem is not None:
            return [problem]
        paired.append(out)
        failures += moved
    for label, together, alone in (("base", paired[0], result), ("twin", paired[1], twin_alone)):
        first = {c for c, _, _ in _written(adapter, data, together, names)}
        second = {c for c, _, _ in _written(adapter, data, alone, names)}
        for column in sorted(first | second):
            if column not in first or column not in second:
                failures.append(f"twins: '{column}' under the {label} options differs from its run alone")
            elif not _same(adapter.column_values(together, column), adapter.column_values(alone, column)):
                failures.append(f"twins: '{column}' under the {label} options differs from its run alone")
    return failures


class _TypeSetup(NamedTuple):
    expected: dict[str, DataType]
    typed: dict[str, DataType]
    records: list[_Declared]
    covering: _Coverage


def _type_setup(
    cls: type[FeatureGroup],
    adapter: FrameworkAdapter,
    data: TypedTestData,
    names: list[str],
    base: Options,
    result: Any,
) -> _TypeSetup:
    expected = _expected_types(cls, names, base)
    # A feature's declared type applies to each of its part columns.
    written = _written(adapter, data, result, names)
    typed = {column: expected[name] for column, name, _ in written if name in expected}
    records = _declared_records(cls, adapter)
    return _TypeSetup(expected, typed, records, _coverage(cls, base, records, written))


def _run_checks(
    cls: type[FeatureGroup],
    names: list[str],
    base: Options,
    data: TypedTestData,
    adapter: FrameworkAdapter,
    notes: list[str],
    require_run: bool,
    bound_keys: Mapping[str, frozenset[str]] | None = None,
    twin_options: Options | None = None,
    dac: DataAccessCollection | None = None,
) -> list[str]:
    first = _first_run(cls, names, base, data, adapter, notes, require_run)
    failures = first.failures
    first_run_failed = bool(failures)
    if not first.ran:
        return failures
    names, result = first.names, first.result
    expected, typed, records, covering = _type_setup(cls, adapter, data, names, base, result)
    used: set[_Declared] = set()
    failures += _check_types(adapter, typed, result, notes, covering, used)
    unchanged: set[str] = set()
    if data.types:
        zero_failures, unchanged = _check_zero_rows(
            cls, adapter, data, names, base, result, expected, notes, covering, used
        )
        failures += zero_failures
        failures += _check_error_values(cls, adapter, data, names, base, notes)
    else:
        notes.append("run: zero_rows and error_values were not run (input_data has no columns)")
    determinism = _check_determinism(cls, adapter, data, names, base, result)
    failures += determinism
    failures += _check_twins(
        cls,
        adapter,
        data,
        names,
        base,
        result,
        notes,
        {} if bound_keys is None else bound_keys,
        twin_options,
        dac,
        first_run_failed=first_run_failed,
        determinism_failed=bool(determinism),
    )
    if adapter.capabilities.typed_columns:
        stale = [d for d in records if d.record.kind == DivergenceKind.TYPE and d not in used]
        for declared in stale:
            columns = [c for c in typed if declared in covering[c]]
            if columns and all(adapter.has_type(result, c, typed[c]) is True and c in unchanged for c in columns):
                message = _stale_report(declared, columns, adapter)
                (failures if declared.from_implementation else notes).append(message)
    return failures


def _stale_report(declared: _Declared, columns: list[str], adapter: FrameworkAdapter) -> str:
    framework = adapter.compute_framework().__name__
    reason = declared.record.describe()
    if declared.from_implementation:
        named = ", ".join(f"'{c}'" for c in sorted(columns))
        return (
            f"type: stale declaration: {declared.owner} declares a type divergence ('{reason}') for {named}, "
            f"but it matches the declared type on {framework}"
        )
    return f"type: {declared.owner} declares a type divergence ('{reason}') that this run on {framework} does not need"


def _misplaced_key_problem(cls: type[FeatureGroup], label: str, options: Options | None) -> str | None:
    """Engine intake refuses a runtime key in group and a group-only key in context; names the first, else None."""
    if options is None:
        return None
    key = next((k for k in sorted(runtime_parameter_keys(cls)) if k in options.group), None)
    if key is not None:
        return (
            f"'{key}' is a runtime parameter of {cls.__name__} and must be a context option in {label}, "
            "not a group option"
        )
    key = next((k for k in sorted(group_only_keys(cls)) if k in options.context), None)
    if key is not None:
        return f"'{key}' is group-only for {cls.__name__} and must be a group option in {label}, not a context option"
    return None


class _Resolved(NamedTuple):
    problem: str | None
    requested: list[str] | None
    bound_keys: dict[str, frozenset[str]]
    base: Options | None


def _resolve(
    cls: type[FeatureGroup],
    base_options: Options | None,
    requests: Sequence[str] | None,
    twin_options: Options | None = None,
) -> _Resolved:
    """The requested names, their bound option keys and the base options; problem names why none can be built."""
    if isinstance(requests, str):
        return _Resolved("names: requests must be a sequence of names, not a string", None, {}, None)
    requested = None if requests is None else list(requests)
    if requested is not None and not requested:
        return _Resolved("names: no requests to check", requested, {}, None)
    misplaced = _misplaced_key_problem(cls, "base_options", base_options) or _misplaced_key_problem(
        cls, "twin_options", twin_options
    )
    if misplaced is not None:
        return _Resolved(f"options: {misplaced}", requested, {}, None)
    named = ((n, _name_bound_keys(cls, n, base_options)) for n in requested or ())
    bound_keys = {k: v for k, v in named if v is not None}
    if len(set(bound_keys.values())) > 1:
        problem = "names: the requested names bind different option keys; check them in separate calls"
        return _Resolved(problem, requested, bound_keys, None)
    base = base_options if base_options is not None else _base_options(cls, bound_keys)
    if base is None:
        problem = "names: cannot build a matching request; declare allowed_values or default, or pass base_options"
        return _Resolved(problem, requested, bound_keys, None)
    return _Resolved(None, requested, bound_keys, base)


def _run_names(cls: type[FeatureGroup], requested: list[str] | None) -> list[str]:
    return requested if requested is not None else sorted(cls.feature_names_supported()) or [cls.get_class_name()]


def check_feature_group_result_types(
    cls: type[FeatureGroup],
    base_options: Options | None = None,
    *,
    input_data: TypedTestData,
    adapter: FrameworkAdapter | None = None,
    require_run: bool = False,
    requests: Sequence[str] | None = None,
) -> CheckResult:
    """Run once and check only the run, outputs and result types; no stale-record check."""
    check = "feature_group_result_types"
    if not isinstance(cls, type) or not is_nominal_subclass(cls, FeatureGroup):
        name = getattr(cls, "__name__", repr(cls))
        return CheckResult(
            check=check, subject=name, failures=(f"declaration: {name} is not a FeatureGroup subclass",), notes=()
        )
    declaration_failures, declaration_notes, rule_valid = _check_declarations(cls)
    resolved = _resolve(cls, base_options, requests)
    base = resolved.base
    if resolved.problem is not None or base is None:
        return CheckResult(
            check=check,
            subject=cls.__name__,
            failures=(str(resolved.problem), *declaration_failures),
            notes=tuple(declaration_notes),
        )
    failures = list(declaration_failures)
    notes = list(declaration_notes)
    if not rule_valid:
        notes.append("run: not run (compute_framework_rule is malformed)")
        return CheckResult(check=check, subject=cls.__name__, failures=tuple(failures), notes=tuple(notes))
    run_adapter = adapter or PythonDictAdapter()
    first = _first_run(cls, _run_names(cls, resolved.requested), base, input_data, run_adapter, notes, require_run)
    failures += first.failures
    if first.ran:
        _, typed, _, covering = _type_setup(cls, run_adapter, input_data, first.names, base, first.result)
        failures += _check_types(run_adapter, typed, first.result, notes, covering, set())
    return CheckResult(check=check, subject=cls.__name__, failures=tuple(failures), notes=tuple(notes))


def check_feature_group_secrets(cls: type[FeatureGroup]) -> CheckResult:
    """Check only the secret-shaped option declarations of a FeatureGroup."""
    failures, notes = _check_secrets(cls)
    return CheckResult(
        check="feature_group_secrets", subject=cls.__name__, failures=tuple(failures), notes=tuple(notes)
    )


def check_feature_group_shape(
    cls: type[FeatureGroup],
    base_options: Options | None = None,
    *,
    input_data: TypedTestData | None = None,
    adapter: FrameworkAdapter | None = None,
    require_run: bool = False,
    requests: Sequence[str] | None = None,
    data_access_collection: DataAccessCollection | None = None,
    twin_options: Options | None = None,
) -> CheckResult:
    """Check a FeatureGroup's match contract and, given input_data, its run.

    Declarations are checked too: a non-empty str version() and a set-or-None compute_framework_rule().

    Without base_options only required keys are set: as in the engine, matching, routing, output_parts and
    input_features see no declared default, while the run and the type rule do.
    A raising matcher is a non-match; an escalated match abort is a failure with its text.
    With require_run, a rule exclusion, a missing serving Implementation or a route block is a failure instead of a note.
    Secret checks cover declarations, not call sites: a secret under an undeclared benign key goes unseen;
    silence a false positive per option in NOT_SECRET_OPTIONS with a reason.
    A TYPE record covering an exact mismatch, a lost type, a value misfit or a zero-row type change turns it into a
    note. An unresolved type on a framework with exact readback fails unless a GAP record covers it. A TYPE record
    on the serving Implementation whose columns all match exactly on a typed framework fails as stale (scope a
    data-dependent one with subtypes or outputs); a group-level one is only a note, since it applies on every framework.
    On a mixin group's configuration path (in_features in base_options, NAME_ONLY_MATCH off) the foreign name
    is probed without in_features, and a silent decline on a dropped required key passes when resolution names the key
    or the request no longer selects the group (noted).
    data_access_collection= is matched against by every match probe and checks a source's match_credentials.
    requests= probes those names instead of the class and declared names; a base_options value contradicting them
    is a failure with the abort text.
    A group must not change the frame it receives; under a second option set (twin_options=, else one from a key's
    allowed_values, else a note) on seeds of one frame, each run must equal its run alone.
    """
    if not isinstance(cls, type) or not is_nominal_subclass(cls, FeatureGroup):
        name = getattr(cls, "__name__", repr(cls))
        return CheckResult(
            check="feature_group_shape",
            subject=name,
            failures=(f"declaration: {name} is not a FeatureGroup subclass",),
            notes=(),
        )
    declaration_failures, declaration_notes, rule_valid = _check_declarations(cls)
    secret_failures, secret_notes = _check_secrets(cls)
    secret_failures = [*declaration_failures, *secret_failures]
    secret_notes = [*declaration_notes, *secret_notes]
    resolved = _resolve(cls, base_options, requests, twin_options)
    base = resolved.base
    if resolved.problem is not None or base is None:
        string = isinstance(requests, str)
        return CheckResult(
            check="feature_group_shape",
            subject=cls.__name__,
            failures=(str(resolved.problem), *(declaration_failures if string else secret_failures)),
            notes=tuple(declaration_notes if string else secret_notes),
        )
    requested, bound_keys = resolved.requested, resolved.bound_keys
    declared = sorted(cls.feature_names_supported())
    names = requested if requested is not None else [cls.get_class_name(), *declared]
    dac = data_access_collection
    failures = _check_names(cls, names, base, requested is not None, dac)
    foreign_failures, foreign_notes = _check_foreign(cls, base, dac)
    failures += foreign_failures
    failures += _check_inputs(cls, names, base, dac)
    required_failures, required_notes = _check_required(cls, names, base, bound_keys, dac)
    failures += required_failures
    failures += _check_strict(cls, names, base, dac)
    failures += secret_failures
    notes: list[str] = [*secret_notes, *foreign_notes, *required_notes]
    if is_nominal_subclass(cls, SourceFeatureGroup):
        if dac is None:
            notes.append("credentials: match-time credential binding not checked (no data_access_collection)")
        else:
            failures += _check_credentials(cls, names, base, dac)
    if input_data is None:
        notes.append("run: not run (no input_data); pass input_data to check outputs, types and determinism")
    elif not rule_valid:
        notes.append("run: not run (compute_framework_rule is malformed)")
    else:
        run_names = _run_names(cls, requested)
        failures += _run_checks(
            cls,
            run_names,
            base,
            input_data,
            adapter or PythonDictAdapter(),
            notes,
            require_run,
            bound_keys,
            twin_options,
            dac,
        )
    return CheckResult(check="feature_group_shape", subject=cls.__name__, failures=tuple(failures), notes=tuple(notes))


def assert_feature_group_shape(
    cls: type[FeatureGroup],
    base_options: Options | None = None,
    *,
    input_data: TypedTestData | None = None,
    adapter: FrameworkAdapter | None = None,
    require_run: bool = True,
    requests: Sequence[str] | None = None,
    data_access_collection: DataAccessCollection | None = None,
    twin_options: Options | None = None,
) -> None:
    """Fail the running pytest test if the shape check reports failures; require_run defaults to True here."""
    assert_passed(
        check_feature_group_shape(
            cls,
            base_options,
            input_data=input_data,
            adapter=adapter,
            require_run=require_run,
            requests=requests,
            data_access_collection=data_access_collection,
            twin_options=twin_options,
        )
    )

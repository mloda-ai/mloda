import hashlib
import heapq
import hmac
import itertools
import math
import pickle  # nosec B403
import secrets
import sys
import types
from collections.abc import Collection, Iterable, Mapping
from datetime import date, time, timedelta
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from pathlib import PurePath
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import Any, Literal, TYPE_CHECKING
from uuid import UUID
from weakref import WeakKeyDictionary

from mloda.core.abstract_plugins.components.base_feature_group_version import BaseFeatureGroupVersion
from mloda.core.abstract_plugins.components.credential_scrub import (
    _SECRET_KEY,
    _mask_secret_keys,
    current_identity_secrets,
    mask_literals,
    redact_option_value,
)
from mloda.core.abstract_plugins.components.credential import Credential, RegisteredCredential
from mloda.core.abstract_plugins.components.credential_access import ResolvedCredential
from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.divergence import Divergence
from mloda.core.abstract_plugins.components.credential_handle import credential_handle_keys
from mloda.core.abstract_plugins.components.error_utils import internal_invariant_error
from mloda.core.abstract_plugins.components.handle_option_names import CONNECTION_HANDLE_OPTION
from mloda.core.abstract_plugins.components.hashable_dict import _CYCLE, _node_target
from mloda.core.abstract_plugins.components.input_data.input_data_load import (
    _is_fallback_identity,
)
from mloda.core.abstract_plugins.components.input_data.source_feature_group import (
    SourceFeatureGroup,
    concrete_source_group_names,
    implementation_path,
)
from mloda.core.abstract_plugins.components.input_data.claim_route import SourceMatch
from mloda.core.abstract_plugins.components.input_data.api_data_scope import ApiDataRef
from mloda.core.abstract_plugins.components.property_spec import declared_split_keys
from mloda.core.abstract_plugins.components.options import Options, _safe_deepcopy
from mloda.core.abstract_plugins.components.utils import as_str, is_nominal_subclass, safe_field, unhashable_part
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.prepare.choose_compute_frameworks import _refine
from mloda.core.prepare.stable_text import stable_text
from mloda.core.prepare.resolution_failure_renderer import _candidate_sort_key
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.compute_framework import ComputeFramework
    from mloda.core.abstract_plugins.feature_group import FeatureGroup
    from mloda.core.abstract_plugins.implementation import Implementation
    from mloda.core.prepare.resolved_join import ResolvedJoin, ResolvedJoinPlan


def _nan_null_loss(source: "type[ComputeFramework] | None", target: "type[ComputeFramework] | None") -> bool:
    """True when the target folds NaN into null and the source does not."""
    return source is not None and target is not None and not bool(source.nan_is_null()) and bool(target.nan_is_null())


@dataclass(frozen=True)
class PlanStep:
    """One step of a resolved execution plan.

    ``step_kind`` is "compute", "join" or "transform".

    compute: ``feature_names`` are the names computed by ``feature_group`` on ``compute_framework``.
    The names include engine-injected features (link index features, global-filter features):
    ``requested_feature_names`` holds the user-requested names, ``injected_feature_names`` the
    engine-injected/dependency remainder; both are empty for join and transform steps.
    The split is name-based, so a name that is both user-requested and engine-injected within
    one step counts as requested only.
    ``input_feature_names`` holds the sorted, deduplicated names the feature group declares as
    input; it is empty for a root step and for join and transform steps. It is the prepare-time twin
    of the run-time ``HookContext.input_features``, which ``ComputeFramework._build_hook_context``
    fills from the same FeatureSet attribute.
    ``source_*`` and ``join_type`` are None.

    transform: ``feature_group``/``compute_framework`` are the destination, ``source_*`` the origin
    (unrelated to ``SourceFeatureGroup``).

    join: ``feature_group``/``source_feature_group`` are the link's declared left/right sides, and
    ``join_type`` its join type. ``compute_framework`` is the merge destination and
    ``source_compute_framework`` the framework merged in. ``join_destination_side`` is the declared
    side holding the destination, resolved from the declared sides' framework candidates;
    APPEND/UNION report "left", and a right join reports "right" in the common case. When
    declared-side membership doesn't decide, a RIGHT join resolves "right"; other join types break
    a differing destination/source framework tie by identity against the trekker key, and fall back
    to the link's trekker-key flip flag when frameworks match.
    ``join_inverted`` is a derived property (``join_destination_side == "right"``, or None without
    a side). ``join_token`` is the join
    step's completion token, minted fresh per planning run and therefore excluded from equality.
    All three are None without a resolved join plan. ``declared_left_frameworks``/
    ``declared_right_frameworks`` are the classes each declared side's parent features declared as
    candidates, sorted by class name; ``()`` when no resolved join plan is given, or when the plan
    recorded no candidates for that side. APPEND/UNION sides carry only the index-bearing parent.

    ``feature_set_options`` is a compute step's group-only, deep-copied snapshot of ``FeatureSet.options``
    (a mapping under a source group's name, a pointer, is redacted to its keys; other mappings have
    credential-shaped keys masked),
    and ``step_uuid`` its ``FeatureGroupStep.uuid`` (equal to ``HookContext.step_uuid`` on that step's hooks), the
    key ``RunResult.frames()`` pairs frames by; both are None for join/transform steps and, like ``join_token``,
    excluded from equality.
    ``input_feature_edges`` maps each output feature name to its declared inputs (injected features absent);
    it participates in equality but is excluded from hashing.

    ``specialized_from`` lists, for a compute step, the parent classes its feature group replaced for at least one
    feature in the step (subclass preference), sorted by class name; empty otherwise.

    ``compute_framework_reason`` is why the central choice put a compute step on its framework: the distinct
    reasons of its features, sorted and joined with "; ", or None (join/transform steps, or no recorded reason).

    ``result_framework`` is the framework whose data type a step's requested features come back in: the
    ``output_framework`` option if set, else the step framework's ``result_framework()``; None otherwise.

    ``data_access_identity`` and ``data_access_identity_is_fallback`` mirror the ``HookContext`` fields for the
    ``FeatureSet.input_data_match`` pair; they are credential-free, computed at plan build and excluded from equality.

    ``join_keys`` is a join step's ``left=right`` index column pairs, as ``HookContext.join_keys``; None for
    APPEND/UNION and non-join steps.

    ``leaves_connection``: the handle whose connection a compute step's root read, requested result conversion or a
    transform leaves (carried through same-handle steps), "<unnamed>" for an auto handle, else None.

    ``credential_handles``: the sorted handles a compute step declares plus the one its source binds, else ();
    excluded from equality.

    ``runtime_parameters``: the sorted runtime parameter keys a compute step declares, else (); excluded from equality.

    ``divergences``: the stamped, scrubbed records of the group, its implementation and its compute framework that
    apply, else ().
    ``contract_version``: the step's feature group CONTRACT_VERSION, else None.
    ``allowed_variants``: the sorted rule variants the step's features allow, else ().
    ``api_data_set``: the api_data set a compute step reads, else None; excluded from equality.
    ``artifact_inputs``: the sorted feature names of a compute step whose group declares ``artifact()``, else ();
    excluded from equality.
    ``twin_key``: a compute step's 12-hex pseudonym of what tells twins of one feature name apart (names, scrubbed group
    options and split-context values, input data match), else None; a pseudonym (a low-entropy value can be found
    by trying values), not an address; excluded from equality.

    ``bound_credential_handle``: the handle a compute step's source binds ("<unnamed>", "<pointer>" for placeholders),
    else None; excluded from equality.

    ``implementation``: the Implementation class serving a compute step, else None.
    ``implementation_path``: its ``module:qualname``, "neutral" for a source group step without one, else None.
    ``implementation_specialized_from``: the winner's concrete Implementation ancestors that serve the step's pair, sorted by path.
    ``implementation_hash`` is the first-party code closure hash, never dependency versions ("unavailable" when
    hashing fails). ``feature_group_hash``: the group's code hash, set when an inherited implementation serves a
    subclass group or a source group loads neutrally. ``implementation_version``, ``implementation_hash``,
    ``feature_group_version``, ``feature_group_hash``: excluded from equality.

    ``potential_nan_null_loss`` is a derived property: True when data that can hold NaN and null moves onto a
    framework that folds them (a transform or a requested result conversion); never for join steps or source loads.
    """

    step_kind: Literal["compute", "join", "transform"]
    feature_names: tuple[str, ...]
    feature_group: type["FeatureGroup"] | None
    compute_framework: type["ComputeFramework"] | None
    source_feature_group: type["FeatureGroup"] | None
    source_compute_framework: type["ComputeFramework"] | None
    join_type: str | None = None
    requested_feature_names: tuple[str, ...] = ()
    injected_feature_names: tuple[str, ...] = ()
    input_feature_names: tuple[str, ...] = ()
    join_destination_side: Literal["left", "right"] | None = None
    join_token: UUID | None = field(default=None, compare=False)
    declared_left_frameworks: tuple[type["ComputeFramework"], ...] = ()
    declared_right_frameworks: tuple[type["ComputeFramework"], ...] = ()
    feature_set_options: Options | None = field(default=None, compare=False)
    step_uuid: UUID | None = field(default=None, compare=False)
    input_feature_edges: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)
    specialized_from: tuple[type["FeatureGroup"], ...] = ()
    compute_framework_reason: str | None = None
    result_framework: type["ComputeFramework"] | None = None
    join_keys: tuple[str, ...] | None = None
    implementation: type["Implementation[Any]"] | None = None
    implementation_version: str | None = field(default=None, compare=False)
    implementation_hash: str | None = field(default=None, compare=False)
    implementation_specialized_from: tuple[type["Implementation[Any]"], ...] = ()
    feature_group_version: str | None = field(default=None, compare=False)
    feature_group_hash: str | None = field(default=None, compare=False)
    leaves_connection: str | None = None
    credential_handles: tuple[str, ...] = field(default=(), compare=False)
    runtime_parameters: tuple[str, ...] = field(default=(), compare=False)
    divergences: tuple[Divergence, ...] = ()
    contract_version: int | None = None
    bound_credential_handle: str | None = field(default=None, compare=False)
    allowed_variants: tuple[str, ...] = ()
    api_data_set: str | None = field(default=None, compare=False)
    artifact_inputs: tuple[str, ...] = field(default=(), compare=False)
    twin_key: str | None = field(default=None, compare=False)
    _data_access_identity: str | None = field(default=None, compare=False)
    _data_access_identity_is_fallback: bool | None = field(default=None, compare=False)
    _neutral: bool = field(default=False, compare=False)
    _hash_options: Options | None = field(default=None, compare=False)
    _match_digests: Mapping[Any, str] = field(default_factory=dict, compare=False, hash=False, repr=False)
    _match_key_id: str = field(default="", compare=False, hash=False, repr=False)
    _context_digest: str | None = field(default=None, compare=False, hash=False, repr=False)
    _split_context: Mapping[str, str | None] = field(default_factory=dict, compare=False, hash=False, repr=False)

    @property
    def content_options(self) -> Options | None:
        """The options for hashing and ordering: an auto connection handle renders as "<unnamed>"."""
        return self._hash_options if self._hash_options is not None else self.feature_set_options

    @property
    def implementation_path(self) -> str | None:
        if self.implementation is not None:
            return _class_path(self.implementation)
        return "neutral" if self._neutral else None

    @property
    def result_framework_name(self) -> str | None:
        return None if self.result_framework is None else self.result_framework.get_class_name()

    @property
    def feature_group_name(self) -> str | None:
        return None if self.feature_group is None else self.feature_group.get_class_name()

    @property
    def compute_framework_name(self) -> str | None:
        return None if self.compute_framework is None else self.compute_framework.get_class_name()

    @property
    def source_feature_group_name(self) -> str | None:
        return None if self.source_feature_group is None else self.source_feature_group.get_class_name()

    @property
    def source_compute_framework_name(self) -> str | None:
        return None if self.source_compute_framework is None else self.source_compute_framework.get_class_name()

    @property
    def join_inverted(self) -> bool | None:
        return None if self.join_destination_side is None else self.join_destination_side == "right"

    @property
    def potential_nan_null_loss(self) -> bool:
        if self.step_kind == "transform":
            return _nan_null_loss(self.source_compute_framework, self.compute_framework)
        if self.step_kind == "compute":
            return _nan_null_loss(self.compute_framework, self.result_framework)
        return False

    @property
    def declared_left_framework_names(self) -> tuple[str, ...]:
        return tuple(framework.get_class_name() for framework in self.declared_left_frameworks)

    @property
    def declared_right_framework_names(self) -> tuple[str, ...]:
        return tuple(framework.get_class_name() for framework in self.declared_right_frameworks)

    @property
    def data_access_identity(self) -> str | None:
        return self._data_access_identity

    @property
    def data_access_identity_is_fallback(self) -> bool | None:
        return self._data_access_identity_is_fallback


_MASKED_KINDS = (list, tuple, set, frozenset, Feature, Options)


def _snapshot_option(
    key: Any, value: Any, source_group_names: Iterable[str], handle_keys: Collection[str] = frozenset()
) -> Any:
    if key in handle_keys and isinstance(value, str):
        return value
    if isinstance(key, str) and _SECRET_KEY.fullmatch(key):
        return "***"
    if not isinstance(value, Mapping):
        copied = _safe_deepcopy(value, {})
        return _mask_secret_keys(copied) if isinstance(copied, _MASKED_KINDS) else copied
    if key in source_group_names:
        return redact_option_value(value)
    return _mask_secret_keys(_safe_deepcopy(value, {}))


def snapshot_group(group: Mapping[Any, Any], handle_keys: Collection[str] = frozenset()) -> dict[Any, Any]:
    """Snapshot a group mapping with the plan-step redaction rule; a str under a handle key stays as given."""
    names = concrete_source_group_names()
    return {key: _snapshot_option(key, value, names, handle_keys) for key, value in group.items()}


_PROCESS_KEY = secrets.token_bytes(32)


def _key_id() -> str:
    """Short fingerprint of the live process key, to tell this process's digests from another's."""
    return hmac.new(_PROCESS_KEY, b"id", hashlib.sha256).hexdigest()[:16]


def _canonical(value: Any, ancestors: frozenset[int] = frozenset()) -> Any:
    """Plain-data form: Mappings as dicts, cycles cut."""
    if isinstance(value, Credential):
        value = value.data
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in ancestors:
            return "<cycle>"
        inner = ancestors | {id(value)}
        if isinstance(value, Mapping):
            return {key: _canonical(item, inner) for key, item in value.items()}
        if isinstance(value, list):
            return [_canonical(item, inner) for item in value]
        return tuple(_canonical(item, inner) for item in value) if type(value) is tuple else value
    return value


def match_digests(group: Mapping[Any, Any]) -> dict[Any, str]:
    """Per-process keyed digests of the group values whose snapshot hides part of the raw value."""
    names = concrete_source_group_names()
    return {
        key: hmac.new(_PROCESS_KEY, stable_text(_canonical(value)).encode(), hashlib.sha256).hexdigest()
        for key, value in group.items()
        if (isinstance(key, str) and _SECRET_KEY.fullmatch(key))
        or key in names
        or isinstance(value, (Mapping, *_MASKED_KINDS))
    }


# Above this many digits plus exponent, a Decimal would build a huge int as a Fraction.
_MAX_DECIMAL_SIZE = 400

# Not id(): ids are reused after garbage collection.
_IDENTITY_TOKENS: WeakKeyDictionary[Any, int] = WeakKeyDictionary()
_TOKEN_COUNTER = itertools.count()


def _leaf_form(value: Any) -> Any:
    """One form for hashable leaves that compare equal."""
    # Hex keeps the address regex of stable_text off user text.
    if isinstance(value, str):
        return (str, str.encode(value, "utf-8", "surrogatepass").hex())
    if isinstance(value, bytes):
        return (bytes, value.hex())
    if isinstance(value, (types.FunctionType, type)):
        return (type(value), repr(value), _IDENTITY_TOKENS.setdefault(value, next(_TOKEN_COUNTER)))
    # Never import numpy here. Not recursive: a long double's item() is itself.
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.generic) and value.dtype.kind in "biufc":
        value = value.item()
    if isinstance(value, complex):
        if value.imag != 0:
            return complex(value.real + 0.0, value.imag)
        value = value.real
    if not isinstance(value, (int, float, Fraction, Decimal)):
        return value
    if value == 0:
        return Fraction(0)
    if isinstance(value, Decimal) and value.is_finite():
        _, digits, exponent = value.as_tuple()
        if len(digits) + abs(int(exponent)) > _MAX_DECIMAL_SIZE:
            return value
    # Not math.isfinite: through float, a big int overflows and a big Decimal reads as infinite.
    finite = value == value and value not in (math.inf, -math.inf)
    return Fraction(value) if finite else float(value)


def _split_form(value: Any, ancestors: frozenset[int] = frozenset(), alike: bool = True) -> Any:
    """Hashable form of a split value; alike=False where grouping uses the value's own ==."""
    node = _node_target(value, "__eq__")
    if node is not None or isinstance(value, (Mapping, list, tuple, set, frozenset, Credential)):
        if id(value) in ancestors:
            return _CYCLE
        ancestors = ancestors | {id(value)}
    if node is not None:
        return (node[0], _split_form(node[1], ancestors, alike))
    if isinstance(value, Credential):
        return (Credential, _split_form(value.data, ancestors, False))
    if isinstance(value, Mapping):
        items = value.items()
        return (dict, frozenset((_split_form(k, ancestors, False), _split_form(v, ancestors, alike)) for k, v in items))
    if isinstance(value, (list, tuple)):
        forms = tuple(_split_form(item, ancestors, alike) for item in value)
        return forms if alike else (list if isinstance(value, list) else tuple, forms)
    if isinstance(value, (set, frozenset)):
        return frozenset(_split_form(item, ancestors, False) for item in value)
    if unhashable_part(value, catching=(TypeError,)) is None:
        return _leaf_form(value)
    if isinstance(value, bytearray):
        return (type(value), value.hex())
    if not (hasattr(value, "dtype") and hasattr(value, "tobytes")):
        return (type(value), repr(value))
    content = (
        (repr(value), _split_form(value.tolist(), ancestors, False))
        if value.dtype.hasobject
        else hashlib.sha256(value.tobytes()).hexdigest()
    )
    return (type(value), value.dtype, value.shape, content)


def split_digest(value: Any) -> str:
    """Per-process keyed digest of a split value; equal when grouping merges, bar rare types like truncated frames.
    Address-like text in another object's repr (partials, methods, default reprs, paths, dataclasses) is not told apart."""
    return hmac.new(_PROCESS_KEY, stable_text(_split_form(value)).encode(), hashlib.sha256).hexdigest()


def step_split_keys(step: FeatureGroupStep) -> set[str]:
    """The step's own split or pushed context keys."""
    keys = set(step.features.grouping_split_keys) | declared_split_keys(step.feature_group)
    if step.features.options is not None:
        keys |= step.features.options.split_context_keys
    for feature in step.features.features:
        keys |= feature.options.propagate_context_keys | feature.options.cascade_context_keys
    return keys


def step_split_values(step: FeatureGroupStep) -> dict[str, Any]:
    """Raw value per split or pushed context key, from the members carrying it and only when they agree."""
    members = [f.options for f in step.features.features]
    values: dict[str, Any] = {}
    for key in sorted(step_split_keys(step)):
        held = [member.context[key] for member in members if key in member.context]
        if held and len({split_digest(value) for value in held}) == 1:
            values[key] = min(held, key=stable_text)
    return values


def _split_context_of(step: FeatureGroupStep, raw_split: Mapping[str, Any] | None) -> dict[str, str | None]:
    # None marks no value, distinct from split_digest(None)
    if raw_split is None:
        return {}
    return {k: split_digest(raw_split[k]) if k in raw_split else None for k in sorted(step_split_keys(step))}


def _masked_group(group: Mapping[str, Any], feature_group: "type[FeatureGroup] | None") -> dict[str, Any]:
    handle_keys = credential_handle_keys(feature_group) if feature_group is not None else {}
    kept = {k: v for k, v in group.items() if k in handle_keys and isinstance(v, str)}
    masked: dict[str, Any] = _mask_secret_keys({k: v for k, v in group.items() if k not in kept})
    return {**masked, **kept}


_KEPT_AS_IS = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    Enum,
    Decimal,
    UUID,
    date,
    time,
    timedelta,
    PurePath,
    Feature,
    Options,
    Index,
    Domain,
)


class _StablePickler(pickle.Pickler):
    """Pickler that keeps set order, random uuids and raw credentials out of the stream."""

    def persistent_id(self, obj: Any) -> Any:
        if isinstance(obj, (set, frozenset)):
            return ("set", tuple(sorted(_pickle_digest(item) for item in obj)))
        if isinstance(obj, (Feature, Options, Index, Domain)):
            return ("text", stable_text(obj))
        if isinstance(obj, (Credential, RegisteredCredential, ResolvedCredential)):
            return ("credential", repr(obj))
        return None


def _pickle_digest(value: Any) -> str:
    digest = hashlib.sha256()
    _StablePickler(
        SimpleNamespace(write=digest.update),
        protocol=5,
        buffer_callback=lambda buffer: digest.update(buffer.raw()),
    ).dump(value)
    return digest.hexdigest()


def _opaque_form(value: Any) -> str:
    name = f"{type(value).__module__}.{type(value).__qualname__}"
    digest = safe_field(lambda: _pickle_digest(value), None)
    if digest is None:
        digest = safe_field(lambda: hashlib.sha256(stable_text(value).encode()).hexdigest(), None)
    return name if digest is None else f"<{name} sha256:{digest}>"


def _content_form(value: Any, ancestors: frozenset[int] = frozenset()) -> Any:
    """Walk a context value into a form `stable_text` renders losslessly; opaque objects become a pickle digest."""
    if isinstance(value, (Credential, RegisteredCredential, ResolvedCredential)) or isinstance(value, _KEPT_AS_IS):
        return value
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        if id(value) in ancestors:
            return "<cycle>"
        inner = ancestors | {id(value)}
        if isinstance(value, Mapping):
            return {
                key: "***" if isinstance(key, str) and _SECRET_KEY.fullmatch(key) else _content_form(item, inner)
                for key, item in value.items()
            }
        items = [_content_form(item, inner) for item in value]
        if isinstance(value, (set, frozenset)):
            return ("<set>", tuple(sorted(stable_text(_mask_secret_keys(item)) for item in items)))
        if isinstance(value, tuple):
            if hasattr(value, "_fields"):
                return (f"{type(value).__module__}.{type(value).__qualname__}", tuple(items))
            return tuple(items)
        return items
    return _opaque_form(value)


def _step_context_digest(step: FeatureGroupStep, auto_handles: Collection[str]) -> str | None:
    """Sha256 of the step's scrubbed non-runtime context values, None when it has none."""
    handle_keys = frozenset(credential_handle_keys(step.feature_group))
    names = concrete_source_group_names()
    entries = []
    for feature in step.features.features:
        context = {k: v for k, v in feature.options.context.items() if k not in step.features.runtime_parameters}
        if not context:
            continue
        walked = {
            key: value
            if (key in handle_keys and isinstance(value, str))
            or (isinstance(key, str) and _SECRET_KEY.fullmatch(key))
            or key in names
            else _content_form(value)
            for key, value in context.items()
        }
        scrubbed = snapshot_group(walked, handle_keys)
        handle = scrubbed.get(CONNECTION_HANDLE_OPTION)
        if isinstance(handle, str) and handle in auto_handles:
            scrubbed[CONNECTION_HANDLE_OPTION] = "<unnamed>"
        entries.append((str(feature.name), stable_text(_masked_group(scrubbed, step.feature_group))))
    if not entries:
        return None
    return hashlib.sha256(stable_text(sorted(entries)).encode()).hexdigest()


def _twin_key_text(
    feature_names: Collection[str],
    group: Mapping[str, Any] | None,
    context: Mapping[str, Any] | None,
    source: tuple[str, str | None] | None,
) -> str:
    """The digest input of a twin key: names, masked group options, masked split-context values, source match."""
    return stable_text((sorted(feature_names), group or {}, context or {}, source))


def _twin_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _check_twin_keys(plan: list[PlanStep], texts: dict[int, str]) -> None:
    seen: dict[tuple[str, str], str] = {}
    for index, step in enumerate(plan):
        if step.step_kind != "compute":
            continue
        for name in step.feature_names:
            text = seen.setdefault((name, step.twin_key or ""), texts[index])
            if text != texts[index]:
                raise ValueError(
                    internal_invariant_error(
                        "two twins of one feature name share a twin key but differ in what the key digests.",
                        f"feature={name}, twin_key={step.twin_key}",
                    )
                )


def build_plan_steps(
    execution_plan: Iterable[TransformFrameworkStep | JoinStep | FeatureGroupStep],
    resolved_join_plan: "ResolvedJoinPlan | None" = None,
    specialized_from: Mapping[UUID, tuple[type["FeatureGroup"], ...]] | None = None,
    output_framework: type["ComputeFramework"] | None = None,
    auto_handles: Collection[str] = (),
) -> list[PlanStep]:
    """Map the steps of an ExecutionPlan onto PlanStep records, in dependency order.

    Independent steps are sorted by content, so every process reports the same order.

    Raises ValueError on an unknown step, mirroring ``ExecutionPlan.add_tfs``: a plan that silently
    drops a step it does not understand is a lie. Pass the plan's ``resolved_join_plan`` to fill the
    join orientation fields; without it join steps report none. Pass ``specialized_from`` (feature uuid to
    replaced parents) to fill each compute step's ``specialized_from``.
    """
    replaced_by_uuid = specialized_from or {}
    records: dict[UUID, "ResolvedJoin"] = (
        {} if resolved_join_plan is None else {record.token: record for record in resolved_join_plan.records}
    )

    plan: list[PlanStep] = []
    twin_texts: dict[int, str] = {}
    raw_steps = list(execution_plan)

    def leaves(handle: str | None) -> str | None:
        return "<unnamed>" if handle in auto_handles else handle

    lives_memo: dict[int, bool] = {}

    home_memo: dict[int, str | None] = {}

    def home(step: Any) -> str | None:
        """The step's handle; an unnamed one runs on the connection its same-framework parents share."""
        key = id(step)
        if key not in home_memo:
            home_memo[key] = step.connection_handle
            if step.connection_handle is None and isinstance(step, FeatureGroupStep):
                parents = [
                    dep
                    for dep in raw_steps
                    if dep is not step
                    and isinstance(dep, FeatureGroupStep | JoinStep)
                    and dep.get_uuids() & step.required_uuids
                    and (dep.destination_framework if isinstance(dep, JoinStep) else dep.compute_framework)
                    is step.compute_framework
                ]
                handles = {home(dep) for dep in parents if lives_on(dep)}
                if len(handles) == 1 and all(lives_on(dep) for dep in parents):
                    home_memo[key] = handles.pop()
        return home_memo[key]

    def lives_on(step: Any) -> bool:
        key = id(step)
        if key not in lives_memo:
            lives_memo[key] = False
            lives_memo[key] = home(step) is not None and (
                step.connection_explicit
                or any(
                    dep is not step
                    and isinstance(dep, FeatureGroupStep | JoinStep)
                    and dep.get_uuids() & step.required_uuids
                    and home(dep) == home(step)
                    and lives_on(dep)
                    for dep in raw_steps
                )
            )
        return lives_memo[key]

    for step in raw_steps:
        if isinstance(step, FeatureGroupStep):
            feature_names = tuple(str(name) for name in step.features.get_all_names())
            requested = tuple(sorted(str(name) for name in step.features.get_initial_requested_features()))
            # A feature requested by part (base~part) is not injected under its base name.
            requested_bases = {str(f.name) for f in step.features.features if f.initial_requested_data}
            injected = tuple(sorted(set(feature_names) - set(requested) - requested_bases))
            declared = step.features.declared_input_feature_names
            input_feature_names = tuple(sorted(declared)) if declared else ()
            replaced = {
                parent
                for feature_id in step.features.get_all_feature_ids()
                for parent in replaced_by_uuid.get(feature_id, ())
            }
            reasons = {
                feature.chosen_compute_framework_reason
                for feature in step.features.features
                if feature.chosen_compute_framework is step.compute_framework
                and feature.chosen_compute_framework_reason is not None
            }
            match = step.features.input_data_match
            identity = None if match is None else match[0].data_access_identity(match[1])
            is_fallback = None if match is None or identity is None else _is_fallback_identity(match[1], identity)
            identity = None if identity is None else mask_literals(identity, current_identity_secrets())
            named = None if step.features.options is None else step.features.options.get(CONNECTION_HANDLE_OPTION)
            declared_here = any(f.options.is_own(CONNECTION_HANDLE_OPTION) for f in step.features.features)
            leaves_handle = (
                named
                if named is not None and declared_here and not declared and step.connection_handle != named
                else None
            )
            if (
                leaves_handle is None
                and step.source_connection_handle is not None
                and step.source_connection_handle != step.connection_handle
            ):
                leaves_handle = step.source_connection_handle
            result_cf = (output_framework or step.compute_framework.result_framework()) if requested else None
            if (
                leaves_handle is None
                and result_cf is not None
                and lives_on(step)
                and result_cf.expected_data_framework() != step.compute_framework.expected_data_framework()
            ):
                leaves_handle = home(step)
            options = step.features.options
            snapshot = (
                None
                if options is None
                else Options(group=snapshot_group(options.group, frozenset(credential_handle_keys(step.feature_group))))
            )
            if snapshot is not None and options is not None:
                snapshot.registered_handle_options = options.registered_handle_options
            hash_options = snapshot
            if snapshot is not None and snapshot.group.get(CONNECTION_HANDLE_OPTION) in auto_handles:
                hash_options = Options(group={**snapshot.group, CONNECTION_HANDLE_OPTION: "<unnamed>"})
            raw_split = None if options is None else step_split_values(step)
            split_context = None if raw_split is None else snapshot_group(raw_split)
            twin_text = _twin_key_text(
                feature_names,
                None if hash_options is None else _masked_group(hash_options.group, step.feature_group),
                split_context,
                None if match is None else (_class_path(match[0]), identity),
            )
            twin_texts[len(plan)] = twin_text
            impl = step.features.implementation
            path = implementation_path(step.feature_group, impl, match)
            plan.append(
                PlanStep(
                    step_kind="compute",
                    feature_names=feature_names,
                    feature_group=step.feature_group,
                    compute_framework=step.compute_framework,
                    source_feature_group=None,
                    source_compute_framework=None,
                    requested_feature_names=requested,
                    injected_feature_names=injected,
                    input_feature_names=input_feature_names,
                    feature_set_options=snapshot,
                    step_uuid=step.uuid,
                    credential_handles=step.features.credential_handles,
                    bound_credential_handle=step.features.bound_credential_handle,
                    runtime_parameters=step.features.runtime_parameters,
                    divergences=step.features.divergences,
                    contract_version=step.feature_group.CONTRACT_VERSION,
                    allowed_variants=step.features.allowed_variants,
                    api_data_set=match[1].access.key
                    if match is not None and isinstance(match[1].access, ApiDataRef)
                    else None,
                    artifact_inputs=feature_names if step.feature_group.artifact() is not None else (),
                    twin_key=_twin_digest(twin_text),
                    _match_digests=match_digests(options.group) if options else {},
                    _match_key_id=_key_id(),
                    _context_digest=_step_context_digest(step, auto_handles),
                    _split_context=_split_context_of(step, raw_split),
                    input_feature_edges={
                        name: tuple(sorted(inputs))
                        for name, inputs in (step.features.declared_input_feature_edges or {}).items()
                    },
                    specialized_from=tuple(sorted(replaced, key=_candidate_sort_key)),
                    compute_framework_reason="; ".join(sorted(reasons)) or None,
                    leaves_connection=leaves(leaves_handle),
                    result_framework=result_cf,
                    implementation=impl,
                    implementation_version=None if impl is None else safe_field(lambda: as_str(impl.version()), None),
                    implementation_hash=None
                    if impl is None
                    else safe_field(lambda: BaseFeatureGroupVersion.first_party_hash(impl), "unavailable"),
                    implementation_specialized_from=_replaced_implementations(impl, step),
                    feature_group_version=safe_field(lambda: as_str(step.feature_group.version()), None),
                    feature_group_hash=None
                    if path is None or (impl is not None and step.feature_group is impl.feature_group)
                    else safe_field(
                        lambda: BaseFeatureGroupVersion.first_party_hash(step.feature_group), "unavailable"
                    ),
                    _data_access_identity=identity,
                    _data_access_identity_is_fallback=is_fallback,
                    _neutral=path == "neutral",
                    _hash_options=hash_options,
                )
            )
        elif isinstance(step, TransformFrameworkStep):
            sources = [
                source
                for source in raw_steps
                if source is not step
                and isinstance(source, FeatureGroupStep | JoinStep)
                and source.get_uuids() & step.required_uuids
                and lives_on(source)
                and home(source) != step.connection_handle
            ]
            plan.append(
                PlanStep(
                    step_kind="transform",
                    feature_names=(),
                    feature_group=step.to_feature_group,
                    compute_framework=step.to_framework,
                    source_feature_group=step.from_feature_group,
                    source_compute_framework=step.from_framework,
                    leaves_connection=leaves(
                        min((h for source in sources if (h := home(source)) is not None), default=None)
                    )
                    if step.from_framework is not step.to_framework
                    else None,
                )
            )
        elif isinstance(step, JoinStep):
            record = None
            if resolved_join_plan is not None:
                if step.uuid not in records:
                    raise ValueError(
                        internal_invariant_error(
                            "a planned JoinStep has no resolved join record in the given plan.",
                            f"join_step_uuid={step.uuid}, link={step.link}, "
                            f"record_tokens={sorted(str(token) for token in records)}",
                        )
                    )
                record = records[step.uuid]
            plan.append(
                PlanStep(
                    step_kind="join",
                    feature_names=(),
                    feature_group=step.link.left_feature_group,
                    compute_framework=step.destination_framework,
                    source_feature_group=step.link.right_feature_group,
                    source_compute_framework=step.source_framework,
                    join_type=step.link.jointype.value,
                    join_keys=step.join_keys(),
                    join_destination_side=None if record is None else record.destination_side.value,
                    join_token=None if record is None else record.token,
                    declared_left_frameworks=()
                    if record is None
                    else tuple(sorted(record.left.declared_frameworks, key=lambda cf: cf.get_class_name())),
                    declared_right_frameworks=()
                    if record is None
                    else tuple(sorted(record.right.declared_frameworks, key=lambda cf: cf.get_class_name())),
                )
            )
        else:
            raise ValueError(f"Element {step} is not a valid element.")

    _check_twin_keys(plan, twin_texts)
    return _dependency_order(raw_steps, plan)


def source_of(
    execution_plan: Iterable[TransformFrameworkStep | JoinStep | FeatureGroupStep], step: PlanStep
) -> tuple[type[SourceFeatureGroup], SourceMatch, type["ComputeFramework"], Options | None]:
    """The (source group, match, compute framework, step options) of a compute step; ValueError when it has none."""
    name = step.feature_group_name or "unknown"
    if step.step_uuid is None:
        raise ValueError(f"Step of feature group {name} is not a compute step, so it has no source.")
    found = next((s for s in execution_plan if isinstance(s, FeatureGroupStep) and s.uuid == step.step_uuid), None)
    if found is None:
        raise ValueError(f"Step of feature group {name} does not belong to this session's plan.")
    pair = found.features.input_data_match
    if pair is None:
        raise ValueError(f"Step of feature group {name} has no data source.")
    group, match = pair
    return group, match, found.compute_framework, found.features.options


def _replaced_implementations(
    impl: "type[Implementation[Any]] | None", step: FeatureGroupStep
) -> tuple[type["Implementation[Any]"], ...]:
    """The concrete Implementation bases of impl that serve the step's group and framework."""
    from mloda.core.abstract_plugins.implementation import Implementation, _is_concrete

    if impl is None:
        return ()
    parents = [
        base
        for base in impl.__mro__[1:]
        if is_nominal_subclass(base, Implementation)
        and _is_concrete(base)
        and is_nominal_subclass(step.feature_group, base.feature_group)
        and is_nominal_subclass(step.compute_framework, base.compute_framework)
    ]
    return tuple(sorted(parents, key=_class_path))


def _class_path(cls: type | None) -> str:
    return "" if cls is None else f"{cls.__module__}:{cls.__qualname__}"


def _content_key(record: PlanStep) -> tuple[str, ...]:
    return (
        record.step_kind,
        _class_path(record.feature_group),
        _class_path(record.compute_framework),
        _class_path(record.source_feature_group),
        _class_path(record.source_compute_framework),
        ",".join(sorted(record.feature_names)),
        record.join_type or "",
        record.join_destination_side or "",
        stable_text(record.content_options),
        ",".join(record.input_feature_names),
        ",".join(_class_path(cf) for cf in record.declared_left_frameworks),
        ",".join(_class_path(cf) for cf in record.declared_right_frameworks),
        ",".join(record.requested_feature_names),
        ",".join(record.injected_feature_names),
        ",".join(_class_path(fg) for fg in record.specialized_from),
        record.compute_framework_reason or "",
        _class_path(record.result_framework),
        ",".join(record.join_keys or ()),
        record.implementation_path or "",
        ",".join(_class_path(impl) for impl in record.implementation_specialized_from),
    )


def _dependency_order(raw_steps: list[Any], plan: list[PlanStep]) -> list[PlanStep]:
    """Topological order over step tokens; ready steps go by content, ties by the content of their neighbours."""
    producer_of = {token: index for index, step in enumerate(raw_steps) for token in step.get_uuids()}
    waits_for = [
        {producer_of[token] for token in step.required_uuids if token in producer_of} - {index}
        for index, step in enumerate(raw_steps)
    ]
    waiters: dict[int, list[int]] = {}
    for index, producers in enumerate(waits_for):
        for producer in producers:
            waiters.setdefault(producer, []).append(index)
    waiter_sets = [set(waiters.get(index, ())) for index in range(len(plan))]
    classes = _refine([_content_key(record) for record in plan], [set(p) for p in waits_for], waiter_sets)
    # raw index only separates steps that refinement cannot tell apart
    ready = [(classes[index], index) for index, producers in enumerate(waits_for) if not producers]
    heapq.heapify(ready)
    ordered: list[PlanStep] = []
    while ready:
        _, index = heapq.heappop(ready)
        ordered.append(plan[index])
        for waiter in waiters.get(index, ()):
            waits_for[waiter].discard(index)
            if not waits_for[waiter]:
                heapq.heappush(ready, (classes[waiter], waiter))
    if len(ordered) != len(plan):
        raise ValueError(
            internal_invariant_error(
                "the steps of the plan form a cycle.", f"steps={len(plan) - len(ordered)} unordered"
            )
        )
    return ordered

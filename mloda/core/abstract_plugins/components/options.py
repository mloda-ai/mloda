from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import Any, TYPE_CHECKING, cast
from copy import deepcopy

from mloda.core.abstract_plugins.components.credential import RegisteredCredential
from mloda.core.abstract_plugins.components.credential_scrub import _SECRET_KEY, _mask_secret_keys, redact_option_value
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal, _deep_hashable, register_deep_node
from mloda.core.abstract_plugins.components.validators.options_validator import OptionsValidator, redact_conflict_value
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys
from mloda.core.abstract_plugins.components.plan_freeze import (
    ReadOnlyDict,
    freeze_value,
    attribute_write_error,
    check_options_writable,
)

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.components.feature import Feature

logger = logging.getLogger(__name__)

NON_FORWARDED_KEYS: frozenset[str] = frozenset({DefaultOptionKeys.in_features.value})


def is_non_forwarded_key(key: Any) -> bool:
    """Match a never-forwarded key in either its string or its DefaultOptionKeys form."""
    return str(key) in NON_FORWARDED_KEYS


def _safe_deepcopy(value: Any, memo: dict[int, Any]) -> Any:
    """Deep-copy a single value, falling back to sharing the value by reference when it cannot be
    deep-copied for ANY reason (e.g. unpicklable objects, or values whose deepcopy raises under some
    Python versions such as uuid.UUID on 3.14). A failed attempt's half-built memo entries are
    dropped, so a later reference to the same object in this deepcopy also gets the original."""
    memo_size = len(memo)
    try:
        return deepcopy(value, memo)
    except Exception:
        for key in list(memo)[memo_size:]:
            del memo[key]
        memo[id(value)] = value
        return value


def _isolate_forwarded_value(value: Any, memo: dict[int, Any], leaf: Callable[[Any], Any] | None = None) -> Any:
    """Copy the container spine so nested-container mutation cannot leak back to the
    consumer, while sharing every non-container leaf (validators, models, handles, unpicklable
    objects) by reference to preserve the identity the framework relies on for dedup, hashing,
    and conflict detection; a given ``leaf`` replaces that sharing with its own result. Custom
    container types (anything other than dict/list/set/tuple/frozenset) are shared by reference
    (documented limitation). A ``RegisteredCredential`` keeps its own type so its redacted repr
    survives the copy."""
    vid = id(value)
    if vid in memo:
        return memo[vid]
    if isinstance(value, dict):
        result: dict[Any, Any] = RegisteredCredential() if isinstance(value, RegisteredCredential) else {}
        memo[vid] = result
        for k, v in value.items():
            result[k] = _isolate_forwarded_value(v, memo, leaf)
        return result
    if isinstance(value, list):
        result_list: list[Any] = []
        memo[vid] = result_list
        for v in value:
            result_list.append(_isolate_forwarded_value(v, memo, leaf))
        return result_list
    if isinstance(value, set):
        result_set = {_isolate_forwarded_value(v, memo, leaf) for v in value}
        memo[vid] = result_set
        return result_set
    if isinstance(value, frozenset):
        result_frozenset = frozenset(_isolate_forwarded_value(v, memo, leaf) for v in value)
        memo[vid] = result_frozenset
        return result_frozenset
    if isinstance(value, tuple):
        result_tuple = tuple(_isolate_forwarded_value(v, memo, leaf) for v in value)
        memo[vid] = result_tuple
        return result_tuple
    return value if leaf is None else leaf(value)


def _normalize_reader_class_keys(d: dict[str, Any]) -> dict[str, Any]:
    """Source group class keys normalize to the class name."""
    if not any(isinstance(k, type) for k in d):
        return d
    return {_normalize_class_key(k): v for k, v in d.items()}


def _normalize_class_key(k: Any) -> Any:
    if not isinstance(k, type):
        return k
    if hasattr(k, "pointer_keys"):
        return k.__name__
    return k


def _is_reader_tuple(value: Any) -> bool:
    """True for a (source group class, access) pair, the same class shape
    ``_normalize_reader_class_keys`` recognizes."""
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], type)
        and hasattr(value[0], "data_access_name")
    )


def _str_option_value(value: Any) -> Any:
    """Mask only a reserved match tuple; every other value prints raw."""
    return redact_option_value(value) if _is_reader_tuple(value) else value


def _str_option_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: _str_option_value(v) for k, v in d.items()}


def _display_option_value(
    key: Any,
    value: Any,
    source_group_names: Collection[str],
    handles: Collection[tuple[str, str]] = frozenset(),
    handle_keys: Collection[str] = frozenset(),
) -> Any:
    if key in handle_keys or any(key == handle_key for handle_key, _ in handles):
        return value if isinstance(value, str) and (key, value) in handles else "***"
    if key in source_group_names:
        return redact_option_value(value)
    if isinstance(key, str) and _SECRET_KEY.fullmatch(key):
        return "***"
    return _str_option_value(_mask_secret_keys(value) if isinstance(value, (Mapping, list, tuple)) else value)


def _display_option_dict(
    d: dict[str, Any],
    source_group_names: Collection[str],
    handles: Collection[tuple[str, str]] = frozenset(),
    handle_keys: Collection[str] = frozenset(),
) -> dict[str, Any]:
    """Display-only: redact source group pointers, credential-shaped keys and nested credential keys."""
    return {k: _display_option_value(k, v, source_group_names, handles, handle_keys) for k, v in d.items()}


def validate_forwarding_directives(
    forward_group: frozenset[str] | bool | None, forward_group_exclude: frozenset[str]
) -> None:
    """Reject the contradictory forward_group=False + non-empty forward_group_exclude combination."""
    if forward_group is False and forward_group_exclude:
        raise ValueError(
            "forward_group=False cannot be combined with a non-empty forward_group_exclude: "
            "opting out of all group options contradicts excluding single keys."
        )


RESERVED_READER_OPTION_KEY = "mloda_source_reader"


def reject_reserved_reader_key(options: "Options") -> None:
    """Reject the engine-reserved reader key in user-supplied options."""
    if RESERVED_READER_OPTION_KEY in options.group or RESERVED_READER_OPTION_KEY in options.context:
        raise ValueError(
            f"Option key '{RESERVED_READER_OPTION_KEY}' is reserved for the engine's reader selection; "
            "remove it, and point at a source group with its class-name key instead."
        )


class Options:
    """
    Configuration container for features with group/context separation.

    Architecture:
    - group: Parameters affecting Feature Group resolution/splitting (used in hashing/equality)
    - context: Metadata parameters that don't affect splitting (excluded from hashing)

    Initialization:
    - Options() - Empty options (both group and context are empty)
    - Options({...}) - Positional dict goes to group
    - Options(group={...}) - Explicit group parameters
    - Options(context={...}) - Explicit context parameters
    - Options(group={...}, context={...}) - Both specified

    Common Methods:
    - .get(key[, default]) - Read value (searches group, then context; default when absent)
    - .set(key, value) - Write value (auto-placement)
    - .items() / .keys() - Iterate over all options
    - key in options - Check existence

    Direct Access (when category matters):
    - .group dict or .add_to_group(key, value)
    - .context dict or .add_to_context(key, value)

    Constraint: A key cannot exist in both group and context simultaneously.

    Note: Option keys are NOT validated at construction time. Valid keys depend
    on which feature groups resolve the feature at runtime. Typos in key names
    will not raise errors; the key will simply be ignored by all feature groups.
    Use ``DefaultOptionKeys`` constants where available to prevent typos.

    Examples:
        >>> # Basic usage with positional dict (goes to group)
        >>> opts = Options({"data_source": "prod"})
        >>> opts.group
        {'data_source': 'prod'}

        >>> # Explicit group/context separation
        >>> opts = Options(
        ...     group={"data_source": "prod"},
        ...     context={"debug_mode": True}
        ... )
        >>> opts.get("data_source")
        'prod'
        >>> opts.get("debug_mode")
        True

        >>> # Using helper methods
        >>> opts = Options()
        >>> opts.add_to_group("model_type", "classifier")
        >>> opts.add_to_context("log_level", "INFO")
        >>> "model_type" in opts
        True
    """

    def __init__(
        self,
        group: dict[str, Any] | None = None,
        context: dict[str, Any] | None = None,
        propagate_context_keys: frozenset[str] | None = None,
        cascade_context_keys: frozenset[str] | None = None,
    ) -> None:
        self.group = _normalize_reader_class_keys(group) if group else {}
        self.context = _normalize_reader_class_keys(context) if context else {}
        self.propagate_context_keys: frozenset[str] = propagate_context_keys or frozenset()
        self.cascade_context_keys: frozenset[str] = cascade_context_keys or frozenset()
        self.inherited_group_keys: frozenset[str] = frozenset()
        self.inherited_context_keys: frozenset[str] = frozenset()
        self.twin_split_keys: frozenset[str] = frozenset()
        self.explicit_split_context_keys: frozenset[str] = frozenset()
        self.last_forwarded_group_keys: frozenset[str] = frozenset()
        self.non_forwarded_group_keys: frozenset[str] = frozenset()
        self._own_group_keys: frozenset[str] = frozenset(self.group.keys())
        self._own_context_keys: frozenset[str] = frozenset(self.context.keys())
        self._own_keys_locked: bool = False
        self.registered_handle_options: frozenset[tuple[str, str]] = frozenset()
        OptionsValidator.validate_no_duplicate_keys(self.group, self.context)
        OptionsValidator.validate_propagate_keys_in_context(self.propagate_context_keys, self.context)
        OptionsValidator.validate_propagate_keys_in_context(
            self.cascade_context_keys, self.context, "cascade_context_keys"
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_frozen"):
            raise attribute_write_error("Options", name)
        object.__setattr__(self, name, value)

    def freeze(self) -> None:
        """Make group, context and nested plain list, dict and set values read-only; deepcopy gives plain copies."""
        if self.__dict__.get("_frozen"):
            return
        memo: dict[int, Any] = {}
        group, context = self.group, self.context
        frozen_group, frozen_context = ReadOnlyDict(), ReadOnlyDict()
        memo[id(group)] = frozen_group
        memo[id(context)] = frozen_context
        dict.update(frozen_group, ((k, freeze_value(v, k, memo)) for k, v in group.items()))
        dict.update(frozen_context, ((k, freeze_value(v, k, memo)) for k, v in context.items()))
        self.group = frozen_group
        self.context = frozen_context
        self.__dict__["_frozen"] = True

    _check_writable = check_options_writable

    @property
    def own_group_keys(self) -> frozenset[str]:
        """Group keys declared on this feature before mloda started resolving it, still present."""
        return self._own_group_keys & self.group.keys()

    @property
    def own_context_keys(self) -> frozenset[str]:
        """Context keys declared on this feature before mloda started resolving it, still present."""
        return self._own_context_keys & self.context.keys()

    def is_own(self, key: str) -> bool:
        """True if key was declared on this feature before mloda started resolving it (API or engine intake,
        or its first committed inherit_from, whichever came first). After an engine intake merge, a key is own
        if any merged request declared it."""
        return key in self.own_group_keys or key in self.own_context_keys

    def union_own_keys(self, other: "Options") -> None:
        """Union another Options' own-key provenance and lock flag into self; used when two value-equal
        Feature requests from different consumers merge into one, so the merged feature's own-key answer
        is consumer-order independent. inherited_* provenance stays the receiver's. Only ever called on
        Options that are already equal (same group and context values), so no value copying is needed."""
        self._check_writable()
        self._own_group_keys = self._own_group_keys | other._own_group_keys
        self._own_context_keys = self._own_context_keys | other._own_context_keys
        self._own_keys_locked = self._own_keys_locked or other._own_keys_locked

    def lock_own_keys(self) -> None:
        """Stop later set/add_to_group/add_to_context calls from extending own keys. Idempotent."""
        self._check_writable()
        self._own_keys_locked = True

    def add_to_group(self, key: str, value: Any, forward: bool = True) -> None:
        """Add parameter to group (affects Feature Group resolution/splitting); ``forward=False`` also calls
        ``mark_non_forwarded`` (stripped from pickled snapshots, still forwarded to input features)."""
        self._check_writable(key)
        OptionsValidator.validate_can_add_to_group(key, value, self.group, self.context)
        self.group[key] = value
        if not self._own_keys_locked:
            self._own_group_keys = self._own_group_keys | frozenset({key})
        if not forward:
            self.mark_non_forwarded(key)

    def mark_non_forwarded(self, key: str) -> None:
        """Union ``key`` into ``non_forwarded_group_keys`` so ``__getstate__`` strips it from pickled snapshots.

        The key is still forwarded by ``inherit_from``, and its mark follows it there and through copies (unlike
        ``NON_FORWARDED_KEYS``, which are never forwarded). Keep a key off input features with
        ``PropertySpec.forward_to_inputs=False`` or ``forward_group``/``forward_group_exclude``."""
        self._check_writable(key)
        self.non_forwarded_group_keys = self.non_forwarded_group_keys | frozenset({key})

    def add_to_context(self, key: str, value: Any) -> None:
        """Add a context parameter: it splits calls only as a split key, and, unless it is a runtime key, enters the plan content hash."""
        self._check_writable(key)
        OptionsValidator.validate_can_add_to_context(key, value, self.group, self.context)
        self.context[key] = value
        if not self._own_keys_locked:
            self._own_context_keys = self._own_context_keys | frozenset({key})

    @property
    def split_context_keys(self) -> frozenset[str]:
        """Context keys that split frames: inherited, twin (root, read or name-contradicting copies) and explicitly declared keys."""
        return self.inherited_context_keys | self.twin_split_keys | self.explicit_split_context_keys

    def __hash__(self) -> int:
        """
        Hash based only on group parameters: context does not affect resolution or splitting.
        plan_content_hash covers both.
        """
        return hash(_deep_hashable(self.group))

    def __eq__(self, other: object) -> bool:
        """
        Equality based only on group parameters: context does not affect resolution or splitting.
        plan_content_hash covers both.
        """
        if not isinstance(other, Options):
            return False
        return _deep_equal(self.group, other.group)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value, searching group then context; return ``default`` only when the key is absent from both.

        Dict-style like ``dict.get``: a present key returns its stored value even when falsy
        (``0``, ``""``, ``False``, ``None``); ``default`` is used only for an absent key. Single-argument
        ``get(key)`` returns ``None`` for an absent key, unchanged.
        """
        if key in self.group:
            return self.group[key]
        if key in self.context:
            return self.context[key]
        return default

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def items(self) -> list[tuple[str, Any]]:
        """
        Get all key-value pairs from both group and context.

        Returns a list of tuples containing all options.
        Group options are returned first, followed by context options.
        """
        return list(self.group.items()) + list(self.context.items())

    def keys(self) -> list[str]:
        """
        Get all keys from both group and context.

        Returns a list of all option keys.
        """
        return list(self.group.keys()) + list(self.context.keys())

    def __iter__(self) -> Iterator[str]:
        """Iterate over all keys, group first, then context."""
        return iter(self.keys())

    def __contains__(self, key: str) -> bool:
        """
        Check if a key exists in either group or context.

        Supports the 'in' operator: 'key' in options
        """
        return key in self.group or key in self.context

    def set(self, key: str, value: Any) -> None:
        """
        Set a value, automatically placing it in group or context.

        If the key already exists, update it in its current location.
        If the key is new, add it to group by default.
        """
        self._check_writable(key)
        if key in self.group:
            self.group[key] = value
        elif key in self.context:
            self.context[key] = value
        else:
            # New key, add to group by default
            self.group[key] = value
            if not self._own_keys_locked:
                self._own_group_keys = self._own_group_keys | frozenset({key})

    def __setitem__(self, key: str, value: Any) -> None:
        self.set(key, value)

    def get_in_features(self) -> "tuple[Feature, ...]":
        """Source features in declared order; a set or frozenset is ordered by name."""
        val = self.get(DefaultOptionKeys.in_features)

        if not val:
            if DefaultOptionKeys.in_features in self:
                shown = "None" if val is None else f"a falsy {type(val).__name__}"
                raise ValueError(
                    f"The key '{DefaultOptionKeys.in_features}' is set to {shown}, which resolves to no input features."
                )
            raise ValueError(
                f"Input features not found in options. Please ensure that the key '{DefaultOptionKeys.in_features}' is set."
            )

        def _convert_to_feature(item: Any) -> "Feature":
            """Convert item to Feature object if possible."""
            if hasattr(item, "options"):  # Already a Feature object
                return cast("Feature", item)
            elif isinstance(item, str):
                # Import Feature locally to avoid circular import
                from mloda.core.abstract_plugins.components.feature import Feature

                return Feature(item)
            else:
                raise TypeError(f"Cannot convert {type(item)} to Feature. Expected Feature object or str.")

        if isinstance(val, (list, tuple)):
            return tuple(_convert_to_feature(item) for item in val)
        elif isinstance(val, (set, frozenset)):
            return tuple(sorted((_convert_to_feature(item) for item in val), key=lambda f: str(f.name)))
        elif isinstance(val, str):
            # Handle comma-separated strings
            if "," in val:
                feature_names = [name.strip() for name in val.split(",")]
                return tuple(_convert_to_feature(name) for name in feature_names)
            else:
                return (_convert_to_feature(val),)
        elif hasattr(val, "options"):  # Handle Feature objects
            return (_convert_to_feature(val),)
        else:
            raise TypeError(
                f"Unsupported source feature of type {type(val).__name__}. "
                "Expected list, tuple, set, frozenset, str, or Feature object."
            )

    def rebuild(self, group: dict[str, Any], context: dict[str, Any]) -> "Options":
        """A new Options over the given dicts, carrying this one's provenance bookkeeping over."""
        copied = Options(
            group=group,
            context=context,
            propagate_context_keys=self.propagate_context_keys,
            cascade_context_keys=self.cascade_context_keys,
        )
        copied.inherited_group_keys = self.inherited_group_keys
        copied.inherited_context_keys = self.inherited_context_keys
        copied.twin_split_keys = self.twin_split_keys
        copied.explicit_split_context_keys = self.explicit_split_context_keys
        copied.last_forwarded_group_keys = self.last_forwarded_group_keys
        copied.non_forwarded_group_keys = self.non_forwarded_group_keys
        copied._own_group_keys = self._own_group_keys
        copied._own_context_keys = self._own_context_keys
        copied._own_keys_locked = self._own_keys_locked
        copied.registered_handle_options = self.registered_handle_options
        return copied

    def __getstate__(self) -> dict[str, Any]:
        """Pickle protocol hook: strips every ``non_forwarded_group_keys`` entry from ``.group`` in the
        picklable snapshot. Fires only for an actual pickle (e.g. the multiprocessing preflight check or
        a real worker handoff), never for plain attribute access, and never for ``copy``/``deepcopy``
        (those use ``__copy__``/``__deepcopy__`` instead)."""
        if not self.non_forwarded_group_keys:
            return self.__dict__
        state = dict(self.__dict__)
        kept = {k: v for k, v in self.group.items() if k not in self.non_forwarded_group_keys}
        state["group"] = ReadOnlyDict(kept, "options") if state.get("_frozen") else kept
        return state

    def __copy__(self) -> "Options":
        """A new Options owning its group/context dicts while sharing every value by reference.

        Container ownership without __deepcopy__'s copy requirement on the values themselves.
        """
        return self.rebuild(dict(self.group), dict(self.context))

    def _fork(self) -> "Options":
        """Shallow copy owning its group/context dicts; values and subclass attributes are shared by reference."""
        forked = object.__new__(type(self))
        forked.__dict__.update(self.__dict__)
        forked.__dict__.pop("_frozen", None)
        forked.group = dict(self.group)
        forked.context = dict(self.context)
        return forked

    def _adopt(self, other: "Options") -> None:
        """Takes other's values and bookkeeping in place; this object and its two dicts keep their identity."""
        self._check_writable()
        group = self.group
        context = self.context
        self.__dict__.update(other.__dict__)
        self.__dict__.pop("_frozen", None)
        self.group = group
        self.context = context
        group.clear()
        group.update(other.group)
        context.clear()
        context.update(other.context)

    def __deepcopy__(self, memo: dict[int, Any]) -> "Options":
        def safe_deepcopy_dict(d: dict[str, Any]) -> dict[str, Any]:
            """Safely deepcopy a dictionary, falling back to shallow copy for unpickleable objects."""
            return {key: _safe_deepcopy(value, memo) for key, value in d.items()}

        return self.rebuild(safe_deepcopy_dict(self.group), safe_deepcopy_dict(self.context))

    def __str__(self) -> str:
        from mloda.core.abstract_plugins.components.input_data.source_feature_group import concrete_source_group_names

        from mloda.core.abstract_plugins.components.credential_handle import handle_option_keys

        names = concrete_source_group_names()
        handle_keys = handle_option_keys()
        parts = (
            f"Options(group={_display_option_dict(self.group, names, self.registered_handle_options, handle_keys)}, "
            f"context={_display_option_dict(self.context, names, self.registered_handle_options, handle_keys)}"
        )
        if self.propagate_context_keys:
            parts += f", propagate_context_keys={self.propagate_context_keys}"
        if self.cascade_context_keys:
            parts += f", cascade_context_keys={self.cascade_context_keys}"
        parts += ")"
        return parts

    def inherit_from(
        self,
        consumer: "Options",
        forward_group: frozenset[str] | bool | None = None,
        forward_group_exclude: frozenset[str] = frozenset(),
        inherit_context_keys: frozenset[str] = frozenset(),
        owner: str | None = None,
        consumer_local_keys: frozenset[str] = frozenset(),
    ) -> frozenset[str]:
        """
        Inherit options from the consumer feature that declared this input feature.

        Called on the INPUT feature's Options (self, mutated in place); the consumer is never
        mutated. By default ALL consumer group keys flow to self: forwarding is opt-out.

        Flows:
        - forward_group: None (the unspecified default) and True copy all consumer.group keys.
          False is the explicit opt-out and copies nothing. A frozenset restricts the copy to
          the listed keys. Group-to-group only; keys absent from consumer.group are skipped
          silently.
        - consumer_local_keys: keys the consumer keeps local; subtracted under None/True, but an
          explicit frozenset allowlist that names one still forwards it.
        - forward_group_exclude: keys subtracted from whatever set forward_group produced.
          Combining it (non-empty) with forward_group=False is contradictory and raises.
        - inherit_context_keys: consumer.context keys pulled into self.context. Context-to-context
          only; keys absent from consumer.context are skipped silently.
        - consumer.propagate_context_keys: consumer-side push of context keys into self.context.
          The push is skipped when forward_group is False (only the literal False blocks it; an
          empty frozenset allowlist does not).
        - consumer.cascade_context_keys: pushed the same way, and self then cascades the delivered keys on.
        - forward_group_exclude, an allowlist and consumer-local keys filter group keys only and never stop a push.

        DefaultOptionKeys.in_features is never inherited through any flow. A key in
        consumer.non_forwarded_group_keys IS still forwarded like any other key, but its mark
        travels with it: self.non_forwarded_group_keys gains that key too, so it keeps being
        excluded from pickling wherever it lands (see mark_non_forwarded/__getstate__).

        Every key actually forwarded (including keys self already held with an equal value) is
        unioned into self.inherited_group_keys, so provenance accumulates across consumers.

        The first call that commits (per instance) calls lock_own_keys, regardless of whether
        anything ends up forwarded; a raising call does not lock. Once locked, further
        ``set``/``add_to_group``/``add_to_context`` calls no longer extend ``own_group_keys``/``own_context_keys``.

        Forwarded values are isolated by a container-spine copy as they are stored: the
        container spine (dict/list/set/tuple/frozenset) is copied recursively so nested mutation on the child
        never leaks back to the consumer or to a sibling input feature, while every non-container
        leaf (validators, models, handles, unpicklable values) is shared by reference to preserve
        the identity the framework relies on for dedup, hashing, and conflict detection. Custom
        container types are shared by reference. Both string-declared and object input features run
        this same merge.

        The optional ``owner`` (the input feature's name) only enriches the forwarding-conflict
        error message; it changes no behavior otherwise.

        Returns the group keys forwarded this call; the self-merge no-op returns frozenset().

        Raises:
            ValueError: If a forwarded group key already exists on self with a different value
                        (rich message naming the key, both values, and the opt-out remedies,
                        including ``owner`` when given),
                        or an inherited key exists in the opposite category (group/context
                        cross-conflict),
                        or forward_group=False is combined with a non-empty forward_group_exclude.
        """
        self._check_writable()
        if consumer is self:
            # A child sharing the consumer's own Options has nothing to forward: no-op. Return
            # frozenset() without touching last_forwarded_group_keys, so a shared instance is never
            # clobbered. Bundled code never hits this (string children get a fresh Options).
            return frozenset()

        memo: dict[int, Any] = {}

        validate_forwarding_directives(forward_group, forward_group_exclude)

        if forward_group is False:
            group_keys: frozenset[str] = frozenset()
        elif forward_group is None or forward_group is True:
            group_keys = frozenset(consumer.group.keys()) - consumer_local_keys
        else:
            group_keys = forward_group

        group_keys = group_keys - forward_group_exclude

        # Stage all mutations into locals and run every conflict check first; self is left
        # untouched until the commit block, so any raise leaves self completely unchanged.
        new_group = dict(self.group)
        new_context = dict(self.context)

        inherited: set[str] = set()
        propagated_non_forwarded: set[str] = set()
        for key in sorted(group_keys):
            if is_non_forwarded_key(key) or key not in consumer.group:
                continue
            if key in new_context and new_context[key] != consumer.group[key]:
                owner_clause = f" on input feature '{owner}'" if owner is not None else " on the input feature"
                raise ValueError(
                    f"Option key '{key}' forwarded from the consumer as a group option conflicts with the "
                    f"same key held in the child's context{owner_clause}: "
                    f"consumer={redact_conflict_value(key, consumer.group[key])!r}, "
                    f"child context={redact_conflict_value(key, new_context[key])!r}. Keep the key off the child with "
                    f"forward_group_exclude={{'{key}'}}, an allowlist, or forward_group=False."
                )
            if key in new_group and new_group[key] != consumer.group[key]:
                owner_clause = f" on input feature '{owner}'" if owner is not None else " on the input feature"
                raise ValueError(
                    f"Option key '{key}' forwarded from the consumer conflicts with the value already set"
                    f"{owner_clause}: consumer={redact_conflict_value(key, consumer.group[key])!r}, "
                    f"child={redact_conflict_value(key, new_group[key])!r}. "
                    f"Keep the key off the child with forward_group_exclude={{'{key}'}}, an allowlist, "
                    "or forward_group=False."
                )
            value = _isolate_forwarded_value(consumer.group[key], memo)
            OptionsValidator.validate_can_add_to_group(key, value, new_group, new_context)
            new_group[key] = value
            inherited.add(key)
            if key in consumer.non_forwarded_group_keys:
                propagated_non_forwarded.add(key)

        inherited_context: set[str] = set()
        for key in inherit_context_keys:
            if is_non_forwarded_key(key) or key not in consumer.context:
                continue
            value = _isolate_forwarded_value(consumer.context[key], memo)
            OptionsValidator.validate_can_add_to_context(key, value, new_group, new_context)
            new_context[key] = value
            inherited_context.add(key)

        cascaded: set[str] = set()
        push_keys = consumer.propagate_context_keys | consumer.cascade_context_keys
        if push_keys and forward_group is not False:
            propagating = {k: v for k, v in consumer.context.items() if k in push_keys and not is_non_forwarded_key(k)}
            cascaded = {k for k in propagating if k in consumer.cascade_context_keys}
            owner_clause = f" on input feature '{owner}'" if owner is not None else ""
            cascade_remedy = (
                "Remove the key from cascade_context_keys on the feature that declared it, "
                "or stop the cascade with forward_group=False on an input."
            )

            for key in sorted(cascaded & set(new_group.keys())):
                raise ValueError(
                    f"Cannot cascade context key '{key}' from cascade_context_keys{owner_clause}: "
                    f"the key already exists in the group options. {cascade_remedy}"
                )
            OptionsValidator.validate_no_context_group_conflicts(set(propagating.keys()), set(new_group.keys()))

            for key, value in propagating.items():
                if key in new_context and new_context[key] != value:
                    if key in cascaded:
                        raise ValueError(
                            f"Context key '{key}' conflict from cascade_context_keys{owner_clause}: "
                            f"consumer={redact_conflict_value(key, value)!r}, "
                            f"child={redact_conflict_value(key, new_context[key])!r}. {cascade_remedy}"
                        )
                    raise ValueError(
                        f"Context key '{key}' conflict: consumer={redact_conflict_value(key, value)!r}, "
                        f"child={redact_conflict_value(key, new_context[key])!r}"
                    )

            new_context.update({key: _isolate_forwarded_value(value, memo) for key, value in propagating.items()})
            inherited_context.update(propagating.keys())

        self.lock_own_keys()
        self.group.clear()
        self.group.update(new_group)
        self.context.clear()
        self.context.update(new_context)
        self.inherited_group_keys = self.inherited_group_keys | frozenset(inherited)
        self.last_forwarded_group_keys = frozenset(inherited)
        self.inherited_context_keys = self.inherited_context_keys | frozenset(inherited_context)
        self.non_forwarded_group_keys = self.non_forwarded_group_keys | frozenset(propagated_non_forwarded)
        self.cascade_context_keys = self.cascade_context_keys | frozenset(cascaded)
        return frozenset(inherited)


# group only: equality and hashing ignore context.
register_deep_node(Options, lambda node: node.group)

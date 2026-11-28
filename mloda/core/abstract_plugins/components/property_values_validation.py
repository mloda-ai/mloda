"""Validate a plain dict of values against a PropertySpec mapping without echoing the values."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import (
    FeatureChainParser,
    option_key_is_present,
)
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.utils import contained_raise_log_level, is_match_abort
from mloda.core.abstract_plugins.components.property_spec import (
    PropertySpec,
    element_admitted,
    is_no_default,
    scalar_refuses,
)

logger = logging.getLogger(__name__)


class PropertyValidationError(ValueError):
    """A value dict the mapping rejects; the message names the key and reason, never the value."""

    def __init__(self, key: str, reason: str) -> None:
        super().__init__(f"'{key}' {reason}")
        self.key = key
        self.reason = reason


def _log_raise(key: str, what: str, exc: Exception) -> None:
    logger.log(
        contained_raise_log_level(exc), "%s for '%s' raised %s; treating as rejected.", what, key, type(exc).__name__
    )


def _contained_call(fn: Callable[[Any], Any], arg: Any, key: str, what: str) -> bool | None:
    """Verdict of fn(arg), or None when it raised an unmarked exception (logged by type name only)."""
    try:
        return bool(fn(arg))
    except Exception as exc:
        if is_match_abort(exc):
            raise
        _log_raise(key, what, exc)
        return None


def _rejection(key: str, spec: PropertySpec, value: Any, options: Options, present_only: bool) -> str | None:
    """The rejection reason for one declared key, or None when it is fine."""
    if not option_key_is_present(spec, key, options):
        if present_only:
            return None
        if spec.required_when is not None:
            verdict = _contained_call(spec.required_when, options, key, "required_when")
            if verdict is None:
                return "required_when raised, so the key is rejected"
            return "is required but absent" if verdict else None
        return "is required but absent" if is_no_default(spec.default) else None

    if scalar_refuses(spec, value):
        return f"must be a scalar, got a {type(value).__name__}"

    def log_check_raise(exc: Exception) -> None:
        _log_raise(key, "value check", exc)

    if spec.strict_validation:
        for element in FeatureChainParser._unpack_property_value(value):
            if not element_admitted(spec, element, log_check_raise):
                return "has a value that is not accepted"

    if spec.match_guard is not None and not _contained_call(spec.match_guard, value, key, "match_guard"):
        return f"must be {spec.expected}" if spec.expected is not None else "is rejected by its match_guard"
    return None


def validate_property_values(
    values: Mapping[str, Any],
    mapping: Mapping[str, PropertySpec],
    *,
    closed_world: bool,
    present_only: bool = False,
) -> None:
    """Raise PropertyValidationError when values break the mapping; defaults are never applied."""
    for key, spec in mapping.items():
        if not isinstance(spec, PropertySpec):
            raise TypeError(f"mapping entry '{key}' must be a PropertySpec, got {type(spec).__name__}")

    if closed_world:
        for key in sorted(values, key=str):
            if key not in mapping:
                raise PropertyValidationError(str(key), "is not declared")

    options = Options(group=dict(values))
    for key, spec in mapping.items():
        reason = _rejection(key, spec, values.get(key), options, present_only)
        if reason is not None:
            raise PropertyValidationError(key, reason)

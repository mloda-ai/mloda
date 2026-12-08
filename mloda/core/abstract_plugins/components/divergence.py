"""Divergence record: how a plugin's result differs from its reference contract, and Cause for switched-off tests."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from mloda.core.abstract_plugins.components.constants import ANY_OUTPUT_PART
from mloda.core.abstract_plugins.components.credential_scrub import scrub_credentials
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.components.options import Options

MAX_REASON_LENGTH = 200
MAX_DOCS_LENGTH = 500


class Cause(Enum):
    """Why a divergence exists, or why a host redefines, blanks or skips an inherited contract test."""

    NOT_IMPLEMENTED = "not_implemented"
    BACKEND = "backend"
    ENVIRONMENT = "environment"
    OTHER = "other"


class DivergenceKind(Enum):
    VALUE = "value"
    TYPE = "type"
    VARIANT = "variant"
    GAP = "gap"


class TemporalLimit(Enum):
    """The closed set of temporal limits a compute framework can publish as gap records."""

    NANOSECOND_TIMESTAMPS = "nanosecond_timestamps"
    NANOSECOND_RANGE = "nanosecond_range"
    TIMESTAMP_UNITS = "timestamp_units"  # a timestamp is not held at its own unit (widened, narrowed or raises)
    DATE_UNITS = "date_units"  # a date column is not held at its own type
    TIME_OF_DAY = "time_of_day"
    DURATIONS = "durations"
    NON_UTC_ZONES = "non_utc_zones"
    SUB_HOUR_OFFSETS = "sub_hour_offsets"
    NESTED_AWARE_TIMESTAMPS = "nested_aware_timestamps"


class DivergenceSource(Enum):
    FEATURE_GROUP = "feature_group"
    IMPLEMENTATION = "implementation"
    COMPUTE_FRAMEWORK = "compute_framework"


def _single_line_problem(label: str, text: str) -> str | None:
    lines = text.splitlines()
    if text and (len(lines) != 1 or lines[0] != text):
        return f"{label} must be a single line"
    if not text.isprintable():
        return f"{label} must contain only printable characters"
    limit = MAX_DOCS_LENGTH if label == "docs" else MAX_REASON_LENGTH
    if len(text) > limit:
        return f"{label} must be at most {limit} characters"
    return None


def _value_problems(record: Divergence) -> list[str]:
    problems: list[str] = []
    reason, variant, docs = record.reason, record.variant, record.docs
    if (
        not isinstance(reason, str)
        or (reason and not reason.strip())
        or (not reason and record.cause is not Cause.NOT_IMPLEMENTED)
    ):
        problems.append("gives no reason")
    for label, text in (("reason", reason), ("variant", variant), ("docs", docs)):
        if isinstance(text, str):
            problem = _single_line_problem(label, text)
            if problem:
                problems.append(problem)
    if record.cause is Cause.OTHER and not (isinstance(docs, str) and docs):
        problems.append("cause OTHER needs non-empty docs")
    if record.kind is DivergenceKind.VARIANT and not (isinstance(variant, str) and variant):
        problems.append("kind VARIANT needs a non-empty variant")
    if record.kind is not DivergenceKind.VARIANT and variant is not None:
        problems.append("variant is only allowed for kind VARIANT")
    name = record.name
    if isinstance(name, str) and (not re.fullmatch(r"[a-z][a-z0-9_]*", name) or len(name) > MAX_REASON_LENGTH):
        problems.append(f"name must be lower snake case and at most {MAX_REASON_LENGTH} characters")
    if record.subtypes and record.outputs:
        problems.append("declare subtypes or outputs, not both")
    if ANY_OUTPUT_PART in record.outputs:
        problems.append(f"outputs must not name '{ANY_OUTPUT_PART}' (omit outputs to cover every part)")
    return problems


def _names(label: str, value: object) -> frozenset[str]:
    if isinstance(value, str | Mapping) or not hasattr(value, "__iter__"):
        raise TypeError(f"{label} must be an iterable of strings, got {value!r}")
    names = frozenset(value)
    if not all(isinstance(n, str) for n in names):
        raise TypeError(f"{label} must contain only strings, got {value!r}")
    if not all(names):
        raise ValueError(f"{label} must not contain an empty string")
    return names


def checked_names(label: str, value: object) -> frozenset[str]:
    """The validated single-line names; raises TypeError or ValueError naming the label."""
    names = _names(label, value)
    for name in names:
        problem = _single_line_problem(label, name)
        if problem:
            raise ValueError(problem)
    return names


@dataclass(frozen=True, kw_only=True)
class Divergence:
    """One declared difference from the reference contract, for a whole plugin, some subtypes or some outputs."""

    kind: DivergenceKind
    cause: Cause
    subtypes: frozenset[str] = frozenset()
    outputs: frozenset[str] = frozenset()
    reason: str = ""
    variant: str | None = None
    docs: str | None = None
    name: str | None = None
    source: DivergenceSource | None = field(init=False, default=None)
    framework: str | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, DivergenceKind):
            raise TypeError(f"kind must be a DivergenceKind, got {self.kind!r}")
        if not isinstance(self.cause, Cause):
            raise TypeError(f"cause must be a Cause, got {self.cause!r}")
        object.__setattr__(self, "subtypes", checked_names("subtypes", self.subtypes))
        object.__setattr__(self, "outputs", checked_names("outputs", self.outputs))
        for label, value in (
            ("reason", self.reason),
            ("variant", self.variant),
            ("docs", self.docs),
            ("name", self.name),
        ):
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{label} must be a string, got {value!r}")
        problems = _value_problems(self)
        if problems:
            raise ValueError("; ".join(problems))

    def describe(self) -> str:
        """The reason, or "not implemented" for a reasonless NOT_IMPLEMENTED record."""
        return self.reason or "not implemented"

    def applies_to(self, subtype: str | None, parts: frozenset[str] | None) -> bool:
        """Whether the record covers a feature with this canonical subtype and requested output parts."""
        if self.subtypes:
            return subtype in self.subtypes
        if self.outputs:
            return parts is None or bool(parts & self.outputs)
        return True


def stamped(record: Divergence, source: DivergenceSource, framework: str | None) -> Divergence:
    result = copy.copy(record)
    object.__setattr__(result, "reason", scrub_credentials(record.reason))
    if record.variant is not None:
        object.__setattr__(result, "variant", scrub_credentials(record.variant))
    if record.docs is not None:
        object.__setattr__(result, "docs", scrub_credentials(record.docs))
    object.__setattr__(result, "source", source)
    object.__setattr__(result, "framework", framework)
    return result


def structure_problems(owner: str, records: object) -> list[str]:
    """Problems with the container and its entries being Divergence records."""
    if not isinstance(records, tuple):
        return [f"{owner} divergences must be a tuple of Divergence, got {records!r}"]
    return [
        f"{owner} divergences entry must be a Divergence, got {r!r}" for r in records if not isinstance(r, Divergence)
    ]


def framework_divergence_problems(framework: str, records: object) -> list[str]:
    """Problems with a compute framework's records, each naming the framework; never raises."""
    problems = structure_problems(framework, records)
    if not isinstance(records, tuple):
        return problems
    for record in records:
        if not isinstance(record, Divergence):
            continue
        if record.source is not DivergenceSource.COMPUTE_FRAMEWORK:
            problems.append(f"{framework} divergence record must have source compute_framework")
        if record.framework != framework:
            problems.append(f"{framework} divergence record is stamped with another framework")
        if record.cause is not Cause.BACKEND:
            problems.append(f"{framework} divergence record must have cause BACKEND")
        if record.kind is not DivergenceKind.GAP:
            problems.append(f"{framework} divergence record must be kind GAP")
        if record.subtypes:
            problems.append(f"{framework} divergence record must not name subtypes")
        if record.outputs:
            problems.append(f"{framework} divergence record must not name outputs")
        if record.variant is not None:
            problems.append(f"{framework} divergence record must not name a variant")
        if record.name is None:
            problems.append(f"{framework} divergence record needs a name")
    return problems


def needs_universe(records: object) -> bool:
    """Whether any record names subtypes, so the subtype universe must be computed."""
    return isinstance(records, tuple) and any(isinstance(r, Divergence) and r.subtypes for r in records)


def divergence_problems(
    owner: str,
    records: object,
    universe: frozenset[str],
    output_parts: tuple[str, ...] | None,
    *,
    variants: frozenset[str] | None = None,
) -> list[str]:
    """Every problem with a divergence declaration; never raises on arbitrary input."""
    problems = structure_problems(owner, records)
    if not isinstance(records, tuple):
        return problems
    for record in records:
        if not isinstance(record, Divergence):
            continue
        outside = sorted(record.subtypes - universe)
        if outside:
            problems.append(f"{owner} divergences name {outside} outside the subtype universe")
        if output_parts is not None and ANY_OUTPUT_PART not in output_parts:
            unknown = sorted(record.outputs - set(output_parts))
            if unknown:
                problems.append(f"{owner} divergences name {unknown} outside OUTPUT_PARTS")
        if variants is not None and record.kind is DivergenceKind.VARIANT and record.variant not in variants:
            problems.append(f"{owner} divergences name variant '{record.variant}' not listed in VARIANTS")
        problems.extend(f"{owner} divergences record {p}" for p in _value_problems(record))
    return problems


def validate_divergences(
    owner: str,
    records: object,
    universe: Callable[[], frozenset[str]],
    output_parts: tuple[str, ...] | None,
    *,
    variants: frozenset[str] | None = None,
) -> None:
    """Raise TypeError for container or entry problems, else ValueError; universe is computed only if needed."""
    shape = structure_problems(owner, records)
    if shape:
        raise TypeError("; ".join(shape))
    problems = divergence_problems(
        owner, records, universe() if needs_universe(records) else frozenset(), output_parts, variants=variants
    )
    if problems:
        raise ValueError("; ".join(problems))


_FRAMEWORK_RECORD_NAMES = ["nan_is_null", *(limit.value for limit in TemporalLimit)]


def _name_rank(r: Divergence) -> int:
    if r.source is DivergenceSource.COMPUTE_FRAMEWORK and r.name in _FRAMEWORK_RECORD_NAMES:
        return _FRAMEWORK_RECORD_NAMES.index(r.name)
    return len(_FRAMEWORK_RECORD_NAMES)


def divergence_order(r: Divergence) -> tuple[Any, ...]:
    """Total deterministic sort key for stamped records."""
    return (
        list(DivergenceSource).index(r.source) if r.source else -1,
        r.framework or "",
        list(DivergenceKind).index(r.kind),
        list(Cause).index(r.cause),
        sorted(r.subtypes),
        sorted(r.outputs),
        _name_rank(r),
        r.reason,
        r.variant or "",
        r.docs or "",
        r.name or "",
    )


def divergence_dicts(records: Iterable[Divergence]) -> list[dict[str, Any]]:
    """The records in deterministic order as plain dicts."""
    return [
        {
            "source": r.source.value if r.source else None,
            "framework": r.framework,
            "kind": r.kind.value,
            "cause": r.cause.value,
            "subtypes": sorted(r.subtypes),
            "outputs": sorted(r.outputs),
            "reason": r.reason,
            "variant": r.variant,
            "docs": r.docs,
            "name": r.name,
        }
        for r in sorted(records, key=divergence_order)
    ]


def allowed_variants(options: Options) -> frozenset[str]:
    """The variant names a feature allows through its allow_variants group option."""
    label = str(DefaultOptionKeys.allow_variants)
    value = options.group.get(label)
    if value is None:
        return frozenset()
    if isinstance(value, str):
        value = (value,)
    shape = "a non-empty single-line string or a collection of them"
    if not isinstance(value, tuple | list | set | frozenset) or not all(isinstance(n, str) and n for n in value):
        raise TypeError(f"{label} must be {shape}")
    if any(_single_line_problem(label, n) for n in value):
        raise TypeError(f"{label} must be {shape}")
    return frozenset(value)

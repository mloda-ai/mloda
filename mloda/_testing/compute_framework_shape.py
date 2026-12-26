"""Shape check for a ComputeFramework: construction, is_available and the engine accessors are well formed."""

from __future__ import annotations

import inspect
from uuid import UUID

from mloda._testing.result import CheckResult
from mloda._testing.suite import assert_passed
from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.abstract_plugins.components.merge.base_merge_engine import BaseMergeEngine
from mloda.core.abstract_plugins.components.divergence import framework_divergence_problems
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass, safe_field_with_error
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.filter.filter_engine import BaseFilterEngine

__all__ = [
    "applicable_aspects",
    "assert_compute_framework_shape",
    "check_compute_framework_shape",
    "serves_asof_merge",
    "serves_column_list",
    "serves_connection",
    "serves_seed",
]

_ABSENT = object()
_ASPECT_ACCESSORS = (("filter", "filter_engine"), ("mask", "mask_engine"), ("merge", "merge_engine"))
_Read = tuple[object, str | None]


def _construct_failures(cls: type[ComputeFramework]) -> list[str]:
    first, error = safe_field_with_error(lambda: cls(), None)
    if error is not None or first is None:
        return [f"construct: {cls.__name__}() failed: {error}"]
    second, error = safe_field_with_error(lambda: cls(), None)
    if error is not None or second is None:
        return [f"construct: {cls.__name__}() failed on a second call: {error}"]
    if not isinstance(first.uuid, UUID):
        return [f"construct: {cls.__name__}().uuid is not a UUID"]
    if first.uuid == second.uuid:
        return ["construct: two instances share the same uuid"]
    given = first.uuid
    seeded, error = safe_field_with_error(lambda: cls(uuid=given), None)
    if error is not None or seeded is None:
        return [f"construct: {cls.__name__} must accept the uuid= keyword: {error}"]
    if seeded.uuid != given:
        return [f"construct: {cls.__name__} must keep the uuid= keyword value as .uuid"]
    return []


def _read_accessor(cls: type[ComputeFramework], name: str, absent_ok: bool = True) -> _Read:
    """Return (value, error); NotImplementedError reads as (_ABSENT, None) when absent_ok."""
    catching: tuple[type[Exception], ...] = (NotImplementedError,) if absent_ok else ()

    def read() -> _Read:
        if not catching:
            return getattr(cls, name)(), None
        return safe_field_with_error(lambda: getattr(cls, name)(), _ABSENT, catching)

    fallback: _Read = (_ABSENT, None)
    result, error = safe_field_with_error(read, fallback)
    if error is not None:
        return _ABSENT, error
    return result[0], None


def _engine_failure(cls: type[ComputeFramework], name: str, base: type) -> str | None:
    value, error = _read_accessor(cls, name)
    if error is not None:
        return f"{name}: raised {error}"
    if value is _ABSENT or is_nominal_subclass(value, base):
        return None
    return f"{name}: must return a type subclassing {base.__name__}, got {value!r}"


def _mask_failure(cls: type[ComputeFramework]) -> str | None:
    value, error = _read_accessor(cls, "mask_engine", absent_ok=False)
    if error is not None:
        return f"mask_engine: must return None or a BaseMaskEngine subclass, but raised {error}"
    if value is _ABSENT or value is None or is_nominal_subclass(value, BaseMaskEngine):
        return None
    return f"mask_engine: must return None or a type subclassing BaseMaskEngine, got {value!r}"


def _instance_method_failures(cls: type[ComputeFramework], names: tuple[str, ...]) -> list[str]:
    return [
        f"{name}: must be a classmethod, not an instance method"
        for name in names
        if not isinstance(inspect.getattr_static(cls, name), (classmethod, staticmethod))
    ]


def _accessor_failures(cls: type[ComputeFramework]) -> list[str]:
    names = ("expected_data_framework", "filter_engine", "mask_engine", "merge_engine")
    failures = _instance_method_failures(cls, names)
    if failures:
        return failures
    data, error = safe_field_with_error(lambda: cls.expected_data_framework(), None)
    if error is not None:
        failures.append(f"expected_data_framework: raised {error}")
    elif data is not None and not isinstance(data, type):
        failures.append(f"expected_data_framework: must return None or a type, got {data!r}")
    for failure in (
        _engine_failure(cls, "filter_engine", BaseFilterEngine),
        _engine_failure(cls, "merge_engine", BaseMergeEngine),
        _mask_failure(cls),
    ):
        if failure is not None:
            failures.append(failure)
    return failures


def _divergence_record_failures(cls: type[ComputeFramework]) -> list[str]:
    records, error = safe_field_with_error(lambda: cls.divergence_records(), None)
    if error is not None:
        return [f"divergence_records: raised {error}"]
    return [f"divergence_records: {p}" for p in framework_divergence_problems(cls.get_class_name(), records)]


def _is_available(cls: type[ComputeFramework]) -> tuple[bool, str | None]:
    value, error = safe_field_with_error(lambda: cls.is_available(), None)
    if error is not None:
        return False, f"is_available: raised {error}"
    if type(value) is not bool:
        return False, f"is_available: must return a bool, got {value!r}"
    return value, None


def applicable_aspects(cls: type[ComputeFramework]) -> tuple[str, ...]:
    """Return the subset of filter, mask, merge the framework serves; () for unavailable frameworks."""
    available, _ = _is_available(cls)
    if not available:
        return ()
    aspects: list[str] = []
    for aspect, name in _ASPECT_ACCESSORS:
        value, error = _read_accessor(cls, name)
        if error is None and value is not _ABSENT and (aspect != "mask" or value is not None):
            aspects.append(aspect)
    return tuple(aspects)


def serves_asof_merge(cls: type[ComputeFramework]) -> bool:
    """True when the framework serves merge and its engine overrides _merge_asof or, legacy, merge_asof."""
    if "merge" not in applicable_aspects(cls):
        return False
    engine, error = _read_accessor(cls, "merge_engine")
    if error is not None or not isinstance(engine, type):
        return False
    if not is_nominal_subclass(engine, BaseMergeEngine):
        return False
    legacy = any(k is not BaseMergeEngine and "merge_asof" in vars(k) for k in engine.__mro__)
    return legacy or engine._merge_asof is not BaseMergeEngine._merge_asof


def serves_connection(cls: type[ComputeFramework]) -> bool:
    """True when the framework overrides ComputeFramework._connection_matches."""
    return cls._connection_matches.__func__ is not ComputeFramework._connection_matches.__func__  # type: ignore[attr-defined]


def serves_seed(cls: type[ComputeFramework]) -> bool:
    """True when the framework overrides ComputeFramework.seed_frame."""
    return cls.seed_frame.__func__ is not ComputeFramework.seed_frame.__func__  # type: ignore[attr-defined]


def serves_column_list(cls: type[ComputeFramework]) -> bool:
    """True when the framework overrides ComputeFramework._column_list."""
    return cls._column_list.__func__ is not ComputeFramework._column_list.__func__  # type: ignore[attr-defined]


def check_compute_framework_shape(cls: type[ComputeFramework]) -> CheckResult:
    """Check construction (including uuid=), divergence records, is_available and, if available, the accessors."""
    failures = _construct_failures(cls)
    failures.extend(_divergence_record_failures(cls))
    available, failure = _is_available(cls)
    if failure is not None:
        failures.append(failure)
    if available:
        failures.extend(_accessor_failures(cls))
    return CheckResult(check="compute_framework_shape", subject=cls.__name__, failures=tuple(failures))


def assert_compute_framework_shape(cls: type[ComputeFramework]) -> None:
    """Fail the running pytest test if the compute framework shape check reports failures."""
    assert_passed(check_compute_framework_shape(cls))

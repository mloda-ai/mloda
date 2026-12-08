"""Typed host for ComputeFramework conformance suites: adapter lifecycle, frame building and result reading."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from mloda._testing.compute_framework_shape import applicable_aspects
from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.core.abstract_plugins.components.divergence import Cause, TemporalLimit
from mloda._testing.framework_adapter import FrameworkAdapter
from mloda._testing.suite import ConformanceSuite, HookError, SwitchedOffError
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.user import ParallelizationMode

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["ComputeFrameworkSuite"]


class ComputeFrameworkSuite(ConformanceSuite, suite_base=True):
    """Host sets adapter_class; a suite base sets aspect and may list required_hooks a host must override."""

    adapter_class: ClassVar[type[FrameworkAdapter]]
    aspect: ClassVar[str]
    required_hooks: ClassVar[tuple[str, ...]] = ()
    case_ids: ClassVar[frozenset[str]] = frozenset()
    unsupported_cases: ClassVar[Mapping[str, tuple[Cause, str]]] = MappingProxyType({})
    stored_as: ClassVar[Mapping[str, Any]] = MappingProxyType({})
    stored_as_case_ids: ClassVar[frozenset[str]] = frozenset()
    unsupported_error_names_column: ClassVar[bool] = True
    temporal_case_limits: ClassVar[Mapping[str, frozenset[TemporalLimit]]] = MappingProxyType({})
    """Case id to the limits the case probes; a framework declaring any one of them satisfies the case."""

    def __init_subclass__(cls, suite_base: bool = False, **kwargs: Any) -> None:
        if not suite_base:
            problems = []
            if getattr(cls, "adapter_class", None) is None:
                problems.append("a host must set adapter_class")
            missing = [name for name in cls.required_hooks if _is_unset(cls, name)]
            if missing:
                problems.append(f"a host must override: {', '.join(missing)}")
            if problems:
                raise HookError(f"{cls.__name__}: " + "; ".join(problems))
            invalid = _invalid_unsupported_cases(cls)
            if invalid:
                raise SwitchedOffError(f"{cls.__name__}: " + "; ".join(invalid))
        super().__init_subclass__(suite_base=suite_base, **kwargs)

    @pytest.fixture
    def adapter(self) -> Iterator[FrameworkAdapter]:
        instance = self.adapter_class()
        if not instance.is_available():
            pytest.skip(f"{instance.compute_framework().__name__} is not available")
        with instance:
            yield instance

    @pytest.fixture
    def framework_instance(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> ComputeFramework:
        instance = framework(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        if adapter.connection is not None:
            instance.set_framework_connection_object(adapter.connection)
        return instance

    @pytest.fixture
    def framework(self, adapter: FrameworkAdapter) -> type[ComputeFramework]:
        return self.served_framework(adapter)

    def served_framework(self, adapter: FrameworkAdapter) -> type[ComputeFramework]:
        """The adapter's framework; fails the test when the host's framework does not serve the aspect."""
        framework = adapter.compute_framework()
        if not self._serves(adapter, framework):
            pytest.fail(f"{framework.__name__} does not serve the '{self.aspect}' aspect; this host is mis-wired")
        return framework

    def _serves(self, adapter: FrameworkAdapter, framework: type[ComputeFramework]) -> bool:
        return self.aspect in applicable_aspects(framework)

    def arrow_types(self, name: str) -> Mapping[str, pa.DataType] | None:
        return None

    def frame(self, adapter: FrameworkAdapter, name: str, data: TypedTestData) -> Any:
        if adapter.capabilities.typed_columns:
            return adapter.from_typed(data, self.arrow_types(name))
        return adapter.from_typed(data)

    def duplicate_column_frame(self, adapter: FrameworkAdapter, first_type: DataType, second_type: DataType) -> Any:
        """A frame whose two columns are both named "a", typed first_type then second_type."""
        return adapter.duplicate_column_frame(first_type, second_type)

    def is_unsupported(self, case_id: str) -> bool:
        """True when the host declares the case in unsupported_cases."""
        return case_id in self.unsupported_cases

    @classmethod
    def declared_temporal_limits(cls) -> dict[str, frozenset[TemporalLimit]]:
        """Label to acceptable limits for each BACKEND unsupported case that probes a temporal limit."""
        return {
            case_id: cls.temporal_case_limits[case_id]
            for case_id, (cause, _) in cls.unsupported_cases.items()
            if cause is Cause.BACKEND and case_id in cls.temporal_case_limits
        }

    def test_declared_temporal_limits_are_gap_records(self) -> None:
        """Every declared BACKEND temporal case or false holds flag needs a matching gap record on the framework."""
        declared = self.declared_temporal_limits()
        if not declared:
            return
        framework = self.adapter_class().compute_framework()
        published = {r.name for r in framework.divergence_records()}
        missing = [
            f"{label} needs one of {', '.join(f'TemporalLimit.{limit.name}' for limit in sorted(limits, key=lambda x: x.name))}"
            for label, limits in declared.items()
            if not {limit.value for limit in limits} & published
        ]
        assert not missing, "; ".join(missing) + f"; return one from {framework.get_class_name()}.temporal_limits()"

    @classmethod
    def unsupported_error_types(cls) -> tuple[type[BaseException], ...]:
        """The errors a declared temporal case must raise; override when the host raises another type."""
        return (TimeValueError,)

    @contextmanager
    def declared_error(self, case_id: str, column: str | None = None) -> Iterator[pytest.ExceptionInfo[BaseException]]:
        """Assert the block raises the host's unsupported error, naming column when the host's errors do."""
        with pytest.raises(self.unsupported_error_types()) as info:
            yield info
        if column is not None and self.unsupported_error_names_column:
            assert column in str(info.value), f"{case_id}: the error does not name {column!r}: {info.value}"

    def skip_unsupported_case(self, case_id: str) -> None:
        """Skip a declared non-temporal case with the host's reason; temporal cases assert stored_as or the error."""
        entry = self.unsupported_cases.get(case_id)
        if entry is not None:
            pytest.skip(f"{entry[0].name}: {entry[1]}")

    def column_values(self, adapter: FrameworkAdapter, result: Any, column: str) -> list[Any]:
        return adapter.column_values(result, column)

    def rows(self, adapter: FrameworkAdapter, result: Any) -> list[dict[str, Any]]:
        return adapter.rows(result)

    def row_count(self, adapter: FrameworkAdapter, result: Any) -> int:
        return adapter.row_count(result)


def _invalid_unsupported_cases(cls: type[ComputeFrameworkSuite]) -> list[str]:
    cases = cls.unsupported_cases
    if not isinstance(cases, Mapping):
        return [f"unsupported_cases must be a mapping of case id to (Cause, reason), got {cases!r}"]
    problems = []
    for case_id, entry in cases.items():
        if case_id not in cls.case_ids:
            problems.append(f"unsupported_cases key '{case_id}' is not a case of this suite")
        elif not (
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], Cause)
            and isinstance(entry[1], str)
            and entry[1]
        ):
            problems.append(f"unsupported_cases['{case_id}'] must be (Cause, reason), got {entry!r}")
    stored = cls.stored_as
    if not isinstance(stored, Mapping):
        problems.append(f"stored_as must be a mapping of case id to the stored value, got {stored!r}")
    else:
        for case_id in stored:
            if case_id not in cases:
                problems.append(f"stored_as key '{case_id}' is not declared in unsupported_cases")
            elif case_id not in cls.stored_as_case_ids:
                problems.append(f"stored_as key '{case_id}' is not a case this suite reads stored_as for")
    return problems


def _is_unset(cls: type, name: str) -> bool:
    for base in cls.__mro__:
        if name in base.__dict__:
            return bool(base.__dict__.get("_suite_base", False))
    return True

"""check_compute_framework_shape: a conforming framework passes, each broken one fails only its own check."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from collections.abc import Callable
from typing import Any
from uuid import UUID

import pytest

from mloda._testing.compute_framework_shape import (
    applicable_aspects,
    assert_compute_framework_shape,
    check_compute_framework_shape,
    serves_asof_merge,
    serves_column_list,
    serves_connection,
    serves_seed,
)
from mloda.core.abstract_plugins.components.merge.base_merge_engine import BaseMergeEngine
from mloda.core.abstract_plugins.components.utils import get_all_subclasses
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.filter.filter_engine import BaseFilterEngine
from mloda.user import PluginLoader

Factory = Callable[[], type[ComputeFramework]]


def make_empty() -> type[ComputeFramework]:
    class CfShapeEmpty(ComputeFramework):
        pass

    return CfShapeEmpty


def make_unavailable() -> type[ComputeFramework]:
    class CfShapeUnavailable(ComputeFramework):
        @staticmethod
        def is_available() -> bool:
            return False

        @classmethod
        def filter_engine(cls) -> Any:
            raise ImportError("optional dependency missing")

    return CfShapeUnavailable


def make_init_needs_argument() -> type[ComputeFramework]:
    class CfShapeNeedsArg(ComputeFramework):
        def __init__(self, required: int) -> None:
            super().__init__()

    return CfShapeNeedsArg


def make_init_ignores_uuid() -> type[ComputeFramework]:
    class CfShapeIgnoresUuid(ComputeFramework):
        def __init__(self, uuid: UUID | None = None) -> None:
            super().__init__()

    return CfShapeIgnoresUuid


def make_is_available_not_bool() -> type[ComputeFramework]:
    class CfShapeAvailStr(ComputeFramework):
        @staticmethod
        def is_available() -> Any:
            return "yes"

    return CfShapeAvailStr


def make_expected_data_framework_bad() -> type[ComputeFramework]:
    class CfShapeBadData(ComputeFramework):
        @classmethod
        def expected_data_framework(cls) -> Any:
            return 3

    return CfShapeBadData


def make_filter_engine_not_a_class() -> type[ComputeFramework]:
    class CfShapeBadFilter(ComputeFramework):
        @classmethod
        def filter_engine(cls) -> Any:
            return int

    return CfShapeBadFilter


def make_merge_engine_raises() -> type[ComputeFramework]:
    class CfShapeBadMerge(ComputeFramework):
        @classmethod
        def merge_engine(cls) -> Any:
            raise ValueError("boom")

    return CfShapeBadMerge


def make_mask_engine_bad() -> type[ComputeFramework]:
    class CfShapeBadMask(ComputeFramework):
        @classmethod
        def mask_engine(cls) -> Any:
            return object()

    return CfShapeBadMask


def make_uuid_not_a_uuid() -> type[ComputeFramework]:
    class CfShapeStrUuid(ComputeFramework):
        def __init__(self, uuid: UUID | None = None) -> None:
            super().__init__()
            self.uuid: Any = "not-a-uuid"

    return CfShapeStrUuid


def make_constant_uuid() -> type[ComputeFramework]:
    pinned = UUID("12345678-1234-5678-1234-567812345678")

    class CfShapeConstUuid(ComputeFramework):
        def __init__(self, uuid: UUID | None = None) -> None:
            super().__init__()
            self.uuid = pinned if uuid is None else uuid

    return CfShapeConstUuid


def make_mask_engine_not_implemented() -> type[ComputeFramework]:
    class CfShapeMaskNotImpl(ComputeFramework):
        @classmethod
        def mask_engine(cls) -> Any:
            raise NotImplementedError("no mask")

    return CfShapeMaskNotImpl


def make_filter_engine_instance_method() -> type[ComputeFramework]:
    class CfShapeInstanceFilter(ComputeFramework):
        def filter_engine(self) -> Any:  # type: ignore[override]
            return BaseFilterEngine

    return CfShapeInstanceFilter


def make_divergence_records_not_a_tuple() -> type[ComputeFramework]:
    class CfShapeRecordsList(ComputeFramework):
        @classmethod
        def divergence_records(cls) -> Any:
            return []

    return CfShapeRecordsList


def make_divergence_record_wrong_source() -> type[ComputeFramework]:
    from mloda.core.abstract_plugins.components.divergence import Divergence, DivergenceKind, DivergenceSource, stamped
    from mloda.provider import Cause

    class CfShapeRecordSource(ComputeFramework):
        @classmethod
        def divergence_records(cls) -> Any:
            record = Divergence(kind=DivergenceKind.GAP, cause=Cause.BACKEND, name="nan_is_null", reason="r")
            return (stamped(record, DivergenceSource.IMPLEMENTATION, cls.get_class_name()),)

    return CfShapeRecordSource


def make_divergence_records_raises() -> type[ComputeFramework]:
    class CfShapeRecordsRaise(ComputeFramework):
        @classmethod
        def divergence_records(cls) -> Any:
            raise ValueError("boom")

    return CfShapeRecordsRaise


def make_temporal_limit_key_not_a_limit() -> type[ComputeFramework]:
    class CfShapeBadLimitKey(ComputeFramework):
        @classmethod
        def temporal_limits(cls) -> Any:
            return {"nanosecond_range": "r"}

    return CfShapeBadLimitKey


def make_temporal_limits_not_a_mapping() -> type[ComputeFramework]:
    class CfShapeLimitsList(ComputeFramework):
        @classmethod
        def temporal_limits(cls) -> Any:
            return ["nanosecond_range"]

    return CfShapeLimitsList


def test_empty_framework_passes_with_no_aspects() -> None:
    cls = make_empty()
    result = check_compute_framework_shape(cls)
    assert result.check == "compute_framework_shape"
    assert result.subject == "CfShapeEmpty"
    assert result.failures == ()
    assert applicable_aspects(cls) == ()


def test_unavailable_framework_passes_and_is_not_probed() -> None:
    cls = make_unavailable()
    assert check_compute_framework_shape(cls).failures == ()
    assert applicable_aspects(cls) == ()


# (module, class name, dependency to importorskip, expected aspects)
BUILT_INS = [
    ("mloda.user.python_dict", "PythonDictFramework", None, ("filter", "mask", "merge")),
    ("mloda.user.pyarrow", "PyArrowTable", "pyarrow", ("filter", "mask", "merge")),
    ("mloda.user.pandas", "PandasDataFrame", "pandas", ("filter", "mask", "merge")),
    ("mloda.user.polars", "PolarsDataFrame", "polars", ("filter", "mask", "merge")),
    ("mloda.user.polars", "PolarsLazyDataFrame", "polars", ("filter", "mask", "merge")),
    ("mloda.user.duckdb", "DuckDBFramework", "duckdb", ("filter", "mask", "merge")),
    ("mloda.user.sqlite", "SqliteFramework", "pyarrow", ("filter", "mask", "merge")),
    ("mloda.user.iceberg", "IcebergFramework", "pyiceberg", ("filter",)),
]


@pytest.mark.parametrize(("module", "name", "dependency", "aspects"), BUILT_INS, ids=[b[1] for b in BUILT_INS])
def test_built_in_framework_passes(module: str, name: str, dependency: str | None, aspects: tuple[str, ...]) -> None:
    if dependency is not None:
        pytest.importorskip(dependency)
    cls = getattr(importlib.import_module(module), name)
    if not cls.is_available():
        pytest.skip(f"{name} is not available")
    assert check_compute_framework_shape(cls).failures == ()
    assert applicable_aspects(cls) == aspects


# Checked by tests/test_plugins/compute_framework/base_implementations/spark/test_spark_framework_shape.py
_SPARK_SHAPE_TESTED = {"SparkFramework"}


def test_every_built_in_framework_is_shape_tested_and_none_is_stale() -> None:
    PluginLoader.all()
    discovered = {
        cls.__name__
        for cls in get_all_subclasses(ComputeFramework)
        if cls.__module__.startswith("mloda_plugins.") and not inspect.isabstract(cls)
    }
    available_listed = {b[1] for b in BUILT_INS if b[2] is None or importlib.util.find_spec(b[2]) is not None}
    listed = {b[1] for b in BUILT_INS}
    assert sorted(discovered - listed - _SPARK_SHAPE_TESTED) == []
    assert sorted((available_listed | _SPARK_SHAPE_TESTED) - discovered) == []


SERVES_CONNECTION = [
    ("mloda.user.python_dict", "PythonDictFramework", None, False),
    ("mloda.user.pyarrow", "PyArrowTable", "pyarrow", False),
    ("mloda.user.pandas", "PandasDataFrame", "pandas", False),
    ("mloda.user.polars", "PolarsDataFrame", "polars", False),
    ("mloda.user.polars", "PolarsLazyDataFrame", "polars", False),
    ("mloda.user.duckdb", "DuckDBFramework", "duckdb", True),
    ("mloda.user.sqlite", "SqliteFramework", "pyarrow", True),
    ("mloda.user.spark", "SparkFramework", "pyspark", True),
    ("mloda.user.iceberg", "IcebergFramework", "pyiceberg", True),
]


@pytest.mark.parametrize(
    ("module", "name", "dependency", "expected"), SERVES_CONNECTION, ids=[b[1] for b in SERVES_CONNECTION]
)
def test_serves_connection_pins_the_built_in_frameworks(
    module: str, name: str, dependency: str | None, expected: bool
) -> None:
    if dependency is not None:
        pytest.importorskip(dependency)
    assert serves_connection(getattr(importlib.import_module(module), name)) is expected


def test_serves_connection_requires_an_overridden_connection_matches() -> None:
    class CfConnectionPlain(ComputeFramework):
        pass

    class CfConnectionOwn(ComputeFramework):
        @classmethod
        def _connection_matches(cls, conn: Any) -> bool:
            return True

    assert serves_connection(CfConnectionPlain) is False
    assert serves_connection(CfConnectionOwn) is True


# (module, class name, serves_seed, serves_column_list)
SERVES_FRAME_HOOKS = [
    ("mloda.user.python_dict", "PythonDictFramework", True, False),
    ("mloda.user.pyarrow", "PyArrowTable", True, True),
    ("mloda.user.pandas", "PandasDataFrame", True, True),
    ("mloda.user.polars", "PolarsDataFrame", True, False),
    ("mloda.user.polars", "PolarsLazyDataFrame", True, False),
    ("mloda.user.duckdb", "DuckDBFramework", True, True),
    ("mloda.user.sqlite", "SqliteFramework", True, True),
    ("mloda.user.spark", "SparkFramework", True, True),
    ("mloda.user.iceberg", "IcebergFramework", True, True),
]


@pytest.mark.parametrize(
    ("module", "name", "seed", "column_list"), SERVES_FRAME_HOOKS, ids=[b[1] for b in SERVES_FRAME_HOOKS]
)
def test_serves_seed_and_column_list_pin_the_built_in_frameworks(
    module: str, name: str, seed: bool, column_list: bool
) -> None:
    cls = getattr(importlib.import_module(module), name)
    assert serves_seed(cls) is seed
    assert serves_column_list(cls) is column_list


@pytest.mark.parametrize(
    ("serves", "hook"),
    [(serves_seed, "seed_frame"), (serves_column_list, "_column_list")],
    ids=["seed", "column_list"],
)
def test_serves_requires_an_overridden_hook(serves: Callable[[type[ComputeFramework]], bool], hook: str) -> None:
    class CfHookPlain(ComputeFramework):
        pass

    class CfHookOwn(CfHookPlain):
        pass

    setattr(CfHookOwn, hook, classmethod(lambda cls, data: None))

    assert serves(CfHookPlain) is False
    assert serves(CfHookOwn) is True


@pytest.mark.parametrize(
    ("make", "prefix", "message"),
    [
        (make_init_needs_argument, "construct:", "required"),
        (make_init_ignores_uuid, "construct:", "uuid"),
        (make_is_available_not_bool, "is_available:", "bool"),
        (make_expected_data_framework_bad, "expected_data_framework:", "type"),
        (make_filter_engine_not_a_class, "filter_engine:", "BaseFilterEngine"),
        (make_merge_engine_raises, "merge_engine:", "boom"),
        (make_mask_engine_bad, "mask_engine:", "BaseMaskEngine"),
        (make_uuid_not_a_uuid, "construct:", "UUID"),
        (make_constant_uuid, "construct:", "share"),
        (make_mask_engine_not_implemented, "mask_engine:", "None or"),
        (make_filter_engine_instance_method, "filter_engine:", "classmethod"),
        (make_divergence_records_not_a_tuple, "divergence_records:", "CfShapeRecordsList"),
        (make_divergence_record_wrong_source, "divergence_records:", "CfShapeRecordSource"),
        (make_divergence_records_raises, "divergence_records: raised", "boom"),
        (make_temporal_limit_key_not_a_limit, "divergence_records: raised", "CfShapeBadLimitKey"),
        (make_temporal_limits_not_a_mapping, "divergence_records: raised", "CfShapeLimitsList"),
    ],
)
def test_broken_framework_fails_only_its_check(make: Factory, prefix: str, message: str) -> None:
    result = check_compute_framework_shape(make())
    assert len(result.failures) == 1, result.failures
    assert result.failures[0].startswith(prefix), result.failures
    assert message in result.failures[0], result.failures


def test_assert_passes_silently_for_conforming_framework() -> None:
    assert_compute_framework_shape(make_empty())


def test_assert_raises_pytest_failure_for_broken_framework() -> None:
    with pytest.raises(pytest.fail.Exception) as excinfo:
        assert_compute_framework_shape(make_init_ignores_uuid())
    assert "construct:" in str(excinfo.value)


def _framework_with_merge(engine: type[BaseMergeEngine] | None, available: bool = True) -> type[ComputeFramework]:
    class CfAsofStub(ComputeFramework):
        @staticmethod
        def is_available() -> bool:
            return available

        @classmethod
        def merge_engine(cls) -> Any:
            if engine is None:
                raise NotImplementedError("no merge")
            return engine

    return CfAsofStub


class _EngineWithAsof(BaseMergeEngine):
    def _merge_asof(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class _EngineWithoutAsof(BaseMergeEngine):
    pass


class _EngineWithLegacyAsof(BaseMergeEngine):
    def merge_asof(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        raise NotImplementedError


def test_serves_asof_merge_serves_a_legacy_merge_asof_override() -> None:
    assert serves_asof_merge(_framework_with_merge(_EngineWithLegacyAsof)) is True


def test_serves_asof_merge_requires_an_overridden_underscore_merge_asof() -> None:
    assert serves_asof_merge(_framework_with_merge(_EngineWithAsof)) is True
    assert serves_asof_merge(_framework_with_merge(_EngineWithoutAsof)) is False


def test_serves_asof_merge_false_without_merge_or_when_unavailable() -> None:
    assert serves_asof_merge(_framework_with_merge(None)) is False
    assert serves_asof_merge(_framework_with_merge(_EngineWithAsof, available=False)) is False

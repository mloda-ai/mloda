"""Lock-file I/O for write_plan_lock and check_plan_lock, driven by hand-built PlanSteps."""

import collections
import dataclasses
import datetime
import enum
import gc
import hashlib
import importlib.util
import json
import sys
import types
import warnings
import uuid
import weakref
from pathlib import Path
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from mloda.core.api.plan_lock import PLAN_LOCK_FORMAT, _build, _lock_text
from mloda.steward import (
    PlanLockContractVersionWarning,
    PlanLockMismatchError,
    PlanStep,
    check_plan_lock,
    plan_content_hash,
    plan_structure_hash,
    write_plan_lock,
)
from mloda.core.abstract_plugins.components.credential import RegisteredCredential
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.divergence import DivergenceSource, stamped
from mloda.provider import (
    BaseFeatureGroupVersion,
    Cause,
    ComputeFramework,
    Divergence,
    DivergenceKind,
    DataCreatorFeatureGroup,
    FeatureGroup,
    FeatureSet,
    Implementation,
    credential_handle_spec,
    property_spec,
)
from tests.helpers.credential_handle_stubs import ChsTwoHandleFG
from tests.helpers.bound_credential_cases import bound_case
from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
import importlib.metadata
from collections.abc import Iterator

from mloda.core.abstract_plugins.components import base_feature_group_version
from mloda.core.abstract_plugins.components.code_closure import closure_parts, dependency_entry
from mloda.user import Feature, Options, PluginCollector, mloda
from mloda.provider import ApiDataFG
from tests.test_core.test_api.test_prepare_run import PrepareRunApiFeature
from tests.test_core.test_artifacts.test_artifact_prepare_run import PrepareRunArtifactFeature
from tests.mixins.neutral_csv_source import neutral_csv_group
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
    toy_dac,
)
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_worker_implementation import ToyWorkerFG
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_worker_implementation_impl import (
    ToyWorkerPythonDict,
)
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import ToySourceBase
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup


class _MainLike:
    """Plain class posing as one defined in a script."""

    @classmethod
    def nan_is_null(cls) -> bool:
        return False


_MainLike.__module__ = "__main__"


def _inert_group() -> type[ToySourceBase]:
    """A fresh source group with no claim routes; one per test, so a leaked implementation cannot clash."""

    class _LockInertFG(ToySourceBase):
        pass

    return _LockInertFG


_MAIN_GROUP = cast("type[FeatureGroup]", _MainLike)


def _compute_step(**overrides: object) -> PlanStep:
    step = PlanStep(
        step_kind="compute",
        feature_names=("lock_io_value",),
        feature_group=AggregatedFeatureGroup,
        compute_framework=PandasDataFrame,
        source_feature_group=None,
        source_compute_framework=None,
        requested_feature_names=("lock_io_value",),
    )
    return dataclasses.replace(step, **overrides)  # type: ignore[arg-type]


def _join_step(**overrides: object) -> PlanStep:
    step = PlanStep(
        step_kind="join",
        feature_names=(),
        feature_group=AggregatedFeatureGroup,
        compute_framework=PandasDataFrame,
        source_feature_group=AggregatedFeatureGroup,
        source_compute_framework=PyArrowTable,
        join_type="inner",
        join_destination_side="left",
    )
    return dataclasses.replace(step, **overrides)  # type: ignore[arg-type]


def _transform_step() -> PlanStep:
    return PlanStep(
        step_kind="transform",
        feature_names=(),
        feature_group=AggregatedFeatureGroup,
        compute_framework=PandasDataFrame,
        source_feature_group=AggregatedFeatureGroup,
        source_compute_framework=PyArrowTable,
    )


def _plan() -> list[PlanStep]:
    return [_compute_step(), _join_step(), _transform_step()]


def test_missing_file_raises_with_path_hint_and_content_and_creates_nothing(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    plan = _plan()

    with pytest.raises(PlanLockMismatchError) as excinfo:
        check_plan_lock(plan, lock)

    message = str(excinfo.value)
    assert str(lock) in message
    assert "write_plan_lock" in message
    assert _lock_text(plan) in message
    assert not lock.exists()


def test_written_text_is_canonical_json_and_passes_check(tmp_path: Path) -> None:
    lock = tmp_path / "a" / "b" / "plan.lock"
    plan = _plan()

    write_plan_lock(plan, lock)

    assert b"\r" not in lock.read_bytes()
    text = lock.read_text(encoding="utf-8")
    content = json.loads(text)
    assert text == json.dumps(content, sort_keys=True, indent=2) + "\n"
    assert content["format"] == PLAN_LOCK_FORMAT == 11
    assert set(content) == {"format", "requested_features", "compute", "joins", "transforms"}
    assert content["requested_features"] == ["lock_io_value"]
    assert set(content["compute"][0]) == {
        "leaves_connection",
        "feature_names",
        "feature_group",
        "compute_framework",
        "compute_framework_reason",
        "specialized_from",
        "result_framework",
        "input_feature_edges",
        "implementation",
        "implementation_hash",
        "implementation_specialized_from",
    }
    assert set(content["joins"][0]) == {
        "left_feature_group",
        "right_feature_group",
        "join_type",
        "compute_framework",
        "source_compute_framework",
        "destination_side",
        "join_keys",
    }
    assert set(content["transforms"][0]) == {
        "feature_group",
        "from_compute_framework",
        "to_compute_framework",
        "leaves_connection",
        "potential_nan_null_loss",
    }
    assert text == _lock_text(plan)
    check_plan_lock(plan, lock)


def test_the_result_framework_is_recorded_per_compute_record_and_a_changed_one_fails_check(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    write_plan_lock([_compute_step(result_framework=PyArrowTable)], lock)

    recorded = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]["result_framework"]
    assert recorded == f"{PyArrowTable.__module__}:{PyArrowTable.__qualname__}"
    with pytest.raises(PlanLockMismatchError):
        check_plan_lock([_compute_step(result_framework=PandasDataFrame)], lock)


def test_write_refuses_a_main_module_result_framework_and_writes_nothing(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"

    with pytest.raises(ValueError, match="__main__"):
        write_plan_lock([_compute_step(result_framework=cast("type[ComputeFramework]", _MainLike))], lock)

    assert not lock.exists()


def test_the_compute_reason_is_recorded_and_a_changed_reason_fails_check(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    write_plan_lock([_compute_step(compute_framework_reason="pinned")], lock)

    assert json.loads(lock.read_text(encoding="utf-8"))["compute"][0]["compute_framework_reason"] == "pinned"
    with pytest.raises(PlanLockMismatchError):
        check_plan_lock([_compute_step(compute_framework_reason="default order")], lock)


def _impl_path(impl: type[Implementation[Any]]) -> str:
    return f"{impl.__module__}:{impl.__qualname__}"


def _impl_step(
    impl: type[Implementation[Any]], implementation_hash: str | None = "h1", **overrides: object
) -> PlanStep:
    return _compute_step(implementation=impl, implementation_hash=implementation_hash, **overrides)


def test_the_implementation_fields_are_recorded_and_each_change_fails_check(
    tmp_path: Path, make_implementation: Callable[..., type[Implementation[Any]]]
) -> None:
    group = _inert_group()
    first = make_implementation(group, PythonDictFramework, name="LockImplB")
    second = make_implementation(group, PythonDictFramework, base=first, name="LockImplA")
    lock = tmp_path / "plan.lock"
    write_plan_lock([_impl_step(second, implementation_specialized_from=(first, second))], lock)

    record = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]
    assert record["implementation"] == _impl_path(second)
    assert record["implementation_hash"] == "h1"
    assert record["implementation_specialized_from"] == sorted([_impl_path(first), _impl_path(second)])
    for changed in (
        _impl_step(first, implementation_specialized_from=(first, second)),
        _impl_step(second, "h2", implementation_specialized_from=(first, second)),
        _impl_step(second, implementation_specialized_from=(first,)),
    ):
        with pytest.raises(PlanLockMismatchError):
            check_plan_lock([changed], lock)


def test_a_step_without_an_implementation_records_nulls(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    write_plan_lock([_compute_step(implementation_hash="ignored")], lock)

    record = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]
    assert record["implementation"] is None
    assert record["implementation_hash"] is None
    assert record["implementation_specialized_from"] == []
    assert "feature_group_hash" not in record


def _explain_compute_step(group: type[FeatureGroup]) -> PlanStep:
    steps = mloda.explain(
        ["toyfmt_ld"],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({group}),
        data_access_collection=toy_dac(h1={"toyfmt_ld": [1, 2]}),
    )
    compute = [step for step in steps if step.step_kind == "compute"]
    assert len(compute) == 1
    return compute[0]


def _dependency_free_hash(impl: type[Implementation[Any]]) -> str:
    parts = closure_parts(impl, include_dependencies=False)
    return hashlib.sha256("\n".join(sorted(parts)).encode("utf-8")).hexdigest()


@pytest.mark.parametrize("served", [True, False])
def test_explain_writes_the_serving_implementation_and_its_dependency_free_hash_or_neutral(
    tmp_path: Path, served: bool
) -> None:
    group = ToyWorkerFG if served else neutral_csv_group(tmp_path / "n.csv")
    lock = tmp_path / "plan.lock"
    steps = [_explain_compute_step(group)]

    write_plan_lock(steps, lock)

    record = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]
    if served:
        assert record["implementation"] == _impl_path(ToyWorkerPythonDict)
        assert record["implementation_hash"] == _dependency_free_hash(ToyWorkerPythonDict)
        assert "feature_group_hash" not in record
    else:
        assert record["implementation"] == "neutral"
        assert record["implementation_hash"] is None
        assert record["feature_group_hash"] == BaseFeatureGroupVersion.first_party_hash(group)
    check_plan_lock(steps, lock)


def test_an_operation_group_step_round_trips_its_serving_implementation(tmp_path: Path) -> None:
    toy = importlib.import_module(
        "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
    )
    lock = tmp_path / "plan.lock"
    steps = mloda.explain(
        [Feature(toy.OPTOY_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework="PyArrowTable")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyFG}),
    )

    write_plan_lock(steps, lock)

    record = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]
    assert record["implementation"] == _impl_path(toy.OpToyPyArrow)
    assert record["implementation_hash"] == _dependency_free_hash(toy.OpToyPyArrow)
    assert "feature_group_hash" not in record
    check_plan_lock(steps, lock)


def test_a_subclass_group_step_round_trips_its_own_group_hash(tmp_path: Path) -> None:
    toy = importlib.import_module(
        "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
    )
    lock = tmp_path / "plan.lock"
    steps = mloda.explain(
        [Feature(toy.OPTOY_CHILD_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework="PyArrowTable")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyChildFG}),
    )

    write_plan_lock(steps, lock)

    record = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]
    assert record["feature_group_hash"] == BaseFeatureGroupVersion.first_party_hash(toy.OpToyChildFG)
    check_plan_lock(steps, lock)


def test_an_unavailable_group_hash_is_written_as_is(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    steps = [_compute_step(feature_group_hash="unavailable")]

    write_plan_lock(steps, lock)

    assert json.loads(lock.read_text(encoding="utf-8"))["compute"][0]["feature_group_hash"] == "unavailable"
    check_plan_lock(steps, lock)


@pytest.fixture
def pyarrow_version_bump(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Returns bump(version): report that version for pyarrow and drop every cached dependency and hash entry."""
    real_version = importlib.metadata.version

    def reset() -> None:
        dependency_entry.cache_clear()
        base_feature_group_version._implementation_hash_cache.clear()

    def bump(version: str) -> None:
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda name: version if name == "pyarrow" else real_version(name),
        )
        reset()

    yield bump
    monkeypatch.undo()
    reset()


def test_a_dependency_version_change_moves_the_implementation_version_but_not_the_lock_hash(
    tmp_path: Path, pyarrow_version_bump: Callable[[str], None]
) -> None:
    lock = tmp_path / "plan.lock"
    before = _explain_compute_step(ToyWorkerFG)
    write_plan_lock([before], lock)

    pyarrow_version_bump("0.0.1-bumped")
    after = _explain_compute_step(ToyWorkerFG)

    assert before.implementation_version != after.implementation_version
    assert before.implementation_hash == after.implementation_hash == _dependency_free_hash(ToyWorkerPythonDict)
    check_plan_lock([after], lock)


_IMPL_MODULE = "lock_edit_impl_module"
# A subscription is cached by typing and would pin the group past the purge.
_IMPL_SRC = """\
from mloda.core.abstract_plugins.implementation import Implementation
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import ToySourceBase


class LockEditGroup(ToySourceBase):
    pass


class LockEditSubGroup(LockEditGroup):
    unused_value = {sub_value}


class LockEditNeutralGroup(ToySourceBase):
    unused_value = {sub_value}


def helper() -> int:
    return {value}


class LockEditImpl(Implementation):
    feature_group = LockEditGroup
    compute_framework = PythonDictFramework

    @classmethod
    def calculate(cls, serving, data, features, framework):
        return helper()
"""


def _load_impl(
    directory: Path, value: int, monkeypatch: pytest.MonkeyPatch, sub_value: int | None = None
) -> type[Implementation[Any]]:
    """Load LockEditImpl from a file in directory under one fixed module name, so only the body differs."""
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / f"{_IMPL_MODULE}.py"
    source.write_text(
        _IMPL_SRC.format(value=value, sub_value=value if sub_value is None else sub_value), encoding="utf-8"
    )
    spec = importlib.util.spec_from_file_location(_IMPL_MODULE, source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _IMPL_MODULE, module)
    spec.loader.exec_module(module)
    return cast("type[Implementation[Any]]", module.LockEditImpl)


def test_a_loaded_impl_group_is_reclaimed_once_its_module_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    impl = _load_impl(tmp_path, 1, monkeypatch)
    ref = weakref.ref(sys.modules[_IMPL_MODULE].LockEditGroup)
    assert ref() is not None

    del impl
    del sys.modules[_IMPL_MODULE]
    gc.collect()  # the weakref assert below needs the class cycle actually collected

    assert ref() is None, "the Implementation[...] subscription must not pin the group after the module is dropped"


@pytest.mark.parametrize("neutral", [False, True])
def test_an_edited_subclass_group_body_fails_check_while_the_implementation_hash_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, neutral: bool
) -> None:
    def step_for(directory: Path, value: int) -> PlanStep:
        impl = _load_impl(directory, 1, monkeypatch, sub_value=value)
        if neutral:
            group = cast("type[FeatureGroup]", sys.modules[_IMPL_MODULE].LockEditNeutralGroup)
            return _compute_step(
                implementation=None,
                _neutral=True,
                feature_group=group,
                feature_group_hash=BaseFeatureGroupVersion.first_party_hash(group),
            )
        sub = cast("type[FeatureGroup]", sys.modules[_IMPL_MODULE].LockEditSubGroup)
        return _impl_step(
            impl,
            BaseFeatureGroupVersion.first_party_hash(impl),
            feature_group=sub,
            feature_group_hash=BaseFeatureGroupVersion.first_party_hash(sub),
        )

    before = step_for(tmp_path / "before", 1)
    lock = tmp_path / "plan.lock"
    write_plan_lock([before], lock)
    check_plan_lock([before], lock)

    after = step_for(tmp_path / "after", 2)

    assert after.implementation_hash == before.implementation_hash
    assert after.feature_group_hash != before.feature_group_hash
    with pytest.raises(PlanLockMismatchError, match="feature_group_hash"):
        check_plan_lock([after], lock)


def test_an_edited_implementation_body_fails_check_while_the_class_path_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _load_impl(tmp_path / "before", 1, monkeypatch)
    before_hash = BaseFeatureGroupVersion.implementation_hash(before)
    before_path = _impl_path(before)
    lock = tmp_path / "plan.lock"
    write_plan_lock([_impl_step(before, before_hash)], lock)
    check_plan_lock([_impl_step(before, before_hash)], lock)
    assert json.loads(lock.read_text(encoding="utf-8"))["compute"][0]["implementation_hash"] == before_hash

    after = _load_impl(tmp_path / "after", 2, monkeypatch)
    after_hash = BaseFeatureGroupVersion.implementation_hash(after)

    assert _impl_path(after) == before_path
    assert after_hash != before_hash
    with pytest.raises(PlanLockMismatchError, match="implementation_hash"):
        check_plan_lock([_impl_step(after, after_hash)], lock)


@pytest.mark.parametrize("where", ["implementation", "implementation_specialized_from"])
def test_write_refuses_a_main_module_implementation_and_writes_nothing(
    tmp_path: Path, where: str, make_implementation: Callable[..., type[Implementation[Any]]]
) -> None:
    lock = tmp_path / "plan.lock"
    main_impl = cast("type[Implementation[Any]]", _MainLike)
    impl = make_implementation(_inert_group(), PythonDictFramework, name="LockMainImpl")
    step = (
        _impl_step(main_impl)
        if where == "implementation"
        else _impl_step(impl, implementation_specialized_from=(main_impl,))
    )

    with pytest.raises(ValueError, match="__main__"):
        write_plan_lock([step], lock)

    assert not lock.exists()


def test_write_refuses_an_unavailable_implementation_hash_naming_the_class(
    tmp_path: Path, make_implementation: Callable[..., type[Implementation[Any]]]
) -> None:
    lock = tmp_path / "plan.lock"
    impl = make_implementation(_inert_group(), PythonDictFramework, name="LockUnhashableImpl")

    with pytest.raises(ValueError, match="unavailable") as excinfo:
        write_plan_lock([_impl_step(impl, "unavailable")], lock)

    assert "LockUnhashableImpl" in str(excinfo.value)
    assert not lock.exists()


def test_plan_hashes_change_with_the_implementation_fields(
    make_implementation: Callable[..., type[Implementation[Any]]],
) -> None:
    group = _inert_group()
    first = make_implementation(group, PythonDictFramework, name="LockHashImplA")
    second = make_implementation(group, PythonDictFramework, base=first, name="LockHashImplB")
    base = [_impl_step(first, feature_group_hash="g1")]

    for changed in (
        [_impl_step(second, feature_group_hash="g1")],
        [_impl_step(first, "h2", feature_group_hash="g1")],
        [_impl_step(first, implementation_specialized_from=(second,), feature_group_hash="g1")],
        [_impl_step(first, feature_group_hash="g2")],
    ):
        assert plan_structure_hash(changed) != plan_structure_hash(base)
        assert plan_content_hash(changed) != plan_content_hash(base)


def test_a_lock_with_an_edited_format_version_fails_check(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    plan = _plan()
    write_plan_lock(plan, lock)
    content = json.loads(lock.read_text(encoding="utf-8"))
    content["format"] = PLAN_LOCK_FORMAT + 1
    lock.write_text(json.dumps(content, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(PlanLockMismatchError, match="format"):
        check_plan_lock(plan, lock)


def test_a_format_10_lock_fails_check_with_a_diff_naming_the_format(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    plan = _plan()
    write_plan_lock(plan, lock)
    content = json.loads(lock.read_text(encoding="utf-8"))
    content["format"] = PLAN_LOCK_FORMAT - 1
    assert content["format"] == 10
    lock.write_text(json.dumps(content, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    with pytest.raises(PlanLockMismatchError) as caught:
        check_plan_lock(plan, lock)

    lines = str(caught.value).splitlines()
    assert any(ln.startswith("-") and '"format": 10' in ln for ln in lines)
    assert any(ln.startswith("+") and '"format": 11' in ln for ln in lines)


def test_a_differing_plan_raises_with_a_unified_diff_and_leaves_the_file_alone(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    write_plan_lock(_plan(), lock)
    before = lock.read_text(encoding="utf-8")

    with pytest.raises(PlanLockMismatchError) as excinfo:
        check_plan_lock([_compute_step(compute_framework=PyArrowTable)], lock)

    lines = str(excinfo.value).splitlines()
    assert any(line.startswith("-") and "PandasDataFrame" in line for line in lines)
    assert any(line.startswith("+") and "PyArrowTable" in line for line in lines)
    assert lock.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "plan",
    [
        pytest.param([_compute_step(feature_group=_MAIN_GROUP)], id="compute_feature_group"),
        pytest.param([_join_step(source_feature_group=_MAIN_GROUP)], id="join_source_feature_group"),
    ],
)
def test_write_refuses_main_module_classes_and_writes_nothing(tmp_path: Path, plan: list[PlanStep]) -> None:
    lock = tmp_path / "sub" / "plan.lock"

    with pytest.raises(ValueError, match="__main__"):
        write_plan_lock(plan, lock)

    assert not lock.exists()


def test_write_allows_main_prefixed_feature_names_when_classes_are_in_modules(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    plan = [_compute_step(feature_names=("__main__:x",), requested_feature_names=("__main__:x",))]

    write_plan_lock(plan, lock)

    check_plan_lock(plan, lock)


@pytest.mark.parametrize("operation", [write_plan_lock, check_plan_lock])
def test_unknown_step_kind_raises_value_error(tmp_path: Path, operation: Callable[..., None]) -> None:
    plan = [dataclasses.replace(_compute_step(), step_kind=cast(Any, "bogus"))]

    with pytest.raises(ValueError):
        operation(plan, tmp_path / "plan.lock")


@pytest.mark.parametrize(
    "rewrite",
    [
        pytest.param(lambda data: data.replace(b"\n", b"\r\n"), id="crlf"),
        pytest.param(lambda data: b"\xef\xbb\xbf" + data, id="bom"),
    ],
)
def test_a_rewritten_lock_still_passes_check(tmp_path: Path, rewrite: Callable[[bytes], bytes]) -> None:
    lock = tmp_path / "plan.lock"
    plan = _plan()
    write_plan_lock(plan, lock)
    lock.write_bytes(rewrite(lock.read_bytes()))

    check_plan_lock(plan, lock)


def test_plan_structure_hash_is_the_sha256_of_the_lock_text() -> None:
    plan = _plan()
    digest = plan_structure_hash(plan)

    assert digest == hashlib.sha256(_lock_text(plan).encode("utf-8")).hexdigest()
    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)


def test_plan_structure_hash_ignores_non_lock_fields() -> None:
    base = [_compute_step(), _join_step()]
    varied = [
        dataclasses.replace(
            base[0],
            feature_set_options=Options({"k": "v"}),
            step_uuid=uuid.uuid4(),
            implementation_version="v1",
            feature_group_version="g1",
            bound_credential_handle="db-main",
        ),
        dataclasses.replace(base[1], join_token=uuid.uuid4()),
    ]
    assert varied[0].feature_set_options is not None

    assert plan_structure_hash(varied) == plan_structure_hash(base)


_RECORD = stamped(
    Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, subtypes=frozenset({"sum"}), reason="skips NaN"),
    DivergenceSource.IMPLEMENTATION,
    "PandasDataFrame",
)


def _content_plan() -> list[PlanStep]:
    return [
        _compute_step(
            feature_set_options=Options(group={"window": 3}),
            input_feature_edges={"lock_io_value": ("a",)},
        ),
        _join_step(join_keys=("l=r",)),
    ]


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(lambda: _with(0, compute_framework=PyArrowTable), id="compute_framework"),
        pytest.param(lambda: _with(0, input_feature_edges={"lock_io_value": ("b",)}), id="input_feature_edges"),
        pytest.param(lambda: _with(0, divergences=(_RECORD,)), id="divergences"),
        pytest.param(lambda: _with(0, allowed_variants=("skip_nan",)), id="allowed_variants"),
        pytest.param(lambda: _with(1, join_keys=("l=other",)), id="join_keys"),
    ],
)
def test_plan_structure_hash_changes_with_a_lock_field(tmp_path: Path, changed: Callable[[], list[PlanStep]]) -> None:
    assert plan_structure_hash(changed()) != plan_structure_hash(_content_plan())

    lock = tmp_path / "plan.lock"
    write_plan_lock(_content_plan(), lock)
    with pytest.raises(PlanLockMismatchError):
        check_plan_lock(changed(), lock)


def test_plan_content_hash_is_a_sha256_hex_and_differs_from_the_structure_hash() -> None:
    plan = _content_plan()
    digest = plan_content_hash(plan)

    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)
    assert digest != plan_structure_hash(plan)
    assert digest == plan_content_hash(_content_plan())
    # Pinned: the content hash includes the implementation fields, so adding them re-pinned this value; any later
    # change to the hashed content must re-pin it deliberately.
    assert digest == "62f9a6790421ab2966b13bf8f47acabed346aa22b4910f7ca7eb5820f3bd4c63"


def test_plan_content_hash_ignores_the_allowed_variants() -> None:
    assert plan_content_hash(_with(0, allowed_variants=("skip_nan",))) == plan_content_hash(_content_plan())


def _framework_record() -> Any:
    return stamped(
        Divergence(kind=DivergenceKind.GAP, cause=Cause.BACKEND, name="nan_is_null", reason="holds NaN as null"),
        DivergenceSource.COMPUTE_FRAMEWORK,
        "PandasDataFrame",
    )


@pytest.mark.parametrize(
    "make_record", [lambda: _RECORD, _framework_record], ids=["implementation_record", "compute_framework_record"]
)
def test_plan_content_hash_ignores_the_divergence_records(make_record: Callable[[], Any]) -> None:
    changed = _with(0, divergences=(make_record(),))

    assert plan_content_hash(changed) == plan_content_hash(_content_plan())
    assert plan_structure_hash(changed) != plan_structure_hash(_content_plan())


def test_plan_content_hash_ignores_run_ids_and_reason_text() -> None:
    base = _content_plan()
    varied = [
        dataclasses.replace(
            base[0],
            step_uuid=uuid.uuid4(),
            compute_framework_reason="other reason",
        ),
        dataclasses.replace(base[1], join_token=uuid.uuid4()),
    ]

    assert plan_content_hash(varied) == plan_content_hash(base)


def _with(index: int, **overrides: object) -> list[PlanStep]:
    plan = _content_plan()
    plan[index] = dataclasses.replace(plan[index], **overrides)  # type: ignore[arg-type]
    return plan


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(lambda: _with(0, feature_names=("other",)), id="feature_name"),
        pytest.param(lambda: _with(0, feature_group=PyArrowTable), id="feature_group"),
        pytest.param(lambda: _with(0, compute_framework=PyArrowTable), id="compute_framework"),
        pytest.param(lambda: _with(0, feature_set_options=Options(group={"window": 4})), id="group_option"),
        pytest.param(lambda: _with(0, input_feature_edges={"lock_io_value": ("b",)}), id="input_edges"),
        pytest.param(lambda: _with(0, contract_version=2), id="contract_version"),
        pytest.param(lambda: _with(1, join_type="left"), id="join_type"),
        pytest.param(lambda: _with(1, join_keys=("l=other",)), id="join_keys"),
    ],
)
def test_plan_content_hash_changes_with_a_content_field(changed: Callable[[], list[PlanStep]]) -> None:
    assert plan_content_hash(changed()) != plan_content_hash(_content_plan())


def test_plan_content_hash_follows_the_content_of_a_nested_feature() -> None:
    def hashed(name: str) -> str:
        return plan_content_hash([_compute_step(feature_set_options=Options(group={"in": [Feature(name)]}))])

    assert hashed("a") != hashed("b")
    assert hashed("a") == hashed("a")


_Conns = collections.namedtuple("_Conns", ["items"])
_OtherConns = collections.namedtuple("_OtherConns", ["items"])


class _ConnList(list[Any]):
    pass


def _hashed_group(**group: object) -> str:
    return plan_content_hash([_compute_step(feature_set_options=Options(group=group))])


def _secret_feature(secret: str, host: str = "h") -> Feature:
    return Feature("inner", options={"password": secret, "host": host})  # nosec B106


def _secret_options(secret: str) -> Options:
    return Options(group={"password": secret}, context={"api_key": secret})  # nosec B106


def test_plan_content_hash_scrubs_credential_option_values_only() -> None:
    hashed = _hashed_group

    assert hashed(password="a1") == hashed(password="b2")  # nosec B106
    assert hashed(conn={"password": "a1", "host": "h"}) == hashed(conn={"password": "b2", "host": "h"})  # nosec B105
    assert hashed(conn={"api_key": "a1"}) == hashed(conn={"api_key": "b2"})
    assert hashed(**{"db.password": "a1"}) == hashed(**{"db.password": "b2"})  # nosec B106
    assert hashed(conn={"fs.s3a.secret.key": "a1"}) == hashed(conn={"fs.s3a.secret.key": "b2"})
    assert hashed(window=3) != hashed(window=4)
    assert hashed(conns=[{"password": "a1"}]) == hashed(conns=[{"password": "b2"}])  # nosec B105
    assert hashed(conns=({"password": "a1"},)) == hashed(conns=({"password": "b2"},))  # nosec B105
    assert hashed(c={"l": [{"api_key": "a1"}]}) == hashed(c={"l": [{"api_key": "b2"}]})
    assert hashed(c=types.MappingProxyType({"password": "a1"})) == hashed(  # nosec B105
        c=types.MappingProxyType({"password": "b2"})  # nosec B105
    )
    assert hashed(c=_Conns(items=[{"password": "a1"}])) == hashed(  # nosec B105
        c=_Conns(items=[{"password": "b2"}])  # nosec B105
    )
    assert hashed(c=_ConnList([{"password": "a1"}])) == hashed(  # nosec B105
        c=_ConnList([{"password": "b2"}])  # nosec B105
    )
    assert hashed(c=_Conns(items=[1])) != hashed(c=_OtherConns(items=[1]))
    assert hashed(conn=RegisteredCredential(host="h1", password="p")) == hashed(  # nosec B106
        conn=RegisteredCredential(host="h2", password="p")  # nosec B106
    )
    assert hashed(conns=[{"host": "a"}]) != hashed(conns=[{"host": "b"}])

    def feat_ctx(secret: str) -> Feature:
        return Feature("inner", Options(context={"api_key": secret, "host": "h"}))

    feat, opts = _secret_feature, _secret_options
    assert hashed(conns=[feat("a1")]) == hashed(conns=[feat("b2")])
    assert hashed(conn=feat("a1")) == hashed(conn=feat("b2"))
    assert hashed(conns=[feat("a1")]) != hashed(conns=[feat("a1", host="other")])
    assert hashed(conn=feat("a1")) != hashed(conn=feat("a1", host="other"))
    assert hashed(conn=feat_ctx("a1")) == hashed(conn=feat_ctx("b2"))
    assert hashed(conn=opts("a1")) == hashed(conn=opts("b2"))
    assert hashed(conns=frozenset({feat("a1")})) == hashed(conns=frozenset({feat("b2")}))
    assert hashed(conns={feat("a1")}) == hashed(conns={feat("b2")})


def test_plan_content_hash_leaves_a_nested_feature_and_options_holding_their_raw_values() -> None:
    kept = _secret_feature("a1")
    frozen = _secret_feature("a1")
    frozen.freeze()
    kept_opts = _secret_options("a1")
    kept_dict = {"password": "a1"}  # nosec B105
    kept_group = Options(group=kept_dict)
    _hashed_group(a=[kept], b=frozen, c=kept_opts, d=kept_group)
    assert kept.options.group["password"] == "a1"  # nosec B105
    assert frozen.options.group["password"] == "a1"  # nosec B105
    assert kept_opts.group["password"] == "a1" and kept_opts.context["api_key"] == "a1"  # nosec B105
    assert kept_dict == {"password": "a1"}  # nosec B105


def test_plan_content_hash_of_a_feature_holding_itself_terminates_and_is_deterministic() -> None:
    def hashed_cycle(host: str) -> str:
        loop = Feature("loop", options={"host": host})
        loop.options.add_to_group("self", loop)
        return _hashed_group(conn=loop)

    assert hashed_cycle("h") == hashed_cycle("h")
    assert hashed_cycle("h") != hashed_cycle("other")


def test_plan_content_hash_keeps_a_declared_handle_name_and_masks_a_raw_secret_under_the_same_key() -> None:
    from tests.helpers.credential_handle_stubs import (
        ChsRawSecretFG,
        ChsVaultFG,
    )

    def hashed(group: type[FeatureGroup], value: str) -> str:
        step = _compute_step(feature_group=group, feature_set_options=Options(group={"chs_vault_token": value}))
        return plan_content_hash([step])

    assert hashed(ChsVaultFG, "chs-vault-a") != hashed(ChsVaultFG, "chs-vault-b")
    assert hashed(ChsRawSecretFG, "chs-raw-secret-1") == hashed(ChsRawSecretFG, "chs-raw-secret-2")


def test_plan_content_hash_masks_a_non_str_value_under_a_declared_handle_key() -> None:
    from tests.helpers.credential_handle_stubs import ChsVaultFG

    def hashed(value: dict[str, str]) -> str:
        step = _compute_step(feature_group=ChsVaultFG, feature_set_options=Options(group={"chs_vault_token": value}))
        return plan_content_hash([step])

    assert hashed({"password": "chs-nested-1"}) == hashed({"password": "chs-nested-2"})  # nosec B105


def test_the_lock_text_ignores_a_declared_handle_value() -> None:
    from tests.helpers.credential_handle_stubs import ChsVaultFG

    def text(value: str) -> str:
        step = _compute_step(feature_group=ChsVaultFG, feature_set_options=Options(group={"chs_vault_token": value}))
        return _lock_text([step])

    assert text("chs-vault-a") == text("chs-vault-b")
    assert "chs-vault-a" not in text("chs-vault-a")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://h/x.csv?rev=1", "https://h/x.csv?rev=2"),
        ("s3://b/dir/a%20b/one.csv", "s3://b/dir/a%20b/two.csv"),
    ],
)
def test_plan_content_hash_keeps_non_credential_url_values_in_full(left: str, right: str) -> None:
    def hashed(path: str) -> str:
        return plan_content_hash([_compute_step(feature_set_options=Options(group={"path": path}))])

    assert hashed(left) != hashed(right)


def test_plan_content_hash_is_independent_of_set_and_dict_order() -> None:
    first = _compute_step(feature_set_options=Options(group={"s": {"a", "b", "c"}, "d": {"x": 1, "y": 2}}))
    second = _compute_step(feature_set_options=Options(group={"d": {"y": 2, "x": 1}, "s": {"c", "b", "a"}}))

    assert plan_content_hash([first]) == plan_content_hash([second])

    proxy_a = types.MappingProxyType({"x": 1, "y": 2})
    proxy_b = types.MappingProxyType({"y": 2, "x": 1})
    third = _compute_step(feature_set_options=Options(group={"m": proxy_a}))
    fourth = _compute_step(feature_set_options=Options(group={"m": proxy_b}))
    assert plan_content_hash([third]) == plan_content_hash([fourth])


class _Uncopyable:
    def __deepcopy__(self, memo: dict[int, object]) -> "_Uncopyable":
        raise KeyError("int")

    def __repr__(self) -> str:
        return "<uncopyable>"


def test_the_lock_text_and_content_hash_do_not_change_when_the_options_are_frozen() -> None:
    def options() -> Options:
        return Options(
            group={
                "s": {"b", "a"},
                "conns": [{"password": "p", "host": "h"}],
                "u": [_Uncopyable(), {"api_key": "k", "z": 1}],
                "t": ([{"password": "p"}],),
            },
            context={"c": {"x": {2, 1}}},
        )

    frozen = options()
    frozen.freeze()
    plain_plan = [_compute_step(feature_set_options=options())]
    frozen_plan = [_compute_step(feature_set_options=frozen)]

    assert _lock_text(frozen_plan) == _lock_text(plain_plan)
    assert plan_content_hash(frozen_plan) == plan_content_hash(plain_plan)


_NO_HANDLE_LOCK = (
    '{\n  "compute": [\n    {\n      "compute_framework": '
    '"mloda_plugins.compute_framework.base_implementations.pandas.dataframe:PandasDataFrame",\n'
    '      "compute_framework_reason": null,\n      "feature_group": '
    '"mloda_plugins.feature_group.experimental.aggregated_feature_group.base:AggregatedFeatureGroup",\n'
    '      "feature_names": [\n        "lock_io_value"\n      ],\n      "implementation": null,\n'
    '      "implementation_hash": null,\n      "implementation_specialized_from": [],\n'
    '      "input_feature_edges": {},\n      "leaves_connection": null,\n      "result_framework": null,\n'
    '      "specialized_from": []\n    }\n  ],\n  "format": 11,\n  "joins": [],\n'
    '  "requested_features": [\n    "lock_io_value"\n  ],\n  "transforms": []\n}\n'
)
_NO_HANDLE_STRUCTURE_HASH = "7f7571bdeda92d6ce87ada0d7d49c436eb0b7e7d30c42f4b4bd2bc4719693237"
_HANDLES = ("vault-a", "vault-b")


def _two_handle_inputs() -> dict[str, Any]:
    return {
        "features": [
            Feature("chs_two_handle_col", options={"chs_two_z_handle": "vault-b", "chs_two_a_handle": "vault-a"})
        ],
        "compute_frameworks": [PandasDataFrame],
        "data_access_collection": DataAccessCollection(credentials={"vault-a": {"k": "1"}, "vault-b": {"k": "2"}}),
        "plugin_collector": PluginCollector.enabled_feature_groups({ChsTwoHandleFG}),
    }


def _explain_two_handles() -> list[PlanStep]:
    return list(mloda.explain(**_two_handle_inputs()))


def test_explain_shows_the_declared_handles_sorted_and_the_lock_records_them() -> None:
    steps = _explain_two_handles()

    (compute,) = [s for s in steps if s.step_kind == "compute"]
    assert compute.credential_handles == _HANDLES
    assert json.loads(_lock_text(steps))["compute"][0]["credential_handles"] == list(_HANDLES)


def test_a_session_resolved_plan_shows_the_declared_handles_sorted() -> None:
    session = mloda.prepare(**_two_handle_inputs())

    assert [s.credential_handles for s in session.resolved_plan() if s.step_kind == "compute"] == [_HANDLES]


def test_steps_without_handles_default_to_an_empty_tuple_and_the_lock_has_no_key() -> None:
    plan = _plan()

    assert [s.credential_handles for s in plan] == [(), (), ()]
    assert all("credential_handles" not in record for record in json.loads(_lock_text(plan))["compute"])


def test_join_and_transform_steps_have_no_handles() -> None:
    assert _join_step().credential_handles == ()
    assert _transform_step().credential_handles == ()


def test_the_handle_key_is_written_only_in_the_compute_record() -> None:
    content = json.loads(_lock_text([_compute_step(credential_handles=_HANDLES), _join_step(), _transform_step()]))

    assert content["compute"][0]["credential_handles"] == list(_HANDLES)
    assert all("credential_handles" not in r for r in content["joins"] + content["transforms"])
    assert "credentials_read" not in _lock_text([_compute_step(credential_handles=_HANDLES)])
    assert content["format"] == PLAN_LOCK_FORMAT == 11


@pytest.mark.parametrize("plan_kind", ["declared", "bound"])
def test_plan_content_hash_of_a_real_handle_plan_equals_the_hash_with_the_field_cleared(
    tmp_path: Path, plan_kind: str
) -> None:
    steps = _explain_two_handles() if plan_kind == "declared" else _explain_sqlite(tmp_path)

    cleared = [dataclasses.replace(s, credential_handles=(), bound_credential_handle=None) for s in steps]

    assert plan_content_hash(steps) == plan_content_hash(cleared)
    assert plan_structure_hash(steps) != plan_structure_hash(cleared)


def _explain_sqlite(
    tmp_path: Path,
    group: type[SqliteFG] = SqliteFG,
    options: dict[str, Any] | None = None,
    extra_credentials: dict[str, Any] | None = None,
) -> list[PlanStep]:
    dac, _, _ = bound_case(tmp_path, "named")
    if dac is not None and extra_credentials:
        dac = dac.with_credentials(extra_credentials)
    return list(
        mloda.explain(
            [Feature("bound_col", options=options or {})],
            compute_frameworks=[PyArrowTable],
            data_access_collection=dac,
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
        )
    )


@pytest.mark.parametrize("route", ["table", "query"])
def test_the_lock_of_a_database_source_plan_names_the_bound_handle(tmp_path: Path, route: str) -> None:
    class _QuerySqliteFG(SqliteFG):
        CLAIM_ROUTES = (*SqliteFG.CLAIM_ROUTES, SqliteFG.QUERY_ROUTE)

    if route == "query":
        steps = _explain_sqlite(tmp_path, _QuerySqliteFG, {"query_text": "select bound_col from bound_table"})
    else:
        steps = _explain_sqlite(tmp_path)

    (compute,) = [s for s in steps if s.step_kind == "compute"]
    assert compute.credential_handles == ("db-main",)
    assert compute.bound_credential_handle == "db-main"
    assert json.loads(_lock_text(steps))["compute"][0]["credential_handles"] == ["db-main"]
    assert compute.data_access_identity is not None and not compute.data_access_identity.startswith("api_data:")
    assert compute.api_data_set is None
    assert "api_data_set" not in json.loads(_lock_text(steps))["compute"][0]


@pytest.mark.parametrize(
    ("declared", "expected"),
    [("zz-vault", ("db-main", "zz-vault")), ("aa-vault", ("aa-vault", "db-main"))],
)
def test_a_step_that_declares_and_binds_lists_its_handles_sorted(
    tmp_path: Path, declared: str, expected: tuple[str, ...]
) -> None:
    class _DeclaringSqliteFG(SqliteFG):
        PROPERTY_MAPPING = {"bound_vault_handle": credential_handle_spec("Vault handle.")}

    steps = _explain_sqlite(
        tmp_path,
        _DeclaringSqliteFG,
        {"bound_vault_handle": declared},
        {declared: {"token": "plan-lock-sort-token"}},  # nosec B105
    )

    (compute,) = [s for s in steps if s.step_kind == "compute"]
    assert compute.credential_handles == expected
    assert compute.bound_credential_handle == "db-main"
    assert json.loads(_lock_text(steps))["compute"][0]["credential_handles"] == list(expected)


def test_a_no_handle_plan_renders_the_frozen_lock_text_and_structure_hash() -> None:
    plan = [_compute_step()]

    assert _lock_text(plan) == _NO_HANDLE_LOCK
    assert plan_structure_hash(plan) == _NO_HANDLE_STRUCTURE_HASH
    assert plan_structure_hash(plan) == hashlib.sha256(_NO_HANDLE_LOCK.encode("utf-8")).hexdigest()


def test_a_pre_field_lock_still_passes_for_a_no_handle_plan(tmp_path: Path) -> None:
    lock = tmp_path / "plan.lock"
    lock.write_text(_NO_HANDLE_LOCK, encoding="utf-8")

    check_plan_lock([_compute_step()], lock)


_RUNTIME = ("rtlock_a", "rtlock_z")
_PREPARE_API = {"PrepareExample": {"api_id": [1, 2], "api_value": ["a", "b"]}}


class RtLockFG(DataCreatorFeatureGroup):
    """Declares two runtime parameters, in reverse key order; matches only 'rtlock_col'."""

    PROPERTY_MAPPING = {
        "rtlock_z": property_spec("Z.", runtime=True, default="z"),
        "rtlock_a": property_spec("A.", runtime=True, default="a"),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"rtlock_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"rtlock_col": [1]}


def _runtime_inputs() -> dict[str, Any]:
    return {
        "features": ["rtlock_col"],
        "compute_frameworks": [PythonDictFramework],
        "plugin_collector": PluginCollector.enabled_feature_groups({RtLockFG}),
    }


def test_explain_shows_the_declared_runtime_parameters_sorted_and_the_lock_records_them() -> None:
    steps = list(mloda.explain(**_runtime_inputs()))

    (compute,) = [s for s in steps if s.step_kind == "compute"]
    assert compute.runtime_parameters == _RUNTIME
    assert json.loads(_lock_text(steps))["compute"][0]["runtime_parameters"] == list(_RUNTIME)


def test_a_real_plan_shows_the_api_data_set_and_artifact_inputs_and_matches_the_run_surface() -> None:
    session = mloda.prepare(
        ["PrepareRunApiFeature", "PrepareRunArtifactFeature"],
        compute_frameworks=[PandasDataFrame, PythonDictFramework],
        api_data=_PREPARE_API,
        plugin_collector=PluginCollector.enabled_feature_groups(
            {ApiDataFG, PrepareRunApiFeature, PrepareRunArtifactFeature}
        ),
    )
    steps = list(session.resolved_plan())
    compute = [s for s in steps if s.step_kind == "compute"]

    assert [(s.feature_group, s.api_data_set) for s in compute if s.api_data_set is not None] == [
        (ApiDataFG, "PrepareExample")
    ]
    assert [(s.feature_group, s.artifact_inputs) for s in compute if s.artifact_inputs] == [
        (PrepareRunArtifactFeature, ("PrepareRunArtifactFeature",))
    ]
    (consumer,) = [s for s in compute if s.feature_group is PrepareRunApiFeature]
    assert consumer.api_data_set is None
    assert consumer.artifact_inputs == ()

    records = json.loads(_lock_text(steps))["compute"]
    assert [r["api_data_set"] for r in records if "api_data_set" in r] == ["PrepareExample"]
    assert [r["artifact_inputs"] for r in records if "artifact_inputs" in r] == [["PrepareRunArtifactFeature"]]

    assert set(session.run_surface.api_data) == {s.api_data_set for s in compute if s.api_data_set}
    assert set(session.run_surface.artifacts) == {n for s in compute for n in s.artifact_inputs}


def test_a_session_resolved_plan_shows_the_declared_runtime_parameters() -> None:
    session = mloda.prepare(**_runtime_inputs())

    assert [s.runtime_parameters for s in session.resolved_plan() if s.step_kind == "compute"] == [_RUNTIME]


def test_steps_without_runtime_parameters_default_to_empty_and_the_lock_has_no_key() -> None:
    plan = _plan()

    assert [s.runtime_parameters for s in plan] == [(), (), ()]
    assert all("runtime_parameters" not in record for record in json.loads(_lock_text(plan))["compute"])


def test_a_no_runtime_plan_still_renders_the_frozen_lock_text_and_structure_hash() -> None:
    plan = [_compute_step()]

    assert _lock_text(plan) == _NO_HANDLE_LOCK
    assert plan_structure_hash(plan) == _NO_HANDLE_STRUCTURE_HASH


def test_the_runtime_key_is_written_only_in_the_compute_record() -> None:
    content = json.loads(_lock_text([_compute_step(runtime_parameters=_RUNTIME), _join_step(), _transform_step()]))

    assert content["compute"][0]["runtime_parameters"] == list(_RUNTIME)
    assert all("runtime_parameters" not in r for r in content["joins"] + content["transforms"])


@pytest.mark.parametrize(
    "step_inputs",
    [
        {"credential_handles": _HANDLES},
        {"runtime_parameters": _RUNTIME},
        {"api_data_set": "orders"},
        {"artifact_inputs": ("a_feat", "b_feat")},
    ],
    ids=["handles", "runtime-keys", "api-data-set", "artifact-inputs"],
)
def test_plan_content_hash_ignores_the_run_input_keys(step_inputs: dict[str, Any]) -> None:
    with_key = [_compute_step(**step_inputs)]
    without = [_compute_step()]

    assert plan_content_hash(with_key) == plan_content_hash(without)
    assert plan_structure_hash(with_key) != plan_structure_hash(without)


class CtxLockFG(DataCreatorFeatureGroup):
    """One runtime key and one context default; matches only 'ctxlock_col'."""

    PROPERTY_MAPPING = {
        "ctxlock_rt": property_spec("Runtime.", runtime=True, default="r"),
        "ctxlock_dflt": property_spec("Context default.", default="d"),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ctxlock_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"ctxlock_col": [1]}


def _ctx_plan(context: dict[str, Any], extra_groups: set[type[FeatureGroup]] | None = None) -> list[PlanStep]:
    return mloda.explain(
        [Feature("ctxlock_col", options=Options(context=context))],
        compute_frameworks=[PythonDictFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({CtxLockFG, *(extra_groups or set())}),
    )


def _frame(cell: int) -> pd.DataFrame:
    frame = pd.DataFrame({"a": range(100)})
    frame.iloc[50, 0] = cell
    return frame


def _self_holding() -> dict[str, Any]:
    held: dict[str, Any] = {"n": 1}
    held["me"] = held
    return held


def _array(cell: int) -> np.ndarray[Any, Any]:
    array = np.zeros(4096, dtype=np.int64)
    array[2048] = cell
    return array


class _CtxPoint(collections.namedtuple("_CtxPoint", ["x", "y"])):
    """Module-level namedtuple type for context values."""


class _CtxColor(enum.Enum):
    RED = 1
    BLUE = 2


_SHARED_LAMBDA = lambda: 1  # noqa: E731


@dataclasses.dataclass(frozen=True)
class _FeatureHolder:
    feature: Feature


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"ctxlock_val": 1}, {"ctxlock_val": 2}),
        ({"ctxlock_val": {"a": {"b": 1}}}, {"ctxlock_val": {"a": {"b": 2}}}),
        ({"ctxlock_val": _frame(0)}, {"ctxlock_val": _frame(1)}),
        ({}, {"ctxlock_dflt": "other"}),
        ({"ctxlock_val": _array(0)}, {"ctxlock_val": _array(1)}),
        ({"ctxlock_val": (1, 2)}, {"ctxlock_val": (1, 3)}),
        ({"ctxlock_val": _CtxPoint(1, 2)}, {"ctxlock_val": _CtxPoint(1, 3)}),
        ({"ctxlock_val": {1, 2, 3}}, {"ctxlock_val": {1, 2, 4}}),
        ({"ctxlock_val": _CtxColor.RED}, {"ctxlock_val": _CtxColor.BLUE}),
        ({"ctxlock_val": datetime.date(2026, 1, 1)}, {"ctxlock_val": datetime.date(2026, 1, 2)}),
    ],
    ids=[
        "scalar",
        "nested-dict",
        "frame-one-cell",
        "context-default",
        "numpy-array-one-element",
        "tuple",
        "namedtuple",
        "set-of-scalars",
        "enum-member",
        "date",
    ],
)
def test_a_context_value_change_changes_the_content_hash_but_not_the_lock(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    plan_a = _ctx_plan(first)
    plan_b = _ctx_plan(second)

    assert plan_content_hash(plan_a) != plan_content_hash(plan_b)
    assert _lock_text(plan_a) == _lock_text(plan_b)
    assert plan_structure_hash(plan_a) == plan_structure_hash(plan_b)


def test_the_one_cell_frames_have_equal_reprs() -> None:
    assert repr(_frame(0)) == repr(_frame(1))


@pytest.mark.parametrize(
    ("make_context", "expect_equal_to_base"),
    [
        (lambda: {"ctxlock_val": Feature("ctxlock_inner")}, False),
        (lambda: {"ctxlock_val": frozenset({Feature("ctxlock_a"), Feature("ctxlock_b")})}, False),
        (lambda: {"ctxlock_val": _SHARED_LAMBDA}, False),
        (lambda: {"ctxlock_val": _self_holding()}, False),
        (lambda: {"ctxlock_val": _frame(0)}, False),
        (lambda: {"ctxlock_val": _FeatureHolder(Feature("ctxlock_held"))}, False),
        (lambda: {"ctxlock_dflt": "d"}, True),
    ],
    ids=[
        "feature",
        "frozenset-of-features",
        "lambda",
        "cycle",
        "frame-twice",
        "opaque-object-holding-feature",
        "default-set-explicitly",
    ],
)
def test_equal_context_values_give_equal_content_hashes(
    make_context: Callable[[], dict[str, Any]], expect_equal_to_base: bool
) -> None:
    base = plan_content_hash(_ctx_plan({}))
    first = plan_content_hash(_ctx_plan(make_context()))
    second = plan_content_hash(_ctx_plan(make_context()))

    assert first == second
    assert (first == base) is expect_equal_to_base


def test_a_runtime_key_context_value_leaves_the_content_hash_equal() -> None:
    plain = plan_content_hash(_ctx_plan({"ctxlock_val": 1, "ctxlock_rt": "x"}))

    assert plain == plan_content_hash(_ctx_plan({"ctxlock_val": 1, "ctxlock_rt": "y"}))
    assert plain != plan_content_hash(_ctx_plan({"ctxlock_val": 2, "ctxlock_rt": "x"}))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"password": "s3cret-A"}, {"password": "s3cret-B"}),  # nosec B105
        ({"cfg": {"password": "s3cret-A"}}, {"cfg": {"password": "s3cret-B"}}),  # nosec B105
        (
            {"cfg": Feature("inner", options={"password": "s3cret-A"})},  # nosec B106
            {"cfg": Feature("inner", options={"password": "s3cret-B"})},  # nosec B106
        ),
        (
            {"cfg": frozenset({Feature("inner", options={"password": "s3cret-A"})})},  # nosec B106
            {"cfg": frozenset({Feature("inner", options={"password": "s3cret-B"})})},  # nosec B106
        ),
    ],
    ids=["top-level", "nested", "in-feature", "feature-in-frozenset"],
)
def test_a_secret_shaped_context_key_hashes_equal_and_never_reaches_the_lock(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    plan_a = _ctx_plan({"ctxlock_val": 1, **first})
    plan_b = _ctx_plan({"ctxlock_val": 1, **second})

    assert plan_content_hash(plan_a) == plan_content_hash(plan_b)
    assert plan_content_hash(plan_a) != plan_content_hash(_ctx_plan({"ctxlock_val": 2, **first}))
    assert "s3cret" not in _lock_text(plan_a)


def test_a_context_key_named_after_a_source_group_hashes_by_its_key_names_only() -> None:
    def plan(value: dict[str, Any]) -> str:
        return plan_content_hash(_ctx_plan({"SqliteFG": value}, {SqliteFG}))

    one = plan({"ctxlock_k": "one"})

    assert one == plan({"ctxlock_k": "two"})
    assert one != plan({"ctxlock_other": "one"})


@pytest.mark.parametrize(
    ("step_inputs", "expected"),
    [
        (
            {"credential_handles": _HANDLES},
            {'"credential_handles": [', '"vault-a",', '"vault-b"', "],"},
        ),
        (
            {"runtime_parameters": _RUNTIME},
            {'"runtime_parameters": [', '"rtlock_a",', '"rtlock_z"', "],"},
        ),
        (
            {"api_data_set": "orders"},
            {'"api_data_set": "orders",'},
        ),
        (
            {"artifact_inputs": ("a_feat", "b_feat")},
            {'"artifact_inputs": [', '"a_feat",', '"b_feat"', "],"},
        ),
    ],
    ids=["handles", "runtime-keys", "api-data-set", "artifact-inputs"],
)
def test_a_pre_field_lock_fails_for_a_new_field_plan_with_a_diff_naming_only_that_field(
    tmp_path: Path, step_inputs: dict[str, Any], expected: set[str]
) -> None:
    lock = tmp_path / "plan.lock"
    lock.write_text(_NO_HANDLE_LOCK, encoding="utf-8")

    with pytest.raises(PlanLockMismatchError) as caught:
        check_plan_lock([_compute_step(**step_inputs)], lock)

    lines = str(caught.value).splitlines()
    changed = [ln for ln in lines if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    assert changed
    assert all(ln.startswith("+") for ln in changed)
    assert {ln[1:].strip() for ln in changed} == expected


_NAN_KEY = "potential_nan_null_loss"


def test_the_nan_key_is_true_on_a_marked_transform_and_absent_on_an_unmarked_one() -> None:
    marked = _transform_step()
    unmarked = dataclasses.replace(
        marked, compute_framework=PyArrowTable, source_compute_framework=PandasDataFrame, step_kind="transform"
    )

    assert json.loads(_lock_text([marked]))["transforms"][0][_NAN_KEY] is True
    assert _NAN_KEY not in json.loads(_lock_text([unmarked]))["transforms"][0]


@pytest.mark.parametrize(
    ("overrides", "marked"),
    [
        pytest.param({}, False, id="plain"),
        pytest.param({"compute_framework": PyArrowTable, "result_framework": PandasDataFrame}, True, id="converted"),
        pytest.param({"_neutral": True}, False, id="neutral"),
    ],
)
def test_the_nan_key_is_true_on_a_marked_compute_record_and_absent_otherwise(
    overrides: dict[str, object], marked: bool
) -> None:
    record = json.loads(_lock_text([_compute_step(**overrides)]))["compute"][0]

    if marked:
        assert record[_NAN_KEY] is True
    else:
        assert _NAN_KEY not in record


def test_the_nan_key_is_never_written_on_a_join_record() -> None:
    assert _NAN_KEY not in json.loads(_lock_text([_join_step()]))["joins"][0]


@pytest.mark.parametrize(
    "marked_plan",
    [
        pytest.param(lambda: [_transform_step()], id="transform"),
        pytest.param(
            lambda: [_compute_step(compute_framework=PyArrowTable, result_framework=PandasDataFrame)], id="compute"
        ),
    ],
)
def test_plan_content_hash_ignores_the_nan_key_and_the_structure_hash_includes_it(
    monkeypatch: pytest.MonkeyPatch, marked_plan: Callable[[], list[PlanStep]]
) -> None:
    marked = marked_plan()
    with_key = (plan_content_hash(marked), plan_structure_hash(marked))

    monkeypatch.setattr(PandasDataFrame, "nan_is_null", classmethod(lambda cls: False))
    without_key = (plan_content_hash(marked), plan_structure_hash(marked))

    assert with_key[0] == without_key[0]
    assert with_key[1] != without_key[1]


def test_a_pre_field_lock_of_a_pyarrow_to_pandas_plan_fails_with_a_diff_naming_only_the_nan_key(
    tmp_path: Path,
) -> None:
    plan = [_transform_step()]
    pre_field = "".join(ln for ln in _lock_text(plan).splitlines(keepends=True) if _NAN_KEY not in ln)
    lock = tmp_path / "plan.lock"
    lock.write_text(pre_field, encoding="utf-8")

    with pytest.raises(PlanLockMismatchError) as caught:
        check_plan_lock(plan, lock)

    lines = str(caught.value).splitlines()
    changed = [ln for ln in lines if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    assert changed
    assert all(ln.startswith("+") for ln in changed)
    assert {ln[1:].strip() for ln in changed} == {f'"{_NAN_KEY}": true,'}

    write_plan_lock(plan, lock)
    check_plan_lock(plan, lock)


_RECORD_KEYS = {"source", "framework", "kind", "cause", "subtypes", "outputs", "reason", "variant", "docs", "name"}


def test_a_compute_record_omits_the_new_keys_when_empty_or_none() -> None:
    record = json.loads(_lock_text([_compute_step()]))["compute"][0]

    assert "contract_version" not in record
    assert "divergences" not in record
    assert "allowed_variants" not in record
    assert "api_data_set" not in record
    assert "artifact_inputs" not in record


def test_a_compute_record_writes_the_allowed_variants_only_when_non_empty() -> None:
    record = json.loads(_lock_text([_compute_step(allowed_variants=("a", "b"))]))["compute"][0]

    assert record["allowed_variants"] == ["a", "b"]


def test_a_compute_record_writes_the_contract_version_and_sorted_divergences() -> None:
    late = stamped(
        Divergence(kind=DivergenceKind.TYPE, cause=Cause.BACKEND, reason="floats"),
        DivergenceSource.IMPLEMENTATION,
        "PandasDataFrame",
    )
    early = stamped(
        Divergence(kind=DivergenceKind.TYPE, cause=Cause.BACKEND, reason="floats"),
        DivergenceSource.FEATURE_GROUP,
        None,
    )
    content = json.loads(_lock_text([_compute_step(contract_version=4, divergences=(late, early, _RECORD))]))
    record = content["compute"][0]

    assert record["contract_version"] == 4
    assert [r["source"] for r in record["divergences"]] == ["feature_group", "implementation", "implementation"]
    assert all(set(r) == _RECORD_KEYS for r in record["divergences"])
    assert record["divergences"][0] == {
        "source": "feature_group",
        "framework": None,
        "kind": "type",
        "cause": "backend",
        "subtypes": [],
        "outputs": [],
        "reason": "floats",
        "variant": None,
        "docs": None,
        "name": None,
    }
    assert record["divergences"][-1]["name"] is None
    assert all("contract_version" not in r and "divergences" not in r for r in content["joins"] + content["transforms"])


def test_an_operation_group_step_round_trips_its_contract_version_and_divergences(tmp_path: Path) -> None:
    toy = importlib.import_module(
        "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
    )
    lock = tmp_path / "plan.lock"
    steps = mloda.explain(
        [Feature(toy.OPTOY_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework="PandasDataFrame")],
        compute_frameworks=[PandasDataFrame, PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyFG}),
    )

    write_plan_lock(steps, lock)

    record = json.loads(lock.read_text(encoding="utf-8"))["compute"][0]
    assert record["contract_version"] == 3
    reasons = [r["reason"] for r in record["divergences"]]
    assert sorted(reasons[:2]) == ["group returns floats", "skips NaN in sum"]
    framework_records = [r for r in record["divergences"] if r["source"] == "compute_framework"]
    assert [(r["framework"], r["name"]) for r in framework_records] == [
        ("PandasDataFrame", "nan_is_null"),
        ("PandasDataFrame", "nanosecond_range"),
        ("PandasDataFrame", "time_of_day"),
    ]
    assert record["divergences"][-3:] == framework_records
    check_plan_lock(steps, lock)


def _lock_with_contract_version(tmp_path: Path, version: int) -> tuple[Path, list[PlanStep]]:
    lock = tmp_path / "plan.lock"
    plan = [_compute_step(contract_version=version)]
    write_plan_lock(plan, lock)
    return lock, plan


def _edit_lock(lock: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    content = json.loads(lock.read_text(encoding="utf-8"))
    edit(content)
    lock.write_text(json.dumps(content, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _set_locked_version(version: int | None) -> Callable[[dict[str, Any]], None]:
    def edit(content: dict[str, Any]) -> None:
        if version is None:
            content["compute"][0].pop("contract_version")
        else:
            content["compute"][0]["contract_version"] = version

    return edit


@pytest.mark.parametrize(
    ("locked", "resolved"),
    [(1, 2), (7, 2), (None, 2)],
    ids=["version_only", "edited_lock_file", "missing_locked_version"],
)
def test_a_contract_version_only_difference_warns_and_does_not_raise(
    tmp_path: Path, locked: int | None, resolved: int
) -> None:
    lock, _ = _lock_with_contract_version(tmp_path, 1)
    _edit_lock(lock, _set_locked_version(locked))

    with pytest.warns(PlanLockContractVersionWarning) as caught:
        check_plan_lock([_compute_step(contract_version=resolved)], lock)

    message = str(caught[0].message)
    assert "AggregatedFeatureGroup" in message
    assert str(resolved) in message
    if locked is not None:
        assert str(locked) in message


def test_a_contract_version_changes_the_structure_hash() -> None:
    assert plan_structure_hash([_compute_step(contract_version=2)]) != plan_structure_hash(
        [_compute_step(contract_version=1)]
    )


def test_a_steward_can_turn_the_contract_version_warning_into_a_failure(tmp_path: Path) -> None:
    lock, _ = _lock_with_contract_version(tmp_path, 1)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=PlanLockContractVersionWarning)
        with pytest.raises(PlanLockContractVersionWarning):
            check_plan_lock([_compute_step(contract_version=2)], lock)


def test_lock_divergences_with_a_variant_or_docs_tie_are_written_in_a_fixed_order() -> None:
    def record(**kwargs: Any) -> Any:
        base: dict[str, Any] = {"kind": DivergenceKind.VARIANT, "cause": Cause.OTHER, "reason": "same", "docs": "d"}
        return stamped(Divergence(**{**base, **kwargs}), DivergenceSource.FEATURE_GROUP, None)

    records = (
        record(variant="b"),
        record(variant="a"),
        record(kind=DivergenceKind.TYPE, docs="y"),
        record(kind=DivergenceKind.TYPE, docs="x"),
    )
    for ordered in (records, records[::-1]):
        written = json.loads(_lock_text([_compute_step(divergences=ordered)]))["compute"][0]["divergences"]
        assert [(r["variant"], r["docs"]) for r in written] == [(None, "x"), (None, "y"), ("a", "d"), ("b", "d")]


@pytest.mark.parametrize("compute", ["x", [1]], ids=["not_a_list", "not_dicts"])
def test_a_hand_edited_lock_with_a_malformed_compute_raises_a_mismatch(tmp_path: Path, compute: Any) -> None:
    lock, plan = _lock_with_contract_version(tmp_path, 1)
    _edit_lock(lock, lambda c: c.update(compute=compute))

    with pytest.raises(PlanLockMismatchError):
        check_plan_lock(plan, lock)


def test_two_groups_differing_only_in_contract_version_warn_once_naming_both(tmp_path: Path) -> None:
    def plan(version: int) -> list[PlanStep]:
        return [
            _compute_step(contract_version=version),
            _compute_step(feature_group=ToyWorkerFG, feature_names=("lock_io_other",), contract_version=version),
        ]

    lock = tmp_path / "plan.lock"
    write_plan_lock(plan(1), lock)

    with pytest.warns(PlanLockContractVersionWarning) as caught:
        check_plan_lock(plan(2), lock)

    assert len(caught) == 1
    message = str(caught[0].message)
    assert "AggregatedFeatureGroup" in message
    assert "ToyWorkerFG" in message
    assert message.count("locked [1]") == 2
    assert message.count("resolved [2]") == 2


def test_the_contract_version_warning_is_a_user_warning() -> None:
    assert issubclass(PlanLockContractVersionWarning, UserWarning)
    assert not issubclass(PlanLockContractVersionWarning, PlanLockMismatchError)


@pytest.mark.parametrize(
    ("step_inputs", "edit", "match"),
    [
        ({"contract_version": 2, "compute_framework": PyArrowTable}, None, None),
        ({"contract_version": 2}, lambda c: c.update(format=PLAN_LOCK_FORMAT - 1), "format"),
        ({"contract_version": 1, "divergences": (_RECORD,)}, None, None),
    ],
    ids=["another_difference", "format_difference", "divergence_difference"],
)
def test_a_contract_version_change_with_any_other_difference_still_raises(
    tmp_path: Path, step_inputs: dict[str, Any], edit: Callable[[dict[str, Any]], None] | None, match: str | None
) -> None:
    lock, _ = _lock_with_contract_version(tmp_path, 1)
    if edit is not None:
        _edit_lock(lock, edit)

    with pytest.raises(PlanLockMismatchError, match=match):
        check_plan_lock([_compute_step(**step_inputs)], lock)


def test_a_real_plain_group_plan_warns_when_its_contract_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "plan.lock"
    monkeypatch.setattr(ToyWorkerFG, "CONTRACT_VERSION", 1, raising=False)
    written = [_explain_compute_step(ToyWorkerFG)]
    write_plan_lock(written, lock)
    assert json.loads(lock.read_text(encoding="utf-8"))["compute"][0]["contract_version"] == 1
    check_plan_lock(written, lock)

    monkeypatch.setattr(ToyWorkerFG, "CONTRACT_VERSION", 2, raising=False)
    with pytest.warns(PlanLockContractVersionWarning, match="ToyWorkerFG"):
        check_plan_lock([_explain_compute_step(ToyWorkerFG)], lock)


# ---------------------------------------------------------------------------
# twin ordinal
# ---------------------------------------------------------------------------

_TWIN_FRAMEWORKS = [PandasDataFrame, PyArrowTable, PythonDictFramework]


def _twins(count: int) -> list[PlanStep]:
    return [_compute_step(compute_framework=framework) for framework in _TWIN_FRAMEWORKS[:count]]


def _stripped(record: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in record.items() if k != "twin_ordinal"}, sort_keys=True)


@pytest.mark.parametrize("count", [2, 3])
def test_twin_records_of_one_group_get_ordinals_that_follow_the_record_text(count: int) -> None:
    records = json.loads(_lock_text(_twins(count)))["compute"]

    assert len(records) == count
    ordered = sorted(records, key=_stripped)
    assert [r["twin_ordinal"] for r in ordered] == [f"{i} of {count}" for i in range(1, count + 1)]
    assert len({json.dumps(r, sort_keys=True) for r in records}) == count


def test_records_of_different_groups_sharing_a_name_get_no_ordinal() -> None:
    plan = [_compute_step(), _compute_step(feature_group=ToyWorkerFG)]

    records = json.loads(_lock_text(plan))["compute"]

    assert len(records) == 2
    assert all("twin_ordinal" not in record for record in records)


def test_a_record_without_a_shared_name_gets_no_ordinal_next_to_twins() -> None:
    plan = [*_twins(2), _compute_step(feature_names=("lock_io_other",))]

    records = json.loads(_lock_text(plan))["compute"]

    assert sorted("twin_ordinal" in record for record in records) == [False, True, True]


def _option_twins(first: str, second: str) -> list[PlanStep]:
    return [
        _compute_step(compute_framework=PandasDataFrame, feature_set_options=Options(group={"lock_io_mode": first})),
        _compute_step(compute_framework=PyArrowTable, feature_set_options=Options(group={"lock_io_mode": second})),
    ]


def test_swapping_option_values_of_twins_leaves_the_lock_and_ordinals_unchanged() -> None:
    plan, swapped = _option_twins("a", "b"), _option_twins("b", "a")

    assert _lock_text(plan) == _lock_text(swapped)
    by_framework = {r["compute_framework"]: r["twin_ordinal"] for r in json.loads(_lock_text(plan))["compute"]}
    assert set(by_framework.values()) == {"1 of 2", "2 of 2"}
    swapped_map = {r["compute_framework"]: r["twin_ordinal"] for r in json.loads(_lock_text(swapped))["compute"]}
    assert by_framework == swapped_map
    assert plan_content_hash(plan) != plan_content_hash(swapped)


def test_the_ordinal_stays_out_of_the_content_hash() -> None:
    plan = _twins(2)

    lock, wide = _build(plan)
    assert all("twin_ordinal" in r for r in lock["compute"])
    assert all("twin_ordinal" not in r for r in wide["compute"])


@pytest.mark.parametrize(
    ("name_sets", "expected"),
    [
        ([("lock_io_a", "lock_io_b"), ("lock_io_b", "lock_io_c"), ("lock_io_c",)], {"1 of 3", "2 of 3", "3 of 3"}),
        ([("lock_io_a", "lock_io_b"), ("lock_io_c",)], set()),
    ],
    ids=["chained_names_form_one_set", "disjoint_names_get_none"],
)
def test_twin_sets_follow_shared_names_across_records(name_sets: list[tuple[str, ...]], expected: set[str]) -> None:
    plan = [_compute_step(feature_names=names, requested_feature_names=names) for names in name_sets]

    records = json.loads(_lock_text(plan))["compute"]

    assert len(records) == len(name_sets)
    assert {r["twin_ordinal"] for r in records if "twin_ordinal" in r} == expected
    assert sum("twin_ordinal" in r for r in records) == len(expected)

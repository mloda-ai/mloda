"""Plan-time refusals of a column collision that is not forked: raised by prepare and explain, before any read."""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.domain import Domain
from mloda.provider import ComputeFramework, DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.core.filter.global_filter import GlobalFilter
from mloda.user import ColumnCollisionError, DataType, Feature, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.helpers import column_twin_groups as groups
from tests.helpers.column_twin_groups import _TwinBase
from tests.helpers.column_twin_groups import (
    TwinAppend,
    TwinArrowSource,
    TwinConsumer,
    TwinConsumerBoth,
    TwinDiamond,
    TwinHop,
    TwinJoinConsumer,
    TwinJoinedInput,
    TwinKeyedG,
    TwinKeyedH,
    TwinLeft,
    TwinLeftAppend,
    TwinMixConsumer,
    TwinNoSeedHop,
    TwinReadA,
    TwinReadB,
    TwinReplace,
    TwinRight,
    TwinSource,
    twin,
    twin_steps,
)
from tests.helpers.shared_compute_frameworks import NoSeedPandasDataFrame, NoSeedPyArrowTable

_INDEX = Index(("idx",))


class SalesSource(DataCreatorFeatureGroup):
    """Root source of 'twin_sales' in the Sales domain."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("Sales")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_sales"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        groups.CALLS.append("twin_sales")
        return {"twin_sales": list(groups.SOURCE_VALUES)}


class SalesOnlySource(SalesSource):
    """Root source of 'twin_dsrc' in the Sales domain only."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_dsrc"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        groups.CALLS.append("twin_dsrc")
        return {"twin_dsrc": list(groups.SOURCE_VALUES)}


class SalesOnlyConsumer(_TwinBase):
    """Default-domain appending consumer of the Sales-only 'twin_dsrc'."""

    SOURCE = "twin_dsrc"
    INPUTS = ("twin_dsrc",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_dx"}


class DomainPSource(DataCreatorFeatureGroup):
    """Default-domain source of 'twin_pin'."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_pin"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        groups.CALLS.append("twin_pin")
        return {"twin_pin": list(groups.SOURCE_VALUES)}


class DomainSSource(DomainPSource):
    """Sales-domain subclass of DomainPSource serving the same input name."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("Sales")


class DomainPConsumer(_TwinBase):
    """Default-domain appending consumer of 'twin_pin'."""

    SOURCE = "twin_pin"
    INPUTS = ("twin_pin",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"twin_pc"}


_ALL = {
    TwinSource,
    TwinAppend,
    TwinConsumer,
    TwinConsumerBoth,
    TwinDiamond,
    TwinMixConsumer,
    TwinReadA,
    TwinReadB,
    TwinArrowSource,
    TwinHop,
    TwinLeft,
    TwinRight,
    TwinLeftAppend,
    TwinJoinConsumer,
    TwinJoinedInput,
    TwinKeyedG,
    TwinKeyedH,
    TwinReplace,
    SalesSource,
    SalesOnlySource,
    SalesOnlyConsumer,
    DomainPSource,
    DomainSSource,
    DomainPConsumer,
}


def _inner_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinLeft, _INDEX), JoinSpec(TwinRight, _INDEX))}


def _asof_link() -> set[Link]:
    return {
        Link.asof(
            JoinSpec(TwinLeft, _INDEX),
            JoinSpec(TwinRight, _INDEX),
            left_time_column="t",
            right_time_column="t",
            tolerance=timedelta(hours=2),
        )
    }


def _right_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinRight, _INDEX), JoinSpec(TwinLeftAppend, _INDEX))}


def _left_append_link() -> set[Link]:
    return {Link.inner(JoinSpec(TwinLeftAppend, _INDEX), JoinSpec(TwinRight, _INDEX))}


def _request(
    features: list[Feature],
    frameworks: list[type[ComputeFramework]],
    links: Callable[[], set[Link]] | None = None,
) -> dict[str, Any]:
    return {
        "features": features,
        "compute_frameworks": frameworks,
        "plugin_collector": PluginCollector.enabled_feature_groups(_ALL),
        "links": None if links is None else links(),
    }


SHAPES: dict[str, Callable[[], dict[str, Any]]] = {
    "one_consumer_of_both": lambda: _request([Feature("twin_both")], [PyArrowTable]),
    "join_consumer": lambda: _request([twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _inner_link),
    "asof_join_consumer": lambda: _request([twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _asof_link),
    "join_over_twins_with_a_framework_change": lambda: _request(
        [
            Feature("twin_j", Options(group={"mode": "a"}), compute_framework="PandasDataFrame"),
            Feature("twin_lx", Options(group={"mode": "b"}), compute_framework="PyArrowTable"),
        ],
        [PyArrowTable, PandasDataFrame],
        _left_append_link,
    ),
    "consumer_of_a_twin_and_a_source_column": lambda: _request(
        [twin("twin_mix", "a"), twin("twin_x", "b")], [PyArrowTable]
    ),
    "diamond": lambda: _request([Feature("twin_dia")], [PyArrowTable]),
    "twin_on_the_source_side_of_a_join": lambda: _request(
        [twin("twin_j", "a"), twin("twin_lx", "b")], [PyArrowTable], _right_link
    ),
    "twins_over_a_joined_input": lambda: _request(
        [twin("twin_jx", "a"), twin("twin_jx", "b")], [PyArrowTable], _inner_link
    ),
}


@pytest.fixture(autouse=True)
def _reset_source_calls() -> None:
    groups.CALLS.clear()


@pytest.mark.parametrize("entry", ["prepare", "explain"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_shape_not_on_the_fork_list_is_refused_before_any_read(shape: str, entry: str) -> None:
    request = SHAPES[shape]()
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError) as raised:
        call(**request)

    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize(
    ("shape", "reader"),
    [("one_consumer_of_both", "twin_both"), ("diamond", "twin_dia")],
)
def test_a_step_reading_two_twin_frames_names_the_reader_and_the_option_key(shape: str, reader: str) -> None:
    with pytest.raises(ColumnCollisionError, match="one step reads one frame") as raised:
        mloda.prepare(**SHAPES[shape]())

    assert reader in str(raised.value)
    assert "mode" in str(raised.value)
    assert groups.CALLS == []


def test_a_consumer_of_a_twin_and_a_source_column_names_the_consumer() -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**SHAPES["consumer_of_a_twin_and_a_source_column"]())

    assert "twin_mix" in str(raised.value)
    assert groups.CALLS == []


@pytest.mark.parametrize("seeded_first", [True, False], ids=["seeded_first", "unseeded_first"])
@pytest.mark.parametrize("entry", ["prepare", "explain"])
def test_twins_spanning_a_seeded_and_an_unseeded_framework_are_refused_in_both_orders(
    seeded_first: bool, entry: str
) -> None:
    seeded = Feature("twin_h", Options(group={"mode": "a"}), compute_framework="PyArrowTable")
    unseeded = Feature("twin_h", Options(group={"mode": "b"}), compute_framework="NoSeedPandasDataFrame")
    request = _request(
        [seeded, unseeded] if seeded_first else [unseeded, seeded], [PyArrowTable, NoSeedPandasDataFrame]
    )
    request["plugin_collector"] = PluginCollector.enabled_feature_groups({TwinArrowSource, TwinNoSeedHop})
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match=r"seed_frame"):
        call(**request)

    assert groups.CALLS == []


@pytest.mark.parametrize("shape", ["join_consumer", "asof_join_consumer"])
def test_a_link_on_the_source_group_is_refused_naming_the_twin_group(shape: str) -> None:
    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**SHAPES[shape]())

    assert "Link" in str(raised.value)
    assert "TwinLeftAppend" in str(raised.value)
    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain", "run_all"])
@pytest.mark.parametrize("shape", ["direct", "consumer"])
def test_framework_without_a_seed_is_refused_before_any_read(entry: str, shape: str) -> None:
    features = {
        "direct": [twin("twin_x", "a"), twin("twin_x", "b")],
        "consumer": [twin("twin_c", "a"), twin("twin_x", "b")],
    }
    request = _request(features[shape], [NoSeedPyArrowTable])
    calls: dict[str, Callable[..., Any]] = {
        "prepare": mloda.prepare,
        "explain": mloda.explain,
        "run_all": mloda.run_all,
    }
    call = calls[entry]

    with pytest.raises(ColumnCollisionError, match=r"ComputeFramework\.seed_frame") as raised:
        call(**request)

    assert raised.value.reason == "options"
    assert groups.CALLS == []


@pytest.mark.parametrize("entry", ["prepare", "explain"])
@pytest.mark.parametrize("second_mode", ["a", "b"], ids=["same_options", "differing_options"])
def test_two_explicit_data_types_are_refused_with_the_one_type_message(entry: str, second_mode: str) -> None:
    first = Feature("twin_x", Options(group={"mode": "a"}), data_type=DataType.INT64)
    second = Feature("twin_x", Options(group={"mode": second_mode}), data_type=DataType.DOUBLE)
    request = _request([first, second], [PyArrowTable])
    call = mloda.prepare if entry == "prepare" else mloda.explain

    with pytest.raises(ColumnCollisionError, match="request one type") as raised:
        call(**request)

    assert raised.value.reason == "data_types"
    assert groups.CALLS == []


def test_diagnose_propagates_the_error() -> None:
    request = _request([twin("twin_x", "a"), twin("twin_x", "b")], [NoSeedPyArrowTable])
    request.pop("links")

    with pytest.raises(ColumnCollisionError):
        mloda.diagnose(**request)


def test_error_carries_its_fields_and_no_option_value() -> None:
    alpha, beta = "zq_alpha_91", "zq_beta_73"
    request = _request([twin("twin_c", alpha), twin("twin_x", beta)], [NoSeedPyArrowTable])

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**request)

    error = raised.value
    assert isinstance(error, ValueError)
    assert error.feature == "twin_x"
    assert error.feature_group == "TwinAppend"
    assert error.option_keys == ("mode",)
    assert error.compute_framework == "NoSeedPyArrowTable"
    assert error.inputs == ("twin_src",)
    assert len(error.resolving_paths) == 2
    assert all(isinstance(path, tuple) for path in error.resolving_paths)
    assert "twin_x" in error.planned_names
    assert error.reason == "options"
    assert alpha not in str(error)
    assert beta not in str(error)
    assert "mode" in str(error)


def test_context_only_twins_on_an_appending_group_are_refused_by_the_engine() -> None:
    first = Feature("twin_x", Options(context={"mode": "a"}))
    second = Feature("twin_x", Options(context={"mode": "b"}))

    with pytest.raises(ColumnCollisionError) as raised:
        mloda.prepare(**_request([first, second], [PyArrowTable]))

    assert raised.value.reason == "context"
    assert groups.CALLS == []


def test_a_typed_and_an_untyped_request_of_one_name_still_plans() -> None:
    typed = Feature("twin_x", Options(group={"mode": "a"}), data_type=DataType.INT64)

    session = mloda.prepare(**_request([typed, twin("twin_x", "b")], [PyArrowTable]))

    assert session.engine is not None


def test_a_collision_spanning_two_groups_still_forks_the_pair_of_one_group() -> None:
    other = Feature("twin_k", Options(group={"kind": "h"}))
    features = [twin("twin_k", "a"), twin("twin_k", "b"), other]

    arguments = _request(features, [PyArrowTable])
    arguments.pop("features")

    steps = twin_steps(features, TwinKeyedG, **arguments)

    pair = [s for s in steps if not issubclass(s.feature_group, TwinKeyedH)]
    assert len(pair) == 2
    assert all(step.own_frame for step in pair)


def _filter() -> GlobalFilter:
    global_filter = GlobalFilter()
    global_filter.add_filter("twin_src", "min", {"value": 2})
    return global_filter


def _domain_twin(name: str, mode: str, domain: str, **kwargs: Any) -> Feature:
    return Feature(name, Options(group={"mode": mode}), domain=domain, **kwargs)


_BOTH = [PyArrowTable, PandasDataFrame]
# shape -> (explicit twin, plain twin, frameworks, group, column, expected values, request extras)
DOMAIN_PAIRS: dict[
    str,
    Callable[[], tuple[Feature, Feature, list[type[ComputeFramework]], type[FeatureGroup], str, Any, dict[str, Any]]],
] = {
    "append": lambda: (
        _domain_twin("twin_x", "a", "default_domain"),
        twin("twin_x", "a"),
        [PyArrowTable],
        TwinAppend,
        "twin_x",
        groups.expected("a"),
        {},
    ),
    "root": lambda: (
        Feature("twin_src", domain="default_domain"),
        Feature("twin_src"),
        [PyArrowTable],
        TwinSource,
        "twin_src",
        list(groups.SOURCE_VALUES),
        {},
    ),
    "replaces_rows": lambda: (
        _domain_twin("twin_r", "a", "default_domain"),
        twin("twin_r", "a"),
        [PyArrowTable],
        TwinReplace,
        "twin_r",
        groups.expected("a"),
        {},
    ),
    "sales_root": lambda: (
        Feature("twin_sales", domain="Sales"),
        Feature("twin_sales"),
        [PyArrowTable],
        SalesSource,
        "twin_sales",
        list(groups.SOURCE_VALUES),
        {},
    ),
    "append_pinned_framework": lambda: (
        _domain_twin("twin_x", "a", "default_domain", compute_framework="PyArrowTable"),
        twin("twin_x", "a"),
        _BOTH,
        TwinAppend,
        "twin_x",
        groups.expected("a"),
        {},
    ),
    "append_global_filter": lambda: (
        _domain_twin("twin_x", "a", "default_domain"),
        twin("twin_x", "a"),
        [PyArrowTable],
        TwinAppend,
        "twin_x",
        groups.read_column(
            mloda.run_all(**{**_request([twin("twin_x", "a")], [PyArrowTable]), "global_filter": _filter()})[0],
            "twin_x",
        ),
        {"global_filter": _filter()},
    ),
}


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
@pytest.mark.parametrize("shape", list(DOMAIN_PAIRS))
def test_a_domain_pair_is_one_feature(shape: str, explicit_first: bool) -> None:
    explicit, plain, frameworks, group, column, values, extras = DOMAIN_PAIRS[shape]()
    features = [explicit, plain] if explicit_first else [plain, explicit]
    request = {**_request(features, frameworks), **extras}
    request.pop("links")
    request_features = request.pop("features")
    groups.CALLS.clear()

    steps = twin_steps(request_features, group, **request)

    assert [len(s.features.features) for s in steps] == [1]
    assert groups.CALLS == []

    results = mloda.run_all(request_features, **request)

    assert len(results) == 1
    assert groups.read_column(results[0], column) == values
    assert len(groups.CALLS) == 1


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
def test_a_domain_twin_whose_input_exists_only_in_another_domain_is_refused(explicit_first: bool) -> None:
    explicit = _domain_twin("twin_dx", "a", "default_domain")
    plain = twin("twin_dx", "a")
    request = _request([explicit, plain] if explicit_first else [plain, explicit], [PyArrowTable])

    with pytest.raises(ValueError) as raised:
        mloda.prepare(**request)

    assert "twin_dsrc" in str(raised.value) or "twin_dx" in str(raised.value)
    assert groups.CALLS == []


@pytest.mark.parametrize("explicit_first", [True, False], ids=["explicit_first", "plain_first"])
def test_domain_twins_resolving_inputs_to_different_groups_are_refused(explicit_first: bool) -> None:
    explicit = _domain_twin("twin_pc", "a", "default_domain")
    plain = twin("twin_pc", "a")
    request = _request([explicit, plain] if explicit_first else [plain, explicit], [PyArrowTable])

    with pytest.raises(ValueError):
        mloda.prepare(**request)

    assert groups.CALLS == []

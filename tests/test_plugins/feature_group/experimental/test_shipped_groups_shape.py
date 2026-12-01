"""Shipped name-path feature groups pass the shape check when probed with the names users request."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, UTC
from typing import Any

import pytest

from mloda._testing.feature_group_shape import assert_feature_group_shape, check_feature_group_shape
from mloda._testing.typed_data import TypedTestData
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.implementation import current_implementations
from tests.test_plugins.feature_group.experimental.test_operation_family_contract import (
    ADAPTERS,
    LOOP_INPUT_PARAMS,
    LOOP_INPUT_CASES,
    OPERATION_FAMILIES,
    _variant_label,
)


def _numbers() -> TypedTestData:
    return TypedTestData({"x": (DataType.DOUBLE, [1.0, 2.0, 3.0, 4.0])})


def _numbers_with_gap() -> TypedTestData:
    return TypedTestData(
        {"x": (DataType.DOUBLE, [1.0, None, 3.0, 4.0]), "region": (DataType.STRING, ["n", "s", "n", "s"])}
    )


def _text() -> TypedTestData:
    return TypedTestData({"t": (DataType.STRING, ["Hello  World", "Foo Bar", "x", "Baz"])})


def _timed() -> TypedTestData:
    days = [datetime(2024, 1, d, tzinfo=UTC) for d in (1, 2, 3, 4)]
    return TypedTestData(
        {
            "x": (DataType.DOUBLE, [1.0, 2.0, 3.0, 4.0]),
            "reference_time": (DataType.TIMESTAMP_MICROS_TZ, days),
            "ts": (DataType.TIMESTAMP_MICROS_TZ, days),
        }
    )


@dataclass(frozen=True)
class Case:
    requests: tuple[str, ...]
    data: Callable[[], TypedTestData]
    needs: tuple[str, ...] = ()
    twin: Options | None = None


CASES = {
    "aggregation": Case(("x__sum_aggr", "x__count_aggr", "x__median_aggr"), _numbers),
    "missing_value": Case(("x__mean_imputed", "x__median_imputed", "x__ffill_imputed"), _numbers_with_gap),
    "time_window": Case(
        ("x__sum_2_day_window", "x__avg_2_day_window"),
        _timed,
        twin=Options(group={"time_rule": {"calendar_units": "fixed_length"}}),
    ),
    "text_cleaning": Case(("t__cleaned_text",), _text),
    "scaling": Case(
        ("x__standard_scaled", "x__minmax_scaled", "x__robust_scaled", "x__normalizer_scaled"),
        _numbers,
        ("sklearn",),
    ),
    "encoding": Case(("t__label_encoded", "t__ordinal_encoded"), _text, ("sklearn",)),
    "clustering": Case(("a__cluster_kmeans_2",), LOOP_INPUT_CASES["clustering"][0], ("sklearn",)),
    "forecasting": Case(("sales__linear_forecast_7day",), LOOP_INPUT_CASES["forecasting"][0], ("sklearn",)),
    "dimensionality_reduction": Case(("a,b,c__pca_2d",), LOOP_INPUT_CASES["dimensionality_reduction"][0], ("sklearn",)),
    "node_centrality": Case(("user__degree_centrality",), LOOP_INPUT_CASES["node_centrality"][0]),
    "geo_distance": Case(("a&b__haversine_distance",), LOOP_INPUT_CASES["geo_distance"][0]),
    "sklearn_pipeline": Case(("a,b__sklearn_pipeline_scaling",), LOOP_INPUT_CASES["sklearn_pipeline"][0], ("sklearn",)),
}

# Known defects pinned until fixed and declared group decisions; divergence records cannot excuse them.
KNOWN_FAILURES: dict[str, tuple[str, ...]] = {
    # Group decision: no fitted width without an artifact.
    "sklearn_pipeline-PandasSklearnPipeline-default": (
        r"zero_rows: run on zero rows raised: Cannot fit sklearn pipeline on zero rows",
    ),
}


def test_every_operation_family_has_a_shape_case() -> None:
    assert set(CASES) == set(OPERATION_FAMILIES)


def test_known_failures_name_real_params() -> None:
    ids = [p.id for p in LOOP_INPUT_PARAMS]
    assert len(ids) == len(set(ids))
    assert set(KNOWN_FAILURES) <= set(ids)


@pytest.mark.parametrize(("name", "impl", "options"), LOOP_INPUT_PARAMS)
def test_shipped_group_passes_shape_check_for_requested_names(name: str, impl: type[Any], options: Options) -> None:
    case = CASES[name]
    for module in case.needs:
        pytest.importorskip(module)
    group = OPERATION_FAMILIES[name][0]
    assert group.select_implementation(impl.compute_framework, list(current_implementations())) is impl
    shape_options = copy.deepcopy(options) if options.keys() else None
    adapter = ADAPTERS[impl.compute_framework]
    twin = copy.deepcopy(case.twin)
    pinned = KNOWN_FAILURES.get(f"{name}-{impl.__name__}-{_variant_label(options)}")
    if pinned is None and name == "time_window":
        result = check_feature_group_shape(
            group, shape_options, requests=case.requests, input_data=case.data(), adapter=adapter, twin_options=twin
        )
        assert result.failures == (), result.failures
        assert not any(n.startswith("twins: not checked") for n in result.notes), result.notes
        return
    if pinned is None:
        assert_feature_group_shape(
            group, shape_options, requests=case.requests, input_data=case.data(), adapter=adapter, twin_options=twin
        )
        return
    failures = check_feature_group_shape(
        group,
        shape_options,
        requests=case.requests,
        input_data=case.data(),
        adapter=adapter,
        require_run=True,
        twin_options=twin,
    ).failures
    unexpected = [f for f in failures if not any(re.match(p, f) for p in pinned)]
    assert not unexpected, f"unexpected failures: {unexpected}"
    fixed = [p for p in pinned if not any(re.match(p, f) for f in failures)]
    assert not fixed, f"fixed, drop from KNOWN_FAILURES: {fixed}"

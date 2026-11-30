"""Numeric range filters are untouched by the temporal guard; its opt-in skip and fail-loud paths."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pytest

import pandas as pd

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda.provider import BaseFilterEngine
from mloda.user import Feature, FilterType, SingleFilter

from mloda_plugins.compute_framework.base_implementations.pandas.pandas_filter_engine import PandasFilterEngine
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_filter_engine import (
    PythonDictFilterEngine,
)

logger = logging.getLogger(__name__)

try:
    import polars as pl
    from mloda_plugins.compute_framework.base_implementations.polars.polars_filter_engine import PolarsFilterEngine

    POLARS_AVAILABLE = True
except ImportError:
    logger.warning("Polars is not installed. Polars framework cases will not be parametrized.")
    pl = None  # type: ignore
    PolarsFilterEngine = None  # type: ignore
    POLARS_AVAILABLE = False

try:
    import pyarrow as pa
    from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_filter_engine import PyArrowFilterEngine
    from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_filter_engine import (
        IcebergFilterEngine,
    )

    PYARROW_AVAILABLE = True
except ImportError:
    logger.warning("PyArrow is not installed. PyArrow framework cases will not be parametrized.")
    pa = None  # type: ignore[assignment, unused-ignore]
    PyArrowFilterEngine = None  # type: ignore
    IcebergFilterEngine = None  # type: ignore
    PYARROW_AVAILABLE = False


IDS: list[int] = [1, 2, 3, 4, 5, 6]
TS_AWARE: list[datetime] = [datetime(2023, 1, day, tzinfo=UTC) for day in range(1, 7)]
AGES: list[int] = [10, 20, 30, 40, 50, 60]

MIN_BOUND_AWARE = datetime(2023, 1, 4, tzinfo=UTC)

EXPECTED_NUMERIC_IDS: list[int] = [2, 3, 4, 5]


@dataclass(frozen=True)
class FrameworkSpec:
    """Framework-specific builders and accessors for the numeric test."""

    name: str
    engine: type[BaseFilterEngine]
    build_numeric: Callable[[], Any]
    get_ids: Callable[[Any], list[int]]


def _pandas_numeric() -> Any:
    return pd.DataFrame({"id": IDS, "age": AGES})


def _pandas_ids(result: Any) -> list[int]:
    return [int(v) for v in result["id"].tolist()]


def _pyarrow_numeric() -> Any:
    return pa.table({"id": IDS, "age": AGES})


def _pyarrow_ids(result: Any) -> list[int]:
    return [int(v) for v in result.column("id").to_pylist()]


def _polars_numeric() -> Any:
    return pl.DataFrame({"id": IDS, "age": AGES}, schema={"id": pl.Int64, "age": pl.Int64})


def _polars_ids(result: Any) -> list[int]:
    return [int(v) for v in result["id"].to_list()]


def _python_dict_numeric() -> Any:
    return {"id": list(IDS), "age": list(AGES)}


def _python_dict_ids(result: Any) -> list[int]:
    return [int(v) for v in result["id"]]


SPECS: list[FrameworkSpec] = [
    FrameworkSpec("pandas", PandasFilterEngine, _pandas_numeric, _pandas_ids),
    FrameworkSpec(
        "python_dict",
        PythonDictFilterEngine,
        _python_dict_numeric,
        _python_dict_ids,
    ),
]

if PYARROW_AVAILABLE:
    SPECS.append(FrameworkSpec("pyarrow", PyArrowFilterEngine, _pyarrow_numeric, _pyarrow_ids))
    SPECS.append(FrameworkSpec("iceberg", IcebergFilterEngine, _pyarrow_numeric, _pyarrow_ids))

if POLARS_AVAILABLE:
    SPECS.append(FrameworkSpec("polars", PolarsFilterEngine, _polars_numeric, _polars_ids))

SPEC_IDS: list[str] = [spec.name for spec in SPECS]


def _min_filter(bound: Any) -> SingleFilter:
    return SingleFilter(Feature("ts"), FilterType.MIN, {"value": bound})


@pytest.mark.parametrize("spec", SPECS, ids=SPEC_IDS)
def test_numeric_range_filter_unaffected_by_tz_guard(spec: FrameworkSpec) -> None:
    """A numeric range filter on a numeric column raises nothing and filters normally."""
    single_filter = SingleFilter(
        Feature("age"),
        FilterType.RANGE,
        {"min": 20, "max": 50, "max_exclusive": False},
    )
    result = spec.engine.do_filter(spec.build_numeric(), single_filter)
    assert sorted(spec.get_ids(result)) == EXPECTED_NUMERIC_IDS


# --------------------------------------------------------------------------- #
# OPT-IN (Option B, epic #518 / PR #581): the temporal filter-bound guard is
# opt-in. A filter engine that does NOT set ``provides_column_semantics`` must
# never be forced to implement ``_column_semantics``; the guard is skipped.
# --------------------------------------------------------------------------- #


def test_temporal_filter_guard_skipped_without_opt_in() -> None:
    """A BaseFilterEngine subclass WITHOUT the flag and WITHOUT ``_column_semantics``, given a
    real ``datetime``-bound min filter, must SKIP the tz guard and reach ``do_min_filter``
    (returning its result) rather than raising ``NotImplementedError`` from the base
    ``_column_semantics`` hook.
    """
    sentinel = object()

    class NoSemanticsFilterEngine(BaseFilterEngine):
        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    single_filter = _min_filter(MIN_BOUND_AWARE)
    result = NoSemanticsFilterEngine.do_filter({"ts": list(TS_AWARE)}, single_filter)
    assert result is sentinel


def test_temporal_filter_guard_raises_when_opted_in_without_hook() -> None:
    """A BaseFilterEngine subclass with ``provides_column_semantics = True`` but no
    ``_column_semantics`` override must raise ``NotImplementedError`` naming
    ``_column_semantics`` on a datetime-bound min filter (opt-in fail-loud preserved).
    """

    class OptedInFilterEngine(BaseFilterEngine):
        provides_column_semantics = True

        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return data

    single_filter = _min_filter(MIN_BOUND_AWARE)
    with pytest.raises(NotImplementedError, match=r"_column_semantics"):
        OptedInFilterEngine.do_filter({"ts": list(TS_AWARE)}, single_filter)


@pytest.mark.parametrize(
    "filter_type, parameter",
    [
        (FilterType.CATEGORICAL_INCLUSION, {"values": [datetime(2023, 1, 2, tzinfo=UTC), pd.NaT]}),
        (FilterType.EQUAL, {"value": pd.NaT}),
    ],
    ids=["categorical_inclusion", "equal"],
)
def test_temporal_guard_skips_nat_bound_on_tz_aware_column(filter_type: FilterType, parameter: dict[str, Any]) -> None:
    """pd.NaT is a missing value, not a naive bound, so the guard must not reject it."""
    sentinel = object()

    class AwareSemanticsFilterEngine(BaseFilterEngine):
        provides_column_semantics = True

        @classmethod
        def _column_semantics(cls, data: Any, column: str) -> ColumnSemantics:
            return ColumnSemantics(is_ordered=True, is_temporal=True, is_tz_aware=True)

        @classmethod
        def do_equal_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

        @classmethod
        def do_categorical_inclusion_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    single_filter = SingleFilter(Feature("ts"), filter_type, parameter)
    assert AwareSemanticsFilterEngine.do_filter({"ts": list(TS_AWARE)}, single_filter) is sentinel

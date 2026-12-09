"""Numeric range filters are untouched by the temporal guard; its classifier-driven paths."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pytest

import numpy as np
import pandas as pd

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeValueError,
)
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


def _instant_classifier(data: Any, column: str) -> ColumnSemantics | None:
    return ColumnSemantics(ColumnKind.INSTANT)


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
# The temporal filter-bound guard reads ``column_classifier``: a datetime bound
# without one raises, a non-datetime bound never classifies, None skips.
# --------------------------------------------------------------------------- #

_CLASSIFIED: list[str] = []


def _recording_none_classifier(data: Any, column: str) -> ColumnSemantics | None:
    _CLASSIFIED.append(column)
    return None


def test_temporal_filter_guard_raises_without_classifier() -> None:
    """A datetime-bound filter on an engine without a column_classifier raises TimeValueError."""

    class NoClassifierFilterEngine(BaseFilterEngine):
        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return data

    with pytest.raises(TimeValueError, match=r"NoClassifierFilterEngine.*column_classifier"):
        NoClassifierFilterEngine.do_filter({"ts": list(TS_AWARE)}, _min_filter(MIN_BOUND_AWARE))


def test_numeric_bound_never_classifies() -> None:
    sentinel = object()
    _CLASSIFIED.clear()

    class RecordingFilterEngine(BaseFilterEngine):
        column_classifier = _recording_none_classifier

        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    assert RecordingFilterEngine.do_filter({"ts": [1, 2, 3]}, _min_filter(2)) is sentinel
    assert _CLASSIFIED == []


@pytest.mark.parametrize("bound", [2, "not a time"], ids=["int", "text"])
def test_non_datetime_bound_without_classifier_passes(bound: Any) -> None:
    sentinel = object()

    class NoClassifierFilterEngine(BaseFilterEngine):
        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    assert NoClassifierFilterEngine.do_filter({"ts": [1, 2, 3]}, _min_filter(bound)) is sentinel


@pytest.mark.parametrize("bound", [MIN_BOUND_AWARE, "2023-01-04T00:00:00+00:00"], ids=["datetime", "iso_text"])
def test_datetime_bound_with_unknown_semantics_skips_the_guard(bound: Any) -> None:
    sentinel = object()
    _CLASSIFIED.clear()

    class UnknownFilterEngine(BaseFilterEngine):
        column_classifier = _recording_none_classifier

        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    assert UnknownFilterEngine.do_filter({"ts": list(TS_AWARE)}, _min_filter(bound)) is sentinel
    assert _CLASSIFIED == ["ts"]


@pytest.mark.parametrize("via_mixin", [False, True], ids=["own_body", "mixin"])
@pytest.mark.parametrize("hook", ["_column_semantics", "_schema_maybe_temporal", "provides_column_semantics"])
def test_leftover_hook_raises_type_error_naming_column_classifier(hook: str, via_mixin: bool) -> None:
    value: Any = True if hook == "provides_column_semantics" else (lambda self, *a: None)
    with pytest.raises(TypeError, match=r"column_classifier"):
        if via_mixin:
            mixin = type("LeftoverMixin", (), {hook: value})
            type("LeftoverFilterEngine", (mixin, BaseFilterEngine), {})
        else:
            type("LeftoverFilterEngine", (BaseFilterEngine,), {hook: value})


@pytest.mark.parametrize("via_mixin", [False, True], ids=["own_body", "mixin"])
@pytest.mark.parametrize("value", [True, False])
def test_leftover_text_rejects_temporal_bounds_raises_type_error(value: bool, via_mixin: bool) -> None:
    with pytest.raises(TypeError, match="text_rejects_temporal_bounds"):
        if via_mixin:
            mixin = type("LeftoverMixin", (), {"text_rejects_temporal_bounds": value})
            type("LeftoverFilterEngine", (mixin, BaseFilterEngine), {})
        else:
            type("LeftoverFilterEngine", (BaseFilterEngine,), {"text_rejects_temporal_bounds": value})


@pytest.mark.parametrize(
    "filter_type, parameter",
    [
        (FilterType.CATEGORICAL_INCLUSION, {"values": [datetime(2023, 1, 2, tzinfo=UTC), pd.NaT]}),
        (FilterType.EQUAL, {"value": pd.NaT}),
        (FilterType.EQUAL, {"value": np.datetime64("NaT")}),
    ],
    ids=["categorical_inclusion", "equal", "numpy_nat"],
)
def test_temporal_guard_skips_nat_bound_on_tz_aware_column(filter_type: FilterType, parameter: dict[str, Any]) -> None:
    """pd.NaT is a missing value, not a naive bound, so the guard must not reject it."""
    sentinel = object()

    class AwareSemanticsFilterEngine(BaseFilterEngine):
        column_classifier = _instant_classifier

        @classmethod
        def do_equal_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

        @classmethod
        def do_categorical_inclusion_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    single_filter = SingleFilter(Feature("ts"), filter_type, parameter)
    assert AwareSemanticsFilterEngine.do_filter({"ts": list(TS_AWARE)}, single_filter) is sentinel


# --------------------------------------------------------------------------- #
# Date columns and date bounds: a date never compares with a timestamp.
# --------------------------------------------------------------------------- #

DATES: list[date] = [date(2023, 1, day) for day in range(1, 7)]
_NAIVE_BOUND = datetime(2023, 1, 3)
_DATE_BOUND = date(2023, 1, 3)


def _bound_filter(filter_type: FilterType, bound: Any) -> SingleFilter:
    if filter_type == FilterType.RANGE:
        return SingleFilter(Feature("ts"), filter_type, {"min": bound, "max": bound, "max_exclusive": False})
    if filter_type == FilterType.CATEGORICAL_INCLUSION:
        return SingleFilter(Feature("ts"), filter_type, {"values": [bound]})
    return SingleFilter(Feature("ts"), filter_type, {"value": bound})


def test_day_unit_datetime64_bound_counts_as_a_date() -> None:
    """Regression guard: a datetime64[D] bound on a date column passes the guard."""
    bound = np.datetime64("2023-01-03", "D")
    PandasFilterEngine._validate_temporal_filter_bounds(
        pd.DataFrame({"ts": list(DATES)}), _bound_filter(FilterType.MIN, bound)
    )


def _prepared(data: dict[str, list[Any]], column: str, filter_type: FilterType, parameter: dict[str, Any]) -> Any:
    return PythonDictFilterEngine._prepared_filter(
        data, SingleFilter(Feature(column), filter_type, parameter)
    ).parameter


def _prepared_min(data: dict[str, list[Any]], column: str, bound: Any) -> Any:
    return _prepared(data, column, FilterType.MIN, {"value": bound}).value


@pytest.mark.parametrize(
    ("data", "column", "expected"),
    [
        ({"d": [date(2023, 1, 2)]}, "d", date(2023, 1, 2)),
        ({"ts": [datetime(2023, 1, 2, 12)]}, "ts", datetime(2023, 1, 2)),
    ],
    ids=["date_column", "naive_column"],
)
def test_prepared_day_bound_becomes_column_type(data: dict[str, list[Any]], column: str, expected: Any) -> None:
    bound = _prepared_min(data, column, np.datetime64("2023-01-02", "D"))
    assert type(bound) is type(expected)
    assert bound == expected


@pytest.mark.parametrize(
    ("data", "column"),
    [
        ({"d": [date(2023, 1, 2)]}, "d"),
        ({"ts": [datetime(2023, 1, 2, 12)]}, "ts"),
        ({"ts": [datetime(2023, 1, 2, 12, tzinfo=UTC)]}, "ts"),
    ],
    ids=["date_column", "naive_column", "aware_column"],
)
def test_prepared_nat_day_bound_becomes_none(data: dict[str, list[Any]], column: str) -> None:
    assert _prepared_min(data, column, np.datetime64("NaT", "D")) is None


@pytest.mark.parametrize(
    ("data", "column"),
    [({"d": [date(2023, 1, 2)]}, "d"), ({"ts": [datetime(2023, 1, 2, 12)]}, "ts")],
    ids=["date_column", "naive_column"],
)
def test_prepared_year_10000_day_bound_raises(data: dict[str, list[Any]], column: str) -> None:
    with pytest.raises(TimeValueError):
        _prepared_min(data, column, np.datetime64("10000-01-01", "D"))


def test_prepared_day_bound_on_aware_column_stays_numpy() -> None:
    day = np.datetime64("2023-01-02", "D")
    bound = _prepared_min({"ts": [datetime(2023, 1, 2, 12, tzinfo=UTC)]}, "ts", day)
    assert isinstance(bound, np.datetime64)
    assert bound == day


def test_prepared_mixed_categorical_values_on_date_column_all_become_dates() -> None:
    values = [date(2023, 1, 3), np.datetime64("2023-01-02", "D")]
    result = _prepared({"d": [date(2023, 1, 2)]}, "d", FilterType.CATEGORICAL_INCLUSION, {"values": values}).values
    assert all(type(v) is date for v in result)
    assert result == [date(2023, 1, 3), date(2023, 1, 2)]


@pytest.mark.parametrize("data", [{"x": ["a"]}, {"x": [1]}], ids=["text_column", "int_column"])
def test_prepared_day_bound_on_non_temporal_column_is_unchanged(data: dict[str, list[Any]]) -> None:
    day = np.datetime64("2023-01-02", "D")
    bound = _prepared_min(data, "x", day)
    assert isinstance(bound, np.datetime64)
    assert bound == day


def test_date_only_bounds_skip_the_guard_without_classifier() -> None:
    sentinel = object()

    class NoClassifierFilterEngine(BaseFilterEngine):
        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

        @classmethod
        def do_categorical_inclusion_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    data = {"ts": list(DATES)}
    assert NoClassifierFilterEngine.do_filter(data, _bound_filter(FilterType.MIN, _DATE_BOUND)) is sentinel
    assert (
        NoClassifierFilterEngine.do_filter(data, _bound_filter(FilterType.CATEGORICAL_INCLUSION, _DATE_BOUND))
        is sentinel
    )
    with pytest.raises(TimeValueError, match=r"column_classifier"):
        NoClassifierFilterEngine.do_filter(data, _bound_filter(FilterType.MIN, _NAIVE_BOUND))


@pytest.mark.parametrize("filter_type", [FilterType.EQUAL, FilterType.CATEGORICAL_INCLUSION])
def test_nat_bound_skips_the_guard_without_classifier(filter_type: FilterType) -> None:
    class NoClassifierFilterEngine(BaseFilterEngine):
        pass

    NoClassifierFilterEngine._validate_temporal_filter_bounds({"ts": list(DATES)}, _bound_filter(filter_type, pd.NaT))


# --------------------------------------------------------------------------- #
# ISO text bounds: parsed only where a classifier says the column is temporal.
# --------------------------------------------------------------------------- #


def _text_classifier(data: Any, column: str) -> ColumnSemantics | None:
    return ColumnSemantics(ColumnKind.TEXT)


def test_text_bound_without_classifier_is_untouched_and_never_raises() -> None:
    sentinel = object()

    class NoClassifierFilterEngine(BaseFilterEngine):
        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    assert NoClassifierFilterEngine.do_filter({"ts": ["a", "b"]}, _min_filter("not a time")) is sentinel


def test_text_bound_on_a_text_column_is_untouched() -> None:
    seen: list[Any] = []

    class TextFilterEngine(BaseFilterEngine):
        column_classifier = _text_classifier

        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            seen.append(filter_feature.parameter.value)
            return data

    TextFilterEngine.do_filter({"ts": ["a", "b"]}, _min_filter("2023-01-04"))

    assert seen == ["2023-01-04"]


def test_extra_text_key_is_not_parsed_as_a_bound() -> None:
    sentinel = object()

    class InstantFilterEngine(BaseFilterEngine):
        column_classifier = _instant_classifier

        @classmethod
        def do_min_filter(cls, data: Any, filter_feature: SingleFilter) -> Any:
            return sentinel

    single_filter = SingleFilter(Feature("ts"), FilterType.MIN, {"value": MIN_BOUND_AWARE, "note": "x"})
    assert InstantFilterEngine.do_filter({"ts": list(TS_AWARE)}, single_filter) is sentinel

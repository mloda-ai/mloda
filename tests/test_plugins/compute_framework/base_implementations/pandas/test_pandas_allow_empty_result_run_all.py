"""End-to-end empty-result policy test for pandas.

Consumes the shipped EmptyResultRunAllSuite. Pandas is a guaranteed dependency, so no import guard is needed.
"""

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import pytest

from mloda._testing.compute_framework.run_all_suite import (
    UNDECLARED_COLUMN,
    EmptyResultRunAllSuite,
    MissingColumnRunAllSuite,
    SiblingDictRunAllSuite,
    CauseType,
    UndeclaredRead,
    attribute_read,
    key_read,
)
from mloda._testing.framework_adapter import PandasAdapter
from mloda._testing.source import reclaim
from mloda.provider import DataCreatorFeatureGroup, FeatureGroup, FeatureSet
from mloda.user import Feature, ParallelizationMode, PluginCollector, mloda


def _undefined_variable_error() -> type[BaseException]:
    from pandas.errors import UndefinedVariableError

    cause: type[BaseException] = UndefinedVariableError
    return cause


class TestPandasAllowEmptyResultRunAll(EmptyResultRunAllSuite):
    """Drives the empty-result policy end-to-end through run_all on pandas."""

    adapter_class = PandasAdapter


@pytest.fixture
def _none_collector() -> Iterator[None]:
    yield from reclaim.reclaimed_scope()


def _none_result_group() -> type[FeatureGroup]:
    class _NoneFeatureGroup(DataCreatorFeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"empty_result_none_col"}

        @classmethod
        def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
            return None

    return _NoneFeatureGroup


def _missing_calculate_feature_group() -> type[FeatureGroup]:
    class _MissingCalculateFeatureGroup(FeatureGroup):
        @classmethod
        def feature_names_supported(cls) -> set[str]:
            return {"empty_result_none_col"}

    return _MissingCalculateFeatureGroup


@pytest.mark.usefixtures("_none_collector")
@pytest.mark.parametrize("build_group", [_none_result_group, _missing_calculate_feature_group])
def test_empty_result_none_raises_pandas(build_group: Callable[[], type[FeatureGroup]], flight_server: Any) -> None:
    """A missing or ``None``-returning ``calculate_feature`` raises an error naming the group."""
    group = reclaim.track(build_group())

    with pytest.raises(Exception, match=rf"{group.__name__}: calculate_feature is missing or returned None"):
        mloda.run_all(
            [Feature(name="empty_result_none_col")],
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
            parallelization_modes={ParallelizationMode.SYNC},
            flight_server=flight_server,
        )


class TestPandasSiblingDictRunAll(SiblingDictRunAllSuite):
    """Dict-returning sibling consumers end-to-end through run_all."""

    adapter_class = PandasAdapter


def _query_read(data: Any) -> Any:
    return data.query(f"{UNDECLARED_COLUMN} > 0")


class TestPandasMissingColumnRunAll(MissingColumnRunAllSuite):
    """Undeclared column reads on pandas raise an explanatory error."""

    adapter_class = PandasAdapter

    @classmethod
    def undeclared_reads(cls) -> Mapping[str, tuple[UndeclaredRead, CauseType]]:
        return {
            "KeyReadConsumer": (key_read, lambda: KeyError),
            "PandasQueryReadConsumer": (_query_read, _undefined_variable_error),
            "AttributeReadConsumer": (attribute_read, lambda: AttributeError),
        }

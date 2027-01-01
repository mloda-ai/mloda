"""End-to-end empty-result policy test for pandas.

Consumes the shipped EmptyResultRunAllSuite. Pandas is a guaranteed dependency, so no import guard is needed.
"""

from collections.abc import Mapping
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
from mloda._testing.framework_adapter import FrameworkAdapter, PandasAdapter
from mloda._testing.source import reclaim
from mloda.provider import DataCreatorFeatureGroup, FeatureSet
from mloda.user import DataType, Feature, ParallelizationMode, PluginCollector


def _undefined_variable_error() -> type[BaseException]:
    from pandas.errors import UndefinedVariableError

    cause: type[BaseException] = UndefinedVariableError
    return cause


class TestPandasAllowEmptyResultRunAll(EmptyResultRunAllSuite):
    """Drives the empty-result policy end-to-end through run_all on pandas."""

    adapter_class = PandasAdapter

    @pytest.mark.parametrize("data_type", [DataType.STRING, DataType.TIMESTAMP_MICROS], ids=["string", "timestamp"])
    def test_empty_list_column_with_a_declared_type_succeeds(
        self, adapter: FrameworkAdapter, mode: ParallelizationMode, flight_server: Any, data_type: DataType
    ) -> None:
        """An empty list is untyped, so it does not contradict the declared type."""
        name = "empty_result_typed_col"

        class _TypedEmptyRoot(DataCreatorFeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {name}

            @classmethod
            def return_data_type_rule(cls, feature: Feature) -> DataType | None:
                return data_type

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return {name: []}

        self.assert_policy_case(
            adapter,
            feature_name=name,
            plugin_collector=PluginCollector.enabled_feature_groups({reclaim.track(_TypedEmptyRoot)}),
            expectation=self._assert_single_empty_result(adapter),
            mode=mode,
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

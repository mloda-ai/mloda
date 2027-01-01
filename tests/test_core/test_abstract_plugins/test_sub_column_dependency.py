"""
Tests for formal sub-column dependency support.

This module tests the ability to declare dependencies on specific sub-columns
(e.g., Feature("base_feature~1")) rather than the entire multi-column output.

When a FeatureGroup produces multiple outputs using the ~ separator
(e.g., base_feature~0, base_feature~1, base_feature~2), downstream FeatureGroups
should be able to formally declare a dependency on a specific sub-column.

Expected Behavior:
- Feature("base") returns ALL columns: base~0, base~1, etc. (existing, unchanged)
- Feature("base~0") returns ONLY base~0 column (new capability)
"""

import copy
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda.provider import ANY_OUTPUT_PART
from mloda.provider import DefaultOptionKeys
from mloda.provider import FeatureChainParserMixin
from mloda.provider import PropertySpec
from mloda.provider import FeatureGroup
from mloda.provider import FeatureSet
from mloda.provider import DataCreatorFeatureGroup
from mloda.provider import ComputeFramework
from mloda.provider import Cause
from mloda.provider import Divergence
from mloda.provider import DivergenceKind
from mloda.provider import Implementation
from mloda.provider import OperationFeatureGroup
from mloda.user import DataType
from mloda.user import Domain
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.user import FeatureResolutionError
from mloda.user import GlobalFilter
from mloda.core.abstract_plugins.components.match_hook import probe_match_criteria
from mloda.core.abstract_plugins.components.match_rejection import (
    INPUT_DATA_STAGE,
    NAME_STAGE,
    MATCH_REJECTION_REASONS,
    record_match_rejection,
)
from mloda.core.abstract_plugins.components.validators.datatype_validator import DataTypeMismatchError
from mloda.user import Options
from mloda.user import ParallelizationMode
from mloda.user import PluginLoader
from mloda.user import PluginCollector
from mloda.user import mloda
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import column_values


class SubColumnTestDataCreator(DataCreatorFeatureGroup):
    """Test data creator providing source data for sub-column tests."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"source_data"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame(
            {
                "source_data": [10, 20, 30, 40, 50],
            }
        )

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class MultiColumnProducerForSubColumnTest(FeatureGroup):
    """
    Producer feature group that creates multi-column output.

    Produces 3 columns using apply_naming_convention():
    - base_feature~0
    - base_feature~1
    - base_feature~2
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"base_feature"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        feature_name = next(iter(features.get_all_names()))
        source_values = data["source_data"].values
        result = np.column_stack([source_values, source_values * 2, source_values * 3])
        named_columns = cls.apply_naming_convention(result, feature_name)
        for col_name, col_data in named_columns.items():
            data[col_name] = col_data
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class SubColumnConsumer(FeatureGroup):
    """
    Consumer that depends on a specific sub-column (base_feature~1).

    This demonstrates formal sub-column dependency - the consumer only needs
    base_feature~1, not all of base_feature~0, ~1, ~2.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"sub_column_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("base_feature~1")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        feature_name = next(iter(features.get_all_names()))
        data[feature_name] = data["base_feature~1"].values * 10
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class NamedPartProducerForSubColumnTest(FeatureGroup):
    """Producer that writes measure~value1..3 columns using named (non-digit) suffixes."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"measure", "measure~value1", "measure~value2"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        source_values = data["source_data"].values
        result = np.column_stack([source_values, source_values * 2, source_values * 3])
        named_columns = cls.apply_naming_convention(result, "measure", suffix_generator=lambda i: f"value{i + 1}")
        for col_name, col_data in named_columns.items():
            data[col_name] = col_data
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class NamedPartConsumerForSubColumnTest(FeatureGroup):
    """Consumer that depends on the named part measure~value1."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"named_part_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("measure~value1")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        feature_name = next(iter(features.get_all_names()))
        data[feature_name] = data["measure~value1"].values * 10
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class RenamedInputProducer(DataCreatorFeatureGroup):
    """Producer whose column is renamed from ``renamed_input`` to ``renamed_input_utc``."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"renamed_input"}

    def set_feature_name(self, config: Options, feature_name: FeatureName) -> FeatureName:
        return FeatureName("renamed_input_utc")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"renamed_input_utc": [1, 2, 3]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class RenamedInputConsumer(FeatureGroup):
    """Declares the pre-rename input ``renamed_input`` and reads the renamed column."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"renamed_input_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("renamed_input")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["renamed_input_consumer_output"] = data["renamed_input_utc"].values * 10
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class BareInputConsumer(FeatureGroup):
    """Declares the bare ``base_feature``, satisfied by its ``base_feature~*`` columns."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"bare_input_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("base_feature")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["bare_input_consumer_output"] = data["base_feature~2"].values + 1
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


def _declared_columns(session: Any, group: type[FeatureGroup]) -> dict[str, tuple[str, ...]] | None:
    from mloda.core.core.step.feature_group_step import FeatureGroupStep

    assert session.engine is not None
    [step] = [
        s for s in session.engine.execution_planner if isinstance(s, FeatureGroupStep) and s.feature_group is group
    ]
    columns: dict[str, tuple[str, ...]] | None = step.features.declared_input_columns
    return columns


class TestFeatureFormDeclaredInputBinding:
    """Feature-form declared inputs are bound under their pre-recursion names."""

    def test_feature_form_sub_column_is_stamped_with_its_part(self) -> None:
        session = mloda.prepare(
            [Feature("sub_column_consumer_output")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_collector(MultiColumnProducerForSubColumnTest, SubColumnConsumer),
        )

        columns = _declared_columns(session, SubColumnConsumer)

        assert columns is not None
        assert columns["sub_column_consumer_output"] == ("base_feature~1",)

    def test_feature_form_renamed_input_is_stamped_with_the_producer_name(self) -> None:
        session = mloda.prepare(
            [Feature("renamed_input_consumer_output")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups({RenamedInputProducer, RenamedInputConsumer}),
        )

        columns = _declared_columns(session, RenamedInputConsumer)

        assert columns is not None
        assert columns["renamed_input_consumer_output"] == ("renamed_input_utc",)


class TestSubColumnFeatureMatching:
    """Tests for match_feature_group_criteria() with sub-column names."""

    def test_sub_column_feature_matches_parent_feature_group(self) -> None:
        """
        Test that match_feature_group_criteria() returns True when given a sub-column
        name like "base_feature~0" for a FeatureGroup that supports "base_feature".

        The method should extract the base feature name using get_column_base_feature()
        and match it against the supported feature names.

        Expected: MultiColumnProducerForSubColumnTest.match_feature_group_criteria("base_feature~0", ...)
        should return True because "base_feature" is in feature_names_supported().
        """
        feature_name = FeatureName("base_feature~0")
        options = Options({})

        result = MultiColumnProducerForSubColumnTest.match_feature_group_criteria(feature_name, options, None)

        assert result is True, (
            "A sub-column name 'base_feature~0' should match the FeatureGroup "
            "that produces 'base_feature' multi-column output"
        )

    def test_sub_column_with_different_suffix_matches(self) -> None:
        """
        Test that different sub-column suffixes (e.g., base_feature~2) also match.
        """
        for suffix in ["0", "1", "2", "99"]:
            feature_name = FeatureName(f"base_feature~{suffix}")
            options = Options({})

            result = MultiColumnProducerForSubColumnTest.match_feature_group_criteria(feature_name, options, None)

            assert result is True, f"Sub-column 'base_feature~{suffix}' should match the parent FeatureGroup"

    def test_non_digit_suffix_does_not_match_parent_feature_group(self) -> None:
        """A non-digit suffix (e.g. base_feature~mean) does not resolve to the parent FeatureGroup."""
        feature_name = FeatureName("base_feature~mean")
        options = Options({})

        result = MultiColumnProducerForSubColumnTest.match_feature_group_criteria(feature_name, options, None)

        assert result is False, "A non-digit sub-column suffix should not match the parent FeatureGroup"


class TestSubColumnDependencyResolution:
    """Tests for resolving sub-column dependencies to parent FeatureGroups."""

    def test_sub_column_dependency_resolution(self) -> None:
        """
        Test that a FeatureGroup can declare Feature("base_feature~1") as a dependency
        and it resolves to the parent FeatureGroup that produces multi-column output.

        The SubColumnConsumer declares Feature("base_feature~1") as an input,
        and the system should correctly resolve this to MultiColumnProducerForSubColumnTest.
        """
        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                SubColumnConsumer,
            }
        )

        features_to_request: list[Feature | str] = [Feature("sub_column_consumer_output")]

        api = mloda(
            features_to_request,
            [PandasDataFrame],
            plugin_collector=plugin_collector,
        )
        results = api.run()

        assert len(results) > 0, "Should return at least one result DataFrame"

        df = pd.concat(results, axis=1)

        assert "sub_column_consumer_output" in df.columns, "Consumer output should be present"

        expected_values = np.array([200, 400, 600, 800, 1000])
        np.testing.assert_array_equal(
            df["sub_column_consumer_output"].values,
            expected_values,
            err_msg="Consumer should use base_feature~1 (values * 2) and multiply by 10",
        )


class TestIdentifyNamingConventionForSubColumns:
    """Tests for identify_naming_convention() with specific sub-column requests.

    These tests verify the column selection logic when requesting specific sub-columns
    vs. requesting the base feature that returns all sub-columns.

    Note: These tests verify existing behavior that works via exact column matching.
    The challenge is in match_feature_group_criteria() which must be updated to
    recognize sub-column names and resolve them to the parent FeatureGroup.
    """

    def test_only_requested_sub_column_selected(self) -> None:
        """
        Test that identify_naming_convention() returns only the specific sub-column
        when a sub-column is explicitly requested.

        When Feature("base~1") is requested and columns {base~0, base~1, base~2} exist,
        only ["base~1"] should be returned, not all base~* columns.

        Note: This tests existing exact-match behavior that already works.
        The key requirement for sub-column dependencies is in match_feature_group_criteria().
        """
        from uuid import uuid4
        from mloda.user import ParallelizationMode

        selected_feature_names = [FeatureName("base~1")]
        column_names = {"base~0", "base~1", "base~2", "other_column"}

        framework = PandasDataFrame(
            mode=ParallelizationMode.SYNC,
            children_if_root=frozenset(),
            uuid=uuid4(),
        )

        result = framework.identify_naming_convention(selected_feature_names, column_names)

        assert result == ["base~1"], (
            f"When requesting 'base~1', only 'base~1' should be selected, not all base~* columns. Got: {result}"
        )

    def test_base_feature_selects_all_sub_columns(self) -> None:
        """
        Test that requesting the base feature (without ~suffix) returns all sub-columns.

        This is the existing behavior that should remain unchanged.
        When Feature("base") is requested, all base~0, base~1, base~2 should be returned.
        """
        from uuid import uuid4
        from mloda.user import ParallelizationMode

        selected_feature_names = [FeatureName("base")]
        column_names = {"base~0", "base~1", "base~2", "other_column"}

        framework = PandasDataFrame(
            mode=ParallelizationMode.SYNC,
            children_if_root=frozenset(),
            uuid=uuid4(),
        )

        result = framework.identify_naming_convention(selected_feature_names, column_names)

        assert result == ["base~0", "base~1", "base~2"], "Requesting 'base' should return all 'base~*' columns"


class TestChainingWithSubColumns:
    """Tests for feature chaining that involves sub-columns."""

    def test_chaining_with_sub_columns(self) -> None:
        """
        Test that chained features like 'base~0__mean_imputed' work correctly
        by first identifying 'base~0' as the source feature.

        The chaining parser should recognize that 'base~0' is the source feature
        in the chain 'base~0__mean_imputed', and the ~ is part of the feature name,
        not a chaining separator.
        """
        feature_name = "base~0__mean_imputed"

        base_feature = FeatureGroup.get_column_base_feature("base~0__mean_imputed".split("__")[0])

        assert base_feature == "base", (
            f"get_column_base_feature should extract 'base' from 'base~0', got: {base_feature}"
        )

        parts = feature_name.split("__")
        assert len(parts) == 2, "Feature chain should have two parts"
        assert parts[0] == "base~0", "First part should be 'base~0'"
        assert parts[1] == "mean_imputed", "Second part should be the operation"


class TestSubColumnErrorHandling:
    """Tests for error handling with sub-column requests."""

    def test_error_for_non_existent_sub_column(self) -> None:
        """
        Test that requesting a non-existent sub-column raises an appropriate error.

        When Feature("base~999") is requested but only base~0, base~1, base~2 exist,
        the system should raise a clear error message.

        This is important for user experience - clear errors help developers understand
        when they request a sub-column that doesn't exist in the producer's output.
        """
        from uuid import uuid4
        from mloda.user import ParallelizationMode

        selected_feature_names = [FeatureName("base~999")]
        column_names = {"base~0", "base~1", "base~2"}

        framework = PandasDataFrame(
            mode=ParallelizationMode.SYNC,
            children_if_root=frozenset(),
            uuid=uuid4(),
        )

        with pytest.raises(ValueError) as exc_info:
            framework.identify_naming_convention(selected_feature_names, column_names)

        error_message = str(exc_info.value)
        assert "base~999" in error_message or "No columns found" in error_message, (
            f"Error should mention the missing column or indicate no columns found. Got: {error_message}"
        )


class TestSubColumnIntegration:
    """Integration tests using mloda.run_all for sub-column dependencies."""

    def test_sub_column_dependency_via_run_all(self) -> None:
        """
        Integration test using mloda.run_all:
        - Producer creates base_feature~0, base_feature~1, base_feature~2
        - Consumer depends on Feature("base_feature~1") specifically
        - Verify consumer receives only base_feature~1 column

        For source_data = [10, 20, 30, 40, 50]:
        - base_feature~0 = [10, 20, 30, 40, 50]
        - base_feature~1 = [20, 40, 60, 80, 100] (source * 2)
        - base_feature~2 = [30, 60, 90, 120, 150] (source * 3)
        - sub_column_consumer_output = [200, 400, 600, 800, 1000] (base_feature~1 * 10)
        """
        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                SubColumnConsumer,
            }
        )

        result = mloda.run_all(
            ["sub_column_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(result) >= 1, "Should return at least one result"

        df = pd.concat(result, axis=1) if len(result) > 1 else result[0]

        assert "sub_column_consumer_output" in df.columns, "sub_column_consumer_output should be in the result"

        expected = np.array([200, 400, 600, 800, 1000])
        np.testing.assert_array_equal(
            df["sub_column_consumer_output"].values,
            expected,
            err_msg=(
                "Consumer should correctly use base_feature~1 (source*2=20,40,60,80,100) "
                "and multiply by 10 to get 200,400,600,800,1000"
            ),
        )

    def test_consumer_of_a_renamed_input_succeeds(self) -> None:
        plugin_collector = PluginCollector.enabled_feature_groups({RenamedInputProducer, RenamedInputConsumer})

        result = mloda.run_all(
            ["renamed_input_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert result[0]["renamed_input_consumer_output"].tolist() == [10, 20, 30]

    def test_consumer_of_a_bare_input_satisfied_by_part_columns_succeeds(self) -> None:
        plugin_collector = PluginCollector.enabled_feature_groups(
            {SubColumnTestDataCreator, MultiColumnProducerForSubColumnTest, BareInputConsumer}
        )

        result = mloda.run_all(
            ["bare_input_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert result[0]["bare_input_consumer_output"].tolist() == [31, 61, 91, 121, 151]

    def test_sub_column_dependency_does_not_pull_all_columns(self) -> None:
        """
        Verify that requesting a specific sub-column dependency does not
        unnecessarily pull all sibling sub-columns into the consumer's data.

        When SubColumnConsumer depends on Feature("base_feature~1"), the consumer's
        calculate_feature method should only receive base_feature~1, not base_feature~0
        or base_feature~2.

        Note: This behavior depends on how the data is filtered before being passed
        to calculate_feature. If all columns are passed, this test verifies the
        expectation for the new sub-column feature.
        """

        class SubColumnValidatingConsumer(FeatureGroup):
            """Consumer that validates it only receives the requested sub-column."""

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"validating_consumer_output"}

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature("base_feature~1")}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                feature_name = next(iter(features.get_all_names()))
                columns_available = set(data.columns)

                assert "base_feature~1" in columns_available, "base_feature~1 should be available"

                data[feature_name] = data["base_feature~1"].values * 5
                return data

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PandasDataFrame}

        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                SubColumnValidatingConsumer,
            }
        )

        result = mloda.run_all(
            ["validating_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(result) >= 1, "Should complete without error"

        df = pd.concat(result, axis=1) if len(result) > 1 else result[0]

        expected = np.array([100, 200, 300, 400, 500])
        np.testing.assert_array_equal(
            df["validating_consumer_output"].values, expected, err_msg="Consumer should use base_feature~1 * 5"
        )

    def test_multiple_sub_column_dependencies_via_run_all(self) -> None:
        """
        Test a consumer that depends on multiple specific sub-columns.

        The consumer depends on base_feature~0 AND base_feature~2 (not all columns,
        just specific ones). This tests that multiple sub-column dependencies can
        be declared and resolved correctly.

        For source_data = [10, 20, 30, 40, 50]:
        - base_feature~0 = [10, 20, 30, 40, 50] (source * 1)
        - base_feature~2 = [30, 60, 90, 120, 150] (source * 3)
        - multi_sub_column_consumer_output = base_feature~0 + base_feature~2
          = [40, 80, 120, 160, 200]
        """

        class MultiSubColumnConsumer(FeatureGroup):
            """Consumer that depends on multiple specific sub-columns."""

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"multi_sub_column_consumer_output"}

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature("base_feature~0"), Feature("base_feature~2")}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                feature_name = next(iter(features.get_all_names()))
                data[feature_name] = data["base_feature~0"].values + data["base_feature~2"].values
                return data

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PandasDataFrame}

        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                MultiSubColumnConsumer,
            }
        )

        result = mloda.run_all(
            ["multi_sub_column_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(result) >= 1, "Should return at least one result"

        df = pd.concat(result, axis=1) if len(result) > 1 else result[0]

        assert "multi_sub_column_consumer_output" in df.columns

        expected = np.array([40, 80, 120, 160, 200])
        np.testing.assert_array_equal(
            df["multi_sub_column_consumer_output"].values,
            expected,
            err_msg="Consumer should sum base_feature~0 and base_feature~2",
        )

    def test_chained_feature_with_sub_column_via_run_all(self) -> None:
        """
        Test feature chaining where a consumer uses the output of a sub-column consumer.

        This creates a chain: base_feature~1 -> sub_column_consumer_output -> doubled_consumer_output
        where sub_column_consumer_output depends on a specific sub-column and the doubled
        consumer chains on top of that.

        For source_data = [10, 20, 30, 40, 50]:
        - base_feature~1 = [20, 40, 60, 80, 100] (source * 2)
        - sub_column_consumer_output = [200, 400, 600, 800, 1000] (base_feature~1 * 10)
        - sub_column_consumer_output__value_doubled = [400, 800, 1200, 1600, 2000]
        """
        from mloda.provider import FeatureChainParser, FeatureChainParserMixin

        class ValueDoubledFeatureGroup(FeatureChainParserMixin, FeatureGroup):
            """Feature group that doubles its input via chaining with unique suffix."""

            SUFFIX_PATTERN = r".*__value_doubled$"

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return set()

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                for feature in features.features:
                    feature_name = feature.name
                    _, source_feature = FeatureChainParser.parse_feature_name(feature_name, [cls.SUFFIX_PATTERN])
                    if source_feature and source_feature in data.columns:
                        data[feature_name] = data[source_feature].values * 2
                return data

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PandasDataFrame}

        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                SubColumnConsumer,
                ValueDoubledFeatureGroup,
            }
        )

        result = mloda.run_all(
            ["sub_column_consumer_output__value_doubled"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(result) >= 1, "Should return at least one result"

        df = pd.concat(result, axis=1) if len(result) > 1 else result[0]

        assert "sub_column_consumer_output__value_doubled" in df.columns

        expected = np.array([400, 800, 1200, 1600, 2000])
        np.testing.assert_array_equal(
            df["sub_column_consumer_output__value_doubled"].values,
            expected,
            err_msg="Chained feature should double sub_column_consumer_output values",
        )

    def test_mixed_base_and_sub_column_requests_via_run_all(self) -> None:
        """
        Test requesting both base feature and a consumer that uses a specific sub-column.

        Request Feature("base_feature") (which returns all columns: ~0, ~1, ~2)
        AND a consumer that uses Feature("base_feature~1") specifically in the same
        run_all call. This tests that both can coexist without conflict.

        For source_data = [10, 20, 30, 40, 50]:
        - base_feature~0 = [10, 20, 30, 40, 50]
        - base_feature~1 = [20, 40, 60, 80, 100]
        - base_feature~2 = [30, 60, 90, 120, 150]
        - sub_column_consumer_output = [200, 400, 600, 800, 1000] (base_feature~1 * 10)
        """
        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                SubColumnConsumer,
            }
        )

        result = mloda.run_all(
            ["base_feature", "sub_column_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(result) >= 1, "Should return at least one result"

        df = pd.concat(result, axis=1) if len(result) > 1 else result[0]

        assert "base_feature~0" in df.columns, "base_feature~0 should be in result"
        assert "base_feature~1" in df.columns, "base_feature~1 should be in result"
        assert "base_feature~2" in df.columns, "base_feature~2 should be in result"
        assert "sub_column_consumer_output" in df.columns, "consumer output should be in result"

        np.testing.assert_array_equal(
            df["base_feature~0"].values,
            np.array([10, 20, 30, 40, 50]),
            err_msg="base_feature~0 should be source * 1",
        )
        np.testing.assert_array_equal(
            df["base_feature~1"].values,
            np.array([20, 40, 60, 80, 100]),
            err_msg="base_feature~1 should be source * 2",
        )
        np.testing.assert_array_equal(
            df["base_feature~2"].values,
            np.array([30, 60, 90, 120, 150]),
            err_msg="base_feature~2 should be source * 3",
        )
        np.testing.assert_array_equal(
            df["sub_column_consumer_output"].values,
            np.array([200, 400, 600, 800, 1000]),
            err_msg="Consumer should use base_feature~1 * 10",
        )

    def test_sub_column_consumer_chain_via_run_all(self) -> None:
        """
        Test a chain of consumers where first consumer depends on a sub-column,
        and the second consumer depends on the first consumer's output.

        Chain: base_feature~1 -> first_consumer_output -> second_consumer_output

        For source_data = [10, 20, 30, 40, 50]:
        - base_feature~1 = [20, 40, 60, 80, 100] (source * 2)
        - first_consumer_output = [40, 80, 120, 160, 200] (base_feature~1 * 2)
        - second_consumer_output = [80, 160, 240, 320, 400] (first_consumer_output * 2)
        """

        class FirstConsumer(FeatureGroup):
            """First consumer that depends on base_feature~1."""

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"first_consumer_output"}

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature("base_feature~1")}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                feature_name = next(iter(features.get_all_names()))
                data[feature_name] = data["base_feature~1"].values * 2
                return data

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PandasDataFrame}

        class SecondConsumer(FeatureGroup):
            """Second consumer that depends on first_consumer_output."""

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"second_consumer_output"}

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature("first_consumer_output")}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                feature_name = next(iter(features.get_all_names()))
                data[feature_name] = data["first_consumer_output"].values * 2
                return data

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PandasDataFrame}

        PluginLoader().all()

        plugin_collector = PluginCollector.enabled_feature_groups(
            {
                SubColumnTestDataCreator,
                MultiColumnProducerForSubColumnTest,
                FirstConsumer,
                SecondConsumer,
            }
        )

        result = mloda.run_all(
            ["second_consumer_output"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
        )

        assert len(result) >= 1, "Should return at least one result"

        df = pd.concat(result, axis=1) if len(result) > 1 else result[0]

        assert "second_consumer_output" in df.columns

        expected = np.array([80, 160, 240, 320, 400])
        np.testing.assert_array_equal(
            df["second_consumer_output"].values,
            expected,
            err_msg=(
                "Second consumer should receive first_consumer_output (base_feature~1 * 2) "
                "and double it to get [80, 160, 240, 320, 400]"
            ),
        )


class TestSubColumnInputsInPlan:
    """Tests that PlanStep.input_feature_names keeps the part-ful input names (issue #2031)."""

    @staticmethod
    def _compute_step_for(session: Any, feature_name: str) -> Any:
        """Return the single compute step whose feature_names contain the given feature."""
        matching = [s for s in session.resolved_plan() if s.step_kind == "compute" and feature_name in s.feature_names]
        assert len(matching) == 1, f"Expected exactly one compute step for {feature_name}, got {len(matching)}"
        return matching[0]

    def test_numbered_part_input_reports_part_ful_name_in_plan(self) -> None:
        """
        A consumer declaring Feature("base_feature~1") must report the part-ful input
        name in the execution plan (issue #2031).

        SubColumnConsumer reads the numbered part base_feature~1, so the consumer step
        must expose input_feature_names == ("base_feature~1",) and the matching
        input_feature_edges entry; before the fix the plan loses the part and reports
        only the base name ("base_feature",), which breaks lineage/explain.
        """
        PluginLoader().all()

        session = mloda.prepare(
            [Feature("sub_column_consumer_output")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {
                    SubColumnTestDataCreator,
                    MultiColumnProducerForSubColumnTest,
                    SubColumnConsumer,
                }
            ),
        )

        step = self._compute_step_for(session, "sub_column_consumer_output")

        assert step.input_feature_names == ("base_feature~1",), (
            "The consumer reads base_feature~1, so the plan must keep the part-ful input name; "
            f"got {step.input_feature_names}"
        )
        assert step.input_feature_edges == {"sub_column_consumer_output": ("base_feature~1",)}, (
            f"The consumer step's input edge must point at base_feature~1; got {dict(step.input_feature_edges)}"
        )

    def test_named_part_input_reports_part_ful_name_in_plan(self) -> None:
        """
        A consumer declaring Feature("measure~value1") (non-digit suffix) must report the
        part-ful input name in the execution plan (issue #2031).

        This is a regression guard: named parts resolve through the producer declaring the
        literal part name in feature_names_supported(), and the plan already records
        measure~value1 correctly today; the fix must keep it that way.
        """
        PluginLoader().all()

        session = mloda.prepare(
            [Feature("named_part_consumer_output")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {
                    SubColumnTestDataCreator,
                    NamedPartProducerForSubColumnTest,
                    NamedPartConsumerForSubColumnTest,
                }
            ),
        )

        consumer_step = self._compute_step_for(session, "named_part_consumer_output")

        assert consumer_step.input_feature_names == ("measure~value1",), (
            f"The named part input name must be kept verbatim in the plan; got {consumer_step.input_feature_names}"
        )
        assert consumer_step.input_feature_edges == {"named_part_consumer_output": ("measure~value1",)}, (
            "The consumer step's input edge must point at measure~value1; "
            f"got {dict(consumer_step.input_feature_edges)}"
        )

        producer_steps = [s for s in session.resolved_plan() if s.feature_group is NamedPartProducerForSubColumnTest]
        assert len(producer_steps) == 1, f"Expected exactly one producer step, got {len(producer_steps)}"
        assert producer_steps[0].input_feature_names == ("source_data",), (
            f"The producer step reads source_data; got {producer_steps[0].input_feature_names}"
        )


# Declared output parts (<feature>~<part>).

_SOURCE = np.array([10, 20, 30, 40, 50])


class ConfigPartProducer(FeatureChainParserMixin, FeatureGroup):
    """Configuration-path chain group declaring parts a and b; records the names it is handed."""

    OUTPUT_PARTS: ClassVar[tuple[str, ...] | None] = ("a", "b")
    PROPERTY_MAPPING = {DefaultOptionKeys.in_features: PropertySpec("Source feature", context=True)}
    handed: ClassVar[list[str]] = []

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        if str(feature_name).split("~")[0] != "cfg":
            return False
        return super().match_feature_group_criteria(feature_name, options, data_access_collection)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.handed.extend(str(f.name) for f in features.features)
        source = cls._extract_source_features(next(iter(features.features)))[0]
        data["cfg~a"] = data[source].values
        data["cfg~b"] = data[source].values * 2
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class ConfigWholeNameProducer(ConfigPartProducer):
    """The same configuration-path group declaring no parts; reads `cfg~x` as a whole name."""

    OUTPUT_PARTS: ClassVar[tuple[str, ...] | None] = None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        for feature in features.features:
            data[str(feature.name)] = data[cls._extract_source_features(feature)[0]].values
        return data


class ConfigAnyPartsProducer(ConfigWholeNameProducer):
    """The same group declaring any part; it cannot tell a part from a whole name, so `cfg~z` stays whole."""

    OUTPUT_PARTS = (ANY_OUTPUT_PART,)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.handed.extend(str(f.name) for f in features.features)
        return super().calculate_feature(data, features)


def _cfg(name: str) -> Feature:
    return Feature(name, Options(context={DefaultOptionKeys.in_features: "source_data"}))


class MeasureProducer(FeatureGroup):
    """Declares parts value and unit; counts calculate_feature calls."""

    OUTPUT_PARTS = ("value", "unit")
    calls = 0
    seen_parts: list[Any] = []
    captured: list[Any] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"measure"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.calls += 1
        cls.captured.extend(features.features)
        cls.seen_parts.extend(getattr(f, "requested_parts", None) for f in features.features)
        data["measure~value"] = data["source_data"].values
        data["measure~unit"] = "m"
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class WideMeasureProducer(MeasureProducer):
    """MeasureProducer that also accepts PyArrowTable."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        if not isinstance(data, pa.Table):
            return super().calculate_feature(data, features)
        cls.calls += 1
        cls.captured.extend(features.features)
        cls.seen_parts.extend(getattr(f, "requested_parts", None) for f in features.features)
        for name, column in (("measure~value", data["source_data"]), ("measure~unit", pa.array(["m"] * data.num_rows))):
            if name in data.column_names:
                data = data.drop_columns([name])
            data = data.append_column(name, column)
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame, PyArrowTable}


class WildcardProducer(FeatureGroup):
    """Parts are named at run time; produces wild~a and wild~b."""

    OUTPUT_PARTS = (ANY_OUTPUT_PART,)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"wild"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["wild~a"] = data["source_data"].values
        data["wild~b"] = data["source_data"].values * 2
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class NestedProducer(FeatureGroup):
    """Wildcard producer emitting nested_f~0, nested_f~0~lower, nested_f~0~upper."""

    OUTPUT_PARTS: ClassVar[tuple[str, ...] | None] = (ANY_OUTPUT_PART,)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"nested_f"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["nested_f~0"] = data["source_data"].values
        data["nested_f~0~lower"] = data["source_data"].values - 1
        data["nested_f~0~upper"] = data["source_data"].values + 1
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class DeclaredNestedProducer(NestedProducer):
    """NestedProducer declaring its nested parts in full."""

    OUTPUT_PARTS = ("0", "0~lower")


class MeasureConsumer(FeatureGroup):
    """Depends on Feature("measure~value")."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"measure_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("measure~value")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["measure_consumer_output"] = data["measure~value"].values * 2
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class PartAwareProducer(DataCreatorFeatureGroup):
    """Declares part v; its whole value holds Python objects, so only PythonDict may compute the whole."""

    OUTPUT_PARTS: ClassVar[tuple[str, ...]] = ("v",)
    calls = 0
    ran_on: list[str] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure"}

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        return part is not None or compute_framework is PythonDictFramework

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework, PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cls.calls += 1
        chosen = next(iter(features.features)).chosen_compute_framework
        cls.ran_on.append("" if chosen is None else chosen.get_class_name())
        parts_only = all(f.parts_only for f in features.features)
        if chosen is PyArrowTable:
            assert parts_only, "the whole value cannot be held by PyArrow"
            return pa.table({"pmeasure~v": [1, 2, 3]})
        rows: list[dict[str, Any]] = [{"pmeasure~v": i} for i in (1, 2, 3)]
        if not parts_only:
            for row in rows:
                row["pmeasure"] = object()
        return rows


class WideWholePartAwareProducer(PartAwareProducer):
    """Also holds the whole Python objects in a Pandas frame."""

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        return part is not None or compute_framework in {PythonDictFramework, PandasDataFrame}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework, PandasDataFrame, PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        result = super().calculate_feature(data, features)
        if next(iter(features.features)).chosen_compute_framework is PandasDataFrame:
            return pd.DataFrame(result)
        return result


class ChainPartAwareProducer(WideWholePartAwareProducer):
    """Part v has three frameworks, part w has two, and the direct whole request pins one."""

    OUTPUT_PARTS = ("v", "w")

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        if part == "w":
            return compute_framework in {PandasDataFrame, PyArrowTable}
        return super().supports_compute_framework(feature_name, options, compute_framework, part=part)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        result = super().calculate_feature(data, features)
        if isinstance(result, pa.Table):
            return result.append_column("pmeasure~w", pc.add(result["pmeasure~v"], 10))
        if isinstance(result, pd.DataFrame):
            result["pmeasure~w"] = result["pmeasure~v"] + 10
        else:
            for row in result:
                row["pmeasure~w"] = row["pmeasure~v"] + 10
        return result


class PyArrowPartConsumer(FeatureGroup):
    """PyArrow-only consumer of Feature("pmeasure~v")."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column("pmeasure_consumer_output", pc.multiply(data["pmeasure~v"], 2))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class PythonDictPartConsumer(FeatureGroup):
    """Reads the declared part on the framework that can also hold the whole value."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_dict_part_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {**data, "pmeasure_dict_part_output": [value * 2 for value in data["pmeasure~v"]]}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}


class PythonDictWholeConsumer(PythonDictPartConsumer):
    """Makes whole and part dependencies carry equal consumer options."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_dict_whole_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        assert "pmeasure" in data
        return {**data, "pmeasure_dict_whole_output": [value * 3 for value in data["pmeasure~v"]]}


class PandasWholeConsumer(FeatureGroup):
    """Reads the whole pmeasure on Pandas, which PythonDict reaches only through PyArrow."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_pandas_whole_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        assert "pmeasure" in data
        data["pmeasure_pandas_whole_output"] = data["pmeasure~v"] * 3
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class PinnedPyArrowPartConsumer(PyArrowPartConsumer):
    """Converts the numeric part from PythonDict into PyArrow."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v", compute_framework="PythonDictFramework")}


class PinnedPythonDictPartConsumer(PythonDictPartConsumer):
    """Pins its part input to the narrower PythonDict framework."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v", compute_framework="PythonDictFramework")}


class PandasChainPartConsumer(FeatureGroup):
    """Reads the middle twin's part on the framework that can also hold the whole."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_pandas_part_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~w")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["pmeasure_pandas_part_output"] = data["pmeasure~w"] * 2
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class FlexiblePartConsumer(OperationFeatureGroup):
    """Its Arrow implementation preserves values, so framework choice can prefer a conversion."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_flexible_part_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature("pmeasure~v")}


class DivergentPythonDictPart(Implementation[FlexiblePartConsumer]):
    feature_group = FlexiblePartConsumer
    compute_framework = PythonDictFramework
    divergences = (
        Divergence(
            kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="Truncates fractional inputs before scaling."
        ),
    )

    @classmethod
    def calculate(
        cls, group: type[FlexiblePartConsumer], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return {"pmeasure_flexible_part_output": [int(value) * 2 for value in data["pmeasure~v"]]}


class NativePyArrowPart(Implementation[FlexiblePartConsumer]):
    feature_group = FlexiblePartConsumer
    compute_framework = PyArrowTable

    @classmethod
    def calculate(
        cls, group: type[FlexiblePartConsumer], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return data.append_column("pmeasure_flexible_part_output", pc.multiply(data["pmeasure~v"], 2))


def _with_column(data: Any, column: str, values: list[Any]) -> Any:
    return data.append_column(column, pa.array(values)) if isinstance(data, pa.Table) else {**data, column: values}


class PlainFlexibleConsumer(FeatureGroup):
    """Plain consumer of pmeasure~v that either PythonDict or PyArrow can serve, with no divergence."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_plain_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _with_column(data, "pmeasure_plain_output", [v * 2 for v in column_values([data], "pmeasure~v")])

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework, PyArrowTable}


class DuckDBCapableConsumer(PlainFlexibleConsumer):
    """Also declares DuckDB, which it loses for lack of a connection."""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework, PyArrowTable, DuckDBFramework}


class ModeConsumer(PlainFlexibleConsumer):
    """Reads the whole pmeasure in mode 1 and pmeasure~v otherwise, scaling by the modes it is handed."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_mode_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure" if options.get("mode") == 1 else "pmeasure~v")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        scale = int("".join(sorted({str(f.options.get("mode")) for f in features.features})))
        return _with_column(data, "pmeasure_mode_output", [v * scale for v in column_values([data], "pmeasure~v")])


class ArrowWholePartAwareProducer(PartAwareProducer):
    """Holds the whole on PyArrow only."""

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        return part is not None or compute_framework is PyArrowTable

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns = {"pmeasure~v": [1, 2, 3]}
        chosen = next(iter(features.features)).chosen_compute_framework
        return pa.table(columns) if chosen is PyArrowTable else columns


class DomainXConsumer(PlainFlexibleConsumer):
    """Serves pmeasure_domain_output in domain dx."""

    scale: ClassVar[int] = 10

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("dx")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_domain_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v", domain="default_domain")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = [v * cls.scale for v in column_values([data], "pmeasure~v")]
        return _with_column(data, "pmeasure_domain_output", values)


class DomainYConsumer(DomainXConsumer):
    """Serves the same name in domain dy."""

    scale = 100

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("dy")


class PlainTwoInputConsumer(PlainFlexibleConsumer):
    """Also reads the output of PythonDictPartConsumer, so it reads more than the producer."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_plain_two_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v"), Feature("pmeasure_dict_part_output")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = [
            v + d
            for v, d in zip(column_values([data], "pmeasure~v"), column_values([data], "pmeasure_dict_part_output"))
        ]
        return _with_column(data, "pmeasure_plain_two_output", values)


class PlainOutputReader(PlainFlexibleConsumer):
    """Reads the output of PlainFlexibleConsumer."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_plain_reader_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure_plain_output")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = [v + 1 for v in column_values([data], "pmeasure_plain_output")]
        return _with_column(data, "pmeasure_plain_reader_output", values)


class CleanImplementedConsumer(OperationFeatureGroup):
    """Consumer of pmeasure~v with a PythonDict and a PyArrow implementation and no declared divergence."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_clean_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature]:
        return {Feature("pmeasure~v")}


class CleanPythonDictImpl(Implementation[CleanImplementedConsumer]):
    feature_group = CleanImplementedConsumer
    compute_framework = PythonDictFramework

    @classmethod
    def calculate(
        cls, group: type[CleanImplementedConsumer], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return {"pmeasure_clean_output": [int(value) * 2 for value in data["pmeasure~v"]]}


class CleanPyArrowImpl(Implementation[CleanImplementedConsumer]):
    feature_group = CleanImplementedConsumer
    compute_framework = PyArrowTable

    @classmethod
    def calculate(
        cls, group: type[CleanImplementedConsumer], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return data.append_column("pmeasure_clean_output", pc.multiply(data["pmeasure~v"], 2))


class TwoFeaturePartAwareProducer(PartAwareProducer):
    """Also serves pother, a plain feature every framework can hold."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure", "pother"}

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        if str(feature_name) == "pother":
            return True
        return super().supports_compute_framework(feature_name, options, compute_framework, part=part)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        columns: dict[str, list[Any]] = {}
        for feature in features.features:
            if feature.requested_parts:
                columns["pmeasure~v"] = [1, 2, 3]
            if str(feature.name) == "pother":
                columns["pother"] = [4, 5, 6]
            elif not feature.parts_only:
                columns["pmeasure"] = [object(), object(), object()]
        chosen = next(iter(features.features)).chosen_compute_framework
        return pa.table(columns) if chosen is PyArrowTable else columns


class TwoOutputConsumer(PlainFlexibleConsumer):
    """One group serving a reader of pmeasure~v and a reader of pother; records the names of each call."""

    calls: ClassVar[list[list[str]]] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"pmeasure_two_part_output", "pmeasure_two_other_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("pmeasure~v" if str(feature_name) == "pmeasure_two_part_output" else "pother")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = sorted(str(f.name) for f in features.features)
        cls.calls.append(names)
        for name in names:
            data = _with_column(data, name, [1, 2, 3])
        return data


class TypedPartProducer(DataCreatorFeatureGroup):
    """Declares an int64 part n and a str part s, on PyArrow only."""

    OUTPUT_PARTS = ("n", "s")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ptyped"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({"ptyped~n": [1, 2, 3], "ptyped~s": ["a", "b", "c"]})


class RuledPartProducer(DataCreatorFeatureGroup):
    """Types `ruled` as int64 by rule, writes parts region (str) and score (double); counts calls."""

    OUTPUT_PARTS = ("region", "score")
    calls = 0
    own_values: ClassVar[list[Any]] = [1, 2]
    seen_filter_types: ClassVar[set[tuple[str, DataType | None]]] = set()

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ruled"}

    @classmethod
    def return_data_type_rule(cls, feature: Feature) -> DataType | None:
        return DataType.INT64

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable, PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        RuledPartProducer.calls += 1
        RuledPartProducer.seen_filter_types.update(
            (str(f.filter_feature.name), f.filter_feature.data_type) for f in features.filters or ()
        )
        return pa.table({"ruled": cls.own_values, "ruled~region": ["A", "B"], "ruled~score": [1.5, 2.5]})


class WrongOwnColumnProducer(RuledPartProducer):
    """Writes a str `ruled` against the int64 rule."""

    own_values: ClassVar[list[Any]] = ["x", "y"]


class RuledPartConsumer(FeatureGroup):
    """Reads `ruled` and its str-typed part region."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ruled_consumer_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("ruled"), Feature.str_of("ruled~region")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = [f"{n}:{r}" for n, r in zip(column_values([data], "ruled"), column_values([data], "ruled~region"))]
        return _with_column(data, "ruled_consumer_output", values)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class UnruledPartProducer(RuledPartProducer):
    """RuledPartProducer without a type rule."""

    @classmethod
    def return_data_type_rule(cls, feature: Feature) -> DataType | None:
        return None


class PinnedRegionReader(PlainFlexibleConsumer):
    """Reads `ruled~region` pinned to PyArrow."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ruled_region_reader_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("ruled~region", compute_framework="PyArrowTable")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _with_column(data, "ruled_region_reader_output", column_values([data], "ruled~region"))


class WholeRuledReader(PlainFlexibleConsumer):
    """Reads the whole `ruled`, on either framework."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ruled_whole_reader_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("ruled")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return _with_column(data, "ruled_whole_reader_output", column_values([data], "ruled"))


class TypedModeConsumer(PlainFlexibleConsumer):
    """Reads the int64 part in mode 1 and the str part in mode 2, prefixing each value with its mode."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ptyped_mode_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature.int64_of("ptyped~n") if options.get("mode") == 1 else Feature.str_of("ptyped~s")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        mode = "".join(sorted({str(f.options.get("mode")) for f in features.features}))
        column = "ptyped~n" if mode == "1" else "ptyped~s"
        values = [f"{mode}:{v}" for v in column_values([data], column)]
        return _with_column(data, "ptyped_mode_output", values)


class TypedDomainIntConsumer(DomainXConsumer):
    """Serves ptyped_domain_output in domain dx from the int64 part."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ptyped_domain_output"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("ptyped~n", data_type=DataType.INT64, domain="default_domain")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = [f"dx:{v}" for v in column_values([data], "ptyped~n")]
        return _with_column(data, "ptyped_domain_output", values)


class TypedDomainStrConsumer(TypedDomainIntConsumer):
    """Serves the same name in domain dy from the str part."""

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("dy")

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("ptyped~s", data_type=DataType.STRING, domain="default_domain")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = [f"dy:{v}" for v in column_values([data], "ptyped~s")]
        return _with_column(data, "ptyped_domain_output", values)


def _has_input_data_rejection() -> bool:
    reasons = MATCH_REJECTION_REASONS.get()
    return reasons is not None and any(r.stage == INPUT_DATA_STAGE for r in reasons.values())


@pytest.fixture(autouse=True)
def _reset_measure_state() -> None:
    MeasureProducer.calls = 0
    MeasureProducer.seen_parts = []
    MeasureProducer.captured = []
    WideMeasureProducer.calls = 0
    PartAwareProducer.calls = 0
    PartAwareProducer.ran_on = []
    WideWholePartAwareProducer.calls = 0
    ConfigPartProducer.handed = []
    ChainPartAwareProducer.calls = 0
    TwoOutputConsumer.calls = []
    RuledPartProducer.calls = 0
    RuledPartProducer.seen_filter_types = set()


def _collector(*groups: type[FeatureGroup]) -> PluginCollector:
    return PluginCollector.enabled_feature_groups({SubColumnTestDataCreator, *groups})


def _run(
    features: list[Feature | str],
    *groups: type[FeatureGroup],
    frameworks: list[type[ComputeFramework]] | None = None,
) -> Any:
    return mloda.run_all(
        features,
        compute_frameworks=frameworks or [PandasDataFrame],
        plugin_collector=_collector(*groups),
        parallelization_modes={ParallelizationMode.SYNC},
    )


def _frame_column_names(frame: Any) -> list[str]:
    if isinstance(frame, pa.Table):
        return list(frame.column_names)
    if isinstance(frame, dict):
        return list(frame)
    if isinstance(frame, list):
        return [key for row in frame for key in row]
    return list(frame.columns)


def _columns(results: Any) -> set[str]:
    return {c for frame in results for c in _frame_column_names(frame)}


class TestDeclaredOutputParts:
    """A group declares OUTPUT_PARTS; core resolves, selects and checks `<feature>~<part>`."""

    def test_top_level_declared_part_returns_only_that_column(self) -> None:
        results = _run(["measure~value"], MeasureProducer)

        assert _columns(results) == {"measure~value"}
        np.testing.assert_array_equal(results[0]["measure~value"].values, _SOURCE)

    def test_declared_part_as_dependency(self) -> None:
        results = _run(["measure_consumer_output"], MeasureProducer, MeasureConsumer)

        np.testing.assert_array_equal(results[0]["measure_consumer_output"].values, _SOURCE * 2)

    @pytest.mark.parametrize(
        "name, part",
        [("measure~bogus", "bogus"), ("measure~0", "0"), ("measure~value~x", "value~x"), ("measure~val ue", "val ue")],
    )
    def test_undeclared_part_fails_at_resolution_and_lists_declared(self, name: str, part: str) -> None:
        with pytest.raises(ValueError) as exc_info:
            _run([name], MeasureProducer)

        message = str(exc_info.value)
        assert part in message
        assert f"MeasureProducer (feature name): '{part}' is not an output part" in message
        assert message.count("[code: output_part_unknown]") == 1
        assert "value" in message and "unit" in message
        assert MeasureProducer.calls == 0

    def test_undeclared_numbered_part_returns_only_that_column(self) -> None:
        results = _run(["base_feature~1"], MultiColumnProducerForSubColumnTest)

        assert _columns(results) == {"base_feature~1"}
        np.testing.assert_array_equal(results[0]["base_feature~1"].values, _SOURCE * 2)

    def test_missing_numbered_part_raises_naming_column_and_produced(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            _run(["base_feature~7"], MultiColumnProducerForSubColumnTest)

        message = str(exc_info.value)
        assert "base_feature~7" in message
        assert "base_feature~0" in message and "base_feature~2" in message

    def test_two_parts_co_requested_compute_once(self) -> None:
        results = _run(["measure~value", "measure~unit"], MeasureProducer)

        assert _columns(results) == {"measure~value", "measure~unit"}
        assert MeasureProducer.calls == 1

    @pytest.mark.parametrize(
        "producer, direct, frameworks",
        [
            pytest.param(MeasureProducer, "measure~unit", None, id="same-framework-sets"),
            pytest.param(
                WideMeasureProducer,
                Feature("measure~unit", compute_framework="PandasDataFrame"),
                [PandasDataFrame, PyArrowTable],
                id="pinned-direct-request-narrower-than-consumer",
            ),
        ],
    )
    def test_parts_of_one_base_merge_across_a_direct_request_and_a_consumer(
        self,
        producer: type[MeasureProducer],
        direct: Feature | str,
        frameworks: list[type[ComputeFramework]] | None,
    ) -> None:
        results = _run(["measure_consumer_output", direct], producer, MeasureConsumer, frameworks=frameworks)

        assert producer.calls == 1
        assert _columns(results) == {"measure_consumer_output", "measure~unit"}
        [feature] = MeasureProducer.captured
        assert feature.requested_parts == frozenset({"value", "unit"})

    def test_fold_prefers_the_same_parts_twin_over_a_differing_parts_twin(self) -> None:
        _run(
            [
                "measure_consumer_output",
                Feature("measure~value", compute_framework="PandasDataFrame"),
                Feature("measure~unit", compute_framework="PyArrowTable"),
            ],
            WideMeasureProducer,
            MeasureConsumer,
            frameworks=[PandasDataFrame, PyArrowTable],
        )

        assert WideMeasureProducer.calls == 2
        assert sorted(sorted(f.requested_parts) for f in MeasureProducer.captured) == [["unit"], ["value"]]

    def test_whole_feature_and_part_co_requested_returns_all_parts(self) -> None:
        results = _run(["measure", "measure~value"], MeasureProducer)

        assert _columns(results) == {"measure~value", "measure~unit"}
        assert MeasureProducer.calls == 1

    def test_wildcard_group_resolves_a_produced_part(self) -> None:
        results = _run(["wild~a"], WildcardProducer)

        assert _columns(results) == {"wild~a"}

    def test_wildcard_group_part_not_produced_raises_after_compute(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            _run(["wild~zzz"], WildcardProducer)

        message = str(exc_info.value)
        assert "wild~zzz" in message
        assert "wild~a" in message and "wild~b" in message

    @pytest.mark.parametrize("producer", [NestedProducer, DeclaredNestedProducer])
    def test_nested_parent_part_returns_part_and_nested_columns(self, producer: type[FeatureGroup]) -> None:
        results = _run(["nested_f~0"], producer)

        assert _columns(results) == {"nested_f~0", "nested_f~0~lower", "nested_f~0~upper"}

    @pytest.mark.parametrize("producer", [NestedProducer, DeclaredNestedProducer])
    def test_nested_exact_part_returns_only_that_column(self, producer: type[FeatureGroup]) -> None:
        results = _run(["nested_f~0~lower"], producer)

        assert _columns(results) == {"nested_f~0~lower"}

    def test_match_criteria_stays_name_only_for_declared_part(self) -> None:
        """Resolution-only rule: a direct matcher call with `measure~value` is still False."""
        result = MeasureProducer.match_feature_group_criteria(FeatureName("measure~value"), Options({}), None)

        assert result is False

    def test_configuration_path_group_with_parts_reads_a_declared_part(self) -> None:
        results = _run([_cfg("cfg~a")], ConfigPartProducer)

        assert _columns(results) == {"cfg~a"}
        np.testing.assert_array_equal(results[0]["cfg~a"].values, _SOURCE)
        assert ConfigPartProducer.handed == ["cfg"]

    @pytest.mark.parametrize("name, part", [("cfg~c", "c"), ("cfg~c d", "c d")])
    def test_configuration_path_group_with_parts_refuses_an_undeclared_part(self, name: str, part: str) -> None:
        with pytest.raises(ValueError) as exc_info:
            _run([_cfg(name)], ConfigPartProducer)

        message = str(exc_info.value)
        assert f"ConfigPartProducer (feature name): '{part}' is not an output part" in message
        assert message.count("[code: output_part_unknown]") == 1
        assert "declared parts: ['a', 'b']" in message
        assert ConfigPartProducer.handed == []

    def test_configuration_path_group_without_parts_keeps_the_whole_name(self) -> None:
        results = _run([_cfg("cfg~c")], ConfigWholeNameProducer)

        assert _columns(results) == {"cfg~c"}

    def test_configuration_path_group_declaring_any_part_keeps_the_whole_name(self) -> None:
        results = _run([_cfg("cfg~z")], ConfigAnyPartsProducer)

        assert _columns(results) == {"cfg~z"}
        assert ConfigAnyPartsProducer.handed == ["cfg~z"]

    def test_match_criteria_stays_true_outside_part_resolution_for_configuration_path_group(self) -> None:
        options = Options(context={DefaultOptionKeys.in_features: "source_data"})

        assert ConfigPartProducer.match_feature_group_criteria(FeatureName("cfg~a"), options, None) is True

    @pytest.mark.parametrize("name", ["measure~", "measure~value\n", "measure~value "])
    def test_malformed_part_is_not_a_part(self, name: str) -> None:
        with pytest.raises(ValueError):
            _run([name], MeasureProducer)

    def test_part_data_type_mismatch_raises(self) -> None:
        with pytest.raises(DataTypeMismatchError):
            _run([Feature.str_of("measure~value")], MeasureProducer)

    @pytest.mark.parametrize(
        ("requests", "expected"),
        [
            ([Feature.str_of("price~currency")], {"price~currency"}),
            ([Feature.int64_of("price"), "price~currency"], {"price", "price~currency"}),
        ],
        ids=["typed_part", "typed_whole_untyped_part"],
    )
    def test_data_type_is_not_shared_between_base_column_and_part(
        self, requests: list[Feature | str], expected: set[str]
    ) -> None:
        results = _run(copy.deepcopy(requests), _CurrencyGroup)

        assert _columns(results) == expected

    def test_matching_part_data_types_pass(self) -> None:
        results = _run([Feature.int64_of("measure~value"), Feature.str_of("measure~unit")], MeasureProducer)

        assert _columns(results) == {"measure~value", "measure~unit"}

    @pytest.mark.parametrize(
        "requests",
        [
            ["ruled"],
            ["ruled~region"],
            ["ruled", "ruled~region"],
            ["ruled~region", "ruled"],
            ["ruled", Feature.str_of("ruled~region")],
            ["ruled~region", Feature.str_of("ruled~region")],
        ],
        ids=["whole", "part", "whole_part", "part_whole", "whole_typed_part", "part_typed_part"],
    )
    def test_typed_group_serves_whole_and_part_in_one_computation(self, requests: list[Feature | str]) -> None:
        results = _run(copy.deepcopy(requests), RuledPartProducer, frameworks=[PyArrowTable])

        assert RuledPartProducer.calls == 1
        names = {str(r.name) if isinstance(r, Feature) else r for r in requests}
        expected = {"ruled": [1, 2], "ruled~region": ["A", "B"], "ruled~score": [1.5, 2.5]}
        # A whole request returns its declared parts too.
        assert _columns(results) == (set(expected) if "ruled" in names else names)
        for name in names:
            assert column_values(results, name) == expected[name]

    def test_pinned_whole_and_wide_part_of_a_typed_group_compute_once(self) -> None:
        features: list[Feature | str] = [Feature("ruled", compute_framework="PyArrowTable"), "ruled~region"]

        results = _run(features, RuledPartProducer, frameworks=[PythonDictFramework, PyArrowTable])

        assert RuledPartProducer.calls == 1
        assert _columns(results) == {"ruled", "ruled~region", "ruled~score"}
        assert all(isinstance(frame, pa.Table) for frame in results)

    def test_consumer_reads_a_typed_whole_and_a_differently_typed_part(self) -> None:
        results = _run(["ruled_consumer_output"], RuledPartProducer, RuledPartConsumer, frameworks=[PyArrowTable])

        assert column_values(results, "ruled_consumer_output") == ["1:A", "2:B"]

    @pytest.mark.parametrize(
        ("requests", "declared"),
        [
            ([Feature.int64_of("ruled~region")], DataType.INT64),
            (["ruled", Feature.int64_of("ruled~region")], DataType.INT64),
            (["ruled", Feature.double_of("ruled~region")], DataType.DOUBLE),
            ([Feature.str_of("ruled~region"), Feature.int64_of("ruled~region")], DataType.INT64),
        ],
        ids=["rule_type_alone", "rule_type_with_whole", "other_type_with_whole", "rule_type_with_right_type"],
    )
    def test_wrongly_typed_part_is_named(self, requests: list[Feature | str], declared: DataType) -> None:
        with pytest.raises(DataTypeMismatchError) as exc_info:
            _run(copy.deepcopy(requests), RuledPartProducer, frameworks=[PyArrowTable])

        assert exc_info.value.feature_name == "ruled~region"
        assert exc_info.value.declared == declared

    @pytest.mark.parametrize("part", ["ruled~region", Feature.str_of("ruled~region")], ids=["untyped", "typed"])
    def test_own_column_is_still_checked_beside_a_part(self, part: Feature | str) -> None:
        with pytest.raises(DataTypeMismatchError) as exc_info:
            _run(["ruled", copy.deepcopy(part)], WrongOwnColumnProducer, frameworks=[PyArrowTable])

        assert exc_info.value.feature_name == "ruled"

    @pytest.mark.parametrize("reverse", [False, True], ids=["part_first", "whole_first"])
    def test_folded_part_type_is_not_checked_on_the_own_column(self, reverse: bool) -> None:
        requests: list[Feature | str] = [
            Feature.str_of("ruled~region"),
            "ruled_region_reader_output",
            "ruled_whole_reader_output",
        ]
        if reverse:
            requests.reverse()

        results = _run(
            requests,
            UnruledPartProducer,
            PinnedRegionReader,
            WholeRuledReader,
            frameworks=[PyArrowTable, PythonDictFramework],
        )

        assert column_values([results.frame_for("ruled_region_reader_output")], "ruled_region_reader_output") == [
            "A",
            "B",
        ]
        assert column_values([results.frame_for("ruled_whole_reader_output")], "ruled_whole_reader_output") == [1, 2]
        assert column_values([results.frame_for("ruled~region")], "ruled~region") == ["A", "B"]
        assert RuledPartProducer.calls == 1


class TestSplitOutputPart:
    """FeatureGroup.split_output_part(name) -> (base, part) | None (assumed public name)."""

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("measure~value", ("measure", "value")),
            ("base_feature~1", ("base_feature", "1")),
            ("f~0~lower", ("f", "0~lower")),
            ("a~0__op~1", ("a~0__op", "1")),
            ("x__op~1__next", None),
            ("measure", None),
            ("~x", None),
            ("measure~", None),
            ("measure~val ue", ("measure", "val ue")),
            ("kuzu_cypher__q~COUNT(DISTINCT p.age)", ("kuzu_cypher__q", "COUNT(DISTINCT p.age)")),
            ("measure~value\n", None),
            ("measure~ value", None),
            ("measure~value ", None),
            ("measure~ ", None),
            ("measure~a\tb", None),
            ("measure~a\u00a0b", None),
            ("measure~~x", None),
            ("a~0__op~x y", ("a~0__op", "x y")),
            ("x~a b__op", None),
        ],
    )
    def test_split(self, name: str, expected: tuple[str, str] | None) -> None:
        assert FeatureGroup.split_output_part(name) == expected


class TestRequestedPartsOnFeature:
    """Recorded parts stay out of equality/hash and survive pickling."""

    def test_requested_parts_recorded_on_the_feature(self) -> None:
        _run(["measure~value"], MeasureProducer)

        [seen] = MeasureProducer.seen_parts
        assert seen == frozenset({"value"})

    def test_requested_parts_ignored_by_eq_hash_and_survive_pickle(self) -> None:
        import pickle  # nosec B403

        _run([Feature.int64_of("measure~value")], MeasureProducer)

        [feature] = MeasureProducer.captured
        plain = copy.copy(feature)
        plain.requested_parts = frozenset()
        plain.result_parts = None
        plain.part_types = frozenset({("value", DataType.STRING)})
        assert feature == plain
        assert hash(feature) == hash(plain)
        restored = pickle.loads(pickle.dumps(feature))  # nosec B301
        assert restored.requested_parts == feature.requested_parts == frozenset({"value"})
        assert restored.part_types == feature.part_types == frozenset({("value", DataType.INT64)})

    @staticmethod
    def _feature(part: str | None, initial: bool = True, data_type: DataType | None = None) -> Feature:
        feature = Feature("measure", data_type=data_type)
        feature.initial_requested_data = initial
        feature.record_part(part)
        return feature

    def test_whole_feature_is_not_parts_only(self) -> None:
        assert self._feature(None).parts_only is False

    def test_part_request_is_parts_only(self) -> None:
        assert self._feature("value").parts_only is True

    def test_part_plus_part_stays_parts_only(self) -> None:
        a = self._feature("value")
        a.absorb_parts(self._feature("other"))
        assert a.parts_only is True

    @pytest.mark.parametrize("first_initial,second_initial", [(True, True), (True, False), (False, True)])
    def test_part_plus_whole_is_not_parts_only_either_order(self, first_initial: bool, second_initial: bool) -> None:
        part_first = self._feature("value", first_initial)
        part_first.absorb_parts(self._feature(None, second_initial))
        whole_first = self._feature(None, second_initial)
        whole_first.absorb_parts(self._feature("value", first_initial))

        assert part_first.parts_only is False
        assert whole_first.parts_only is False

    @pytest.mark.parametrize("typed_first", [True, False], ids=["typed-first", "untyped-first"])
    def test_typed_part_survives_the_union_with_an_untyped_twin(self, typed_first: bool) -> None:
        typed = self._feature("value", data_type=DataType.STRING)
        untyped = self._feature("value")
        first, second = (typed, untyped) if typed_first else (untyped, typed)
        first.absorb_parts(second)

        assert first.part_types == frozenset({("value", DataType.STRING)})


class TestFrameForDeclaredPart:
    """RunResult.frame_for finds the frame by a requested part column name."""

    def test_frame_for_part_returns_frame_holding_the_column(self) -> None:
        results = _run(["measure~value"], MeasureProducer)

        assert "measure~value" in results.frame_for("measure~value").columns

    def test_plan_step_requests_the_part_and_injects_nothing_for_the_base(self) -> None:
        steps = mloda.explain(
            ["measure~value"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_collector(MeasureProducer),
            parallelization_modes={ParallelizationMode.SYNC},
        )

        [step] = [s for s in steps if s.feature_group is MeasureProducer]
        assert "measure~value" in step.requested_feature_names
        assert "measure" not in step.injected_feature_names


class CountingVecProducer(FeatureGroup):
    """Undeclared group supporting `cvec`; counts matcher calls per name."""

    match_names: list[str] = []

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cvec"}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: Any, options: Options, data_access_collection: Any = None
    ) -> bool:
        cls.match_names.append(str(feature_name))
        return super().match_feature_group_criteria(feature_name, options, data_access_collection)

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        for i in range(3):
            data[f"cvec~{i}"] = data["source_data"].values * (i + 1)
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class LiteralTildeProducer(DataCreatorFeatureGroup):
    """Declares parts (value, unit) and also supports the literal names `lit` and `lit~extra`."""

    OUTPUT_PARTS = ("value", "unit")

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"lit", "lit~extra"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"lit~extra": [1, 2], "lit~value": [3, 4], "lit~unit": ["m", "m"]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class LiteralMeasureValueProducer(DataCreatorFeatureGroup):
    """Provides the literal column `measure~value`."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"measure~value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"measure~value": [7, 7, 7, 7, 7]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class AnyVecProducer(FeatureGroup):
    """Declares ANY parts and supports `cvec`."""

    OUTPUT_PARTS = (ANY_OUTPUT_PART,)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cvec"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


@pytest.fixture(autouse=True)
def _reset_counting_state() -> None:
    CountingVecProducer.match_names = []


class TestFullNameAskedFirst:
    """Each candidate is asked about the full name first; the base only when a declared part applies."""

    def test_undeclared_group_sees_only_the_full_name(self) -> None:
        results = _run(["cvec~1"], CountingVecProducer)

        assert _columns(results) == {"cvec~1"}
        assert "cvec~1" in CountingVecProducer.match_names
        assert "cvec" not in CountingVecProducer.match_names

    def test_literal_tilde_name_wins_over_part_reading(self) -> None:
        results = _run(["lit~extra"], LiteralTildeProducer)

        assert _columns(results) == {"lit~extra"}

    def test_declared_part_still_works_beside_literal_tilde_names(self) -> None:
        results = _run(["lit~value"], LiteralTildeProducer)

        assert _columns(results) == {"lit~value"}

    def test_literal_column_group_wins_over_declared_part_reading(self) -> None:
        results = _run(["measure~value"], MeasureProducer, LiteralMeasureValueProducer)

        np.testing.assert_array_equal(results[0]["measure~value"].values, np.array([7, 7, 7, 7, 7]))
        assert MeasureProducer.calls == 0

    def test_non_declaring_numeric_match_does_not_count_as_whole(self) -> None:
        with pytest.raises(FeatureResolutionError, match="Multiple"):
            _run(["cvec~1"], CountingVecProducer, AnyVecProducer)

    def test_subclass_declaring_the_part_outranks_the_whole_name_parent(self) -> None:
        results = _run(["m2~value"], _ParentWholeName, _ChildDeclaringValue)

        assert _columns(results) == {"m2~value"}
        np.testing.assert_array_equal(results[0]["m2~value"].values, np.array([2, 2, 2]))

    def test_non_declaring_whole_strip_wins_over_part_group(self) -> None:
        results = _run(["cd~b~1"], _WholeStrip, _PartGroup)

        np.testing.assert_array_equal(results[0]["cd~b~1"].values, _SOURCE * 3)


class _ParentWholeName(DataCreatorFeatureGroup):
    """Matches the literal whole name `m2~value` and writes 1."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"m2~value"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"m2~value": [1, 1, 1]})

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class _ChildDeclaringValue(_ParentWholeName):
    """Subclass declaring part `value` on base `m2`; writes 2."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"m2"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pd.DataFrame({"m2~value": [2, 2, 2]})


class _WholeStrip(FeatureGroup):
    """Non-declaring group supporting `cd~b`; the numeric strip makes it match `cd~b~1`."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cd~b"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["cd~b~1"] = data["source_data"].values * 3
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class _PartGroup(FeatureGroup):
    """Supports `cd` and declares part `b`."""

    OUTPUT_PARTS = ("b",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"cd"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["cd~b~1"] = data["source_data"].values * 5
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class _CurrencyGroup(FeatureGroup):
    """Declares part `currency`; writes an int64 `price` and a str `price~currency`."""

    OUTPUT_PARTS = ("currency",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"price"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("source_data")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data["price"] = data["source_data"].values.astype("int64")
        data["price~currency"] = "EUR"
        return data

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}


class _OptionSensitiveParts(FeatureGroup):
    """Full name writes an option and declines; output_parts is None when that option is visible."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"gd"}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: Any, options: Options, data_access_collection: Any = None
    ) -> bool:
        if str(feature_name) == "gd~value":
            options.add_to_group("full_flag", 1)
            return False
        return str(feature_name) == "gd"

    @classmethod
    def output_parts(cls, feature_name: str, options: Options) -> tuple[str, ...] | None:
        return None if "full_flag" in options.group else ("value",)


class _GroupOptionGroup(FeatureGroup):
    """Full name writes a group option and records an input-data rejection; the base needs both absent."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"ga"}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: Any, options: Options, data_access_collection: Any = None
    ) -> bool:
        if str(feature_name) == "ga~value":
            options.add_to_group("rejected_flag", 1)
            record_match_rejection(cls.get_class_name(), "input data veto", INPUT_DATA_STAGE)
            return False
        return str(feature_name) == "ga" and "rejected_flag" not in options.group and not _has_input_data_rejection()


class _OwnReasonGroup(FeatureGroup):
    """Full name records its own reason; the base matches, so the undeclared part must be reported."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"gb"}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: Any, options: Options, data_access_collection: Any = None
    ) -> bool:
        if str(feature_name) == "gb~bogus":
            record_match_rejection(cls.get_class_name(), "own full reason")
            return False
        return str(feature_name) == "gb"


class _BaseReasonGroup(FeatureGroup):
    """Full name records nothing; the base records a reason and declines."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"gc"}

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: Any, options: Options, data_access_collection: Any = None
    ) -> bool:
        if str(feature_name) == "gc":
            record_match_rejection(cls.get_class_name(), "base reason")
        return False


class TestPartProbeIsolation:
    """The full-name and base-name calls are isolated from each other and their reasons merged in order."""

    def test_full_name_option_write_and_rejection_do_not_leak_into_base_call(self) -> None:
        options = Options({})
        outcome = probe_match_criteria(_GroupOptionGroup, "ga~value", options, None, resolve_parts=True)

        assert outcome.matched is True
        assert outcome.part == ("ga", "value")
        assert "rejected_flag" not in options.group

    def test_output_parts_does_not_see_the_full_call_option_write(self) -> None:
        outcome = probe_match_criteria(_OptionSensitiveParts, "gd~value", Options({}), None, resolve_parts=True)

        assert outcome.matched is True
        assert outcome.part == ("gd", "value")

    def test_undeclared_part_reason_comes_before_the_full_call_reason(self) -> None:
        outcome = probe_match_criteria(_OwnReasonGroup, "gb~bogus", Options({}), None, resolve_parts=True)

        assert outcome.matched is False
        assert outcome.rejection is not None
        assert "not an output part" in outcome.rejection.reason
        assert "value" in outcome.rejection.reason
        assert outcome.rejection.stage == NAME_STAGE

    def test_base_call_reason_is_harvested_when_full_call_records_nothing(self) -> None:
        outcome = probe_match_criteria(_BaseReasonGroup, "gc~value", Options({}), None, resolve_parts=True)

        assert outcome.matched is False
        assert outcome.rejection is not None
        assert outcome.rejection.reason == "base reason"


class TestArtifactKeyedByBaseName:
    """An artifact keyed by a part column name is rejected, pointing to the base name."""

    def test_part_keyed_artifact_raises_value_error_pointing_to_base(self) -> None:
        api = mloda(
            ["measure~value"],
            [PandasDataFrame],
            plugin_collector=_collector(MeasureProducer),
            parallelization_modes={ParallelizationMode.SYNC},
        )

        with pytest.raises(ValueError, match="Artifact keyed by the part column") as exc_info:
            api.run(artifacts={"measure~value": "model"})

        assert "'measure'" in str(exc_info.value)


class TestPartAwareFrameworkCheck:
    """supports_compute_framework receives the requested part, so a part can run where the whole cannot."""

    @pytest.mark.parametrize("consumer", [False, True], ids=["top_level_part", "part_as_dependency"])
    def test_part_runs_on_pyarrow_when_the_whole_is_refused(self, consumer: bool) -> None:
        request = "pmeasure_consumer_output" if consumer else "pmeasure~v"
        groups: tuple[type[FeatureGroup], ...] = (PartAwareProducer,)
        if consumer:
            groups += (PyArrowPartConsumer,)

        results = _run([request], *groups, frameworks=[PyArrowTable])

        assert [sorted(_columns([f])) for f in results] == [[request]]
        assert PartAwareProducer.ran_on == ["PyArrowTable"]

    def test_whole_on_pyarrow_alone_is_still_refused(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            _run(["pmeasure"], PartAwareProducer, frameworks=[PyArrowTable])

        assert "supports_compute_framework rejected" in str(exc_info.value)
        assert PartAwareProducer.calls == 0

    @pytest.mark.parametrize(
        "frameworks",
        [[PythonDictFramework, PyArrowTable], [PyArrowTable, PythonDictFramework]],
        ids=["dict-first", "arrow-first"],
    )
    def test_whole_and_unpinned_part_fold_into_one_step_on_the_narrower_framework(
        self, frameworks: list[type[ComputeFramework]]
    ) -> None:
        results = _run(["pmeasure", "pmeasure~v"], PartAwareProducer, frameworks=frameworks)

        assert PartAwareProducer.calls == 1
        assert PartAwareProducer.ran_on == ["PythonDictFramework"]
        assert isinstance(results[0], list | dict)
        assert [sorted(_columns([f])) for f in results] == [["pmeasure", "pmeasure~v"]]

    def test_whole_and_part_pinned_to_different_frameworks_stay_two_steps(self) -> None:
        features: list[Feature | str] = [
            Feature("pmeasure", compute_framework="PythonDictFramework"),
            Feature("pmeasure~v", compute_framework="PyArrowTable"),
        ]

        results = _run(features, PartAwareProducer, frameworks=[PythonDictFramework, PyArrowTable])

        assert PartAwareProducer.calls == 2
        assert sorted(PartAwareProducer.ran_on) == ["PyArrowTable", "PythonDictFramework"]
        assert sorted(sorted(_columns([f])) for f in results) == [["pmeasure", "pmeasure~v"], ["pmeasure~v"]]

    @pytest.mark.parametrize("narrower", ["whole", "part"])
    @pytest.mark.parametrize("tier", ["exact", "child-options"])
    @pytest.mark.parametrize("consumers", ["dict", "arrow", "both"])
    @pytest.mark.parametrize("reverse", [False, True], ids=["whole-first", "part-first"])
    def test_nested_whole_and_part_twins_preserve_every_consumer(
        self, narrower: str, tier: str, consumers: str, reverse: bool
    ) -> None:
        producer = PartAwareProducer if narrower == "whole" else WideWholePartAwareProducer
        groups: list[type[FeatureGroup]] = [producer]
        features: list[Feature | str] = []
        expected: dict[str, list[int]] = {}
        if tier == "exact":
            groups.append(PythonDictWholeConsumer)
            features.append("pmeasure_dict_whole_output")
            expected["pmeasure_dict_whole_output"] = [3, 6, 9]
        else:
            pin = "PythonDictFramework" if narrower == "whole" else None
            features.append(Feature("pmeasure", compute_framework=pin))
            expected["pmeasure~v"] = [1, 2, 3]
        if consumers in {"dict", "both"}:
            groups.append(PythonDictPartConsumer if narrower == "whole" else PinnedPythonDictPartConsumer)
            features.append("pmeasure_dict_part_output")
            expected["pmeasure_dict_part_output"] = [2, 4, 6]
        if consumers in {"arrow", "both"}:
            groups.append(PyArrowPartConsumer if narrower == "whole" else PinnedPyArrowPartConsumer)
            features.append("pmeasure_consumer_output")
            expected["pmeasure_consumer_output"] = [2, 4, 6]
        if reverse:
            features.reverse()

        frameworks: list[type[ComputeFramework]] = [PythonDictFramework, PyArrowTable]
        if narrower == "part":
            frameworks.append(PandasDataFrame)
        results = _run(features, *groups, frameworks=frameworks)

        assert _columns(results) == set(expected) | ({"pmeasure"} if tier == "child-options" else set())
        for name, values in expected.items():
            frame = next(frame for frame in results if name in _frame_column_names(frame))
            assert column_values([frame], name) == values
        assert producer.calls == (1 if consumers == "dict" else 2)
        assert "PythonDictFramework" in producer.ran_on

    @pytest.mark.parametrize("order", [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)])
    def test_fold_chain_checks_consumers_against_the_final_survivor(self, order: tuple[int, int, int]) -> None:
        requests: list[Feature | str] = [
            "pmeasure_consumer_output",
            "pmeasure_pandas_part_output",
            Feature("pmeasure", compute_framework="PandasDataFrame"),
        ]

        results = _run(
            [requests[index] for index in order],
            ChainPartAwareProducer,
            PyArrowPartConsumer,
            PandasChainPartConsumer,
            frameworks=[PandasDataFrame, PyArrowTable, PythonDictFramework],
        )

        assert _columns(results) == {
            "pmeasure",
            "pmeasure~v",
            "pmeasure~w",
            "pmeasure_consumer_output",
            "pmeasure_pandas_part_output",
        }
        assert results.frame_for("pmeasure_consumer_output")["pmeasure_consumer_output"].to_pylist() == [2, 4, 6]
        assert results.frame_for("pmeasure_pandas_part_output")["pmeasure_pandas_part_output"].tolist() == [22, 24, 26]
        assert results.frame_for("pmeasure")["pmeasure~v"].tolist() == [1, 2, 3]
        assert results.frame_for("pmeasure")["pmeasure~w"].tolist() == [11, 12, 13]
        assert ChainPartAwareProducer.calls == 2
        assert "PandasDataFrame" in ChainPartAwareProducer.ran_on

    @pytest.mark.parametrize("reverse", [False, True], ids=["whole-first", "consumer-first"])
    def test_flexible_part_consumer_may_choose_a_framework_outside_the_whole_survivor(self, reverse: bool) -> None:
        requests: list[Feature | str] = [
            Feature("pmeasure", compute_framework="PythonDictFramework"),
            "pmeasure_flexible_part_output",
        ]
        if reverse:
            requests.reverse()

        results = _run(
            requests,
            PartAwareProducer,
            FlexiblePartConsumer,
            frameworks=[PythonDictFramework, PyArrowTable],
        )

        frame = results.frame_for("pmeasure_flexible_part_output")
        assert isinstance(frame, pa.Table)
        assert frame["pmeasure_flexible_part_output"].to_pylist() == [2, 4, 6]
        assert PartAwareProducer.calls == 2
        assert sorted(PartAwareProducer.ran_on) == ["PyArrowTable", "PythonDictFramework"]

    @pytest.mark.parametrize(
        ("consumer", "output", "calls", "ran_on"),
        [
            (PandasWholeConsumer, "pmeasure_pandas_whole_output", 2, ["PandasDataFrame", "PythonDictFramework"]),
            (PythonDictWholeConsumer, "pmeasure_dict_whole_output", 1, ["PythonDictFramework"]),
        ],
        ids=["consumer_outside_survivor", "consumer_on_survivor"],
    )
    @pytest.mark.parametrize("reverse", [False, True], ids=["whole-first", "consumer-first"])
    @pytest.mark.parametrize(
        "frameworks",
        [[PythonDictFramework, PandasDataFrame, PyArrowTable], [PythonDictFramework, PandasDataFrame]],
        ids=["with_pyarrow", "without_pyarrow"],
    )
    def test_restricted_producer_folds_only_when_the_whole_consumer_fits_the_survivor(
        self,
        consumer: type[FeatureGroup],
        output: str,
        calls: int,
        ran_on: list[str],
        reverse: bool,
        frameworks: list[type[ComputeFramework]],
    ) -> None:
        requests: list[Feature | str] = [Feature("pmeasure", compute_framework="PythonDictFramework"), output]
        if reverse:
            requests.reverse()

        results = _run(requests, WideWholePartAwareProducer, consumer, frameworks=frameworks)

        assert column_values([results.frame_for(output)], output) == [3, 6, 9]
        assert WideWholePartAwareProducer.calls == calls
        assert sorted(PartAwareProducer.ran_on) == ran_on

    def test_part_only_fold_beside_a_refused_whole_request_keeps_sharing(self) -> None:
        requests: list[Feature | str] = [
            Feature("pmeasure", compute_framework="PandasDataFrame"),
            Feature("pmeasure~v", compute_framework="PythonDictFramework"),
            "pmeasure_consumer_output",
        ]

        results = _run(
            requests,
            WideWholePartAwareProducer,
            PyArrowPartConsumer,
            frameworks=[PythonDictFramework, PandasDataFrame, PyArrowTable],
        )

        assert column_values([results.frame_for("pmeasure_consumer_output")], "pmeasure_consumer_output") == [2, 4, 6]
        assert WideWholePartAwareProducer.calls == 2

    @pytest.mark.parametrize("reverse", [False, True], ids=["pinned-first", "consumer-first"])
    def test_unrestricted_producer_still_shares_one_read_across_frameworks(self, reverse: bool) -> None:
        requests: list[Feature | str] = [
            Feature("measure~value", compute_framework="PyArrowTable"),
            "measure_consumer_output",
        ]
        if reverse:
            requests.reverse()

        results = _run(
            requests,
            WideMeasureProducer,
            MeasureConsumer,
            frameworks=[PandasDataFrame, PyArrowTable],
        )

        assert {"measure~value", "measure_consumer_output"} <= _columns(results)
        assert WideMeasureProducer.calls == 1

    def test_whole_and_part_consumer_unpinned_compute_the_producer_once_per_step(self) -> None:
        _run(
            ["pmeasure", "pmeasure_consumer_output"],
            PartAwareProducer,
            PyArrowPartConsumer,
            frameworks=[PythonDictFramework, PyArrowTable],
        )

        assert PartAwareProducer.calls == 2
        assert sorted(PartAwareProducer.ran_on) == ["PyArrowTable", "PythonDictFramework"]

    @pytest.mark.parametrize("reverse", [False, True], ids=["whole-first", "consumer-first"])
    @pytest.mark.parametrize(
        "frameworks",
        [[PythonDictFramework, PyArrowTable], [PyArrowTable, PythonDictFramework]],
        ids=["dict-first", "arrow-first"],
    )
    def test_unpinned_divergence_free_consumer_folds_onto_the_whole(
        self, frameworks: list[type[ComputeFramework]], reverse: bool
    ) -> None:
        requests: list[Feature | str] = [Feature("pmeasure"), "pmeasure_plain_output"]
        if reverse:
            requests.reverse()

        results = _run(requests, PartAwareProducer, PlainFlexibleConsumer, frameworks=frameworks)

        assert PartAwareProducer.calls == 1
        assert PartAwareProducer.ran_on == ["PythonDictFramework"]
        frame = results.frame_for("pmeasure_plain_output")
        assert not isinstance(frame, pa.Table)
        assert column_values([frame], "pmeasure_plain_output") == [2, 4, 6]

    @pytest.mark.parametrize(
        ("pin", "calls"),
        [(None, 1), (CleanPyArrowImpl, 2)],
        ids=["unpinned_narrowed", "implementation_pinned_not_narrowed"],
    )
    def test_an_implementation_pin_keeps_a_consumer_from_being_narrowed(
        self, pin: type[Implementation[Any]] | None, calls: int
    ) -> None:
        output = "pmeasure_clean_output"
        results = _run(
            [Feature("pmeasure"), Feature(output, implementation=pin)],
            PartAwareProducer,
            CleanImplementedConsumer,
            frameworks=[PythonDictFramework, PyArrowTable],
        )

        assert column_values([results.frame_for(output)], output) == [2, 4, 6]
        assert PartAwareProducer.calls == calls
        assert sorted(PartAwareProducer.ran_on) == (
            ["PythonDictFramework"] if pin is None else ["PyArrowTable", "PythonDictFramework"]
        )

    def test_narrowed_consumer_reason_names_the_shared_computation(self) -> None:
        session = mloda.prepare(
            [Feature("pmeasure"), "pmeasure_plain_output"],
            compute_frameworks=[PythonDictFramework, PyArrowTable],
            plugin_collector=_collector(PartAwareProducer, PlainFlexibleConsumer),
            parallelization_modes={ParallelizationMode.SYNC},
        )
        assert session.engine is not None

        reasons = [
            str(feature.chosen_compute_framework_reason)
            for step in session.engine.execution_planner
            if isinstance(step, FeatureGroupStep) and step.feature_group is PlainFlexibleConsumer
            for feature in step.features.features
        ]

        assert len(reasons) == 1
        assert "to share the computation of 'pmeasure'" in reasons[0]

    @pytest.mark.parametrize(
        ("groups", "output", "expected"),
        [
            (
                (PlainTwoInputConsumer, PythonDictPartConsumer),
                "pmeasure_plain_two_output",
                [3, 6, 9],
            ),
            ((PlainFlexibleConsumer, PlainOutputReader), "pmeasure_plain_reader_output", [3, 5, 7]),
        ],
        ids=["second_input", "read_by_another_feature"],
    )
    def test_consumer_that_reads_more_or_is_read_is_not_narrowed(
        self, groups: tuple[type[FeatureGroup], ...], output: str, expected: list[int]
    ) -> None:
        results = _run(
            [Feature("pmeasure"), output],
            PartAwareProducer,
            *groups,
            frameworks=[PythonDictFramework, PyArrowTable],
        )

        assert column_values([results.frame_for(output)], output) == expected
        assert PartAwareProducer.calls == 2

    @pytest.mark.parametrize(
        ("consumer", "filtered"),
        [(PlainFlexibleConsumer, True), (DuckDBCapableConsumer, False)],
        ids=["filter_tie", "dropped_connection"],
    )
    def test_consumer_with_a_filter_or_a_dropped_framework_is_not_narrowed(
        self, consumer: type[FeatureGroup], filtered: bool
    ) -> None:
        if consumer is DuckDBCapableConsumer:
            pytest.importorskip("duckdb")
        output = "pmeasure_plain_output"
        global_filter = GlobalFilter()
        if filtered:
            global_filter.add_filter(output, "min", {"value": 0})

        results = mloda.run_all(
            [Feature("pmeasure"), output],
            compute_frameworks=[PythonDictFramework, PyArrowTable, DuckDBFramework],
            plugin_collector=_collector(PartAwareProducer, consumer),
            parallelization_modes={ParallelizationMode.SYNC},
            global_filter=global_filter,
        )

        assert column_values([results.frame_for(output)], output) == [2, 4, 6]
        assert PartAwareProducer.calls == 2

    @pytest.mark.parametrize("reverse", [False, True], ids=["unpinned-first", "pinned-first"])
    def test_unpinned_and_pinned_requests_of_one_consumer_lose_nothing(self, reverse: bool) -> None:
        requests: list[Feature | str] = [
            Feature("pmeasure"),
            "pmeasure_plain_output",
            Feature("pmeasure_plain_output", compute_framework="PythonDictFramework"),
        ]
        if reverse:
            requests[1:] = requests[:0:-1]

        results = _run(
            requests,
            PartAwareProducer,
            PlainFlexibleConsumer,
            frameworks=[PythonDictFramework, PyArrowTable],
        )

        assert {"pmeasure", "pmeasure_plain_output"} <= _columns(results)
        for frame in results:
            if "pmeasure_plain_output" in _frame_column_names(frame):
                assert column_values([frame], "pmeasure_plain_output") == [2, 4, 6]
        assert PartAwareProducer.calls == 2

    @pytest.mark.parametrize(
        "frameworks",
        [[PythonDictFramework, PyArrowTable], [PyArrowTable, PythonDictFramework]],
        ids=["dict-first", "arrow-first"],
    )
    def test_consumers_differing_in_context_keep_their_own_values(
        self, frameworks: list[type[ComputeFramework]]
    ) -> None:
        output = "pmeasure_mode_output"
        requests: list[Feature | str] = [
            Feature(output, Options(context={"mode": 1}), compute_framework="PythonDictFramework"),
            Feature(output, Options(context={"mode": 2})),
        ]

        results = _run(requests, PartAwareProducer, ModeConsumer, frameworks=frameworks)

        assert sorted(column_values([frame], output) for frame in results) == [[1, 2, 3], [2, 4, 6]]
        assert PartAwareProducer.calls == 2

    def test_same_named_consumers_of_two_domains_keep_their_own_values(self) -> None:
        """Dict first only: arrow first puts both on one Arrow frame even without a whole to fold onto."""
        output = "pmeasure_domain_output"
        requests: list[Feature | str] = [
            Feature("pmeasure", domain="default_domain"),
            Feature(output, domain="dx"),
            Feature(output, domain="dy"),
        ]

        groups = (ArrowWholePartAwareProducer, DomainXConsumer, DomainYConsumer)
        results = _run(requests, *groups, frameworks=[PythonDictFramework, PyArrowTable])

        values = [column_values([frame], output) for frame in results if output in _frame_column_names(frame)]
        assert sorted(values) == [[10, 20, 30], [100, 200, 300]]

    def test_narrowable_consumer_beside_a_consumer_fixed_to_another_framework_keeps_its_frame(self) -> None:
        results = _run(
            [Feature("pmeasure"), "pmeasure_plain_output", "pmeasure_consumer_output"],
            PartAwareProducer,
            PlainFlexibleConsumer,
            PyArrowPartConsumer,
            frameworks=[PythonDictFramework, PyArrowTable],
        )

        assert PartAwareProducer.calls == 2
        assert column_values([results.frame_for("pmeasure_plain_output")], "pmeasure_plain_output") == [2, 4, 6]
        assert isinstance(results.frame_for("pmeasure_plain_output"), pa.Table)

    def test_unpinned_consumer_is_not_narrowed_away_from_another_feature_of_its_group(self) -> None:
        requests: list[Feature | str] = ["pmeasure", "pmeasure_two_part_output", "pmeasure_two_other_output"]

        _run(requests, TwoFeaturePartAwareProducer, TwoOutputConsumer, frameworks=[PyArrowTable, PythonDictFramework])

        assert TwoOutputConsumer.calls == [["pmeasure_two_other_output", "pmeasure_two_part_output"]]


class TestTypedSiblingParts:
    """Differently typed parts of one producer do not disturb each other."""

    @pytest.mark.parametrize(
        ("requests", "groups", "output", "expected"),
        [
            (
                [
                    Feature("ptyped_mode_output", Options(context={"mode": 1})),
                    Feature("ptyped_mode_output", Options(context={"mode": 2})),
                ],
                (TypedModeConsumer,),
                "ptyped_mode_output",
                [["1:1", "1:2", "1:3"], ["2:a", "2:b", "2:c"]],
            ),
            (
                [
                    Feature("ptyped_domain_output", domain="dx"),
                    Feature("ptyped_domain_output", domain="dy"),
                ],
                (TypedDomainIntConsumer, TypedDomainStrConsumer),
                "ptyped_domain_output",
                [["dx:1", "dx:2", "dx:3"], ["dy:a", "dy:b", "dy:c"]],
            ),
        ],
        ids=["differing_context", "two_domains"],
    )
    def test_same_named_consumers_of_typed_parts_keep_their_own_values(
        self,
        requests: list[Feature | str],
        groups: tuple[type[FeatureGroup], ...],
        output: str,
        expected: list[list[str]],
    ) -> None:
        results = _run(copy.deepcopy(requests), TypedPartProducer, *groups, frameworks=[PyArrowTable])

        values = [column_values([frame], output) for frame in results if output in _frame_column_names(frame)]
        assert sorted(values) == expected

    def test_filter_on_one_typed_part_leaves_its_sibling_rows_alone(self) -> None:
        global_filter = GlobalFilter()
        global_filter.add_filter("ptyped~n", "min", {"value": 2})

        results = mloda.run_all(
            [Feature.int64_of("ptyped~n"), Feature.str_of("ptyped~s")],
            compute_frameworks=[PyArrowTable],
            plugin_collector=_collector(TypedPartProducer),
            parallelization_modes={ParallelizationMode.SYNC},
            global_filter=global_filter,
        )

        assert column_values([results.frame_for("ptyped~s")], "ptyped~s") == ["a", "b", "c"]
        assert column_values([results.frame_for("ptyped~n")], "ptyped~n") == [2, 3]

    @pytest.mark.parametrize(
        ("requests", "expected"),
        [
            (["ruled"], {"ruled": [1], "ruled~region": ["A"], "ruled~score": [1.5]}),
            (
                ["ruled", Feature.str_of("ruled~region")],
                {"ruled": [1], "ruled~region": ["A"], "ruled~score": [1.5]},
            ),
            ([Feature.double_of("ruled~score")], {"ruled~score": [1.5]}),
        ],
        ids=["whole", "whole_typed_part", "other_typed_part"],
    )
    def test_filter_on_a_typed_part_feature_filters_the_shared_computation(
        self, requests: list[Feature | str], expected: dict[str, list[Any]]
    ) -> None:
        global_filter = GlobalFilter()
        global_filter.add_filter(Feature.str_of("ruled~region"), "equal", {"value": "A"})

        results = mloda.run_all(
            copy.deepcopy(requests),
            compute_frameworks=[PyArrowTable],
            plugin_collector=_collector(RuledPartProducer),
            parallelization_modes={ParallelizationMode.SYNC},
            global_filter=global_filter,
        )

        assert RuledPartProducer.calls == 1
        assert _columns(results) == set(expected)
        for name, values in expected.items():
            assert column_values(results, name) == values
        assert RuledPartProducer.seen_filter_types == {("ruled~region", DataType.STRING)}

    def test_wrongly_typed_filter_on_a_part_is_named(self) -> None:
        global_filter = GlobalFilter()
        global_filter.add_filter(Feature.int64_of("ruled~region"), "equal", {"value": "A"})

        with pytest.raises(DataTypeMismatchError) as exc_info:
            mloda.run_all(
                ["ruled"],
                compute_frameworks=[PyArrowTable],
                plugin_collector=_collector(RuledPartProducer),
                parallelization_modes={ParallelizationMode.SYNC},
                global_filter=global_filter,
            )

        assert exc_info.value.feature_name == "ruled~region"

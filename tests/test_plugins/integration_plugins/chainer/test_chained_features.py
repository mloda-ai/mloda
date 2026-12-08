from typing import Any

from mloda.user import Feature
import pytest

from mloda.user import PluginCollector
from mloda.user import mloda
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from tests.test_plugins.integration_plugins.chainer.chainer_test_feature import (
    ChainedFeatureGroupTest,
    ChainedFeatureGroupTest_B,
)
from tests.test_plugins.integration_plugins.test_data_creator import ATestDataCreator


class ChainerParserTestDataCreator(ATestDataCreator):
    """Test data creator for aggregation parser tests."""

    compute_framework = PandasDataFrame

    @classmethod
    def get_raw_data(cls) -> dict[str, Any]:
        """Return the raw data as a dictionary."""
        return {
            "Sales": [100, 200, 300, 400, 500],
            "Revenue": [1000, 2000, 3000, 4000, 5000],
        }


class TestChainedFeatures:
    plugin_collector = PluginCollector.enabled_feature_groups(
        {ChainedFeatureGroupTest, ChainerParserTestDataCreator, ChainedFeatureGroupTest_B}
    )

    def test_chained_features(self) -> None:
        a = ChainedFeatureGroupTest.OPERATION_ID
        b = ChainedFeatureGroupTest_B.OPERATION_ID
        feature = Feature(f"Sales__{a}identifier1")
        feature2 = Feature(f"Sales__{a}identifier1__{b}identifier2")

        result = mloda.run_all(
            [
                feature,
                f"Sales__{a}identifier2",
                feature2,
                f"Sales__{a}identifier2__{b}identifier2",
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=self.plugin_collector,
        )
        # Each pushed ident reads its own Sales copy, so every chain level lands in its own frame per ident.
        assert len(result) == 4
        sales = [100, 200, 300, 400, 500]
        values = {name: list(frame[name]) for frame in result for name in frame.columns}
        assert values == {
            f"Sales__{a}identifier1": [2 * x for x in sales],
            f"Sales__{a}identifier2": [2 * x + 1 for x in sales],
            f"Sales__{a}identifier1__{b}identifier2": [4 * x + 1 for x in sales],
            f"Sales__{a}identifier2__{b}identifier2": [4 * x + 3 for x in sales],
        }

    def test_invalid_suffix_configuration(self) -> None:
        with pytest.raises(Exception) as exc_info:
            mloda.run_all(
                [f"Sales__{ChainedFeatureGroupTest.OPERATION_ID}invalid_suffix"],
                compute_frameworks=[PandasDataFrame],
                plugin_collector=self.plugin_collector,
            )
        assert "invalid_suffix" in str(exc_info.value)

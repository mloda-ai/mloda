import pandas as pd
import pytest
from datetime import UTC, datetime
from typing import Any

from mloda.user import mloda
from mloda.user import Feature
from mloda.provider import FeatureSet
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import PluginCollector
from mloda.user import GlobalFilter
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda.provider import DefaultOptionKeys
from mloda_plugins.feature_group.experimental.time_window.base import TimeWindowFeatureGroup
from mloda_plugins.feature_group.experimental.time_window.pandas import PandasTimeWindow as PandasTimeWindow


class TestTimeWindowWithGlobalFilter:
    """Integration tests for the time window feature group with GlobalFilter."""

    def test_time_a_window_with_global_filter(self) -> None:
        """
        Test time window features with GlobalFilter time filtering.

        This test verifies that:
        1. The GlobalFilter's time filter correctly limits the data to a specific time range
        2. The time window calculations are performed correctly on the filtered data
        3. The window calculations near the boundaries of the filter handle edge cases properly
        """

        # Feature group providing the test data
        # with a wider date range than we'll filter to
        class TestTimeDataCreator(DataCreatorFeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {
                    "temperature",
                    "humidity",
                    "pressure",
                    "wind_speed",
                    DefaultOptionKeys.reference_time,
                }

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                # Create a DataFrame with the time filter feature
                # Use a 15-day range so we can filter to a subset
                # Add timezone information to make dates timezone-aware
                dates = pd.date_range(start="2023-01-01", periods=15, freq="D", tz="UTC")
                return pd.DataFrame(
                    {
                        "temperature": [20, 22, 19, 23, 25, 21, 18, 20, 22, 24, 26, 23, 21, 19, 22],
                        "humidity": [65, 70, 75, 60, 55, 65, 70, 75, 60, 55, 50, 60, 65, 70, 60],
                        "pressure": [
                            1012,
                            1010,
                            1008,
                            1007,
                            1009,
                            1011,
                            1013,
                            1012,
                            1010,
                            1009,
                            1008,
                            1010,
                            1012,
                            1013,
                            1011,
                        ],
                        "wind_speed": [5, 7, 10, 8, 6, 4, 9, 11, 7, 5, 8, 10, 6, 4, 7],
                        DefaultOptionKeys.reference_time: dates,
                    }
                )

        # Create a GlobalFilter with a time range filter
        # Filter to days 5-10 (indices 4-9) of our 15-day dataset
        global_filter = GlobalFilter()

        # Define the time range for filtering (days 5-10)
        event_from = datetime(2023, 1, 5, tzinfo=UTC)  # 5th day
        event_to = datetime(2023, 1, 11, tzinfo=UTC)  # 11th day (exclusive)

        # Add the time filter
        global_filter.add_time_and_time_travel_filters(
            event_from=event_from,
            event_to=event_to,
            # Use the default time filter feature name which matches DefaultOptionKeys.reference_time
        )

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups({TestTimeDataCreator, TimeWindowFeatureGroup})

        # Run the mloda with time window features and the global filter
        result = mloda.run_all(
            [
                DefaultOptionKeys.reference_time,
                "temperature",  # Source data
                "temperature__avg_2_day_window",  # 2-day average temperature
                "humidity__max_3_day_window",  # 3-day maximum humidity
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
            global_filter=global_filter,  # Pass the global filter to the mloda
        )

        # Verify the results
        assert len(result) > 0, "No results returned from mloda.run_all"

        # Based on the test output, we need to handle the DataFrame structure differently
        # The result contains multiple DataFrames, and we need to verify the filtering worked

        # First, verify we have at least one DataFrame with the time_filter column
        time_filter_df = None
        for df in result:
            if DefaultOptionKeys.reference_time in df.columns:
                time_filter_df = df
                break

        assert time_filter_df is not None, f"DataFrame with {DefaultOptionKeys.reference_time} not found"

        # Verify that the filter was applied - we should only have 6 rows (days 5-10)
        assert len(time_filter_df) == 6, f"Expected 6 rows after filtering, got {len(time_filter_df)}"

        # Get the dates from the filtered DataFrame to verify the time range
        dates = time_filter_df[DefaultOptionKeys.reference_time]
        min_date = min(dates).to_pydatetime().replace(tzinfo=UTC)
        max_date = max(dates).to_pydatetime().replace(tzinfo=UTC)

        # Verify the date range matches our filter
        assert min_date >= event_from, f"Min date {min_date} should be >= {event_from}"
        assert max_date < event_to, f"Max date {max_date} should be < {event_to}"

        # Verify that the temperature data is present
        assert "temperature" in time_filter_df.columns, "temperature column not found"

        # Verify that the filtered data contains the expected temperature values
        # The test data has temperature values [20, 22, 19, 23, 25, 21, 18, 20, 22, 24, 26, 23, 21, 19, 22]
        # Days 5-10 (indices 4-9) should have values [25, 21, 18, 20, 22, 24]
        expected_temps = [25, 21, 18, 20, 22, 24]
        actual_temps = time_filter_df["temperature"].tolist()
        assert actual_temps == expected_temps, f"Expected temperatures {expected_temps}, got {actual_temps}"

        # Find the DataFrame with the window features
        window_features_df = None
        for df in result:
            if "temperature__avg_2_day_window" in df.columns or "humidity__max_3_day_window" in df.columns:
                window_features_df = df
                break

        assert window_features_df is not None, "DataFrame with window features not found"

        # Verify the window features exist in the DataFrame
        assert "temperature__avg_2_day_window" in window_features_df.columns, "temperature__avg_2_day_window not found"
        assert "humidity__max_3_day_window" in window_features_df.columns, "humidity__max_3_day_window not found"

        # Get the window feature values
        avg_temp_values = window_features_df["temperature__avg_2_day_window"].tolist()

        assert avg_temp_values == [
            25.0,
            23.0,
            19.5,
            19.0,
            21.0,
            23.0,
        ], f"Unexpected temperature__avg_2_day_window values: {avg_temp_values}"
        assert window_features_df["humidity__max_3_day_window"].tolist() == [
            55.0,
            65.0,
            70.0,
            75.0,
            75.0,
            75.0,
        ], f"Unexpected humidity__max_3_day_window values: {window_features_df['humidity__max_3_day_window'].tolist()}"

    def test_time_window_with_custom_time_filter_name(self) -> None:
        """
        Test time window features with a custom time column.

        This test verifies that:
        1. The reference_time option points the TimeWindowFeatureGroup at the custom time column
        2. The GlobalFilter can be configured to use the same custom time column
        3. The integration works correctly with the custom time column
        """
        # Define a custom time filter feature name
        custom_time_filter = "event_timestamp"

        # Feature group providing the test data
        # with the custom time filter feature name
        class TestCustomTimeDataCreator(DataCreatorFeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"temperature", "humidity", custom_time_filter}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                # Create a DataFrame with the custom time filter feature
                dates = pd.date_range(start="2023-01-01", periods=15, freq="D", tz="UTC")
                return pd.DataFrame(
                    {
                        "temperature": [20, 22, 19, 23, 25, 21, 18, 20, 22, 24, 26, 23, 21, 19, 22],
                        "humidity": [65, 70, 75, 60, 55, 65, 70, 75, 60, 55, 50, 60, 65, 70, 60],
                        custom_time_filter: dates,  # Use the custom time filter feature name
                    }
                )

        # Create a GlobalFilter with a time range filter using the custom time filter feature name
        global_filter = GlobalFilter()

        # Define the time range for filtering (days 5-10)
        event_from = datetime(2023, 1, 5, tzinfo=UTC)
        event_to = datetime(2023, 1, 11, tzinfo=UTC)

        # Add the time filter with the custom time filter feature name
        global_filter.add_time_and_time_travel_filters(
            event_from=event_from,
            event_to=event_to,
            event_time_column=custom_time_filter,  # Use the custom time filter feature name
        )

        # Enable the necessary feature groups
        plugin_collector = PluginCollector.enabled_feature_groups({TestCustomTimeDataCreator, TimeWindowFeatureGroup})

        avg_3_day_window_temperature = Feature(
            name="temperature__avg_3_day_window", options={DefaultOptionKeys.reference_time: custom_time_filter}
        )
        temperature = Feature(name="temperature", options={DefaultOptionKeys.reference_time: custom_time_filter})

        result = mloda.run_all(
            [
                temperature,
                avg_3_day_window_temperature,
            ],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=plugin_collector,
            global_filter=global_filter,
        )

        temp_df = next((df for df in result if "temperature" in df.columns), None)
        window_df = next((df for df in result if "temperature__avg_3_day_window" in df.columns), None)
        assert temp_df is not None, "DataFrame with temperature not found"
        assert window_df is not None, "DataFrame with temperature__avg_3_day_window not found"

        # GlobalFilter on the custom column keeps days 5 to 10
        assert temp_df["temperature"].tolist() == [25, 21, 18, 20, 22, 24]
        # Window is computed over the filtered rows (unfiltered, day 5 would be 22.33)
        assert window_df["temperature__avg_3_day_window"].tolist() == pytest.approx(
            [25.0, 23.0, 64 / 3, 59 / 3, 20.0, 22.0]
        )

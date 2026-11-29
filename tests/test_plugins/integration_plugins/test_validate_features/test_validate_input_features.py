import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
from pandera import Check, Column
from pandera import pandas as pandas_api

from mloda.provider import FeatureGroup
from mloda.user import Feature
from mloda.user import Features
from mloda.user import FeatureName
from mloda.provider import FeatureSet
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import Options
from mloda.user import PluginCollector
from mloda.user import ParallelizationMode
from mloda.core.abstract_plugins.components.validators.missing_input_validator import MissingInputFeatureError
from mloda.steward import ExtenderHook, Extender
from tests.test_core.test_tooling import MlodaTestRunner, PARALLELIZATION_MODES_SYNC_THREADING
from tests.helpers.lost_input_feature_groups import (
    SiblingDictAggregate,
    SiblingDictLostInputConsumer,
    SiblingDictRoot,
)
from tests.test_plugins.integration_plugins.test_validate_features.example_validator import ExamplePanderaValidator

logger = logging.getLogger(__name__)


def test_pandera_validation_leaves_non_utc_instants_of_plain_pa_array_intact() -> None:
    """A real pandera validation must not make pa.array store wall time as UTC."""
    pandas_api.DataFrameSchema({"a": Column(int)}).validate(pd.DataFrame({"a": [1]}))

    d = datetime(2025, 6, 1, 10, 0, tzinfo=timezone(timedelta(hours=2)))
    stored = pa.array([d], pa.timestamp("us", tz="+02:00")).cast(pa.int64()).to_pylist()
    assert stored == [int(d.timestamp() * 1_000_000)]


class BaseValidateInputFeaturesBase(DataCreatorFeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [1, 2, 3]}


class SimpleValidateInputFeatures(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [1, 2, 3]}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name="BaseValidateInputFeaturesBase", options=options)}

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        """This function should be used to validate the input data."""

        if len(data["BaseValidateInputFeaturesBase"]) == 3:
            raise ValueError("Data should have 3 elements")


class CustomValidateInputFeatures(FeatureGroup):
    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {cls.get_class_name(): [1, 2, 3]}  # dummy return

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name="BaseValidateInputFeaturesBase", options=options)}

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        """This function should be used to validate the input data."""

        validation_rules = {
            "BaseValidateInputFeaturesBase": Column(int, Check.in_range(1, 2)),
        }

        if features.get_options_key("ExamplePanderaValidator") is not None:
            validator = features.get_options_key("ExamplePanderaValidator")
            if not isinstance(validator, ExamplePanderaValidator):
                raise ValueError("ExamplePanderaValidator should be an instance of ExamplePanderaValidator")
        else:
            validation_log_level = features.get_options_key("ValidationLevel")
            validator = ExamplePanderaValidator(validation_rules, validation_log_level)

        validator.validate(data)


class ValidateInputFeatureExtender(Extender):
    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.VALIDATE_INPUT_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.time()
        result = func(*args, **kwargs)
        logger.error(f"Time taken: {time.time() - start}")
        return result


class SkippingValidateInputExtender(Extender):
    """Extender that returns without calling the wrapped validation."""

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.VALIDATE_INPUT_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return None


class TrackingExtender(Extender):
    """Extender that tracks execution order for testing multiple extenders."""

    execution_log: list[str] = []

    def __init__(self, name: str, priority: int = 100):
        self.name = name
        self.priority = priority

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.VALIDATE_INPUT_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        TrackingExtender.execution_log.append(self.name)
        return func(*args, **kwargs)


@PARALLELIZATION_MODES_SYNC_THREADING
class TestValidateInputFeatures:
    def get_features(self, feature_list: list[str], options: dict[str, Any] = {}) -> Features:
        return Features([Feature(name=f_name, options=options, initial_requested_data=True) for f_name in feature_list])

    def test_basic_validate_input_features(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        _features = "SimpleValidateInputFeatures"

        features = self.get_features([_features])

        with pytest.raises(Exception):
            MlodaTestRunner.run_api_simple(features, parallelization_modes=modes, flight_server=flight_server)

    def test_custom_validate_input_features_error(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        _features = "CustomValidateInputFeatures"

        features = self.get_features([_features])

        with pytest.raises(Exception) as excinfo:
            MlodaTestRunner.run_api_simple(features, parallelization_modes=modes, flight_server=flight_server)

        assert "in_range(1, 2)" in str(excinfo.value)
        assert "BaseValidateInputFeaturesBase" in str(excinfo.value)
        assert "failure cases: 3" in str(excinfo.value)

    def test_custom_validate_input_features_warning(
        self, modes: set[ParallelizationMode], flight_server: Any, caplog: Any
    ) -> None:
        _features = "CustomValidateInputFeatures"

        features = self.get_features([_features], {"ValidationLevel": "warning"})

        # Current mp version, logging is broken. This is known and not a focus for now.
        if ParallelizationMode.MULTIPROCESSING not in modes:
            MlodaTestRunner.run_api_simple(features, parallelization_modes=modes, flight_server=flight_server)

            # The diagnosis is text on the record, so the type and message stay readable with no pinned traceback.
            assert (
                "raised SchemaError: Column 'BaseValidateInputFeaturesBase' failed element-wise validator number 0: in_range(1, 2) failure cases: 3"
                in caplog.text
            )

    def test_custom_validate_input_features_given_example_valiator(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        _features = "CustomValidateInputFeatures"

        validation_rules = {
            "BaseValidateInputFeaturesBase": Column(int, Check.in_range(1, 2)),
        }
        validator = ExamplePanderaValidator(validation_rules, "error")
        features = self.get_features([_features], {validator.__class__.__name__: validator})

        with pytest.raises(Exception) as excinfo:
            MlodaTestRunner.run_api_simple(features, parallelization_modes=modes, flight_server=flight_server)

        assert "in_range(1, 2)" in str(excinfo.value)
        assert "BaseValidateInputFeaturesBase" in str(excinfo.value)
        assert "failure cases: 3" in str(excinfo.value)

    def test_custom_validate_input_features_extender(
        self, modes: set[ParallelizationMode], flight_server: Any, caplog: Any
    ) -> None:
        _features = "CustomValidateInputFeatures"

        features = self.get_features([_features], {"ValidationLevel": "warning"})

        MlodaTestRunner.run_api_simple(
            features,
            parallelization_modes=modes,
            flight_server=flight_server,
            function_extender={ValidateInputFeatureExtender()},
        )

        # Current mp version, logging is broken. This is known and not a focus for now.
        if ParallelizationMode.MULTIPROCESSING not in modes:
            assert "Time taken" in caplog.text

    def test_multiple_extenders_execute_in_priority_order(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """Integration test: multiple extenders are chained and execute in priority order."""
        _features = "CustomValidateInputFeatures"
        features = self.get_features([_features], {"ValidationLevel": "warning"})

        # Clear execution log and create extenders with different priorities
        TrackingExtender.execution_log = []
        extender_low = TrackingExtender("low_priority", priority=10)
        extender_high = TrackingExtender("high_priority", priority=50)

        # Pass extenders in non-priority order to verify sorting works
        MlodaTestRunner.run_api_simple(
            features,
            parallelization_modes=modes,
            flight_server=flight_server,
            function_extender={extender_high, extender_low},
        )

        # Verify both extenders were called in priority order (lower first)
        assert "low_priority" in TrackingExtender.execution_log
        assert "high_priority" in TrackingExtender.execution_log
        assert TrackingExtender.execution_log.index("low_priority") < TrackingExtender.execution_log.index(
            "high_priority"
        )

    def test_extender_skipping_the_wrapped_validation_cannot_skip_the_core_input_check(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        features = self.get_features(["SiblingDictLostInputConsumer"])

        with pytest.raises(MissingInputFeatureError) as excinfo:
            MlodaTestRunner.run_api(
                features,
                parallelization_modes=modes,
                flight_server=flight_server,
                function_extender={SkippingValidateInputExtender()},
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {SiblingDictRoot, SiblingDictAggregate, SiblingDictLostInputConsumer}
                ),
            )

        assert excinfo.value.missing_inputs == ("sd_a",)

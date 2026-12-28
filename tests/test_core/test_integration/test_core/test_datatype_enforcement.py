from typing import Any, Callable
import pyarrow as pa
import pytest
from mloda.provider import FeatureGroup
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import mloda
from mloda.user import Feature
from mloda.user import Features
from mloda.user import FeatureName
from mloda.provider import FeatureSet
from mloda.provider import ComputeFramework
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.user import DataType
from mloda.user import Options
from mloda.user import ParallelizationMode
from mloda.user import PluginCollector
from mloda.core.abstract_plugins.components.validators.datatype_validator import (
    DataTypeValidator,
    DataTypeMismatchError,
)
from mloda.provider import DefaultOptionKeys
from mloda.user import JoinSpec
from mloda.user import Link
from mloda.user import MissingInputFeatureError
from tests.test_core.test_tooling import (
    MlodaTestRunner,
    PARALLELIZATION_MODES_ALL,
    PARALLELIZATION_MODES_SYNC_THREADING,
)
from tests.test_core.test_tooling.runner_recorder import record_runners


def _arrow_resolver(table: pa.Table) -> Callable[[str], DataType | None]:
    def resolve(col: str) -> DataType | None:
        if col not in table.schema.names:
            return None
        return DataType.from_arrow_type_safe(table.schema.field(col).type)

    return resolve


class TypedFeatureSource(DataCreatorFeatureGroup):
    """Feature group that returns typed data for testing."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        """Returns int32 data."""
        table = pa.table({cls.get_class_name(): pa.array([25, 30, 35], type=pa.int32())})
        return table


class StringDataSource(DataCreatorFeatureGroup):
    """Feature group that returns string data for testing type mismatches."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        """Returns string data."""
        return {cls.get_class_name(): ["a", "b", "c"]}


class Int64DataSource(DataCreatorFeatureGroup):
    """Feature group that returns int64 data for testing widening."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        """Returns int64 data."""
        table = pa.table({"Int64DataSource": pa.array([25, 30, 35], type=pa.int64())})
        return table

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"Int64DataSource"}


class ReducerRawSource(DataCreatorFeatureGroup):
    """Source of raw rows (key, val) for the row-reducing group below."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"raw_key", "raw_val"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = {"raw_key": [1, 1, 2], "raw_val": [10, 20, 40]}
        return {name: values[name] for name in features.get_all_names()}


class RowReducer(FeatureGroup):
    """Groups by raw_key and returns the whole reduced frame, replacing the framework data."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"red_sum", "red_max", "red_count"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable, PythonDictFramework}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "red_count":
            return {Feature("red_sum")}
        return {Feature("raw_key"), Feature("raw_val")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        names = {str(n) for n in features.get_all_names()}
        if "red_count" in names:
            if isinstance(data, dict):
                return {"red_count": [len(next(iter(data.values())))]}
            return pa.table({"red_count": [data.num_rows]})
        if isinstance(data, dict):
            by_key: dict[Any, list[Any]] = {}
            for key, val in zip(data["raw_key"], data["raw_val"]):
                by_key.setdefault(key, []).append(val)
            keys = sorted(by_key)
            py_columns = {
                "raw_key": keys,
                "red_sum": [sum(by_key[k]) for k in keys],
                "red_max": [max(by_key[k]) for k in keys],
            }
            return {k: v for k, v in py_columns.items() if k == "raw_key" or k in names}
        agg = data.group_by("raw_key").aggregate([("raw_val", "sum"), ("raw_val", "max")]).sort_by("raw_key")
        columns = {
            "raw_key": agg.column("raw_key"),
            "red_sum": agg.column("raw_val_sum"),
            "red_max": agg.column("raw_val_max"),
        }
        return pa.table({k: v for k, v in columns.items() if k == "raw_key" or k in names})


class TwoSourceReducer(RowReducer):
    """RowReducer serving red_dim from the dim source beside red_sum from the raw source."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"red_sum", "red_dim"}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "red_dim":
            return {Feature("dim_key")}
        return super().input_features(options, feature_name)


class RawPlusOne(FeatureGroup):
    """Non-reducing sibling reading the same input frame as RowReducer."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"raw_plus_one"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("raw_val"), Feature("raw_key")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"raw_plus_one": [v + 1 for v in data.column("raw_val").to_pylist()]}


class DictRawPlusOne(RawPlusOne):
    """Non-reducing RawPlusOne computed on PythonDictFramework."""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"raw_plus_one": [v + 1 for v in data["raw_val"]]}


class ReducerDim(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"dim_key", "dim_label"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = {"dim_key": [1, 2], "dim_label": ["a", "b"]}
        return {name: values[name] for name in features.get_all_names()}


class DictReducerDim(ReducerDim):
    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PythonDictFramework}


class JoinSideAndReader(FeatureGroup):
    """Produces a join key and also consumes the joined frame."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"self_join_key", "self_joined_label"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "self_join_key":
            return {Feature("raw_key")}
        return {Feature("self_join_key"), Feature("dim_label")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        key_column = "self_join_key" if "self_join_key" in data.column_names else "raw_key"
        keys = data.column(key_column).to_pylist()
        values: dict[str, list[Any]] = {"self_join_key": keys}
        if "self_joined_label" in features.get_all_names():
            labels = data.column("dim_label").to_pylist()
            values["self_joined_label"] = [f"{key}:{label}" for key, label in zip(keys, labels)]
        return {name: values[name] for name in features.get_all_names()}


class JoinSideOnly(JoinSideAndReader):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"self_join_key"}


class ForeignOptionSideAndReader(JoinSideAndReader):
    """The label reads the key without the label's group options."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "self_join_key":
            return {Feature("raw_key")}
        return {Feature("self_join_key", forward_group=False), Feature("dim_label")}


class SeparateJoinReader(FeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"self_joined_label"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("self_join_key"), Feature("dim_label")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        keys = data.column("self_join_key").to_pylist()
        labels = data.column("dim_label").to_pylist()
        values = {
            "self_join_key": keys,
            "self_joined_label": [f"{key}:{label}" for key, label in zip(keys, labels)],
        }
        return {name: values[name] for name in features.get_all_names()}


class ReducedJoinConsumer(FeatureGroup):
    value_feature = "red_sum"

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(self.value_feature), Feature("dim_label")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        labels = data.column("dim_label").to_pylist()
        values = data.column(cls.value_feature).to_pylist()
        return {cls.get_class_name(): [f"{label}:{value}" for label, value in zip(labels, values)]}


class DerivedJoinConsumer(ReducedJoinConsumer):
    """Same consumer, reading the non-reducing RawPlusOne."""

    value_feature = "raw_plus_one"


class ReducedJoinedBack(FeatureGroup):
    """Consumer reading a raw input and the reduced output of the same source."""

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("raw_val"), Feature("red_sum")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        values = data.column("raw_val").to_pylist()
        sums = data.column("red_sum").to_pylist()
        return {cls.get_class_name(): [v + s for v, s in zip(values, sums)]}


class SplitFrameConsumer(FeatureGroup):
    """Consumer whose inputs live on different frames."""

    _INPUTS = {
        "count_and_sum": {"red_count", "red_sum"},
        "sum_and_dim": {"red_sum", "red_dim"},
        "sum_and_key": {"red_sum", "raw_key"},
        "sum_and_plus_one": {"red_sum", "raw_plus_one"},
        "joined_and_plus_one": {ReducedJoinedBack.get_class_name(), "raw_plus_one"},
        "count_and_val": {"red_count", "raw_val"},
        "count_sum_and_key": {"red_count", "red_sum", "raw_key"},
        "joined_and_count": {ReducedJoinedBack.get_class_name(), "red_count"},
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return set(cls._INPUTS)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name) for name in self._INPUTS[str(feature_name)]}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        out: dict[str, list[Any]] = {}
        for name in features.get_all_names():
            key = str(name)
            if key == "joined_and_plus_one":
                joined = data.column(ReducedJoinedBack.get_class_name()).to_pylist()
                plus = data.column("raw_plus_one").to_pylist()
                out[key] = [f"{a},{b}" for a, b in zip(joined, plus)]
            elif key == "sum_and_key":
                out[key] = data.column("red_sum").to_pylist()
            elif key == "dict_sum_and_key":
                out[key] = list(data["red_sum"])
            elif key == "dict_plus_one_and_key":
                out[key] = list(data["raw_plus_one"])
            else:
                out[key] = []
        return out


class DictSplitFrameConsumer(SplitFrameConsumer):
    _INPUTS = {
        "dict_sum_and_val": {"raw_val", "red_sum"},
        "dict_sum_and_key": {"red_sum", "raw_key"},
        "dict_plus_one_and_key": {"raw_plus_one", "raw_key"},
    }

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PythonDictFramework}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "dict_sum_and_val":
            return {Feature("raw_val"), Feature("red_sum", compute_framework="PyArrowTable")}
        return super().input_features(options, feature_name)


class ReducedAfterJoin(FeatureGroup):
    """Row-reducing group that reads a join result, grouping raw_val by dim_label."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"joined_sum"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    @classmethod
    def replaces_rows(cls) -> bool:
        return True

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("raw_val"), Feature("dim_label")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        agg = data.group_by("dim_label").aggregate([("raw_val", "sum")]).sort_by("dim_label")
        return pa.table({"dim_label": agg.column("dim_label"), "joined_sum": agg.column("raw_val_sum")})


class TestDataTypeEnforcementSeparation:
    """Test that same feature with different types creates different hashes."""

    def test_int32_and_int64_same_feature_different_hashes(self) -> None:
        """Features with same name but different types should have different similarity hashes."""
        feature_int32 = Feature.int32_of("age")
        feature_int64 = Feature.int64_of("age")

        hash_int32 = feature_int32.similarity_hash()
        hash_int64 = feature_int64.similarity_hash()

        # Different types should produce different hashes
        assert hash_int32 != hash_int64, "Same feature with different types should have different hashes"

    def test_same_type_same_feature_identical_hashes(self) -> None:
        """Features with same name and same type should have identical hashes."""
        feature_int32_a = Feature.int32_of("age")
        feature_int32_b = Feature.int32_of("age")

        hash_a = feature_int32_a.similarity_hash()
        hash_b = feature_int32_b.similarity_hash()

        # Same types should produce identical hashes
        assert hash_a == hash_b, "Same feature with same type should have identical hashes"

    def test_untyped_features_identical_hashes(self) -> None:
        """Untyped features with same name should have identical hashes."""
        feature_untyped_a = Feature.not_typed("age")
        feature_untyped_b = Feature.not_typed("age")

        hash_a = feature_untyped_a.similarity_hash()
        hash_b = feature_untyped_b.similarity_hash()

        # Untyped features should have identical hashes
        assert hash_a == hash_b, "Untyped features with same name should have identical hashes"

    def test_typed_vs_untyped_different_hashes(self) -> None:
        """Typed feature should have different hash than untyped feature."""
        feature_typed = Feature.int32_of("age")
        feature_untyped = Feature.not_typed("age")

        hash_typed = feature_typed.similarity_hash()
        hash_untyped = feature_untyped.similarity_hash()

        # Typed vs untyped should produce different hashes
        assert hash_typed != hash_untyped, "Typed and untyped features should have different hashes"


class TestStrictTypeEnforcement:
    """Test type mismatch detection."""

    def test_validator_raises_on_type_mismatch(self) -> None:
        """Validator should raise when actual type doesn't match declared."""
        # Table with STRING data
        table = pa.table({"age": pa.array(["25", "30"], type=pa.string())})

        # Feature declared as INT32
        feature = Feature.int32_of("age")
        feature_set = FeatureSet([feature])

        with pytest.raises(DataTypeMismatchError) as exc_info:
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))

        assert "age" in str(exc_info.value)
        assert "INT32" in str(exc_info.value)
        assert "STRING" in str(exc_info.value)

    def test_validator_allows_exact_match(self) -> None:
        """Validator should allow exact type match."""
        # Table with INT32 data
        table = pa.table({"age": pa.array([25, 30], type=pa.int32())})

        # Feature declared as INT32
        feature = Feature.int32_of("age")
        feature_set = FeatureSet([feature])

        # Should NOT raise
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_validator_allows_widening_int32_to_int64(self) -> None:
        """Validator should allow safe type widening (INT32 -> INT64)."""
        # Table with INT32 data
        table = pa.table({"age": pa.array([25, 30], type=pa.int32())})

        # Feature declared as INT64 (accepts INT32)
        feature = Feature.int64_of("age")
        feature_set = FeatureSet([feature])

        # Should NOT raise - INT32 can widen to INT64
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_validator_allows_widening_float_to_double(self) -> None:
        """Validator should allow safe type widening (FLOAT -> DOUBLE)."""
        # Table with FLOAT data
        table = pa.table({"value": pa.array([1.5, 2.5], type=pa.float32())})

        # Feature declared as DOUBLE (accepts FLOAT)
        feature = Feature.double_of("value")
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Should NOT raise - FLOAT can widen to DOUBLE
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))


class TestTypeChainPropagation:
    """Test types work correctly through feature dependencies."""

    def test_typed_features_maintain_type(self) -> None:
        """Features should maintain their declared data_type through processing."""
        feature_int32 = Feature.int32_of("base")
        feature_double = Feature.double_of("derived")

        assert feature_int32.data_type == DataType.INT32
        assert feature_double.data_type == DataType.DOUBLE

        # Types should be different (verified by the assertions above)

    def test_untyped_feature_has_no_type(self) -> None:
        """Untyped features should have None as data_type."""
        feature_untyped = Feature.not_typed("untyped")

        assert feature_untyped.data_type is None

    def test_typed_feature_constructors_set_correct_type(self) -> None:
        """All typed constructors should set the correct DataType."""
        assert Feature.int32_of("f").data_type == DataType.INT32
        assert Feature.int64_of("f").data_type == DataType.INT64
        assert Feature.double_of("f").data_type == DataType.DOUBLE
        assert Feature.str_of("f").data_type == DataType.STRING
        assert Feature.boolean_of("f").data_type == DataType.BOOLEAN


class TestIncompatibleTypeCoercion:
    """Test that incompatible types always fail."""

    def test_string_to_int_always_fails(self) -> None:
        """STRING -> INT should always fail validation."""
        table = pa.table({"value": pa.array(["a", "b"], type=pa.string())})

        feature = Feature.int32_of("value")
        feature_set = FeatureSet()
        feature_set.add(feature)

        with pytest.raises(DataTypeMismatchError) as exc_info:
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))

        assert "STRING" in str(exc_info.value)
        assert "INT32" in str(exc_info.value)

    def test_narrowing_int64_to_int32_fails(self) -> None:
        """INT64 -> INT32 (narrowing) should fail in strict mode."""
        table = pa.table({"value": pa.array([25, 30], type=pa.int64())})

        feature = Feature.int32_of("value")  # Declared as INT32
        feature.options.add_to_group(DefaultOptionKeys.strict_type_enforcement, True)
        feature_set = FeatureSet()
        feature_set.add(feature)

        with pytest.raises(DataTypeMismatchError):
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_narrowing_double_to_float_fails(self) -> None:
        """DOUBLE -> FLOAT (narrowing) should fail in strict mode."""
        table = pa.table({"value": pa.array([1.5, 2.5], type=pa.float64())})

        # Feature declared as FLOAT
        feature = Feature(name="value", data_type=DataType.FLOAT)
        feature.options.add_to_group(DefaultOptionKeys.strict_type_enforcement, True)
        feature_set = FeatureSet()
        feature_set.add(feature)

        with pytest.raises(DataTypeMismatchError):
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_boolean_to_int_fails(self) -> None:
        """BOOLEAN -> INT should fail."""
        table = pa.table({"value": pa.array([True, False], type=pa.bool_())})

        feature = Feature.int32_of("value")
        feature_set = FeatureSet()
        feature_set.add(feature)

        with pytest.raises(DataTypeMismatchError):
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))


class TestUntypedFeatures:
    """Test that untyped features are handled correctly."""

    def test_untyped_features_skip_validation(self) -> None:
        """Features without data_type should skip validation."""
        table = pa.table({"value": pa.array(["a", "b"], type=pa.string())})

        feature = Feature.not_typed("value")  # No data_type
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Should NOT raise - untyped features skip validation
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_mixed_typed_and_untyped_validation(self) -> None:
        """Validation should only check typed features, skip untyped."""
        table = pa.table(
            {
                "typed_field": pa.array([25, 30], type=pa.int32()),
                "untyped_field": pa.array(["a", "b"], type=pa.string()),
            }
        )

        # One typed, one untyped
        feature_typed = Feature.int32_of("typed_field")
        feature_untyped = Feature.not_typed("untyped_field")
        feature_set = FeatureSet()
        feature_set.add(feature_typed)
        feature_set.add(feature_untyped)

        # Should NOT raise - typed field matches, untyped skipped
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_untyped_feature_allows_any_type(self) -> None:
        """Untyped features should work with any data type."""
        # Try multiple data types
        tables = [
            pa.table({"field": pa.array([1, 2], type=pa.int32())}),
            pa.table({"field": pa.array([1.5, 2.5], type=pa.float64())}),
            pa.table({"field": pa.array(["a", "b"], type=pa.string())}),
            pa.table({"field": pa.array([True, False], type=pa.bool_())}),
        ]

        feature = Feature.not_typed("field")
        feature_set = FeatureSet()
        feature_set.add(feature)

        for table in tables:
            # Should NOT raise for any type
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))


@PARALLELIZATION_MODES_SYNC_THREADING
class TestEndToEndIntegration:
    """Test complete datatype enforcement pipeline through mloda."""

    def test_same_feature_different_types_separate_execution(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """Same feature requested with different types should execute separately."""
        features = Features(
            [
                Feature(name="TypedFeatureSource", data_type=DataType.INT32, initial_requested_data=True),
                Feature(name="TypedFeatureSource", data_type=DataType.INT64, initial_requested_data=True),
            ]
        )

        run_result = MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)

        # Should get two separate results (because hashes differ)
        assert len(run_result.results) == 2, "Should have separate results for different types"

        # Both should contain the same feature name
        all_columns = []
        for result in run_result.results:
            all_columns.extend(result.column_names)

        assert all_columns.count("TypedFeatureSource") == 2, "Should have feature computed twice"

    def test_typed_feature_validates_correctly(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Typed features should validate data types correctly during execution."""
        features = Features(
            [
                Feature(name="TypedFeatureSource", data_type=DataType.INT32, initial_requested_data=True),
            ]
        )

        run_result = MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)

        assert len(run_result.results) == 1
        result = run_result.results[0]
        assert "TypedFeatureSource" in result.column_names
        assert result.to_pydict()["TypedFeatureSource"] == [25, 30, 35]

    def test_type_mismatch_fails_at_validation(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Type mismatches should be caught during validation."""
        features = Features(
            [
                Feature(name="StringDataSource", data_type=DataType.INT32, initial_requested_data=True),
            ]
        )

        # This should fail because StringDataSource returns strings, not int32
        with pytest.raises(Exception):
            MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)

    def test_widening_allowed_in_pipeline(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Type widening should be allowed throughout the pipeline."""
        features = Features(
            [
                Feature(name="Int64DataSource", data_type=DataType.INT64, initial_requested_data=True),
            ]
        )

        run_result = MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)

        assert len(run_result.results) == 1
        result = run_result.results[0]
        assert "Int64DataSource" in result.column_names

    def test_untyped_feature_bypasses_validation(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Untyped features should bypass all type validation."""
        features = Features(
            [
                Feature(name="StringDataSource", initial_requested_data=True),
            ]
        )

        run_result = MlodaTestRunner.run_api(features, parallelization_modes=modes, flight_server=flight_server)

        assert len(run_result.results) == 1
        result = run_result.results[0]
        assert "StringDataSource" in result.column_names
        assert result.to_pydict()["StringDataSource"] == ["a", "b", "c"]


_RAW_REDUCER_LINK = Link.inner(JoinSpec(ReducerRawSource, "raw_key"), JoinSpec(RowReducer, "raw_key"))
_REDUCER_DIM_LINK = Link.inner(JoinSpec(RowReducer, "raw_key"), JoinSpec(ReducerDim, "dim_key"))
_REDUCER_DIM_LINK_REVERSED = Link.inner(JoinSpec(ReducerDim, "dim_key"), JoinSpec(RowReducer, "raw_key"))
_RAW_DIM_LINK = Link.inner(JoinSpec(ReducerRawSource, "raw_key"), JoinSpec(ReducerDim, "dim_key"))


class _ReducerRunHelpers:
    @staticmethod
    def _run_result(
        features: list[Feature],
        modes: set[ParallelizationMode],
        flight_server: Any,
        links: set[Link] | None = None,
        extra_groups: set[type[FeatureGroup]] | None = None,
    ) -> Any:
        return MlodaTestRunner.run_api(
            Features(features),
            parallelization_modes=modes,
            flight_server=flight_server,
            compute_frameworks=[PyArrowTable, PythonDictFramework],
            links=links,
            plugin_collector=PluginCollector.enabled_feature_groups(
                {ReducerRawSource, RowReducer} | (extra_groups or set())
            ),
        )

    @classmethod
    def _run(
        cls,
        features: list[Feature],
        modes: set[ParallelizationMode],
        flight_server: Any,
        links: set[Link] | None = None,
        extra_groups: set[type[FeatureGroup]] | None = None,
    ) -> list[dict[str, list[Any]]]:
        run_result = cls._run_result(features, modes, flight_server, links, extra_groups)
        as_dicts = [f.to_pydict() if hasattr(f, "to_pydict") else f for f in run_result.results]
        return [{k: list(v) for k, v in frame.items()} for frame in as_dicts]

    @staticmethod
    def _column(frames: list[dict[str, list[Any]]], name: str) -> list[list[Any]]:
        return [frame[name] for frame in frames if name in frame]


@PARALLELIZATION_MODES_ALL
class TestRowReducingGroupJoins(_ReducerRunHelpers):
    """A join consumer of a reduced or derived output reads the right frame in every mode."""

    def _assert_consumer(
        self,
        link: Link,
        modes: set[ParallelizationMode],
        flight_server: Any,
        consumer: type[FeatureGroup] = ReducedJoinConsumer,
        extra_groups: frozenset[type[FeatureGroup]] = frozenset({ReducerDim, ReducedJoinConsumer}),
        expected: tuple[str, ...] = ("a:30", "b:40"),
    ) -> None:
        frames = self._run(
            [Feature(consumer.get_class_name())], modes, flight_server, links={link}, extra_groups=set(extra_groups)
        )

        assert [sorted(c) for c in self._column(frames, consumer.get_class_name())] == [list(expected)]

    def _assert_joined_back(self, link: Link, modes: set[ParallelizationMode], flight_server: Any) -> None:
        frames = self._run(
            [Feature(ReducedJoinedBack.get_class_name())],
            modes,
            flight_server,
            links={link},
            extra_groups={ReducedJoinedBack},
        )

        assert [sorted(c) for c in self._column(frames, ReducedJoinedBack.get_class_name())] == [[40, 50, 80]]

    def test_reduced_output_joined_back_onto_its_input(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        self._assert_joined_back(_RAW_REDUCER_LINK, modes, flight_server)

    def test_reduced_output_joined_back_onto_its_input_reversed(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        link = Link.inner(JoinSpec(RowReducer, "raw_key"), JoinSpec(ReducerRawSource, "raw_key"))
        self._assert_joined_back(link, modes, flight_server)

    @pytest.mark.parametrize("framework", [None, "PythonDictFramework"], ids=["default", "dict"])
    def test_linked_chained_step_computes(
        self, framework: str | None, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        red_count = Feature("red_count", compute_framework=framework) if framework else Feature("red_count")
        frames = self._run(
            [Feature(ReducedJoinedBack.get_class_name()), red_count],
            modes,
            flight_server,
            links={_RAW_REDUCER_LINK},
            extra_groups={ReducedJoinedBack},
        )

        assert [sorted(c) for c in self._column(frames, ReducedJoinedBack.get_class_name())] == [[40, 50, 80]]
        assert self._column(frames, "red_count") == [[2]]
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)

    @pytest.mark.parametrize(
        ("feature", "siblings", "producer", "expected_siblings", "expected"),
        [
            ("sum_and_key", [], RowReducer, {}, [30, 30, 40]),
            ("dict_sum_and_key", [], RowReducer, {}, [30, 30, 40]),
            (
                "dict_sum_and_key",
                [Feature("red_sum", compute_framework="PythonDictFramework")],
                RowReducer,
                {"red_sum": [[30, 40]]},
                [30, 30, 40],
            ),
            (
                "dict_sum_and_key",
                [Feature("red_sum")],
                RowReducer,
                {"red_sum": [[30, 40]]},
                [30, 30, 40],
            ),
            ("dict_plus_one_and_key", [], DictRawPlusOne, {}, [11, 11, 21, 21, 41]),
        ],
        ids=["arrow", "dict", "dict_with_sibling", "dict_with_unpinned_sibling", "dict_non_reducing"],
    )
    @pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
    def test_consumer_of_reduced_output_and_key_with_link(
        self,
        feature: str,
        siblings: list[Feature],
        producer: type[FeatureGroup],
        expected_siblings: dict[str, list[list[Any]]],
        expected: list[int],
        reverse: bool,
        modes: set[ParallelizationMode],
        flight_server: Any,
    ) -> None:
        left, right = (producer, ReducerRawSource) if reverse else (ReducerRawSource, producer)
        link = Link.inner(JoinSpec(left, "raw_key"), JoinSpec(right, "raw_key"))
        frames = self._run(
            [Feature(feature), *siblings],
            modes,
            flight_server,
            links={link},
            extra_groups={SplitFrameConsumer, DictSplitFrameConsumer, DictRawPlusOne},
        )

        assert [sorted(c) for c in self._column(frames, feature)] == [expected]
        for name, column in expected_siblings.items():
            assert self._column(frames, name) == column
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)

    @pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
    def test_joined_back_with_sibling_consumer(
        self, reverse: bool, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        left, right = (RowReducer, ReducerRawSource) if reverse else (ReducerRawSource, RowReducer)
        link = Link.inner(JoinSpec(left, "raw_key"), JoinSpec(right, "raw_key"))
        frames = self._run(
            [Feature("joined_and_plus_one")],
            modes,
            flight_server,
            links={link},
            extra_groups={SplitFrameConsumer, ReducedJoinedBack, RawPlusOne},
        )

        pairs = sorted(
            tuple(int(x) for x in v.split(",")) for c in self._column(frames, "joined_and_plus_one") for v in c
        )
        assert pairs == [(40, 11), (50, 21), (80, 41)]
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)

    def test_joined_consumer_of_reduced_output(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        self._assert_consumer(_REDUCER_DIM_LINK, modes, flight_server)

    def test_joined_consumer_with_reducer_on_the_right_side(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        self._assert_consumer(_REDUCER_DIM_LINK_REVERSED, modes, flight_server)

    def test_joined_consumer_of_derived_group_on_the_left_side(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        link = Link.inner(JoinSpec(RawPlusOne, "raw_key"), JoinSpec(ReducerDim, "dim_key"))
        self._assert_consumer(
            link,
            modes,
            flight_server,
            consumer=DerivedJoinConsumer,
            extra_groups=frozenset({RawPlusOne, ReducerDim, DerivedJoinConsumer}),
            expected=("a:11", "a:21", "b:41"),
        )

    def test_joined_consumer_of_derived_group_on_the_right_side(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        link = Link.inner(JoinSpec(ReducerDim, "dim_key"), JoinSpec(RawPlusOne, "raw_key"))
        self._assert_consumer(
            link,
            modes,
            flight_server,
            consumer=DerivedJoinConsumer,
            extra_groups=frozenset({RawPlusOne, ReducerDim, DerivedJoinConsumer}),
            expected=("a:11", "a:21", "b:41"),
        )


@PARALLELIZATION_MODES_SYNC_THREADING
@pytest.mark.parametrize("dim", [ReducerDim, DictReducerDim], ids=["arrow", "dict"])
@pytest.mark.parametrize("reverse", [False, True], ids=["left_side", "right_side"])
class TestJoinSideReaderCycle:
    @staticmethod
    def _prepare(
        side: type[FeatureGroup],
        reader: type[FeatureGroup],
        dim: type[FeatureGroup],
        reverse: bool,
        modes: set[ParallelizationMode],
        options: Options | None = None,
    ) -> Any:
        left, right = JoinSpec(side, "self_join_key"), JoinSpec(dim, "dim_key")
        link = Link.inner(right, left) if reverse else Link.inner(left, right)
        return mloda.prepare(
            [Feature("self_joined_label", options=options, feature_group=reader)],
            compute_frameworks=[PyArrowTable, PythonDictFramework],
            parallelization_modes=modes,
            links={link},
            plugin_collector=PluginCollector.enabled_feature_groups({ReducerRawSource, dim, side, reader}),
        )

    def test_same_group_side_and_reader_has_actionable_prepare_error(
        self, dim: type[FeatureGroup], reverse: bool, modes: set[ParallelizationMode]
    ) -> None:
        with pytest.raises(ValueError) as exc_info:
            self._prepare(JoinSideAndReader, JoinSideAndReader, dim, reverse, modes)

        message = str(exc_info.value)
        assert JoinSideAndReader.get_class_name() in message
        assert "join" in message.lower()
        assert "side" in message.lower()
        assert "separate feature groups" in message.lower()
        assert "internal error" not in message.lower()

    @pytest.mark.parametrize("side", [JoinSideOnly, JoinSideAndReader], ids=["dedicated_side", "dual_role_side"])
    def test_separate_side_and_reader_compute(
        self,
        side: type[FeatureGroup],
        dim: type[FeatureGroup],
        reverse: bool,
        modes: set[ParallelizationMode],
        flight_server: Any,
    ) -> None:
        session = self._prepare(side, SeparateJoinReader, dim, reverse, modes)
        result = session.run(parallelization_modes=modes, flight_server=flight_server)

        assert len(result) == 1
        assert sorted(result[0].column("self_joined_label").to_pylist()) == ["1:a", "1:a", "2:b"]


@PARALLELIZATION_MODES_SYNC_THREADING
def test_side_and_reader_under_different_group_options_compute(
    modes: set[ParallelizationMode], flight_server: Any
) -> None:
    group = ForeignOptionSideAndReader
    # The dim is the left side, so the key read without options and the one under them land on different frames.
    session = TestJoinSideReaderCycle._prepare(group, group, ReducerDim, True, modes, options=Options(group={"k": 1}))
    result = session.run(parallelization_modes=modes, flight_server=flight_server)

    assert len(result) == 1
    assert sorted(result[0].column("self_joined_label").to_pylist()) == ["1:a", "1:a", "2:b"]


@PARALLELIZATION_MODES_ALL
class TestRowReducingGroupBatching(_ReducerRunHelpers):
    """Each step of a row-reducing group computes on its own frame, whatever the planner splits."""

    def test_different_data_types_run_as_one_step(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        frames = self._run([Feature.int64_of("red_sum"), Feature.int32_of("red_max")], modes, flight_server)

        assert len(frames) == 1
        assert frames[0]["red_sum"] == [30, 40]
        assert frames[0]["red_max"] == [20, 40]

    def test_pinned_and_unpinned_framework_run_as_one_step(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        frames = self._run(
            [Feature("red_sum", compute_framework="PyArrowTable"), Feature("red_max")], modes, flight_server
        )

        assert len(frames) == 1
        assert frames[0]["red_sum"] == [30, 40]
        assert frames[0]["red_max"] == [20, 40]

    def test_same_name_two_data_types_return_both_results(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        features = [Feature.int32_of("red_sum"), Feature.int64_of("red_sum")]
        frames = self._run(features, modes, flight_server)

        assert len(frames) == 2
        assert [frame["red_sum"] for frame in frames] == [[30, 40], [30, 40]]

    def test_distinct_option_groups_compute(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        frames = self._run(
            [
                Feature("red_sum", options=Options(group={"k": 1})),
                Feature("red_max", options=Options(group={"k": 2})),
            ],
            modes,
            flight_server,
        )

        assert len(frames) == 2
        assert self._column(frames, "red_sum") == [[30, 40]]
        assert self._column(frames, "red_max") == [[20, 40]]

    @pytest.mark.parametrize(
        "features, expected_sum",
        [
            ([Feature("red_count"), Feature("red_sum")], [[30, 40]]),
            (
                [Feature("red_count"), Feature.int32_of("red_sum"), Feature.int64_of("red_sum")],
                [[30, 40], [30, 40]],
            ),
        ],
        ids=["untyped", "typed_siblings"],
    )
    def test_chained_same_group_names_compute(
        self,
        features: list[Feature],
        expected_sum: list[list[int]],
        modes: set[ParallelizationMode],
        flight_server: Any,
    ) -> None:
        frames = self._run(features, modes, flight_server)

        assert self._column(frames, "red_count") == [[2]]
        assert self._column(frames, "red_sum") == expected_sum

    def test_non_reducing_sibling_reads_unreduced_input(
        self, modes: set[ParallelizationMode], flight_server: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[Any] = []

        def _defer_ready_step(orchestrator: Any, step: Any, made_progress: bool) -> bool:
            if not isinstance(step, FeatureGroupStep):
                return False
            if step.feature_group is RowReducer:
                seen.append(step)
            if step.feature_group is not RawPlusOne or not made_progress:
                return False
            return not any(s.uuid in orchestrator.worker_manager.result_uuids_collection for s in seen)

        monkeypatch.setattr(ExecutionOrchestrator, "_defer_ready_step", _defer_ready_step)
        frames = self._run(
            [Feature("red_sum"), Feature("raw_plus_one")], modes, flight_server, extra_groups={RawPlusOne}
        )

        assert self._column(frames, "raw_plus_one") == [[11, 21, 41]]
        assert self._column(frames, "red_sum") == [[30, 40]]

    def test_reducing_step_fed_by_a_hop_computes(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        frames = self._run([Feature("red_sum", compute_framework="PythonDictFramework")], modes, flight_server)

        assert self._column(frames, "red_sum") == [[30, 40]]

    def test_reducing_step_reading_a_join_result_computes(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        frames = self._run(
            [Feature("joined_sum")],
            modes,
            flight_server,
            links={_RAW_DIM_LINK},
            extra_groups={ReducerDim, ReducedAfterJoin},
        )

        assert self._column(frames, "joined_sum") == [[30, 40]]

    @pytest.mark.parametrize(
        "features",
        [
            [Feature("raw_plus_one")],
            [Feature.int32_of("red_sum"), Feature.int64_of("red_sum"), Feature("red_count")],
        ],
        ids=["plain", "reducing"],
    )
    def test_every_frame_is_released_after_the_run(
        self,
        features: list[Feature],
        modes: set[ParallelizationMode],
        flight_server: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        runners = record_runners(monkeypatch)
        self._run_result(features, modes, flight_server, extra_groups={RawPlusOne})

        assert len(runners) == 1
        assert all(cfw.data is None for cfw in runners[0].executor.cfw_collection.values())
        MlodaTestRunner.assert_flight_server_clean(modes, flight_server)


class NonReducingReducer(RowReducer):
    """Same logic as RowReducer but does not declare replaces_rows."""

    @classmethod
    def replaces_rows(cls) -> bool:
        return False


class ReducingRawSource(ReducerRawSource):
    """Root group that declares replaces_rows."""

    @classmethod
    def replaces_rows(cls) -> bool:
        return True


class TypedCountReducer(RowReducer):
    """RowReducer whose red_count reads the int32 red_sum."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        if str(feature_name) == "red_count":
            return {Feature.int32_of("red_sum")}
        return {Feature("raw_key"), Feature("raw_val")}


def _plan_reducer(
    group: type[FeatureGroup],
    features: list[Feature],
    extra_groups: set[type[FeatureGroup]] | None = None,
    links: set[Link] | None = None,
) -> Any:
    return mloda.prepare(
        features,
        links=links,
        compute_frameworks=[PyArrowTable, PythonDictFramework],
        plugin_collector=PluginCollector.enabled_feature_groups({ReducerRawSource, group, *(extra_groups or set())}),
    )


class TestRowReducingGroupPlan:
    """Steps of a non-root row-reducing group plan with their own frame."""

    @pytest.mark.parametrize(
        "features",
        [
            [Feature.int32_of("red_sum"), Feature.int64_of("red_sum")],
            [Feature("red_sum", options=Options({"k": 1})), Feature("red_max", options=Options({"k": 2}))],
        ],
        ids=["same_name_two_data_types", "different_options"],
    )
    def test_split_steps_plan_with_own_frames(self, features: list[Feature]) -> None:
        session = _plan_reducer(RowReducer, features)

        assert session.engine is not None
        steps = [
            s
            for s in session.engine.execution_planner
            if isinstance(s, FeatureGroupStep) and s.feature_group is RowReducer
        ]
        assert len(steps) == 2
        assert all(s.compute_framework is PyArrowTable for s in steps)
        assert all(s.own_frame is True for s in steps)

    @pytest.mark.parametrize(
        "group, features",
        [
            (RowReducer, [Feature("red_count"), Feature.int32_of("red_sum"), Feature.int64_of("red_sum")]),
            (
                TypedCountReducer,
                [Feature.int32_of("red_sum"), Feature.int64_of("red_sum"), Feature("red_count")],
            ),
            (
                TypedCountReducer,
                [Feature.int32_of("red_sum"), Feature.int64_of("red_sum"), Feature.int64_of("red_count")],
            ),
        ],
        ids=["untyped_count_default_input", "untyped_count_typed_input", "typed_count_typed_input"],
    )
    def test_dependent_member_gets_own_step(self, group: type[FeatureGroup], features: list[Feature]) -> None:
        session = _plan_reducer(group, features)

        assert session.engine is not None
        steps = [
            s for s in session.engine.execution_planner if isinstance(s, FeatureGroupStep) and s.feature_group is group
        ]
        count_steps = [s for s in steps if "red_count" in {str(n) for n in s.features.get_all_names()}]
        assert len(count_steps) == 1
        assert all("red_sum" not in {str(n) for n in s.features.get_all_names()} for s in count_steps)

    def test_root_group_declaring_replaces_rows_with_split_plans(self) -> None:
        session = _plan_reducer(ReducingRawSource, [Feature.int32_of("raw_val"), Feature.int64_of("raw_val")])

        assert session.engine is not None
        steps = [
            s
            for s in session.engine.execution_planner
            if isinstance(s, FeatureGroupStep) and s.feature_group is ReducingRawSource
        ]
        assert len(steps) == 2
        assert len({s.compute_framework for s in steps}) == 1
        assert all(s.own_frame is False for s in steps)

    @pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
    def test_consumer_downstream_of_a_join_plans(self, reverse: bool) -> None:
        left, right = (RowReducer, ReducerRawSource) if reverse else (ReducerRawSource, RowReducer)
        link = Link.inner(JoinSpec(left, "raw_key"), JoinSpec(right, "raw_key"))
        session = _plan_reducer(
            RowReducer,
            [Feature("joined_and_plus_one")],
            extra_groups={SplitFrameConsumer, ReducedJoinedBack, RawPlusOne},
            links={link},
        )

        assert session.engine is not None

    @pytest.mark.parametrize(
        "group, feature, extra_groups, consumer, parents, hint, links",
        [
            (
                RowReducer,
                Feature("count_and_sum"),
                {SplitFrameConsumer},
                SplitFrameConsumer,
                ("red_count", "red_sum"),
                "separate feature groups",
                None,
            ),
            (
                RowReducer,
                Feature(ReducedJoinedBack.get_class_name()),
                {ReducedJoinedBack},
                ReducedJoinedBack,
                ("red_sum", "raw_val"),
                "expose the needed column",
                None,
            ),
            (
                RowReducer,
                Feature("sum_and_key"),
                {SplitFrameConsumer},
                SplitFrameConsumer,
                ("red_sum", "raw_key"),
                "expose the needed column",
                None,
            ),
            (
                RowReducer,
                Feature("sum_and_plus_one"),
                {SplitFrameConsumer, RawPlusOne},
                SplitFrameConsumer,
                ("red_sum", "raw_plus_one"),
                "expose the needed column",
                None,
            ),
            (
                RowReducer,
                Feature("dict_sum_and_val"),
                {DictSplitFrameConsumer},
                DictSplitFrameConsumer,
                ("red_sum", "raw_val"),
                "expose the needed column",
                None,
            ),
            (
                RowReducer,
                Feature("count_and_val"),
                {SplitFrameConsumer},
                SplitFrameConsumer,
                ("red_count", "raw_val"),
                "expose the needed column",
                {_RAW_REDUCER_LINK},
            ),
            (
                RowReducer,
                Feature("count_sum_and_key"),
                {SplitFrameConsumer},
                SplitFrameConsumer,
                ("red_count",),
                "expose the needed column",
                {_RAW_REDUCER_LINK},
            ),
            (
                RowReducer,
                Feature("joined_and_count"),
                {SplitFrameConsumer, ReducedJoinedBack},
                SplitFrameConsumer,
                ("red_count",),
                "expose the needed column",
                {_RAW_REDUCER_LINK},
            ),
            (
                TwoSourceReducer,
                Feature("sum_and_dim"),
                {ReducerDim, SplitFrameConsumer},
                SplitFrameConsumer,
                # This message names the parent group, not the features read from it.
                (TwoSourceReducer.get_class_name(),),
                "separate steps",
                None,
            ),
        ],
        ids=[
            "two_reducing_steps",
            "reduced_and_unreduced_input",
            "reduced_and_group_key",
            "reduced_and_sibling",
            "cross_framework_pinned",
            "linked_reduced_and_unreduced",
            "linked_count_sum_and_key",
            "linked_joined_and_count",
            "calls_split_by_their_sources",
        ],
    )
    def test_consumer_reading_two_frames_raises_at_prepare(
        self,
        group: type[FeatureGroup],
        feature: Feature,
        extra_groups: set[type[FeatureGroup]],
        consumer: type[FeatureGroup],
        parents: tuple[str, ...],
        hint: str,
        links: set[Link] | None,
    ) -> None:
        with pytest.raises(ValueError) as exc_info:
            _plan_reducer(group, [feature], extra_groups=extra_groups, links=links)

        message = str(exc_info.value)
        assert consumer.get_class_name() in message
        assert hint in message
        assert all(parent in message for parent in parents)
        if links is None:
            assert "Link" in message
        else:
            assert "A Link already joins" in message


class TestValidatorEdgeCases:
    """Test edge cases in validation logic."""

    def test_validation_with_missing_column(self) -> None:
        """Validator should skip features not present in data."""
        table = pa.table({"present": pa.array([1, 2], type=pa.int32())})

        feature_present = Feature.int32_of("present")
        feature_missing = Feature.int32_of("missing")
        feature_set = FeatureSet()
        feature_set.add(feature_present)
        feature_set.add(feature_missing)

        # Should NOT raise - missing columns are skipped
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_validation_with_empty_feature_set(self) -> None:
        """Validator should handle empty feature set."""
        table = pa.table({"value": pa.array([1, 2], type=pa.int32())})
        feature_set = FeatureSet()

        # Should NOT raise
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_validation_with_null_values(self) -> None:
        """Validator should handle null values correctly."""
        table = pa.table({"value": pa.array([1, None, 3], type=pa.int32())})

        feature = Feature.int32_of("value")
        feature_set = FeatureSet()
        feature_set.add(feature)

        # Should NOT raise - nulls are allowed
        DataTypeValidator.validate(feature_set, _arrow_resolver(table))

    def test_multiple_features_one_mismatch(self) -> None:
        """If one feature mismatches, validation should fail."""
        table = pa.table(
            {
                "good": pa.array([1, 2], type=pa.int32()),
                "bad": pa.array(["a", "b"], type=pa.string()),
            }
        )

        feature_good = Feature.int32_of("good")
        feature_bad = Feature.int32_of("bad")  # Declared INT32, actually STRING
        feature_set = FeatureSet()
        feature_set.add(feature_good)
        feature_set.add(feature_bad)

        with pytest.raises(DataTypeMismatchError) as exc_info:
            DataTypeValidator.validate(feature_set, _arrow_resolver(table))

        # Should complain about the bad field
        assert "bad" in str(exc_info.value)
        assert "INT32" in str(exc_info.value)
        assert "STRING" in str(exc_info.value)


@PARALLELIZATION_MODES_SYNC_THREADING
class TestStrictTypeEnforcementPropagation:
    """Test that mloda strict_type_enforcement propagates and works end-to-end."""

    def test_strict_enforcement_raises_on_mismatch_but_lenient_passes(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """
        Test both strict and lenient mode behavior:
        - strict=True: INT32 declared but INT64 returned → raises DataTypeMismatchError
        - strict=False: INT32 declared but INT64 returned → passes (lenient allows numeric widening)
        """

        # FeatureGroup that returns INT64 regardless of declared type
        class ReturnsInt64(DataCreatorFeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"ReturnsInt64"}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return {"ReturnsInt64": pa.array([1, 2, 3], type=pa.int64())}

        plugin_collector = PluginCollector.enabled_feature_groups({ReturnsInt64})

        # STRICT MODE: Should raise because INT32 declared but INT64 returned
        # Note: DataTypeMismatchError is wrapped in Exception by Runner
        with pytest.raises(Exception) as exc_info:
            MlodaTestRunner.run_api(
                Features([Feature.int32_of("ReturnsInt64")]),
                parallelization_modes=modes,
                flight_server=flight_server,
                plugin_collector=plugin_collector,
                strict_type_enforcement=True,
            )
        assert "INT32" in str(exc_info.value)
        assert "INT64" in str(exc_info.value)
        assert isinstance(exc_info.value, DataTypeMismatchError)

        # LENIENT MODE: Should pass because numeric types are interchangeable
        result = MlodaTestRunner.run_api(
            Features([Feature.int32_of("ReturnsInt64")]),
            parallelization_modes=modes,
            flight_server=flight_server,
            plugin_collector=plugin_collector,
            strict_type_enforcement=False,
        )
        assert len(result.results) == 1

    def test_strict_enforcement_propagates_to_dependencies(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """
        Test that strict_type_enforcement propagates to dependency features.

        - Parent feature requests a dependency with INT32
        - Dependency FeatureGroup returns INT64
        - strict=True: Should raise DataTypeMismatchError on the DEPENDENCY
        """

        # Dependency: returns INT64 regardless of declared type
        class BaseFG(DataCreatorFeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"BaseFG"}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return {"BaseFG": pa.array([1, 2, 3], type=pa.int64())}

        # Parent: depends on BaseFG with INT32 type
        class DerivedFG(FeatureGroup):
            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature.int32_of("BaseFG")}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return {"DerivedFG": pa.array([10, 20, 30], type=pa.int64())}

        plugin_collector = PluginCollector.enabled_feature_groups({BaseFG, DerivedFG})

        # STRICT MODE: Should raise on BaseFG (dependency) type mismatch
        # Note: DataTypeMismatchError is wrapped in Exception by Runner
        with pytest.raises(Exception) as exc_info:
            MlodaTestRunner.run_api(
                Features([Feature.int64_of("DerivedFG")]),
                parallelization_modes=modes,
                flight_server=flight_server,
                plugin_collector=plugin_collector,
                strict_type_enforcement=True,
            )
        # Error should mention the dependency feature
        assert "BaseFG" in str(exc_info.value)
        assert "INT32" in str(exc_info.value)
        assert "INT64" in str(exc_info.value)
        assert isinstance(exc_info.value, DataTypeMismatchError)


class DroppedInputConsumer(FeatureGroup):
    """Reads red_sum and raw_val, the latter dropped by NonReducingReducer."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"dropped_input_consumer"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("red_sum"), Feature("raw_val")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"dropped_input_consumer": [1]}


class TestMissingInputNamesDroppingGroup:
    @PARALLELIZATION_MODES_ALL
    def test_error_names_dropping_group_and_suggests_replaces_rows(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        with pytest.raises(MissingInputFeatureError) as exc_info:
            mloda.run_all(
                [Feature("dropped_input_consumer")],
                compute_frameworks=[PyArrowTable],
                parallelization_modes=modes,
                flight_server=flight_server,
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {ReducerRawSource, NonReducingReducer, DroppedInputConsumer}
                ),
            )

        message = str(exc_info.value)
        assert "raw_val" in exc_info.value.missing_inputs
        assert "NonReducingReducer" in message
        assert "replaces_rows()" in message
        assert "Link" in message

    @staticmethod
    def _framework_with_missing_input() -> tuple[PyArrowTable, FeatureSet]:
        cfw = PyArrowTable(mode=ParallelizationMode.SYNC, children_if_root=frozenset())
        cfw.set_data(pa.table({"present": [1]}))
        features = FeatureSet()
        features.declared_input_features_resolved = True
        features.declared_input_columns = {"consumer": ("raw_val",)}
        return cfw, features

    def test_missing_input_without_dropped_by_attribute_raises_missing_input_error(self) -> None:
        """A worker-unpickled framework may lack _dropped_by; the check must not raise AttributeError."""
        cfw, features = self._framework_with_missing_input()
        del cfw._dropped_by

        with pytest.raises(MissingInputFeatureError) as exc_info:
            cfw.run_validate_input_features(DroppedInputConsumer, features)

        assert exc_info.value.missing_inputs == ("raw_val",)

    def test_missing_input_hint_only_for_recorded_drops(self) -> None:
        cfw, features = self._framework_with_missing_input()
        cfw._dropped_by["other"] = "SomeGroup"

        with pytest.raises(MissingInputFeatureError) as exc_info:
            cfw.run_validate_input_features(DroppedInputConsumer, features)

        assert "SomeGroup" not in str(exc_info.value)

    def test_reappearing_input_clears_its_previous_drop(self) -> None:
        cfw, consumer_features = self._framework_with_missing_input()
        cfw.set_data(pa.table({"raw_key": [1, 2], "raw_val": [10, 20]}))
        cfw.set_column_names()
        cfw.run_calculation(NonReducingReducer, FeatureSet([Feature("red_sum")]), None)

        with pytest.raises(MissingInputFeatureError) as before:
            cfw.run_validate_input_features(DroppedInputConsumer, consumer_features)
        assert before.value.dropped_by == (("raw_val", "NonReducingReducer"),)

        cfw.run_calculation(
            ReducerRawSource, FeatureSet([Feature("raw_val")]), None, data=pa.table({"present": [1, 2, 3]})
        )
        assert "raw_val" in cfw.get_column_names()

        cfw.set_data(pa.table({"present": [1]}))
        with pytest.raises(MissingInputFeatureError) as after:
            cfw.run_validate_input_features(DroppedInputConsumer, consumer_features)
        assert after.value.missing_inputs == ("raw_val",)
        assert after.value.dropped_by == ()

"""Tests for mask engine: setup wiring and integration with FeatureGroups.

Per-framework mask engine tests live in the framework-specific test directories and
use the shared suites in mloda._testing.compute_framework.mask_suite.
"""

from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pandas as pd
import pytest

from mloda.core.abstract_plugins.components.contract.comparison_contract import TimeValueError
from mloda.provider import ComputeFramework, FeatureSet, DataCreatorFeatureGroup
from mloda.user import Feature, Features, ParallelizationMode
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_mask_engine import (
    PyArrowMaskEngine,
)
from mloda_plugins.compute_framework.base_implementations.pandas.pandas_mask_engine import (
    PandasMaskEngine,
)
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_mask_engine import (
    PythonDictMaskEngine,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import (
    PythonDictFramework,
)
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_mask_engine import (
    DuckDBMaskEngine,
)
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_framework import SqliteFramework
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_mask_engine import (
    SqliteMaskEngine,
)
from tests.test_core.test_tooling import MlodaTestRunner, PARALLELIZATION_MODES_SYNC_THREADING

try:
    import polars as pl
    from mloda_plugins.compute_framework.base_implementations.polars.polars_mask_engine import (
        PolarsMaskEngine,
    )
    from mloda_plugins.compute_framework.base_implementations.polars.dataframe import PolarsDataFrame
except ImportError:
    pl = None  # type: ignore[assignment]
    PolarsMaskEngine = None  # type: ignore[assignment, misc]
    PolarsDataFrame = None  # type: ignore[assignment, misc]

try:
    from mloda_plugins.compute_framework.base_implementations.spark.spark_framework import SparkFramework
    from mloda_plugins.compute_framework.base_implementations.spark.spark_mask_engine import (
        SparkMaskEngine,
    )

    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    SparkFramework = None  # type: ignore[assignment, misc]
    SparkMaskEngine = None  # type: ignore[assignment, misc]


# ---------------------------------------------------------------------------
# 1. Setup wiring tests (all frameworks)
# ---------------------------------------------------------------------------


class TestMaskEngineSetupWiring:
    def test_pyarrow_framework_provides_mask_engine(self) -> None:
        assert PyArrowTable.mask_engine() is PyArrowMaskEngine

    def test_pandas_framework_provides_mask_engine(self) -> None:
        assert PandasDataFrame.mask_engine() is PandasMaskEngine

    def test_python_dict_framework_provides_mask_engine(self) -> None:
        assert PythonDictFramework.mask_engine() is PythonDictMaskEngine

    def test_duckdb_framework_provides_mask_engine(self) -> None:
        assert DuckDBFramework.mask_engine() is DuckDBMaskEngine

    def test_sqlite_framework_provides_mask_engine(self) -> None:
        assert SqliteFramework.mask_engine() is SqliteMaskEngine

    @pytest.mark.skipif(pl is None, reason="polars not installed")
    def test_polars_framework_provides_mask_engine(self) -> None:
        assert PolarsDataFrame.mask_engine() is PolarsMaskEngine

    @pytest.mark.skipif(not SPARK_AVAILABLE, reason="pyspark not installed")
    def test_spark_framework_provides_mask_engine(self) -> None:
        assert SparkFramework.mask_engine() is SparkMaskEngine

    def test_set_mask_engine_wires_mask_engine(self) -> None:
        """set_mask_engine() sets mask_engine on the FeatureSet."""
        cfw = PyArrowTable(
            mode=ParallelizationMode.SYNC,
            children_if_root=frozenset(),
        )
        features = FeatureSet()
        assert features.mask_engine is None
        cfw.set_mask_engine(features)
        assert features.mask_engine is PyArrowMaskEngine


class TestBoundAwarenessGuard:
    def test_engine_without_classifier_skips_the_guard(self) -> None:
        class NoClassifierEngine(PythonDictMaskEngine):
            column_classifier = None

        data = {"ts": [datetime(2023, 1, 2, 12, tzinfo=UTC)]}
        NoClassifierEngine._require_bound_awareness(data, "ts", datetime(2023, 1, 2, 12))
        day = np.datetime64("2023-01-02", "D")
        assert NoClassifierEngine._comparable_bounds(data, "ts", day, datetime(2023, 1, 2, 12)) == (
            day,
            datetime(2023, 1, 2, 12),
        )

    @pytest.mark.parametrize("data", [{"x": ["a"]}, {"x": [1]}], ids=["string", "int"])
    @pytest.mark.parametrize("bound", [datetime(2023, 1, 2, 12, tzinfo=UTC), date(2023, 1, 2)], ids=["aware", "date"])
    def test_non_temporal_column_is_untouched(self, data: dict[str, list[Any]], bound: Any) -> None:
        PythonDictMaskEngine._require_bound_awareness(data, "x", bound)

    def test_nat_bound_is_ignored(self) -> None:
        data = {"ts": [datetime(2023, 1, 2, 12, tzinfo=UTC)]}
        PythonDictMaskEngine._require_bound_awareness(data, "ts", pd.NaT)
        (bound,) = PythonDictMaskEngine._comparable_bounds(data, "ts", pd.NaT)
        assert bound is pd.NaT
        nat_day = np.datetime64("NaT", "D")
        (bound,) = PythonDictMaskEngine._comparable_bounds({"c": [date(2023, 1, 2)]}, "c", nat_day)
        assert np.isnat(bound)

    @pytest.mark.parametrize(
        ("data", "expected"),
        [
            ({"c": [date(2023, 1, 2)]}, date(2023, 1, 2)),
            ({"c": [datetime(2023, 1, 2, 12)]}, datetime(2023, 1, 2)),
        ],
        ids=["date_column", "naive_datetime_column"],
    )
    def test_day_unit_numpy_bound_is_converted(self, data: dict[str, list[Any]], expected: Any) -> None:
        (bound,) = PythonDictMaskEngine._comparable_bounds(data, "c", np.datetime64("2023-01-02", "D"))
        assert type(bound) is type(expected)
        assert bound == expected

    def test_mixed_bounds_pass_through_unchanged(self) -> None:
        data = {"c": [date(2023, 1, 2)]}
        day = np.datetime64("2023-01-02", "D")
        bounds = PythonDictMaskEngine._comparable_bounds(data, "c", date(2023, 1, 3), day)
        assert bounds[0] == date(2023, 1, 3)
        assert bounds[1] == date(2023, 1, 2)
        assert type(bounds[1]) is date
        unchanged = PythonDictMaskEngine._comparable_bounds({"x": ["a"]}, "x", date(2023, 1, 3), 5)
        assert unchanged == (date(2023, 1, 3), 5)

    def test_year_10000_day_bound_raises(self) -> None:
        data = {"c": [date(2023, 1, 2)]}
        with pytest.raises(TimeValueError):
            PythonDictMaskEngine._comparable_bounds(data, "c", np.datetime64("10000-01-01", "D"))

    def test_microsecond_numpy_bound_on_date_column_raises(self) -> None:
        data = {"d": [date(2023, 1, 2)]}
        with pytest.raises(TimeValueError, match="date with a timestamp"):
            PythonDictMaskEngine._require_bound_awareness(data, "d", np.datetime64("2023-01-02T12:00:00", "us"))


# ---------------------------------------------------------------------------
# 2. Integration test with MlodaTestRunner
# ---------------------------------------------------------------------------


class MaskEngineFeatureGroup(DataCreatorFeatureGroup):
    """FeatureGroup that uses the mask engine to apply inline masking."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B"])
        status = pa.array(["active", "inactive", "active", "inactive"])
        value = pa.array([10, 20, 30, 40])

        assert features.mask_engine is not None
        engine = features.mask_engine
        mask = engine.equal(pa.table({"status": status}), "status", "active")
        masked_value = pc.if_else(mask, value, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_value[j].is_valid:
                    total += masked_value[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "status": status})


class MaskEngineNoMaskFeatureGroup(DataCreatorFeatureGroup):
    """Mask engine with all_true returns all-True mask.

    All values contribute to the region sum.
    Region A: 10 + 20 = 30, Region B: 30 + 40 = 70. Result: [30, 30, 70, 70].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B"])
        status = pa.array(["active", "inactive", "active", "inactive"])
        value = pa.array([10, 20, 30, 40])

        assert features.mask_engine is not None
        engine = features.mask_engine
        mask = engine.all_true(pa.table({"status": status}))
        masked_value = pc.if_else(mask, value, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_value[j].is_valid:
                    total += masked_value[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "status": status})


class MaskEngineRangeFeatureGroup(DataCreatorFeatureGroup):
    """Mask engine with range mask via combine(greater_equal, less_equal).

    Data: region=[A,A,B,B], value=[10,20,30,40], weight=[1,2,3,4].
    With mask value in [15, 35]: mask=[F,T,T,F], masked weights=[None,2,3,None].
    Region A: 2, Region B: 3. Result: [2, 2, 3, 3].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "value"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B"])
        value = pa.array([10, 20, 30, 40])
        weight = pa.array([1, 2, 3, 4])

        assert features.mask_engine is not None
        engine = features.mask_engine
        table = pa.table({"value": value})
        mask_min = engine.greater_equal(table, "value", 15)
        mask_max = engine.less_equal(table, "value", 35)
        mask = engine.combine(mask_min, mask_max)
        masked_weight = pc.if_else(mask, weight, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_weight[j].is_valid:
                    total += masked_weight[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "value": value})


class MaskEngineCategoricalFeatureGroup(DataCreatorFeatureGroup):
    """Mask engine with categorical mask via is_in.

    Data: region=[A,A,B,B,B], status=[active,pending,inactive,active,pending],
          value=[10,20,30,40,50].
    With mask status in ("active","pending"): mask=[T,T,F,T,T],
    masked values=[10,20,None,40,50]. Region A: 30, Region B: 90.
    Result: [30, 30, 90, 90, 90].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B", "B"])
        status = pa.array(["active", "pending", "inactive", "active", "pending"])
        value = pa.array([10, 20, 30, 40, 50])

        assert features.mask_engine is not None
        engine = features.mask_engine
        mask = engine.is_in(pa.table({"status": status}), "status", ("active", "pending"))
        masked_value = pc.if_else(mask, value, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_value[j].is_valid:
                    total += masked_value[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "status": status})


class MaskEngineMultiMaskFeatureGroup(DataCreatorFeatureGroup):
    """Mask engine with AND-combined masks on same column.

    Data: region=[A,A,B,B,B], value=[5,15,25,35,45], weight=[1,2,3,4,5].
    With mask value >= 10 AND value <= 35: mask=[F,T,T,T,F],
    masked weights=[None,2,3,4,None]. Region A: 2, Region B: 7.
    Result: [2, 2, 7, 7, 7].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "value"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B", "B"])
        value = pa.array([5, 15, 25, 35, 45])
        weight = pa.array([1, 2, 3, 4, 5])

        assert features.mask_engine is not None
        engine = features.mask_engine
        table = pa.table({"value": value})
        mask_min = engine.greater_equal(table, "value", 10)
        mask_max = engine.less_equal(table, "value", 35)
        mask = engine.combine(mask_min, mask_max)
        masked_weight = pc.if_else(mask, weight, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_weight[j].is_valid:
                    total += masked_weight[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "value": value})


class MaskEngineBetweenFeatureGroup(DataCreatorFeatureGroup):
    """Mask engine with between() convenience method.

    Data: region=[A,A,B,B], value=[10,20,30,40], weight=[1,2,3,4].
    With between(value, 15, 35): mask=[F,T,T,F], masked weights=[None,2,3,None].
    Region A: 2, Region B: 3. Result: [2, 2, 3, 3].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "value"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B"])
        value = pa.array([10, 20, 30, 40])
        weight = pa.array([1, 2, 3, 4])

        assert features.mask_engine is not None
        engine = features.mask_engine
        mask = engine.between(pa.table({"value": value}), "value", 15, 35)
        masked_weight = pc.if_else(mask, weight, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_weight[j].is_valid:
                    total += masked_weight[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "value": value})


class MaskEngineAllOfFeatureGroup(DataCreatorFeatureGroup):
    """Mask engine with all_of() convenience method.

    Data: region=[A,A,B,B,B], value=[5,15,25,35,45], weight=[1,2,3,4,5].
    With all_of([value >= 10, value <= 35]): mask=[F,T,T,T,F],
    masked weights=[None,2,3,4,None]. Region A: 2, Region B: 7.
    Result: [2, 2, 7, 7, 7].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "value"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B", "B"])
        value = pa.array([5, 15, 25, 35, 45])
        weight = pa.array([1, 2, 3, 4, 5])

        assert features.mask_engine is not None
        engine = features.mask_engine
        table = pa.table({"value": value})
        masks = [
            engine.greater_equal(table, "value", 10),
            engine.less_equal(table, "value", 35),
        ]
        mask = engine.all_of(table, masks)
        masked_weight = pc.if_else(mask, weight, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_weight[j].is_valid:
                    total += masked_weight[j].as_py()
            result.append(total)

        return pa.table({cls.get_class_name(): result, "value": value})


@PARALLELIZATION_MODES_SYNC_THREADING
class TestMaskEngineIntegration:
    def test_mask_engine_equal_produces_correct_result(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """MaskEngineFeatureGroup should produce [10, 10, 30, 30]."""
        feature_name = "MaskEngineFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [10, 10, 30, 30]

    def test_mask_engine_row_count_preserved(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Explicit row count assertion: all 4 rows preserved, not eliminated."""
        feature_name = "MaskEngineFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [10, 10, 30, 30]
            assert len(data[feature_name]) == 4

    def test_mask_engine_all_true(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """all_true mask: all values contribute. Region A: 30, B: 70."""
        feature_name = "MaskEngineNoMaskFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [30, 30, 70, 70]
            assert len(data[feature_name]) == 4

    def test_mask_engine_range(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Range mask via combine(greater_equal, less_equal). Result: [2, 2, 3, 3]."""
        feature_name = "MaskEngineRangeFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [2, 2, 3, 3]
            assert len(data[feature_name]) == 4

    def test_mask_engine_categorical(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """Categorical mask via is_in. Result: [30, 30, 90, 90, 90]."""
        feature_name = "MaskEngineCategoricalFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [30, 30, 90, 90, 90]
            assert len(data[feature_name]) == 5

    def test_mask_engine_multi_mask_combined(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """AND-combined masks. Result: [2, 2, 7, 7, 7]."""
        feature_name = "MaskEngineMultiMaskFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [2, 2, 7, 7, 7]
            assert len(data[feature_name]) == 5

    def test_mask_engine_between(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """between() convenience method. Result: [2, 2, 3, 3]."""
        feature_name = "MaskEngineBetweenFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [2, 2, 3, 3]
            assert len(data[feature_name]) == 4

    def test_mask_engine_all_of(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """all_of() convenience method. Result: [2, 2, 7, 7, 7]."""
        feature_name = "MaskEngineAllOfFeatureGroup"
        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [2, 2, 7, 7, 7]
            assert len(data[feature_name]) == 5

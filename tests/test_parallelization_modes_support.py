"""Tests for per-framework ``supported_parallelization_modes()`` and mode filtering.

Covers the base class (all three modes), Sqlite/DuckDB (SYNC only), Spark/Iceberg
(SYNC+THREADING), ``SetupComputeFramework`` filtering, and delegation from
feature-group, transform and join steps.
"""

from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from mloda.core.abstract_plugins.components.feature_collection import Features
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.components.parallelization_modes import ParallelizationMode
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.api.prepare.setup_compute_framework import SetupComputeFramework
from mloda.core.core.cfw_manager import CfwManager
from mloda.core.core.step.abstract_step import Step
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.core.step.join_step import JoinStep
from mloda.core.core.step.transform_frame_work_step import TransformFrameworkStep
from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_framework import SqliteFramework
from mloda_plugins.compute_framework.base_implementations.duckdb.duckdb_framework import DuckDBFramework
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.compute_framework.base_implementations.spark.spark_framework import SparkFramework
from mloda_plugins.compute_framework.base_implementations.iceberg.iceberg_framework import IcebergFramework


class TestComputeFrameworkSupportedParallelizationModes:
    """Tests for ComputeFramework.supported_parallelization_modes() base class method."""

    def test_base_class_returns_all_three_modes(self) -> None:
        """ComputeFramework base class must return all three parallelization modes."""
        result = ComputeFramework.supported_parallelization_modes()
        assert result == {
            ParallelizationMode.SYNC,
            ParallelizationMode.THREADING,
            ParallelizationMode.MULTIPROCESSING,
        }

    def test_base_class_returns_a_set(self) -> None:
        """ComputeFramework.supported_parallelization_modes() must return a set."""
        result = ComputeFramework.supported_parallelization_modes()
        assert isinstance(result, set)


class TestSqliteFrameworkSupportedParallelizationModes:
    """Tests for SqliteFramework.supported_parallelization_modes()."""

    def test_sqlite_returns_sync_only(self) -> None:
        """SqliteFramework must only support SYNC mode (no threading, no multiprocessing)."""
        result = SqliteFramework.supported_parallelization_modes()
        assert result == {ParallelizationMode.SYNC}

    def test_sqlite_does_not_support_threading(self) -> None:
        """SqliteFramework must not include THREADING in supported modes."""
        result = SqliteFramework.supported_parallelization_modes()
        assert ParallelizationMode.THREADING not in result

    def test_sqlite_does_not_support_multiprocessing(self) -> None:
        """SqliteFramework must not include MULTIPROCESSING in supported modes."""
        result = SqliteFramework.supported_parallelization_modes()
        assert ParallelizationMode.MULTIPROCESSING not in result

    def test_sqlite_returns_a_set(self) -> None:
        """SqliteFramework.supported_parallelization_modes() must return a set."""
        result = SqliteFramework.supported_parallelization_modes()
        assert isinstance(result, set)


class TestDuckDBFrameworkSupportedParallelizationModes:
    """Tests for DuckDBFramework.supported_parallelization_modes()."""

    def test_duckdb_returns_sync_only(self) -> None:
        """DuckDBFramework must support SYNC only (connections are not thread-safe)."""
        result = DuckDBFramework.supported_parallelization_modes()
        assert result == {ParallelizationMode.SYNC}

    def test_duckdb_does_not_support_multiprocessing(self) -> None:
        """DuckDBFramework must not include MULTIPROCESSING in supported modes."""
        result = DuckDBFramework.supported_parallelization_modes()
        assert ParallelizationMode.MULTIPROCESSING not in result

    def test_duckdb_supports_sync(self) -> None:
        """DuckDBFramework must include SYNC in supported modes."""
        result = DuckDBFramework.supported_parallelization_modes()
        assert ParallelizationMode.SYNC in result

    def test_duckdb_does_not_support_threading(self) -> None:
        """DuckDBFramework must not include THREADING (connections are not thread-safe)."""
        result = DuckDBFramework.supported_parallelization_modes()
        assert ParallelizationMode.THREADING not in result

    def test_duckdb_returns_a_set(self) -> None:
        """DuckDBFramework.supported_parallelization_modes() must return a set."""
        result = DuckDBFramework.supported_parallelization_modes()
        assert isinstance(result, set)


class TestSparkFrameworkSupportedParallelizationModes:
    """Tests for SparkFramework.supported_parallelization_modes()."""

    def test_spark_returns_sync_and_threading(self) -> None:
        """SparkFramework must support SYNC and THREADING only (no MULTIPROCESSING)."""
        result = SparkFramework.supported_parallelization_modes()
        assert result == {ParallelizationMode.SYNC, ParallelizationMode.THREADING}

    def test_spark_does_not_support_multiprocessing(self) -> None:
        """SparkFramework must not include MULTIPROCESSING in supported modes."""
        result = SparkFramework.supported_parallelization_modes()
        assert ParallelizationMode.MULTIPROCESSING not in result


class TestIcebergFrameworkSupportedParallelizationModes:
    """Tests for IcebergFramework.supported_parallelization_modes()."""

    def test_iceberg_returns_sync_and_threading(self) -> None:
        """IcebergFramework must support SYNC and THREADING only (no MULTIPROCESSING)."""
        result = IcebergFramework.supported_parallelization_modes()
        assert result == {ParallelizationMode.SYNC, ParallelizationMode.THREADING}

    def test_iceberg_does_not_support_multiprocessing(self) -> None:
        """IcebergFramework must not include MULTIPROCESSING in supported modes."""
        result = IcebergFramework.supported_parallelization_modes()
        assert ParallelizationMode.MULTIPROCESSING not in result


class TestSetupComputeFrameworkParallelizationModeFiltering:
    """Tests for SetupComputeFramework filtering by parallelization_modes."""

    @pytest.fixture(autouse=True)
    def _frameworks_available(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the mode filter, not library availability, decide the outcome."""
        for framework in (SparkFramework, IcebergFramework, DuckDBFramework):
            monkeypatch.setattr(framework, "is_available", staticmethod(lambda: True))

    def test_multiprocessing_mode_excludes_sqlite_framework(self) -> None:
        """Passing parallelization_modes={MULTIPROCESSING} with user_compute_frameworks=[SqliteFramework]
        must raise ValueError because SqliteFramework only supports SYNC.

        After filtering, no compatible framework remains, which must trigger a ValueError.
        """
        features = Features([Feature("test_feature")])
        with pytest.raises(ValueError):
            SetupComputeFramework(
                user_compute_frameworks=[SqliteFramework],
                features=features,
                parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            )

    def test_sync_mode_includes_sqlite_framework(self) -> None:
        """Passing parallelization_modes={SYNC} with user_compute_frameworks=[SqliteFramework]
        must succeed because SqliteFramework supports SYNC.
        """
        features = Features([Feature("test_feature")])
        setup = SetupComputeFramework(
            user_compute_frameworks=[SqliteFramework],
            features=features,
            parallelization_modes={ParallelizationMode.SYNC},
        )
        assert SqliteFramework in setup.compute_frameworks

    def test_multiprocessing_mode_excludes_duckdb_framework(self) -> None:
        """Passing parallelization_modes={MULTIPROCESSING} with user_compute_frameworks=[DuckDBFramework]
        must raise ValueError because DuckDBFramework only supports SYNC.
        """
        features = Features([Feature("test_feature")])
        with pytest.raises(ValueError):
            SetupComputeFramework(
                user_compute_frameworks=[DuckDBFramework],
                features=features,
                parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            )

    def test_none_parallelization_modes_does_not_filter(self) -> None:
        """When parallelization_modes=None (default), no filtering by mode should occur.
        SqliteFramework must still be included.
        """
        features = Features([Feature("test_feature")])
        setup = SetupComputeFramework(
            user_compute_frameworks=[SqliteFramework],
            features=features,
        )
        assert SqliteFramework in setup.compute_frameworks

    def test_multiprocessing_mode_excludes_spark_framework(self) -> None:
        """SparkFramework only supports SYNC and THREADING, so MULTIPROCESSING must raise ValueError."""
        features = Features([Feature("test_feature")])
        with pytest.raises(ValueError, match="parallelization modes"):
            SetupComputeFramework(
                user_compute_frameworks=[SparkFramework],
                features=features,
                parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            )

    def test_multiprocessing_mode_excludes_iceberg_framework(self) -> None:
        """IcebergFramework only supports SYNC and THREADING, so MULTIPROCESSING must raise ValueError."""
        features = Features([Feature("test_feature")])
        with pytest.raises(ValueError, match="parallelization modes"):
            SetupComputeFramework(
                user_compute_frameworks=[IcebergFramework],
                features=features,
                parallelization_modes={ParallelizationMode.MULTIPROCESSING},
            )

    def test_sync_mode_includes_iceberg_framework(self) -> None:
        """IcebergFramework supports SYNC, so SetupComputeFramework must accept it."""
        features = Features([Feature("test_feature")])
        setup = SetupComputeFramework(
            user_compute_frameworks=[IcebergFramework],
            features=features,
            parallelization_modes={ParallelizationMode.SYNC},
        )
        assert IcebergFramework in setup.compute_frameworks


class _StepWithoutParallelizationMode(Step):
    """Implements every abstract method except get_parallelization_mode."""

    def execute(
        self,
        cfw_register: CfwManager,
        cfw: ComputeFramework,
        from_cfw: ComputeFramework | UUID | None = None,
        data: Any | None = None,
    ) -> Any | None:
        return None

    def get_uuids(self) -> set[UUID]:
        return set()


class TestStepRequiresGetParallelizationMode:
    """Every Step subclass must declare its own parallelization modes."""

    def test_step_without_get_parallelization_mode_cannot_be_instantiated(self) -> None:
        step_class: Any = _StepWithoutParallelizationMode
        with pytest.raises(TypeError, match="get_parallelization_mode"):
            step_class()


class TestTransformFrameworkStepGetParallelizationMode:
    """Tests for TransformFrameworkStep.get_parallelization_mode() delegation."""

    def test_get_parallelization_mode_delegates_to_duckdb_framework(self) -> None:
        """TransformFrameworkStep.get_parallelization_mode() with to_framework=DuckDBFramework must return {SYNC}."""
        step = TransformFrameworkStep(
            from_framework=SqliteFramework,
            to_framework=DuckDBFramework,
            required_uuids=set(),
            from_feature_group=MagicMock(),
            to_feature_group=MagicMock(),
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_delegates_to_sqlite_framework(self) -> None:
        """TransformFrameworkStep.get_parallelization_mode() with to_framework=SqliteFramework must return {SYNC}."""
        step = TransformFrameworkStep(
            from_framework=DuckDBFramework,
            to_framework=SqliteFramework,
            required_uuids=set(),
            from_feature_group=MagicMock(),
            to_feature_group=MagicMock(),
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_ignores_from_framework_when_it_supports_more(self) -> None:
        """to_framework=DuckDBFramework (SYNC only) must win even though from_framework=PyArrowTable supports all
        three modes; this pins delegation to to_framework, not from_framework."""
        step = TransformFrameworkStep(
            from_framework=PyArrowTable,
            to_framework=DuckDBFramework,
            required_uuids=set(),
            from_feature_group=MagicMock(),
            to_feature_group=MagicMock(),
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_ignores_from_framework_when_it_supports_less(self) -> None:
        """to_framework=PyArrowTable (all three modes) must win even though from_framework=DuckDBFramework is
        SYNC only; rules out both a from_framework read and an intersection of the two."""
        step = TransformFrameworkStep(
            from_framework=DuckDBFramework,
            to_framework=PyArrowTable,
            required_uuids=set(),
            from_feature_group=MagicMock(),
            to_feature_group=MagicMock(),
        )

        result = step.get_parallelization_mode()
        assert result == {
            ParallelizationMode.SYNC,
            ParallelizationMode.THREADING,
            ParallelizationMode.MULTIPROCESSING,
        }


class TestJoinStepGetParallelizationMode:
    """Tests for JoinStep.get_parallelization_mode() delegation."""

    def test_get_parallelization_mode_delegates_to_duckdb_framework(self) -> None:
        """JoinStep.get_parallelization_mode() with destination_framework=DuckDBFramework must return {SYNC}."""
        step = JoinStep(
            link=MagicMock(),
            destination_framework=DuckDBFramework,
            source_framework=SqliteFramework,
            required_uuids=set(),
            destination_framework_uuids=set(),
            source_framework_uuids=set(),
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_delegates_to_sqlite_framework(self) -> None:
        """JoinStep.get_parallelization_mode() with destination_framework=SqliteFramework must return {SYNC}."""
        step = JoinStep(
            link=MagicMock(),
            destination_framework=SqliteFramework,
            source_framework=DuckDBFramework,
            required_uuids=set(),
            destination_framework_uuids=set(),
            source_framework_uuids=set(),
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_ignores_source_framework_when_it_supports_more(self) -> None:
        """destination_framework=DuckDBFramework (SYNC only) must win even though source_framework=PyArrowTable
        supports all three modes; this pins delegation to destination_framework, not source_framework."""
        step = JoinStep(
            link=MagicMock(),
            destination_framework=DuckDBFramework,
            source_framework=PyArrowTable,
            required_uuids=set(),
            destination_framework_uuids=set(),
            source_framework_uuids=set(),
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_ignores_source_framework_when_it_supports_less(self) -> None:
        """destination_framework=PyArrowTable (all three modes) must win even though source_framework=DuckDBFramework
        is SYNC only; rules out both a source_framework read and an intersection of the two."""
        step = JoinStep(
            link=MagicMock(),
            destination_framework=PyArrowTable,
            source_framework=DuckDBFramework,
            required_uuids=set(),
            destination_framework_uuids=set(),
            source_framework_uuids=set(),
        )

        result = step.get_parallelization_mode()
        assert result == {
            ParallelizationMode.SYNC,
            ParallelizationMode.THREADING,
            ParallelizationMode.MULTIPROCESSING,
        }


class TestFeatureGroupStepGetParallelizationMode:
    """Tests for FeatureGroupStep.get_parallelization_mode() delegation."""

    def _make_minimal_feature_set(self) -> FeatureSet:
        feature = Feature("test_feature")
        feature_set = FeatureSet()
        feature_set.add(feature)
        return feature_set

    def test_get_parallelization_mode_delegates_to_sqlite_framework(self) -> None:
        """FeatureGroupStep.get_parallelization_mode() with SqliteFramework must return {SYNC}."""
        mock_feature_group = MagicMock()
        feature_set = self._make_minimal_feature_set()

        step = FeatureGroupStep(
            feature_group=mock_feature_group,
            features=feature_set,
            required_uuids=set(),
            compute_framework=SqliteFramework,
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

    def test_get_parallelization_mode_delegates_to_duckdb_framework(self) -> None:
        """FeatureGroupStep.get_parallelization_mode() with DuckDBFramework must return {SYNC}."""
        mock_feature_group = MagicMock()
        feature_set = self._make_minimal_feature_set()

        step = FeatureGroupStep(
            feature_group=mock_feature_group,
            features=feature_set,
            required_uuids=set(),
            compute_framework=DuckDBFramework,
        )

        result = step.get_parallelization_mode()
        assert result == {ParallelizationMode.SYNC}

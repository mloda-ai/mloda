"""Unit tests for the return type of mlodaAPI.stream_run."""

import collections.abc

from mloda.user import Feature, Features, ParallelizationMode, ResultStream, mlodaAPI
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

# stream_run plans eagerly, so ``EngineRunnerTest1`` must be a loaded FeatureGroup subclass at call
# time. Import its defining module here rather than relying on another test package's conftest.
import tests.test_core.test_integration.test_core.test_runner_one_compute_framework  # noqa: F401


class TestStreamRunReturnsGenerator:
    """Tests that stream_run returns a generator, not a list."""

    def test_stream_run_returns_generator_type(self) -> None:
        """Calling stream_run on an mlodaAPI instance must return a Generator."""
        session = mlodaAPI(
            Features([Feature(name="EngineRunnerTest1", initial_requested_data=True)]),
            compute_frameworks=[PyArrowTable],
        )
        result = session.stream_run(parallelization_modes={ParallelizationMode.SYNC})

        assert isinstance(result, collections.abc.Generator), f"stream_run must return a generator, got {type(result)}"
        assert isinstance(result, ResultStream), f"stream_run must return a ResultStream, got {type(result)}"

    def test_stream_run_is_not_a_list(self) -> None:
        """stream_run must NOT return a list (distinguishing it from run)."""
        session = mlodaAPI(
            Features([Feature(name="EngineRunnerTest1", initial_requested_data=True)]),
            compute_frameworks=[PyArrowTable],
        )
        result = session.stream_run(parallelization_modes={ParallelizationMode.SYNC})

        assert not isinstance(result, list), "stream_run must return a generator, not a list"

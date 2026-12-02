"""Tests for improved error messages in ParallelRunnerFlightServer."""

import multiprocessing
import queue
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast
from unittest.mock import Mock

import pytest

from mloda.core.runtime import mp_context
from mloda.core.runtime.flight.runner_flight_server import ParallelRunnerFlightServer


class DeadProcess:
    """Child that exits at once without publishing a location."""

    def __init__(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> None:
        self.target = target
        self.args = args
        self.exitcode: int | None = None
        self.join_called = False
        self.terminate_called = False

    def start(self) -> None:
        self.exitcode = 1

    def is_alive(self) -> bool:
        return False

    def join(self, timeout: float | None = None) -> None:
        self.join_called = True

    def terminate(self) -> None:
        self.terminate_called = True


class IdleProcess(DeadProcess):
    """Child that stays alive and never publishes a location."""

    def is_alive(self) -> bool:
        return True


class LatePublishingProcess(IdleProcess):
    """Alive child that publishes its location on its 5th liveness check."""

    location = "grpc://127.0.0.1:39126"

    def __init__(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> None:
        super().__init__(target, args, **kwargs)
        self.location_queue = args[-1]
        self.checks = 0

    def is_alive(self) -> bool:
        self.checks += 1
        if self.checks == 5:
            self.location_queue.put(self.location)
        return True


class TestFlightServerProcessLocation:
    def test_raised_timeout_lets_a_late_child_start(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.LOCATION_PUBLISH_TIMEOUT_SECONDS", 0.2)
        monkeypatch.setenv("MLODA_FLIGHT_START_TIMEOUT_SECONDS", "5")
        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )

        class FakeCtx:
            Process = LatePublishingProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.mp_start_context", lambda: FakeCtx())

        server = ParallelRunnerFlightServer()
        server.start_flight_server_process()

        assert server.location == LatePublishingProcess.location

    def test_never_publishing_child_raises_timeout_error_after_configured_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MLODA_FLIGHT_START_TIMEOUT_SECONDS", "0.2")
        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )

        class FakeCtx:
            Process = IdleProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.mp_start_context", lambda: FakeCtx())

        server = ParallelRunnerFlightServer()
        with pytest.raises(TimeoutError, match="did not publish its Flight location") as exc_info:
            server.start_flight_server_process()

        message = str(exc_info.value)
        for expected in ("0.2", "MLODA_FLIGHT_START_TIMEOUT_SECONDS", "__main__", "exitcode", "is_alive"):
            assert expected in message
        assert "Internal error" not in message
        assert server.flight_server_process is None
        assert server.location is None

    def test_start_flight_server_process_publishes_child_bound_location(self, monkeypatch: pytest.MonkeyPatch) -> None:
        published_location = "grpc://127.0.0.1:39123"

        class BoundFlightServer:
            def __init__(self, location: str) -> None:
                assert location == "grpc://127.0.0.1:0"
                self.location = published_location

            def serve(self) -> None:
                return None

        class InlineProcess:
            def __init__(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> None:
                self.target = target
                self.args = args
                self.started = False

            def start(self) -> None:
                self.started = True
                self.target(*self.args)

        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )
        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.FlightServer", BoundFlightServer)

        class FakeCtx:
            Process = InlineProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.mp_start_context",
            lambda: FakeCtx(),
        )

        server = ParallelRunnerFlightServer()
        server.start_flight_server_process()

        assert server.location == published_location

    def test_start_flight_server_process_reaps_child_when_location_not_published(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )

        class FakeCtx:
            Process = DeadProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.mp_start_context",
            lambda: FakeCtx(),
        )

        server = ParallelRunnerFlightServer()

        with pytest.raises(RuntimeError, match="did not publish its Flight location") as exc_info:
            server.start_flight_server_process()

        assert "exitcode" in str(exc_info.value)
        assert "1" in str(exc_info.value)
        assert server.flight_server_process is None
        assert server.location is None

    def test_interrupt_during_location_wait_propagates_and_resets_the_server(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class FakeCtx:
            Process = IdleProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )
        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.mp_start_context", lambda: FakeCtx())

        def interrupted(location_queue: Any, timeout: float) -> Any:
            raise KeyboardInterrupt

        server = ParallelRunnerFlightServer()
        monkeypatch.setattr(server, "wait_for_flight_server_location", interrupted)

        with pytest.raises(KeyboardInterrupt):
            server.start_flight_server_process()

        assert server.flight_server_process is None
        assert server.location is None

    def test_concurrent_starts_all_raise_the_publish_error_and_leave_server_reset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )

        attempts: list[DeadProcess] = []

        class RecordedDeadProcess(DeadProcess):
            def __init__(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> None:
                super().__init__(target, args, **kwargs)
                attempts.append(self)

        class FakeCtx:
            Process = RecordedDeadProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.mp_start_context", lambda: FakeCtx())

        server = ParallelRunnerFlightServer()
        threads = 4
        barrier = threading.Barrier(threads, timeout=5)

        def start() -> None:
            barrier.wait()
            server.start_flight_server_process()

        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = [pool.submit(start) for _ in range(threads)]
            errors = [f.exception(timeout=30) for f in futures]

        for error in errors:
            assert isinstance(error, RuntimeError), repr(error)
            assert "did not publish its Flight location" in str(error)
        assert server.flight_server_process is None
        assert server.location is None
        assert len(attempts) == threads


class TestLocationPublishTimeoutSetting:
    ENV = "MLODA_FLIGHT_START_TIMEOUT_SECONDS"

    @pytest.mark.parametrize(("raw", "expected"), [(None, 9.9), ("  ", 9.9), (" 30 ", 30.0)])
    def test_valid_values(self, monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: float) -> None:
        from mloda.core.runtime.flight.runner_flight_server import location_publish_timeout_seconds

        if raw is None:
            monkeypatch.delenv(self.ENV, raising=False)
        else:
            monkeypatch.setenv(self.ENV, raw)

        assert location_publish_timeout_seconds() == expected

    @pytest.mark.parametrize("raw", ["abc", "0", "-1", "nan", "inf", "-inf"])
    def test_invalid_values_raise_naming_the_variable(self, monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
        from mloda.core.runtime.flight.runner_flight_server import location_publish_timeout_seconds

        monkeypatch.setenv(self.ENV, raw)

        with pytest.raises(ValueError, match=self.ENV):
            location_publish_timeout_seconds()

    def test_invalid_value_raises_before_any_child_is_built(self, monkeypatch: pytest.MonkeyPatch) -> None:
        built: list[Any] = []

        class RecordingProcess(DeadProcess):
            def __init__(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> None:
                super().__init__(target, args, **kwargs)
                built.append(self)

        class FakeCtx:
            Process = RecordingProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setenv(self.ENV, "abc")
        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )
        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.mp_start_context", lambda: FakeCtx())

        with pytest.raises(ValueError, match=self.ENV):
            ParallelRunnerFlightServer().start_flight_server_process()

        assert built == []


class TestFlightServerProcessDaemon:
    """The flight server child process must be daemon=True: a caller that never calls
    end_flight_server_process() on the success path would otherwise hang at clean
    interpreter exit, mirroring the sibling fix in WorkerManager.create_worker_process."""

    def test_start_flight_server_process_creates_process_with_daemon_true(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        published_location = "grpc://127.0.0.1:39124"

        class BoundFlightServer:
            def __init__(self, location: str) -> None:
                self.location = published_location

            def serve(self) -> None:
                return None

        class RecordingProcess:
            def __init__(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> None:
                self.target = target
                self.args = args
                self.daemon = kwargs.get("daemon")

            def start(self) -> None:
                self.target(*self.args)

        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.create_location", lambda: "grpc://127.0.0.1:0"
        )
        monkeypatch.setattr("mloda.core.runtime.flight.runner_flight_server.FlightServer", BoundFlightServer)

        class FakeCtx:
            Process = RecordingProcess
            Queue: Any = staticmethod(queue.Queue)

        monkeypatch.setattr(
            "mloda.core.runtime.flight.runner_flight_server.mp_start_context",
            lambda: FakeCtx(),
        )

        server = ParallelRunnerFlightServer()
        server.start_flight_server_process()

        assert server.flight_server_process.daemon is True

    def test_inherited_process_is_neither_terminated_nor_joined(self, monkeypatch: pytest.MonkeyPatch) -> None:
        process = Mock(spec=multiprocessing.Process)
        process.is_alive.return_value = True
        monkeypatch.setitem(mp_context._daemon_processes, cast(Any, process), os.getpid() + 1)
        server = ParallelRunnerFlightServer()
        server.flight_server_process = process
        server.location = "grpc://127.0.0.1:1"

        server.end_flight_server_process()

        process.is_alive.assert_not_called()
        process.terminate.assert_not_called()
        process.join.assert_not_called()
        assert server.flight_server_process is None
        assert server.location is None


class TestFlightServerLocationNoneError:
    """Tests that get_location() with None location produces an actionable error."""

    def test_error_mentions_internal_error(self) -> None:
        server = ParallelRunnerFlightServer()
        with pytest.raises(ValueError, match="Internal error"):
            server.get_location()

    def test_error_mentions_start_method(self) -> None:
        server = ParallelRunnerFlightServer()
        with pytest.raises(ValueError, match="start_flight_server_process"):
            server.get_location()

    def test_error_contains_report_url(self) -> None:
        server = ParallelRunnerFlightServer()
        with pytest.raises(ValueError, match="mloda-ai/mloda/issues"):
            server.get_location()

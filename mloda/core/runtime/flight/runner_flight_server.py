from __future__ import annotations

import math
import multiprocessing
import os
import queue
import re
import threading
import time

from typing import Any

import logging

from mloda.core.abstract_plugins.components.error_utils import internal_invariant_error
from mloda.core.core.cfw_manager import leave_parent_working_directory
from mloda.core.runtime.flight.flight_server import FlightServer, create_location, _require_pyarrow_flight
from mloda.core.runtime.mp_context import mp_start_context, start_daemon_process, started_by_this_process
from mloda.core.runtime.parent_death_watchdog import start_parent_death_watchdog

logger = logging.getLogger(__name__)

LOCATION_PUBLISH_TIMEOUT_SECONDS = 9.9
LOCATION_PUBLISH_POLL_SECONDS = 0.1
LOCATION_PUBLISH_TIMEOUT_ENV = "MLODA_FLIGHT_START_TIMEOUT_SECONDS"
_NUMBER_PATTERN = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def location_publish_timeout_seconds() -> float:
    """Seconds to wait for the Flight server child, from the environment or the default."""
    raw = os.environ.get(LOCATION_PUBLISH_TIMEOUT_ENV, "").strip()
    if not raw:
        return LOCATION_PUBLISH_TIMEOUT_SECONDS
    value = float(raw) if _NUMBER_PATTERN.fullmatch(raw) else math.nan
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{LOCATION_PUBLISH_TIMEOUT_ENV} must be a positive finite number of seconds, got {raw!r}.")
    return value


class ParallelRunnerFlightServer:
    def __init__(self) -> None:
        self.flight_server_process: Any = None
        self.location: Any = None
        self.queue: Any
        self._start_lock = threading.Lock()

    @staticmethod
    def start_flight_server(location: Any, location_queue: Any) -> None:
        # Static: spawn pickles the target, and a bound method would pickle the lock.
        start_parent_death_watchdog()
        leave_parent_working_directory()
        flight_server = FlightServer(location=location)
        location_queue.put(flight_server.location)
        flight_server.serve()

    def start_flight_server_process(self) -> None:
        _require_pyarrow_flight()
        if self.location is not None:  # location is set last, so this skips the lock once started
            return
        with self._start_lock:
            if not self.flight_server_process:
                timeout = location_publish_timeout_seconds()
                location = create_location()
                ctx = mp_start_context()
                location_queue: multiprocessing.Queue[Any] = ctx.Queue()
                self.flight_server_process = start_daemon_process(
                    ctx, self.start_flight_server, (location, location_queue)
                )
                self.flight_server_process.start()
                try:
                    self.location = self.wait_for_flight_server_location(location_queue, timeout)
                except BaseException:
                    self.end_flight_server_process()
                    raise

    def wait_for_flight_server_location(self, location_queue: multiprocessing.Queue[Any], timeout: float) -> Any:
        deadline = time.monotonic() + timeout
        while True:
            try:
                return location_queue.get(timeout=LOCATION_PUBLISH_POLL_SECONDS)
            except queue.Empty as exc:
                if self.flight_server_process is not None and not self.flight_server_process.is_alive():
                    self.flight_server_process.join(timeout=1)
                    try:
                        return location_queue.get_nowait()
                    except queue.Empty:
                        raise RuntimeError(self.flight_server_start_error_message()) from exc

                if time.monotonic() >= deadline:
                    raise TimeoutError(self.flight_server_timeout_message(timeout)) from exc

    def flight_server_start_error_message(self) -> str:
        exitcode = None if self.flight_server_process is None else self.flight_server_process.exitcode
        is_alive = False if self.flight_server_process is None else self.flight_server_process.is_alive()
        return internal_invariant_error(
            "ParallelRunnerFlightServer child process did not publish its Flight location.",
            actual_values=f"exitcode={exitcode}, is_alive={is_alive}",
            hint="Check the child process logs for FlightServer startup failures before retrying.",
        )

    def flight_server_timeout_message(self, timeout: float) -> str:
        exitcode = None if self.flight_server_process is None else self.flight_server_process.exitcode
        is_alive = False if self.flight_server_process is None else self.flight_server_process.is_alive()
        return (
            f"The Flight server child process did not publish its Flight location within {timeout:g} seconds "
            f"(exitcode={exitcode}, is_alive={is_alive}). Under the spawn start method the child re-imports "
            f"__main__, so slow module-level imports or work there delay it: guard that work with "
            f'`if __name__ == "__main__":` or raise {LOCATION_PUBLISH_TIMEOUT_ENV}.'
        )

    def end_flight_server_process(self) -> None:
        if self.flight_server_process:
            if started_by_this_process(self.flight_server_process):
                if self.flight_server_process.is_alive():
                    self.flight_server_process.terminate()
                self.flight_server_process.join()
            self.flight_server_process = None
            self.location = None

    def get_location(self) -> Any:
        if self.location is None:
            raise ValueError(
                internal_invariant_error(
                    "FlightServer location is None in ParallelRunnerFlightServer.get_location().",
                    hint="Ensure start_flight_server_process() was called before get_location().",
                )
            )
        return self.location

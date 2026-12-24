"""HTTP smoke test: the real ``mloda-mcp --transport http`` process serves the plan tools at ``/mcp``.

Runs uvicorn in a subprocess, so it is marked ``mcp`` like the stdio smoke tests.
"""

import re
import subprocess  # nosec B404
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp import Client  # noqa: E402
from mcp.client.stdio import get_default_environment  # noqa: E402

from tests.test_interfaces.mcp.test_stdio import PLAN_TOOLS, _parameters  # noqa: E402

pytestmark = [pytest.mark.mcp, pytest.mark.timeout(60), pytest.mark.anyio]

# Together below the test timeout: on Windows that one ends the test process without running any cleanup.
STARTUP_SECONDS = 40.0
CLIENT_SECONDS = 10.0
STOP_SECONDS = 5.0


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _wait_for_url(process: subprocess.Popen[bytes], log: Path) -> str:
    """The base URL uvicorn logs once it accepts connections."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        exit_code = process.poll()
        output = log.read_text(encoding="utf-8", errors="replace")
        started = re.search(r"Uvicorn running on (http://127\.0\.0\.1:\d+) ", output)
        if exit_code is not None:
            pytest.fail(f"the server exited with code {exit_code}:\n{output}")
        if started:
            return started.group(1)
        time.sleep(0.05)
    pytest.fail(f"the server did not start within {STARTUP_SECONDS} seconds:\n{output}")


@contextmanager
def _http_server(tmp_path: Path) -> Iterator[str]:
    """Serve over http and yield the base URL. Port 0 lets the OS pick a free port, so parallel runs cannot clash."""
    parameters = _parameters(tmp_path)
    log = tmp_path / "server.log"
    with log.open("wb") as output:
        # Safe: fixed argv, no shell, no user input.
        process = subprocess.Popen(  # nosec B603
            [parameters.command, *parameters.args, "--transport", "http", "--port", "0"],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**get_default_environment(), **(parameters.env or {})},
            cwd=parameters.cwd,
        )
    try:
        yield _wait_for_url(process, log)
    finally:
        process.terminate()
        try:
            process.wait(timeout=STOP_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


async def test_http_server_lists_plan_tools(tmp_path: Path) -> None:
    with _http_server(tmp_path) as url, anyio.fail_after(CLIENT_SECONDS):
        async with Client(f"{url}/mcp") as client:
            tools = await client.list_tools()

    assert {tool.name for tool in tools.tools} == PLAN_TOOLS

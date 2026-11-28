"""SqliteRelation.from_arrow rejects sub-microsecond timestamps with ValueError even when pandas is absent."""

from __future__ import annotations

import pytest

from tests.test_core.test_optional_pyarrow._pyarrow_blocker import run_blocked

_BODY: str = """
import sqlite3

import pyarrow as pa

from mloda_plugins.compute_framework.base_implementations.sqlite.sqlite_relation import SqliteRelation

conn = sqlite3.connect(":memory:")
table = pa.table({"ts": pa.array([0, 1], pa.int64()).cast(pa.timestamp("ns"))})

try:
    SqliteRelation.from_arrow(conn, table)
    print("NO_RAISE")
except ValueError as e:
    print("VALUEERROR:" + str(e))
except Exception as e:
    print("WRONG:" + type(e).__name__)
"""


@pytest.mark.timeout(30)
def test_sqlite_from_arrow_sub_microsecond_raises_value_error_without_pandas() -> None:
    pytest.importorskip("pyarrow")
    result = run_blocked(_BODY, module="pandas")

    assert result.returncode == 0, f"Body crashed.\nstdout: {result.stdout}\nstderr:\n{result.stderr}"
    assert "VALUEERROR:" in result.stdout, f"stdout: {result.stdout!r}\nstderr: {result.stderr}"
    assert "'ts'" in result.stdout

"""Run a test with PYARROW_IGNORE_TIMEZONE unset and set."""

from __future__ import annotations

import pytest

__all__ = ["IGNORE_TIMEZONE_VALUES", "set_ignore_timezone"]

IGNORE_TIMEZONE_VALUES = pytest.mark.parametrize(
    "ignore_timezone", [None, "1"], ids=["unset", "pyarrow_ignore_timezone"]
)


def set_ignore_timezone(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("PYARROW_IGNORE_TIMEZONE", raising=False)
    else:
        monkeypatch.setenv("PYARROW_IGNORE_TIMEZONE", value)

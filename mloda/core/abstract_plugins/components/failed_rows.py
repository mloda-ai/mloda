"""Rows a feature group could not give a value, reported from calculate_feature and collected per step.

Outside a collector (a direct call outside a run) a report is validated, then dropped. In every run, streams
included, entries reach HookContext.failed_rows; run()/run_all() also return them in RunResult.failed_rows and
streams expose them on stream.failed_rows once the stream is exhausted or closed.
"""

from __future__ import annotations

import contextvars
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral
from uuid import UUID

_REASON = re.compile(r"[A-Za-z0-9_.-]{1,64}")


@dataclass(frozen=True)
class FailedRows:
    """Rows of one output column that got no value; rows are positions in the feature group's own output."""

    feature_group: str
    column: str
    rows: tuple[int, ...]
    reason: str
    step_uuid: UUID | None = field(default=None, compare=False)
    twin_key: str | None = field(default=None, compare=False)


class FailedRowsCollector:
    """One step's collector: the feature group name and the entries reported while it is open."""

    def __init__(self, feature_group: str, *, step_uuid: UUID | None = None, twin_key: str | None = None) -> None:
        self.feature_group = feature_group
        self.step_uuid = step_uuid
        self.twin_key = twin_key
        self.entries: list[FailedRows] = []
        self._tokens: list[contextvars.Token[FailedRowsCollector | None]] = []

    # Class-based, not @contextmanager: that assigns __traceback__ on the exception and fails for a frozen one.
    def __enter__(self) -> FailedRowsCollector:
        self._tokens.append(_COLLECTOR.set(self))
        return self

    def __exit__(self, *exc_info: object) -> None:
        _COLLECTOR.reset(self._tokens.pop())


_COLLECTOR: contextvars.ContextVar[FailedRowsCollector | None] = contextvars.ContextVar(
    "mloda_failed_rows_collector", default=None
)


def current_failed_rows_collector() -> FailedRowsCollector | None:
    """The collector open in the current context, else None."""
    return _COLLECTOR.get()


def report_failed_rows(column: str, rows: Iterable[int], reason: str) -> None:
    """Report rows of column that got no value. reason is a short code, never row data."""
    if not isinstance(column, str):
        raise TypeError("column must be a str")
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise TypeError("rows must be an iterable of ints")
    normalized: list[int] = []
    for row in rows:
        if isinstance(row, bool) or not isinstance(row, Integral):
            raise TypeError("rows must contain only ints")
        if row < 0:
            raise ValueError("rows must be non-negative")
        normalized.append(int(row))
    if not isinstance(reason, str) or not _REASON.fullmatch(reason):
        raise ValueError("reason must be a short code of 1 to 64 characters from [A-Za-z0-9_.-]")
    collector = _COLLECTOR.get()
    if collector is None or not normalized:
        return
    collector.entries.append(
        FailedRows(collector.feature_group, column, tuple(normalized), reason, collector.step_uuid, collector.twin_key)
    )


def collect_failed_rows(feature_group: str) -> FailedRowsCollector:
    """A collector to open with `with` around one feature group's calculate step."""
    return FailedRowsCollector(feature_group)

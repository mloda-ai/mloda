"""Test helper forcing step Y to finish before the parent reads step X's result.

X is released once Y has reported, or once Y stayed undispatched for a full planner pass
(with until_stuck: once the last pass made no progress and only X is in flight).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import pytest

from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.runtime.run import ExecutionOrchestrator

StepMatcher = Callable[[Any], bool]


def by_feature_name(name: str) -> StepMatcher:
    """Match the step computing the feature requested as `name`."""
    return lambda step: name in step.features.get_all_names()


@dataclass
class ForcedOrder:
    """What the helper saw: tests assert on it to prove it took effect."""

    held_x_passes: int = 0
    y_dispatched: bool = False
    released_without_y: bool = False
    _y_uuids: set[UUID] = field(default_factory=set)
    _pass: int = 0
    _x_reported_pass: int | None = None
    _x_uuids: set[UUID] = field(default_factory=set)
    _stuck: bool = False


@contextmanager
def force_step_order(
    monkeypatch: pytest.MonkeyPatch, is_x: StepMatcher, is_y: StepMatcher, until_stuck: bool = False
) -> Iterator[ForcedOrder]:
    """Hold X's result until Y has reported."""
    state = ForcedOrder()
    original_process = ExecutionOrchestrator._process_step_result
    original_execute = ExecutionOrchestrator._execute_step
    original_pass = ExecutionOrchestrator._run_planner_pass

    def _run_planner_pass(self: ExecutionOrchestrator, finished: Any, running: Any) -> bool:
        state._pass += 1
        progressed = original_pass(self, finished, running)
        state._stuck = not progressed and set(running) <= state._x_uuids
        return progressed

    def _execute_step(self: ExecutionOrchestrator, step: Any) -> None:
        if isinstance(step, FeatureGroupStep) and is_y(step):
            state.y_dispatched = True
            state._y_uuids.add(step.uuid)
        original_execute(self, step)

    def _process_step_result(self: ExecutionOrchestrator, step: Any) -> Any:
        if not (isinstance(step, FeatureGroupStep) and is_x(step)):
            return original_process(self, step)

        self.worker_manager.poll_result_queues()
        reported = self.worker_manager.result_uuids_collection
        if step.uuid not in reported:
            return False

        y_reported = bool(state._y_uuids) and state._y_uuids <= set(reported)
        if y_reported:
            return original_process(self, step)

        if state.y_dispatched:
            state.held_x_passes += 1
            return False

        state._x_uuids.update(step.get_uuids())
        if state._x_reported_pass is None:
            state._x_reported_pass = state._pass
            state.held_x_passes += 1
            return False
        if state._stuck if until_stuck else state._pass > state._x_reported_pass:
            state.released_without_y = True
            return original_process(self, step)
        state.held_x_passes += 1
        return False

    with monkeypatch.context() as patch:
        patch.setattr(ExecutionOrchestrator, "_run_planner_pass", _run_planner_pass)
        patch.setattr(ExecutionOrchestrator, "_execute_step", _execute_step)
        patch.setattr(ExecutionOrchestrator, "_process_step_result", _process_step_result)
        yield state

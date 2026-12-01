"""Parent-side helper forcing step Y to finish before the parent reads step X's result.

X's result is held while Y is in flight. It is released once Y has reported, or once Y stayed
undispatched for a full planner pass while X had already reported (X then occupies the frame).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import pytest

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
    y_reported_while_x_held: bool = False
    x_held_while_y_in_flight: bool = False
    released_without_y: bool = False
    _y_uuids: set[UUID] = field(default_factory=set)
    _pass: int = 0
    _x_reported_pass: int | None = None


@contextmanager
def force_step_order(monkeypatch: pytest.MonkeyPatch, is_x: StepMatcher, is_y: StepMatcher) -> Iterator[ForcedOrder]:
    """Hold X's result until Y has reported; see the module docstring for the release rule."""
    state = ForcedOrder()
    original_process = ExecutionOrchestrator._process_step_result
    original_execute = ExecutionOrchestrator._execute_step
    original_pass = ExecutionOrchestrator._run_planner_pass

    def _run_planner_pass(self: ExecutionOrchestrator, *args: Any, **kwargs: Any) -> bool:
        state._pass += 1
        return original_pass(self, *args, **kwargs)

    def _execute_step(self: ExecutionOrchestrator, step: Any) -> None:
        if is_y(step):
            state.y_dispatched = True
            state._y_uuids.add(step.uuid)
        original_execute(self, step)

    def _process_step_result(self: ExecutionOrchestrator, step: Any) -> Any:
        if not is_x(step):
            return original_process(self, step)

        self.worker_manager.poll_result_queues()
        reported = self.worker_manager.result_uuids_collection
        if step.uuid not in reported:
            return False

        y_reported = bool(state._y_uuids) and state._y_uuids <= set(reported)
        if y_reported:
            state.y_reported_while_x_held = state.held_x_passes > 0
            return original_process(self, step)

        if state.y_dispatched:
            state.x_held_while_y_in_flight = True
            state.held_x_passes += 1
            return False

        if state._x_reported_pass is None:
            state._x_reported_pass = state._pass
            state.held_x_passes += 1
            return False
        if state._pass > state._x_reported_pass:
            state.released_without_y = True
            return original_process(self, step)
        state.held_x_passes += 1
        return False

    with monkeypatch.context() as patch:
        patch.setattr(ExecutionOrchestrator, "_run_planner_pass", _run_planner_pass)
        patch.setattr(ExecutionOrchestrator, "_execute_step", _execute_step)
        patch.setattr(ExecutionOrchestrator, "_process_step_result", _process_step_result)
        yield state

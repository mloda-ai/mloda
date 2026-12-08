"""Extenders that capture the HookContext of wrapped hooks, shared by the hook context tests."""

from __future__ import annotations

from typing import Any

from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext


class MultiHookCapturingExtender(Extender):
    """Records the HookContext seen after CALCULATE and VALIDATE_OUTPUT hooks."""

    def __init__(self) -> None:
        self.priority = 100
        self.captured: dict[ExtenderHook, HookContext] = {}

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, ExtenderHook.VALIDATE_OUTPUT_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        context = HookContext.current()
        assert context is not None
        self.captured[context.hook] = context
        return result

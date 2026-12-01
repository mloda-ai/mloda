"""Tests for stable_text."""

from mloda.core.prepare.stable_text import stable_text
from mloda.user import Feature


def test_feature_in_option_renders_by_name() -> None:
    first = stable_text({"in": frozenset({Feature("a")})})
    second = stable_text({"in": frozenset({Feature("b")})})
    assert first != second
    assert "Feature(name='a'" in first
    assert "Feature(name='b'" in second

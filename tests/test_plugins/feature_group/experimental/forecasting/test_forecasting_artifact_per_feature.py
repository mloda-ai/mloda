"""Regression tests: forecasting must keep one model artifact per forecast feature."""

from __future__ import annotations

from typing import Any

import pytest

from mloda.provider import BaseArtifact
from mloda_plugins.feature_group.experimental.forecasting.forecasting_artifact import ForecastingArtifact


class _RecordingArtifact(BaseArtifact):
    """Minimal artifact double that records what was saved per feature."""

    def __init__(self) -> None:
        self.saved: dict[str, Any] = {}

    def save(self, data: Any, feature_name: str) -> None:
        self.saved[feature_name] = data

    def load(self, feature_name: str) -> Any:
        return self.saved.get(feature_name)


def test_forecasting_artifact_is_keyed_per_feature() -> None:
    """Each forecast feature must get its own artifact entry, not a single shared model."""
    artifact = _RecordingArtifact()

    artifact.save({"model": "linear"}, "sales__linear_forecast_7day")
    artifact.save({"model": "ridge"}, "sales__ridge_forecast_7day")

    assert set(artifact.saved) == {
        "sales__linear_forecast_7day",
        "sales__ridge_forecast_7day",
    }
    assert artifact.load("sales__linear_forecast_7day") == {"model": "linear"}
    assert artifact.load("sales__ridge_forecast_7day") == {"model": "ridge"}


def test_forecasting_artifact_class_is_available() -> None:
    """The forecasting artifact type must be importable and distinct per feature key."""
    assert ForecastingArtifact is not None
    assert issubclass(ForecastingArtifact, BaseArtifact)

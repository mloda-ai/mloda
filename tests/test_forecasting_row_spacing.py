"""Regression tests for the row spacing requirement of forecasting (issue #3680)."""

from __future__ import annotations

import pandas as pd
import pytest

from mloda_plugins.feature_group.experimental.forecasting.pandas import PandasForecasting


def _daily_frame(days: int = 20) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "reference_time": pd.date_range("2024-01-01", periods=days, freq="D"),
            "sales": [float(i) for i in range(days)],
        }
    )


def test_daily_rows_with_week_horizon_raise() -> None:
    df = _daily_frame()
    with pytest.raises(ValueError, match="one week apart"):
        PandasForecasting._perform_forecasting(df, "linear", 4, "week", "sales", "reference_time")


def test_missing_row_raises() -> None:
    df = _daily_frame().drop(index=5).reset_index(drop=True)
    with pytest.raises(ValueError, match="one day apart"):
        PandasForecasting._perform_forecasting(df, "linear", 3, "day", "sales", "reference_time")


def test_two_row_history_with_wrong_gap_raises() -> None:
    df = pd.DataFrame(
        {
            "reference_time": pd.to_datetime(["2024-01-01", "2024-01-03"]),
            "sales": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="one day apart"):
        PandasForecasting._perform_forecasting(df, "linear", 1, "day", "sales", "reference_time")


def test_first_gap_wrong_while_later_gaps_correct_raises() -> None:
    df = pd.DataFrame(
        {
            "reference_time": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04", "2024-01-05"]),
            "sales": [1.0, 2.0, 3.0, 4.0],
        }
    )
    with pytest.raises(ValueError, match="one day apart"):
        PandasForecasting._perform_forecasting(df, "linear", 1, "day", "sales", "reference_time")


def test_daily_rows_with_day_horizon_pass() -> None:
    df = _daily_frame()
    result, _ = PandasForecasting._perform_forecasting(df, "linear", 3, "day", "sales", "reference_time")
    assert len(result) == len(df) + 3


def test_monthly_rows_are_not_reported() -> None:
    df = pd.DataFrame(
        {
            "reference_time": pd.date_range("2024-01-31", periods=6, freq="ME"),
            "sales": [float(i) for i in range(6)],
        }
    )
    result, _ = PandasForecasting._perform_forecasting(df, "linear", 2, "month", "sales", "reference_time")
    assert len(result) == len(df) + 2


def test_daylight_saving_change_is_not_reported() -> None:
    times = pd.date_range("2024-03-29", periods=5, freq="D", tz="Europe/Berlin")
    df = pd.DataFrame({"reference_time": times, "sales": [float(i) for i in range(5)]})
    result, _ = PandasForecasting._perform_forecasting(df, "linear", 2, "day", "sales", "reference_time")
    assert len(result) == len(df) + 2

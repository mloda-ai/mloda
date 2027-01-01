"""
Pandas implementation for forecasting feature groups.
"""

from __future__ import annotations

from typing import Any, cast, overload

from datetime import date, datetime


from mloda.provider import (
    DEFAULT_TIME_RULE,
    ComputeFramework,
    FeatureSet,
    Implementation,
    TimeRule,
    TimeValueError,
)
from mloda.user.pandas import PandasDataFrame
from mloda_plugins.feature_group.experimental.forecasting.base import ForecastingFeatureGroup
from mloda_plugins.feature_group.experimental.pandas_time_column import datetime_series, to_datetime_series
from mloda_plugins.feature_group.experimental.time_reference_mixin import raise_null_reference_time

# Check if required packages are available
SKLEARN_AVAILABLE = True
try:
    from sklearn.linear_model import LinearRegression, Ridge, Lasso
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.svm import SVR
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import KFold
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import pandas as pd
    import numpy as np
except ImportError:
    pd = None
    np = None  # type: ignore


class PandasForecasting(Implementation[ForecastingFeatureGroup]):
    feature_group = ForecastingFeatureGroup
    compute_framework = PandasDataFrame

    # Wide enough for 28 to 35 day months and 23 or 25 hour days
    SPACING_TOLERANCE = 0.25
    SIMULATED_PATHS = 100
    SIMULATION_SEED = 42
    LINEAR_ALGORITHMS = ("linear", "ridge", "lasso")
    # They carry a trend, then jump back (midnight, month end, year end), so linear models extrapolate wildly
    CALENDAR_COUNTERS = ["hour", "dayofweek", "dayofmonth", "month", "quarter", "year", "dayofyear", "weekofyear"]

    @classmethod
    def calculate(
        cls, group: type[ForecastingFeatureGroup], data: Any, features: FeatureSet, framework: ComputeFramework | None
    ) -> Any:
        return group.forecast(
            data,
            features,
            perform=cls._perform_forecasting,
            perform_with_confidence=cls._perform_forecasting_with_confidence,
            add_column=cls._add_result_to_data,
            columns=cls.compute_framework.extract_column_names,
            column_semantics=PandasDataFrame.column_semantics,
        )

    @classmethod
    def _add_result_to_data(cls, data: pd.DataFrame, feature_name: str, result: pd.Series) -> pd.DataFrame:
        """Add the forecast result, growing the frame to the longest forecast horizon (never shrinking)."""
        # result is indexed by the forecast datetime axis (history + horizon) and never aligns with
        # data's positional index; align by position, grow the frame to hold the horizon, and never
        # shrink it so a shorter forecast cannot truncate a longer one already in the frame.
        values = result.reset_index(drop=True).to_numpy()
        new_len = max(len(data), len(values))
        data = data.reset_index(drop=True).reindex(range(new_len))
        if len(values) < new_len:
            values = np.concatenate([values, np.full(new_len - len(values), np.nan)])
        data[feature_name] = values
        return data

    @classmethod
    def _perform_forecasting(
        cls,
        data: pd.DataFrame,
        algorithm: str,
        horizon: int,
        time_unit: str,
        source_column: str,
        time_filter_feature: str,
        model_artifact: Any | None = None,
        rule: TimeRule = DEFAULT_TIME_RULE,
    ) -> tuple[pd.Series, dict[str, Any] | None]:
        """
        Perform forecasting using scikit-learn models.

        This method:
        1. Checks if a trained model exists in the artifact
        2. If not, prepares the data and trains a new model
        3. Generates forecasts for the specified horizon
        4. Returns the forecasts and the updated artifact

        Args:
            data: The pandas DataFrame
            algorithm: The forecasting algorithm to use
            horizon: The forecast horizon
            time_unit: The time unit for the horizon
            source_column: The single source column to forecast
            time_filter_feature: The name of the time filter feature
            model_artifact: Optional artifact containing a trained model
            rule: The time zone computation rule for the future timestamps

        Returns:
            A tuple containing (forecast_result, updated_artifact)
        """
        # Check if scikit-learn is available
        if not SKLEARN_AVAILABLE:
            raise ImportError(
                "scikit-learn is required for forecasting. Please install it with 'pip install scikit-learn'."
            )

        # Cast data to pandas DataFrame
        df = cast(pd.DataFrame, data)

        if len(df) == 0:
            return pd.Series([], dtype=float), None

        df = cls._sorted_history(df, time_filter_feature, time_unit)

        last_timestamp = cls._last_reference_value(df[time_filter_feature])

        # Generate future timestamps for forecasting
        future_timestamps = cls._generate_future_timestamps(last_timestamp, horizon, time_unit, rule)

        lag_features = cls._determine_lag_features(time_unit, len(df))

        source_feature_name = source_column

        # Create or load the model
        if model_artifact is None:
            artifact = cls._train_artifact(
                df, algorithm, source_feature_name, time_filter_feature, lag_features, last_timestamp
            )
        else:
            artifact = cls._reuse_artifact(model_artifact, algorithm, source_feature_name, last_timestamp)

        forecasts, _ = cls._forecast_steps(artifact, df, future_timestamps, source_feature_name, time_filter_feature)

        # Historical actuals in the ORIGINAL row order, then the horizon forecasts; positionally
        # aligned so _add_result_to_data extends the frame without relying on a datetime-index join.
        historical = cast(pd.DataFrame, data)[source_feature_name].to_numpy()
        result = pd.Series(
            np.concatenate([historical, forecasts]),
            dtype=float,
            name=f"{algorithm}_forecast_{horizon}{time_unit}__{source_feature_name}",
        )

        return result, artifact

    @classmethod
    def _sorted_history(cls, data: pd.DataFrame, time_column: str, time_unit: str) -> pd.DataFrame:
        """Time sorted copy of the history; raises unless every row is one time unit after the previous one."""
        if data[time_column].isna().any():
            raise_null_reference_time(time_column)

        df = data.sort_values(by=time_column).copy()

        # Microseconds, as a nanosecond difference overflows beyond 292 years
        gaps = to_datetime_series(df[time_column]).dt.as_unit("us").diff().iloc[1:].dt.total_seconds().to_numpy()
        unit_ns = cast(int, TimeRule(calendar_units="fixed_length").fixed_ns(1, time_unit, None))
        unit_seconds = unit_ns / 1e9
        bad = np.flatnonzero(np.abs(gaps - unit_seconds) > cls.SPACING_TOLERANCE * unit_seconds)
        if len(bad):
            first, second = df[time_column].iloc[bad[0]], df[time_column].iloc[bad[0] + 1]
            raise TimeValueError(
                f"Reference time column '{time_column}' has {len(bad)} gap(s) that are not one {time_unit} long, "
                f"the first between {first} and {second}. Use the time unit the rows are spaced by, fill or resample "
                "missing rows, drop duplicates, and use a zone-aware column for local times."
            )
        return df

    @classmethod
    def _last_reference_value(cls, column: pd.Series) -> datetime | date:
        """The latest reference value as a Python value in the column's own zone; a date stays a date."""
        last = column.max()
        if isinstance(last, pd.Timestamp):
            return cast(datetime, last.to_pydatetime(warn=False))
        return cast("datetime | date", last)

    @overload
    @classmethod
    def _generate_future_timestamps(
        cls, last_timestamp: datetime, horizon: int, time_unit: str, rule: TimeRule = DEFAULT_TIME_RULE
    ) -> list[datetime]: ...

    @overload
    @classmethod
    def _generate_future_timestamps(
        cls, last_timestamp: date, horizon: int, time_unit: str, rule: TimeRule = DEFAULT_TIME_RULE
    ) -> list[date]: ...

    @classmethod
    def _generate_future_timestamps(
        cls, last_timestamp: Any, horizon: int, time_unit: str, rule: TimeRule = DEFAULT_TIME_RULE
    ) -> list[Any]:
        """
        Generate future timestamps for forecasting.

        Args:
            last_timestamp: The last timestamp in the data
            horizon: The forecast horizon
            time_unit: The time unit for the horizon
            rule: The time zone computation rule used to step the timestamps

        Returns:
            A list of future timestamps
        """
        return [rule.shift(last_timestamp, i, time_unit) for i in range(1, horizon + 1)]

    @classmethod
    def _determine_lag_features(cls, time_unit: str, data_size: int) -> list[int]:
        """
        Determine appropriate lag features based on time unit and data size.

        Args:
            time_unit: The time unit for the horizon
            data_size: The size of the available data

        Returns:
            A list of lag periods to use
        """
        # Base lag features that are generally useful
        base_lags = [1, 2, 3]

        # Add seasonal lags based on time unit
        seasonal_lags = []
        if time_unit == "hour" and data_size >= 48:  # Daily cycle, needs two full days
            seasonal_lags.append(24)
        elif time_unit == "day" and data_size > 10:  # Weekly cycle
            seasonal_lags.append(7)
        elif time_unit == "week" and data_size > 55:  # Yearly cycle
            seasonal_lags.append(52)
        elif time_unit == "month" and data_size > 15:  # Yearly cycle
            seasonal_lags.append(12)

        # Combine base and seasonal lags
        all_lags = base_lags + seasonal_lags

        # Filter lags to ensure we have enough data for training
        # We need at least max(lags) + 5 samples for meaningful training
        max_allowed_lag = max(1, data_size - 5)
        filtered_lags = [lag for lag in all_lags if lag <= max_allowed_lag]

        # Ensure we have at least one lag
        if not filtered_lags:
            filtered_lags = [1]

        return sorted(filtered_lags)

    @classmethod
    def _create_features(
        cls, df: pd.DataFrame, in_features: str, time_filter_feature: str, lag_features: list[int]
    ) -> tuple[pd.DataFrame, pd.Series]:
        """
        Create features for training the forecasting model.

        Args:
            df: The pandas DataFrame
            in_features: The name of the source feature
            time_filter_feature: The name of the time filter feature
            lag_features: List of lag periods to use

        Returns:
            A tuple containing (feature_matrix, target_vector)
        """
        # Only the source and time columns are used, so unrelated columns never become regressors
        df_features = df[[in_features, time_filter_feature]].copy()

        # Extract target variable
        y = df_features[in_features]

        # Create time-based features
        df_features = cls._create_time_features(df_features, time_filter_feature)

        # Create lag features (previous values)
        df_features = cls._create_lag_features(df_features, in_features, lags=lag_features)

        # Drop rows with NaN values (from lag features)
        df_features = df_features.dropna()
        y = y.loc[df_features.index]

        # Ensure we have at least some data for training
        if len(df_features) == 0:
            raise ValueError(
                f"No training data available after creating lag features. "
                f"Original data size: {len(df)}, lags used: {lag_features}. "
                f"Consider using a dataset with more samples."
            )

        # Drop the original source feature and time filter feature
        X = df_features.drop([in_features, time_filter_feature], axis=1)

        return X, y

    @classmethod
    def _wall_clock(cls, times: pd.Series) -> pd.Series:
        """Naive wall clock of a column; a named zone reads Python zoneinfo, as pandas is wrong beyond 1678-2100."""
        zone = getattr(times.dt, "tz", None)
        if zone is None or zone.utcoffset(None) is not None:
            return times
        instants = times.dt.tz_convert("UTC")
        walls = [t.to_pydatetime(warn=False).astimezone(zone).replace(tzinfo=None) for t in instants]
        return datetime_series(walls, times.index)

    @classmethod
    def _create_time_features(cls, df: pd.DataFrame, time_filter_feature: str) -> pd.DataFrame:
        """
        Create time-based features from the datetime column.

        Args:
            df: The pandas DataFrame
            time_filter_feature: The name of the time filter feature

        Returns:
            The DataFrame with additional time-based features
        """
        df = df.copy()

        instants = to_datetime_series(df[time_filter_feature])
        # Integers of an aware column count from the UTC epoch; microseconds cover years 1 to 9999
        df["seconds_since_epoch"] = instants.dt.as_unit("us").astype("int64") // 1_000_000
        times = cls._wall_clock(instants)
        df["hour"] = times.dt.hour
        df["dayofweek"] = times.dt.dayofweek
        df["quarter"] = times.dt.quarter
        df["month"] = times.dt.month
        df["year"] = times.dt.year
        df["dayofyear"] = times.dt.dayofyear
        df["dayofmonth"] = times.dt.day
        df["weekofyear"] = times.dt.isocalendar().week

        # Create cyclical features for time components
        # This helps the model understand the cyclical nature of time
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["dayofweek_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0)
        df["dayofweek_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
        df["quarter_sin"] = np.sin(2 * np.pi * df["quarter"] / 4.0)
        df["quarter_cos"] = np.cos(2 * np.pi * df["quarter"] / 4.0)

        # Is weekend feature
        df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

        return df

    @classmethod
    def _create_lag_features(cls, df: pd.DataFrame, feature_name: str, lags: list[int] = [1, 2, 3]) -> pd.DataFrame:
        """
        Create lag features (previous values) for the specified feature.

        Args:
            df: The pandas DataFrame
            feature_name: The name of the feature to create lags for
            lags: List of lag periods to create

        Returns:
            The DataFrame with additional lag features
        """
        df = df.copy()
        for lag in lags:
            df[f"{feature_name}_lag_{lag}"] = df[feature_name].shift(lag)
        return df

    @classmethod
    def _create_future_features(cls, future_timestamps: list[Any], time_filter_feature: str) -> pd.DataFrame:
        """Time features of the future steps, without the time column."""
        future_df = pd.DataFrame({time_filter_feature: datetime_series(future_timestamps)})
        future_df = cls._create_time_features(future_df, time_filter_feature)
        return future_df.drop([time_filter_feature], axis=1)

    @classmethod
    def _forecast_steps(
        cls,
        artifact: dict[str, Any],
        df: pd.DataFrame,
        future_timestamps: list[Any],
        in_features: str,
        time_filter_feature: str,
        noise: np.ndarray[Any, Any] | None = None,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Forecasts and (steps, features) scaled model inputs per step, the inputs of the first path only.

        (steps, paths) noise adds a path axis to the forecasts and is fed to later lags.
        """
        model, scaler = artifact["model"], artifact["scaler"]
        feature_names = artifact["feature_names"]
        lag_columns = {lag: feature_names.index(f"{in_features}_lag_{lag}") for lag in artifact["lag_features"]}

        time_features = cls._create_future_features(future_timestamps, time_filter_feature)
        steps, paths = len(future_timestamps), 1 if noise is None else noise.shape[1]
        matrix = np.empty((steps, len(feature_names)))
        for column, name in enumerate(feature_names):
            if column not in lag_columns.values():
                matrix[:, column] = time_features[name].to_numpy(dtype=float)

        values: list[Any] = df[in_features].to_numpy(dtype=float, na_value=np.nan).tolist()
        forecasts = np.empty((steps, paths))
        model_inputs = np.empty_like(matrix)
        for step in range(steps):
            rows = np.repeat(matrix[step : step + 1], paths, axis=0)
            for lag, column in lag_columns.items():
                # A lag reaching before the first row reads the oldest value
                rows[:, column] = values[-min(lag, len(values))]
            if scaler is not None:
                # The scaler was fitted with column names
                rows = scaler.transform(pd.DataFrame(rows, columns=feature_names))
            model_inputs[step] = np.asarray(rows)[0]
            forecasts[step] = model.predict(rows)
            values.append(forecasts[step] if noise is None else forecasts[step] + noise[step])

        if noise is None:
            return forecasts[:, 0], model_inputs
        return forecasts, model_inputs

    @classmethod
    def _train_artifact(
        cls,
        df: pd.DataFrame,
        algorithm: str,
        source_column: str,
        time_filter_feature: str,
        lag_features: list[int],
        last_timestamp: datetime | date,
    ) -> dict[str, Any]:
        """Train on the sorted history and build the artifact."""
        X, y = cls._create_features(df, source_column, time_filter_feature, lag_features)
        if algorithm in cls.LINEAR_ALGORITHMS:
            X = X.drop(columns=cls.CALENDAR_COUNTERS)
        else:
            X = X.drop(columns="seconds_since_epoch")
        model, scaler = cls._train_model(X, y, algorithm)
        return {
            "model": model,
            "scaler": scaler,
            "last_trained_timestamp": last_timestamp,
            "feature_names": X.columns.tolist(),
            "lag_features": lag_features,
            "held_out_error": cls._held_out_error(X, y, algorithm),
        }

    @classmethod
    def _reuse_artifact(
        cls, model_artifact: Any, algorithm: str, source_column: str, last_timestamp: datetime | date
    ) -> dict[str, Any]:
        """Copy of a loaded artifact with the new last timestamp; refuses a linear model using calendar counters."""
        counters = [name for name in model_artifact["feature_names"] if name in cls.CALENDAR_COUNTERS]
        if algorithm in cls.LINEAR_ALGORITHMS and counters:
            raise ValueError(
                f"The model loaded for '{source_column}' uses the calendar counters {counters}, "
                f"which {algorithm} models no longer use. Train the model again."
            )
        artifact: dict[str, Any] = model_artifact.copy()
        artifact["last_trained_timestamp"] = last_timestamp
        return artifact

    @classmethod
    def _held_out_error(cls, X: pd.DataFrame, y: pd.Series, algorithm: str) -> float | None:
        """RMS of held-out errors capped at the 95th percentile; None if bounds do not read it or under two rows."""
        if algorithm in ("randomforest", "gbr") or len(X) < 2:
            return None
        errors = np.empty(len(X))
        actual = y.to_numpy(dtype=float)
        for train, test in KFold(min(5, len(X)), shuffle=True, random_state=42).split(X):
            model, scaler = cls._train_model(X.iloc[train], y.iloc[train], algorithm)
            X_test = scaler.transform(X.iloc[test]) if scaler else X.iloc[test]
            errors[test] = np.abs(actual[test] - np.asarray(model.predict(X_test), dtype=float))
        # linear can miss a lone held-out row by far
        errors = np.minimum(errors, np.quantile(errors, 0.95))
        return float(np.sqrt(np.mean(errors**2)))

    @classmethod
    def _train_model(cls, X: pd.DataFrame, y: pd.Series, algorithm: str) -> tuple[Any, StandardScaler | None]:
        """
        Train a forecasting model using the specified algorithm.

        Args:
            X: The feature matrix
            y: The target vector
            algorithm: The forecasting algorithm to use

        Returns:
            A tuple containing (trained_model, scaler)
        """
        # Create a scaler for feature scaling
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Select the model based on the algorithm
        if algorithm == "linear":
            model = LinearRegression()
        elif algorithm == "ridge":
            model = Ridge(alpha=1.0)
        elif algorithm == "lasso":
            model = Lasso(alpha=0.1)
        elif algorithm == "randomforest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        elif algorithm == "gbr":
            model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif algorithm == "svr":
            model = SVR(kernel="rbf")
        elif algorithm == "knn":
            model = KNeighborsRegressor(n_neighbors=min(5, len(X)))
        else:
            raise ValueError(f"Unsupported forecasting algorithm: {algorithm}")

        # Train the model
        model.fit(X_scaled, y)

        return model, scaler

    @classmethod
    def _perform_forecasting_with_confidence(
        cls,
        data: pd.DataFrame,
        algorithm: str,
        horizon: int,
        time_unit: str,
        source_column: str,
        time_filter_feature: str,
        model_artifact: Any | None = None,
        rule: TimeRule = DEFAULT_TIME_RULE,
    ) -> tuple[pd.Series, pd.Series, pd.Series, dict[str, Any] | None]:
        """
        Perform forecasting with confidence intervals.

        The nominal 95% bounds start from the one-step error of the algorithm and widen with the
        errors of earlier steps, simulated through the lags.
        Raises ValueError if the algorithm needs a held-out error and the model holds none.

        Args:
            data: The pandas DataFrame
            algorithm: The forecasting algorithm to use
            horizon: The forecast horizon
            time_unit: The time unit for the horizon
            source_column: The single source column to forecast
            time_filter_feature: The name of the time filter feature
            model_artifact: Optional artifact containing a trained model
            rule: The time zone computation rule for the future timestamps

        Returns:
            A tuple containing (point_forecast, lower_bound, upper_bound, updated_artifact)
        """
        # Check if scikit-learn is available
        if not SKLEARN_AVAILABLE:
            raise ImportError(
                "scikit-learn is required for forecasting. Please install it with 'pip install scikit-learn'."
            )

        # Cast data to pandas DataFrame
        df = cast(pd.DataFrame, data)

        if len(df) == 0:
            return pd.Series([], dtype=float), pd.Series([], dtype=float), pd.Series([], dtype=float), None

        df = cls._sorted_history(df, time_filter_feature, time_unit)

        last_timestamp = cls._last_reference_value(df[time_filter_feature])

        # Generate future timestamps for forecasting
        future_timestamps = cls._generate_future_timestamps(last_timestamp, horizon, time_unit, rule)

        lag_features = cls._determine_lag_features(time_unit, len(df))

        source_feature_name = source_column

        # Create or load the model
        if model_artifact is None:
            artifact = cls._train_artifact(
                df, algorithm, source_feature_name, time_filter_feature, lag_features, last_timestamp
            )
        else:
            artifact = cls._reuse_artifact(model_artifact, algorithm, source_feature_name, last_timestamp)

        forecasts, model_inputs = cls._forecast_steps(
            artifact, df, future_timestamps, source_feature_name, time_filter_feature
        )

        one_step = cls._one_step_errors(
            artifact["model"],
            model_inputs,
            forecasts,
            algorithm,
            artifact.get("held_out_error"),
            source_feature_name,
        )
        margin = 1.96 * cls._widened_errors(
            artifact, df, future_timestamps, source_feature_name, time_filter_feature, forecasts, one_step
        )
        lower_bound_values = forecasts - margin
        upper_bound_values = forecasts + margin

        # Historical actuals (original row order) then the horizon values, positionally aligned.
        historical = cast(pd.DataFrame, data)[source_feature_name].to_numpy()
        result = pd.Series(np.concatenate([historical, forecasts]), dtype=float)
        lower_bound = pd.Series(np.concatenate([historical, lower_bound_values]), dtype=float)
        upper_bound = pd.Series(np.concatenate([historical, upper_bound_values]), dtype=float)

        return result, lower_bound, upper_bound, artifact

    @classmethod
    def _one_step_errors(
        cls,
        model: Any,
        model_inputs: np.ndarray[Any, Any],
        forecasts: np.ndarray[Any, Any],
        algorithm: str,
        held_out_error: float | None,
        source_column: str,
    ) -> np.ndarray[Any, Any]:
        """Standard error of each step on its own: tree spread, a 10% margin for GBR, else the held-out error."""
        if algorithm == "randomforest":
            return np.asarray(np.std([tree.predict(model_inputs) for tree in model.estimators_], axis=0))
        if algorithm == "gbr":
            return np.asarray(0.1 * np.abs(forecasts) / 1.96)
        if held_out_error is None:
            raise ValueError(
                f"The {algorithm} model for '{source_column}' holds no held-out error (saved by an earlier version, "
                "or fewer than two training rows), so it has no confidence bounds. Train the model again, on a "
                "longer history if it is short."
            )
        return np.full(len(forecasts), held_out_error, dtype=float)

    @classmethod
    def _widened_errors(
        cls,
        artifact: dict[str, Any],
        df: pd.DataFrame,
        future_timestamps: list[Any],
        in_features: str,
        time_filter_feature: str,
        forecasts: np.ndarray[Any, Any],
        one_step: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """One-step errors plus the drift of simulated noisy paths, never narrower than an earlier step."""
        # Drawn as (steps, paths), so a longer horizon keeps the draws of the earlier steps
        draws = np.random.default_rng(cls.SIMULATION_SEED).standard_normal((len(forecasts), cls.SIMULATED_PATHS))
        paths, _ = cls._forecast_steps(
            artifact, df, future_timestamps, in_features, time_filter_feature, noise=draws * one_step[:, None]
        )
        drift = np.mean((paths - forecasts[:, None]) ** 2, axis=1)
        return np.asarray(np.maximum.accumulate(np.sqrt(one_step**2 + drift)))

"""
Pandas implementation for forecasting feature groups.
"""

from __future__ import annotations

from typing import Any, cast, overload

from datetime import date, datetime


from mloda.provider import DEFAULT_TIME_RULE, ComputeFramework, FeatureSet, Implementation, TimeRule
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
    def _check_row_spacing(cls, times: pd.Series, time_unit: str) -> None:
        """Raise ValueError when consecutive history rows are not one time_unit apart.

        Lags count rows, not time, so a gap or a duplicate row shifts every lag and silently
        produces a wrong forecast. The check compares wall-clock calendar steps for every time
        unit, so daylight saving changes are not reported.
        """
        if len(times) < 2:
            return
        ordered = times.sort_values()
        walls = cls._wall_clock(ordered)
        steps = walls.diff().iloc[1:]
        if time_unit == "month":
            bad = steps[(steps < pd.Timedelta(days=28)) | (steps > pd.Timedelta(days=31))]
        elif time_unit == "year":
            bad = steps[(steps < pd.Timedelta(days=365)) | (steps > pd.Timedelta(days=366))]
        else:
            expected = pd.Timedelta(
                1, unit={"second": "s", "minute": "m", "hour": "h", "day": "D", "week": "W"}[time_unit]
            )
            bad = steps[steps != expected]
        if len(bad) > 0:
            raise ValueError(
                f"History rows must be one {time_unit} apart: lags count rows, not time, so a gap or a "
                f"duplicate row shifts every lag. Found {len(bad)} row(s) with a different spacing."
            )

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

        if df[time_filter_feature].isna().any():
            raise_null_reference_time(time_filter_feature)

        # Sort data by time
        df = df.sort_values(by=time_filter_feature).copy()

        cls._check_row_spacing(to_datetime_series(df[time_filter_feature]), time_unit)

        last_timestamp = cls._last_reference_value(df[time_filter_feature])

        # Generate future timestamps for forecasting
        future_timestamps = cls._generate_future_timestamps(last_timestamp, horizon, time_unit, rule)

        # Determine appropriate lag features based on horizon, time unit, and data size
        lag_features = cls._determine_lag_features(horizon, time_unit, len(df))

        source_feature_name = source_column

        # Create or load the model
        if model_artifact is None:
            # Create feature matrix for training
            X, y = cls._create_features(df, source_feature_name, time_filter_feature, lag_features)

            # Train the model
            model, scaler = cls._train_model(X, y, algorithm)

            # Create the artifact
            artifact = {
                "model": model,
                "scaler": scaler,
                "last_trained_timestamp": last_timestamp,
                "feature_names": X.columns.tolist(),
                "lag_features": lag_features,
            }
        else:
            # Load the model from the artifact
            model = model_artifact["model"]
            scaler = model_artifact["scaler"]
            _feature_names = model_artifact["feature_names"]
            lag_features = model_artifact["lag_features"]

            # Update the artifact with the new last timestamp
            artifact = model_artifact.copy()
            artifact["last_trained_timestamp"] = last_timestamp

        # Create features for future timestamps
        future_features = cls._create_future_features(
            df, future_timestamps, source_feature_name, time_filter_feature, lag_features
        )

        # Scale the features if a scaler is available
        if scaler is not None:
            if isinstance(future_features, pd.DataFrame):
                # Ensure the columns match the training data
                future_features = future_features[artifact["feature_names"]]
                future_features_scaled = scaler.transform(future_features)
            else:
                future_features_scaled = scaler.transform(future_features.reshape(1, -1))
        else:
            future_features_scaled = future_features

        # Generate forecasts
        forecasts = model.predict(future_features_scaled)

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
    def _determine_lag_features(cls, horizon: int, time_unit: str, data_size: int) -> list[int]:
        """
        Determine appropriate lag features based on horizon, time unit, and data size.

        Args:
            horizon: The forecast horizon
            time_unit: The time unit for the horizon
            data_size: The size of the available data

        Returns:
            A list of lag periods to use
        """
        # Base lag features that are generally useful
        base_lags = [1, 2, 3]

        # Add seasonal lags based on time unit
        seasonal_lags = []
        if time_unit in ["hour", "day"]:
            # For hourly/daily data, add weekly seasonality if we have enough data
            if data_size > 10:  # Need at least 10 samples after lag 7
                seasonal_lags.append(7)
        elif time_unit in ["week", "month"]:
            # For weekly/monthly data, add yearly seasonality if we have enough data
            if time_unit == "week" and data_size > 55:  # Need at least 55 samples after lag 52
                seasonal_lags.append(52)
            elif time_unit == "month" and data_size > 15:  # Need at least 15 samples after lag 12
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

        times = cls._wall_clock(to_datetime_series(df[time_filter_feature]))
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
    def _create_future_features(
        cls,
        df: pd.DataFrame,
        future_timestamps: list[Any],
        in_features: str,
        time_filter_feature: str,
        lag_features: list[int],
    ) -> pd.DataFrame:
        """
        Create features for future timestamps.

        Args:
            df: The pandas DataFrame with historical data
            future_timestamps: List of future timestamps to create features for
            in_features: The name of the source feature
            time_filter_feature: The name of the time filter feature
            lag_features: List of lag periods to use

        Returns:
            A DataFrame with features for future timestamps
        """
        # Create a DataFrame with future timestamps
        future_df = pd.DataFrame({time_filter_feature: datetime_series(future_timestamps)})

        # Create time-based features
        future_df = cls._create_time_features(future_df, time_filter_feature)

        # Get the most recent values for lag features
        max_lag = max(lag_features)
        available_values = min(len(df), max_lag)
        last_values = df[in_features].iloc[-available_values:].tolist()
        last_values.reverse()  # Reverse to get [t-n, ..., t-2, t-1]

        # Pad with the last value if we don't have enough history
        while len(last_values) < max_lag:
            last_values.append(last_values[-1] if last_values else 0)

        # Create lag features for future timestamps (only for the lags we actually used)
        for lag in lag_features:
            lag_index = lag - 1  # Convert lag to index (lag 1 = index 0)
            if lag_index < len(last_values):
                future_df[f"{in_features}_lag_{lag}"] = last_values[lag_index]
            else:
                future_df[f"{in_features}_lag_{lag}"] = last_values[-1]

        # Drop the time filter feature
        future_df = future_df.drop([time_filter_feature], axis=1)

        return future_df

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
            model = KNeighborsRegressor(n_neighbors=5)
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

        This method extends _perform_forecasting to also compute confidence intervals
        for the forecasts. The confidence intervals are computed based on:
        - For tree-based models (RandomForest, GBR): Use prediction variance from ensemble
        - For linear models: Use prediction intervals based on residual standard error
        - For other models: Use a simple approach based on training error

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

        if df[time_filter_feature].isna().any():
            raise_null_reference_time(time_filter_feature)

        # Sort data by time
        df = df.sort_values(by=time_filter_feature).copy()

        cls._check_row_spacing(to_datetime_series(df[time_filter_feature]), time_unit)

        last_timestamp = cls._last_reference_value(df[time_filter_feature])

        # Generate future timestamps for forecasting
        future_timestamps = cls._generate_future_timestamps(last_timestamp, horizon, time_unit, rule)

        # Determine appropriate lag features based on horizon, time unit, and data size
        lag_features = cls._determine_lag_features(horizon, time_unit, len(df))

        source_feature_name = source_column

        # Create or load the model
        if model_artifact is None:
            # Create feature matrix for training
            X, y = cls._create_features(df, source_feature_name, time_filter_feature, lag_features)

            # Train the model
            model, scaler = cls._train_model(X, y, algorithm)

            # Calculate residuals for confidence interval estimation
            X_scaled = scaler.fit_transform(X) if scaler else X
            y_pred_train = model.predict(X_scaled)
            residuals = y - y_pred_train
            std_error = np.std(residuals)

            # Create the artifact
            artifact = {
                "model": model,
                "scaler": scaler,
                "last_trained_timestamp": last_timestamp,
                "feature_names": X.columns.tolist(),
                "lag_features": lag_features,
                "std_error": std_error,  # Store for confidence interval calculation
            }
        else:
            # Load the model from the artifact
            model = model_artifact["model"]
            scaler = model_artifact["scaler"]
            _feature_names = model_artifact["feature_names"]
            lag_features = model_artifact["lag_features"]
            std_error = model_artifact.get("std_error", 0.0)  # Use stored error or default to 0

            # Update the artifact with the new last timestamp
            artifact = model_artifact.copy()
            artifact["last_trained_timestamp"] = last_timestamp

        # Create features for future timestamps
        future_features = cls._create_future_features(
            df, future_timestamps, source_feature_name, time_filter_feature, lag_features
        )

        # Scale the features if a scaler is available
        if scaler is not None:
            if isinstance(future_features, pd.DataFrame):
                # Ensure the columns match the training data
                future_features = future_features[artifact["feature_names"]]
                future_features_scaled = scaler.transform(future_features)
            else:
                future_features_scaled = scaler.transform(future_features.reshape(1, -1))
        else:
            future_features_scaled = future_features

        # Generate forecasts
        forecasts = model.predict(future_features_scaled)

        # Compute confidence intervals based on algorithm
        if algorithm in ["randomforest", "gbr"]:
            # For ensemble methods, use prediction variance
            lower_bound_values, upper_bound_values = cls._compute_ensemble_confidence_intervals(
                model, future_features_scaled, forecasts, algorithm
            )
        elif algorithm in ["linear", "ridge", "lasso"]:
            # For linear models, use prediction intervals based on standard error
            # Use 95% confidence interval (approximately 1.96 * std_error)
            margin = 1.96 * std_error
            lower_bound_values = forecasts - margin
            upper_bound_values = forecasts + margin
        else:
            # For other models (SVR, KNN), use a simple approach based on training error
            # Use 95% confidence interval (approximately 1.96 * std_error)
            margin = 1.96 * std_error
            lower_bound_values = forecasts - margin
            upper_bound_values = forecasts + margin

        # Historical actuals (original row order) then the horizon values, positionally aligned.
        historical = cast(pd.DataFrame, data)[source_feature_name].to_numpy()
        result = pd.Series(np.concatenate([historical, forecasts]), dtype=float)
        lower_bound = pd.Series(np.concatenate([historical, lower_bound_values]), dtype=float)
        upper_bound = pd.Series(np.concatenate([historical, upper_bound_values]), dtype=float)

        return result, lower_bound, upper_bound, artifact

    @classmethod
    def _compute_ensemble_confidence_intervals(
        cls,
        model: Any,
        X: np.ndarray[Any, Any],
        predictions: np.ndarray[Any, Any],
        algorithm: str,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """
        Compute confidence intervals for ensemble models (RandomForest, GBR).

        For RandomForest, we use the predictions from individual trees to estimate variance.
        For GBR, we use a simpler approach based on the training data variance.

        Args:
            model: The trained ensemble model
            X: The feature matrix for which to compute predictions
            predictions: The point predictions
            algorithm: The algorithm name

        Returns:
            A tuple of (lower_bounds, upper_bounds)
        """
        if algorithm == "randomforest":
            # Get predictions from all trees in the forest
            all_predictions = np.array([tree.predict(X) for tree in model.estimators_])

            # Compute standard deviation across tree predictions
            std_predictions = np.std(all_predictions, axis=0)

            # Use 95% confidence interval (approximately 1.96 * std)
            margin = 1.96 * std_predictions
            lower_bounds = predictions - margin
            upper_bounds = predictions + margin
        else:  # GBR
            # For GBR, we don't have individual tree predictions readily available
            # Use a simple approach: assume 10% margin around predictions
            margin = 0.1 * np.abs(predictions)
            lower_bounds = predictions - margin
            upper_bounds = predictions + margin

        return lower_bounds, upper_bounds

from collections.abc import Sequence
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, TimeUnit, TimeValueError
from mloda.core.abstract_plugins.components.contract.time_value import (
    ISO_OFFSET_PATTERN,
    ISO_RANGE_PATTERN,
    mixed_time_text_error,
    parse_time_column,
    time_text_error,
)
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.user import Index
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.pandas import pandas_type_semantics

try:
    import pandas as pd
except ImportError:
    pd = None


class PandasMergeEngine(BaseMergeEngine):
    column_classifier = pandas_type_semantics.column_semantics

    def _align_time_keys(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Convert each datetime key pair to the left zone and the finer unit."""
        for left_col, right_col in pairs:
            left = left_data[left_col]
            right = right_data[right_col]
            if left.dtype == right.dtype or not (
                pd.api.types.is_datetime64_any_dtype(left) and pd.api.types.is_datetime64_any_dtype(right)
            ):
                continue
            unit = max(left.dt.unit, right.dt.unit, key=lambda u: TimeUnit(u).per_second)
            tz = left.dt.tz
            if tz is not None:
                left = left.dt.tz_convert(tz)
                right = right.dt.tz_convert(tz)
            left_data = left_data.assign(**{left_col: left.dt.as_unit(unit)})
            right_data = right_data.assign(**{right_col: right.dt.as_unit(unit)})
        return left_data, right_data

    def check_import(self) -> None:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("inner", left_data, right_data, left_index, right_index)

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("left", left_data, right_data, left_index, right_index)

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("right", left_data, right_data, left_index, right_index)

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("outer", left_data, right_data, left_index, right_index)

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        if len(left_data) == 0:
            left_data = self._adopt_dtypes(left_data, right_data)
        if len(right_data) == 0:
            right_data = self._adopt_dtypes(right_data, left_data)
        return self.pd_concat()([left_data, right_data], ignore_index=True)

    def _merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        combined = self._merge_append(left_data, right_data, left_index, right_index)
        return combined.drop_duplicates()

    @staticmethod
    def _adopt_dtypes(empty: Any, other: Any) -> Any:
        """Give the untyped (object) columns of an empty frame the dtypes of the other side."""
        if not (empty.columns.is_unique and other.columns.is_unique):
            return empty
        shared = [name for name in empty.columns if name in other.columns and empty[name].dtype == object]
        return empty.astype({name: other[name].dtype for name in shared})

    def _merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        by_left = list(left_index.index)
        by_right = list(right_index.index)
        lt, rt = asof_config.left_time_column, asof_config.right_time_column
        for data, column in ((left_data, lt), (right_data, rt)):
            if data[column].dtype == object and len(data) > 0 and not self._is_date(data, column):
                raise TimeValueError(
                    f"As-of time column '{column}' is an object column; pandas cannot join on an object column; "
                    f"cast it to datetime or a number before joining."
                )
        left_sorted = left_data.sort_values(lt)
        right_sorted = right_data.sort_values(rt)
        kwargs: dict[str, Any] = {
            "direction": asof_config.direction,
            "allow_exact_matches": asof_config.allow_exact_matches,
        }
        if asof_config.tolerance is not None:
            kwargs["tolerance"] = asof_config.tolerance
        left_is_date = self._is_date(left_sorted, lt)
        right_is_date = self._is_date(right_sorted, rt)
        left_dates = left_sorted[lt]
        right_dtype = right_sorted[rt].dtype
        if left_is_date:
            left_sorted = left_sorted.assign(**{lt: self._dates_to_datetime(left_dates)})
        if right_is_date:
            right_sorted = right_sorted.assign(**{rt: self._dates_to_datetime(right_sorted[rt])})
        left_empty = len(left_sorted) == 0 and pd.api.types.is_object_dtype(left_sorted[lt].dtype)
        right_empty = len(right_sorted) == 0 and pd.api.types.is_object_dtype(right_sorted[rt].dtype)
        restore_dtypes: dict[str, Any] = {}
        if len(left_sorted) == 0 or len(right_sorted) == 0:
            # No match is possible, and pandas checks the tolerance against the placeholder dtype.
            kwargs.pop("tolerance", None)
            if left_empty:
                left_sorted = left_sorted.assign(
                    **{lt: left_sorted[lt].astype("float64" if right_empty else right_sorted[rt].dtype)}
                )
            if right_empty:
                right_sorted = right_sorted.assign(
                    **{rt: right_sorted[rt].astype("float64" if left_empty else left_sorted[lt].dtype)}
                )
            left_sorted, right_sorted, restore_dtypes = self._align_empty_side_dtypes(
                left_sorted, right_sorted, list(zip(by_left, by_right)), (lt, rt)
            )
        result = self.pd_merge_asof()(
            left_sorted,
            right_sorted,
            left_on=lt,
            right_on=rt,
            left_by=by_left,
            right_by=by_right,
            **kwargs,
        )
        # pandas merges a by-key named alike on both sides into one unsuffixed column.
        shared = {left for left, right in zip(by_left, by_right) if left == right}
        lt_out = f"{lt}_x" if lt != rt and lt in right_data.columns and lt not in shared else lt
        rt_out = f"{rt}_y" if lt != rt and rt in left_data.columns and rt not in shared else rt
        if left_empty and right_empty:
            # The float64 placeholder was only for pandas; untyped time stays untyped.
            restore_dtypes.update({lt_out: object, rt_out: object})
        if left_is_date:
            result[lt_out] = pd.Series(left_dates.array, index=result.index)
        if left_empty and right_is_date:
            result[lt_out] = self._datetime_to_dates(result[lt_out], right_dtype)
        if right_empty and left_is_date and lt != rt:
            result[rt_out] = self._datetime_to_dates(result[rt_out], left_dates.dtype)
        if right_is_date and lt != rt:
            result[rt_out] = self._datetime_to_dates(result[rt_out], right_dtype)
        for column, dtype in restore_dtypes.items():
            result[column] = result[column].astype(dtype)
        return result

    @staticmethod
    def _align_empty_side_dtypes(
        left: Any, right: Any, by_pairs: list[tuple[str, str]], time_pair: tuple[str, str]
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Give an empty side the other side's key dtypes; also return the output dtypes to restore."""
        restore: dict[str, Any] = {}
        both_empty = len(left) == 0 and len(right) == 0
        for i, (left_col, right_col) in enumerate([*by_pairs, time_pair]):
            left_dtype, right_dtype = left[left_col].dtype, right[right_col].dtype
            is_time = i == len(by_pairs)
            if is_time and not all(pd.api.types.is_numeric_dtype(d) for d in (left_dtype, right_dtype)):
                continue
            if both_empty and not is_time and (left_dtype != right_dtype or pd.api.types.is_string_dtype(left_dtype)):
                # pandas can raise ArrowInvalid on two empty str by-keys, so they join as object.
                differ = left_col != right_col
                restore.setdefault(f"{left_col}_x" if differ and left_col in right.columns else left_col, left_dtype)
                if differ:
                    restore.setdefault(f"{right_col}_y" if right_col in left.columns else right_col, right_dtype)
                left = left.assign(**{left_col: left[left_col].astype(object)})
                right = right.assign(**{right_col: right[right_col].astype(object)})
            elif left_dtype != right_dtype:
                if len(right) == 0:
                    right = right.assign(**{right_col: right[right_col].astype(left_dtype)})
                else:
                    left = left.assign(**{left_col: left[left_col].astype(right_dtype)})
        return left, right, restore

    def _is_date(self, data: Any, column: str) -> bool:
        found = self._classify(data, column)
        return found is not None and found.kind is ColumnKind.DATE

    @staticmethod
    def _dates_to_datetime(series: Any) -> Any:
        """Convert a date column to datetime64[s], which cannot overflow for date(9999, 12, 31)."""
        values = series.to_numpy(dtype=object, na_value=None).astype("datetime64[D]").astype("datetime64[s]")
        return pd.Series(values, index=series.index)

    @staticmethod
    def _datetime_to_dates(series: Any, dtype: Any) -> Any:
        if isinstance(dtype, pd.ArrowDtype):
            return series.astype(dtype)
        days = series.to_numpy().astype("datetime64[D]")
        return pd.Series(days.astype(object), index=series.index, dtype=object)

    def get_column_names(self, data: Any) -> list[str] | None:
        return [str(c) for c in data.columns]

    def _count_column(self, data: Any, column: str) -> int:
        """Count raw labels, so an int label 1 and a string label "1" stay apart."""
        return list(data.columns).count(column)

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        series = data[column]
        present = series.notna() & (series != "")
        series = series.where(present)
        if not present.any():
            if empty_kind is None:
                return data
            dtypes = {ColumnKind.WALL_TIME: "datetime64[us]", ColumnKind.INSTANT: "datetime64[us, UTC]"}
            if empty_kind is ColumnKind.DATE:
                return data.assign(**{column: pd.Series(None, index=series.index, dtype="date32[day][pyarrow]")})
            return data.assign(**{column: pd.Series(pd.NaT, index=series.index, dtype=dtypes[empty_kind])})
        texts = series[present]
        valid = texts.str.fullmatch(ISO_RANGE_PATTERN, na=False)
        if not valid.all():
            raise time_text_error(column, texts[~valid].iloc[0])
        is_date = texts.str.len() == 10
        is_aware = texts.str.contains(ISO_OFFSET_PATTERN, regex=True)
        if sum(bool(mask.any()) for mask in (is_date, is_aware, ~is_date & ~is_aware)) > 1:
            raise mixed_time_text_error(column)
        if is_date.all():
            cells = series.astype(object).where(present, None).tolist()
            return data.assign(
                **{column: pd.Series(parse_time_column(cells, column), index=series.index, dtype=object)}
            )
        parsed = pd.to_datetime(series, format="ISO8601", utc=bool(is_aware.all()), errors="coerce")
        if parsed[present].isna().any():
            raise time_text_error(column, texts[parsed[present].isna()].iloc[0])
        return data.assign(**{column: parsed.dt.as_unit("us")})

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        return pd.concat([data[source].rename(target) for target, source in columns], axis=1)

    def join_logic(self, join_type: str, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        left_idx: str | list[str]
        right_idx: str | list[str]
        if left_index.is_multi_index() or right_index.is_multi_index():
            left_idx = list(left_index.index)
            right_idx = list(right_index.index)
        else:
            left_idx = left_index.index[0]
            right_idx = right_index.index[0]

        left_data = self.pd_merge()(left_data, right_data, left_on=left_idx, right_on=right_idx, how=join_type)
        return left_data

    @classmethod
    def pd_merge(cls) -> Any:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        return pd.merge

    @classmethod
    def pd_concat(cls) -> Any:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        return pd.concat

    @classmethod
    def pd_merge_asof(cls) -> Any:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        return pd.merge_asof

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.user import Index
from mloda.provider import BaseMergeEngine
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind, TimeUnit, TimeValueError
from mloda.core.abstract_plugins.components.contract.time_value import (
    ISO_OFFSET_PATTERN,
    ISO_RANGE_PATTERN,
    mixed_time_text_error,
    time_text_error,
)
from mloda_plugins.compute_framework.base_implementations.polars import polars_type_semantics

try:
    import polars as pl
except ImportError:
    pl = None  # type: ignore[assignment]

# Polars 2.0 no longer preserves row order by default, so pin it per join type.
_JOIN_MAINTAIN_ORDER = {"inner": "left", "left": "left", "right": "right", "full": "left_right"}


class PolarsMergeEngine(BaseMergeEngine):
    column_classifier = polars_type_semantics.column_semantics

    def check_import(self) -> None:
        if pl is None:
            raise ImportError("Polars is not installed. To be able to use this framework, please install polars.")

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("inner", left_data, right_data, left_index, right_index)

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("left", left_data, right_data, left_index, right_index)

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("right", left_data, right_data, left_index, right_index)

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("full", left_data, right_data, left_index, right_index)

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.pl_concat()([left_data, right_data], how="diagonal")

    def _merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        combined = self._merge_append(left_data, right_data, left_index, right_index)
        return combined.unique()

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
        left_cols = self.get_column_names(left_data)
        right_cols = self.get_column_names(right_data)

        left_schema, right_schema = left_data.collect_schema(), right_data.collect_schema()
        null_pairs = [
            (left_key, right_key)
            for left_key, right_key in zip([*by_left, lt], [*by_right, rt])
            if pl.Null in (left_schema[left_key], right_schema[right_key])
        ]
        left_data, right_data = self._align_empty_side_join_key_dtypes(
            left_data, right_data, [pair[0] for pair in null_pairs], [pair[1] for pair in null_pairs]
        )
        untimed = left_schema[lt] == pl.Null and right_schema[rt] == pl.Null
        if untimed:
            # join_asof rejects Null time columns, so they join as a placeholder dtype.
            placeholder = pl.Datetime("us") if isinstance(asof_config.tolerance, timedelta) else pl.Float64
            left_data = left_data.with_columns(pl.col(lt).cast(placeholder))
            right_data = right_data.with_columns(pl.col(rt).cast(placeholder))

        left_sorted = left_data.sort(lt)
        right_sorted = right_data.sort(rt)

        kwargs: dict[str, Any] = {
            "strategy": asof_config.direction,
            "allow_exact_matches": asof_config.allow_exact_matches,
        }
        if asof_config.tolerance is not None:
            kwargs["tolerance"] = asof_config.tolerance

        result = left_sorted.join_asof(
            right_sorted, left_on=lt, right_on=rt, by_left=by_left, by_right=by_right, check_sortedness=False, **kwargs
        )

        # Re-add any right by-key whose name differs from its left counterpart (polars drops it).
        for l_key, r_key in zip(by_left, by_right):
            if r_key != l_key and r_key not in left_cols:
                result = result.with_columns(
                    pl.when(pl.col(rt).is_not_null()).then(pl.col(l_key)).otherwise(None).alias(r_key)
                )

        # Canonical column order: all left cols, then right cols not present in left.
        desired = list(left_cols) + [c for c in right_cols if c not in left_cols]
        present = self.get_column_names(result)
        result = result.select([c for c in desired if c in present])
        if untimed:
            times = [lt] if rt in left_cols else [lt, rt]
            result = result.with_columns([pl.col(c).cast(pl.Null) for c in dict.fromkeys(times) if c in present])
        return result

    def _align_time_keys(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        """Strict-cast each key pair to the left zone and the finer unit, so overflow raises."""
        left_schema = left_data.collect_schema()
        right_schema = right_data.collect_schema()
        for left_col, right_col in pairs:
            left_dtype, right_dtype = left_schema[left_col], right_schema[right_col]
            if left_dtype == right_dtype:
                continue
            unit = max(left_dtype.time_unit, right_dtype.time_unit, key=lambda u: TimeUnit(u).per_second)
            zone = left_dtype.time_zone
            target = pl.Datetime(unit, zone)
            left_expr = pl.col(left_col).cast(target)
            right_expr = pl.col(right_col)
            if zone is not None:
                right_expr = right_expr.dt.convert_time_zone(zone)
            right_expr = right_expr.cast(target)
            for data, col, dtype, expr in (
                (left_data, left_col, left_dtype, left_expr),
                (right_data, right_col, right_dtype, right_expr),
            ):
                if TimeUnit(unit).per_second > TimeUnit(dtype.time_unit).per_second:
                    check = (expr.is_null() & pl.col(col).is_not_null()).any()
                    if data.select(check).lazy().collect().item():
                        raise TimeValueError(f"Column '{col}' has a value that does not fit the finer unit '{unit}'.")
            left_data = left_data.with_columns(left_expr)
            right_data = right_data.with_columns(right_expr)
        return left_data, right_data

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        lazy = isinstance(data, pl.LazyFrame)
        frame = data.collect() if lazy else data
        text = pl.col(column).cast(pl.String)
        col = pl.when(text != "").then(text)
        present = col.is_not_null()
        valid = col.str.contains(ISO_RANGE_PATTERN).fill_null(False)
        stats = frame.select(
            present.sum().alias("present"),
            (present & ~valid).sum().alias("invalid"),
            (valid & (col.str.len_chars() == 10)).sum().alias("dates"),
            (valid & col.str.contains(ISO_OFFSET_PATTERN)).sum().alias("aware"),
            col.filter(present & ~valid).first().alias("bad"),
        ).row(0, named=True)
        if stats["invalid"]:
            raise time_text_error(column, stats["bad"])
        if not stats["present"]:
            dtypes: dict[ColumnKind, Any] = {ColumnKind.DATE: pl.Date, ColumnKind.WALL_TIME: pl.Datetime("us")}
            dtype = dtypes.get(empty_kind, pl.Datetime("us", "UTC")) if empty_kind is not None else None
            return data if dtype is None else data.with_columns(pl.lit(None, dtype=dtype).alias(column))
        wall = stats["present"] - stats["dates"] - stats["aware"]
        if sum(bool(n) for n in (stats["dates"], stats["aware"], wall)) > 1:
            raise mixed_time_text_error(column)
        if stats["dates"]:
            parsed = col.str.to_date("%Y-%m-%d", strict=False)
        else:
            iso = col.str.replace(" ", "T", literal=True)
            offset = "%#z" if stats["aware"] else ""
            if stats["aware"]:
                iso = iso.str.replace(r"Z$", "+00:00")
            parsed = pl.coalesce(
                *(
                    iso.str.to_datetime(f"%Y-%m-%dT%H:%M{seconds}{offset}", time_unit="us", strict=False)
                    for seconds in (":%S%.f", "")
                )
            )
        unread = frame.select(col.filter(present & parsed.is_null()).first()).item()
        if unread is not None:
            raise time_text_error(column, unread)
        result = frame.with_columns(parsed.alias(column))
        return result.lazy() if lazy else result

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        return data.select([pl.col(source).alias(target) for target, source in columns])

    def get_column_names(self, data: Any) -> list[str]:
        """Get column names from data. Override in subclasses for different data types."""
        return list(data.columns)

    def is_empty_data(self, data: Any) -> bool:
        """Check if data is empty. Override in subclasses for different data types."""
        return len(data) == 0

    def _align_empty_side_join_key_dtypes(
        self, left_data: Any, right_data: Any, left_idx: str | list[str], right_idx: str | list[str]
    ) -> tuple[Any, Any]:
        """Cast Null or empty-side join key columns to the other side's dtype;
        if both are empty, left wins unless it is Null.
        """
        left_cols = [left_idx] if isinstance(left_idx, str) else left_idx
        right_cols = [right_idx] if isinstance(right_idx, str) else right_idx
        left_empty = self.is_empty_data(left_data)
        right_empty = self.is_empty_data(right_data)
        for l_col, r_col in zip(left_cols, right_cols):
            if l_col not in self.get_column_names(left_data) or r_col not in self.get_column_names(right_data):
                continue
            left_dtype = left_data.collect_schema()[l_col]
            right_dtype = right_data.collect_schema()[r_col]
            if left_dtype == pl.Null or (left_empty and not right_empty and right_dtype != pl.Null):
                left_data = left_data.with_columns(pl.col(l_col).cast(right_dtype))
            elif right_dtype == pl.Null or right_empty:
                right_data = right_data.with_columns(pl.col(r_col).cast(left_dtype))
        return left_data, right_data

    def join_logic(self, join_type: str, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        left_keys = list(left_index.index)
        right_keys = list(right_index.index)

        # The native join rejects differing key dtypes, such as the Null an empty side's untyped key infers.
        untyped_left = {name for name, dtype in left_data.collect_schema().items() if dtype == pl.Null}
        left_data, right_data = self._align_empty_side_join_key_dtypes(left_data, right_data, left_keys, right_keys)

        left_cols = self.get_column_names(left_data)
        right_cols = self.get_column_names(right_data)
        suffix = "_right"
        while any(f"{col}{suffix}" in left_cols or f"{col}{suffix}" in right_cols for col in right_cols):
            suffix += "_"

        # coalesce=False keeps both sides' keys, each null where its side has no row.
        join_kwargs: dict[str, Any] = {
            "left_on": left_keys,
            "right_on": right_keys,
            "how": join_type,
            "maintain_order": _JOIN_MAINTAIN_ORDER[join_type],
            "coalesce": False,
            "suffix": suffix,
        }

        # Perform the join with nulls_equal=True to match null values (updated parameter name)
        try:
            result = left_data.join(right_data, nulls_equal=True, **join_kwargs)
        except TypeError:
            # Fallback for older polars versions
            result = left_data.join(right_data, join_nulls=True, **join_kwargs)

        # A key name both sides join on comes back once, from the side that has the row.
        shared_keys = [key for key in dict.fromkeys(left_keys) if key in right_keys]
        if join_type == "right":
            result = result.with_columns([pl.col(f"{key}{suffix}").alias(key) for key in shared_keys])
        elif join_type == "full":
            # Swapped or chained names can hold two types: those are folded only if the dtypes match.
            own_pairs = {left_key for left_key, right_key in zip(left_keys, right_keys) if left_key == right_key}
            left_schema, right_schema = left_data.collect_schema(), right_data.collect_schema()
            folded = [key for key in shared_keys if key in own_pairs or left_schema[key] == right_schema[key]]
            # A left key that was Null holds no values, so the right one is taken as is.
            result = result.with_columns(
                [pl.col(f"{key}{suffix}").alias(key) for key in shared_keys if key in untyped_left]
                + [pl.coalesce(key, f"{key}{suffix}").alias(key) for key in folded if key not in untyped_left]
            )

        # Left keys and columns first, then the right ones; a shared name keeps its left position.
        return result.select(list(dict.fromkeys([*left_keys, *left_cols, *right_keys, *right_cols])))

    @staticmethod
    def pl_concat() -> Any:
        if pl is None:
            raise ImportError("Polars is not installed. To be able to use this framework, please install polars.")
        return pl.concat

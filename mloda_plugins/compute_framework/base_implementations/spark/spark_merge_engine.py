from collections.abc import Callable, Sequence
from datetime import timedelta
from functools import reduce
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnKind
from mloda.core.abstract_plugins.components.contract.time_value import (
    ISO_OFFSET_PATTERN,
    ISO_RANGE_PATTERN,
    mixed_time_text_error,
    time_text_error,
)
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.user import Index
from mloda.provider import BaseMergeEngine
from mloda_plugins.compute_framework.base_implementations.spark import spark_type_semantics
from mloda_plugins.compute_framework.base_implementations.spark.spark_type_semantics import TIME_ZONE_METADATA_KEY
from mloda_plugins.compute_framework.base_implementations.sql.sql_utils import (
    ensure_distinct_identifiers,
    pick_helper_column_name,
    pick_rename_prefix,
)

try:
    from pyspark.sql import DataFrame, Window
    import pyspark.sql.functions as F
    from pyspark.sql.types import NullType, NumericType
except ImportError:
    DataFrame = None
    Window = None
    F = None
    NullType = None
    NumericType = None


_SQL_TYPES = {ColumnKind.DATE: "DATE", ColumnKind.INSTANT: "TIMESTAMP"}
_RANGE_PATTERN = ISO_RANGE_PATTERN.removesuffix("$") + r"\z"  # rlike is a Java find: $ matches before a final newline


def _quoted(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def spark_name_fold(data: Any) -> Callable[[str], str]:
    """Spark resolves names per spark.sql.caseSensitive, folding like str.lower when false."""
    if str(data.sparkSession.conf.get("spark.sql.caseSensitive")).strip().lower() == "true":
        return lambda name: name
    return str.lower


class SparkMergeEngine(BaseMergeEngine):
    column_classifier = spark_type_semantics.column_semantics

    def check_import(self) -> None:
        if DataFrame is None:
            raise ImportError("PySpark is not installed. To be able to use this framework, please install pyspark.")

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._join_logic("inner", left_data, right_data, left_index, right_index)

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._join_logic("left", left_data, right_data, left_index, right_index)

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._join_logic("right", left_data, right_data, left_index, right_index)

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._join_logic("outer", left_data, right_data, left_index, right_index)

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Append (union all) two DataFrames, aligning columns by name."""
        return left_data.unionByName(right_data, allowMissingColumns=True)

    def _merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Union two DataFrames (removes duplicates), aligning columns by name."""
        return left_data.unionByName(right_data, allowMissingColumns=True).distinct()

    def _merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        fold = spark_name_fold(left_data)
        left_cols = list(left_data.columns)
        right_cols = list(right_data.columns)
        # Right columns that survive in the output (left wins on a name collision).
        right_keep = [c for c in right_cols if c not in left_cols]
        ensure_distinct_identifiers([*left_cols, *right_keep], "as-of merge", fold)

        self.check_import()
        if asof_config.direction == "nearest":
            raise ValueError("SparkMergeEngine asof does not support direction='nearest'.")

        by_left = list(left_index.index)
        by_right = list(right_index.index)
        lt = asof_config.left_time_column
        rt = asof_config.right_time_column

        taken = {*left_cols, *right_cols}
        lid = pick_helper_column_name(taken, "_mloda_lid")
        rn = pick_helper_column_name({*taken, lid}, "_mloda_rn")

        # Rename every right column to a collision-free internal name BEFORE the join so the
        # join predicate, window and final projection never rely on Spark alias ("l."/"r.")
        # resolution surviving a withColumn/filter, which is brittle across Spark versions.
        prefix = pick_rename_prefix("_mloda_r", right_cols, [*left_cols, lid, rn], fold)
        right_renamed = right_data.toDF(*(f"{prefix}{c}" for c in right_cols))

        # withColumn would replace a user column that matches loosely (Java equalsIgnoreCase).
        left_ids = left_data.select("*", F.monotonically_increasing_id().alias(lid))

        conditions = [F.col(lk) == F.col(f"{prefix}{rk}") for lk, rk in zip(by_left, by_right)]
        if asof_config.direction == "backward":
            if asof_config.allow_exact_matches:
                conditions.append(F.col(f"{prefix}{rt}") <= F.col(lt))
            else:
                conditions.append(F.col(f"{prefix}{rt}") < F.col(lt))
        else:
            if asof_config.allow_exact_matches:
                conditions.append(F.col(f"{prefix}{rt}") >= F.col(lt))
            else:
                conditions.append(F.col(f"{prefix}{rt}") > F.col(lt))

        tolerance = asof_config.tolerance
        if tolerance is not None and self._classify(left_data, lt) is None:
            tolerance = None  # A NullType column matches nothing.
        right_time = F.col(f"{prefix}{rt}")
        if isinstance(tolerance, timedelta):
            left_sem = self._classify(left_data, lt)
            if left_sem is not None and left_sem.kind is ColumnKind.DATE:
                conditions.append(F.abs(F.datediff(F.col(lt), right_time)) <= tolerance / timedelta(days=1))
            elif asof_config.direction == "backward":
                conditions.append(right_time >= F.col(lt) - F.lit(tolerance))
            else:
                conditions.append(right_time <= F.col(lt) + F.lit(tolerance))
        elif tolerance is not None:
            conditions.append(F.abs(F.col(lt) - right_time) <= float(tolerance))

        condition = reduce(lambda a, b: a & b, conditions)
        joined = left_ids.join(right_renamed, condition, "left")

        # Rank candidate right rows per left row: nearest time first (direction-aware), ties
        # broken by the surviving right columns ascending so the winner is deterministic and
        # independent of input order (mirrors the sqlite and python_dict backends). Nulls sort
        # last so an unmatched left row keeps its single null-right row.
        time_col = F.col(f"{prefix}{rt}")
        if asof_config.direction == "backward":
            order_by = [time_col.desc_nulls_last()]
        else:
            order_by = [time_col.asc_nulls_last()]
        order_by += [F.col(f"{prefix}{c}").asc_nulls_last() for c in right_keep]

        window = Window.partitionBy(lid).orderBy(*order_by)
        ranked = joined.select("*", F.row_number().over(window).alias(rn)).filter(F.col(rn) == 1)

        select_list = [F.col(c) for c in left_cols]
        select_list += [F.col(f"{prefix}{c}").alias(c) for c in right_keep]
        return ranked.select(*select_list)

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        """Parse ISO text with the try variants of the casts, so a bad cell is counted instead of raising."""
        raw = F.col(_quoted(column))
        col = F.when(raw != "", raw)
        valid = col.rlike(_RANGE_PATTERN)
        unread = col.isNotNull() & ~valid
        stats = data.agg(
            F.count(col).alias("present"),
            F.count(F.when(unread, 1)).alias("invalid"),
            F.first(F.when(unread, col), ignorenulls=True).alias("bad"),
            F.count(F.when(valid & (F.length(col) == 10), 1)).alias("dates"),
            F.count(F.when(valid & col.rlike(ISO_OFFSET_PATTERN), 1)).alias("aware"),
        ).first()
        if stats["invalid"]:
            raise time_text_error(column, stats["bad"])
        wall = stats["present"] - stats["dates"] - stats["aware"]
        if sum(bool(n) for n in (stats["dates"], stats["aware"], wall)) > 1:
            raise mixed_time_text_error(column)
        if not stats["present"] and empty_kind is None:
            return data
        if not stats["present"]:
            kind = empty_kind
        else:
            kind = ColumnKind.DATE if stats["dates"] else ColumnKind.INSTANT if stats["aware"] else None
        sql_type = _SQL_TYPES.get(kind, "TIMESTAMP_NTZ") if kind is not None else "TIMESTAMP_NTZ"
        parsed = F.expr(f"try_cast(nullif({_quoted(column)}, '') AS {sql_type})")
        unparsed = data.filter(col.isNotNull() & parsed.isNull()).select(col).limit(1).collect()
        if unparsed:
            raise time_text_error(column, unparsed[0][0])
        result = data.withColumn(column, parsed)
        if sql_type == "TIMESTAMP":
            result = result.withMetadata(column, {TIME_ZONE_METADATA_KEY: "UTC"})
        return result

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        return data.select(*[F.col(_quoted(source)).alias(target) for target, source in columns])

    def get_column_names(self, data: Any) -> list[str] | None:
        return list(data.columns)

    def _join_logic(
        self, join_type: str, left_data: Any, right_data: Any, left_index: Index, right_index: Index
    ) -> Any:
        """Execute join logic for Spark DataFrames."""
        if left_index == right_index:
            return left_data.join(right_data, list(dict.fromkeys(left_index.index)), join_type)

        fold = spark_name_fold(left_data)
        left_names, right_names = list(left_data.columns), list(right_data.columns)
        left_keys = [self._key_position(left_names, key, fold, "left") for key in left_index.index]
        right_keys = [self._key_position(right_names, key, fold, "right") for key in right_index.index]

        # Positional names keep same-lineage, repeated and dotted names unambiguous.
        left = left_data.toDF(*(f"_mloda_l{i}" for i in range(len(left_names))))
        right = right_data.toDF(*(f"_mloda_r{i}" for i in range(len(right_names))))
        pairs = [F.col(f"_mloda_l{i}") == F.col(f"_mloda_r{j}") for i, j in zip(left_keys, right_keys)]
        joined = left.join(right, reduce(lambda a, b: a & b, pairs), join_type)

        right_key_at = {right_names[j]: j for j in right_keys}
        joined_pairs = set(zip(left_keys, right_keys))
        columns = []
        for i, name in enumerate(left_names):
            column = F.col(f"_mloda_l{i}")
            if i in left_keys and name in right_key_at:
                j = right_key_at[name]
                if join_type == "right":
                    column = F.col(f"_mloda_r{j}")
                elif join_type == "outer" and (
                    # A joined pair's types are already compared by the predicate.
                    (i, j) in joined_pairs or self._can_coalesce(left.schema[i].dataType, right.schema[j].dataType)
                ):
                    column = F.coalesce(column, F.col(f"_mloda_r{j}"))
            columns.append(column.alias(name))
        columns += [
            F.col(f"_mloda_r{j}").alias(name)
            for j, name in enumerate(right_names)
            if not (j in right_keys and name in left_names)
        ]
        return joined.select(*columns)

    def _key_position(self, names: list[str], key: str, fold: Callable[[str], str], side: str) -> int:
        """Position of the key column: the exact name, else the single match as Spark resolves names."""
        matches = [i for i, name in enumerate(names) if name == key]
        matches = matches or [i for i, name in enumerate(names) if fold(name) == fold(key)]
        if len(matches) != 1:
            raise ValueError(f"Cannot join on column '{key}': {len(matches)} columns match it in the {side} data.")
        return matches[0]

    def _can_coalesce(self, left_type: Any, right_type: Any) -> bool:
        """Other type mixes would fail the cast under ANSI mode."""
        return (
            left_type == right_type
            or isinstance(left_type, NullType)
            or isinstance(right_type, NullType)
            or (isinstance(left_type, NumericType) and isinstance(right_type, NumericType))
        )

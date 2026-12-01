import dataclasses
import math
from abc import ABC
from datetime import timedelta
from typing import Any, ClassVar, final

from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnSemantics,
    ComparisonContract,
    TimeValueError,
)
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig, JoinType, Link


_MAX_INT64 = 2**63 - 1
_MAX_TOLERANCE = timedelta(microseconds=_MAX_INT64)


class BaseMergeEngine(ABC):
    """
    Abstract base class for merge operations.

    This class defines the structure for implementing various types of merge operations
    between two datasets, based on the specified join type. Subclasses are expected to
    implement the underscore hooks (_merge_inner, _merge_left, ...) for specific join types as needed.
    """

    provides_column_semantics: bool = False

    def __init__(self, framework_connection: Any | None = None) -> None:
        """
        Initialize the merge engine.

        Args:
            framework_connection: Optional connection object from the compute framework.
                                Some frameworks (e.g., DuckDB, Spark) need to share their
                                connection with merge engines for data consistency.
        """
        self.framework_connection = framework_connection

    def check_import(self) -> None:
        """
        Convenience method to check if the necessary imports are available. This is important for ensuring that not
        installed modules don't break the framework.

        This gets called in the final merge.

        Example:
        if pd is None:
            raise ImportError("Pandas is not installed. To be able to use this framework, please install pandas.")
        """
        pass

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_inner() after its checks."""
        raise ValueError(f"JoinType inner is not yet implemented in {self.__class__.__name__}")

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_left() after its checks."""
        raise ValueError(f"JoinType left is not yet implemented in {self.__class__.__name__}")

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_right() after its checks."""
        raise ValueError(f"JoinType right is not yet implemented in {self.__class__.__name__}")

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_full_outer() after its checks."""
        raise ValueError(f"JoinType full outer is not yet implemented in {self.__class__.__name__}")

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_append() after its checks."""
        raise ValueError(f"JoinType append is not yet implemented in {self.__class__.__name__}")

    def _merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Engine hook, called by merge_union() after its checks."""
        raise ValueError(f"JoinType union is not yet implemented in {self.__class__.__name__}")

    @final
    def merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_inner."""
        self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_inner(left_data, right_data, left_index, right_index)

    @final
    def merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_left."""
        self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_left(left_data, right_data, left_index, right_index)

    @final
    def merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_right."""
        self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_right(left_data, right_data, left_index, right_index)

    @final
    def merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the join checks, then the engine's _merge_full_outer."""
        self._check_equi_join(left_data, right_data, left_index, right_index)
        return self._merge_full_outer(left_data, right_data, left_index, right_index)

    @final
    def merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the import check, then the engine's _merge_append."""
        self.check_import()
        return self._merge_append(left_data, right_data, left_index, right_index)

    @final
    def merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        """Runs the import check, then the engine's _merge_union."""
        self.check_import()
        return self._merge_union(left_data, right_data, left_index, right_index)

    def _check_equi_join(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> None:
        self.check_import()
        self._check_index_lengths(left_index, right_index)
        self._validate_equi_join_time_columns(left_data, right_data, left_index, right_index)

    def _merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        """Engine hook, called by merge_asof() with checked input and a normalized config."""
        raise ValueError(f"JoinType asof is not yet implemented in {self.__class__.__name__}")

    @final
    def merge_asof(
        self,
        left_data: Any,
        right_data: Any,
        left_index: Index,
        right_index: Index,
        asof_config: AsOfJoinConfig,
    ) -> Any:
        """Runs the as-of checks, then the engine's _merge_asof."""
        self.check_import()
        self._check_index_lengths(left_index, right_index)
        if type(self)._merge_asof is BaseMergeEngine._merge_asof:
            return self._merge_asof(left_data, right_data, left_index, right_index, asof_config)
        self._check_asof_columns_present(left_data, right_data, asof_config)
        if type(self)._column_semantics is BaseMergeEngine._column_semantics:
            if asof_config.coerce_time_columns:
                raise ValueError(
                    f"{self.__class__.__name__} does not support coerce_time_columns; "
                    f"cannot coerce as-of time column '{asof_config.left_time_column}'."
                )
        else:
            left_data, right_data, asof_config = self.validate_asof_time_columns(left_data, right_data, asof_config)
        if isinstance(asof_config.tolerance, timedelta) and asof_config.tolerance > _MAX_TOLERANCE:
            # No gap the backends can express is that large.
            asof_config = dataclasses.replace(asof_config, tolerance=None)
        return self._merge_asof(left_data, right_data, left_index, right_index, asof_config)

    @staticmethod
    def _check_index_lengths(left_index: Index, right_index: Index) -> None:
        if len(left_index.index) != len(right_index.index):
            raise ValueError(
                f"Left and right index lengths must match for join. "
                f"Left has {len(left_index.index)} columns {left_index.index}, "
                f"right has {len(right_index.index)} columns {right_index.index}."
            )

    def validate_asof_time_columns(
        self, left_data: Any, right_data: Any, asof_config: AsOfJoinConfig
    ) -> tuple[Any, Any, AsOfJoinConfig]:
        """Check that as-of time columns are ordered, naming the offending column in the ValueError.

        With asof_config.coerce_time_columns, a non-ordered side is replaced via _coerce_asof_time_column.
        Returns both sides and the config, whose number tolerance is floored on two integer columns.
        """
        sides = {"left": left_data, "right": right_data}
        cols = {"left": asof_config.left_time_column, "right": asof_config.right_time_column}
        sems: dict[str, ColumnSemantics] = {}
        for side in ("left", "right"):
            column = cols[side]
            sem = self._column_semantics(sides[side], column)
            if not sem.is_ordered:
                if not asof_config.coerce_time_columns:
                    raise TimeValueError(
                        f"As-of {side} time column '{column}' must be datetime, numeric, or timedelta, "
                        f"but is a non-ordered (e.g. string/object) dtype; cast it before joining. "
                        f"Set coerce_time_columns=True to opt in to ISO-8601 string coercion."
                    )
                sides[side] = self._coerce_asof_time_column(sides[side], column)
                sem = self._column_semantics(sides[side], column)
            sems[side] = sem
        left_kind, right_kind = sems["left"].kind, sems["right"].kind
        if left_kind is not None and right_kind is not None and left_kind != right_kind:
            raise TimeValueError(
                f"As-of time columns '{cols['left']}' ({left_kind}) and '{cols['right']}' ({right_kind}) "
                f"differ in kind; cast them to the same kind before joining."
            )
        ComparisonContract(required=frozenset()).require_compatible(
            sems["left"], sems["right"], cols["left"], cols["right"]
        )
        self._validate_asof_tolerance(left_kind or right_kind, asof_config, cols["left"], cols["right"])
        tolerance = asof_config.tolerance
        if (
            sems["left"].is_integer
            and sems["right"].is_integer
            and tolerance is not None
            and not isinstance(tolerance, timedelta)
        ):
            asof_config = dataclasses.replace(asof_config, tolerance=min(math.floor(tolerance), _MAX_INT64))
        return sides["left"], sides["right"], asof_config

    @staticmethod
    def _validate_asof_tolerance(kind: str | None, asof_config: AsOfJoinConfig, left_col: str, right_col: str) -> None:
        tolerance = asof_config.tolerance
        if tolerance is None or kind is None:
            return
        if kind == "time":
            raise TimeValueError(
                f"As-of time columns '{left_col}' and '{right_col}' are time columns; "
                f"a tolerance needs numeric, date, timestamp or duration time columns."
            )
        if kind == "numeric" and isinstance(tolerance, timedelta):
            raise TimeValueError(
                f"As-of time columns '{left_col}' and '{right_col}' are numeric; pass the tolerance as a number "
                f"in the columns' unit, not a timedelta."
            )
        if kind != "numeric" and not isinstance(tolerance, timedelta):
            raise TimeValueError(
                f"As-of time columns '{left_col}' and '{right_col}' are {kind} columns; "
                f"pass the tolerance as a timedelta, not a number."
            )

    def get_column_names(self, data: Any) -> list[str] | None:
        """Column names of the data, or None when the engine cannot tell (skips the missing-column check)."""
        return None

    def _check_asof_columns_present(self, left_data: Any, right_data: Any, asof_config: AsOfJoinConfig) -> None:
        for side, data, column in (
            ("left", left_data, asof_config.left_time_column),
            ("right", right_data, asof_config.right_time_column),
        ):
            names = self.get_column_names(data)
            if names is not None and column not in names:
                raise ValueError(f"As-of {side} time column '{column}' is missing; available columns: {sorted(names)}")

    def _column_semantics(self, data: Any, column: str) -> ColumnSemantics:
        """Observed semantics of a column, used by both as-of and equi-join validation.

        Opt-in hook (Option B, epic #518): the equi-join timezone guard only calls
        this when the engine sets ``provides_column_semantics = True``. An engine that
        opts in promises to expose its framework-native ColumnSemantics; the base raises
        NotImplementedError so a forgotten override fails loudly. Without the override,
        the as-of checks are skipped and ``coerce_time_columns`` raises.
        ``is_ordered`` follows the definition on ``ColumnSemantics``: quantity types only, never text.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement _column_semantics(data, column) "
            f"to support timezone/ordered validation for joins."
        )

    def _schema_maybe_temporal(self, data: Any, column: str) -> bool:
        """Schema-only guess: could this column be temporal? Default True (never rule out)."""
        return True

    def _coerce_asof_time_column(self, data: Any, column: str) -> Any:
        """Coerce an ISO-8601 string as-of time column to a temporal/numeric dtype.

        Engines override this with framework-native coercion that fails hard on
        unparseable values. The base implementation raises so engines without
        coercion support fail loudly.
        """
        raise ValueError(
            f"{self.__class__.__name__} does not support coerce_time_columns; "
            f"cannot coerce as-of time column '{column}'."
        )

    def _validate_equi_join_time_columns(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index
    ) -> None:
        """Guard that aligned equi-join key pairs are timezone compatible.

        Reuses the as-of ComparisonContract machinery: require_compatible no-ops unless
        BOTH key columns are temporal, so string/integer/mismatched-type keys are
        unaffected (narrow policy). The guard is opt-in (Option B, epic #518): it is
        skipped entirely unless the engine sets ``provides_column_semantics = True``, so a
        time-agnostic engine author is never forced to implement ``_column_semantics``.
        When opted in, ``_column_semantics`` is required; the base raises
        NotImplementedError if an opted-in engine forgot to implement it, and the guard
        then only fires an error for temporal-vs-temporal key pairs.
        """
        if not self.provides_column_semantics:
            return
        left_cols = list(left_index.index)
        right_cols = list(right_index.index)
        if len(left_cols) != len(right_cols):
            return
        contract = ComparisonContract(required=frozenset())
        # require_compatible only fires for temporal-vs-temporal pairs, so skip a pair as soon
        # as either side is known non-temporal (from schema, then from the left's semantics).
        for left_col, right_col in zip(left_cols, right_cols):
            if not self._schema_maybe_temporal(left_data, left_col):
                continue
            if not self._schema_maybe_temporal(right_data, right_col):
                continue
            left_sem = self._column_semantics(left_data, left_col)
            if not left_sem.is_temporal:
                continue
            right_sem = self._column_semantics(right_data, right_col)
            contract.require_compatible(left_sem, right_sem, left_col, right_col)

    _PUBLIC_MERGE_METHODS: ClassVar[dict[JoinType, str]] = {
        JoinType.INNER: "merge_inner",
        JoinType.LEFT: "merge_left",
        JoinType.RIGHT: "merge_right",
        JoinType.OUTER: "merge_full_outer",
        JoinType.APPEND: "merge_append",
        JoinType.UNION: "merge_union",
        JoinType.ASOF: "merge_asof",
    }

    def _reject_overridden_public_method(self, name: str) -> None:
        for klass in type(self).__mro__:
            if klass is not BaseMergeEngine and name in vars(klass):
                checks = "as-of checks" if name == "merge_asof" else "join checks"
                raise TypeError(
                    f"{klass.__name__} overrides {name}; implement _{name} instead ({name} runs the {checks} first)."
                )

    @final
    def merge(self, left_data: Any, right_data: Any, link: Link) -> Any:
        self.check_import()

        jointype = link.jointype
        left_index = link.left_index
        right_index = link.right_index

        asof_config = link.asof_config
        if jointype == JoinType.ASOF and asof_config is None:
            raise ValueError("ASOF join requires a Link carrying an asof_config.")
        name = self._PUBLIC_MERGE_METHODS.get(jointype)
        if name is None:
            raise ValueError(f"JoinType {jointype} is not yet implemented {self.__class__.__name__}")
        self._reject_overridden_public_method(name)
        if jointype == JoinType.ASOF and asof_config is not None:
            return self.merge_asof(left_data, right_data, left_index, right_index, asof_config)
        return getattr(self, name)(left_data, right_data, left_index, right_index)

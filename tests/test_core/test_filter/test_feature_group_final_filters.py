"""Tests that a FeatureGroup can control whether filters are applied inline vs. final.

``FeatureGroup.final_filters()`` controls post-calculation row elimination only.
Inline masking uses ``features.mask_engine`` to build boolean masks directly
inside ``calculate_feature()``. Row elimination and inline masking are
independent concerns.

The matrix of (FG final_filters, Engine final_filters, uses mask_engine) combinations:

  FG=False, Engine=True,  mask=yes -- test_inline_filter_without_custom_compute_framework
  FG=None,  Engine=True,  mask=no  -- test_final_filtering_eliminates_rows, case regular_default_fg
  FG=False, Engine=False, mask=yes -- test_fg_skip_with_inline_engine
  FG=True,  Engine=False, mask=no  -- test_final_filtering_eliminates_rows, case fg_overrides_inline_engine
  FG=True,  Engine=True,  mask=no  -- test_final_filtering_eliminates_rows, case fg_and_engine_agree
  FG=True,  Engine=True,  mask=no  -- test_final_filtering_eliminates_rows, case compatible_dtype
  FG=True,  Engine=True,  mask=yes -- test_inline_mask_with_final_elimination

Validation (filter column must be present when row elimination applies):
  FG=True,  drops filter column       -- test_filter_column_validation_raises, case fg_force_final_drops_column
  FG=None,  drops filter column       -- test_filter_column_validation_raises, case default_fg_drops_column
"""

from dataclasses import dataclass
from typing import Any, cast

import pytest
import pyarrow as pa
import pyarrow.compute as pc

from mloda.core.abstract_plugins.components.feature_set import eliminates_rows
from mloda.provider import BaseFilterEngine, ComputeFramework, FeatureGroup, FeatureSet, DataCreatorFeatureGroup
from mloda_plugins.compute_framework.base_implementations.pyarrow.pyarrow_filter_engine import PyArrowFilterEngine
from mloda.core.filter.single_filter import SingleFilter
from mloda.user import Feature, Features, GlobalFilter, ParallelizationMode
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.test_core.test_tooling import MlodaTestRunner, PARALLELIZATION_MODES_SYNC_THREADING


class InlineFilterEngine(PyArrowFilterEngine):
    """Filter engine that returns final_filters()=False, like an engine that filters at scan time."""

    @classmethod
    def final_filters(cls) -> bool:
        return False


class PyArrowTableInlineEngine(PyArrowTable):
    """PyArrowTable variant with an inline (non-final) filter engine."""

    @classmethod
    def filter_engine(cls) -> type[BaseFilterEngine]:
        return InlineFilterEngine


class InlineMaskViaFeatureGroup(DataCreatorFeatureGroup):
    """A FeatureGroup that handles filters inline instead of relying on final filtering.

    Uses the STANDARD PyArrowTable compute framework. No custom FilterEngine or
    ComputeFramework subclass is needed.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        """Signal that this FeatureGroup handles filters inline, not as a final step."""
        return False

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "B", "B"])
        status = pa.array(["active", "inactive", "active", "inactive"])
        value = pa.array([10, 20, 30, 40])

        assert features.mask_engine is not None
        engine = features.mask_engine
        mask = engine.equal(pa.table({"status": status}), "status", "active")
        masked_value = pc.if_else(mask, value, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_value[j].is_valid:
                    total += masked_value[j].as_py()
            result.append(total)

        return pa.table(
            {
                cls.get_class_name(): result,
                "status": status,
            }
        )


class RegularFeatureGroupForFilterTest(DataCreatorFeatureGroup):
    """A regular FeatureGroup that does NOT override final_filters().

    Filters should still be applied as a final step by the framework.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "status": ["active", "inactive", "active", "inactive"],
            }
        )


class InlineMaskOnInlineEngine(InlineMaskViaFeatureGroup):
    """FG says False, Engine says False. Both agree: skip final filtering.

    Reuses InlineMaskViaFeatureGroup's calculate_feature (inline masking) but
    runs on PyArrowTableInlineEngine whose filter engine also returns False.
    """

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTableInlineEngine}

    @classmethod
    def final_filters(cls) -> bool:
        return False


class ForceFinalOnInlineEngine(DataCreatorFeatureGroup):
    """FG says True, Engine says False. FG overrides: force row elimination.

    The filter engine on PyArrowTableInlineEngine returns final_filters()=False,
    but this FeatureGroup explicitly returns True, so the framework should apply
    final filtering and eliminate non-matching rows.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTableInlineEngine}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "status": ["active", "inactive", "active", "inactive"],
            }
        )


class ForceFinalOnFinalEngine(DataCreatorFeatureGroup):
    """FG says True, Engine says True. Both agree: apply final filtering.

    Both the FeatureGroup and the PyArrowTable filter engine agree that final
    filtering should be applied. Non-matching rows should be eliminated.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "status": ["active", "inactive", "active", "inactive"],
            }
        )


class InlineMaskWithFinalElimination(DataCreatorFeatureGroup):
    """FG uses mask engine inline for masking AND returns True for row elimination.

    Proves that inline masking and final row elimination are independent.
    The FeatureGroup uses ``features.mask_engine`` during ``calculate_feature()``
    to mask non-matching values before aggregation, then returns
    ``final_filters() = True`` so the framework also eliminates non-matching
    rows afterward.

    Data layout (3 active, 1 inactive across two regions):
        region: [A, A, A, B], status: [active, active, inactive, active]
        value:  [10, 5, 20, 30]

    With filter status=="active":
        Masked values:  [10, 5, None, 30]
        Region sums:    A=15, B=30
        Broadcast:      [15, 15, 15, 30]
        Row elimination: removes the inactive row -> [15, 15, 30]

    Without inline masking (raw + elimination only):
        Would be [10, 5, 30] (raw active values, no aggregation).

    The expected [15, 15, 30] is distinguishable from both the inline-only
    result [15, 15, 15, 30] and the elimination-only result [10, 5, 30].
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        region = pa.array(["A", "A", "A", "B"])
        status = pa.array(["active", "active", "inactive", "active"])
        value = pa.array([10, 5, 20, 30])

        assert features.mask_engine is not None
        engine = features.mask_engine
        mask = engine.equal(pa.table({"status": status}), "status", "active")
        masked_value = pc.if_else(mask, value, None)

        result = []
        for i in range(len(region)):
            region_i = region[i].as_py()
            total = 0
            for j in range(len(region)):
                if region[j].as_py() == region_i and masked_value[j].is_valid:
                    total += masked_value[j].as_py()
            result.append(total)

        return pa.table(
            {
                cls.get_class_name(): result,
                "status": status,
            }
        )


class DropsFilterColumnFeatureGroup(DataCreatorFeatureGroup):
    """FG returns final_filters()=True but drops the filter column from its output.

    This violates the overlap contract: row elimination needs the filter column
    to decide which rows to remove. The framework should raise a clear error.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                # "status" intentionally omitted
            }
        )


class DefaultFGDropsFilterColumn(DataCreatorFeatureGroup):
    """FG does NOT override final_filters() (defaults to None) but drops the filter column.

    The engine (PyArrowFilterEngine) returns True, so the framework applies
    row elimination. The missing column should be caught by the validation.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                # "status" intentionally omitted
            }
        )


class MutatesFilterColumnToInt(DataCreatorFeatureGroup):
    """FG returns final_filters()=True but changes filter column from string to int.

    The filter expects status=="active" (string comparison), but the FeatureGroup
    maps the column to integers. The dtype mismatch should be detected.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "status": [1, 0, 1, 0],
            }
        )


class MutatesFilterColumnToString(DataCreatorFeatureGroup):
    """FG returns final_filters()=True but changes filter column from numeric to string.

    The filter expects price >= 10 (numeric comparison), but the FeatureGroup
    maps the column to strings. The dtype mismatch should be detected.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "price"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "price": ["ten", "twenty", "thirty", "forty"],
            }
        )


class DefaultFGMutatesFilterColumnToInt(DataCreatorFeatureGroup):
    """FG does NOT override final_filters() but mutates filter column dtype.

    The engine fallback path applies row elimination. The dtype mismatch should
    be caught on this path too.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "status": [1, 0, 1, 0],
            }
        )


class CompatibleDtypeFeatureGroup(DataCreatorFeatureGroup):
    """FG returns final_filters()=True with a column dtype that differs from the filter value's.

    The filter compares against a Python ``str``, whose natural Arrow type is
    ``string``; the column is ``large_string``. The two are different Arrow types,
    so validation has a real difference to accept rather than the trivially equal
    case ``ForceFinalOnFinalEngine`` already covers, and elimination still has to
    work across the difference.

    The negative direction is covered by ``MutatesFilterColumnToInt`` and
    ``DefaultFGMutatesFilterColumnToInt``.
    """

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {cls.get_class_name(), "status"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}

    @classmethod
    def final_filters(cls) -> bool:
        return True

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table(
            {
                cls.get_class_name(): [10, 20, 30, 40],
                "status": ["active", "inactive", "active", "inactive"],
            },
            schema=pa.schema(
                [
                    pa.field(cls.get_class_name(), pa.int64()),
                    pa.field("status", pa.large_string()),
                ]
            ),
        )


@dataclass(frozen=True)
class FinalEliminationCase:
    case_id: str
    feature_group: type[FeatureGroup]
    compute_framework: type[ComputeFramework]


FINAL_ELIMINATION_CASES: list[FinalEliminationCase] = [
    FinalEliminationCase("regular_default_fg", RegularFeatureGroupForFilterTest, PyArrowTable),
    FinalEliminationCase("fg_overrides_inline_engine", ForceFinalOnInlineEngine, PyArrowTableInlineEngine),
    FinalEliminationCase("fg_and_engine_agree", ForceFinalOnFinalEngine, PyArrowTable),
    FinalEliminationCase("compatible_dtype", CompatibleDtypeFeatureGroup, PyArrowTable),
]

MISSING_FILTER_COLUMN = "missing filter column.*status.*bug in the FeatureGroup"
STRING_FILTER_ON_NON_STRING = "expects string comparison but column has type"


@dataclass(frozen=True)
class FilterColumnValidationCase:
    case_id: str
    feature_group: type[FeatureGroup]
    match: str


FILTER_COLUMN_VALIDATION_CASES: list[FilterColumnValidationCase] = [
    FilterColumnValidationCase("fg_force_final_drops_column", DropsFilterColumnFeatureGroup, MISSING_FILTER_COLUMN),
    FilterColumnValidationCase("default_fg_drops_column", DefaultFGDropsFilterColumn, MISSING_FILTER_COLUMN),
    FilterColumnValidationCase("fg_force_final_dtype_mismatch", MutatesFilterColumnToInt, STRING_FILTER_ON_NON_STRING),
    FilterColumnValidationCase(
        "default_fg_dtype_mismatch", DefaultFGMutatesFilterColumnToInt, STRING_FILTER_ON_NON_STRING
    ),
]


def test_compatible_dtype_case_differs_from_the_agreement_case() -> None:
    """The compatible-dtype case must carry a real dtype difference to be worth running.

    It was byte-identical to ``ForceFinalOnFinalEngine`` apart from its name, so it
    re-ran an already covered path and validation had nothing to accept.
    """
    agree = ForceFinalOnFinalEngine.calculate_feature(None, cast(FeatureSet, None))
    compatible = CompatibleDtypeFeatureGroup.calculate_feature(None, cast(FeatureSet, None))

    agree_status = agree.schema.field("status").type
    compatible_status = compatible.schema.field("status").type

    assert agree_status != compatible_status, "compatible_dtype must not repeat the agreement case's dtype"
    # Different Arrow types, but both still classify as string, so a string filter
    # value is compatible with either and the case is a positive one.
    assert ComputeFramework._is_string_dtype(str(agree_status).lower())
    assert ComputeFramework._is_string_dtype(str(compatible_status).lower())


@PARALLELIZATION_MODES_SYNC_THREADING
class TestFeatureGroupFinalFilters:
    """Tests that FeatureGroup.final_filters() controls inline vs. final filter application."""

    def test_inline_filter_without_custom_compute_framework(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """A FeatureGroup with final_filters() returning False should handle filters inline.

        InlineMaskViaFeatureGroup overrides final_filters() -> False, meaning the
        framework should NOT apply filters as a final step. Instead, the FeatureGroup
        uses features.mask_engine in calculate_feature() to build a mask directly.

        The inline mask zeros out inactive rows, sums by region, and broadcasts
        back: [10, 10, 30, 30].

        The status column should NOT be eliminated by final filtering because the
        FeatureGroup declared final_filters() -> False.
        """
        feature_name = "InlineMaskViaFeatureGroup"

        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        global_filter = GlobalFilter()
        global_filter.add_filter("status", "equal", {"value": "active"})

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
            global_filter=global_filter,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [10, 10, 30, 30]

    @pytest.mark.parametrize("case", FINAL_ELIMINATION_CASES, ids=[case.case_id for case in FINAL_ELIMINATION_CASES])
    def test_final_filtering_eliminates_rows(
        self, case: FinalEliminationCase, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """Every route into row elimination drops the inactive rows; each case is documented on its FeatureGroup."""
        feature_name = case.feature_group.get_class_name()

        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        global_filter = GlobalFilter()
        global_filter.add_filter("status", "equal", {"value": "active"})

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[case.compute_framework],
            parallelization_modes=modes,
            flight_server=flight_server,
            global_filter=global_filter,
        )

        for res in result.results:
            data = res.to_pydict()
            assert data[feature_name] == [10, 30]

    def test_mixed_final_and_inline_filters_in_same_run(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """Both inline and final filter modes should work correctly in the same run_all() call.

        When requesting InlineMaskViaFeatureGroup (final_filters() -> False) and
        RegularFeatureGroupForFilterTest (default final_filters() -> True) together
        with a single GlobalFilter status=="active":

        - InlineMaskViaFeatureGroup handles filtering inline via features.mask_engine,
          preserving all 4 rows with masked aggregation: [10, 10, 30, 30].
        - RegularFeatureGroupForFilterTest relies on the framework's final filtering,
          which eliminates non-matching rows: [10, 30].

        This proves both filter modes operate independently and correctly within the
        same API call.
        """
        inline_feature_name = "InlineMaskViaFeatureGroup"
        final_feature_name = "RegularFeatureGroupForFilterTest"

        features = Features(
            [
                Feature(name=inline_feature_name, initial_requested_data=True),
                Feature(name=final_feature_name, initial_requested_data=True),
            ]
        )

        global_filter = GlobalFilter()
        global_filter.add_filter("status", "equal", {"value": "active"})

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
            global_filter=global_filter,
        )

        results_by_feature = {}
        for res in result.results:
            data = res.to_pydict()
            if inline_feature_name in data:
                results_by_feature[inline_feature_name] = data[inline_feature_name]
            if final_feature_name in data:
                results_by_feature[final_feature_name] = data[final_feature_name]

        # Inline FeatureGroup preserves all 4 rows with masked aggregation
        assert results_by_feature[inline_feature_name] == [10, 10, 30, 30]
        # Regular FeatureGroup has non-matching rows eliminated by final filtering
        assert results_by_feature[final_feature_name] == [10, 30]

    def test_fg_skip_with_inline_engine(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """FG=False, Engine=False. Both agree to skip final filtering. Rows preserved.

        InlineMaskOnInlineEngine inherits inline masking from InlineMaskViaFeatureGroup
        and runs on PyArrowTableInlineEngine (whose filter engine also returns
        final_filters()=False). Since both the FeatureGroup and the engine agree that
        final filtering should be skipped, the inline mask logic preserves all 4 rows
        with masked aggregation: [10, 10, 30, 30].
        """
        feature_name = "InlineMaskOnInlineEngine"

        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        global_filter = GlobalFilter()
        global_filter.add_filter("status", "equal", {"value": "active"})

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTableInlineEngine],
            parallelization_modes=modes,
            flight_server=flight_server,
            global_filter=global_filter,
        )

        for res in result.results:
            data = res.to_pydict()
            # Both FG and engine say skip: inline masking preserves all 4 rows
            assert data[feature_name] == [10, 10, 30, 30]

    def test_inline_mask_with_final_elimination(self, modes: set[ParallelizationMode], flight_server: Any) -> None:
        """FG=True, Engine=True, uses mask engine. Masking AND elimination are independent.

        InlineMaskWithFinalElimination uses features.mask_engine during calculation
        to mask inactive values before aggregation, AND returns final_filters()=True
        so the framework also eliminates non-matching rows afterward.

        Data: region=[A,A,A,B], status=[active,active,inactive,active], value=[10,5,20,30]
        After inline mask + region sum + broadcast: [15, 15, 15, 30]
        After row elimination (remove inactive):   [15, 15, 30]

        This result is distinguishable from:
        - inline only (no elimination):  [15, 15, 15, 30] (4 rows)
        - elimination only (no masking): [10, 5, 30] (raw active values)
        """
        feature_name = "InlineMaskWithFinalElimination"

        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        global_filter = GlobalFilter()
        global_filter.add_filter("status", "equal", {"value": "active"})

        result = MlodaTestRunner.run_api(
            features,
            compute_frameworks=[PyArrowTable],
            parallelization_modes=modes,
            flight_server=flight_server,
            global_filter=global_filter,
        )

        for res in result.results:
            data = res.to_pydict()
            # Inline masking changed values (15 not 10/5), elimination removed inactive row
            assert data[feature_name] == [15, 15, 30]

    @pytest.mark.parametrize(
        "case", FILTER_COLUMN_VALIDATION_CASES, ids=[case.case_id for case in FILTER_COLUMN_VALIDATION_CASES]
    )
    def test_filter_column_validation_raises(
        self, case: FilterColumnValidationCase, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """FG-override and engine-fallback paths both reject; the worker wraps the ValueError generically."""
        feature_name = case.feature_group.get_class_name()

        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        global_filter = GlobalFilter()
        global_filter.add_filter("status", "equal", {"value": "active"})

        with pytest.raises(Exception, match=case.match):
            MlodaTestRunner.run_api(
                features,
                compute_frameworks=[PyArrowTable],
                parallelization_modes=modes,
                flight_server=flight_server,
                global_filter=global_filter,
            )

    def test_numeric_filter_on_string_column_raises_error(
        self, modes: set[ParallelizationMode], flight_server: Any
    ) -> None:
        """FG=True, numeric filter on string column. Framework must raise ValueError.

        MutatesFilterColumnToString returns final_filters()=True but maps the
        "price" column from numbers to strings. The filter expects
        price >= 10 (numeric), so the dtype mismatch should be detected.
        """
        feature_name = "MutatesFilterColumnToString"

        features = Features([Feature(name=feature_name, initial_requested_data=True)])

        global_filter = GlobalFilter()
        global_filter.add_filter("price", "min", {"min": 10})

        with pytest.raises(Exception, match="expects numeric comparison but column has type"):
            MlodaTestRunner.run_api(
                features,
                compute_frameworks=[PyArrowTable],
                parallelization_modes=modes,
                flight_server=flight_server,
                global_filter=global_filter,
            )


class _GroupFinalTrue:
    @classmethod
    def final_filters(cls) -> bool:
        return True


class _GroupFinalFalse:
    @classmethod
    def final_filters(cls) -> bool:
        return False


class _GroupFinalNone:
    @classmethod
    def final_filters(cls) -> bool | None:
        return None


class _EngineFinalTrue(BaseFilterEngine):
    @classmethod
    def final_filters(cls) -> bool:
        return True


class _EngineRaises(BaseFilterEngine):
    @classmethod
    def final_filters(cls) -> bool:
        raise NotImplementedError


class _EngineCtorRaises(BaseFilterEngine):
    def __init__(self) -> None:
        raise NotImplementedError


class _EngineFinalNone:
    """Duck-typed engine (no BaseFilterEngine base) so final_filters() may return None."""

    @classmethod
    def final_filters(cls) -> bool | None:
        return None


def _engine_getter(engine: Any) -> Any:
    return lambda: engine


def _raising_engine_getter() -> Any:
    raise NotImplementedError


def _feature_set(filter_name: str | None) -> FeatureSet:
    feature_set = FeatureSet([Feature("fg_col")])
    if filter_name is not None:
        feature_set.filters = {SingleFilter(Feature(filter_name), "min", {"value": 2})}
    return feature_set


# group, engine, filter column, expected
_ELIMINATION_CASES = [
    pytest.param(_GroupFinalTrue, InlineFilterEngine, "fg_col", True, id="group_true_beats_engine_false"),
    pytest.param(_GroupFinalFalse, _EngineFinalTrue, "fg_col", False, id="group_false_beats_engine_true"),
    pytest.param(_GroupFinalNone, _EngineFinalTrue, "fg_col", True, id="group_none_engine_true"),
    pytest.param(_GroupFinalNone, InlineFilterEngine, "fg_col", False, id="group_none_engine_false"),
    pytest.param(_GroupFinalNone, _EngineRaises, "fg_col", False, id="group_none_engine_final_filters_raises"),
    pytest.param(_GroupFinalTrue, _EngineFinalTrue, "other_col", False, id="filter_not_applicable"),
    pytest.param(_GroupFinalTrue, _EngineFinalTrue, None, False, id="no_filters"),
]


class TestEliminatesRows:
    @pytest.mark.parametrize(("group", "engine", "filter_name", "expected"), _ELIMINATION_CASES)
    def test_helper_answers_from_group_engine_and_applicable_filters(
        self, group: Any, engine: Any, filter_name: str | None, expected: bool
    ) -> None:
        assert eliminates_rows(group, _engine_getter(engine), _feature_set(filter_name)) is expected

    def test_helper_is_false_when_the_engine_getter_raises(self) -> None:
        assert eliminates_rows(_GroupFinalNone, _raising_engine_getter, _feature_set("fg_col")) is False

    @pytest.mark.parametrize(
        ("group", "engine", "expected"),
        [
            (_GroupFinalTrue, InlineFilterEngine, True),
            (_GroupFinalFalse, _EngineFinalTrue, False),
            (_GroupFinalNone, _EngineFinalTrue, True),
            (_GroupFinalNone, InlineFilterEngine, False),
            (_GroupFinalNone, _EngineRaises, False),
        ],
    )
    def test_filters_reapplied_keeps_its_answers(self, group: Any, engine: Any, expected: bool) -> None:
        feature_set = _feature_set("fg_col")
        feature_set.filter_engine = engine

        assert feature_set.filters_reapplied(group) is expected

    # Main's answers: the group's preference is read first and the engine only when the group has none.
    @pytest.mark.parametrize(
        ("group", "engine", "expected"),
        [
            (_GroupFinalTrue, _EngineFinalTrue, True),
            (_GroupFinalTrue, InlineFilterEngine, True),
            (_GroupFinalTrue, _EngineRaises, True),
            (_GroupFinalTrue, _EngineCtorRaises, True),
            (_GroupFinalFalse, _EngineFinalTrue, False),
            (_GroupFinalFalse, InlineFilterEngine, False),
            (_GroupFinalFalse, _EngineRaises, False),
            (_GroupFinalFalse, _EngineCtorRaises, False),
            (_GroupFinalNone, _EngineFinalTrue, True),
            (_GroupFinalNone, _EngineFinalNone, True),
            (_GroupFinalNone, InlineFilterEngine, False),
            (_GroupFinalNone, _EngineRaises, False),
            (_GroupFinalNone, _EngineCtorRaises, False),
            (None, _EngineFinalTrue, True),
            (None, InlineFilterEngine, False),
            (None, _EngineRaises, False),
            (None, _EngineCtorRaises, False),
        ],
    )
    def test_filters_reapplied_reads_the_group_before_the_engine_as_main_does(
        self, group: Any, engine: Any, expected: bool
    ) -> None:
        feature_set = _feature_set("fg_col")
        feature_set.filter_engine = engine

        assert feature_set.filters_reapplied(group) is expected

    @pytest.mark.parametrize("group", [_GroupFinalTrue, _GroupFinalFalse, _GroupFinalNone, None])
    def test_filters_reapplied_is_false_without_a_filter_engine(self, group: Any) -> None:
        feature_set = _feature_set("fg_col")
        feature_set.filter_engine = None  # type: ignore[assignment]

        assert feature_set.filters_reapplied(group) is False

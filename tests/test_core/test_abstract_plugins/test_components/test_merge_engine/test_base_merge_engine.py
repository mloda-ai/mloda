from datetime import timedelta
from uuid import UUID
import uuid
import pytest
import numpy as np
import pandas as pd
import pandas.testing as pdt
from typing import Any
from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics, TimeValueError
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.provider import FeatureGroup
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.provider import FeatureSet
from mloda.user import Index
from mloda.provider import BaseMergeEngine
from mloda.provider import DataCreatorFeatureGroup
from mloda.user import JoinType, Link, JoinSpec
from mloda.user import Options
from mloda.user import PluginCollector
from mloda.user import mloda
from mloda.provider import DefaultOptionKeys
from mloda._testing.compute_framework.merge_suite import make_merge_link


class AppendMergeTestFeature(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {f"{cls.get_class_name()}{i}" for i in range(0, 99)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        feature_name = features.get_all_names()

        # We check that this feature is alone. It is only for the design of the test.
        if len(feature_name) != 1:
            raise ValueError(f"Test Failed: {feature_name}")
        else:
            single_feature_name = feature_name[0]
        return {single_feature_name: [f"{single_feature_name}_value"]}


class SecondAppendMergeTestFeature(AppendMergeTestFeature):
    pass


class GroupedAppendMergeTestFeature(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        def add_run_id(some_uuid: UUID, right: int = 0) -> tuple[str]:
            return (f"{some_uuid}{str(cnt + right)}",)

        run_uuid = uuid.uuid4()

        source_features = options.get(DefaultOptionKeys.in_features)
        left_links_cls = options.get("left_link_cls")
        right_links_cls = options.get("right_link_cls")
        features = set()

        for cnt, value in enumerate(source_features):
            _link = None
            if cnt < len(source_features) - 1:
                _link = Link.append(
                    JoinSpec(left_links_cls, Index(add_run_id(run_uuid))),
                    JoinSpec(right_links_cls, Index(add_run_id(run_uuid, 1))),
                )

            features.add(
                Feature(
                    name=value,
                    link=_link,
                    index=Index(add_run_id(run_uuid)),
                    options={"Arbritrary options": add_run_id(run_uuid)},
                )
            )
        return features

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = data.apply(lambda row: "".join(filter(lambda x: pd.notna(x), row)), axis=1)
        data = data[[cls.get_class_name()]]
        return data


class Call2GroupedAppendMergeTestFeature(FeatureGroup):
    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        iteration = options.get("iteration")

        features = frozenset({f"AppendMergeTestFeature{i}" for i in range(iteration)})
        feature = Feature(
            name=GroupedAppendMergeTestFeature.get_class_name(),
            index=Index((GroupedAppendMergeTestFeature.get_class_name(),)),
            options={
                DefaultOptionKeys.in_features: features,
                "left_link_cls": AppendMergeTestFeature,
                "right_link_cls": AppendMergeTestFeature,
            },
        )

        features2 = frozenset({f"SecondAppendMergeTestFeature{i}" for i in range(iteration)})
        feature2 = Feature(
            name=GroupedAppendMergeTestFeature.get_class_name(),
            index=Index((f"{GroupedAppendMergeTestFeature.get_class_name()}2",)),
            options={
                DefaultOptionKeys.in_features: features2,
                "left_link_cls": SecondAppendMergeTestFeature,
                "right_link_cls": SecondAppendMergeTestFeature,
            },
        )

        return {feature, feature2}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        data[cls.get_class_name()] = data.apply(lambda row: "".join(filter(lambda x: pd.notna(x), row)), axis=1)
        return data


_PUBLIC_BY_JOIN_TYPE = {
    JoinType.INNER: "merge_inner",
    JoinType.LEFT: "merge_left",
    JoinType.RIGHT: "merge_right",
    JoinType.OUTER: "merge_full_outer",
    JoinType.APPEND: "merge_append",
    JoinType.UNION: "merge_union",
    JoinType.ASOF: "merge_asof",
}


class _RecordingEngine(BaseMergeEngine):
    """Opted in; left reports tz-aware, right tz-naive; every hook records its name."""

    provides_column_semantics = True

    def __init__(self) -> None:
        super().__init__()
        self.reached: list[str] = []

    def _column_semantics(self, data: Any, column: str) -> ColumnSemantics:
        return ColumnSemantics(is_ordered=True, is_temporal=True, is_tz_aware=(data == "left"))

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        self.reached.append("_merge_inner")

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        self.reached.append("_merge_left")

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        self.reached.append("_merge_right")

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        self.reached.append("_merge_full_outer")

    def _merge_append(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        self.reached.append("_merge_append")

    def _merge_union(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        self.reached.append("_merge_union")


class TestBaseMergeEngine:
    def test_prep_append(self) -> None:
        feature_list: list[str | Feature] = ["AppendMergeTestFeature1"]

        result = mloda.run_all(
            feature_list,
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups({AppendMergeTestFeature}),
        )
        assert len(result) == 1

    def test_dependent_append_multiple_features_v1(self) -> None:
        iteration = 5
        features = frozenset({f"AppendMergeTestFeature{i}" for i in range(iteration)})

        feature = Feature(
            name=GroupedAppendMergeTestFeature.get_class_name(),
            options={
                DefaultOptionKeys.in_features: features,
                "left_link_cls": AppendMergeTestFeature,
                "right_link_cls": AppendMergeTestFeature,
            },
        )

        result = mloda.run_all(
            [feature],
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {GroupedAppendMergeTestFeature, AppendMergeTestFeature}
            ),
        )
        assert len(result) == 1

        data = {
            GroupedAppendMergeTestFeature.get_class_name(): [
                f"{AppendMergeTestFeature.get_class_name()}{i}_value" for i in range(iteration)
            ]
        }
        expected_df = pd.DataFrame(data)
        expected_df = expected_df.sort_values("GroupedAppendMergeTestFeature").set_index(
            "GroupedAppendMergeTestFeature"
        )

        for res in result:
            res = res.sort_values("GroupedAppendMergeTestFeature").set_index("GroupedAppendMergeTestFeature")
            pdt.assert_frame_equal(res, expected_df)

    def test_dependent_append_multiple_features_v2(self) -> None:
        iteration = 5

        feature_name = GroupedAppendMergeTestFeature.get_class_name()

        features = frozenset({f"AppendMergeTestFeature{i}" for i in range(iteration)})
        feature = Feature(
            name=feature_name,
            options={
                DefaultOptionKeys.in_features: features,
                "left_link_cls": AppendMergeTestFeature,
                "right_link_cls": AppendMergeTestFeature,
            },
        )

        features2 = frozenset({f"SecondAppendMergeTestFeature{i}" for i in range(iteration)})
        feature2 = Feature(
            name=feature_name,
            options={
                DefaultOptionKeys.in_features: features2,
                "left_link_cls": SecondAppendMergeTestFeature,
                "right_link_cls": SecondAppendMergeTestFeature,
            },
        )

        result = mloda.run_all(
            [feature, feature2],
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {GroupedAppendMergeTestFeature, AppendMergeTestFeature, SecondAppendMergeTestFeature}
            ),
        )

        for res in result:
            assert len(res) == 5

    def test_merge_asof_default_raises_value_error(self) -> None:
        """A bare BaseMergeEngine subclass must raise ValueError mentioning 'asof' for merge_asof."""
        from mloda.user import JoinType
        from mloda.core.abstract_plugins.components.link import AsOfJoinConfig

        class BareMergeEngine(BaseMergeEngine):
            pass

        class NoColumnsEngine(BaseMergeEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return list(data)

        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t")

        with pytest.raises(ValueError, match="asof"):
            BareMergeEngine().merge_asof(None, None, idx, idx, cfg)
        with pytest.raises(ValueError, match="asof is not yet implemented"):
            NoColumnsEngine().merge_asof({"x": 1}, {"x": 1}, idx, idx, cfg)

        # Sanity: JoinType.ASOF must exist for the dispatch tests below.
        assert JoinType.ASOF.value == "asof"

    @pytest.mark.parametrize("tolerance", [None, 5, timedelta(seconds=5)])
    def test_merge_asof_default_raises_value_error_via_merge(self, tolerance: Any) -> None:
        """merge() on an engine without _merge_asof or _column_semantics raises the 'not yet implemented' ValueError."""

        class BareMergeEngine(BaseMergeEngine):
            pass

        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=tolerance)

        with pytest.raises(ValueError, match="asof is not yet implemented"):
            BareMergeEngine().merge(None, None, make_merge_link(JoinType.ASOF, idx, idx, cfg))

    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5)])
    def test_merge_asof_override_without_column_semantics_joins_via_merge(self, tolerance: Any) -> None:
        """Without _column_semantics merge_asof skips the kind and tolerance checks but runs the missing-column check."""

        class NoSemanticsEngine(BaseMergeEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return list(data)

            def _merge_asof(
                self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
            ) -> Any:
                return "joined"

        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance)
        link = make_merge_link(JoinType.ASOF, idx, idx, cfg)

        assert NoSemanticsEngine().merge({"lt": 1}, {"rt": 1}, link) == "joined"
        with pytest.raises(ValueError, match="As-of left time column 'lt' is missing"):
            NoSemanticsEngine().merge({"x": 1}, {"rt": 1}, link)

    @pytest.mark.parametrize("entry", ["merge", "merge_asof"])
    def test_merge_asof_override_without_column_semantics_rejects_coerce(self, entry: str) -> None:
        reached: list[Any] = []

        class NoSemanticsEngine(BaseMergeEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return list(data)

            def _merge_asof(
                self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
            ) -> Any:
                reached.append(1)
                return "joined"

        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", coerce_time_columns=True)
        link = make_merge_link(JoinType.ASOF, idx, idx, cfg)

        with pytest.raises(ValueError) as excinfo:
            if entry == "merge":
                NoSemanticsEngine().merge({"lt": 1}, {"rt": 1}, link)
            else:
                NoSemanticsEngine().merge_asof({"lt": 1}, {"rt": 1}, idx, idx, cfg)
        assert str(excinfo.value) == (
            "NoSemanticsEngine does not support coerce_time_columns; cannot coerce as-of time column 'lt'."
        )
        assert reached == []

    def test_merge_asof_link_without_config_raises_value_error(self) -> None:
        """An ASOF-jointype Link whose asof_config is None must raise ValueError mentioning 'asof_config'."""
        from mloda.user import JoinType

        class BareMergeEngine(BaseMergeEngine):
            pass

        engine = BareMergeEngine()
        idx = Index(("k",))
        link = make_merge_link(JoinType.ASOF, idx, idx)

        with pytest.raises(ValueError, match="asof_config"):
            engine.merge(None, None, link)

    def test_merge_non_asof_dispatches_via_link(self) -> None:
        """A non-ASOF Link dispatches to the matching leaf hook (INNER -> _merge_inner)."""
        from mloda.user import JoinType
        from mloda.core.abstract_plugins.components.index.index import Index as CoreIndex

        sentinel = object()

        class NonAsofMergeEngine(BaseMergeEngine):
            def _column_semantics(self, data: Any, column: str) -> ColumnSemantics:
                return ColumnSemantics(is_ordered=True, is_temporal=False, is_tz_aware=False)

            def _merge_inner(
                self, left_data: Any, right_data: Any, left_index: CoreIndex, right_index: CoreIndex
            ) -> Any:
                return sentinel

        engine = NonAsofMergeEngine()
        idx = CoreIndex(("id",))

        result = engine.merge(None, None, make_merge_link(JoinType.INNER, idx, idx))
        assert result is sentinel

    def test_merge_asof_dispatches_to_underscore_merge_asof(self) -> None:
        """merge() with a real ASOF Link (carrying asof_config) dispatches to _merge_asof."""
        sentinel = object()

        class DispatchMergeEngine(BaseMergeEngine):
            def _column_semantics(self, data: Any, column: str) -> ColumnSemantics:
                return ColumnSemantics(is_ordered=True, is_temporal=False, kind="numeric")

            def _merge_asof(
                self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
            ) -> Any:
                return sentinel

        engine = DispatchMergeEngine()
        link = Link.asof(
            JoinSpec(AppendMergeTestFeature, "k"),
            JoinSpec(SecondAppendMergeTestFeature, "k"),
            left_time_column="t",
            right_time_column="t",
        )

        result = engine.merge(None, None, link)
        assert result is sentinel

    @pytest.mark.parametrize("where", ["class", "ancestor"])
    @pytest.mark.parametrize("join_type, method", list(_PUBLIC_BY_JOIN_TYPE.items()))
    def test_public_join_override_raises_type_error(self, where: str, join_type: JoinType, method: str) -> None:
        """An engine defining a public join method (itself or an ancestor below the base) is rejected on that join."""

        def joined(self: Any, *args: Any) -> Any:
            return "joined"

        OverridingEngine = type("OverridingEngine", (BaseMergeEngine,), {method: joined})
        ChildEngine = type("ChildEngine", (OverridingEngine,), {})

        engine_cls = OverridingEngine if where == "class" else ChildEngine
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt") if join_type == JoinType.ASOF else None
        link = make_merge_link(join_type, idx, idx, cfg)

        with pytest.raises(TypeError, match=rf"OverridingEngine overrides {method}; implement _{method} instead"):
            engine_cls().merge({"lt": 1}, {"rt": 1}, link)

    @pytest.mark.parametrize(
        "join_type, method", [(jt, m) for jt, m in _PUBLIC_BY_JOIN_TYPE.items() if jt != JoinType.ASOF]
    )
    def test_merge_dispatches_each_non_asof_join_type_to_its_hook(self, join_type: JoinType, method: str) -> None:
        engine = _RecordingEngine()
        idx = Index(("k",))
        engine.merge("left", "left", make_merge_link(join_type, idx, idx))
        assert engine.reached == [f"_{method}"]

    @pytest.mark.parametrize("method", ["merge_inner", "merge_left", "merge_right", "merge_full_outer"])
    def test_direct_equi_call_with_failing_check_never_reaches_hook(self, method: str) -> None:
        engine = _RecordingEngine()
        with pytest.raises(ValueError, match="Left and right index lengths must match for join"):
            getattr(engine, method)("left", "right", Index(("a", "b")), Index(("k",)))
        with pytest.raises(TimeValueError, match=r"(?i)time[ -]?zone"):
            getattr(engine, method)("left", "right", Index(("k",)), Index(("k",)))
        assert engine.reached == []

    @pytest.mark.parametrize("method", ["merge_append", "merge_union"])
    def test_direct_append_union_with_mismatched_lengths_reaches_hook(self, method: str) -> None:
        engine = _RecordingEngine()
        getattr(engine, method)("left", "right", Index(("a", "b")), Index(("k",)))
        assert engine.reached == [f"_{method}"]

    @pytest.mark.parametrize(
        "method, name",
        [
            ("merge_inner", "inner"),
            ("merge_left", "left"),
            ("merge_right", "right"),
            ("merge_full_outer", "full outer"),
            ("merge_append", "append"),
            ("merge_union", "union"),
        ],
    )
    def test_bare_engine_direct_call_raises_not_implemented(self, method: str, name: str) -> None:
        idx = Index(("k",))
        with pytest.raises(ValueError, match=f"JoinType {name} is not yet implemented"):
            getattr(BaseMergeEngine(), method)(None, None, idx, idx)

    def test_equi_join_guard_skipped_without_opt_in(self) -> None:
        """Burden reduction (Option B, epic #518): a subclass overriding ONLY merge_inner,
        without opting in (no ``provides_column_semantics``) and without implementing
        ``_column_semantics``, must run an INNER equi-join WITHOUT raising and return the
        merge_inner result. The cross-side timezone guard is skipped entirely so a
        time-agnostic engine author is never forced to implement ``_column_semantics``.

        Real (non-None) small data and a single-column Index drive the equi-join path.
        """
        from mloda.user import JoinType

        class OnlyInnerMergeEngine(BaseMergeEngine):
            def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
                return left_data

        engine = OnlyInnerMergeEngine()
        idx = Index(("k",))
        left = pd.DataFrame({"k": [1, 2], "v": [10, 20]})
        right = pd.DataFrame({"k": [1, 3], "w": [30, 40]})
        link = make_merge_link(JoinType.INNER, idx, idx)

        result = engine.merge(left, right, link)
        pdt.assert_frame_equal(result, left)

    def test_column_semantics_required_when_opted_in(self) -> None:
        """Opt-in fail-loud (Option B, epic #518): an engine that OPTS IN via
        ``provides_column_semantics = True`` but does NOT override ``_column_semantics`` must
        raise ``NotImplementedError`` naming ``_column_semantics`` on an INNER equi-join.

        Opting in is a promise to expose framework-native ColumnSemantics; the base hook
        still raises so the promise is enforced. Engines that do NOT opt in skip the guard
        (see ``test_equi_join_guard_skipped_without_opt_in``).
        """
        from mloda.user import JoinType

        class OptedInMergeEngine(BaseMergeEngine):
            provides_column_semantics = True

            def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
                return left_data

        engine = OptedInMergeEngine()
        idx = Index(("k",))
        left = pd.DataFrame({"k": [1, 2], "v": [10, 20]})
        right = pd.DataFrame({"k": [1, 3], "w": [30, 40]})
        link = make_merge_link(JoinType.INNER, idx, idx)

        with pytest.raises(NotImplementedError, match=r"_column_semantics"):
            engine.merge(left, right, link)

    def test_temporal_equi_join_enforces_tz_guard_when_opted_in(self) -> None:
        """An engine that opts in AND implements ``_column_semantics`` still ENFORCES the
        cross-side guard: a tz-aware vs tz-naive temporal key pair must raise a ValueError
        mentioning timezone on an INNER equi-join. Opt-in does not weaken the guard for
        engines that do provide semantics.
        """
        from mloda.user import JoinType

        class TemporalMergeEngine(BaseMergeEngine):
            provides_column_semantics = True

            def _column_semantics(self, data: Any, column: str) -> ColumnSemantics:
                # left side reports tz-aware, right side reports tz-naive -> incompatible.
                return ColumnSemantics(
                    is_ordered=True,
                    is_temporal=True,
                    is_tz_aware=(data == "left"),
                )

            def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
                return left_data

        engine = TemporalMergeEngine()
        idx = Index(("k",))
        link = make_merge_link(JoinType.INNER, idx, idx)

        with pytest.raises(ValueError, match=r"(?i)time[ -]?zone"):
            engine.merge("left", "right", link)

    def test_dependent_append_multiple_features_v3(self) -> None:
        feature = Feature(
            name=Call2GroupedAppendMergeTestFeature.get_class_name(),
            options={
                "iteration": 3,
            },
        )

        link = Link.union(
            JoinSpec(GroupedAppendMergeTestFeature, Index(("GroupedAppendMergeTestFeature",))),
            JoinSpec(GroupedAppendMergeTestFeature, Index(("GroupedAppendMergeTestFeature2",))),
        )

        result = mloda.run_all(
            [feature],
            links={link},
            compute_frameworks=["PandasDataFrame"],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {
                    GroupedAppendMergeTestFeature,
                    AppendMergeTestFeature,
                    SecondAppendMergeTestFeature,
                    Call2GroupedAppendMergeTestFeature,
                }
            ),
        )
        for res in result:
            assert len(res) == 6
            assert res.columns == ["Call2GroupedAppendMergeTestFeature"]


_KINDS = ("numeric", "date", "timestamp", "duration", "time")
_NUMBER_ON_TEMPORAL = (
    "As-of time columns 'lt' and 'rt' are {kind} columns; pass the tolerance as a timedelta, not a number."
)
_TIMEDELTA_ON_NUMERIC = (
    "As-of time columns 'lt' and 'rt' are numeric; pass the tolerance as a number in the columns' unit, "
    "not a timedelta."
)
_SENTINEL = object()


def _sem(kind: Any, ordered: bool = True, is_integer: bool = False) -> ColumnSemantics:
    temporal = kind in ("date", "timestamp", "time")
    extra: dict[str, Any] = {"is_integer": True} if is_integer else {}
    return ColumnSemantics(is_ordered=ordered, is_temporal=temporal, kind=kind, **extra)


class _GateEngine(BaseMergeEngine):
    """Data is a dict of column name to ColumnSemantics; records every read and every _merge_asof call."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[str] = []
        self.reached: list[tuple[Any, Any]] = []
        self.configs: list[AsOfJoinConfig] = []

    def get_column_names(self, data: Any) -> list[str] | None:
        return list(data)

    def _column_semantics(self, data: Any, column: str) -> ColumnSemantics:
        self.reads.append(column)
        sem: ColumnSemantics = data[column]
        return sem

    def _coerce_asof_time_column(self, data: Any, column: str) -> Any:
        return {**data, column: _sem("timestamp")}

    def _merge_asof(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
    ) -> Any:
        self.reached.append((left_data, right_data))
        self.configs.append(asof_config)
        return _SENTINEL


def _run(
    engine: BaseMergeEngine,
    left_kind: str | None,
    right_kind: str | None,
    tolerance: Any = None,
    **cfg_kwargs: Any,
) -> Any:
    idx = Index(("k",))
    cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance, **cfg_kwargs)
    left = {"lt": _sem(left_kind)}
    right = {"rt": _sem(right_kind)}
    return engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg))


class TestAsofGate:
    @pytest.mark.parametrize("kind", _KINDS)
    def test_no_tolerance_passes(self, kind: str) -> None:
        engine = _GateEngine()
        assert _run(engine, kind, kind) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [0, 5, 2.5])
    def test_number_tolerance_passes_on_numeric(self, tolerance: Any) -> None:
        assert _run(_GateEngine(), "numeric", "numeric", tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [timedelta(0), timedelta(seconds=5)])
    @pytest.mark.parametrize("kind", ["date", "timestamp", "duration"])
    def test_timedelta_tolerance_passes_on_temporal(self, kind: str, tolerance: timedelta) -> None:
        assert _run(_GateEngine(), kind, kind, tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [0, 5, 2.5])
    @pytest.mark.parametrize("kind", ["date", "timestamp", "duration"])
    def test_number_tolerance_raises_on_temporal(self, kind: str, tolerance: Any) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, kind, kind, tolerance)
        assert str(excinfo.value) == _NUMBER_ON_TEMPORAL.format(kind=kind)
        assert engine.reached == []

    def test_direct_merge_asof_index_length_mismatch_raises(self) -> None:
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        with pytest.raises(ValueError, match="Left and right index lengths must match for join"):
            _GateEngine().merge_asof(
                {"lt": _sem("numeric"), "rt": _sem("numeric")},
                {"lt": _sem("numeric"), "rt": _sem("numeric")},
                Index(("k",)),
                Index(("k", "j")),
                cfg,
            )

    def test_timedelta_tolerance_raises_on_numeric(self) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, "numeric", "numeric", timedelta(seconds=5))
        assert str(excinfo.value) == _TIMEDELTA_ON_NUMERIC
        assert engine.reached == []

    @pytest.mark.parametrize(
        "left_kind, right_kind",
        [
            ("date", "timestamp"),
            ("timestamp", "date"),
            ("timestamp", "numeric"),
            ("numeric", "duration"),
            ("time", "timestamp"),
        ],
    )
    def test_pair_kind_mismatch_raises(self, left_kind: str, right_kind: str) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, left_kind, right_kind)
        assert str(excinfo.value) == (
            f"As-of time columns 'lt' ({left_kind}) and 'rt' ({right_kind}) differ in kind; "
            f"cast them to the same kind before joining."
        )
        assert engine.reached == []

    @pytest.mark.parametrize("known_side", ["left", "right"])
    def test_one_unknown_kind_skips_pair_check_and_uses_the_known_kind(self, known_side: str) -> None:
        left_kind, right_kind = ("timestamp", None) if known_side == "left" else (None, "timestamp")
        assert _run(_GateEngine(), left_kind, right_kind, timedelta(seconds=5)) is _SENTINEL
        with pytest.raises(TimeValueError) as excinfo:
            _run(_GateEngine(), left_kind, right_kind, 5)
        assert str(excinfo.value) == _NUMBER_ON_TEMPORAL.format(kind="timestamp")

    @pytest.mark.parametrize("tolerance", [None, 0, 5, 2.5, timedelta(seconds=5)])
    def test_both_unknown_kinds_skip_the_tolerance_check(self, tolerance: Any) -> None:
        assert _run(_GateEngine(), None, None, tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [timedelta(seconds=5), 5])
    @pytest.mark.parametrize("left_kind, right_kind", [("time", "time"), ("time", None), (None, "time")])
    def test_time_of_day_kind_raises_with_tolerance(
        self, left_kind: str | None, right_kind: str | None, tolerance: Any
    ) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, left_kind, right_kind, tolerance)
        assert str(excinfo.value) == (
            "As-of time columns 'lt' and 'rt' are time columns; "
            "a tolerance needs numeric, date, timestamp or duration time columns."
        )
        assert engine.reached == []

    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5)])
    @pytest.mark.parametrize("bad_side", ["left", "right", "both"])
    def test_temporal_side_without_kind_passes(self, bad_side: str, tolerance: Any) -> None:
        temporal_unknown = ColumnSemantics(is_ordered=True, is_temporal=True, kind=None)
        left = {"lt": temporal_unknown if bad_side in ("left", "both") else _sem("timestamp")}
        right = {"rt": temporal_unknown if bad_side in ("right", "both") else _sem("timestamp")}
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance)
        assert _GateEngine().merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg)) is _SENTINEL

    def test_unordered_column_raises_time_value_error(self) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError, match=r"'lt'.*(datetime|numeric)"):
            idx = Index(("k",))
            cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
            link = make_merge_link(JoinType.ASOF, idx, idx, cfg)
            engine.merge({"lt": _sem(None, ordered=False)}, {"rt": _sem("numeric")}, link)
        assert engine.reached == []

    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5)])
    def test_coerced_side_is_reread_and_passed_on(self, tolerance: Any) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(
            left_time_column="lt", right_time_column="rt", tolerance=tolerance, coerce_time_columns=True
        )
        left = {"lt": _sem(None, ordered=False)}
        right = {"rt": _sem("timestamp")}

        assert engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg)) is _SENTINEL

        (left_seen, _right_seen) = engine.reached[0]
        assert left_seen["lt"].kind == "timestamp"
        assert engine.reads.count("lt") == 2

    def test_coerced_kind_is_checked_against_the_tolerance(self) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=5, coerce_time_columns=True)
        left = {"lt": _sem(None, ordered=False)}
        right = {"rt": _sem(None, ordered=False)}
        with pytest.raises(TimeValueError) as excinfo:
            engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg))
        assert str(excinfo.value) == _NUMBER_ON_TEMPORAL.format(kind="timestamp")

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_missing_time_column_raises_before_semantics_are_read(self, side: str) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(
            left_time_column="gone" if side == "left" else "lt",
            right_time_column="gone" if side == "right" else "rt",
        )
        left = {"lt": _sem("numeric"), "lv": _sem("numeric")}
        right = {"rt": _sem("numeric"), "rv": _sem("numeric")}
        available = sorted(left if side == "left" else right)
        with pytest.raises(ValueError) as excinfo:
            engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg))
        assert str(excinfo.value) == f"As-of {side} time column 'gone' is missing; available columns: {available}"
        assert engine.reads == []
        assert engine.reached == []

    @pytest.mark.parametrize(
        "left_int, right_int, tolerance, expected",
        [
            (True, True, 2.5, 2),
            (True, True, 5.0, 5),
            (True, True, np.float32(5.0), 5),
            (True, True, 1e20, 2**63 - 1),
            (True, False, 2.5, 2.5),
            (False, True, 2.5, 2.5),
            (False, False, 2.5, 2.5),
        ],
    )
    def test_number_tolerance_is_normalized_for_the_engine(
        self, left_int: bool, right_int: bool, tolerance: Any, expected: Any
    ) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance)
        left = {"lt": _sem("numeric", is_integer=left_int)}
        right = {"rt": _sem("numeric", is_integer=right_int)}
        assert engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg)) is _SENTINEL
        received = engine.configs[0].tolerance
        assert received == expected
        assert type(received) is type(expected)

    @pytest.mark.parametrize(
        "tolerance, expected",
        [
            (timedelta.max, None),
            (timedelta(microseconds=2**63 - 1), timedelta(microseconds=2**63 - 1)),
            (timedelta(seconds=5), timedelta(seconds=5)),
        ],
    )
    def test_timedelta_tolerance_beyond_the_int64_microsecond_range_is_no_limit(
        self, tolerance: timedelta, expected: timedelta | None
    ) -> None:
        engine = _GateEngine()
        assert _run(engine, "timestamp", "timestamp", tolerance) is _SENTINEL
        assert engine.configs[0].tolerance == expected

    def test_unknown_column_names_skip_the_missing_check(self) -> None:
        class NoNamesEngine(_GateEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return super(_GateEngine, self).get_column_names(data)

        assert _run(NoNamesEngine(), "numeric", "numeric") is _SENTINEL

    def test_base_get_column_names_defaults_to_none(self) -> None:
        assert BaseMergeEngine().get_column_names({"a": 1}) is None

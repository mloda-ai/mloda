from datetime import timedelta
from uuid import UUID
import uuid
import pytest
import numpy as np
import pandas as pd
import pandas.testing as pdt
from collections.abc import Sequence
from typing import Any
from mloda.core.abstract_plugins.components.contract.comparison_contract import (
    ColumnKind,
    ColumnSemantics,
    TimeUnit,
    TimeValueError,
)
from mloda.core.abstract_plugins.components.link import AsOfJoinConfig
from mloda.core.abstract_plugins.components.merge.base_merge_engine import pick_helper_column_name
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


def _number_classifier(data: Any, column: str) -> ColumnSemantics | None:
    return ColumnSemantics(ColumnKind.NUMBER)


def _side_classifier(data: Any, column: str) -> ColumnSemantics | None:
    return ColumnSemantics(ColumnKind.INSTANT if data == "left" else ColumnKind.WALL_TIME)


class _RecordingEngine(BaseMergeEngine):
    """With a classifier; left reports tz-aware, right tz-naive; every hook records its name."""

    column_classifier = _side_classifier

    def __init__(self) -> None:
        super().__init__()
        self.reached: list[str] = []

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
        """merge() on an engine without _merge_asof raises the 'not yet implemented' ValueError."""

        class BareMergeEngine(BaseMergeEngine):
            pass

        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="t", right_time_column="t", tolerance=tolerance)

        with pytest.raises(ValueError, match="asof is not yet implemented"):
            BareMergeEngine().merge(None, None, make_merge_link(JoinType.ASOF, idx, idx, cfg))

    @pytest.mark.parametrize("coerce", [False, True])
    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5)])
    @pytest.mark.parametrize("entry", ["merge", "merge_asof"])
    def test_merge_asof_without_column_classifier_raises(self, entry: str, tolerance: Any, coerce: bool) -> None:
        reached: list[Any] = []

        class NoClassifierEngine(BaseMergeEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return list(data)

            def _merge_asof(
                self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
            ) -> Any:
                reached.append(1)
                return "joined"

        idx = Index(("k",))
        cfg = AsOfJoinConfig(
            left_time_column="lt", right_time_column="rt", tolerance=tolerance, coerce_time_columns=coerce
        )
        link = make_merge_link(JoinType.ASOF, idx, idx, cfg)

        with pytest.raises(TimeValueError, match=r"NoClassifierEngine.*column_classifier"):
            if entry == "merge":
                NoClassifierEngine().merge({"lt": 1}, {"rt": 1}, link)
            else:
                NoClassifierEngine().merge_asof({"lt": 1}, {"rt": 1}, idx, idx, cfg)
        assert reached == []

    def test_merge_asof_without_column_classifier_checks_missing_column_first(self) -> None:
        class NoClassifierEngine(BaseMergeEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return list(data)

            def _merge_asof(
                self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
            ) -> Any:
                return "joined"

        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        link = make_merge_link(JoinType.ASOF, idx, idx, cfg)
        with pytest.raises(ValueError, match="As-of left time column 'lt' is missing"):
            NoClassifierEngine().merge({"x": 1}, {"rt": 1}, link)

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
            column_classifier = _number_classifier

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
            column_classifier = _number_classifier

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

    def test_equi_join_guard_skipped_without_classifier(self) -> None:
        """An engine without a column_classifier runs an INNER equi-join with no timezone guard."""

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

    def test_temporal_equi_join_enforces_tz_guard_with_classifier(self) -> None:
        """An engine with a column_classifier enforces the guard: instant vs wall time raises."""

        class TemporalMergeEngine(BaseMergeEngine):
            column_classifier = _side_classifier

            def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
                return left_data

        engine = TemporalMergeEngine()
        idx = Index(("k",))
        link = make_merge_link(JoinType.INNER, idx, idx)

        with pytest.raises(ValueError, match=r"(?i)time[ -]?zone"):
            engine.merge("left", "right", link)

    @pytest.mark.parametrize("via_mixin", [False, True], ids=["own_body", "mixin"])
    @pytest.mark.parametrize("hook", ["_column_semantics", "_schema_maybe_temporal", "provides_column_semantics"])
    def test_leftover_hook_raises_type_error_naming_column_classifier(self, hook: str, via_mixin: bool) -> None:
        value: Any = True if hook == "provides_column_semantics" else (lambda self, *a: None)
        with pytest.raises(TypeError, match=r"column_classifier"):
            if via_mixin:
                mixin = type("LeftoverMixin", (), {hook: value})
                type("LeftoverEngine", (mixin, BaseMergeEngine), {})
            else:
                type("LeftoverEngine", (BaseMergeEngine,), {hook: value})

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


_ASOF_KEYS = (
    ColumnKind.INSTANT,
    ColumnKind.WALL_TIME,
    ColumnKind.DATE,
    ColumnKind.DURATION,
    ColumnKind.NUMBER,
)
_NOT_ASOF_KEYS = (ColumnKind.TEXT, ColumnKind.BOOLEAN, ColumnKind.OTHER, ColumnKind.TIME_OF_DAY)
_TEMPORAL_KEYS = (ColumnKind.INSTANT, ColumnKind.WALL_TIME, ColumnKind.DATE, ColumnKind.DURATION)
_NOT_A_KEY = r"must be datetime, numeric, or timedelta"
_NUMBER_ON_TEMPORAL = (
    "As-of time columns 'lt' and 'rt' are {kind} columns; pass the tolerance as a timedelta, not a number."
)
_TIMEDELTA_ON_NUMERIC = (
    "As-of time columns 'lt' and 'rt' are number columns; pass the tolerance as a number in the columns' unit, "
    "not a timedelta."
)
_SENTINEL = object()


def _sem(kind: ColumnKind | None, is_integer: bool = False) -> ColumnSemantics | None:
    """None stands for an unknown column (a classifier with nothing to say)."""
    return None if kind is None else ColumnSemantics(kind, is_integer=is_integer)


_READS: list[str] = []


def _gate_classifier(data: Any, column: str) -> ColumnSemantics | None:
    _READS.append(column)
    sem: ColumnSemantics | None = data[column]
    return sem


class _GateEngine(BaseMergeEngine):
    """Data is a dict of column name to ColumnSemantics or None; records every read and every _merge_asof call."""

    coerced_kind = ColumnKind.WALL_TIME
    column_classifier = _gate_classifier

    def __init__(self) -> None:
        super().__init__()
        _READS.clear()
        self.reads = _READS
        self.reached: list[tuple[Any, Any]] = []
        self.configs: list[AsOfJoinConfig] = []

    def get_column_names(self, data: Any) -> list[str] | None:
        return list(data)

    def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
        return {**data, column: _sem(self.coerced_kind)}

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        return {target: data[source] for target, source in columns}

    def _merge_asof(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
    ) -> Any:
        self.reached.append((left_data, right_data))
        self.configs.append(asof_config)
        return _SENTINEL


def _run(
    engine: BaseMergeEngine,
    left_kind: ColumnKind | None,
    right_kind: ColumnKind | None,
    tolerance: Any = None,
    **cfg_kwargs: Any,
) -> Any:
    idx = Index(("k",))
    cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=tolerance, **cfg_kwargs)
    left = {"lt": _sem(left_kind)}
    right = {"rt": _sem(right_kind)}
    return engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg))


class TestAsofGate:
    @pytest.mark.parametrize("kind", _ASOF_KEYS, ids=lambda k: k.name)
    def test_no_tolerance_passes(self, kind: ColumnKind) -> None:
        engine = _GateEngine()
        assert _run(engine, kind, kind) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [0, 5, 2.5])
    def test_number_tolerance_passes_on_numeric(self, tolerance: Any) -> None:
        assert _run(_GateEngine(), ColumnKind.NUMBER, ColumnKind.NUMBER, tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [timedelta(0), timedelta(seconds=5)])
    @pytest.mark.parametrize("kind", _TEMPORAL_KEYS, ids=lambda k: k.name)
    def test_timedelta_tolerance_passes_on_temporal(self, kind: ColumnKind, tolerance: timedelta) -> None:
        assert _run(_GateEngine(), kind, kind, tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [0, 5, 2.5])
    @pytest.mark.parametrize("kind", _TEMPORAL_KEYS, ids=lambda k: k.name)
    def test_number_tolerance_raises_on_temporal(self, kind: ColumnKind, tolerance: Any) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, kind, kind, tolerance)
        assert str(excinfo.value) == _NUMBER_ON_TEMPORAL.format(kind=kind.value)
        assert engine.reached == []

    def test_direct_merge_asof_index_length_mismatch_raises(self) -> None:
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        number = _sem(ColumnKind.NUMBER)
        with pytest.raises(ValueError, match="Left and right index lengths must match for join"):
            _GateEngine().merge_asof(
                {"lt": number, "rt": number},
                {"lt": number, "rt": number},
                Index(("k",)),
                Index(("k", "j")),
                cfg,
            )

    def test_timedelta_tolerance_raises_on_numeric(self) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, ColumnKind.NUMBER, ColumnKind.NUMBER, timedelta(seconds=5))
        assert str(excinfo.value) == _TIMEDELTA_ON_NUMERIC
        assert engine.reached == []

    @pytest.mark.parametrize(
        "left_kind, right_kind",
        [
            (ColumnKind.DATE, ColumnKind.WALL_TIME),
            (ColumnKind.WALL_TIME, ColumnKind.DATE),
            (ColumnKind.DATE, ColumnKind.INSTANT),
            (ColumnKind.WALL_TIME, ColumnKind.NUMBER),
            (ColumnKind.NUMBER, ColumnKind.DURATION),
            (ColumnKind.DURATION, ColumnKind.INSTANT),
        ],
    )
    def test_pair_kind_mismatch_raises(self, left_kind: ColumnKind, right_kind: ColumnKind) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError) as excinfo:
            _run(engine, left_kind, right_kind)
        assert str(excinfo.value) == (
            f"As-of time columns 'lt' ({left_kind.value}) and 'rt' ({right_kind.value}) differ in kind; "
            f"cast them to the same kind before joining."
        )
        assert engine.reached == []

    @pytest.mark.parametrize(
        "left_kind, right_kind",
        [(ColumnKind.INSTANT, ColumnKind.WALL_TIME), (ColumnKind.WALL_TIME, ColumnKind.INSTANT)],
    )
    def test_instant_vs_wall_time_raises_the_awareness_message(
        self, left_kind: ColumnKind, right_kind: ColumnKind
    ) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError, match=r"both naive or both aware"):
            _run(engine, left_kind, right_kind)
        assert engine.reached == []

    @pytest.mark.parametrize("known_side", ["left", "right"])
    def test_one_unknown_kind_skips_pair_check_and_uses_the_known_kind(self, known_side: str) -> None:
        left_kind, right_kind = (ColumnKind.WALL_TIME, None) if known_side == "left" else (None, ColumnKind.WALL_TIME)
        assert _run(_GateEngine(), left_kind, right_kind, timedelta(seconds=5)) is _SENTINEL
        with pytest.raises(TimeValueError) as excinfo:
            _run(_GateEngine(), left_kind, right_kind, 5)
        assert str(excinfo.value) == _NUMBER_ON_TEMPORAL.format(kind="wall time")

    @pytest.mark.parametrize("tolerance", [None, 0, 5, 2.5, timedelta(seconds=5)])
    def test_both_unknown_kinds_skip_the_tolerance_check(self, tolerance: Any) -> None:
        assert _run(_GateEngine(), None, None, tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5)])
    @pytest.mark.parametrize("unknown_side", ["left", "right", "both"])
    def test_unknown_side_passes(self, unknown_side: str, tolerance: Any) -> None:
        left = None if unknown_side in ("left", "both") else ColumnKind.WALL_TIME
        right = None if unknown_side in ("right", "both") else ColumnKind.WALL_TIME
        assert _run(_GateEngine(), left, right, tolerance) is _SENTINEL

    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5), 5])
    @pytest.mark.parametrize("kind", _NOT_ASOF_KEYS, ids=lambda k: k.name)
    def test_not_an_asof_key_raises(self, kind: ColumnKind, tolerance: Any) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError, match=rf"'lt'.*{_NOT_A_KEY}") as excinfo:
            _run(engine, kind, ColumnKind.NUMBER, tolerance)
        assert kind.value in str(excinfo.value)
        assert engine.reached == []

    @pytest.mark.parametrize("kind", _NOT_ASOF_KEYS, ids=lambda k: k.name)
    def test_not_an_asof_key_on_the_right_raises(self, kind: ColumnKind) -> None:
        engine = _GateEngine()
        with pytest.raises(TimeValueError, match=rf"'rt'.*{_NOT_A_KEY}") as excinfo:
            _run(engine, ColumnKind.NUMBER, kind)
        assert kind.value in str(excinfo.value)
        assert engine.reached == []

    @pytest.mark.parametrize("kind", [ColumnKind.TIME_OF_DAY, ColumnKind.TEXT])
    def test_not_an_asof_key_raises_even_when_the_other_side_is_unknown(self, kind: ColumnKind) -> None:
        with pytest.raises(TimeValueError, match=_NOT_A_KEY):
            _run(_GateEngine(), kind, None, timedelta(seconds=5))
        with pytest.raises(TimeValueError, match=_NOT_A_KEY):
            _run(_GateEngine(), None, kind, timedelta(seconds=5))

    @pytest.mark.parametrize("tolerance", [None, timedelta(seconds=5)])
    def test_coerced_text_side_is_reread_and_passed_on(self, tolerance: Any) -> None:
        engine = _StashEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(
            left_time_column="lt", right_time_column="rt", tolerance=tolerance, coerce_time_columns=True
        )
        left = {"lt": _sem(ColumnKind.TEXT)}
        right = {"rt": _sem(ColumnKind.WALL_TIME)}

        result = engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg))

        assert result["lt"].kind is ColumnKind.TEXT

        (left_seen, _right_seen) = engine.reached[0]
        left_sem = left_seen["lt"]
        assert left_sem is not None
        assert left_sem.kind is ColumnKind.WALL_TIME

    def test_coerced_kind_is_checked_against_the_tolerance(self) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", tolerance=5, coerce_time_columns=True)
        left = {"lt": _sem(ColumnKind.TEXT)}
        right = {"rt": _sem(ColumnKind.TEXT)}
        with pytest.raises(TimeValueError) as excinfo:
            engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg))
        assert str(excinfo.value) == _NUMBER_ON_TEMPORAL.format(kind="wall time")

    @pytest.mark.parametrize("kind", [ColumnKind.TIME_OF_DAY, ColumnKind.OTHER, ColumnKind.BOOLEAN])
    def test_only_text_is_coerced(self, kind: ColumnKind) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", coerce_time_columns=True)
        with pytest.raises(TimeValueError, match=rf"'lt'.*{_NOT_A_KEY}"):
            engine.merge(
                {"lt": _sem(kind)}, {"rt": _sem(ColumnKind.WALL_TIME)}, make_merge_link(JoinType.ASOF, idx, idx, cfg)
            )
        assert engine.reached == []

    def test_coerced_side_that_is_still_not_an_asof_key_raises(self) -> None:
        class StillTextEngine(_GateEngine):
            coerced_kind = ColumnKind.TEXT

        engine = StillTextEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", coerce_time_columns=True)
        with pytest.raises(TimeValueError, match=rf"'lt'.*{_NOT_A_KEY}"):
            engine.merge(
                {"lt": _sem(ColumnKind.TEXT)},
                {"rt": _sem(ColumnKind.WALL_TIME)},
                make_merge_link(JoinType.ASOF, idx, idx, cfg),
            )
        assert engine.reached == []

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_missing_time_column_raises_before_semantics_are_read(self, side: str) -> None:
        engine = _GateEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(
            left_time_column="gone" if side == "left" else "lt",
            right_time_column="gone" if side == "right" else "rt",
        )
        left = {"lt": _sem(ColumnKind.NUMBER), "lv": _sem(ColumnKind.NUMBER)}
        right = {"rt": _sem(ColumnKind.NUMBER), "rv": _sem(ColumnKind.NUMBER)}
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
        left = {"lt": _sem(ColumnKind.NUMBER, is_integer=left_int)}
        right = {"rt": _sem(ColumnKind.NUMBER, is_integer=right_int)}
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
        assert _run(engine, ColumnKind.WALL_TIME, ColumnKind.WALL_TIME, tolerance) is _SENTINEL
        assert engine.configs[0].tolerance == expected

    def test_unknown_column_names_skip_the_missing_check(self) -> None:
        class NoNamesEngine(_GateEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return super(_GateEngine, self).get_column_names(data)

        assert _run(NoNamesEngine(), ColumnKind.NUMBER, ColumnKind.NUMBER) is _SENTINEL

    def test_base_get_column_names_defaults_to_none(self) -> None:
        assert BaseMergeEngine().get_column_names({"a": 1}) is None


class _NoProjectEngine(_GateEngine):
    """Keeps the base _project_columns."""

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        return super(_GateEngine, self)._project_columns(data, columns)


class _StashEngine(_GateEngine):
    """Returns the merged columns of both sides so the restore step is visible; records every projection."""

    def __init__(self) -> None:
        super().__init__()
        self.projections: list[list[tuple[str, str]]] = []

    def _project_columns(self, data: Any, columns: Sequence[tuple[str, str]]) -> Any:
        self.projections.append(list(columns))
        return super()._project_columns(data, columns)

    def _merge_asof(
        self, left_data: Any, right_data: Any, left_index: Index, right_index: Index, asof_config: Any
    ) -> Any:
        super()._merge_asof(left_data, right_data, left_index, right_index, asof_config)
        return {**left_data, **right_data}


def _stash_run(
    engine: BaseMergeEngine, left: dict[str, Any], right: dict[str, Any], lt: str = "lt", rt: str = "rt", **cfg: Any
) -> Any:
    idx = Index(("k",))
    config = AsOfJoinConfig(left_time_column=lt, right_time_column=rt, coerce_time_columns=True, **cfg)
    return engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, config))


def _kinds(data: dict[str, Any]) -> dict[str, ColumnKind]:
    return {name: sem.kind for name, sem in data.items()}


class TestAsofStashAndRestore:
    def test_engine_without_project_columns_raises_naming_itself_when_coercion_applies(self) -> None:
        with pytest.raises(NotImplementedError, match="_NoProjectEngine"):
            _stash_run(_NoProjectEngine(), {"lt": _sem(ColumnKind.TEXT)}, {"rt": _sem(ColumnKind.WALL_TIME)})

    @pytest.mark.parametrize("coerce", [False, True])
    def test_project_columns_is_not_called_without_a_text_side(self, coerce: bool) -> None:
        engine = _StashEngine()
        idx = Index(("k",))
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt", coerce_time_columns=coerce)
        left, right = {"lt": _sem(ColumnKind.WALL_TIME)}, {"rt": _sem(ColumnKind.WALL_TIME)}

        assert engine.merge(left, right, make_merge_link(JoinType.ASOF, idx, idx, cfg)) == {**left, **right}
        assert engine.projections == []

    def test_project_columns_is_not_called_when_the_column_names_are_unknown(self) -> None:
        class NoNamesEngine(_StashEngine):
            def get_column_names(self, data: Any) -> list[str] | None:
                return None

        engine = NoNamesEngine()
        _stash_run(engine, {"lt": _sem(ColumnKind.TEXT)}, {"rt": _sem(ColumnKind.WALL_TIME)})
        data = {"lt": _sem(ColumnKind.TEXT)}
        assert engine._drop_columns(data, ["lt"]) is data
        assert engine.projections == []

    def test_both_text_sides_are_stashed_then_restored_under_their_own_names(self) -> None:
        engine = _StashEngine()
        left = {"k": _sem(ColumnKind.NUMBER), "lt": _sem(ColumnKind.TEXT), "lv": _sem(ColumnKind.NUMBER)}
        right = {"k": _sem(ColumnKind.NUMBER), "rt": _sem(ColumnKind.TEXT), "rv": _sem(ColumnKind.NUMBER)}

        result = _stash_run(engine, left, right)

        (left_seen, right_seen) = engine.reached[0]
        assert left_seen["lt"].kind is ColumnKind.WALL_TIME and right_seen["rt"].kind is ColumnKind.WALL_TIME
        left_extra = set(left_seen) - set(left)
        right_extra = set(right_seen) - set(right)
        assert len(left_extra) == 1 and len(right_extra) == 1 and left_extra != right_extra
        assert _kinds({n: left_seen[n] for n in left_extra}) == {n: ColumnKind.TEXT for n in left_extra}
        assert list(result) == ["k", "lt", "lv", "rt", "rv"]
        assert _kinds(result) == {
            "k": ColumnKind.NUMBER,
            "lt": ColumnKind.TEXT,
            "lv": ColumnKind.NUMBER,
            "rt": ColumnKind.TEXT,
            "rv": ColumnKind.NUMBER,
        }

    def test_same_named_time_column_comes_back_as_the_left_text(self) -> None:
        engine = _StashEngine()
        left = {"k": _sem(ColumnKind.NUMBER), "t": _sem(ColumnKind.TEXT), "lv": _sem(ColumnKind.NUMBER)}
        right = {"k": _sem(ColumnKind.NUMBER), "t": _sem(ColumnKind.TEXT), "rv": _sem(ColumnKind.NUMBER)}

        result = _stash_run(engine, left, right, lt="t", rt="t")

        assert list(result) == ["k", "t", "lv", "rv"]
        assert result["t"].kind is ColumnKind.TEXT

    def test_one_text_side_is_stashed_and_restored_alone(self) -> None:
        engine = _StashEngine()
        left = {"lt": _sem(ColumnKind.TEXT), "lv": _sem(ColumnKind.NUMBER)}
        right = {"rt": _sem(ColumnKind.WALL_TIME), "rv": _sem(ColumnKind.NUMBER)}

        result = _stash_run(engine, left, right)

        (left_seen, right_seen) = engine.reached[0]
        assert len(set(left_seen) - set(left)) == 1
        assert set(right_seen) == set(right)
        assert list(result) == ["lt", "lv", "rt", "rv"]
        assert result["lt"].kind is ColumnKind.TEXT
        assert result["rt"].kind is ColumnKind.WALL_TIME

    def test_helper_names_avoid_every_column_of_both_sides(self) -> None:
        engine = _StashEngine()
        taken = ["__mloda_rn0__", "__mloda_rn1__", "__mloda_rn2__", "__mloda_rn3__"]
        left = {"lt": _sem(ColumnKind.TEXT), **{n: _sem(ColumnKind.NUMBER) for n in taken[:2]}}
        right = {"rt": _sem(ColumnKind.TEXT), **{n: _sem(ColumnKind.NUMBER) for n in taken[2:]}}

        result = _stash_run(engine, left, right)

        (left_seen, right_seen) = engine.reached[0]
        extras = (set(left_seen) - set(left)) | (set(right_seen) - set(right))
        assert len(extras) == 2 and not extras & set(taken) and not extras & {"lt", "rt"}
        assert sorted(result) == sorted(["lt", "rt", *taken])

    @pytest.mark.parametrize(
        ("other_kind", "empty_kind", "raises"),
        [
            (ColumnKind.DATE, ColumnKind.DATE, False),
            (ColumnKind.WALL_TIME, ColumnKind.WALL_TIME, False),
            (ColumnKind.INSTANT, ColumnKind.INSTANT, False),
            (ColumnKind.NUMBER, ColumnKind.WALL_TIME, True),
        ],
    )
    def test_text_side_without_values_is_recoerced_with_the_other_sides_kind(
        self, other_kind: ColumnKind, empty_kind: ColumnKind, raises: bool
    ) -> None:
        class EmptyEngine(_StashEngine):
            def __init__(self) -> None:
                super().__init__()
                self.calls: list[tuple[str, ColumnKind | None]] = []

            def _coerce_asof_time_column(self, data: Any, column: str, empty_kind: ColumnKind | None = None) -> Any:
                self.calls.append((column, empty_kind))
                return data if empty_kind is None else {**data, column: _sem(empty_kind)}

        engine = EmptyEngine()
        left, right = {"lt": _sem(ColumnKind.TEXT)}, {"rt": _sem(other_kind)}

        if raises:
            with pytest.raises(TimeValueError):
                _stash_run(engine, left, right)
        else:
            _stash_run(engine, left, right)
        assert engine.calls == [("lt", None), ("lt", empty_kind)]


class _AlignEngine(_GateEngine):
    """Overrides the alignment hook: records its pairs and tags the frames it returns."""

    def __init__(self) -> None:
        super().__init__()
        self.align_calls: list[list[tuple[str, str]]] = []
        self.joined: list[tuple[str, Any, Any]] = []

    def _align_time_keys(self, left_data: Any, right_data: Any, pairs: list[tuple[str, str]]) -> tuple[Any, Any]:
        self.align_calls.append(list(pairs))
        return {**left_data, "aligned": None}, {**right_data, "aligned": None}

    def _record(self, name: str, left: Any, right: Any) -> Any:
        self.joined.append((name, left, right))
        return _SENTINEL

    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._record("inner", left_data, right_data)

    def _merge_left(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._record("left", left_data, right_data)

    def _merge_right(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._record("right", left_data, right_data)

    def _merge_full_outer(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self._record("outer", left_data, right_data)


_EQUI_TYPES = [
    (JoinType.INNER, "merge_inner", "inner"),
    (JoinType.LEFT, "merge_left", "left"),
    (JoinType.RIGHT, "merge_right", "right"),
    (JoinType.OUTER, "merge_full_outer", "outer"),
]
_INSTANT = ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MICROSECOND, zone="UTC")
_INSTANT_B = ColumnSemantics(ColumnKind.INSTANT, unit=TimeUnit.MILLISECOND, zone="Europe/Berlin")
_WALL = ColumnSemantics(ColumnKind.WALL_TIME, unit=TimeUnit.MICROSECOND)
_INT = ColumnSemantics(ColumnKind.NUMBER, is_integer=True)


class TestAlignTimeKeys:
    def test_default_hook_returns_the_frames_unchanged(self) -> None:
        left, right = {"a": _INSTANT}, {"b": _INSTANT}
        out_left, out_right = BaseMergeEngine()._align_time_keys(left, right, [("a", "b")])
        assert out_left is left
        assert out_right is right

    @pytest.mark.parametrize("jointype, direct, joined", _EQUI_TYPES, ids=lambda v: str(v))
    @pytest.mark.parametrize("via", ["merge", "direct"])
    def test_equi_join_aligns_same_kind_temporal_pairs_only(
        self, jointype: JoinType, direct: str, joined: str, via: str
    ) -> None:
        engine = _AlignEngine()
        left = {"lt": _INSTANT, "lw": _WALL, "li": _INT}
        right = {"rt": _INSTANT_B, "rw": _WALL, "ri": _INT}
        left_index, right_index = Index(("lt", "lw", "li")), Index(("rt", "rw", "ri"))
        if via == "merge":
            engine.merge(left, right, make_merge_link(jointype, left_index, right_index))
        else:
            getattr(engine, direct)(left, right, left_index, right_index)
        assert engine.align_calls == [[("lt", "rt"), ("lw", "rw")]]
        (name, seen_left, seen_right) = engine.joined[0]
        assert name == joined
        assert "aligned" in seen_left
        assert "aligned" in seen_right

    @pytest.mark.parametrize("jointype", [t[0] for t in _EQUI_TYPES], ids=lambda v: str(v))
    def test_equi_join_without_temporal_pairs_aligns_nothing(self, jointype: JoinType) -> None:
        engine = _AlignEngine()
        idx = Index(("k",))
        engine.merge({"k": _INT}, {"k": _INT}, make_merge_link(jointype, idx, idx))
        assert engine.align_calls == [[]]

    def test_pair_with_a_missing_column_is_skipped(self) -> None:
        engine = _AlignEngine()
        left = {"lt": _INSTANT, "lw": _WALL}
        right = {"rt": _INSTANT_B}
        engine._align_pairs(left, right, [("lt", "rt"), ("lw", "rw"), ("gone", "rt")])
        assert engine.align_calls == [[("lt", "rt")]]

    def test_pair_with_unknown_semantics_is_skipped(self) -> None:
        engine = _AlignEngine()
        left = {"lt": _INSTANT, "lu": None}
        right = {"rt": _INSTANT_B, "ru": _INSTANT}
        engine._align_pairs(left, right, [("lt", "rt"), ("lu", "ru")])
        assert engine.align_calls == [[("lt", "rt")]]

    def test_override_without_a_classifier_returns_frames_unchanged(self) -> None:
        class _NoClassifier(_AlignEngine):
            column_classifier = None  # type: ignore[assignment]

        engine = _NoClassifier()
        left, right = {"lt": _INSTANT}, {"rt": _INSTANT}
        out_left, out_right = engine._align_pairs(left, right, [("lt", "rt")])
        assert out_left is left
        assert out_right is right
        assert engine.align_calls == []

    def test_asof_aligns_the_time_pair_and_temporal_by_keys(self) -> None:
        engine = _AlignEngine()
        left = {"lt": _INSTANT, "lby": _WALL, "lnum": _INT}
        right = {"rt": _INSTANT_B, "rby": _WALL, "rnum": _INT}
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        link = make_merge_link(JoinType.ASOF, Index(("lby", "lnum")), Index(("rby", "rnum")), cfg)
        assert engine.merge(left, right, link) is _SENTINEL
        assert engine.align_calls == [[("lt", "rt"), ("lby", "rby")]]
        (seen_left, seen_right) = engine.reached[0]
        assert "aligned" in seen_left
        assert "aligned" in seen_right

    def test_direct_merge_asof_reaches_the_hook(self) -> None:
        engine = _AlignEngine()
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        engine.merge_asof({"lt": _INSTANT}, {"rt": _INSTANT}, Index(("k",)), Index(("k",)), cfg)
        assert engine.align_calls == [[("lt", "rt")]]
        assert "aligned" in engine.reached[0][0]

    def test_engine_without_override_is_not_classified_for_alignment(self) -> None:
        class _Plain(_GateEngine):
            def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
                return _SENTINEL

        engine = _Plain()
        idx = Index(("t",))
        engine.merge({"t": _INSTANT}, {"t": _INSTANT}, make_merge_link(JoinType.INNER, idx, idx))
        # the equi-join validation classifies each side once
        assert engine.reads == ["t", "t"]

    def test_asof_without_override_classifies_only_for_validation(self) -> None:
        engine = _GateEngine()
        cfg = AsOfJoinConfig(left_time_column="lt", right_time_column="rt")
        idx = Index(("k",))
        engine.merge({"lt": _INSTANT}, {"rt": _INSTANT}, make_merge_link(JoinType.ASOF, idx, idx, cfg))
        assert engine.reads == ["lt", "rt"]


class TestPickHelperColumnName:
    def test_pick_helper_column_name_skips_case_variant_taken(self) -> None:
        """SQL identifiers are case-insensitive: taken={'__MLODA_RN0__'} must skip index 0."""
        result = pick_helper_column_name(taken={"__MLODA_RN0__"})
        assert result != "__mloda_rn0__"
        assert result == "__mloda_rn1__"

    def test_pick_helper_column_name_lowercases_uppercase_prefix(self) -> None:
        """An uppercase prefix must be ASCII-lowercased before building the candidate name."""
        result = pick_helper_column_name(taken=set(), prefix="__MLODA_RN")
        assert result == "__mloda_rn0__"

    def test_pick_helper_column_name_uppercase_prefix_skips_case_variant(self) -> None:
        """A mixed-case prefix must not collide case-insensitively with taken."""
        result = pick_helper_column_name(taken={"__mloda_rn0__"}, prefix="__MLODA_RN")
        assert result == "__mloda_rn1__"

    def test_pick_helper_column_name_folds_ascii_only(self) -> None:
        result = pick_helper_column_name(taken={"straße0__"}, prefix="STRASSE")
        assert result == "strasse0__"

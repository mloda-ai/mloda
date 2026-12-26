"""SourceFeatureGroup class-definition rule, claim-route matching, pointing, ambiguity and plan identity."""

import logging
from abc import abstractmethod
from collections.abc import Callable, Collection
from contextlib import nullcontext
from pathlib import Path
from typing import Any, ClassVar, cast

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.prepare.accessible_plugins import FeatureGroupEnvironmentMapping
from mloda.core.prepare.identify_feature_group import FeatureResolutionError, IdentifyFeatureGroupClass
from mloda.core.prepare.resolution_failure_renderer import TROUBLESHOOTING_URL
from mloda.core.prepare.resolution_types import EvaluationResult
from mloda.core.abstract_plugins.components.input_data.claim_route import feature_group_scope
from mloda.core.abstract_plugins.components.input_data.source_feature_group import (
    SourcePointerError,
)
from mloda.core.abstract_plugins.components.match_hook import call_match_hook, part_being_resolved
from mloda.core.abstract_plugins.components.match_rejection import (
    INPUT_DATA_STAGE,
    CoreDeclineCode,
    MatchRejection,
    collect_match_rejections,
    record_match_rejection,
)
from mloda.core.abstract_plugins.components.options import RESERVED_READER_OPTION_KEY
from mloda.core.abstract_plugins.components.property_spec import PropertySpec
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.provider import (
    ANY_OUTPUT_PART,
    HANDLE_OPTION,
    ApiDataFG,
    ClaimRoute,
    SourceFeatureGroup,
    NamePolicy,
    ReadFileFG,
    SourceMatch,
)
from mloda.provider import FeatureGroup, FeatureSet
from mloda.user import DataType, Feature, FeatureName, Index, JoinSpec, Link, Options, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.feature_group.experimental.aggregated_feature_group.base import AggregatedFeatureGroup
from mloda_plugins.feature_group.experimental.aggregated_feature_group.pyarrow import PyArrowAggregation
from mloda_plugins.feature_group.input_data.file_formats.json_fg import JsonFG
from tests.mixins.reader_feature_groups.format_file_writers import write_csv, write_parquet
from tests.mixins.reader_feature_groups.lazy_source_group import load_group
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
    ToyDeclaredFG,
    ToySourceBase,
    ToySourceFG,
    ToySourceSubFG,
    ToyOpenFG,
    ToyOtherSourceFG,
    ToyPointedCheckedFG,
    ToyRequiredOptionFG,
    column_values,
    foreign_dac,
    toy_dac,
)
from tests.test_core.test_prepare.identify_seam import evaluate_or_raise

COL = "toyfmt_col"
DECLARES_SUFFIX = "; it declares 'toyfmt_declared_col' and names starting with 'toyfmt_conn__', 'toyfmt_pre_'"
_AGGREGATION_IMPLEMENTATIONS = (PyArrowAggregation,)  # loaded by import, serves AggregatedFeatureGroup on PyArrow


def _plugins(*groups: type) -> FeatureGroupEnvironmentMapping:
    return {g: {PyArrowTable} for g in groups}


def _identify(feature: Feature, dac: DataAccessCollection | None, *groups: type) -> EvaluationResult:
    return IdentifyFeatureGroupClass.evaluate(feature, _plugins(*groups), None, dac)


def _claims(feature: Feature, dac: DataAccessCollection | None, group: type) -> bool:
    return group in _identify(feature, dac, group).identified


class _BadSpecMixin:
    """Plain mixin whose PROPERTY_MAPPING holds a non-PropertySpec value."""

    PROPERTY_MAPPING: ClassVar[dict[str, Any]] = {"toyfmt_bad": 42}


class TestClassDefinitionRule:
    def test_open_searched_route_raises(self) -> None:
        with pytest.raises(TypeError):

            class _Bad(ToySourceBase):
                CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.OPEN, True),)

    def test_open_searched_route_among_valid_routes_raises(self) -> None:
        with pytest.raises(TypeError):

            class _BadMixed(ToySourceBase):
                CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (
                    ClaimRoute("toy", NamePolicy.CHECKED, True),
                    ClaimRoute("toy2", NamePolicy.OPEN, True),
                )

    def test_group_without_routes_never_claims(self) -> None:
        assert not _claims(Feature(COL), toy_dac(h1={COL: [1]}), ToySourceBase)

    @pytest.mark.parametrize("own_mapping", [False, True], ids=["inherited_only", "own_mapping_merged"])
    def test_a_non_spec_value_from_a_plain_mixin_raises_at_definition(self, own_mapping: bool) -> None:
        attributes: dict[str, Any] = {"PROPERTY_MAPPING": {"toyfmt_ok": PropertySpec("ok", default=None)}}
        with pytest.raises(ValueError) as exc_info:
            type("ToyfmtBadMixinReadFile", (_BadSpecMixin, ReadFileFG), attributes if own_mapping else {})
        message = str(exc_info.value)
        del exc_info

        assert "ToyfmtBadMixinReadFile.PROPERTY_MAPPING['toyfmt_bad'] is a int, not a PropertySpec" in message


class TestCheckedNames:
    def test_present_column_matches_and_records_pair(self) -> None:
        feature = Feature(COL)
        result = _identify(feature, toy_dac(h1={COL: [1]}), ToySourceFG)

        assert ToySourceFG in result.identified
        pair = feature.input_data_match
        assert pair is not None
        assert pair[0] is ToySourceFG
        assert pair[1] == SourceMatch(source="h1:toy", access=None)
        assert pair[1].access == {COL: [1]}

    def test_missing_column_declines_with_input_data_rejection(self) -> None:
        result = _identify(Feature(COL), toy_dac(h1={"other": [1]}), ToySourceFG)

        assert result.identified == {}
        elimination = result.eliminations[ToySourceFG]
        assert elimination.stage == "input_data"
        assert "h1:toy" in elimination.reason
        assert elimination.code is CoreDeclineCode.COLUMN_NOT_FOUND

    def test_no_collection_declines(self) -> None:
        assert not _claims(Feature(COL), None, ToySourceFG)


class TestDeclaredNames:
    CLAIMED = [
        "toyfmt_declared_col",
        "toyfmt_pre_anything",
        "toyfmt_conn__knows",
        "toyfmt_pre_x~key",
    ]

    @pytest.mark.parametrize("name", CLAIMED)
    def test_declared_name_with_a_source_matches(self, name: str) -> None:
        assert _claims(Feature(name), toy_dac(h1={"x": [1]}), ToyDeclaredFG)

    @pytest.mark.parametrize("name", CLAIMED)
    def test_declared_name_without_a_source_declines(self, name: str) -> None:
        assert not _claims(Feature(name), None, ToyDeclaredFG)
        assert not _claims(Feature(name), foreign_dac(), ToyDeclaredFG)

    @pytest.mark.parametrize(
        "name",
        [
            "toyfmt_undeclared",
            "toyfmt_pre_",
            "ToyDeclaredFG",
            "ToyDeclaredFG_x",
            "ToyDeclaredFG_",
            "toyfmt_pre_x__sum_aggr",
            "toyfmt_pre__x",
            "toyfmt_conn__knows__sum_aggr",
            "toyfmt_conn___op",
            "ToyDeclaredFG_x__sum_aggr",
            "ToyDeclaredFG__x",
        ],
    )
    def test_undeclared_name_declines_even_with_a_source(self, name: str) -> None:
        assert not _claims(Feature(name), toy_dac(h1={name: [1]}), ToyDeclaredFG)

    def test_feature_names_supported_does_not_claim(self) -> None:
        name = "toyfmt_supported"
        assert not _claims(Feature(name), toy_dac(h1={name: [1]}), _SupportedNamesFG)

    @pytest.mark.parametrize("name", ["toyfmt_conn__knows__sum_aggr", "ToyDeclaredFG_x__sum_aggr"])
    def test_pointed_group_does_not_claim_a_chain_shaped_name(self, name: str) -> None:
        feature = Feature(name, Options({"ToyDeclaredFG": {COL: [1, 2]}}))
        result = evaluate_or_raise(feature, _plugins(ToyDeclaredFG, AggregatedFeatureGroup), None, None)

        assert set(result.identified) == {AggregatedFeatureGroup}


class TestOpenNames:
    def test_open_group_never_claims_unpointed(self) -> None:
        assert not _claims(Feature("toyfmt_any"), toy_dac(h1={COL: [1]}), ToyOpenFG)

    def test_pointed_by_class_name_option_key(self) -> None:
        feature = Feature("toyfmt_any", Options({"ToyOpenFG": {COL: [1]}}))
        assert _claims(feature, None, ToyOpenFG)

    def test_data_access_handle_alone_does_not_unlock_open_names(self) -> None:
        feature = Feature("toyfmt_any", Options({"data_access_handle": "h1"}))
        assert not _claims(feature, toy_dac(h1={COL: [1]}), ToyOpenFG)

    def test_pointed_by_feature_group_scope(self) -> None:
        feature = Feature("toyfmt_any", feature_group=ToyOpenFG)
        assert _claims(feature, toy_dac(h1={COL: [1]}), ToyOpenFG)

    def test_scope_by_name_string_points_too(self) -> None:
        feature = Feature("toyfmt_any", feature_group="ToyOpenFG")
        assert _claims(feature, toy_dac(h1={COL: [1]}), ToyOpenFG)

    def test_scope_does_not_point_other_groups_candidates_when_out_of_scope(self) -> None:
        feature = Feature("toyfmt_any", feature_group=ToyOpenFG)
        result = _identify(feature, toy_dac(h1={COL: [1]}), ToySourceFG, ToyOpenFG)
        assert ToySourceFG not in result.identified


class _RequiredDeclaredFG(ToyDeclaredFG):
    """Declared-name route that also needs an option."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (
        ClaimRoute("toy", NamePolicy.DECLARED, True, required_options=("toyfmt_required",)),
    )


def _spy_declared_group(calls: list[str], record: bool = True) -> type[ToyDeclaredFG]:
    class ToyfmtSpyDeclaredFG(ToyDeclaredFG):
        @classmethod
        def find_sources(
            cls,
            route: ClaimRoute,
            feature_name: str,
            options: Options,
            data_access_collection: DataAccessCollection | None,
        ) -> list[SourceMatch]:
            calls.append(feature_name)
            if record:
                record_match_rejection(cls.get_class_name(), "credential check failed", INPUT_DATA_STAGE)
            return super().find_sources(route, feature_name, options, data_access_collection)

    return ToyfmtSpyDeclaredFG


class TestDeclaredNamesProbeOnlyDeclaredNames:
    @pytest.mark.parametrize(
        "options", [{}, {"ToyOtherSourceFG": {"other_connector__rows": [1]}}], ids=["unpointed", "foreign_pointer"]
    )
    def test_an_undeclared_unpointed_name_never_probes_or_records(self, options: dict[str, Any]) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls)
        feature = Feature("other_connector__rows", Options(options))
        result = _identify(feature, toy_dac(h1={COL: [1]}), group, ToyOtherSourceFG)

        assert calls == []
        assert group not in result.eliminations
        assert group not in result.identified
        del group, result, feature

    def test_a_declared_name_still_probes_and_claims(self) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls)
        result = _identify(Feature("toyfmt_declared_col"), toy_dac(h1={COL: [1]}), group)

        assert calls == ["toyfmt_declared_col"]
        assert group in result.identified
        del group, result

    @pytest.mark.parametrize(
        "name",
        [
            "toyfmt_undeclared",
            "toyfmt_undeclared~1",
            "toyfmt_pre_x__sum_aggr",
            "toyfmt_pre_",
            "ToyfmtSpyDeclaredFG",
            "ToyfmtSpyDeclaredFG_x",
        ],
    )
    def test_a_pointed_undeclared_name_is_not_probed_and_records_the_undeclared_reason(self, name: str) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls, record=False)
        feature = Feature(name, Options({group.get_class_name(): {COL: [1]}}))
        result = _identify(feature, None, group)

        assert calls == []
        assert group not in result.identified
        assert result.eliminations[group].reason == (
            f"'{name}' is not a name ToyfmtSpyDeclaredFG declares{DECLARES_SUFFIX}"
        )
        assert result.eliminations[group].code is CoreDeclineCode.NAME_NOT_DECLARED
        del group, result, feature

    def test_a_required_option_declared_route_skips_an_undeclared_name(self) -> None:
        calls: list[str] = []

        class ToyfmtSpyRequiredFG(_RequiredDeclaredFG):
            @classmethod
            def find_sources(
                cls,
                route: ClaimRoute,
                feature_name: str,
                options: Options,
                data_access_collection: DataAccessCollection | None,
            ) -> list[SourceMatch]:
                calls.append(feature_name)
                record_match_rejection(cls.get_class_name(), "credential check failed", INPUT_DATA_STAGE)
                return []

        feature = Feature("other_connector__rows", Options({"toyfmt_required": 1}))
        result = _identify(feature, toy_dac(h1={COL: [1]}), ToyfmtSpyRequiredFG)

        assert calls == []
        assert ToyfmtSpyRequiredFG not in result.eliminations
        del ToyfmtSpyRequiredFG, result, feature


class TestRequiredOptionRoute:
    @pytest.mark.parametrize(
        ("feature", "groups", "checked", "dac"),
        [
            (Feature(COL), (ToyRequiredOptionFG,), ToyRequiredOptionFG, toy_dac(h1={COL: [1]})),
            (
                Feature("toyfmt_conn__knows", Options({"ToySourceFG": {"toyfmt_conn__knows": [1]}})),
                (_RequiredDeclaredFG, ToySourceFG),
                _RequiredDeclaredFG,
                toy_dac(h1={"toyfmt_conn__knows": [1]}),
            ),
        ],
        ids=["undeclared_name", "foreign_pointer"],
    )
    def test_declines_without_the_required_option(
        self, feature: Feature, groups: tuple[type, ...], checked: type, dac: DataAccessCollection
    ) -> None:
        result = _identify(feature, dac, *groups)

        assert checked not in result.eliminations
        if checked is ToyRequiredOptionFG:
            assert result.identified == {}

    @pytest.mark.parametrize(
        ("feature", "group", "dac"),
        [
            (Feature("toyfmt_conn__knows"), _RequiredDeclaredFG, toy_dac(h1={"toyfmt_conn__knows": [1]})),
            (Feature(COL, feature_group=ToyRequiredOptionFG), ToyRequiredOptionFG, toy_dac(h1={COL: [1]})),
        ],
        ids=["declared_name", "pointed"],
    )
    def test_missing_required_option_records_an_input_data_rejection(
        self, feature: Feature, group: type, dac: DataAccessCollection
    ) -> None:
        result = _identify(feature, dac, group)

        assert result.identified == {}
        elimination = result.eliminations[group]
        assert elimination.stage == "input_data"
        assert "needs the option 'toyfmt_required'" in elimination.reason
        assert elimination.code is CoreDeclineCode.REQUIRED_OPTION_ABSENT

    def test_required_option_presence_points_the_route(self) -> None:
        feature = Feature(COL, Options({"toyfmt_required": "yes"}))
        assert _claims(feature, toy_dac(h1={COL: [1]}), ToyRequiredOptionFG)


class _ToyAliasFG(ToySourceFG):
    """Source group whose data_access_name() is an alias distinct from its class name."""

    @classmethod
    def data_access_name(cls) -> str:
        return "toyfmt_alias"


class TestAliasedGroupPointing:
    @pytest.mark.parametrize(
        ("key", "pointed"),
        [("_ToyAliasFG", True), (_ToyAliasFG, True), ("toyfmt_alias", False)],
        ids=["class_name_string", "class_object", "alias_string"],
    )
    def test_only_the_class_name_forms_point_an_aliasing_group(self, key: Any, pointed: bool) -> None:
        feature = Feature(COL, Options({key: {COL: [1]}}))

        assert _claims(feature, None, _ToyAliasFG) is pointed
        assert _ToyAliasFG.is_pointed(COL, feature.options, None) is pointed


class TestPointedButMissingAborts:
    def test_class_name_key_source_lacking_the_column_raises(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"other": [1]}}))
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceFG), None, None)
        message = str(exc_info.value)
        assert "ToySourceFG" in message
        assert "scoped:toy" in message
        assert COL in message
        assert "other" in message
        error = exc_info.value
        assert isinstance(error, ValueError)
        assert error.feature_name == COL
        assert error.result.identified == {}
        elimination = error.result.eliminations[ToySourceFG]
        assert elimination.stage == "input_data"
        assert elimination.reason in message
        assert elimination.code is CoreDeclineCode.COLUMN_NOT_FOUND

    def test_pointed_missing_column_through_run_all_raises_feature_resolution_error(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"other": [1]}}))
        with pytest.raises(FeatureResolutionError, match="ToySourceFG"):
            mloda.run_all(
                [feature],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({ToySourceFG}),
            )

    def test_pointed_missing_column_is_projected_by_diagnose(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"other": [1]}}))
        diagnosis = mloda.diagnose(
            [feature],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ToySourceFG}),
        )
        assert diagnosis.complete is False
        assert diagnosis.feature_name == COL
        assert diagnosis.message is not None
        assert "ToySourceFG" in diagnosis.message
        assert "other" in diagnosis.message
        assert diagnosis.failed_result is not None
        assert diagnosis.failed_result.eliminations[ToySourceFG].code is CoreDeclineCode.COLUMN_NOT_FOUND

    def test_handle_alone_narrows_but_does_not_escalate_a_missing_column(self) -> None:
        feature = Feature(COL, Options({"data_access_handle": "h1"}))
        dac = toy_dac(h1={"other": [1]}, h2={COL: [1]})
        result = _identify(feature, dac, ToySourceFG)
        assert result.identified == {}
        assert "h1:toy" in result.eliminations[ToySourceFG].reason
        assert result.eliminations[ToySourceFG].code is CoreDeclineCode.COLUMN_NOT_FOUND

    def test_abort_does_not_fall_through_to_the_other_candidate(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"other": [1]}}))
        dac = toy_dac(h1={COL: [1]})
        assert _claims(Feature(COL), dac, ToyOtherSourceFG)
        with pytest.raises(FeatureResolutionError, match="ToySourceFG"):
            evaluate_or_raise(feature, _plugins(ToySourceFG, ToyOtherSourceFG), None, dac)


_VALUE_KEY = "toyfmt_mode"
_BAD_VALUE = "toyfmt_bad_mode"


class _ValueCheckedFG(ToySourceFG):
    """A pointed-at source group whose later PROPERTY_MAPPING value check can fail."""

    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec]] = {
        _VALUE_KEY: PropertySpec("Mode", allowed_values={"good": "Good mode"}, context=True, strict_validation=True),
    }


class _PlainRootColFG(FeatureGroup):
    """Plain root (non-source) group claiming COL by its own rules."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {COL}

    @classmethod
    def input_features(cls, options: Options, feature_name: FeatureName) -> None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


class TestPointedGroupValueFailureIsNotADecline:
    def test_later_value_failure_is_reported_not_a_source_decline(self) -> None:
        feature = Feature(COL, Options({"_ValueCheckedFG": {COL: [1]}, _VALUE_KEY: _BAD_VALUE}))
        result = _identify(feature, None, _ValueCheckedFG)

        assert result.identified == {}
        elimination = result.eliminations[_ValueCheckedFG]
        assert elimination.stage == "value_rejection"
        assert f"'{_BAD_VALUE}' not found in mapping for '{_VALUE_KEY}'" in elimination.reason
        assert "matched nothing" not in elimination.reason

    def test_a_valid_value_still_claims(self) -> None:
        feature = Feature(COL, Options({"_ValueCheckedFG": {COL: [1]}, _VALUE_KEY: "good"}))

        assert _claims(feature, None, _ValueCheckedFG)

    def test_plain_root_group_wins_when_the_pointed_group_vetoes_a_value(self) -> None:
        """A pointed decline is not final: a plain root group claiming the name wins."""
        options = Options({"_ValueCheckedFG": {COL: [1]}, _VALUE_KEY: _BAD_VALUE})
        result = _identify(Feature(COL, options), None, _ValueCheckedFG, _PlainRootColFG)

        assert set(result.identified) == {_PlainRootColFG}
        assert _ValueCheckedFG in result.eliminations


_REQ_KEY = "toyfmt_req"
_COND_KEY = "toyfmt_cond"
_EQ_KEY = "toyfmt_eq"
_EQ_SECRET = "toyfmt-s3cr3t"  # nosec B105


class _ReqMixin:
    """Plain mixin holding a required key and a required_when key."""

    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec]] = {
        _REQ_KEY: PropertySpec("Required"),
        _COND_KEY: PropertySpec("Conditional", default=None, required_when=lambda options: True),
    }


class _ReqViaMixinFG(_ReqMixin, ToySourceFG):
    """Declares its own mapping, so the mixin keys reach it through the merge."""

    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec]] = {"toyfmt_opt": PropertySpec("Optional", default=None)}


class _ElementValidatedFG(ToySourceFG):
    PROPERTY_MAPPING: ClassVar[dict[str, PropertySpec]] = {
        _VALUE_KEY: PropertySpec(
            "Mode",
            allowed_values={"a": "A"},
            context=True,
            strict_validation=True,
            element_validator=lambda value: value == "b",
        ),
    }


class _RaisingEqValue:
    """Hashable value whose equality check raises with a secret in the message."""

    def __init__(self, error: type[Exception]) -> None:
        self.error = error

    def __eq__(self, other: object) -> bool:
        raise self.error(f"leak {_EQ_SECRET}")

    def __hash__(self) -> int:
        return 1


def _eq_group(name: str, allowed: tuple[Any, ...]) -> type:
    spec = PropertySpec("Eq", allowed_values=allowed, context=True, strict_validation=True)
    return type(name, (ToySourceFG,), {"PROPERTY_MAPPING": {_EQ_KEY: spec}})


_EQ_ELEMENT_GROUPS: dict[type[Exception], type] = {
    ValueError: _eq_group("_EqElementValueErrorFG", (_RaisingEqValue(ValueError),)),
    RuntimeError: _eq_group("_EqElementRuntimeErrorFG", (_RaisingEqValue(RuntimeError),)),
}
_EqValueFG = _eq_group("_EqValueFG", ("a",))


class TestPropertyMappingMatching:
    @pytest.mark.parametrize("absent", [_REQ_KEY, _COND_KEY])
    def test_mixin_keys_decline_when_absent_and_claim_when_present(self, absent: str) -> None:
        keys = {_REQ_KEY: "x", _COND_KEY: "y"}
        pointer = {"_ReqViaMixinFG": {COL: [1]}}

        assert _claims(Feature(COL, Options({**pointer, **keys})), None, _ReqViaMixinFG)

        del keys[absent]
        result = _identify(Feature(COL, Options({**pointer, **keys})), None, _ReqViaMixinFG)
        assert result.identified == {}
        elimination = result.eliminations[_ReqViaMixinFG]
        assert elimination.stage == "value_rejection"
        assert absent in elimination.reason

    def test_a_value_the_element_validator_accepts_claims_despite_the_allowed_values(self) -> None:
        feature = Feature(COL, Options({"_ElementValidatedFG": {COL: [1]}, _VALUE_KEY: "b"}))

        assert _claims(feature, None, _ElementValidatedFG)

    def test_a_value_the_element_validator_rejects_is_a_value_rejection(self) -> None:
        feature = Feature(COL, Options({"_ElementValidatedFG": {COL: [1]}, _VALUE_KEY: "a"}))
        result = _identify(feature, None, _ElementValidatedFG)

        assert result.identified == {}
        assert result.eliminations[_ElementValidatedFG].stage == "value_rejection"

    @pytest.mark.parametrize("error", [ValueError, RuntimeError])
    @pytest.mark.parametrize("direction", ["element_raises", "value_raises"])
    def test_a_raising_eq_in_the_membership_check_is_a_clean_rejection(
        self, error: type[Exception], direction: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        group, value = (
            (_EQ_ELEMENT_GROUPS[error], "a") if direction == "element_raises" else (_EqValueFG, _RaisingEqValue(error))
        )
        feature = Feature(COL, Options({group.__name__: {COL: [1]}, _EQ_KEY: value}))

        caplog.set_level(logging.DEBUG)
        result = _identify(feature, None, group)

        assert result.identified == {}
        elimination = result.eliminations[group]
        assert elimination.stage == "value_rejection"
        assert _EQ_SECRET not in elimination.reason
        assert not any(_EQ_SECRET in record.getMessage() for record in caplog.records)
        if error is RuntimeError:
            warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
            assert any("RuntimeError" in m and _EQ_KEY in m for m in warnings)


class TestTwoPointedGroups:
    OPTIONS = {"_ValueCheckedFG": {COL: [1]}, "ToyOtherSourceFG": {COL: [2]}}

    @pytest.mark.parametrize(
        "order",
        [(_ValueCheckedFG, ToyOtherSourceFG), (ToyOtherSourceFG, _ValueCheckedFG)],
        ids=["vetoed_first", "vetoed_last"],
    )
    def test_the_vetoed_group_leaves_the_other_groups_pair_recorded(self, order: tuple[type, type]) -> None:
        feature = Feature(COL, Options({**self.OPTIONS, _VALUE_KEY: _BAD_VALUE}))

        result = _identify(feature, None, *order)

        assert set(result.identified) == {ToyOtherSourceFG}
        pair = feature.input_data_match
        assert pair is not None
        assert pair[0] is ToyOtherSourceFG
        assert pair[1].access == {COL: [2]}

    def test_two_valid_pointed_groups_are_ambiguous(self) -> None:
        feature = Feature(COL, Options({**self.OPTIONS, _VALUE_KEY: "good"}))

        with pytest.raises(ValueError, match="Multiple feature groups") as exc_info:
            evaluate_or_raise(feature, _plugins(_ValueCheckedFG, ToyOtherSourceFG), None, None)
        assert "_ValueCheckedFG" in str(exc_info.value)
        assert "ToyOtherSourceFG" in str(exc_info.value)
        fix_lines = [line for line in str(exc_info.value).split("\n") if "To pick one source" in line]
        assert fix_lines == ["To pick one source, use feature_group= or a data_access_handle."]


class TestPointedMissingColumnText:
    def test_fix_text_is_one_sentence_without_the_ambiguity_fix(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"other": [1]}}))
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceFG), None, None)
        message = str(exc_info.value)
        assert "column_to_file" not in message
        assert message.count(" or ") == 1

    def test_long_column_list_is_truncated_to_twenty_names(self) -> None:
        columns = {f"toyfmt_c{i:02d}": [i] for i in range(25)}
        feature = Feature(COL, Options({"ToySourceFG": columns}))
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceFG), None, None)
        message = str(exc_info.value)
        assert "toyfmt_c00" in message
        assert "toyfmt_c19" in message
        assert "toyfmt_c20" not in message
        assert "... and 5 more" in message


class TestBoundedScrubbedMissingColumnText:
    def test_unpointed_sources_beyond_five_are_counted_not_named(self) -> None:
        dac = toy_dac(**{f"h{i}": {"other": [i]} for i in range(1, 8)})
        reason = _identify(Feature(COL), dac, ToySourceFG).eliminations[ToySourceFG].reason
        assert "h5:toy" in reason
        assert "h6:toy" not in reason
        assert "h7:toy" not in reason
        assert "and 2 more" in reason

    def test_pointed_column_names_are_scrubbed_before_they_are_listed(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"token=toyfmt-secret-1234": [1]}}))
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceFG), None, None)
        assert "toyfmt-secret-1234" not in str(exc_info.value)

    def test_pointed_column_names_are_clipped(self) -> None:
        long_name = "toyfmt_long_" + "x" * 100
        feature = Feature(COL, Options({"ToySourceFG": {long_name: [1]}}))
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceFG), None, None)
        assert long_name not in str(exc_info.value)
        assert long_name[:40] in str(exc_info.value)

    def test_the_several_sources_abort_is_scrubbed(self) -> None:
        dac = toy_dac(h1={COL: [1]}, h2={COL: [2]})
        with pytest.raises(ValueError) as exc_info:
            evaluate_or_raise(Feature(COL), _plugins(_SecretFixTextFG), None, dac)
        message = str(exc_info.value)
        assert "h1:toy" in message
        assert "toyfmt-secret-1234" not in message


class _SecretFixTextFG(ToySourceFG):
    @classmethod
    def ambiguity_fix(
        cls, feature_name: str, matches: list[SourceMatch], data_access_collection: DataAccessCollection | None
    ) -> str:
        return "retry with token=toyfmt-secret-1234."


class TestAmbiguousSources:
    def test_two_fitting_sources_raise_naming_both_and_the_fix(self) -> None:
        dac = toy_dac(h1={COL: [1]}, h2={COL: [2]})
        with pytest.raises(ValueError) as exc_info:
            evaluate_or_raise(Feature(COL), _plugins(ToySourceFG), None, dac)
        message = str(exc_info.value)
        assert "ToySourceFG" in message
        assert "h1:toy" in message
        assert "h2:toy" in message
        assert "feature_group=" not in message
        assert "data_access_handle" in message
        assert "column_to_file" not in message

    def test_a_contained_ambiguity_records_its_candidates_and_code(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        dac = toy_dac(h1={COL: [1]}, h2={COL: [2]})
        with feature_group_scope(ToySourceFG, contain_aborts=True):
            assert ToySourceFG._matches_by_default_rules(COL, Options(), dac) is False

        rejection = rejection_window["ToySourceFG"]
        assert rejection.code is CoreDeclineCode.AMBIGUOUS_SOURCE
        assert rejection.candidates == ("h1:toy", "h2:toy")

    def test_data_access_handle_resolves_the_ambiguity(self) -> None:
        feature = Feature(COL, Options({"data_access_handle": "h2"}))
        evaluate_or_raise(feature, _plugins(ToySourceFG), None, toy_dac(h1={COL: [1]}, h2={COL: [2]}))
        pair = feature.input_data_match
        assert pair is not None
        assert pair[1] == SourceMatch(source="h2:toy", access=None)

    def test_a_handle_request_and_a_plain_request_for_one_column_both_plan(self) -> None:
        requests: list[Feature | str] = [Feature(COL, Options(context={"data_access_handle": "h1"})), COL]
        result = mloda.run_all(
            requests,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ToySourceFG}),
            data_access_collection=toy_dac(h1={COL: [1]}),
        )
        assert [column_values([table], COL) for table in result] == [[1]] * len(result)


class TestSubclassTakeover:
    def test_subclass_wins_and_records_its_own_pair(self) -> None:
        feature = Feature(COL, feature_group=ToySourceFG)
        result = evaluate_or_raise(feature, _plugins(ToySourceFG, ToySourceSubFG), None, toy_dac(h1={COL: [1]}))

        assert next(iter(result.identified)) is ToySourceSubFG
        assert result.specialized_from == (ToySourceFG,)
        pair = feature.input_data_match
        assert pair is not None
        assert pair[0] is ToySourceSubFG
        assert pair[1] == SourceMatch(source="h1:toy", access=None)


class TestPlanIdentity:
    def test_two_sources_of_one_group_make_two_steps_naming_group_and_source(self) -> None:
        dac = toy_dac(h1={"toyfmt_a": [1]}, h2={"toyfmt_b": [2]})
        session = mloda.prepare(
            [Feature("toyfmt_a"), Feature("toyfmt_b")],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ToySourceFG}),
            data_access_collection=dac,
        )

        steps = [s for s in session.resolved_plan() if s.step_kind == "compute"]

        assert len(steps) == 2
        assert {s.feature_group for s in steps} == {ToySourceFG}
        assert {s.data_access_identity for s in steps} == {"h1:toy", "h2:toy"}
        assert {s.feature_names for s in steps} == {("toyfmt_a",), ("toyfmt_b",)}

    def test_two_features_of_one_source_share_one_step(self) -> None:
        dac = toy_dac(h1={"toyfmt_a": [1], "toyfmt_b": [2]})
        session = mloda.prepare(
            [Feature("toyfmt_a"), Feature("toyfmt_b")],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ToySourceFG}),
            data_access_collection=dac,
        )

        steps = [s for s in session.resolved_plan() if s.step_kind == "compute"]

        assert len(steps) == 1
        assert steps[0].data_access_identity == "h1:toy"


class _ToyUnservedFramework(ComputeFramework):
    """Uniquely named framework no candidate serves, so a pin on it eliminates every candidate."""


class _TakeoverChildFG(ToySourceFG):
    """Reads its source through the parent's pointer key and finds the column that source lacks."""

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        for key in cls.pointer_keys():
            scoped = options.get(key)
            if scoped is not None:
                return [SourceMatch(source="scoped:toy", access=scoped)]
        return []

    @classmethod
    def has_column(cls, match: SourceMatch, column: str) -> bool | None:
        return column == COL


class _RaisingInputsFG(FeatureGroup):
    """Criteria-matches one name but its input_features raises."""

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        return str(feature_name) == "toyfmt_typo_probe"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        raise ValueError("input_features failed")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


class _ComputingColFG(FeatureGroup):
    """Computing (non-root) candidate for COL."""

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        return str(feature_name) == COL

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("toyfmt_input")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


DERIVED_DOUBLED = "fpg_x_doubled"


class _DoubledFpgXFG(FeatureGroup):
    """Derived group doubling fpg_x, matching only its own name."""

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        return str(feature_name) == DERIVED_DOUBLED

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]] | None:
        return {PyArrowTable}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature("fpg_x")}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({DERIVED_DOUBLED: pc.multiply(data["fpg_x"], 2)})


class _AbstractToyMid(ToySourceBase):
    """Abstract shared base: naming it as a scope must not point at its subclasses."""

    @classmethod
    @abstractmethod
    def marker(cls) -> str: ...


class _MidHasColumn(_AbstractToyMid):
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.CHECKED, True),)

    @classmethod
    def marker(cls) -> str:
        return "a"


class _MidLacksColumn(_AbstractToyMid):
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.CHECKED, True),)

    @classmethod
    def columns(cls, match: SourceMatch) -> list[str]:
        return ["toyfmt_other"]

    @classmethod
    def marker(cls) -> str:
        return "b"


_FAMILY_OWN_REASON = "toyfmt sibling credential check failed"


class _FamilyLacksSourceFG(ToySourceFG):
    """Sibling under a concrete base: finds a source only when its own key is in the options."""

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        if cls.get_class_name() in options:
            return super().find_sources(route, feature_name, options, data_access_collection)
        return []


class _FamilyRecordingFG(ToySourceFG):
    """Sibling under a concrete base that records its own reason before finding nothing."""

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        record_match_rejection(cls.get_class_name(), _FAMILY_OWN_REASON, INPUT_DATA_STAGE)
        return []


class _FamilyDeclaredSubFG(ToyDeclaredFG):
    pass


class _NoSourceFG(ToySourceFG):
    """Finds no source and records nothing, however it is pointed at."""

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        return []


class _NoSourceSubFG(_NoSourceFG):
    pass


class _OverridePointedFG(_NoSourceFG):
    """Its own is_pointed override points it, independent of scope and keys."""

    @classmethod
    def is_pointed(
        cls, feature_name: str, options: Options, data_access_collection: DataAccessCollection | None
    ) -> bool:
        return True


class _RequiredOptionSubFG(ToyRequiredOptionFG):
    pass


class _FamilyNoColumnFG(ToySourceFG):
    @classmethod
    def columns(cls, match: SourceMatch) -> list[str]:
        return ["toyfmt_other"]


class _FamilyColumnsUnknownFG(ToySourceFG):
    @classmethod
    def columns(cls, match: SourceMatch) -> list[str] | None:
        return None


class _FamilyCountingFG(ToySourceFG):
    finds: ClassVar[int] = 0

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        cls.finds += 1
        return super().find_sources(route, feature_name, options, data_access_collection)


class TestScopePointingRefinement:
    SCOPES = [ToySourceFG, "ToySourceFG"]

    @pytest.mark.parametrize("scope", SCOPES)
    def test_a_family_only_sibling_that_finds_no_source_records_nothing(self, scope: object) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, toy_dac(h1={COL: [1]}), ToySourceSubFG, _FamilyLacksSourceFG)

        assert set(result.identified) == {ToySourceSubFG}
        assert _FamilyLacksSourceFG not in result.eliminations

    @pytest.mark.parametrize("scope", SCOPES)
    def test_the_scoped_base_keeps_its_own_reason_and_the_sibling_records_none(self, scope: object) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, None, ToySourceFG, _FamilyLacksSourceFG)

        assert result.identified == {}
        assert "ToySourceFG was pointed at but found no source" in result.eliminations[ToySourceFG].reason
        assert result.eliminations[ToySourceFG].code is CoreDeclineCode.SOURCE_NOT_FOUND
        assert _FamilyLacksSourceFG not in result.eliminations

    @pytest.mark.parametrize("scope", SCOPES)
    def test_a_family_only_sibling_keeps_a_reason_it_records_itself(self, scope: object) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, None, _FamilyRecordingFG)

        assert result.eliminations[_FamilyRecordingFG].reason == _FAMILY_OWN_REASON

    @pytest.mark.parametrize("scope", [ToyDeclaredFG, "ToyDeclaredFG"])
    def test_a_family_only_declared_sibling_with_an_undeclared_name_records_nothing(self, scope: object) -> None:
        feature = Feature("toyfmt_undeclared", feature_group=scope)  # type: ignore[arg-type]
        dac = toy_dac(h1={"toyfmt_undeclared": [1]})
        result = _identify(feature, dac, ToyDeclaredFG, _FamilyDeclaredSubFG)

        assert result.eliminations[ToyDeclaredFG].code is CoreDeclineCode.NAME_NOT_DECLARED
        assert _FamilyDeclaredSubFG not in result.eliminations

    @pytest.mark.parametrize("scope", [ToyDeclaredFG, "ToyDeclaredFG"])
    def test_a_family_only_declared_sibling_with_a_declared_name_and_no_source_records_nothing(
        self, scope: object
    ) -> None:
        feature = Feature("toyfmt_declared_col", feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, None, ToyDeclaredFG, _FamilyDeclaredSubFG)

        assert result.eliminations[ToyDeclaredFG].code is CoreDeclineCode.SOURCE_NOT_FOUND
        assert _FamilyDeclaredSubFG not in result.eliminations

    def test_a_sibling_under_a_family_scope_with_an_ancestor_key_still_records_source_not_found(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {COL: [1]}}), feature_group=ToySourceFG)
        result = _identify(feature, None, _NoSourceSubFG)

        assert result.eliminations[_NoSourceSubFG].code is CoreDeclineCode.SOURCE_NOT_FOUND

    @pytest.mark.parametrize("scope", SCOPES)
    def test_an_override_pointed_sibling_under_a_family_scope_still_records_source_not_found(
        self, scope: object
    ) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, None, _OverridePointedFG)

        assert "was pointed at but found no source" in result.eliminations[_OverridePointedFG].reason
        assert result.eliminations[_OverridePointedFG].code is CoreDeclineCode.SOURCE_NOT_FOUND

    @pytest.mark.parametrize("scope", [ToyRequiredOptionFG, "ToyRequiredOptionFG"])
    def test_a_family_only_sibling_missing_a_required_option_records_nothing(self, scope: object) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, toy_dac(h1={COL: [1]}), _RequiredOptionSubFG)

        assert _RequiredOptionSubFG not in result.eliminations

    @pytest.mark.parametrize("scope", [_AbstractToyMid, "_AbstractToyMid"])
    def test_abstract_base_scope_does_not_point_so_the_lacking_sibling_declines(self, scope: object) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = evaluate_or_raise(feature, _plugins(_MidHasColumn, _MidLacksColumn), None, toy_dac(h1={COL: [1]}))

        assert set(result.identified) == {_MidHasColumn}

    @pytest.mark.parametrize("scope", [_AbstractToyMid, "_AbstractToyMid"])
    def test_abstract_base_scope_with_no_source_lists_no_abstract_near_miss(self, scope: object) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(_AbstractToyMid, _MidHasColumn), None, None)

        assert str(exc_info.value) == (
            "No feature groups found for feature name: 'toyfmt_col'. Scoped to feature group: '_AbstractToyMid'."
            "\nUse resolve_feature(name, options=..., feature_group=...) to debug feature resolution."
            f"\nFor troubleshooting guide, see: {TROUBLESHOOTING_URL}"
        )

    @pytest.mark.parametrize(
        ("scope", "accessible"),
        [(_AbstractToyMid, ToySourceFG), (_MidLacksColumn, _MidLacksColumn)],
        ids=["abstract", "accessible"],
    )
    def test_an_abstract_or_accessible_scope_group_captures_no_exclusion(self, scope: type, accessible: type) -> None:
        feature = Feature(COL, feature_group=scope)
        excluded = {scope: "disabled by the PluginCollector"}

        result = IdentifyFeatureGroupClass.evaluate(feature, _plugins(accessible), None, None, excluded=excluded)

        assert result.failure_kind == "none"
        assert result.facts.scope_exclusions == ()

    @pytest.mark.parametrize("scope", SCOPES)
    @pytest.mark.parametrize(
        ("lacking", "code"),
        [
            (_FamilyNoColumnFG, CoreDeclineCode.COLUMN_NOT_FOUND),
            (_FamilyColumnsUnknownFG, CoreDeclineCode.COLUMNS_UNKNOWN),
        ],
    )
    def test_a_family_only_sibling_lacking_the_column_declines_beside_a_serving_sibling(
        self, scope: object, lacking: type[ToySourceFG], code: CoreDeclineCode
    ) -> None:
        feature = Feature(COL, feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, toy_dac(h1={COL: [1]}), ToySourceSubFG, lacking)

        assert set(result.identified) == {ToySourceSubFG}
        assert result.eliminations[lacking].code is code

    def test_concrete_ancestor_scope_sole_candidate_reports_the_missing_column(self) -> None:
        feature = Feature(COL, feature_group=ToySourceFG)
        with pytest.raises(FeatureResolutionError, match="h1:toy") as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceSubFG), None, toy_dac(h1={"other": [1]}))

        assert exc_info.value.result.eliminations[ToySourceSubFG].code is CoreDeclineCode.COLUMN_NOT_FOUND

    @pytest.mark.parametrize("scope", SCOPES)
    def test_a_family_only_group_with_query_text_declines_without_probing(self, scope: object) -> None:
        _FamilyCountingFG.finds = 0
        feature = Feature(COL, Options({"query_text": "select 1"}), feature_group=scope)  # type: ignore[arg-type]
        result = _identify(feature, None, _FamilyCountingFG)

        elimination = result.eliminations[_FamilyCountingFG]
        assert elimination.code is CoreDeclineCode.NO_QUERY_ROUTE
        assert "query_text is set, but _FamilyCountingFG lists no query route" in elimination.reason
        assert _FamilyCountingFG.finds == 0

    def test_a_group_scoped_by_its_own_name_with_query_text_still_aborts(self) -> None:
        feature = Feature(COL, Options({"query_text": "select 1"}), feature_group=ToySourceSubFG)
        with pytest.raises(FeatureResolutionError, match="query_text is set, but ToySourceSubFG lists no query route"):
            evaluate_or_raise(feature, _plugins(ToySourceSubFG), None, None)

    def test_scope_naming_the_candidate_itself_points(self) -> None:
        feature = Feature(COL, feature_group=_MidLacksColumn)
        with pytest.raises(FeatureResolutionError, match="h1:toy"):
            evaluate_or_raise(feature, _plugins(_MidLacksColumn), None, toy_dac(h1={COL: [1]}))


class TestPointingIsExplicitOnly:
    """Group options reach derived features' inputs: only the class-name key and a feature_group= scope point."""

    DERIVED = "toyfmt_col__sum_aggr"

    @pytest.mark.parametrize("fg", [ToySourceFG, ToyOpenFG])
    def test_handle_on_a_derived_feature_resolves_to_the_aggregation(self, fg: type) -> None:
        feature = Feature(self.DERIVED, Options(group={"data_access_handle": "h1"}))
        result = evaluate_or_raise(feature, _plugins(fg, AggregatedFeatureGroup), None, toy_dac(h1={COL: [1, 2]}))

        assert set(result.identified) == {AggregatedFeatureGroup}

    def test_required_option_route_does_not_escalate_a_missing_column(self) -> None:
        feature = Feature(self.DERIVED, Options({"toyfmt_required": "yes"}))
        result = evaluate_or_raise(
            feature,
            _plugins(ToyRequiredOptionFG, AggregatedFeatureGroup),
            None,
            toy_dac(h1={COL: [1]}),
        )

        assert set(result.identified) == {AggregatedFeatureGroup}


_DERIVED = "toyfmt_col__sum_aggr"


class _PlainClaimsDerived(FeatureGroup):
    """Non-source survivor claiming the derived name."""

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        return str(feature_name) == _DERIVED

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


class TestPointedGroupDefersToAComputingCandidate:
    DERIVED = _DERIVED

    @pytest.mark.parametrize("fg", [ToySourceFG, ToyRequiredOptionFG])
    def test_class_name_key_on_a_derived_feature_resolves_to_the_aggregation(self, fg: type) -> None:
        feature = Feature(self.DERIVED, Options({fg.__name__: {COL: [1, 2]}, "toyfmt_required": "yes"}))
        result = evaluate_or_raise(feature, _plugins(fg, AggregatedFeatureGroup), None, None)

        assert set(result.identified) == {AggregatedFeatureGroup}
        elimination = result.eliminations[fg]
        assert elimination.stage == "input_data"
        assert "is in none of the sources" in elimination.reason
        assert elimination.code is CoreDeclineCode.COLUMN_NOT_FOUND

    @pytest.mark.parametrize(
        ("name", "groups", "dac"),
        [
            ("toyfmt_unclaimed", (ToySourceFG, AggregatedFeatureGroup), None),
            (_DERIVED, (ToySourceFG, _PlainClaimsDerived, AggregatedFeatureGroup), None),
        ],
        ids=["no_other_claimant", "another_reader_survives"],
    )
    def test_pointed_reader_still_aborts(
        self, name: str, groups: tuple[type, ...], dac: DataAccessCollection | None
    ) -> None:
        feature = Feature(name, Options({"ToySourceFG": {COL: [1]}, "toyfmt_required": "yes"}))
        with pytest.raises(FeatureResolutionError, match=rf"column '{name}' is in none of the sources of ToySourceFG"):
            evaluate_or_raise(feature, _plugins(*groups), None, dac)

    def test_computing_candidate_eliminated_later_still_counts_as_computed(self) -> None:
        feature = Feature(
            self.DERIVED,
            Options({"ToySourceFG": {COL: [1, 2]}}),
            compute_framework=_ToyUnservedFramework.get_class_name(),
        )
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToySourceFG, AggregatedFeatureGroup), None, None)

        result = exc_info.value.result
        assert result.identified == {}
        assert result.eliminations[AggregatedFeatureGroup].stage == "framework_pin"

    def test_pointed_reader_aborts_when_the_other_claimant_input_features_raises(self) -> None:
        feature = Feature("toyfmt_typo_probe", Options({"ToySourceFG": {COL: [1]}}))
        with pytest.raises(
            FeatureResolutionError, match="column 'toyfmt_typo_probe' is in none of the sources of ToySourceFG"
        ):
            evaluate_or_raise(feature, _plugins(ToySourceFG, _RaisingInputsFG), None, None)

    def test_strictness_holds_per_deferring_group_despite_another_groups_takeover(self) -> None:
        options = Options({"ToySourceFG": {"other": [1]}, "ToyOtherSourceFG": {"other": [1]}})
        feature = Feature(COL, options, compute_framework=PyArrowTable.get_class_name())
        plugins: FeatureGroupEnvironmentMapping = {
            ToySourceFG: {PyArrowTable},
            ToyOtherSourceFG: {PyArrowTable},
            _TakeoverChildFG: {PyArrowTable},
            _ComputingColFG: {_ToyUnservedFramework},
        }
        with pytest.raises(FeatureResolutionError, match="is in none of the sources of ToyOtherSourceFG"):
            evaluate_or_raise(feature, plugins, None, None)

    def test_pointed_parent_defers_to_its_surviving_subclass(self) -> None:
        feature = Feature(COL, Options({"ToySourceFG": {"other": [1]}}))
        result = evaluate_or_raise(feature, _plugins(ToySourceFG, _TakeoverChildFG), None, None)

        assert set(result.identified) == {_TakeoverChildFG}
        assert result.eliminations[ToySourceFG].stage == "input_data"


class _OpenDeclaringDerivedFG(ToyOpenFG):
    """Open route that also declares the derived name."""

    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return frozenset({_DERIVED})


class TestOpenClaimDefersToAComputingCandidate:
    DERIVED = _DERIVED

    def test_open_group_declaring_the_derived_name_does_not_step_aside(self) -> None:
        feature = Feature(_DERIVED, Options({"_OpenDeclaringDerivedFG": {COL: [1, 2]}}))
        with pytest.raises(ValueError, match="Multiple feature groups found"):
            evaluate_or_raise(feature, _plugins(_OpenDeclaringDerivedFG, AggregatedFeatureGroup), None, None)

    def _open_feature(self, name: str, **kwargs: Any) -> Feature:
        return Feature(name, Options({"ToyOpenFG": {COL: [1, 2]}}), **kwargs)

    @pytest.mark.parametrize(
        "name",
        [_DERIVED, "toyfmt_col__sum_aggr__max_aggr", "ToyOpenFG_x__sum_aggr"],
        ids=["derived", "chained", "class_prefixed"],
    )
    def test_pointed_open_group_steps_aside_for_the_aggregation(self, name: str) -> None:
        result = evaluate_or_raise(self._open_feature(name), _plugins(ToyOpenFG, AggregatedFeatureGroup), None, None)

        assert set(result.identified) == {AggregatedFeatureGroup}
        elimination = result.eliminations[ToyOpenFG]
        assert elimination.stage == "input_data"
        assert "AggregatedFeatureGroup" in elimination.reason
        assert "feature_group=" in elimination.reason
        assert "ToyOpenFG" in elimination.reason

    def test_computing_candidate_eliminated_later_still_masks_the_open_claim(self) -> None:
        feature = self._open_feature(self.DERIVED, compute_framework=_ToyUnservedFramework.get_class_name())
        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(ToyOpenFG, AggregatedFeatureGroup), None, None)

        result = exc_info.value.result
        assert result.identified == {}
        assert result.eliminations[AggregatedFeatureGroup].stage == "framework_pin"

    def test_feature_group_scope_lets_the_open_group_claim_the_derived_name(self) -> None:
        feature = self._open_feature(self.DERIVED, feature_group=ToyOpenFG)
        result = evaluate_or_raise(feature, _plugins(ToyOpenFG, AggregatedFeatureGroup), None, None)

        assert set(result.identified) == {ToyOpenFG}

    def test_another_plain_claimant_still_makes_the_name_ambiguous(self) -> None:
        groups = (ToyOpenFG, _PlainClaimsDerived, AggregatedFeatureGroup)
        with pytest.raises(ValueError, match="Multiple feature groups found"):
            evaluate_or_raise(self._open_feature(self.DERIVED), _plugins(*groups), None, None)

    def test_open_route_on_a_leaf_name_still_claims(self) -> None:
        result = evaluate_or_raise(self._open_feature(COL), _plugins(ToyOpenFG, AggregatedFeatureGroup), None, None)

        assert set(result.identified) == {ToyOpenFG}

    def test_pointed_open_group_steps_aside_for_the_base_of_a_declared_part(self) -> None:
        name = _COL_PART_BASE + "~value"
        result = mloda.run_all(
            [self._open_feature(name)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ToyOpenFG, _PartOfColFG}),
        )

        assert column_values(result, name) == [10, 20]

    def test_open_group_keeps_the_part_name_when_the_part_group_cannot_resolve(self) -> None:
        feature = self._open_feature(_COL_PART_BASE + "~value")
        result = evaluate_or_raise(feature, _plugins(ToyOpenFG, _PartOfColRaisingFG), None, None)

        assert set(result.identified) == {ToyOpenFG}


_PART_BASE = "toyfmt_pbase"
_PART_NAME = _PART_BASE + "~value"
_COL_PART_BASE = COL + "__part"


class _PartOnlyFG(FeatureGroup):
    """Matches only the base name; the whole name is read as an output part."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_PART_BASE}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return set()

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


class _PartOfColFG(FeatureGroup):
    """Computes the base toyfmt_col__part from COL and declares the part value."""

    OUTPUT_PARTS = ("value",)

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_COL_PART_BASE}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(COL)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column(_COL_PART_BASE + "~value", pc.multiply(data[COL], 10))

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class _PartOfColRaisingFG(_PartOfColFG):
    """The part group whose input chain cannot resolve."""

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        raise ValueError("input_features failed")


class TestSearchedRouteDefersToAComputingCandidate:
    @staticmethod
    def _dac() -> DataAccessCollection:
        return toy_dac(h1={_DERIVED: [1], COL: [1, 2]})

    def test_unpointed_searched_route_steps_aside_for_the_computing_group(self) -> None:
        result = evaluate_or_raise(Feature(_DERIVED), _plugins(ToySourceFG, AggregatedFeatureGroup), None, self._dac())

        assert set(result.identified) == {AggregatedFeatureGroup}

    def test_source_still_serves_the_name_when_the_computing_group_is_eliminated(self) -> None:
        plugins: FeatureGroupEnvironmentMapping = {
            ToySourceFG: {PyArrowTable},
            AggregatedFeatureGroup: {_ToyUnservedFramework},
        }
        result = evaluate_or_raise(Feature(_DERIVED), plugins, None, self._dac())

        assert set(result.identified) == {ToySourceFG}
        assert result.eliminations[AggregatedFeatureGroup].stage == "capability"

    def test_a_data_access_handle_does_not_keep_the_source_in_play(self) -> None:
        feature = Feature(_DERIVED, Options({"data_access_handle": "h1"}))
        result = evaluate_or_raise(feature, _plugins(ToySourceFG, AggregatedFeatureGroup), None, self._dac())

        assert set(result.identified) == {AggregatedFeatureGroup}

    def test_a_group_matching_only_an_output_part_does_not_make_the_source_step_aside(self) -> None:
        dac = toy_dac(h1={_PART_NAME: [1]})
        result = evaluate_or_raise(Feature(_PART_NAME), _plugins(ToySourceFG, _PartOnlyFG), None, dac)

        assert set(result.identified) == {ToySourceFG}


class _TableAndOptionRouteFG(ToySourceBase):
    """One route runs and finds nothing; the other is skipped for a missing option."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (
        ClaimRoute("toy", NamePolicy.CHECKED, True),
        ClaimRoute("toy", NamePolicy.CHECKED, False, required_options=("toyfmt_required",)),
    )


class _DeclaredAndCheckedRouteFG(ToyDeclaredFG):
    """A DECLARED route plus a CHECKED route that still searches for an undeclared name."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (
        *ToyDeclaredFG.CLAIM_ROUTES,
        ClaimRoute("toy", NamePolicy.CHECKED, True),
    )


class _PrefixOnlyDeclaredFG(ToyDeclaredFG):
    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return frozenset()


class _NonStrDeclaredFG(ToyDeclaredFG):
    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return cast(frozenset[str], frozenset({"toyfmt_declared_col", 7}))


class _SupportedNamesFG(ToyDeclaredFG):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"toyfmt_supported"}


class _EmptyPrefixDeclaredFG(ToyDeclaredFG):
    @classmethod
    def declared_name_prefixes(cls) -> tuple[str, ...]:
        return ("", "toyfmt_pre_")


class TestPointedRoutesDeclineWithReason:
    @pytest.mark.parametrize(
        ("group", "make_feature", "suffix"),
        [
            (ToySourceFG, lambda group: Feature(COL, feature_group=group), ""),
            (
                _TableAndOptionRouteFG,
                lambda group: Feature(COL, feature_group=group),
                "; sources needing the option 'toyfmt_required' were not searched",
            ),
            (_NoSourceFG, lambda group: Feature(COL, Options({group.__name__: {COL: [1]}})), ""),
            (_NoSourceSubFG, lambda group: Feature(COL, Options({"_NoSourceFG": {COL: [1]}})), ""),
        ],
        ids=["scope", "scope_two_routes", "own_key", "ancestor_key"],
    )
    def test_pointed_route_without_a_source_records_an_input_data_rejection(
        self, group: type, make_feature: Callable[[type], Feature], suffix: str
    ) -> None:
        feature = make_feature(group)
        result = _identify(feature, None, group)

        assert result.identified == {}
        elimination = result.eliminations[group]
        assert elimination.stage == "input_data"
        assert f"{group.__name__} was pointed at but found no source for 'toyfmt_col'{suffix}" in elimination.reason
        assert ("were not searched" in elimination.reason) is bool(suffix)
        assert elimination.code is CoreDeclineCode.SOURCE_NOT_FOUND

    @pytest.mark.parametrize(
        ("group", "name", "suffix"),
        [
            (ToyDeclaredFG, "toyfmt_undeclared", DECLARES_SUFFIX),
            (ToyDeclaredFG, "ToyDeclaredFG", DECLARES_SUFFIX),
            (ToyDeclaredFG, "ToyDeclaredFG_x", DECLARES_SUFFIX),
            (
                _PrefixOnlyDeclaredFG,
                "toyfmt_undeclared",
                "; it declares names starting with 'toyfmt_conn__', 'toyfmt_pre_'",
            ),
            (
                _NonStrDeclaredFG,
                "toyfmt_undeclared",
                "; it declares 'toyfmt_declared_col' and names starting with 'toyfmt_conn__', 'toyfmt_pre_'",
            ),
            (
                _EmptyPrefixDeclaredFG,
                "toyfmt__x",
                "; it declares 'toyfmt_declared_col' and names starting with 'toyfmt_pre_'",
            ),
            (
                _SupportedNamesFG,
                "toyfmt_supported",
                DECLARES_SUFFIX,
            ),
        ],
        ids=[
            "undeclared",
            "class_name",
            "class_name_prefix",
            "prefix_only",
            "non_str_entry",
            "empty_prefix",
            "supported",
        ],
    )
    def test_pointed_declared_route_with_an_undeclared_name_records_a_rejection(
        self, group: type[ToyDeclaredFG], name: str, suffix: str
    ) -> None:
        feature = Feature(name, feature_group=group)
        result = _identify(feature, toy_dac(h1={name: [1]}), group)

        assert result.identified == {}
        elimination = result.eliminations[group]
        assert elimination.stage == "input_data"
        assert elimination.reason == f"'{name}' is not a name {group.__name__} declares{suffix}"
        assert elimination.code is CoreDeclineCode.NAME_NOT_DECLARED

    def test_pointed_declared_and_checked_routes_with_no_source_record_source_not_found(self) -> None:
        group = _DeclaredAndCheckedRouteFG
        feature = Feature("toyfmt_undeclared", feature_group=group)
        result = _identify(feature, None, group)

        assert result.identified == {}
        elimination = result.eliminations[group]
        assert elimination.stage == "input_data"
        assert "was pointed at but found no source" in elimination.reason
        assert elimination.code is CoreDeclineCode.SOURCE_NOT_FOUND


class _ComputesDeclaredColFG(FeatureGroup):
    """Non-source group computing a name that ToyDeclaredFG declares."""

    @classmethod
    def match_feature_group_criteria(
        cls, feature_name: FeatureName | str, options: Options, data_access_collection: Any = None
    ) -> bool:
        return str(feature_name) == "toyfmt_declared_col"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(COL)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data


class _SearchedAndEmptyOptionRouteFG(ToyDeclaredFG):
    """Searched declared route plus an option-gated declared route that finds nothing."""

    PROPERTY_MAPPING: ClassVar[dict[str, Any]] = {"toyfmt_required": PropertySpec(explanation="gate")}
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (
        ClaimRoute("toy", NamePolicy.DECLARED, True),
        ClaimRoute("toy_opt", NamePolicy.DECLARED, False, required_options=("toyfmt_required",)),
    )

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        if route.source_kind == "toy_opt":
            return []
        return super().find_sources(route, feature_name, options, data_access_collection)


class _PluralRequiredOptionFG(ToyDeclaredFG):
    """Two option-gated routes used to pin plural missing-option diagnostics."""

    PROPERTY_MAPPING: ClassVar[dict[str, Any]] = {
        "toyfmt_first": PropertySpec(explanation="first gate"),
        "toyfmt_second": PropertySpec(explanation="second gate"),
    }
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (
        ClaimRoute("toy", NamePolicy.DECLARED, False, required_options=("toyfmt_first",)),
        ClaimRoute("toy", NamePolicy.DECLARED, False, required_options=("toyfmt_second",)),
    )


class TestUnpointedDeclaredNamesDeclineWithReason:
    @pytest.mark.parametrize("name", TestDeclaredNames.CLAIMED)
    @pytest.mark.parametrize("dac", [None, foreign_dac()], ids=["no_collection", "foreign_collection"])
    def test_unpointed_declared_name_without_a_source_records_source_not_found(
        self, name: str, dac: DataAccessCollection | None
    ) -> None:
        result = _identify(Feature(name), dac, ToyDeclaredFG)

        assert ToyDeclaredFG not in result.identified
        elimination = result.eliminations[ToyDeclaredFG]
        assert elimination.stage == "input_data"
        assert elimination.code is CoreDeclineCode.SOURCE_NOT_FOUND
        assert f"ToyDeclaredFG found no source serving '{name}'" in elimination.reason
        assert "were not searched" not in elimination.reason

    @pytest.mark.parametrize("dac", [None, foreign_dac()], ids=["no_collection", "foreign_collection"])
    def test_unpointed_declared_name_names_the_skipped_option_routes(self, dac: DataAccessCollection | None) -> None:
        group = _SearchedAndEmptyOptionRouteFG
        result = _identify(Feature("toyfmt_declared_col"), dac, group)

        assert group not in result.identified
        elimination = result.eliminations[group]
        assert elimination.stage == "input_data"
        assert elimination.code is CoreDeclineCode.SOURCE_NOT_FOUND
        expected = "_SearchedAndEmptyOptionRouteFG found no source serving 'toyfmt_declared_col'"
        assert f"{expected}; sources needing the option 'toyfmt_required' were not searched" in elimination.reason

    @pytest.mark.parametrize("dac", [None, toy_dac()], ids=["no_collection", "empty_toy_collection"])
    def test_a_reason_recorded_by_find_sources_wins(self, dac: DataAccessCollection | None) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls, record=True)
        result = _identify(Feature("toyfmt_declared_col"), dac, group)

        assert calls == ["toyfmt_declared_col"]
        assert group not in result.identified
        assert result.eliminations[group].reason == "credential check failed"
        del group, result

    def test_source_group_stays_silent_when_a_non_source_candidate_computes_the_name(self) -> None:
        dac = toy_dac(h1={COL: [1]})
        alone = evaluate_or_raise(Feature("toyfmt_declared_col"), _plugins(ToyDeclaredFG), None, dac)
        assert set(alone.identified) == {ToyDeclaredFG}

        plugins = _plugins(ToyDeclaredFG, ToySourceFG, _ComputesDeclaredColFG)
        result = evaluate_or_raise(Feature("toyfmt_declared_col"), plugins, None, dac)

        assert set(result.identified) == {_ComputesDeclaredColFG}
        assert ToyDeclaredFG not in result.eliminations

    def test_steps_aside_silently_when_only_an_option_gated_route_found_nothing(self) -> None:
        dac = toy_dac(h1={COL: [1]})
        feature = Feature("toyfmt_declared_col", Options({"toyfmt_required": True}))
        alone = evaluate_or_raise(feature, _plugins(_SearchedAndEmptyOptionRouteFG), None, dac)
        assert set(alone.identified) == {_SearchedAndEmptyOptionRouteFG}

        plugins = _plugins(_SearchedAndEmptyOptionRouteFG, ToySourceFG, _ComputesDeclaredColFG)
        result = evaluate_or_raise(feature, plugins, None, dac)

        assert set(result.identified) == {_ComputesDeclaredColFG}
        assert _SearchedAndEmptyOptionRouteFG not in result.eliminations

    def test_lone_derived_consumer_names_the_unserved_declared_input(self) -> None:
        feature = Feature("toyfmt_declared_col__sum_aggr")
        with pytest.raises(FeatureResolutionError) as exc_info:
            mloda.run_all(
                [feature],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({ToyDeclaredFG, AggregatedFeatureGroup}),
            )

        assert (
            "ToyDeclaredFG (input data): ToyDeclaredFG found no source serving 'toyfmt_declared_col'"
            " [code: source_not_found]"
        ) in str(exc_info.value)

    @pytest.mark.parametrize(
        ("requested", "expected_suggestion"),
        [("toyfmt_pre", "'toyfmt_pre_'"), ("toyfmt_pre_", None)],
    )
    def test_did_you_mean_never_suggests_the_class_name(self, requested: str, expected_suggestion: str | None) -> None:
        with pytest.raises(FeatureResolutionError) as exc_info:
            mloda.run_all(
                [Feature(requested)],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({ToyDeclaredFG}),
                data_access_collection=toy_dac(h1={COL: [1]}),
            )

        message = str(exc_info.value)
        assert "ToyDeclaredFG_" not in message
        if expected_suggestion is not None:
            assert expected_suggestion in message.split("Did you mean one of:", 1)[1]

    def test_name_catalog_skips_an_empty_declared_prefix(self) -> None:
        result = _identify(Feature("toyfmt_unknown"), None, _EmptyPrefixDeclaredFG)

        assert "toyfmt_pre_" in result.facts.known_names
        assert "" not in result.facts.known_names

    def test_missing_multiple_route_options_are_sorted_and_pluralized(self) -> None:
        result = _identify(Feature("toyfmt_declared_col"), None, _PluralRequiredOptionFG)

        assert result.identified == {}
        elimination = result.eliminations[_PluralRequiredOptionFG]
        assert elimination.reason == (
            "_PluralRequiredOptionFG needs the options 'toyfmt_first', 'toyfmt_second' for 'toyfmt_declared_col'"
        )


class _AbstractRouted(SourceFeatureGroup):
    """Abstract group that inherits routes but implements no hooks."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.CHECKED, True),)


class _AbstractRoutedChild(_AbstractRouted):
    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return None


class TestAbstractGroupsNeverClaim:
    def test_identification_skips_an_abstract_group_with_inherited_routes(self) -> None:
        result = _identify(Feature(COL), toy_dac(h1={COL: [1]}), _AbstractRouted, _AbstractRoutedChild)

        assert result.identified == {}

    def test_matcher_does_not_call_the_abstract_hooks(self) -> None:
        assert _AbstractRouted._matches_by_default_rules(COL, Options(), toy_dac(h1={COL: [1]})) is False

    def test_scoped_abstract_group_records_its_missing_abstract_methods(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        with feature_group_scope(_AbstractRoutedChild):
            assert _AbstractRoutedChild._matches_by_default_rules(COL, Options(), toy_dac(h1={COL: [1]})) is False

        reason = rejection_window["_AbstractRoutedChild"].reason
        assert str(sorted(_AbstractRoutedChild.__abstractmethods__)) in reason
        assert rejection_window["_AbstractRoutedChild"].code is CoreDeclineCode.ABSTRACT_SOURCE

    def test_pointed_abstract_group_records_its_missing_abstract_methods(
        self, rejection_window: dict[str, MatchRejection]
    ) -> None:
        options = Options({"_AbstractRouted": {COL: [1]}})
        assert _AbstractRouted._matches_by_default_rules(COL, options, None) is False

        reason = rejection_window["_AbstractRouted"].reason
        assert str(sorted(_AbstractRouted.__abstractmethods__)) in reason
        assert rejection_window["_AbstractRouted"].code is CoreDeclineCode.ABSTRACT_SOURCE


class _VirtualColumnFG(ToySourceFG):
    """has_column answers for a column that columns() does not list."""

    @classmethod
    def has_column(cls, match: SourceMatch, column: str) -> bool | None:
        return column == "toyfmt_virtual"


class _NoColumnsFG(ToySourceBase):
    @classmethod
    def columns(cls, match: SourceMatch) -> None:
        return None


COLUMNS_CALLS: list[str] = []


class _SpyColumnsFG(ToySourceFG):
    @classmethod
    def has_column(cls, match: SourceMatch, column: str) -> bool | None:
        return column == COL

    @classmethod
    def columns(cls, match: SourceMatch) -> list[str]:
        COLUMNS_CALLS.append(match.source)
        return [COL]


class TestHasColumnHook:
    def test_default_derives_from_columns(self) -> None:
        match = SourceMatch(source="h1:toy", access={COL: [1]})

        assert ToySourceFG.has_column(match, COL) is True
        assert ToySourceFG.has_column(match, "toyfmt_absent") is False

    def test_default_is_none_when_columns_is_unknown(self) -> None:
        assert _NoColumnsFG.has_column(SourceMatch(source="h1:toy", access={}), COL) is None

    def test_has_column_decides_fitting_over_columns(self) -> None:
        feature = Feature("toyfmt_virtual")
        result = _identify(feature, toy_dac(h1={COL: [1]}), _VirtualColumnFG)

        assert _VirtualColumnFG in result.identified
        pair = feature.input_data_match
        assert pair is not None
        assert pair[1].source == "h1:toy"

    def test_has_column_false_declines_even_when_columns_lists_the_name(self) -> None:
        assert not _claims(Feature(COL), toy_dac(h1={COL: [1]}), _VirtualColumnFG)

    def test_columns_is_not_called_on_a_successful_fit(self) -> None:
        COLUMNS_CALLS.clear()

        assert _claims(Feature(COL), toy_dac(h1={COL: [1]}), _SpyColumnsFG)
        assert COLUMNS_CALLS == []

    def test_columns_is_called_for_rejection_text(self) -> None:
        COLUMNS_CALLS.clear()

        result = _identify(Feature("toyfmt_absent"), toy_dac(h1={COL: [1]}), _SpyColumnsFG)

        assert "h1:toy" in result.eliminations[_SpyColumnsFG].reason
        assert COLUMNS_CALLS


FIX_TEXT = "toyfmt-specific: remove one of the duplicate sources."


class _FixTextFG(ToySourceFG):
    @classmethod
    def ambiguity_fix(
        cls, feature_name: str, matches: list[SourceMatch], data_access_collection: DataAccessCollection | None
    ) -> str:
        return FIX_TEXT


class TestAmbiguityFixHook:
    @pytest.mark.parametrize(
        ("group", "expected"),
        [
            pytest.param(ToySourceFG, "narrow with a data_access_handle.", id="toy"),
            pytest.param(ApiDataFG, "point ApiDataFG at one source.", id="api"),
        ],
    )
    def test_default_names_only_the_options_the_group_declares(
        self, group: type[SourceFeatureGroup], expected: str
    ) -> None:
        text = group.ambiguity_fix(COL, [], None)

        assert text == expected

    def test_override_text_ends_the_abort(self) -> None:
        dac = toy_dac(h1={COL: [1]}, h2={COL: [2]})
        with pytest.raises(ValueError) as exc_info:
            evaluate_or_raise(Feature(COL), _plugins(_FixTextFG), None, dac)

        message = str(exc_info.value)
        assert message.endswith(FIX_TEXT)
        assert "h1:toy" in message
        assert "h2:toy" in message
        assert "column_to_file" not in message

    @pytest.mark.parametrize("suffixed", [True, False])
    def test_file_handles_named_with_or_without_handle_suffix(self, suffixed: bool) -> None:
        p1, p2 = ("s3://alice@b/x.json", "s3://bob@b/x.json") if suffixed else ("s3://b/x.json", "s3://b/x.json")
        dac = DataAccessCollection(files={"h1": p1, "h2": p2, "h3": "s3://b/other.json"})
        paths = [p1, p2]
        matches = JsonFG._disambiguate(paths, dac) if suffixed else [JsonFG._source(p) for p in paths]

        text = JsonFG.ambiguity_fix("f", matches, dac)

        assert "file handles: 'h1', 'h2'" in text
        assert "'h3'" not in text
        assert "alice" not in text

    def test_file_source_without_handle_falls_back_to_generic_text(self) -> None:
        text = JsonFG.ambiguity_fix("f", [JsonFG._source("s3://b/x.json")], None)

        assert "file handles" not in text


class _RaisingHintsFG(ToySourceFG):
    @classmethod
    def _narrowing_hints(cls) -> tuple[str, ...]:
        raise RuntimeError("hints failed")


class _BareStrHintsFG(ToySourceFG):
    @classmethod
    def _narrowing_hints(cls) -> Any:
        return "data_access_handle"


class _DuplicateHintsFG(ToySourceFG):
    @classmethod
    def _narrowing_hints(cls) -> tuple[str, ...]:
        return ("data_access_handle", "data_access_handle")


class TestRendererNarrowingHints:
    def _dac(self) -> DataAccessCollection:
        return toy_dac(h1={COL: [1]}).with_api_data_columns({"k": (COL,)})

    def test_captured_hints_follow_what_each_group_honors(self) -> None:
        result = _identify(Feature(COL), self._dac(), ToySourceFG, ApiDataFG)

        assert result.facts.narrowing_hints == {ToySourceFG: ("data_access_handle",), ApiDataFG: ()}

    def test_the_rendered_line_names_neither_handle_nor_column_to_file(self) -> None:
        with pytest.raises(ValueError, match="Multiple feature groups") as exc_info:
            evaluate_or_raise(Feature(COL), _plugins(ToySourceFG, ApiDataFG), None, self._dac())

        fix_lines = [line for line in str(exc_info.value).split("\n") if "To pick one source" in line]
        assert fix_lines == ["To pick one source, use feature_group=."]

    def test_a_raising_hook_degrades_to_no_hints_and_the_message_renders(self) -> None:
        result = _identify(Feature(COL), self._dac(), _RaisingHintsFG, ApiDataFG)
        assert result.facts.narrowing_hints[_RaisingHintsFG] == ()

        with pytest.raises(ValueError, match="Multiple feature groups") as exc_info:
            evaluate_or_raise(Feature(COL), _plugins(_RaisingHintsFG, ApiDataFG), None, self._dac())

        assert "data_access_handle" not in str(exc_info.value)

    def test_a_bare_str_hook_degrades_to_no_hints(self) -> None:
        result = _identify(Feature(COL), self._dac(), _BareStrHintsFG, ApiDataFG)

        assert result.facts.narrowing_hints[_BareStrHintsFG] == ()

    def test_duplicate_hints_are_captured_once(self) -> None:
        result = _identify(Feature(COL), self._dac(), _DuplicateHintsFG, ApiDataFG)

        assert result.facts.narrowing_hints[_DuplicateHintsFG] == ("data_access_handle",)


class _PointedParent(ToySourceBase):
    """Open, pointed-only; sources come from its own class-name key."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.OPEN, False),)

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        for key in ("_PointedParent", "_AbstractToyMid"):
            scoped = options.get(key)
            if scoped is not None:
                return [SourceMatch(source="scoped:toy", access=scoped)]
        return []


class _PointedChild(_PointedParent):
    """Concrete subclass of a concrete source group."""


class _AbstractOpenMid(ToySourceBase):
    @classmethod
    @abstractmethod
    def marker(cls) -> str: ...


class _OpenUnderAbstract(_AbstractOpenMid):
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.OPEN, False),)

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        scoped = options.get("_AbstractOpenMid")
        return [] if scoped is None else [SourceMatch(source="scoped:toy", access=scoped)]

    @classmethod
    def marker(cls) -> str:
        return "x"


class TestPointerKeysFollowTheMro:
    def test_own_name_first_then_concrete_source_ancestors(self) -> None:
        keys = ToySourceSubFG.pointer_keys()

        assert keys[:2] == ("ToySourceSubFG", "ToySourceFG")
        assert "SourceFeatureGroup" not in keys

    def test_abstract_ancestor_is_not_a_pointer_key(self) -> None:
        keys = _OpenUnderAbstract.pointer_keys()

        assert keys[0] == "_OpenUnderAbstract"
        assert "_AbstractOpenMid" not in keys

    def test_parent_key_points_a_concrete_subclass(self) -> None:
        feature = Feature("toyfmt_any", Options({"_PointedParent": {COL: [1]}}))

        assert _claims(feature, None, _PointedChild)

    def test_abstract_ancestor_key_does_not_point(self) -> None:
        feature = Feature("toyfmt_any", Options({"_AbstractOpenMid": {COL: [1]}}))

        assert not _claims(feature, None, _OpenUnderAbstract)

    def test_subclass_takes_over_a_parent_pointed_feature(self) -> None:
        feature = Feature("toyfmt_any", Options({"_PointedParent": {COL: [1]}}))
        result = evaluate_or_raise(feature, _plugins(_PointedParent, _PointedChild), None, None)

        assert set(result.identified) == {_PointedChild}
        assert result.specialized_from == (_PointedParent,)
        pair = feature.input_data_match
        assert pair is not None
        assert pair[0] is _PointedChild

    def test_takeover_runs_end_to_end_with_enabled_feature_groups_gating(self) -> None:
        feature = Feature("toyfmt_any", Options({"_PointedParent": {"toyfmt_any": [4, 5]}}))
        session = mloda.prepare(
            [feature],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({_PointedParent, _PointedChild}),
        )

        steps = [st for st in session.resolved_plan() if st.step_kind == "compute"]
        assert {st.feature_group for st in steps} == {_PointedChild}
        assert column_values(session.run(), "toyfmt_any") == [4, 5]


CACHED_CALLS: list[str] = []


class _CachedColumnsFG(ToySourceFG):
    @classmethod
    def columns(cls, match: SourceMatch) -> Collection[str] | None:
        from mloda.core.abstract_plugins.components.input_data.match_cache import run_cached

        def compute() -> list[str]:
            CACHED_CALLS.append(match.source)
            return list(match.access)

        return run_cached(("toyfmt_cache", match.source), compute)


class TestMatchesAreSharedWithinOneRun:
    DERIVED = "toyfmt_cache_a__sum_aggr"

    def _run(self) -> None:
        mloda.run_all(
            ["toyfmt_cache_a", "toyfmt_cache_b", self.DERIVED],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({_CachedColumnsFG, AggregatedFeatureGroup}),
            data_access_collection=toy_dac(hcache={"toyfmt_cache_a": [1, 2], "toyfmt_cache_b": [3, 4]}),
        )

    def test_columns_is_computed_once_per_run_and_again_for_a_second_run(self) -> None:
        CACHED_CALLS.clear()

        self._run()
        assert CACHED_CALLS == ["hcache:toy"]

        self._run()
        assert CACHED_CALLS == ["hcache:toy", "hcache:toy"]


def _stock(module: str, name: str) -> Any:
    return load_group(module, name)


def _write_csv_and_parquet(folder: Path) -> tuple[str, str]:
    csv_path = folder / "fpg_a.csv"
    parquet_path = folder / "fpg_b.parquet"
    write_csv(csv_path, {"fpg_x": [1, 2]})
    write_parquet(parquet_path, {"fpg_x": [9, 9]})
    return str(csv_path), str(parquet_path)


class TestForeignPointerMakesSearchedRoutesDecline:
    def test_an_option_key_naming_no_source_group_is_ignored(self) -> None:
        feature = Feature(COL, Options({"toyfmt_not_a_group": 1}))

        assert _claims(feature, toy_dac(h1={COL: [1]}), ToySourceFG)

    @pytest.mark.parametrize(
        ("key", "feature_group"),
        [("CsvReader", None), (None, "ReadFileFeature")],
        ids=["option_key", "scope"],
    )
    def test_a_former_reader_name_is_an_unknown_name_and_raises_no_pointer_error(
        self, key: str | None, feature_group: str | None
    ) -> None:
        feature = Feature("fpg_x", Options({key: "x"} if key else {}), feature_group=feature_group)
        result = IdentifyFeatureGroupClass.evaluate(feature, _plugins(_stock("csv_fg", "CsvFG")), None, None)
        assert not result.identified

    @pytest.mark.parametrize(
        ("name", "feature_group", "expected"),
        [
            ("fpg_x", None, [1, 2]),
            (DERIVED_DOUBLED, _DoubledFpgXFG, [2, 4]),
            (DERIVED_DOUBLED, "_DoubledFpgXFG", [2, 4]),
        ],
        ids=["source", "derived_scope_class", "derived_scope_name"],
    )
    def test_a_csv_pointer_returns_the_pointed_value_though_the_collection_holds_the_column_elsewhere(
        self, tmp_path: Path, name: str, feature_group: type[FeatureGroup] | str | None, expected: list[int]
    ) -> None:
        csv_path, _ = _write_csv_and_parquet(tmp_path)
        result = mloda.run_all(
            [Feature(name, Options({"CsvFG": csv_path}), feature_group=feature_group)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups(
                {_stock("csv_fg", "CsvFG"), _stock("parquet_fg", "ParquetFG"), _DoubledFpgXFG}
            ),
            data_access_collection=DataAccessCollection(folders={"fpg_dir": str(tmp_path)}),
        )

        assert column_values(result, name) == expected

    def test_a_foreign_pointer_also_declines_a_required_option_route(self) -> None:
        from mloda.provider import ReadDBFG
        from tests.test_plugins.feature_group.input_data.test_read_dbs.test_read_db_fg import KEY, ToyBaseDB

        routes = (*ReadDBFG.CLAIM_ROUTES, ReadDBFG.QUERY_ROUTE)
        group_a = type("_QueryDBA", (ToyBaseDB,), {"CLAIM_ROUTES": routes})
        group_b = type("_QueryDBB", (ToyBaseDB,), {"CLAIM_ROUTES": routes})
        feature = Feature("anything", Options({"query_text": "SELECT 1", "_QueryDBA": {KEY: "a"}}))
        result = _identify(feature, DataAccessCollection(credentials={"toy_handle": {KEY: "a"}}), group_a, group_b)

        assert set(result.identified) == {group_a}
        assert "options point at _QueryDBA" in result.eliminations[group_b].reason
        del group_a, group_b, result, feature

    def test_a_group_without_a_query_route_keeps_the_foreign_pointer_reason_on_query_text(self) -> None:
        route = ClaimRoute("toy", NamePolicy.CHECKED, False, required_options=("query_text",))
        pointed = type("_QueryToyFG", (ToySourceBase,), {"CLAIM_ROUTES": (route,)})
        feature = Feature(COL, Options({"query_text": "SELECT 1", "_QueryToyFG": {COL: [1]}}))
        result = _identify(feature, toy_dac(h1={COL: [1]}), pointed, ToySourceFG)

        assert set(result.identified) == {pointed}
        reason = result.eliminations[ToySourceFG].reason
        assert "options point at _QueryToyFG" in reason
        assert "query_text" not in reason
        del pointed, result, feature


class TestUnreachablePointerRaises:
    def _run(
        self,
        options: Options | None,
        feature_group: Any,
        collector: PluginCollector,
        folder: Path,
        name: str = "fpg_x",
    ) -> None:
        write_csv(folder / "fpg_a.csv", {"fpg_x": [1]})
        mloda.run_all(
            [Feature(name, options if options is not None else Options(), feature_group=feature_group)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=collector,
            data_access_collection=DataAccessCollection(folders={"fpg_dir": str(folder)}),
        )

    @pytest.mark.parametrize(
        ("scope", "expected"),
        [
            (False, "JsonFG is not accessible in this run"),
            (True, "feature_group=JsonFG"),
        ],
        ids=["pointer", "scope"],
    )
    def test_a_disabled_group_raises_naming_the_group_and_the_collector(
        self, scope: bool, expected: str, tmp_path: Path
    ) -> None:
        collector = PluginCollector.disabled_feature_groups({_stock("json_fg", "JsonFG")})
        options = None if scope else Options({"JsonFG": str(tmp_path / "b.json")})
        with pytest.raises(SourcePointerError) as exc_info:
            self._run(options, "JsonFG" if scope else None, collector, tmp_path)

        message = str(exc_info.value)
        assert expected in message
        assert "disabled by the PluginCollector" in message

    @pytest.mark.parametrize("feature_group", [_DoubledFpgXFG, "_DoubledFpgXFG"], ids=["class", "name"])
    def test_a_disabled_derived_group_scope_names_the_group_and_the_collector(
        self, feature_group: type[FeatureGroup] | str, tmp_path: Path
    ) -> None:
        collector = PluginCollector.disabled_feature_groups({_DoubledFpgXFG})
        with pytest.raises(FeatureResolutionError) as exc_info:
            self._run(None, feature_group, collector, tmp_path, DERIVED_DOUBLED)

        assert "_DoubledFpgXFG is not accessible in this run: disabled by the PluginCollector." in str(exc_info.value)

    def test_a_pointer_at_a_strict_dropped_group_raises_naming_strict_mode(self, tmp_path: Path) -> None:
        from mloda.core.abstract_plugins.plugin_registry.plugin_registry import PluginRegistry, register_plugin

        csv_fg = _stock("csv_fg", "CsvFG")
        json_fg = _stock("json_fg", "JsonFG")
        PluginRegistry.default().clear()
        register_plugin(csv_fg, replace=True)
        collector = PluginCollector.enabled_feature_groups({csv_fg, json_fg}).set_strict_mode("strict")
        with pytest.raises(SourcePointerError) as exc_info:
            self._run(Options({"JsonFG": str(tmp_path / "b.json")}), None, collector, tmp_path)

        assert "dropped by strict mode" in str(exc_info.value)

    def test_a_scope_with_a_pointer_at_a_different_group_raises_naming_both(self, tmp_path: Path) -> None:
        csv_fg = _stock("csv_fg", "CsvFG")
        json_fg = _stock("json_fg", "JsonFG")
        feature = Feature("fpg_x", Options({"JsonFG": str(tmp_path / "b.json")}), feature_group="CsvFG")
        with pytest.raises(SourcePointerError) as exc_info:
            IdentifyFeatureGroupClass.evaluate(feature, _plugins(csv_fg, json_fg), None, None)

        assert "CsvFG" in str(exc_info.value)
        assert "JsonFG" in str(exc_info.value)

    @pytest.mark.parametrize(("key", "group"), [("JsonFg", "JsonFG"), ("csvfg", "CsvFG")])
    def test_a_case_typo_pointer_key_raises_with_a_suggestion(self, key: str, group: str) -> None:
        csv_fg = _stock("csv_fg", "CsvFG")
        json_fg = _stock("json_fg", "JsonFG")
        feature = Feature("fpg_x", Options({key: "x.json"}))
        with pytest.raises(SourcePointerError) as exc_info:
            IdentifyFeatureGroupClass.evaluate(feature, _plugins(csv_fg, json_fg), None, None)

        assert key in str(exc_info.value)
        assert f"did you mean {group}" in str(exc_info.value)


_COLS = {COL: [1]}
_REQ = {"toyfmt_required": 1}


class _AbstractToyRouted(_AbstractToyMid):
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("toy", NamePolicy.CHECKED, True),)


class TestHasSource:
    @pytest.mark.parametrize(
        ("group", "options", "dac", "scope", "expected"),
        [
            (ToySourceFG, {}, toy_dac(h1=_COLS), None, True),
            (ToySourceFG, {}, None, None, False),
            (ToySourceFG, {"query_text": "x"}, toy_dac(h1=_COLS), None, False),
            (_PointedChild, {"_PointedParent": _COLS}, None, None, True),
            (ToySourceFG, {"ToyOtherSourceFG": _COLS}, toy_dac(h1=_COLS), None, False),
            (ToyOpenFG, {}, toy_dac(h1=_COLS), None, False),
            (ToyOpenFG, {"ToyOpenFG": _COLS}, None, None, True),
            (ToyOpenFG, {}, toy_dac(h1=_COLS), ToyOpenFG, True),
            (ToyRequiredOptionFG, {}, toy_dac(h1=_COLS), None, False),
            (ToyRequiredOptionFG, _REQ, toy_dac(h1=_COLS), None, True),
            (_AbstractToyRouted, {}, toy_dac(h1=_COLS), None, False),
            (
                ApiDataFG,
                {"ApiDataFG": "missing"},
                DataAccessCollection().with_api_data_columns({"k": (COL,)}),
                None,
                False,
            ),
        ],
        ids=[
            "searched_with_source",
            "searched_without_collection",
            "query_text_without_query_route",
            "parent_class_name_key",
            "foreign_pointer",
            "open_unpointed",
            "open_class_name_key",
            "open_scope",
            "required_option_absent",
            "required_option_present",
            "abstract",
            "api_data_unknown_set_key_is_contained",
        ],
    )
    def test_has_source(
        self,
        group: type[SourceFeatureGroup],
        options: dict[str, Any],
        dac: DataAccessCollection | None,
        scope: type | None,
        expected: bool,
    ) -> None:
        with collect_match_rejections() as outer:
            with feature_group_scope(scope) if scope else nullcontext():
                assert group.has_source(Options(options), dac, COL) is expected

        assert outer == {}

    def test_no_name_still_probes_declared_routes(self) -> None:
        assert ToyDeclaredFG.has_source(Options({}), toy_dac(h1=_COLS)) is True

    def test_an_undeclared_name_on_an_unpointed_declared_group_is_not_probed(self) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls)

        with collect_match_rejections() as outer:
            assert group.has_source(Options({}), toy_dac(h1=_COLS), "other_connector__rows") is False

        assert calls == []
        assert outer == {}
        del group

    def test_an_undeclared_name_on_a_pointed_declared_group_is_not_probed(self) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls)
        options = Options({group.get_class_name(): _COLS})

        assert group.has_source(options, toy_dac(h1=_COLS), "other_connector__rows") is False
        assert calls == []
        del group

    def test_no_name_still_probes_a_pointed_declared_group(self) -> None:
        calls: list[str] = []
        group = _spy_declared_group(calls, record=False)

        assert group.has_source(Options({group.get_class_name(): _COLS}), None) is True
        assert calls != []
        del group

    def test_a_true_probe_checks_no_name_and_leaves_the_options_untouched(self) -> None:
        options = Options({"toyfmt_required": 1})

        assert ToyRequiredOptionFG.has_source(options, toy_dac(h1=_COLS), "toyfmt_not_a_column") is True

        assert RESERVED_READER_OPTION_KEY not in options.group
        assert RESERVED_READER_OPTION_KEY not in options.context


_CONN = "toyfmt_conn__rows"
_PART_COLUMNS: dict[str, list[Any]] = {f"{_CONN}~{p}": [1] for p in ("s", "o", "zzz", "COUNT(DISTINCT p.age)")} | {
    _CONN: [1]
}


class _RecordingDeclaredFG(ToyDeclaredFG):
    """Declared-prefix group recording the (name, requested_parts) each load sees."""

    seen: ClassVar[list[tuple[str, frozenset[str]]]] = []
    probed: ClassVar[list[str]] = []

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        cls.probed.append(feature_name)
        return super().find_sources(route, feature_name, options, data_access_collection)

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        cls.seen.extend((str(f.name), frozenset(f.requested_parts)) for f in features.features)
        return super().load_neutral(match, features)


class _AnyPartsDeclaredFG(_RecordingDeclaredFG):
    OUTPUT_PARTS = (ANY_OUTPUT_PART,)


class _RefusesTildeMixin(ToySourceBase):
    """find_sources finds nothing for a name holding `~`."""

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        if "~" in feature_name:
            return []
        return super().find_sources(route, feature_name, options, data_access_collection)


class _HidesTildeMixin(ToySourceBase):
    """columns() lists only the `_CONN` columns that hold no `~`."""

    @classmethod
    def columns(cls, match: SourceMatch) -> Collection[str] | None:
        return [c for c in match.access if c.startswith(_CONN) and "~" not in c]


class _TildeRefusingAnyPartsFG(_AnyPartsDeclaredFG, _RefusesTildeMixin):
    pass


class _NamedPartsDeclaredFG(_RecordingDeclaredFG):
    OUTPUT_PARTS = ("s", "o")


class _OnlySPartDeclaredFG(_RecordingDeclaredFG):
    OUTPUT_PARTS = ("s",)


class _RecordingMixin(ToySourceBase):
    """Records the (name, requested_parts) each load sees, over any toy route."""

    seen: ClassVar[list[tuple[str, frozenset[str]]]] = []
    probed: ClassVar[list[str]] = []

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        cls.probed.append(feature_name)
        return super().find_sources(route, feature_name, options, data_access_collection)

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        cls.seen.extend((str(f.name), frozenset(f.requested_parts)) for f in features.features)
        return super().load_neutral(match, features)


class _AnyPartsCheckedFG(_RecordingMixin, ToySourceFG):
    OUTPUT_PARTS = (ANY_OUTPUT_PART,)


class _AnyPartsOpenFG(_RecordingMixin, ToyOpenFG):
    OUTPUT_PARTS = (ANY_OUTPUT_PART,)


class _AnyPartsFixedDeclaredFG(_RecordingMixin, ToyDeclaredFG):
    OUTPUT_PARTS = (ANY_OUTPUT_PART,)

    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return frozenset({"toyfmt_fixed~v"})


class _HiddenPartsCheckedFG(_HidesTildeMixin, _AnyPartsCheckedFG):
    """Checked any-parts group whose columns() omits `~` names."""


class _RefusingAnyPartsCheckedFG(_AnyPartsCheckedFG, _RefusesTildeMixin):
    pass


class _RefusingAnyPartsOpenFG(_AnyPartsOpenFG, _RefusesTildeMixin):
    pass


_Recording = type[_RecordingDeclaredFG] | type[_RecordingMixin]


def _load_seen(
    group: _Recording,
    requests: list[str],
    pointed: bool,
    *,
    index: Index | None = None,
    keep_index: bool = False,
    dac: DataAccessCollection | None = None,
    groups: set[type[FeatureGroup]] | None = None,
    links: set[Link] | None = None,
    results: list[Any] | None = None,
    key_columns: dict[str, list[Any]] | None = None,
) -> list[tuple[str, frozenset[str]]]:
    group.seen = []
    options = {group.get_class_name(): key_columns} if key_columns else None
    features = [
        Feature(r, options, index=index, keep_index=keep_index, feature_group=group if pointed else None)
        for r in requests
    ]
    result = mloda.run_all(
        features,
        compute_frameworks=[PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups(groups or {group}),
        data_access_collection=dac or toy_dac(h1=_PART_COLUMNS),
        links=links,
    )
    if results is not None:
        results.extend(result)
    return group.seen


class TestDeclaredPartsOnADeclaredRoute:
    """A declared prefix plus OUTPUT_PARTS reads `<name>~part` as base plus part, not as a whole name."""

    GROUPS = [_AnyPartsDeclaredFG, _NamedPartsDeclaredFG]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    @pytest.mark.parametrize("group", GROUPS)
    def test_a_part_request_loads_the_base_with_the_part(
        self, group: type[_RecordingDeclaredFG], pointed: bool
    ) -> None:
        assert _load_seen(group, [f"{_CONN}~s"], pointed) == [(_CONN, frozenset({"s"}))]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    @pytest.mark.parametrize("group", GROUPS)
    def test_two_parts_load_one_merged_base(self, group: type[_RecordingDeclaredFG], pointed: bool) -> None:
        assert _load_seen(group, [f"{_CONN}~s", f"{_CONN}~o"], pointed) == [(_CONN, frozenset({"s", "o"}))]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_differently_typed_parts_load_once_into_one_partition(self, pointed: bool) -> None:
        group = _AnyPartsDeclaredFG
        group.seen = []
        group_arg = group if pointed else None
        features = [
            Feature.int64_of(f"{_CONN}~s", feature_group=group_arg),
            Feature.str_of(f"{_CONN}~o", feature_group=group_arg),
        ]

        result = mloda.run_all(
            features,
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
            data_access_collection=toy_dac(h1=_PART_COLUMNS | {f"{_CONN}~o": ["a"]}),
        )

        assert len(result) == 1
        assert {f"{_CONN}~s", f"{_CONN}~o"} <= set(result[0].column_names)
        assert sorted(group.seen, key=lambda seen: sorted(seen[1])) == [
            (_CONN, frozenset({"o"})),
            (_CONN, frozenset({"s"})),
        ]

    @pytest.mark.parametrize("ints_first", [True, False], ids=["int_first", "str_first"])
    def test_differently_typed_parts_keep_both_key_columns(self, ints_first: bool) -> None:
        ints = Feature(f"{_CONN}~s", data_type=DataType.INT64, index=Index(("toyfmt_pre_id",)), keep_index=True)
        strs = Feature(f"{_CONN}~o", data_type=DataType.STRING, index=Index(("toyfmt_pre_key",)), keep_index=True)
        columns: dict[str, list[Any]] = _PART_COLUMNS | {
            f"{_CONN}~o": ["a"],
            "toyfmt_pre_id": [10],
            "toyfmt_pre_key": [20],
        }

        result = mloda.run_all(
            [ints, strs] if ints_first else [strs, ints],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({_AnyPartsDeclaredFG}),
            data_access_collection=toy_dac(h1=columns),
        )

        assert len(result) == 1
        assert {f"{_CONN}~s", f"{_CONN}~o", "toyfmt_pre_id", "toyfmt_pre_key"} <= set(result[0].column_names)

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_a_part_with_spaces_loads_the_base_with_the_part(self, pointed: bool) -> None:
        seen = _load_seen(_AnyPartsDeclaredFG, [f"{_CONN}~COUNT(DISTINCT p.age)"], pointed)

        assert seen == [(_CONN, frozenset({"COUNT(DISTINCT p.age)"}))]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_an_undeclared_part_keeps_the_whole_name_claim(self, pointed: bool) -> None:
        seen = _load_seen(_OnlySPartDeclaredFG, [f"{_CONN}~zzz"], pointed)

        assert seen == [(f"{_CONN}~zzz", frozenset())]


class _DeclinesWholePartNamesFG(_AnyPartsDeclaredFG):
    """Declines every full `~` name unless it is asked about as a split part, like the SPARQL plugin."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        if part_being_resolved() is None and "~" in str(feature_name):
            return False
        return super().match_feature_group_criteria(feature_name, options, data_access_collection)


class _IndexedPartsDeclaredFG(_AnyPartsDeclaredFG):
    @classmethod
    def index_columns(cls) -> list[Index] | None:
        return [Index((f"{_CONN}~s",))]


class _OtherKeyedFG(ToyDeclaredFG):
    """Second source group on another handle, keyed by `toyfmt_other_key`."""

    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return frozenset()

    @classmethod
    def declared_name_prefixes(cls) -> tuple[str, ...]:
        return ("toyfmt_other_",)


class _JoinedFG(FeatureGroup):
    """Adds the part column named by READ to the other group's value; claims `toyfmt_joined_<READ>`."""

    READ: ClassVar[str] = "o"
    LEFT_OPTIONS: ClassVar[dict[str, Any]] = {}
    LEFT_SCOPE: ClassVar[type[FeatureGroup] | None] = None

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) == f"toyfmt_joined_{cls.READ}"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(
                f"{_CONN}~{self.READ}",
                {HANDLE_OPTION: "h1", **self.LEFT_OPTIONS},
                feature_group=self.LEFT_SCOPE,
            ),
            Feature("toyfmt_other_val", {HANDLE_OPTION: "h2"}),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        summed = pc.add(data[f"{_CONN}~{cls.READ}"], data["toyfmt_other_val"])
        return data.append_column(f"toyfmt_joined_{cls.READ}", summed)

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PyArrowTable}


class _JoinedSFG(_JoinedFG):
    READ = "s"


_LINK_LEFT_COLUMNS: dict[str, list[Any]] = {f"{_CONN}~s": [1, 2, 3], f"{_CONN}~o": [10, 20, 30], _CONN: [0, 0, 0]}


class _ScopedInputJoinedFG(_JoinedFG):
    """Points its left join input by feature_group=."""

    LEFT_SCOPE = _HiddenPartsCheckedFG


class _KeyedInputJoinedFG(_JoinedFG):
    """Points its left join input by the class-name option key."""

    LEFT_OPTIONS = {"_HiddenPartsCheckedFG": _LINK_LEFT_COLUMNS}


_LINK_CASES = [
    pytest.param(read, left, discriminated, id=f"{left_id}-{read_id}")
    for read, read_id in ((_JoinedFG, "other_part"), (_JoinedSFG, "key_part_itself"))
    for left, discriminated, left_id in (
        (_AnyPartsDeclaredFG, False, "any"),
        (_DeclinesWholePartNamesFG, False, "declines_whole"),
        (_HiddenPartsCheckedFG, True, "checked_hidden_parts"),
    )
] + [
    pytest.param(_ScopedInputJoinedFG, _HiddenPartsCheckedFG, True, id="checked_hidden_parts-scoped_input"),
    pytest.param(_KeyedInputJoinedFG, _HiddenPartsCheckedFG, True, id="checked_hidden_parts-keyed_input"),
]


_LINK_DAC = toy_dac(
    h1=_LINK_LEFT_COLUMNS,
    h2={"toyfmt_other_key": [3, 1, 2], "toyfmt_other_val": [300, 100, 200]},
)


_LINK_DISCRIMINATORS: dict[str, Any] = {
    "left_discriminator": {HANDLE_OPTION: "h1"},
    "right_discriminator": {HANDLE_OPTION: "h2"},
}


class TestDeclaredPartsAsKeyColumns:
    """Index, keep_index and Link key columns `<base>~<part>` resolve as base plus part like requested ones."""

    GROUPS = [_AnyPartsDeclaredFG, _NamedPartsDeclaredFG]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    @pytest.mark.parametrize("group", GROUPS)
    def test_a_kept_part_key_merges_into_the_requested_base(self, group: _Recording, pointed: bool) -> None:
        results: list[Any] = []
        key = Index((f"{_CONN}~s",))

        seen = _load_seen(group, [f"{_CONN}~o"], pointed, index=key, keep_index=True, results=results)

        assert seen == [(_CONN, frozenset({"o", "s"}))]
        assert {f"{_CONN}~o", f"{_CONN}~s"} <= set(results[0].column_names)

    @pytest.mark.parametrize(
        ("request_name", "pointed", "key_columns", "expected_parts"),
        [
            (f"{_CONN}~o", False, None, {"o", "s"}),
            (f"{_CONN}~o", True, None, {"o", "s"}),
            (f"{_CONN}~o", False, _PART_COLUMNS, {"o", "s"}),
            (_CONN, True, None, {"s"}),
            (_CONN, False, _PART_COLUMNS, {"s"}),
            (_CONN, False, None, {"s"}),
        ],
        ids=["part_searched", "part_scoped", "part_keyed", "base_scoped", "base_keyed", "base_searched"],
    )
    def test_a_kept_part_key_merges_into_the_base_of_a_checked_group_hiding_part_names(
        self,
        request_name: str,
        pointed: bool,
        key_columns: dict[str, list[Any]] | None,
        expected_parts: set[str],
    ) -> None:
        results: list[Any] = []
        key = Index((f"{_CONN}~s",))

        seen = _load_seen(
            _HiddenPartsCheckedFG,
            [request_name],
            pointed,
            index=key,
            keep_index=True,
            results=results,
            key_columns=key_columns,
        )

        assert seen == [(_CONN, frozenset(expected_parts))]
        assert f"{_CONN}~s" in results[0].column_names

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_a_hook_declining_whole_part_names_still_serves_the_kept_key(self, pointed: bool) -> None:
        key = Index((f"{_CONN}~s",))

        seen = _load_seen(_DeclinesWholePartNamesFG, [f"{_CONN}~o"], pointed, index=key, keep_index=True)

        assert seen == [(_CONN, frozenset({"o", "s"}))]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_a_declared_index_column_resolves_as_a_part(self, pointed: bool) -> None:
        seen = _load_seen(_IndexedPartsDeclaredFG, [f"{_CONN}~o"], pointed, keep_index=True)

        assert seen == [(_CONN, frozenset({"o", "s"}))]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    @pytest.mark.parametrize(
        ("group", "requested", "key", "expected"),
        [
            (_OnlySPartDeclaredFG, "s", "zzz", {(_CONN, frozenset({"s"})), (f"{_CONN}~zzz", frozenset())}),
            (_RecordingDeclaredFG, "o", "s", {(f"{_CONN}~o", frozenset()), (f"{_CONN}~s", frozenset())}),
            (_AnyPartsCheckedFG, "o", "s", {(f"{_CONN}~o", frozenset()), (f"{_CONN}~s", frozenset())}),
        ],
        ids=["undeclared_part", "no_output_parts", "checked_literal_columns"],
    )
    def test_a_non_part_kept_key_keeps_the_whole_name_claim(
        self,
        group: _Recording,
        requested: str,
        key: str,
        expected: set[tuple[str, frozenset[str]]],
        pointed: bool,
    ) -> None:
        index = Index((f"{_CONN}~{key}",))

        seen = _load_seen(group, [f"{_CONN}~{requested}"], pointed, index=index, keep_index=True)

        assert len(seen) == len(expected)
        assert set(seen) == expected

    @pytest.mark.parametrize(("read", "left", "discriminated"), _LINK_CASES)
    def test_a_link_keyed_on_a_part_joins_on_that_part_column(
        self, read: type[_JoinedFG], left: _Recording, discriminated: bool
    ) -> None:
        link = Link.inner(
            left=JoinSpec(left, Index((f"{_CONN}~s",))),
            right=JoinSpec(_OtherKeyedFG, Index(("toyfmt_other_key",))),
            **(_LINK_DISCRIMINATORS if discriminated else {}),
        )
        results: list[Any] = []
        column = f"toyfmt_joined_{read.READ}"

        seen = _load_seen(
            left,
            [column],
            False,
            dac=_LINK_DAC,
            groups={left, _OtherKeyedFG, read},
            links={link},
            results=results,
        )

        assert seen == [(_CONN, frozenset({"o", "s"}) if read.READ == "o" else frozenset({"s"}))]
        by_key = {1: 100, 2: 200, 3: 300}
        source = {1: 10, 2: 20, 3: 30} if read.READ == "o" else {1: 1, 2: 2, 3: 3}
        assert sorted(results[0][column].to_pylist()) == sorted(source[k] + by_key[k] for k in by_key)

    def test_a_link_key_whose_base_the_checked_source_does_not_list_is_in_none_of_the_sources(self) -> None:
        link = Link.inner(
            left=JoinSpec(_HiddenPartsCheckedFG, Index((f"{_CONN}_unlisted~s",))),
            right=JoinSpec(_OtherKeyedFG, Index(("toyfmt_other_key",))),
            **_LINK_DISCRIMINATORS,
        )

        with pytest.raises(ValueError, match="is in none of the sources"):
            _load_seen(
                _HiddenPartsCheckedFG,
                ["toyfmt_joined_s"],
                False,
                dac=_LINK_DAC,
                groups={_HiddenPartsCheckedFG, _OtherKeyedFG, _JoinedSFG},
                links={link},
            )


class _PartsPointedCheckedFG(_HidesTildeMixin, _RecordingMixin, ToyPointedCheckedFG):
    """Pointed-only checked any-parts group whose columns() omits `~` names."""

    OUTPUT_PARTS = (ANY_OUTPUT_PART,)


class _DeclaredOrUnlistedCheckedFG(_AnyPartsDeclaredFG):
    """Claims `_CONN` by its prefix; its checked route cannot list columns. Sorts before `_OtherKeyedFG`."""

    CLAIM_ROUTES = (*ToyDeclaredFG.CLAIM_ROUTES, *ToyPointedCheckedFG.CLAIM_ROUTES)

    @classmethod
    def columns(cls, match: SourceMatch) -> Collection[str] | None:
        return None


def _point(group: type[SourceFeatureGroup], pointing: str, columns: dict[str, list[Any]]) -> dict[str, Any]:
    """Feature arguments that point at `group` by feature_group= or by its class-name option key."""
    if pointing == "option_key":
        return {"options": {HANDLE_OPTION: "h1", group.get_class_name(): columns}}
    return {
        "options": {HANDLE_OPTION: "h1"},
        "feature_group": group if pointing == "scope" else group.get_class_name(),
    }


@pytest.mark.parametrize("pointing", ["scope", "scope_name", "option_key"])
class TestKeyColumnsOfAPointedGroup:
    """Key columns are looked up under the pointer of the feature they belong to, however it points (#3637)."""

    def test_a_kept_literal_key_resolves(self, pointing: str) -> None:
        columns = {COL: [1, 2], "toyfmt_id": [7, 8]}
        feature = Feature(
            COL,
            index=Index(("toyfmt_id",)),
            keep_index=True,
            **_point(ToyPointedCheckedFG, pointing, columns),
        )

        result = mloda.run_all(
            [feature],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({ToyPointedCheckedFG}),
            data_access_collection=toy_dac(h1=columns),
        )

        assert [table.to_pydict() for table in result] == [columns]

    def test_a_kept_part_key_resolves(self, pointing: str) -> None:
        _PartsPointedCheckedFG.seen = []
        feature = Feature(
            f"{_CONN}~o",
            index=Index((f"{_CONN}~s",)),
            keep_index=True,
            **_point(_PartsPointedCheckedFG, pointing, _LINK_LEFT_COLUMNS),
        )

        result = mloda.run_all(
            [feature],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({_PartsPointedCheckedFG}),
            data_access_collection=_LINK_DAC,
        )

        assert _PartsPointedCheckedFG.seen == [(_CONN, frozenset({"o", "s"}))]
        assert set(result[0].column_names) == {f"{_CONN}~o", f"{_CONN}~s"}

    def test_a_link_keyed_on_a_part_joins(self, pointing: str) -> None:
        pointed = _point(_PartsPointedCheckedFG, pointing, _LINK_LEFT_COLUMNS)

        class _PointedInputJoinedFG(_JoinedFG):
            LEFT_OPTIONS = pointed["options"]
            LEFT_SCOPE = pointed.get("feature_group")

        link = Link.inner(
            left=JoinSpec(_PartsPointedCheckedFG, Index((f"{_CONN}~s",))),
            right=JoinSpec(_OtherKeyedFG, Index(("toyfmt_other_key",))),
            **_LINK_DISCRIMINATORS,
        )
        results: list[Any] = []

        _load_seen(
            _PartsPointedCheckedFG,
            ["toyfmt_joined_o"],
            False,
            dac=_LINK_DAC,
            groups={_PartsPointedCheckedFG, _OtherKeyedFG, _PointedInputJoinedFG},
            links={link},
            results=results,
        )

        assert sorted(results[0]["toyfmt_joined_o"].to_pylist()) == [110, 220, 330]

    def test_a_link_the_request_does_not_use_may_name_a_part_key_the_source_lacks(self, pointing: str) -> None:
        link = Link.inner(
            left=JoinSpec(_PartsPointedCheckedFG, Index((f"{_CONN}_unlisted~s",))),
            right=JoinSpec(_OtherKeyedFG, Index(("toyfmt_other_key",))),
        )

        result = mloda.run_all(
            [Feature(f"{_CONN}~o", **_point(_PartsPointedCheckedFG, pointing, _LINK_LEFT_COLUMNS))],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({_PartsPointedCheckedFG, _OtherKeyedFG}),
            data_access_collection=_LINK_DAC,
            links={link},
        )

        assert result[0][f"{_CONN}~o"].to_pylist() == [10, 20, 30]

    @pytest.mark.parametrize("first_root", [_PartsPointedCheckedFG, _DeclaredOrUnlistedCheckedFG])
    def test_a_root_lacking_the_kept_key_does_not_stop_the_search(
        self, first_root: type[SourceFeatureGroup], pointing: str
    ) -> None:
        pointed = _point(first_root, pointing, _LINK_LEFT_COLUMNS)

        class _PointedInputJoinedFG(_JoinedFG):
            LEFT_OPTIONS = pointed["options"]
            LEFT_SCOPE = pointed.get("feature_group")

        link = Link.inner(
            left=JoinSpec(first_root, Index((f"{_CONN}~s",))),
            right=JoinSpec(_OtherKeyedFG, Index(("toyfmt_other_key",))),
            **_LINK_DISCRIMINATORS,
        )

        result = mloda.run_all(
            [Feature("toyfmt_joined_o", index=Index(("toyfmt_other_key",)), keep_index=True)],
            compute_frameworks=[PyArrowTable],
            plugin_collector=PluginCollector.enabled_feature_groups({first_root, _OtherKeyedFG, _PointedInputJoinedFG}),
            data_access_collection=_LINK_DAC,
            links={link},
        )

        assert sorted(result[0]["toyfmt_other_key"].to_pylist()) == [1, 2, 3]


class _UnlistedAnyPartsCheckedFG(_AnyPartsCheckedFG):
    """Checked any-parts group that cannot list its columns."""

    @classmethod
    def columns(cls, match: SourceMatch) -> Collection[str] | None:
        return None


class _OnlySPartHiddenCheckedFG(_HidesTildeMixin, _RecordingMixin, ToySourceFG):
    """Checked group declaring only part `s`, whose columns() omits `~` names."""

    OUTPUT_PARTS = ("s",)


class TestPointedButMissingAPartAborts:
    """A pointed checked group missing a `<base>~<part>` request still aborts."""

    @pytest.mark.parametrize(
        ("group", "part", "columns", "code", "head"),
        [
            (
                _HiddenPartsCheckedFG,
                "o",
                {"toyfmt_other": [1]},
                CoreDeclineCode.COLUMN_NOT_FOUND,
                f"column '{_CONN}' is in none of the sources of _HiddenPartsCheckedFG",
            ),
            (
                _UnlistedAnyPartsCheckedFG,
                "o",
                {"toyfmt_other": [1]},
                CoreDeclineCode.COLUMNS_UNKNOWN,
                f"_UnlistedAnyPartsCheckedFG could not list the columns of any of its sources for column '{_CONN}'",
            ),
            (
                _OnlySPartHiddenCheckedFG,
                "zzz",
                _PART_COLUMNS,
                CoreDeclineCode.COLUMN_NOT_FOUND,
                f"column '{_CONN}~zzz' is in none of the sources",
            ),
            (
                ToySourceFG,
                "b",
                {_CONN: [1]},
                CoreDeclineCode.COLUMN_NOT_FOUND,
                f"column '{_CONN}~b' is in none of the sources of ToySourceFG",
            ),
        ],
        ids=["base_not_listed", "columns_unknown", "undeclared_part", "no_output_parts"],
    )
    def test_a_missing_part_name_aborts_naming_what_is_missing(
        self,
        group: type[SourceFeatureGroup],
        part: str,
        columns: dict[str, list[Any]],
        code: CoreDeclineCode,
        head: str,
    ) -> None:
        """A declared part names the missing base, any other part the full name."""
        feature = Feature(f"{_CONN}~{part}", Options({group.get_class_name(): columns}))

        with pytest.raises(FeatureResolutionError) as exc_info:
            evaluate_or_raise(feature, _plugins(group), None, None)

        elimination = exc_info.value.result.eliminations[group]
        assert elimination.stage == "input_data"
        assert elimination.code is code
        assert head in str(exc_info.value)


class _JoinedBaseFG(_JoinedFG):
    """Reads the whole base from the pointed open any-parts group."""

    READ = "base"

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {
            Feature(_CONN, {HANDLE_OPTION: "h1"}, feature_group=_AnyPartsOpenFG),
            Feature("toyfmt_other_val", {HANDLE_OPTION: "h2"}),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return data.append_column("toyfmt_joined_base", pc.add(data[_CONN], data["toyfmt_other_val"]))


class _ColumnAskingOpenFG(_AnyPartsOpenFG):
    """Records every column name has_column is asked about."""

    asked: ClassVar[list[str]] = []

    @classmethod
    def has_column(cls, match: SourceMatch, column: str) -> bool | None:
        cls.asked.append(column)
        return super().has_column(match, column)


_BASE_ONLY_DAC = toy_dac(
    h1={_CONN: [0, 0, 0]},
    h2={"toyfmt_other_key": [3, 1, 2], "toyfmt_other_val": [300, 100, 200]},
)


class TestAKeyReadAsAWholeNameIsNotRescuedByItsBase:
    """A key column that resolves whole is probed by its full name only, even when the group declares parts."""

    def test_a_link_key_the_source_lacks_is_in_none_of_the_sources(self) -> None:
        link = Link.inner(
            left=JoinSpec(_AnyPartsOpenFG, Index((f"{_CONN}~s",))),
            right=JoinSpec(_OtherKeyedFG, Index(("toyfmt_other_key",))),
            **_LINK_DISCRIMINATORS,
        )

        with pytest.raises(ValueError, match="is in none of the sources"):
            mloda.prepare(
                [Feature("toyfmt_joined_base", feature_group=_JoinedBaseFG)],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups(
                    {_AnyPartsOpenFG, _OtherKeyedFG, _JoinedBaseFG}
                ),
                data_access_collection=_BASE_ONLY_DAC,
                links={link},
            )

    def test_a_kept_key_the_source_lacks_is_refused_without_asking_for_its_base(self) -> None:
        feature = Feature(_CONN, index=Index((f"{_CONN}~s",)), keep_index=True, feature_group=_ColumnAskingOpenFG)
        _ColumnAskingOpenFG.asked = []

        with pytest.raises(ValueError, match="keeps index column"):
            mloda.prepare(
                [feature],
                compute_frameworks=[PyArrowTable],
                plugin_collector=PluginCollector.enabled_feature_groups({_ColumnAskingOpenFG}),
                data_access_collection=toy_dac(h1={_CONN: [1]}),
            )

        assert _ColumnAskingOpenFG.asked == [f"{_CONN}~s"]


def _load_whole(group: type[_RecordingMixin], request: str, pointed: bool) -> list[tuple[str, frozenset[str]]]:
    group.seen = []
    feature = Feature(request, feature_group=group) if pointed else Feature(request)
    mloda.run_all(
        [feature],
        compute_frameworks=[PyArrowTable],
        plugin_collector=PluginCollector.enabled_feature_groups({group}),
        data_access_collection=toy_dac(h1={request: [1]}),
    )
    return group.seen


class TestWholeNameClaimsStayWhole:
    """A literal or declared `<base>~<part>` name the source claims whole is not split into base plus part."""

    @pytest.mark.parametrize("name", ["toyfmt_lit~b", "toyfmt_lit~a b"])
    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_a_checked_literal_column_loads_whole(self, name: str, pointed: bool) -> None:
        assert _load_whole(_AnyPartsCheckedFG, name, pointed) == [(name, frozenset())]

    @pytest.mark.parametrize("name", ["toyfmt_lit~b", "toyfmt_lit~a b"])
    def test_a_pointed_open_literal_column_loads_whole(self, name: str) -> None:
        assert _load_whole(_AnyPartsOpenFG, name, True) == [(name, frozenset())]

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    def test_a_fixed_declared_name_with_a_part_loads_whole(self, pointed: bool) -> None:
        assert _load_whole(_AnyPartsFixedDeclaredFG, "toyfmt_fixed~v", pointed) == [("toyfmt_fixed~v", frozenset())]


class TestHasSourceReadsDeclaredParts:
    """has_source probes the base name that resolution reads, not the `<base>~<part>` request."""

    @pytest.mark.parametrize(
        ("group", "scope", "expected", "probed"),
        [
            (_TildeRefusingAnyPartsFG, "pointed", True, [_CONN]),
            (_TildeRefusingAnyPartsFG, "searched", True, [_CONN]),
            (_TildeRefusingAnyPartsFG, "no_source", False, [_CONN]),
            (_RefusingAnyPartsCheckedFG, "pointed", True, [f"{_CONN}~s", _CONN]),
            (_RefusingAnyPartsCheckedFG, "searched", True, [f"{_CONN}~s", _CONN]),
            (_RefusingAnyPartsCheckedFG, "no_source", False, [f"{_CONN}~s", _CONN]),
            (_RefusingAnyPartsOpenFG, "pointed", True, [f"{_CONN}~s", _CONN]),
            (_RefusingAnyPartsOpenFG, "no_source", False, []),
        ],
        ids=[
            "declared_pointed",
            "declared_searched",
            "declared_no_source",
            "checked_pointed",
            "checked_searched",
            "checked_no_source",
            "open_pointed",
            "open_no_source",
        ],
    )
    def test_a_declared_part_has_a_source_exactly_when_its_base_does(
        self, group: Any, scope: str, expected: bool, probed: list[str]
    ) -> None:
        options = Options({group.get_class_name(): _PART_COLUMNS} if scope == "pointed" else {})
        dac = toy_dac(h1=_PART_COLUMNS) if scope == "searched" else None
        group.probed = []

        with collect_match_rejections() as outer:
            assert group.has_source(options, dac, f"{_CONN}~s") is expected
            part_probed = list(group.probed)
            assert group.has_source(options, dac, _CONN) is expected

        assert outer == {}
        assert part_probed == probed

    @pytest.mark.parametrize("scope", ["pointed", "searched"])
    def test_a_part_the_declared_prefix_group_does_not_declare_has_no_source_and_does_not_resolve(
        self, scope: str
    ) -> None:
        group = _NamedPartsDeclaredFG
        name = f"{_CONN}~0"
        options = Options({group.get_class_name(): _PART_COLUMNS} if scope == "pointed" else {})
        dac = toy_dac(h1=_PART_COLUMNS) if scope == "searched" else None

        assert call_match_hook(group, name, options, dac, resolve_parts=True).matched is False
        assert group.has_source(options, dac, name) is False

    @pytest.mark.parametrize("pointed", [True, False], ids=["pointed", "searched"])
    @pytest.mark.parametrize(
        ("group", "request_name", "expected"),
        [
            (_AnyPartsDeclaredFG, f"{_CONN}~s", _CONN),
            (_NamedPartsDeclaredFG, f"{_CONN}~o", _CONN),
            (_AnyPartsDeclaredFG, f"{_CONN}~0", _CONN),
            (_OnlySPartDeclaredFG, f"{_CONN}~zzz", f"{_CONN}~zzz"),
            (_AnyPartsFixedDeclaredFG, "toyfmt_fixed~v", "toyfmt_fixed~v"),
            (_AnyPartsCheckedFG, "toyfmt_lit~b", "toyfmt_lit~b"),
            (_RecordingDeclaredFG, f"{_CONN}~s", f"{_CONN}~s"),
        ],
        ids=[
            "any_part",
            "named_part",
            "digit_part",
            "undeclared_part",
            "fixed_name",
            "checked_literal",
            "no_output_parts",
        ],
    )
    def test_find_sources_sees_the_name_resolution_reads(
        self, group: Any, request_name: str, expected: str, pointed: bool
    ) -> None:
        options = Options({group.get_class_name(): _PART_COLUMNS} if pointed else {})
        dac = None if pointed else toy_dac(h1=_PART_COLUMNS)
        group.probed = []

        assert group.has_source(options, dac, request_name) is True

        assert group.probed != []
        assert set(group.probed) == {expected}


class TestPartNameMatchesWithoutPartResolution:
    """The hook without resolve_parts matches a declared part name as a whole."""

    def test_the_hook_without_resolve_parts_matches_a_declared_part_name(self) -> None:
        outcome = call_match_hook(_AnyPartsDeclaredFG, f"{_CONN}~s", Options(), toy_dac(h1=_PART_COLUMNS))

        assert outcome.matched is True

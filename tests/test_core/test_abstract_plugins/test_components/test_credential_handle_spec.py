"""credential_handle_spec: plan-time handle validation, plan records and display."""

import dataclasses
import gc
import inspect
import re
import types
from collections import UserList, deque
from pathlib import Path
from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd
import pytest

from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.credential import RegisteredCredential
from mloda.core.abstract_plugins.components.credential_scrub import current_registered_secrets
from mloda.core.abstract_plugins.components.credential_access import ResolvedCredential, credentials_scope
from mloda.core.abstract_plugins.components.credential_handle import handle_option_keys, refuse_credential_option_values
from mloda.core.abstract_plugins.components.input_data.read_db_fg import DBTable
from mloda.core.prepare.identify_feature_group import FeatureResolutionError
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import FeatureChainParser
from mloda.core.abstract_plugins.components.match_rejection import collect_match_rejections
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.utils import (
    defer_match_abort,
    escalate_match_abort,
    is_credential_abort,
    is_match_abort,
)
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser_mixin import FeatureChainParserMixin
from mloda.core.api.plan_lock import _lock_text
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.runtime.run import ExecutionOrchestrator
from tests.helpers.bound_credential_cases import bound_case, write_bound_sqlite
from tests.helpers.subclass_walks import count_key_walks, gc_paused
from tests.helpers.credential_handle_stubs import HANDLE_KEY, ChsRawSecretFG, ChsSource, ChsVaultFG
from tests.test_core.test_tooling.runner_recorder import record_runners
from mloda.provider import (
    ComputeFramework,
    CoreDeclineCode,
    CredentialReadRefused,
    DefaultOptionKeys,
    DataCreatorFeatureGroup,
    SourceMatch,
    read_credential,
    FeatureGroup,
    PropertySpec,
    credential_handle_spec,
    property_spec,
)
from mloda.steward import plan_content_hash
from mloda.user import (
    Credential,
    Feature,
    FeatureName,
    FilterType,
    GlobalFilter,
    ParallelizationMode,
    PluginCollector,
    mloda,
)
from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable

SECRET = "chs-secret-value-1234"  # nosec B105
OTHER_SECRET = "chs-other-secret-5678"  # nosec B105
BYTES_SECRET = b"chs-bytes-secret-9012"


class ChsFallbackFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_vault_a", "chs_plain_a", "chs_both_a", "chs_custom_a", "chs_up_req"}


class ChsDefaultFG(ChsSource):
    PROPERTY_MAPPING = {
        "chs_default_handle": credential_handle_spec("Defaulted handle.", default="vault-default"),
        "chs_optional_handle": credential_handle_spec("Optional handle.", default=None),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_default_a"}


class ChsTwoHandleFG(ChsSource):
    PROPERTY_MAPPING = {
        "chs_two_z_handle": credential_handle_spec("Second handle."),
        "chs_two_a_handle": credential_handle_spec("First handle."),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_two_a"}


class ChsPlainRefFG(ChsSource):
    PROPERTY_MAPPING = {"chs_plain_handle_ref": credential_handle_spec("Handle under a non credential-shaped key.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_plain_ref_a"}


class ChsFieldsFG(ChsSource):
    PROPERTY_MAPPING = {
        "chs_fields_handle": credential_handle_spec("Needs fields.", required_fields=("chs_user", "chs_pass"))
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_fields_a"}


class ChsCustomMatchFG(ChsSource):
    PROPERTY_MAPPING = {"chs_custom_handle": credential_handle_spec("Custom matcher handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_custom_a"}

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) == "chs_custom_a"


class ChsAbstractFG(ChsSource):
    PROPERTY_MAPPING = {"chs_abstract_handle": credential_handle_spec("Abstract handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_abstract_a"}

    @abstractmethod
    def chs_hook(self) -> None: ...


class ChsConcreteFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_abstract_a"}


class ChsGatedFG(ChsSource):
    PROPERTY_MAPPING = {"chs_gated_handle": credential_handle_spec("Gated handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_domain_a"}

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("chs_dom_a")


class ChsOpenDomainFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_domain_a"}

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("chs_dom_b")


class ChsFrameworkLoserFG(ChsSource):
    PROPERTY_MAPPING = {"chs_loser_handle": credential_handle_spec("Loses on framework.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_loser_a"}

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        return False


class ChsLoserWinnerFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_loser_a"}


class ChsPlainRequiredFG(ChsSource):
    PROPERTY_MAPPING = {"chs_plain_req": property_spec("Required plain option.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_plain_a"}


class ChsBothMissingFG(ChsSource):
    PROPERTY_MAPPING = {
        "chs_both_plain": property_spec("Required plain option."),
        "chs_both_handle": credential_handle_spec("Required handle."),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_both_a"}


class ChsPairFirstFG(ChsSource):
    PROPERTY_MAPPING = {"chs_pair_first_handle": credential_handle_spec("First handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_pair_a"}


class ChsPairSecondFG(ChsSource):
    PROPERTY_MAPPING = {"chs_pair_second_handle": credential_handle_spec("Second handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_pair_a"}


class ChsNeverMatchFG(ChsCustomMatchFG):
    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return False


class ChsNoneDefaultFG(ChsSource):
    PROPERTY_MAPPING = {"chs_none_handle": credential_handle_spec("Optional.", default=None)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_none_a"}


class ChsReqParentFG(ChsSource):
    PROPERTY_MAPPING = {"chs_req_handle": credential_handle_spec("Required handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_rq_a"}


class ChsReqUnrelatedOptFG(ChsSource):
    PROPERTY_MAPPING = {"chs_unrelated_handle": credential_handle_spec("Unrelated optional handle.", default=None)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_rq_a"}


class ChsReqOptChildFG(ChsReqParentFG):
    PROPERTY_MAPPING = {"chs_req_handle": credential_handle_spec("Optional handle.", default=None)}


class ChsReqSameKeyLoserFG(ChsSource):
    PROPERTY_MAPPING = {"chs_req_handle": credential_handle_spec("Same key, optional, no framework.", default=None)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_rq_a"}

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        return False


class ChsReqFallbackFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_rq_a"}


class ChsPatternFG(FeatureChainParserMixin, ChsSource):
    PREFIX_PATTERN = r".*__chspat$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {"chs_pat_handle": credential_handle_spec("Pattern handle.")}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsPatternFallbackFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"x__chspat"}


class ChsReqSameOptFG(ChsSource):
    PROPERTY_MAPPING = {"chs_req_handle": credential_handle_spec("Same key, optional.", default=None)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_rq_a"}


class ChsFieldsParentFG(ChsSource):
    PROPERTY_MAPPING = {"chs_fp_handle": credential_handle_spec("Needs fields.", required_fields=("chs_user",))}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_fp_a"}


class ChsFieldsChildFG(ChsFieldsParentFG):
    PROPERTY_MAPPING = {"chs_fp_handle": credential_handle_spec("Needs no fields.")}


class ChsTypoParentFG(ChsSource):
    PROPERTY_MAPPING = {"chs_typo_handle": credential_handle_spec("Typo handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_typo_a"}

    @classmethod
    def supports_compute_framework(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        compute_framework: type[ComputeFramework],
        *,
        part: str | None = None,
    ) -> bool:
        return False


class ChsTypoChildFG(ChsTypoParentFG):
    pass


class ChsTypoWinnerFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_typo_a"}


class ChsDecliningFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_dec_a"}

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return False


class ChsDecBadHandleFG(ChsSource):
    PROPERTY_MAPPING = {"chs_dec_handle": credential_handle_spec("Bad handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_dec_a"}


class ChsCfgFG(FeatureChainParserMixin, ChsSource):
    """Config-path group (matches on options only) with a required handle key."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chscfgnever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chs_cfg_op": property_spec("Op.", allowed_values={"sum"}),
        "chs_cfg_handle": credential_handle_spec("Cfg handle."),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsCfgExtraFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        "chs_cfgx_op": property_spec("Op.", allowed_values={"sum"}),
        "chs_cfgx_extra": property_spec("Required plain key.", allowed_values={"on"}),
        "chs_cfgx_handle": credential_handle_spec("Cfg handle."),
    }


def _escalating_guard(value: Any) -> bool:
    raise escalate_match_abort(RuntimeError("guard abort"))


def _deferring_guard(value: Any) -> bool:
    raise defer_match_abort(RuntimeError("guard deferred abort"))


class ChsCfgGenericFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        DefaultOptionKeys.order_by: property_spec("Required generic key."),
        "chs_cfgg_handle": credential_handle_spec("Cfg handle."),
    }


class ChsCfgGuardFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        "chs_cfgd_kind": property_spec("Ownership key.", match_guard=lambda v: v == "mine"),
        "chs_cfgd_handle": credential_handle_spec("Cfg handle."),
    }


class ChsCfgInFeaturesFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        DefaultOptionKeys.in_features: property_spec("Inputs."),
        "chs_cfgi_handle": credential_handle_spec("Cfg handle."),
    }


class ChsCfgOptFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        "chs_cfgo_opt": property_spec("Optional plain key.", default="x"),
        "chs_cfgo_handle": credential_handle_spec("Cfg handle."),
    }


class ChsCfgEscalatingGuardFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        "chs_cfge_kind": property_spec("Ownership key.", match_guard=_escalating_guard),
        "chs_cfge_handle": credential_handle_spec("Cfg handle."),
    }


class ChsCfgDeferringGuardFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        "chs_cfgf_kind": property_spec("Ownership key.", match_guard=_deferring_guard),
        "chs_cfgf_handle": credential_handle_spec("Cfg handle."),
    }


class ChsCfgSiblingFG(ChsCfgFG):
    PROPERTY_MAPPING = {
        "chs_cfg_op": property_spec("Op.", allowed_values={"sum"}),
        "chs_cfg_alt_handle": credential_handle_spec("Sibling handle."),
    }


class ChsCfgFallbackFG(ChsSource):
    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) == "chs_cfg_col"


class ChsCfgPlainSiblingFG(FeatureChainParserMixin, ChsSource):
    """Config-path sibling declaring a plain option close to ChsCfgFG's handle key."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chscfgplainnever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chs_cfg_op": property_spec("Op.", allowed_values={"sum"}),
        "chs_cfg_handler": property_spec("Plain handler name."),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsDomRaisingFG(FeatureChainParserMixin, ChsSource):
    """Config-path group without handle keys whose get_domain raises."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chsdomnever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {"chs_domr_op": property_spec("Op.", allowed_values={"sum"})}

    @classmethod
    def get_domain(cls) -> Domain:
        raise RuntimeError("broken get_domain")

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsDomWinnerFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_domr_col"}

    @classmethod
    def get_domain(cls) -> Domain:
        return Domain("chs_domr")


def _plugins(*groups: type[FeatureGroup]) -> PluginCollector:
    return PluginCollector.enabled_feature_groups(set(groups))


def _dac(**handles: Any) -> DataAccessCollection:
    return DataAccessCollection(credentials={handle: value for handle, value in handles.items()})


def _vault(handle: str, name: str = "chs_vault_a") -> Feature:
    return Feature(name, options={HANDLE_KEY: handle})


def _prepare(features: list[Feature], dac: DataAccessCollection | None, plugins: PluginCollector) -> Any:
    return mloda.prepare(
        features, compute_frameworks=[PandasDataFrame], data_access_collection=dac, plugin_collector=plugins
    )


def _explain(features: list[Feature], dac: DataAccessCollection | None, plugins: PluginCollector) -> Any:
    return mloda.explain(
        features, compute_frameworks=[PandasDataFrame], data_access_collection=dac, plugin_collector=plugins
    )


def _run_all(features: list[Feature], dac: DataAccessCollection | None, plugins: PluginCollector) -> Any:
    return mloda.run_all(
        features, compute_frameworks=[PandasDataFrame], data_access_collection=dac, plugin_collector=plugins
    )


ENTRY_POINTS = [_prepare, _explain, _run_all]
Entry = Callable[[list[Feature], DataAccessCollection | None, PluginCollector], Any]


def _refusal(
    entry: Entry, features: list[Feature], dac: DataAccessCollection | None, *groups: type[FeatureGroup]
) -> str:
    with pytest.raises(ValueError) as exc:
        entry(features, dac, _plugins(*groups))
    return str(exc.value)


def _abort(entry: Entry, features: list[Feature], dac: DataAccessCollection | None, *groups: type[FeatureGroup]) -> str:
    """Like _refusal, and the error must be a marked match abort that is not a FeatureResolutionError."""
    with pytest.raises(ValueError) as exc:
        entry(features, dac, _plugins(*groups))
    assert is_match_abort(exc.value)
    assert not isinstance(exc.value, FeatureResolutionError)
    return str(exc.value)


def _abort_refusal(
    entry: Entry, features: list[Feature], dac: DataAccessCollection | None, *groups: type[FeatureGroup]
) -> str:
    """Like _refusal, and the raised error carries the credential abort mark."""
    with pytest.raises(ValueError) as exc:
        entry(features, dac, _plugins(*groups))
    assert is_credential_abort(exc.value)
    return str(exc.value)


@pytest.mark.parametrize("value", [987654321, {"password": OTHER_SECRET}, ""])
def test_the_prefix_path_rewrap_keeps_the_credential_abort_mark(value: Any) -> None:
    spec = credential_handle_spec("Handle.")

    with pytest.raises(ValueError) as exc:
        FeatureChainParser._validate_property_value(value, value, HANDLE_KEY, spec)

    assert is_match_abort(exc.value)
    assert is_credential_abort(exc.value)
    assert str(exc.value).startswith(f"Option '{HANDLE_KEY}': ")
    assert OTHER_SECRET not in str(exc.value)


def _steps(session: Any, group: type[FeatureGroup]) -> list[FeatureGroupStep]:
    return [s for s in session.engine.execution_planner if isinstance(s, FeatureGroupStep) and s.feature_group is group]


class TestBoundHandleIsNotGranted:
    """A bound handle is reported on the features, never in the step's declared handles that feed the grant."""

    def test_a_database_source_step_keeps_declared_handles_empty_and_reports_the_bound_one(
        self, tmp_path: Path
    ) -> None:
        dac, _, _ = bound_case(tmp_path, "named")
        session = mloda.prepare(
            ["bound_col"],
            compute_frameworks=[PyArrowTable],
            data_access_collection=dac,
            plugin_collector=_plugins(SqliteFG),
        )

        (step,) = _steps(session, SqliteFG)
        assert step.credential_handles == ()
        assert step.features.credential_handles == ("db-main",)
        assert step.features.bound_credential_handle == "db-main"

    def test_a_source_group_cannot_read_the_bound_credential_at_run_time(self, tmp_path: Path) -> None:
        dac, _, _ = bound_case(tmp_path, "named")

        class _ReadingSqliteFG(SqliteFG):
            @classmethod
            def _fetch(cls, connection: Any, table: str, features: Any) -> Any:
                read_credential("db-main")
                return super()._fetch(connection, table, features)

        with pytest.raises(CredentialReadRefused, match="db-main"):
            mloda.run_all(
                ["bound_col"],
                compute_frameworks=[PyArrowTable],
                data_access_collection=dac,
                plugin_collector=_plugins(_ReadingSqliteFG),
                parallelization_modes={ParallelizationMode.SYNC},
            )

    def test_a_source_match_without_credentials_plans_and_reports_no_handle(self) -> None:
        class _NoCredentialAccess:
            table = None

        class _NoCredentialFG(SqliteFG):
            @classmethod
            def _hidden_source(cls, match: SourceMatch) -> str:
                return match.source

            @classmethod
            def columns(cls, match: SourceMatch) -> tuple[str, ...]:
                return ("bound_col",)

            @classmethod
            def _raw_reason(cls, match: SourceMatch) -> str | None:
                return None

            @classmethod
            def data_access_identity(cls, match: SourceMatch) -> str:
                return match.source

            @classmethod
            def find_sources(
                cls,
                route: Any,
                feature_name: str,
                options: Options,
                data_access_collection: DataAccessCollection | None,
            ) -> list[SourceMatch]:
                return [SourceMatch("no-credential-source", _NoCredentialAccess())]

        steps = mloda.explain(
            ["bound_col"],
            compute_frameworks=[PyArrowTable],
            data_access_collection=_dac(**{"db-main": {"sqlite": "unused.db"}}),
            plugin_collector=_plugins(_NoCredentialFG),
        )

        (compute,) = [s for s in steps if s.step_kind == "compute"]
        assert compute.credential_handles == ()

    def test_one_credential_registered_under_two_handles_reports_the_selected_handle(self, tmp_path: Path) -> None:
        shared = Credential(sqlite=str(write_bound_sqlite(tmp_path)))
        session = mloda.prepare(
            [Feature("bound_col", options={"data_access_handle": "auditor"})],
            compute_frameworks=[PyArrowTable],
            data_access_collection=DataAccessCollection(credentials={"reader": shared, "auditor": shared}),
            plugin_collector=_plugins(SqliteFG),
        )

        (step,) = _steps(session, SqliteFG)
        assert step.features.credential_handles == ("auditor",)


class TestPlanTimeRefusals:
    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    @pytest.mark.parametrize("handle", ["vault-typo", "ab" * 32])
    def test_unknown_handle_value_is_withheld_but_the_available_ones_are_named(self, entry: Entry, handle: str) -> None:
        dac = _dac(**{"vault-main": {"key": SECRET}, "vault-extra": {"key": OTHER_SECRET}})

        message = _abort_refusal(entry, [_vault(handle)], dac, ChsVaultFG)

        assert handle not in message
        assert "ChsVaultFG" in message
        assert "vault-main" in message
        assert "vault-extra" in message
        assert HANDLE_KEY in message
        assert SECRET not in message
        assert OTHER_SECRET not in message

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    def test_unknown_handle_without_a_collection_withholds_the_value(self, entry: Entry) -> None:
        message = _abort_refusal(entry, [_vault("vault-typo")], None, ChsVaultFG)

        assert "vault-typo" not in message
        assert HANDLE_KEY in message
        assert "ChsVaultFG" in message
        assert "not a registered credential" in message

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    def test_a_typo_ends_planning_even_when_another_group_matches_the_name(self, entry: Entry) -> None:
        message = _abort_refusal(
            entry, [_vault("vault-typo")], _dac(**{"vault-main": {"key": SECRET}}), ChsVaultFG, ChsFallbackFG
        )

        assert "vault-typo" not in message
        assert HANDLE_KEY in message
        assert "ChsVaultFG" in message
        assert "not a registered credential" in message

    def test_a_handle_registered_under_another_kind_names_both_kinds(self) -> None:
        dac = DataAccessCollection(files={"vault-main": "chs-file.csv"})

        message = _abort_refusal(_prepare, [_vault("vault-main")], dac, ChsVaultFG)

        assert "vault-main" in message
        assert "file" in message
        assert "credentials" in message

    def test_auto_named_credentials_are_counted_not_named(self) -> None:
        dac = DataAccessCollection(credentials=Credential(host="chs-auto-host-1"))

        message = _abort_refusal(_prepare, [_vault("vault-main")], dac, ChsVaultFG)

        assert "unnamed" in message
        assert "_auto_credentials_0" not in message
        assert "chs-auto-host-1" not in message

    def test_an_auto_handle_cannot_be_declared(self) -> None:
        dac = DataAccessCollection(credentials=Credential(host="chs-auto-host-1"))

        message = _abort_refusal(_prepare, [_vault("_auto_credentials_0")], dac, ChsVaultFG)

        assert "unnamed" in message
        assert "chs-auto-host-1" not in message

    @pytest.mark.parametrize("value", [987654321, ["vault-main"], ("vault-main",), ""])
    def test_a_non_str_or_empty_handle_aborts_naming_the_key(self, value: Any) -> None:
        feature = Feature("chs_vault_a", options={HANDLE_KEY: value})

        message = _abort_refusal(
            _prepare, [feature], _dac(**{"vault-main": {"key": SECRET}}), ChsVaultFG, ChsFallbackFG
        )

        assert HANDLE_KEY in message
        assert "987654321" not in message

    def test_a_missing_required_field_names_the_handle_and_the_field(self) -> None:
        dac = _dac(**{"vault-main": {"chs_user": SECRET}})
        feature = Feature("chs_fields_a", options={"chs_fields_handle": "vault-main"})

        message = _abort_refusal(_prepare, [feature], dac, ChsFieldsFG)

        assert "vault-main" in message
        assert "chs_pass" in message
        assert SECRET not in message

    def test_a_credential_with_every_required_field_plans(self) -> None:
        dac = _dac(**{"vault-main": {"chs_user": SECRET, "chs_pass": OTHER_SECRET}})
        feature = Feature("chs_fields_a", options={"chs_fields_handle": "vault-main"})

        assert mloda.explain(
            [feature],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=dac,
            plugin_collector=_plugins(ChsFieldsFG),
        )

    @pytest.mark.parametrize(
        ("credential", "path_part"),
        [
            ({"chs_blob": BYTES_SECRET}, "chs_blob"),
            ({"chs_outer": {"chs_inner": [BYTES_SECRET]}}, "chs_outer"),
            ({"chs_outer": ({"chs_inner": bytearray(BYTES_SECRET)},)}, "chs_outer"),
            ({"host": {"password": BYTES_SECRET}}, "host.password"),
            ({"password": {"host": BYTES_SECRET}}, "password.host"),
            ({"chs_outer": Credential(chs_inner=BYTES_SECRET)}, "chs_outer.chs_inner"),
        ],
    )
    def test_a_bytes_leaf_is_refused_naming_the_handle_and_key_path(
        self, credential: dict[str, Any], path_part: str
    ) -> None:
        message = _abort_refusal(_prepare, [_vault("vault-main")], _dac(**{"vault-main": credential}), ChsVaultFG)

        assert "vault-main" in message
        assert path_part in message
        assert "hex" in message or "base64" in message
        assert BYTES_SECRET.decode() not in message

    def test_a_cyclic_credential_does_not_hang_the_bytes_walk(self) -> None:
        cyclic: dict[str, Any] = {"chs_field": "chs-cyclic-value-1"}
        cyclic["chs_self"] = cyclic

        mloda.explain(
            [_vault("vault-main")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=_dac(**{"vault-main": cyclic}),
            plugin_collector=_plugins(ChsVaultFG),
        )

    def test_bytes_in_another_registered_credential_stay_accepted_and_resolve(self) -> None:
        dac = _dac(**{"vault-main": {"key": SECRET}, "source-db": {"dsn": BYTES_SECRET}})

        results = mloda.run_all(
            [_vault("vault-main")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=dac,
            plugin_collector=_plugins(ChsVaultFG),
        )

        assert results[0]["chs_vault_a"].tolist() == [1, 2, 3]

    @pytest.mark.parametrize(
        "credentials,public_keys",
        [
            ({"key": SECRET, "path": BYTES_SECRET}, None),
            ({"key": SECRET, "chs_pub_blob": BYTES_SECRET}, {"chs_pub_blob"}),
            ({"key": SECRET, "chs_pub_blob": memoryview(BYTES_SECRET)}, {"chs_pub_blob"}),
        ],
        ids=["safe_key", "declared_public_key", "declared_public_key_memoryview"],
    )
    def test_bytes_under_a_safe_or_public_key_are_accepted(
        self, credentials: dict[str, Any], public_keys: set[str] | None
    ) -> None:
        dac = DataAccessCollection(credentials={"vault-main": credentials}, public_credential_keys=public_keys)

        results = mloda.run_all(
            [_vault("vault-main")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=dac,
            plugin_collector=_plugins(ChsVaultFG),
        )

        assert results[0]["chs_vault_a"].tolist() == [1, 2, 3]

    def test_bytes_under_a_steward_secret_key_are_refused(self) -> None:
        dac = DataAccessCollection(
            credentials={"vault-main": {"key": SECRET, "host": BYTES_SECRET}}, secret_credential_keys={"host"}
        )

        message = _abort_refusal(_prepare, [_vault("vault-main")], dac, ChsVaultFG)

        assert "vault-main" in message
        assert "at 'host'" in message
        assert BYTES_SECRET.decode() not in message

    @pytest.mark.parametrize(
        "credential", [{"chs_blob": memoryview(BYTES_SECRET)}, {"password": [memoryview(BYTES_SECRET)]}]
    )
    def test_a_memoryview_leaf_is_refused_like_bytes(self, credential: dict[str, Any]) -> None:
        message = _abort_refusal(_prepare, [_vault("vault-main")], _dac(**{"vault-main": credential}), ChsVaultFG)

        assert "vault-main" in message
        assert "hex" in message or "base64" in message

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    def test_a_handle_in_context_is_refused_naming_the_key_and_the_group_placement(self, entry: Entry) -> None:
        feature = Feature("chs_vault_a", options=Options(group={}, context={HANDLE_KEY: "vault-main"}))

        message = _abort_refusal(entry, [feature], _dac(**{"vault-main": {"key": SECRET}}), ChsVaultFG)

        assert HANDLE_KEY in message
        assert "group" in message
        assert SECRET not in message

    def test_a_custom_matcher_override_is_still_validated(self) -> None:
        feature = Feature("chs_custom_a", options={"chs_custom_handle": "vault-typo"})

        message = _abort_refusal(_prepare, [feature], _dac(**{"vault-main": {"key": SECRET}}), ChsCustomMatchFG)

        assert "chs_custom_handle" in message
        assert "ChsCustomMatchFG" in message
        assert "not a registered credential" in message

    def test_an_abstract_candidate_is_not_validated(self) -> None:
        feature = Feature("chs_abstract_a", options={"chs_abstract_handle": "vault-typo"})

        session = _prepare([feature], None, _plugins(ChsAbstractFG, ChsConcreteFG))

        assert _steps(session, ChsConcreteFG)

    def test_a_domain_gated_candidate_with_a_bad_handle_does_not_abort(self) -> None:
        feature = Feature("chs_domain_a", options={"chs_gated_handle": "vault-typo"}, domain="chs_dom_b")

        session = _prepare([feature], None, _plugins(ChsGatedFG, ChsOpenDomainFG))

        assert _steps(session, ChsOpenDomainFG)

    def test_a_candidate_that_later_loses_on_a_framework_still_refuses(self) -> None:
        feature = Feature("chs_loser_a", options={"chs_loser_handle": "vault-typo"})

        message = _abort_refusal(_prepare, [feature], None, ChsFrameworkLoserFG, ChsLoserWinnerFG)

        assert "chs_loser_handle" in message
        assert "ChsFrameworkLoserFG" in message
        assert "not a registered credential" in message

    def test_a_parent_required_field_does_not_abort_a_subclass_that_wins(self) -> None:
        feature = Feature("chs_fp_a", options={"chs_fp_handle": "vault-main"})

        session = _prepare(
            [feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsFieldsParentFG, ChsFieldsChildFG)
        )

        assert _steps(session, ChsFieldsChildFG)

    def test_a_parent_with_a_bad_handle_still_aborts_when_its_subclass_loses_on_a_framework(self) -> None:
        feature = Feature("chs_typo_a", options={"chs_typo_handle": "vault-typo"})

        message = _abort(_prepare, [feature], None, ChsTypoParentFG, ChsTypoChildFG, ChsTypoWinnerFG)

        assert "chs_typo_handle" in message
        assert "ChsTypoChildFG" in message
        assert "not a registered credential" in message

    def test_a_declining_matcher_beside_a_bad_handle_still_gets_the_handle_refusal(self) -> None:
        feature = Feature("chs_dec_a", options={"chs_dec_handle": "vault-typo"})

        message = _abort(_prepare, [feature], None, ChsDecliningFG, ChsDecBadHandleFG)

        assert "chs_dec_handle" in message
        assert "ChsDecBadHandleFG" in message
        assert "not a registered credential" in message

    def test_a_refused_default_names_the_default_handle(self) -> None:
        message = _abort_refusal(
            _prepare, [Feature("chs_default_a")], _dac(**{"vault-main": {"key": SECRET}}), ChsDefaultFG
        )

        assert "vault-default" in message
        assert SECRET not in message


_FRESH = {"key": "chs-fresh-secret-4321"}  # nosec B105
_FRESH_FIELDS = {"chs_user": "chs-fresh-user-1", "chs_pass": "chs-fresh-pass-2"}  # nosec B105


class _RunRecorder(Extender):
    """Records on_run_start (with the RunContext) and every calculate_feature call."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.runs: list[Any] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        self.events.append("calculate")
        return func(*args, **kwargs)

    def on_run_start(self, run: Any, plan: Any, steps: Any) -> None:
        self.events.append("run_start")
        self.runs.append(run)


def _vault_session(recorder: _RunRecorder | None = None, dac: DataAccessCollection | None = None) -> Any:
    dac = _dac(**{"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}}) if dac is None else dac
    return mloda.prepare(
        [_vault("vault-a")],
        compute_frameworks=[PandasDataFrame],
        data_access_collection=dac,
        plugin_collector=_plugins(ChsVaultFG),
        function_extender=None if recorder is None else {recorder},
    )


def _refused_run(session: Any, recorder: _RunRecorder, entry: str = "run", **kwargs: Any) -> str:
    with pytest.raises(ValueError) as exc:
        getattr(session, entry)(**kwargs)
    assert recorder.events == []
    return str(exc.value)


_ARGUMENTS: dict[str, tuple[Callable[[str], dict[str, Any]], str]] = {
    "api_data": (lambda key: {"api_data": {key: {"c": [1]}}}, "differ from the prepared sets"),
    "parameters": (lambda key: {"parameters": {key: 1}}, "is not a runtime parameter"),
    "artifacts": (lambda key: {"artifacts": {key: 1}}, "are not artifact inputs"),
}


class TestRunStartRefusals:
    @pytest.mark.parametrize("entry", ["run", "stream_run"])
    @pytest.mark.parametrize("argument", ["api_data", "parameters", "artifacts"])
    @pytest.mark.parametrize("source", ["prepared", "per-run"])
    def test_an_argument_check_error_masks_a_registered_key(self, entry: str, argument: str, source: str) -> None:
        recorder = _RunRecorder()
        session = _vault_session(recorder)
        literal = SECRET if source == "prepared" else _FRESH["key"]
        build, fragment = _ARGUMENTS[argument]
        kwargs = build(literal)
        if source == "per-run":
            kwargs["credentials"] = {"vault-a": _FRESH}

        message = _refused_run(session, recorder, entry, **kwargs)

        assert fragment in message
        assert literal not in message
        assert "***" in message

    @pytest.mark.parametrize("entry", ["run", "stream_run"])
    @pytest.mark.parametrize("argument", ["api_data", "parameters", "artifacts"])
    def test_an_argument_check_error_keeps_an_unregistered_key(self, entry: str, argument: str) -> None:
        recorder = _RunRecorder()
        session = _vault_session(recorder)

        build, fragment = _ARGUMENTS[argument]
        message = _refused_run(session, recorder, entry, **build("chs_plain_unknown_key"))

        assert fragment in message
        assert "chs_plain_unknown_key" in message

    def test_stream_run_leaves_no_secret_registered_after_it_returns(self) -> None:
        session = _vault_session()

        stream = session.stream_run()

        assert current_registered_secrets() == frozenset()
        list(stream)

    def test_an_undeclared_handle_names_it_and_the_declared_ones(self) -> None:
        recorder = _RunRecorder()
        session = _vault_session(recorder)

        message = _refused_run(session, recorder, credentials={"vault-b": _FRESH})

        assert "vault-b" in message
        assert "vault-a" in message
        assert _FRESH["key"] not in message

    def test_a_session_prepared_without_a_collection_refuses_any_handle(self) -> None:
        recorder = _RunRecorder()
        session = mloda.prepare(
            ["chs_plain_a"],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_plugins(ChsFallbackFG),
            function_extender={recorder},
        )

        message = _refused_run(session, recorder, credentials={"vault-a": _FRESH})

        assert "vault-a" in message
        assert _FRESH["key"] not in message

    def test_stream_run_refuses_at_the_call_not_on_iteration(self) -> None:
        recorder = _RunRecorder()
        session = _vault_session(recorder)

        with pytest.raises(ValueError, match="vault-b"):
            session.stream_run(credentials={"vault-b": _FRESH})

        assert recorder.events == []

    def test_preparing_never_collects_credentials(self) -> None:
        with pytest.raises(TypeError):
            mloda.prepare(  # type: ignore[call-arg]
                [_vault("vault-a")],
                compute_frameworks=[PandasDataFrame],
                credentials={"vault-a": _FRESH},
            )

    @pytest.mark.parametrize("entry", ["run_all", "stream_all"])
    def test_the_all_entry_points_have_no_credentials_parameter(self, entry: str) -> None:
        assert "credentials" not in inspect.signature(getattr(mloda, entry)).parameters

    @pytest.mark.parametrize(
        ("factory", "credentials", "expected", "forbidden"),
        [
            (
                "fields",
                {"vault-main": {"chs_user": _FRESH_FIELDS["chs_user"]}},
                ("vault-main", "chs_pass"),
                _FRESH_FIELDS["chs_user"],
            ),
            ("vault", {"vault-a": {"chs_blob": BYTES_SECRET}}, ("vault-a", "chs_blob"), BYTES_SECRET.decode()),
            ("vault", {"vault-a": "chs-plain-string-secret"}, (), "chs-plain-string-secret"),
            ("vault", ["vault-a"], ("list",), "chs-unreachable-sentinel"),
            ("vault", {7: _FRESH}, ("int",), _FRESH["key"]),
        ],
        ids=["missing-field", "bytes-leaf", "mis-wrapped", "non-mapping", "non-str-key"],
    )
    def test_a_malformed_fresh_credential_is_refused_without_printing_its_value(
        self, factory: str, credentials: Any, expected: tuple[str, ...], forbidden: str
    ) -> None:
        recorder = _RunRecorder()
        if factory == "fields":
            session = mloda.prepare(
                [Feature("chs_fields_a", options={"chs_fields_handle": "vault-main"})],
                compute_frameworks=[PandasDataFrame],
                data_access_collection=_dac(**{"vault-main": dict(_FRESH_FIELDS)}),
                plugin_collector=_plugins(ChsFieldsFG),
                function_extender={recorder},
            )
        else:
            session = _vault_session(recorder)

        message = _refused_run(session, recorder, credentials=credentials)

        for part in expected:
            assert part in message
        assert forbidden not in message

    @pytest.mark.parametrize("declared_too", [False, True], ids=["source-only", "source-and-declared"])
    def test_a_handle_a_source_step_binds_is_refused_naming_the_handle(
        self, tmp_path: Path, declared_too: bool
    ) -> None:
        recorder = _RunRecorder()
        dac, _, _ = bound_case(tmp_path, "named")
        session = mloda.prepare(
            ["bound_col", _vault("db-main")] if declared_too else ["bound_col"],
            compute_frameworks=[PyArrowTable, PandasDataFrame] if declared_too else [PyArrowTable],
            data_access_collection=dac,
            plugin_collector=_plugins(SqliteFG, ChsVaultFG) if declared_too else _plugins(SqliteFG),
            function_extender={recorder},
        )

        message = _refused_run(session, recorder, credentials={"db-main": {"sqlite": "chs-other.db"}})

        assert "db-main" in message
        assert "prepare" in message
        assert "chs-other.db" not in message

    def test_a_successful_fresh_run_leaves_the_session_collection_unchanged(self) -> None:
        session = _vault_session()
        expected = {"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}}
        before = {h: dict(v) for h, v in session.data_access_collection.credentials.items()}

        session.run(credentials={"vault-a": _FRESH})

        after = {h: dict(v) for h, v in session.data_access_collection.credentials.items()}
        assert before == expected
        assert after == expected

    @pytest.mark.parametrize(
        "edit",
        [
            pytest.param(lambda credentials: credentials["vault-a"].update(key="edited-later"), id="field_edit"),
            pytest.param(lambda credentials: credentials.update({"vault-a": {"key": "edited-later"}}), id="replace"),
            pytest.param(lambda credentials: credentials.pop("vault-a"), id="delete"),
            pytest.param(lambda credentials: credentials.update({"vault-c": {"key": "added-later"}}), id="add"),
        ],
    )
    def test_a_later_edit_of_the_callers_collection_does_not_reach_the_session(
        self, edit: Callable[[dict[str, Any]], Any]
    ) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}})
        session = _vault_session(dac=dac)
        before = {handle: dict(value) for handle, value in session.data_access_collection.credentials.items()}

        edit(dac.credentials)

        after = {handle: dict(value) for handle, value in session.data_access_collection.credentials.items()}
        assert after == before
        assert session.data_access_collection is not dac

    @pytest.mark.parametrize("entry", ["run", "stream_run"])
    def test_the_fresh_value_is_not_reachable_from_the_runner_after_the_run(
        self, entry: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runners = record_runners(monkeypatch)
        session = _vault_session()

        if entry == "run":
            result = session.run(credentials={"vault-a": Credential(**_FRESH)})
            assert result
            assert result.artifacts is not None
        else:
            stream = session.stream_run(credentials={"vault-a": Credential(**_FRESH)})
            list(stream)
            assert stream.artifacts is not None

        assert len(runners) == 1
        for holder in (runners[0], runners[0].executor):
            collection = holder.data_access_collection
            if collection is not None:
                raw = [value for credential in collection.credentials.values() for value in dict(credential).values()]
                assert _FRESH["key"] not in raw

    def test_a_stream_closed_before_its_first_item_holds_no_orchestrator_or_collection(self) -> None:
        session = _vault_session()

        stream = session.stream_run(credentials={"vault-a": Credential(**_FRESH)})
        stream.close()

        held = list(vars(stream).values())
        assert not any(isinstance(value, ExecutionOrchestrator) for value in held)
        assert not any(isinstance(value, DataAccessCollection) for value in held)


class TestFreshRunRecord:
    def test_on_run_start_sees_sorted_handle_names_and_no_value(self) -> None:
        recorder = _RunRecorder()
        session = mloda.prepare(
            [_vault("vault-a"), _vault("vault-b", "chs_vault_b")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=_dac(**{"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}}),
            plugin_collector=_plugins(ChsVaultFG),
            function_extender={recorder},
        )

        session.run(credentials={"vault-b": {"key": "chs-fresh-b-4321"}, "vault-a": _FRESH})

        (run,) = recorder.runs[-1:]
        assert run.run_inputs.credentials == ("vault-a", "vault-b")
        for value in (_FRESH["key"], "chs-fresh-b-4321"):
            assert value not in repr(run)

    def test_a_warm_run_walks_the_registry_for_public_keys_zero_times(self, monkeypatch: pytest.MonkeyPatch) -> None:
        session = _vault_session()
        with gc_paused():
            gc.collect()
            session.run(credentials={"vault-a": _FRESH})
            walks = count_key_walks(monkeypatch, "_walk_public_credential_keys")
            session.run(credentials={"vault-a": _FRESH})

        assert walks == []

    def test_a_run_without_credentials_records_no_names(self) -> None:
        recorder = _RunRecorder()
        session = _vault_session(recorder)

        session.run()

        assert recorder.runs[-1].run_inputs.credentials == ()

    def test_the_plan_lock_and_hash_are_unchanged_by_a_fresh_run(self) -> None:
        session = _vault_session()
        before = session.resolved_plan()
        text_before, hash_before = _lock_text(before), plan_content_hash(before)

        session.run(credentials={"vault-a": _FRESH})

        after = session.resolved_plan()
        assert _lock_text(after) == text_before
        assert plan_content_hash(after) == hash_before
        assert _FRESH["key"] not in _lock_text(after)
        assert _FRESH["key"] not in repr(after)
        step = next(s for s in after if s.feature_group is ChsVaultFG)
        assert "vault-a" in step.credential_handles


class TestRunSurfaceCredentials:
    def test_lists_the_declared_handles_run_accepts(self) -> None:
        session = _vault_session()

        assert session.run_surface.credentials == ("vault-a",)
        session.run(credentials={name: _FRESH for name in session.run_surface.credentials})

    @pytest.mark.parametrize("declared_too", [False, True], ids=["source-only", "source-and-declared"])
    def test_a_source_bound_handle_is_not_listed(self, tmp_path: Path, declared_too: bool) -> None:
        dac, _, _ = bound_case(tmp_path, "named")
        session = mloda.prepare(
            ["bound_col", _vault("db-main")] if declared_too else ["bound_col"],
            compute_frameworks=[PyArrowTable, PandasDataFrame] if declared_too else [PyArrowTable],
            data_access_collection=dac,
            plugin_collector=_plugins(SqliteFG, ChsVaultFG) if declared_too else _plugins(SqliteFG),
        )

        assert session.run_surface.credentials == ()


def test_a_credential_handle_spec_can_never_be_a_runtime_parameter() -> None:
    with pytest.raises(ValueError, match="runtime"):
        dataclasses.replace(credential_handle_spec("Handle."), runtime=True)


def test_deferred_binding_is_fixed_on_a_credential_handle_spec() -> None:
    with pytest.raises(ValueError, match="deferred_binding"):
        dataclasses.replace(credential_handle_spec("Handle."), deferred_binding=True)


def test_required_when_is_refused_beside_a_str_default() -> None:
    with pytest.raises(ValueError) as exc:
        credential_handle_spec("Handle.", default="vault-x", required_when=lambda options: True)

    assert "required_when" in str(exc.value)
    assert "default" in str(exc.value)


class TestMissingHandleKeyAborts:
    """A required handle key that is absent aborts planning instead of falling back to another group."""

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    def test_a_missing_handle_key_aborts_despite_a_fallback_group(self, entry: Entry) -> None:
        message = _abort_refusal(entry, [Feature("chs_vault_a")], None, ChsVaultFG, ChsFallbackFG)

        assert HANDLE_KEY in message
        assert "ChsVaultFG" in message

    @pytest.mark.parametrize("with_fallback", [True, False])
    def test_a_misspelled_handle_key_names_the_close_match(self, with_fallback: bool) -> None:
        typo = "chs_vault_tokne"
        feature = Feature("chs_vault_a", options={typo: "vault-main"})
        groups: tuple[type[FeatureGroup], ...] = (ChsVaultFG, ChsFallbackFG) if with_fallback else (ChsVaultFG,)

        message = _abort_refusal(_prepare, [feature], _dac(**{"vault-main": {"key": SECRET}}), *groups)

        assert HANDLE_KEY in message
        assert "ChsVaultFG" in message
        assert f"did you mean '{typo}'" in message
        assert SECRET not in message

    def test_a_missing_handle_key_without_a_close_match_has_no_suggestion(self) -> None:
        feature = Feature("chs_vault_a", options={"chs_unrelated": "x"})

        message = _abort_refusal(_prepare, [feature], None, ChsVaultFG, ChsFallbackFG)

        assert HANDLE_KEY in message
        assert "did you mean" not in message

    def test_a_group_missing_a_handle_and_a_plain_key_names_the_handle_key(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chs_both_a")], None, ChsBothMissingFG, ChsFallbackFG)

        assert "chs_both_handle" in message

    def test_another_handle_declaring_group_that_matches_wins_over_the_abort(self) -> None:
        feature = Feature("chs_pair_a", options={"chs_pair_second_handle": "vault-main"})

        session = _prepare(
            [feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsPairFirstFG, ChsPairSecondFG)
        )

        assert _steps(session, ChsPairSecondFG)
        assert not _steps(session, ChsPairFirstFG)

    def test_an_unrelated_group_with_another_optional_handle_does_not_suppress_the_abort(self) -> None:
        feature = Feature("chs_rq_a", options={"chs_req_handel": "good"})

        message = _abort(_prepare, [feature], None, ChsReqParentFG, ChsReqUnrelatedOptFG)

        assert "chs_req_handle" in message
        assert "ChsReqParentFG" in message
        assert "did you mean 'chs_req_handel'" in message

    def test_a_subclass_making_the_key_optional_wins_over_the_abort(self) -> None:
        session = _prepare([Feature("chs_rq_a")], None, _plugins(ChsReqParentFG, ChsReqOptChildFG))

        assert _steps(session, ChsReqOptChildFG)
        assert not _steps(session, ChsReqParentFG)

    def test_a_group_declaring_the_same_key_optionally_wins_over_the_abort(self) -> None:
        session = _prepare([Feature("chs_rq_a")], None, _plugins(ChsReqParentFG, ChsReqSameOptFG))

        assert _steps(session, ChsReqSameOptFG)
        assert not _steps(session, ChsReqParentFG)

    def test_a_same_key_group_that_loses_on_frameworks_does_not_suppress_the_abort(self) -> None:
        feature = Feature("chs_rq_a", options={"chs_req_handel": "good"})

        message = _abort(_prepare, [feature], None, ChsReqParentFG, ChsReqSameKeyLoserFG, ChsReqFallbackFG)

        assert "chs_req_handle" in message
        assert "ChsReqParentFG" in message

    @pytest.mark.parametrize("with_fallback", [False, True])
    def test_a_name_pattern_group_aborts_on_a_misspelled_handle_key(self, with_fallback: bool) -> None:
        groups: list[type[FeatureGroup]] = [ChsPatternFG]
        if with_fallback:
            groups.append(ChsPatternFallbackFG)

        message = _abort(_prepare, [Feature("x__chspat", options={"chs_pat_handel": "good"})], None, *groups)

        assert "chs_pat_handle" in message
        assert "ChsPatternFG" in message

    def test_a_group_missing_two_handle_keys_names_both(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chs_two_a")], None, ChsTwoHandleFG)

        assert "chs_two_a_handle" in message
        assert "chs_two_z_handle" in message

    @staticmethod
    def _absent_handle_group() -> type[FeatureGroup]:
        class ChsAbsentMixinFG(FeatureChainParserMixin, ChsSource):
            MIN_IN_FEATURES = 0
            PROPERTY_MAPPING = {HANDLE_KEY: credential_handle_spec("Mixin handle.")}

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"chs_absent_a"}

            @classmethod
            def match_feature_group_criteria(
                cls,
                feature_name: FeatureName | str,
                options: Options,
                data_access_collection: DataAccessCollection | None = None,
            ) -> bool:
                return str(feature_name) == "chs_absent_a"

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return None

        return ChsAbsentMixinFG

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    def test_an_absent_required_handle_is_refused_on_the_mixin_matcher_route(self, entry: Entry) -> None:
        group = self._absent_handle_group()

        message = _abort(entry, [Feature("chs_absent_a")], None, group)

        assert HANDLE_KEY in message
        assert group.__name__ in message
        assert "requires credential handle option" in message

    def test_a_missing_plain_required_key_keeps_the_fallback(self) -> None:
        session = _prepare([Feature("chs_plain_a")], None, _plugins(ChsPlainRequiredFG, ChsFallbackFG))

        assert _steps(session, ChsFallbackFG)

    def test_a_none_default_handle_without_a_key_still_resolves_to_the_declaring_group(self) -> None:
        session = _prepare([Feature("chs_none_a")], None, _plugins(ChsNoneDefaultFG))

        assert _steps(session, ChsNoneDefaultFG)

    def test_a_custom_matcher_that_returns_false_keeps_the_fallback(self) -> None:
        session = _prepare([Feature("chs_custom_a")], None, _plugins(ChsNeverMatchFG, ChsFallbackFG))

        assert _steps(session, ChsFallbackFG)

    def test_a_config_path_group_records_no_rejection_for_a_misspelled_handle_key(self) -> None:
        options = Options({"chs_cfg_op": "sum", "chs_cfg_handel": "vault-main"})

        with collect_match_rejections() as reasons:
            matched = ChsCfgFG.match_feature_group_criteria("chs_cfg_col", options, _dac())

        assert matched is False
        assert not reasons

    @pytest.mark.parametrize("with_fallback", [True, False])
    @pytest.mark.parametrize(
        "group, options, typo, handle_key",
        [
            (ChsCfgFG, {"chs_cfg_op": "sum", "chs_cfg_handel": "vault-main"}, "chs_cfg_handel", "chs_cfg_handle"),
            (
                ChsCfgGuardFG,
                {"chs_cfgd_kind": "mine", "chs_cfgd_handel": "vault-main"},
                "chs_cfgd_handel",
                "chs_cfgd_handle",
            ),
        ],
        ids=["plain-key", "guard-accepts"],
    )
    def test_a_config_path_group_aborts_on_a_misspelled_handle_key(
        self, group: type[FeatureGroup], options: dict[str, str], typo: str, handle_key: str, with_fallback: bool
    ) -> None:
        feature = Feature("chs_cfg_col", options=options)
        groups: tuple[type[FeatureGroup], ...] = (group, ChsCfgFallbackFG) if with_fallback else (group,)

        message = _abort(_prepare, [feature], _dac(**{"vault-main": {"key": SECRET}}), *groups)

        assert handle_key in message
        assert group.__name__ in message
        assert f"did you mean '{typo}'" in message
        assert SECRET not in message

    def test_a_config_path_group_with_the_correct_handle_key_resolves(self) -> None:
        feature = Feature("chs_cfg_col", options={"chs_cfg_op": "sum", "chs_cfg_handle": "vault-main"})

        session = _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsCfgFG))

        assert _steps(session, ChsCfgFG)

    @pytest.mark.parametrize(
        "group, options",
        [
            (ChsCfgFG, {"chs_cfg_op": "sum", "chs_unrelated": "vault-main"}),
            (ChsCfgFG, {"chs_cfg_op": "sum"}),
            (ChsCfgEscalatingGuardFG, {"chs_cfge_kind": "x"}),
            (ChsCfgDeferringGuardFG, {"chs_cfgf_kind": "x"}),
            (ChsCfgGuardFG, {"chs_cfgd_kind": "other", "chs_cfgd_handel": "vault-main"}),
            (ChsCfgEscalatingGuardFG, {"chs_cfge_kind": "x", "chs_cfge_handel": "vault-main"}),
            (ChsCfgDeferringGuardFG, {"chs_cfgf_kind": "x", "chs_cfgf_handel": "vault-main"}),
        ],
        ids=[
            "unrelated-key",
            "no-handle-key",
            "escalating-guard",
            "deferring-guard",
            "typo-guard-declines",
            "typo-escalating-guard",
            "typo-deferring-guard",
        ],
    )
    def test_a_config_path_group_missing_its_handle_keeps_the_fallback(
        self, group: type[FeatureGroup], options: dict[str, str]
    ) -> None:
        feature = Feature("chs_cfg_col", options=options)

        session = _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(group, ChsCfgFallbackFG))

        assert _steps(session, ChsCfgFallbackFG)

    @pytest.mark.parametrize(
        "group, options, absent_keys",
        [
            (ChsCfgFG, {"chs_cfg_op": "sum", "chs_unrelated": "vault-main"}, ["chs_cfg_handle"]),
            (ChsCfgGuardFG, {"chs_cfgd_kind": "mine"}, ["chs_cfgd_handle"]),
            (ChsCfgExtraFG, {"chs_cfgx_op": "sum"}, ["chs_cfgx_extra", "chs_cfgx_handle"]),
            (
                ChsCfgExtraFG,
                {"chs_cfgx_op": "sum", "chs_cfgx_handel": "vault-main"},
                ["chs_cfgx_extra", "chs_cfgx_handle", "did you mean 'chs_cfgx_handel'"],
            ),
        ],
        ids=["plain-key", "guard-accepts", "plain-key-also-missing", "typo-and-plain-key-missing"],
    )
    def test_a_config_path_missing_handle_key_records_a_near_miss(
        self, group: type[FeatureGroup], options: dict[str, str], absent_keys: list[str]
    ) -> None:
        feature = Feature("chs_cfg_col", options=options)

        with pytest.raises(FeatureResolutionError) as exc:
            _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(group))

        assert group.__name__ in str(exc.value)
        for key in absent_keys:
            assert key in str(exc.value)
        assert exc.value.result.eliminations[group].code == CoreDeclineCode.REQUIRED_OPTION_ABSENT

    @pytest.mark.parametrize(
        "group, options",
        [
            (ChsCfgFG, {"chs_unrelated": "vault-main"}),
            (ChsCfgGenericFG, {"order_by": "ts"}),
            (ChsCfgGuardFG, {"chs_cfgd_kind": "other"}),
            (ChsCfgOptFG, {"chs_cfgo_opt": "y"}),
            (ChsCfgInFeaturesFG, {"in_features": "chs_src"}),
            (ChsCfgGuardFG, {"chs_cfgd_kind": "other", "chs_cfgd_handel": "vault-main"}),
        ],
        ids=[
            "unrelated-key",
            "optional-generic-key",
            "guard-would-decline",
            "optional-own-key",
            "in-features-only",
            "typo-guard-would-decline",
        ],
    )
    def test_a_config_path_near_miss_needs_one_of_the_groups_own_plain_keys(
        self, group: type[FeatureGroup], options: dict[str, str]
    ) -> None:
        feature = Feature("chs_cfg_col", options=options)

        with pytest.raises(FeatureResolutionError) as exc:
            _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(group))

        assert group not in exc.value.result.eliminations

    def test_a_config_path_group_also_missing_another_required_key_keeps_the_fallback(self) -> None:
        feature = Feature("chs_cfg_col", options={"chs_cfgx_op": "sum", "chs_cfgx_handel": "vault-main"})

        session = _prepare(
            [feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsCfgExtraFG, ChsCfgFallbackFG)
        )

        assert _steps(session, ChsCfgFallbackFG)

    def test_a_sibling_handle_key_matched_by_another_config_path_group_wins_over_the_abort(self) -> None:
        feature = Feature("chs_cfg_col", options={"chs_cfg_op": "sum", "chs_cfg_alt_handle": "vault-main"})

        session = _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsCfgFG, ChsCfgSiblingFG))

        assert _steps(session, ChsCfgSiblingFG)
        assert not _steps(session, ChsCfgFG)

    def test_a_sibling_declaring_a_close_plain_option_that_wins_does_not_abort(self) -> None:
        feature = Feature("chs_cfg_col", options={"chs_cfg_op": "sum", "chs_cfg_handler": "x"})

        session = _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsCfgFG, ChsCfgPlainSiblingFG))

        assert _steps(session, ChsCfgPlainSiblingFG)

    def test_an_unrelated_group_without_handle_keys_whose_get_domain_raises_does_not_break_planning(self) -> None:
        feature = Feature("chs_domr_col", domain="chs_domr")

        session = _prepare([feature], None, _plugins(ChsDomRaisingFG, ChsDomWinnerFG))

        assert _steps(session, ChsDomWinnerFG)


def _option_is(key: str, value: str) -> Callable[[Any], bool]:
    return lambda options: bool(options.get(key) == value)


def _always(options: Any) -> bool:
    return True


def _raising(options: Any) -> bool:
    raise RuntimeError("chsc predicate failure")


def _raising_on_boom(options: Any) -> bool:
    if options.get("chsc_late_backend") == "boom":
        raise RuntimeError("chsc predicate failure")
    return False


class ChsCondFG(ChsSource):
    PROPERTY_MAPPING = {
        "chsc_backend": property_spec("Backend.", default="local"),
        "chsc_handle": credential_handle_spec(
            "Conditional handle.", required_when=_option_is("chsc_backend", "remote")
        ),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_a"}


class ChsCondNoneDefaultFG(ChsSource):
    PROPERTY_MAPPING = {
        "chsc_backend": property_spec("Backend.", default="local"),
        "chsc_handle": credential_handle_spec(
            "Conditional handle.", default=None, required_when=_option_is("chsc_backend", "remote")
        ),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_a"}


class ChsCondPlainFirstFG(ChsSource):
    PROPERTY_MAPPING = {
        "chsc_pair_plain": property_spec("Conditional plain key.", required_when=_always),
        "chsc_pair_handle": credential_handle_spec("Conditional handle.", required_when=_always),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_pair_a"}


class ChsCondBeatenFG(ChsSource):
    PROPERTY_MAPPING = {"chsc_win_handle": credential_handle_spec("Conditional handle.", required_when=_always)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_win_a"}


class ChsCondOptionalSiblingFG(ChsSource):
    PROPERTY_MAPPING = {"chsc_win_handle": credential_handle_spec("Optional handle.", default=None)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_win_a"}


class ChsCondRemoteNameFG(FeatureChainParserMixin, ChsSource):
    PREFIX_PATTERN = r".*__(?P<chsc_rn_backend>\w+)_chscrn$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chsc_rn_backend": property_spec("Backend."),
        "chsc_rn_handle": credential_handle_spec(
            "Conditional handle.", required_when=_option_is("chsc_rn_backend", "remote")
        ),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsCondNotLocalNameFG(FeatureChainParserMixin, ChsSource):
    PREFIX_PATTERN = r".*__(?P<chsc_nl_backend>\w+)_chscnl$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chsc_nl_backend": property_spec("Backend."),
        "chsc_nl_handle": credential_handle_spec(
            "Conditional handle.", required_when=lambda options: options.get("chsc_nl_backend") != "local"
        ),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsCondDefaultBackendFG(ChsSource):
    PROPERTY_MAPPING = {
        "chsc_def_backend": property_spec("Backend.", default="remote"),
        "chsc_def_handle": credential_handle_spec(
            "Conditional handle.", required_when=_option_is("chsc_def_backend", "remote")
        ),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_def_a"}


class ChsCondCfgFG(FeatureChainParserMixin, ChsSource):
    """Config-path group (matches on options only) with a conditional handle key."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chsccfgnever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chsc_cfg_op": property_spec("Op.", allowed_values={"sum"}),
        "chsc_cfg_handle": credential_handle_spec("Cfg handle.", required_when=_option_is("chsc_cfg_op", "sum")),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsCondCfgPlainSiblingFG(FeatureChainParserMixin, ChsSource):
    """Config-path sibling declaring a plain option close to ChsCondCfgFG's handle key."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chsccfgplainnever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chsc_cfg_op": property_spec("Op.", allowed_values={"sum"}),
        "chsc_cfg_handler": property_spec("Plain handler name."),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsCondRaisingFG(ChsSource):
    PROPERTY_MAPPING = {"chsc_raise_handle": credential_handle_spec("Conditional handle.", required_when=_raising)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_raise_a"}


class ChsCondLateRaisingFG(ChsSource):
    PROPERTY_MAPPING = {
        "chsc_late_backend": property_spec("Backend.", default="boom"),
        "chsc_late_handle": credential_handle_spec("Conditional handle.", required_when=_raising_on_boom),
    }

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_late_a"}


class ChsCondOverrideFG(ChsSource):
    PROPERTY_MAPPING = {"chsc_ovr_handle": credential_handle_spec("Conditional handle.", required_when=_always)}

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        return str(feature_name) == "chsc_ovr_a"


class ChsCondFallbackFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_a", "chsc_pair_a", "x__remote_chscrn", "chsc_raise_a", "chsc_ovr_a"}


def _conditional_sentence(group: type[FeatureGroup], key: str, hint: str = "") -> str:
    return f"{group.__name__} requires credential handle option '{key}' for these options, which is not set{hint}."


def _part_group(case: str) -> type[FeatureGroup]:
    """A pattern group with output parts and one required handle, built per test."""
    cases: dict[str, tuple[str, dict[str, PropertySpec]]] = {
        "unconditional": (r".*__chspartu$", {"chsc_pu_handle": credential_handle_spec("Handle.")}),
        "conditional": (
            r".*__chspartc$",
            {"chsc_pc_handle": credential_handle_spec("Handle.", required_when=_always)},
        ),
        "base-name-binding": (
            r".*__(?P<chsc_pb_backend>\w+)_chspartb$",
            {
                "chsc_pb_backend": property_spec("Backend."),
                "chsc_pb_handle": credential_handle_spec(
                    "Handle.", required_when=_option_is("chsc_pb_backend", "remote")
                ),
            },
        ),
    }
    pattern, mapping = cases[case]

    class ChsPartFG(FeatureChainParserMixin, ChsSource):
        PREFIX_PATTERN = pattern
        MIN_IN_FEATURES = 0
        OUTPUT_PARTS = ("a", "b")
        PROPERTY_MAPPING = mapping

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return None

    return ChsPartFG


class ChsPartFallbackFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"x__chspartu~a", "x__chspartc~a", "x__remote_chspartb~a"}


def _claiming_group(mapping: dict[str, Any]) -> type[FeatureGroup]:
    """A mixin group whose overridden matcher claims a name it has no pattern for."""

    class ChsClaimingFG(FeatureChainParserMixin, ChsSource):
        MIN_IN_FEATURES = 0
        PROPERTY_MAPPING = mapping

        @classmethod
        def match_feature_group_criteria(
            cls,
            feature_name: FeatureName | str,
            options: Options,
            data_access_collection: DataAccessCollection | None = None,
        ) -> bool:
            return str(feature_name) == "chsc_claim_a"

        def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
            return None

    return ChsClaimingFG


class ChsClaimFallbackFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chsc_claim_a"}


class ChsCondCfgPlainUncondFG(FeatureChainParserMixin, ChsSource):
    """Config-path group: unconditional handle and a plain key with a true required_when."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chsccfgununever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chsc_eu_op": property_spec("Op.", allowed_values={"sum"}),
        "chsc_eu_plain": property_spec("Conditional plain key.", required_when=_always),
        "chsc_eu_handle": credential_handle_spec("Cfg handle."),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class ChsCondCfgPlainCondFG(FeatureChainParserMixin, ChsSource):
    """Config-path group: conditional handle and a plain key with a true required_when."""

    RECOGNITION_ONLY_PATTERN = True
    PREFIX_PATTERN = r".*__chsccfgcondnever$"
    MIN_IN_FEATURES = 0
    PROPERTY_MAPPING = {
        "chsc_ec_op": property_spec("Op.", allowed_values={"sum"}),
        "chsc_ec_plain": property_spec("Conditional plain key.", required_when=_always),
        "chsc_ec_handle": credential_handle_spec("Cfg handle.", required_when=_always),
    }

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None


class TestConditionalHandle:
    """A handle with required_when is required only for the options its predicate selects."""

    @pytest.mark.parametrize("options", [{}, {"chsc_backend": "local"}], ids=["defaulted", "explicit"])
    @pytest.mark.parametrize("group", [ChsCondFG, ChsCondNoneDefaultFG], ids=["no-default", "none-default"])
    def test_a_false_predicate_plans_without_the_handle(
        self, group: type[FeatureGroup], options: dict[str, str]
    ) -> None:
        session = _prepare([Feature("chsc_a", options=options)], None, _plugins(group))

        assert [step.credential_handles for step in _steps(session, group)] == [()]

    @pytest.mark.parametrize(
        "entry, group",
        [*((entry, ChsCondFG) for entry in ENTRY_POINTS), (_prepare, ChsCondNoneDefaultFG)],
        ids=["prepare", "explain", "run-all", "none-default"],
    )
    def test_a_true_predicate_aborts_despite_a_fallback_group(self, entry: Entry, group: type[FeatureGroup]) -> None:
        feature = Feature("chsc_a", options={"chsc_backend": "remote"})

        message = _abort_refusal(entry, [feature], None, group, ChsCondFallbackFG)

        assert _conditional_sentence(group, "chsc_handle") in message

    def test_a_true_predicate_with_a_registered_handle_records_it(self) -> None:
        feature = Feature("chsc_a", options={"chsc_backend": "remote", "chsc_handle": "vault-main"})

        session = _prepare([feature], _dac(**{"vault-main": {"key": SECRET}}), _plugins(ChsCondFG))

        assert [step.credential_handles for step in _steps(session, ChsCondFG)] == [("vault-main",)]

    def test_a_misspelled_conditional_handle_key_names_the_close_match(self) -> None:
        feature = Feature("chsc_a", options={"chsc_backend": "remote", "chsc_handel": "vault-main"})
        dac = _dac(**{"vault-main": {"key": SECRET}})

        message = _abort_refusal(_prepare, [feature], dac, ChsCondFG, ChsCondFallbackFG)

        assert _conditional_sentence(ChsCondFG, "chsc_handle", " (did you mean 'chsc_handel'?)") in message
        assert SECRET not in message

    def test_a_conditional_plain_key_declared_first_does_not_hide_the_handle(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chsc_pair_a")], None, ChsCondPlainFirstFG, ChsCondFallbackFG)

        assert _conditional_sentence(ChsCondPlainFirstFG, "chsc_pair_handle") in message

    def test_a_matching_group_declaring_the_key_optionally_wins_over_the_abort(self) -> None:
        session = _prepare([Feature("chsc_win_a")], None, _plugins(ChsCondBeatenFG, ChsCondOptionalSiblingFG))

        assert _steps(session, ChsCondOptionalSiblingFG)
        assert not _steps(session, ChsCondBeatenFG)

    def test_a_backend_bound_from_the_name_makes_the_handle_required(self) -> None:
        feature = Feature("x__remote_chscrn")

        message = _abort_refusal(_prepare, [feature], None, ChsCondRemoteNameFG, ChsCondFallbackFG)

        assert _conditional_sentence(ChsCondRemoteNameFG, "chsc_rn_handle") in message

    def test_a_backend_bound_from_the_name_can_make_the_handle_optional(self) -> None:
        session = _prepare([Feature("x__local_chscnl")], None, _plugins(ChsCondNotLocalNameFG))

        assert [step.credential_handles for step in _steps(session, ChsCondNotLocalNameFG)] == [()]

    def test_a_predicate_true_through_a_declared_default_aborts(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chsc_def_a")], None, ChsCondDefaultBackendFG)

        assert _conditional_sentence(ChsCondDefaultBackendFG, "chsc_def_handle") in message

    def test_a_config_path_group_missing_its_conditional_handle_keeps_the_fallback(self) -> None:
        feature = Feature("chs_cfg_col", options={"chsc_cfg_op": "sum"})

        session = _prepare([feature], None, _plugins(ChsCondCfgFG, ChsCfgFallbackFG))

        assert _steps(session, ChsCfgFallbackFG)
        assert not _steps(session, ChsCondCfgFG)

    def test_a_config_path_group_missing_its_conditional_handle_records_a_near_miss(self) -> None:
        feature = Feature("chs_cfg_col", options={"chsc_cfg_op": "sum"})

        with pytest.raises(FeatureResolutionError) as exc:
            _prepare([feature], None, _plugins(ChsCondCfgFG))

        assert "chsc_cfg_handle" in str(exc.value)
        assert exc.value.result.eliminations[ChsCondCfgFG].code == CoreDeclineCode.REQUIRED_OPTION_ABSENT

    @pytest.mark.parametrize("with_fallback", [True, False])
    def test_a_config_path_group_aborts_on_a_misspelled_conditional_handle_key(self, with_fallback: bool) -> None:
        feature = Feature("chs_cfg_col", options={"chsc_cfg_op": "sum", "chsc_cfg_handel": "vault-main"})
        groups: tuple[type[FeatureGroup], ...] = (ChsCondCfgFG, ChsCfgFallbackFG) if with_fallback else (ChsCondCfgFG,)

        message = _abort_refusal(_prepare, [feature], _dac(**{"vault-main": {"key": SECRET}}), *groups)

        hint = " (did you mean 'chsc_cfg_handel'?)"
        assert _conditional_sentence(ChsCondCfgFG, "chsc_cfg_handle", hint) in message
        assert SECRET not in message

    def test_a_config_path_sibling_declaring_the_close_key_wins_over_the_abort(self) -> None:
        feature = Feature("chs_cfg_col", options={"chsc_cfg_op": "sum", "chsc_cfg_handler": "x"})

        session = _prepare([feature], None, _plugins(ChsCondCfgFG, ChsCondCfgPlainSiblingFG))

        assert _steps(session, ChsCondCfgPlainSiblingFG)
        assert not _steps(session, ChsCondCfgFG)

    def test_a_predicate_raising_on_the_declared_options_keeps_the_fallback(self) -> None:
        session = _prepare([Feature("chsc_raise_a")], None, _plugins(ChsCondRaisingFG, ChsCondFallbackFG))

        assert _steps(session, ChsCondFallbackFG)
        assert not _steps(session, ChsCondRaisingFG)

    def test_a_predicate_raising_only_once_defaults_are_filled_is_refused(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chsc_late_a")], None, ChsCondLateRaisingFG)

        assert _conditional_sentence(ChsCondLateRaisingFG, "chsc_late_handle") in message

    def test_an_overridden_matcher_still_aborts_on_a_missing_conditional_handle(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chsc_ovr_a")], None, ChsCondOverrideFG, ChsCondFallbackFG)

        assert _conditional_sentence(ChsCondOverrideFG, "chsc_ovr_handle") in message

    @pytest.mark.parametrize(
        "case, name, key",
        [
            ("unconditional", "x__chspartu~a", "chsc_pu_handle"),
            ("conditional", "x__chspartc~a", "chsc_pc_handle"),
            ("base-name-binding", "x__remote_chspartb~a", "chsc_pb_handle"),
        ],
        ids=["unconditional", "conditional", "base-name-binding"],
    )
    def test_an_output_part_request_aborts_on_a_missing_handle(self, case: str, name: str, key: str) -> None:
        group = _part_group(case)

        message = _abort_refusal(_prepare, [Feature(name)], None, group, ChsPartFallbackFG)

        assert group.__name__ in message
        assert f"requires credential handle option '{key}'" in message

    def test_a_claimed_unowned_name_keeps_the_fallback_on_a_missing_conditional_handle(self) -> None:
        group = _claiming_group({"chsc_cl_handle": credential_handle_spec("Handle.", required_when=_always)})

        session = _prepare([Feature("chsc_claim_a")], None, _plugins(group, ChsClaimFallbackFG))

        assert _steps(session, ChsClaimFallbackFG)
        assert not _steps(session, group)

    def test_a_claimed_unowned_name_aborts_on_a_misspelled_conditional_handle_key(self) -> None:
        group = _claiming_group({"chsc_cl_handle": credential_handle_spec("Handle.", required_when=_always)})
        feature = Feature("chsc_claim_a", options={"chsc_cl_handel": "vault-main"})

        message = _abort_refusal(
            _prepare, [feature], _dac(**{"vault-main": {"key": SECRET}}), group, ChsClaimFallbackFG
        )

        hint = " (did you mean 'chsc_cl_handel'?)"
        assert _conditional_sentence(group, "chsc_cl_handle", hint) in message

    def test_a_claimed_unowned_name_aborts_on_an_unconditional_handle_beside_a_conditional_plain_key(self) -> None:
        group = _claiming_group(
            {
                "chsc_cl_plain": property_spec("Conditional plain key.", required_when=_always),
                "chsc_cl_handle": credential_handle_spec("Handle."),
            }
        )

        message = _abort_refusal(_prepare, [Feature("chsc_claim_a")], None, group, ChsClaimFallbackFG)

        assert f"{group.__name__} requires credential handle option 'chsc_cl_handle', which is not set." in message

    @pytest.mark.parametrize(
        "group, prefix, condition",
        [(ChsCondCfgPlainUncondFG, "chsc_eu", ""), (ChsCondCfgPlainCondFG, "chsc_ec", " for these options")],
        ids=["unconditional", "conditional"],
    )
    def test_a_config_path_misspelled_handle_key_aborts_beside_a_missing_conditional_plain_key(
        self, group: type[FeatureGroup], prefix: str, condition: str
    ) -> None:
        typo = f"{prefix}_handel"
        feature = Feature("chs_cfg_col", options={f"{prefix}_op": "sum", typo: "vault-main"})
        dac = _dac(**{"vault-main": {"key": SECRET}})

        message = _abort_refusal(_prepare, [feature], dac, group, ChsCfgFallbackFG)

        sentence = f"{group.__name__} requires credential handle option '{prefix}_handle'{condition}, which is not set"
        assert f"{sentence} (did you mean '{typo}'?)." in message
        assert SECRET not in message

    @staticmethod
    def _config_default_group() -> type[FeatureGroup]:
        class ChsCfgDefaultBackendFG(FeatureChainParserMixin, ChsSource):
            MIN_IN_FEATURES = 0
            PROPERTY_MAPPING = {
                "chsc_g_backend": property_spec("Backend.", default="remote"),
                "chsc_g_handle": credential_handle_spec(
                    "Cfg handle.", required_when=_option_is("chsc_g_backend", "remote")
                ),
            }

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return None

        return ChsCfgDefaultBackendFG

    def test_a_config_path_predicate_true_through_a_declared_default_aborts(self) -> None:
        group = self._config_default_group()

        message = _abort_refusal(_prepare, [Feature("chs_cfg_col")], None, group, ChsCfgFallbackFG)

        assert _conditional_sentence(group, "chsc_g_handle") in message


class ChsCredDefaultFG(ChsSource):
    PROPERTY_MAPPING = {"chs_default_auth": property_spec("Credential default.", default=Credential(token=SECRET))}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_creddef_a"}


@dataclasses.dataclass(frozen=True)
class _ChsHolder:
    auth: Any


@dataclasses.dataclass
class _ChsClassHolder:
    auth: Any = Credential(token=SECRET)


_CRED_OPTION_KEY = "chs_api_auth"
_VALUE_SHAPES = [
    pytest.param(lambda: ResolvedCredential("vault-main", {"token": SECRET}), False, id="resolved"),
    pytest.param(lambda: [ResolvedCredential("vault-main", {"token": SECRET})], True, id="resolved-list"),
    pytest.param(lambda: deque([Credential(token=SECRET)]), True, id="deque"),
    pytest.param(lambda: _ChsHolder(auth=Credential(token=SECRET)), True, id="dataclass"),
    pytest.param(lambda: DBTable(credentials=Credential(token=SECRET), table="t"), True, id="db-table"),
    pytest.param(lambda: {"inner": Credential(token=SECRET)}.values(), True, id="dict-values"),
    pytest.param(lambda: UserList([Credential(token=SECRET)]), True, id="user-list"),
    pytest.param(lambda: Credential(token=SECRET), False, id="direct"),
    pytest.param(lambda: RegisteredCredential({"token": SECRET}), False, id="registered"),
    pytest.param(lambda: [Credential(token=SECRET)], True, id="list"),
    pytest.param(lambda: (RegisteredCredential({"token": SECRET}),), True, id="tuple"),
    pytest.param(lambda: {"inner": RegisteredCredential({"token": SECRET})}, True, id="dict-value"),
    pytest.param(lambda: {Credential(token=SECRET): 1}, True, id="dict-key"),
    pytest.param(lambda: {Credential(token=SECRET)}, True, id="set"),
    pytest.param(lambda: frozenset({Credential(token=SECRET)}), True, id="frozenset"),
    pytest.param(lambda: [{"x": 1}.items(), {"y": Credential(token=SECRET)}.items()], True, id="items-views-in-a-list"),
    pytest.param(
        lambda: {"first": {"x": 1}.items(), "second": {"y": [Credential(token=SECRET)]}.items()},
        True,
        id="items-views-in-a-dict",
    ),
]


def _assert_credential_refusal(message: str, key: str) -> None:
    assert key in message
    assert "credential_handle_spec" in message
    assert "DataAccessCollection" in message
    assert SECRET not in message


class TestCredentialValuesInOptionsAreRefused:
    @pytest.mark.parametrize(("make_value", "nested"), _VALUE_SHAPES)
    @pytest.mark.parametrize("placement", ["group", "context"])
    def test_a_credential_shape_is_refused_naming_the_key(
        self, make_value: Callable[[], Any], nested: bool, placement: str
    ) -> None:
        value = {_CRED_OPTION_KEY: make_value()}
        options = Options(group=value) if placement == "group" else Options(group={}, context=value)

        message = _abort_refusal(_prepare, [Feature("chs_vault_a", options=options)], None, ChsFallbackFG)

        _assert_credential_refusal(message, _CRED_OPTION_KEY)
        assert ("nested in its value" in message) == nested

    @pytest.mark.parametrize("entry", ENTRY_POINTS)
    def test_a_credential_is_refused_at_every_entry_point(self, entry: Entry) -> None:
        feature = Feature("chs_vault_a", options={_CRED_OPTION_KEY: Credential(token=SECRET)})

        _assert_credential_refusal(_abort_refusal(entry, [feature], None, ChsFallbackFG), _CRED_OPTION_KEY)

    def test_a_cyclic_list_holding_a_credential_is_refused(self) -> None:
        cyclic: list[Any] = []
        cyclic.append(cyclic)
        cyclic.append(Credential(token=SECRET))

        with pytest.raises(ValueError) as exc:
            refuse_credential_option_values(Options({_CRED_OPTION_KEY: cyclic}))

        assert is_credential_abort(exc.value)
        _assert_credential_refusal(str(exc.value), _CRED_OPTION_KEY)

    def test_a_cyclic_list_without_a_credential_returns(self) -> None:
        cyclic: list[Any] = []
        cyclic.append(cyclic)

        refuse_credential_option_values(Options({_CRED_OPTION_KEY: cyclic}))

    def test_a_read_credential_value_in_options_is_refused(self) -> None:
        with credentials_scope({"vault-main": {"token": SECRET}}):
            read_value = read_credential("vault-main")
        feature = Feature("chs_vault_a", options={_CRED_OPTION_KEY: read_value})

        message = _abort(_prepare, [feature], None, ChsFallbackFG)

        _assert_credential_refusal(message, _CRED_OPTION_KEY)
        assert "ResolvedCredential" in message

    def test_str_options_shows_the_redacting_repr_of_a_read_credential(self) -> None:
        with credentials_scope({"vault-main": {"token": SECRET}}):
            read_value = read_credential("vault-main")

        text = str(Options({"chs_holder": read_value}))

        assert SECRET not in text
        assert "ResolvedCredential(handle='vault-main'" in text

    def test_a_read_credential_registered_in_a_nested_run_is_read_by_handle(self) -> None:
        class ChsNestedReadFG(ChsSource):
            PROPERTY_MAPPING = {"chs_nested_handle": credential_handle_spec("Nested vault handle.")}

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"chs_nested_read"}

            @classmethod
            def calculate_feature(cls, data: Any, features: Any) -> Any:
                return pd.DataFrame({"chs_nested_read": [read_credential("nested-vault")["token"]]})

        with credentials_scope({"vault-main": {"token": SECRET}}):
            read_value = read_credential("vault-main")
        dac = DataAccessCollection(credentials={"nested-vault": read_value})
        feature = Feature("chs_nested_read", options={"chs_nested_handle": "nested-vault"})

        result = _run_all([feature], dac, _plugins(ChsNestedReadFG))

        assert result[0]["chs_nested_read"].iloc[0] == SECRET

    def test_a_generator_option_is_not_consumed(self) -> None:
        generator = (item for item in (1, 2))

        refuse_credential_option_values(Options({_CRED_OPTION_KEY: generator}))

        assert list(generator) == [1, 2]

    def test_a_dataclass_class_in_an_option_is_not_walked(self) -> None:
        refuse_credential_option_values(Options({_CRED_OPTION_KEY: _ChsClassHolder}))

    def test_a_source_pointer_key_accepts_a_credential(self) -> None:
        refuse_credential_option_values(Options({"SqliteFG": Credential(sqlite="/x.db")}))

    @pytest.mark.parametrize(
        "make_value",
        [
            pytest.param(lambda: Credential(token=SECRET), id="credential"),
            pytest.param(lambda: RegisteredCredential({"token": SECRET}), id="registered"),
            pytest.param(lambda: [Credential(token=SECRET)], id="list"),
        ],
    )
    def test_a_pointer_key_on_a_non_source_root_is_refused_naming_key_type_and_group(
        self, make_value: Callable[[], Any]
    ) -> None:
        value = make_value()
        feature = Feature("chs_vault_a", options={"SqliteFG": value})

        message = _abort(_prepare, [feature], None, ChsFallbackFG, SqliteFG)

        assert "SqliteFG" in message
        assert "ChsFallbackFG" in message
        assert type(value).__name__ in message
        assert SECRET not in message

    @pytest.mark.parametrize(
        ("make_value", "key_path"),
        [
            pytest.param(lambda: {"password": SECRET}, "password", id="top-level"),
            pytest.param(lambda: {"conn": {"api_key": SECRET}}, "api_key", id="nested"),
            pytest.param(lambda: [{"host": "h"}, {"token": SECRET}], "token", id="list-of-mappings"),
        ],
    )
    def test_a_secret_key_in_a_plain_mapping_under_a_pointer_key_is_refused_naming_key_path(
        self, make_value: Callable[[], Any], key_path: str
    ) -> None:
        feature = Feature("chs_vault_a", options={"SqliteFG": make_value()})

        message = _abort(_prepare, [feature], None, ChsFallbackFG, SqliteFG)

        assert "SqliteFG" in message
        assert key_path in message
        assert SECRET not in message

    @pytest.mark.parametrize(
        ("make_value", "key"),
        [
            pytest.param(lambda: {"api_key": {SECRET: "v"}}, "api_key", id="secret-as-key-under-shaped"),
            pytest.param(lambda: {"token": {"max_token": SECRET}}, "token", id="shaped-ancestor-of-count-name"),
        ],
    )
    def test_a_secret_shaped_key_holding_a_secret_as_key_or_under_a_count_name_is_refused(
        self, make_value: Callable[[], Any], key: str
    ) -> None:
        feature = Feature("chs_vault_a", options={"SqliteFG": make_value()})

        message = _abort(_prepare, [feature], None, ChsFallbackFG, SqliteFG)

        assert key in message
        assert SECRET not in message

    def test_a_secret_key_holding_a_list_names_the_key_once_without_indexes(self) -> None:
        feature = Feature("chs_vault_a", options={"SqliteFG": {"token": ["a", "b"]}})

        message = _abort(_prepare, [feature], None, ChsFallbackFG, SqliteFG)

        assert len(re.findall(r"\btoken\b", message)) == 1
        assert "[0]" not in message
        assert "[1]" not in message

    @pytest.mark.parametrize(
        "make_value",
        [
            pytest.param(lambda: {"col_a": [1, 2], "col_b": [3]}, id="routing-hint"),
            pytest.param(lambda: {"max_token": "x"}, id="count-name"),
            pytest.param(lambda: {"max_token": ["x"]}, id="count-name-list"),
        ],
    )
    def test_a_routing_hint_or_count_name_mapping_under_a_pointer_key_is_accepted(
        self, make_value: Callable[[], Any]
    ) -> None:
        feature = Feature("chs_vault_a", options={"SqliteFG": make_value()})

        session = _prepare([feature], None, _plugins(ChsFallbackFG, SqliteFG))

        assert _steps(session, ChsFallbackFG)

    @staticmethod
    def _pointer_consumer() -> type[FeatureGroup]:
        class ChsPointerConsumerFG(FeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"chs_ptr_consumer"}

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PyArrowTable}

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature("bound_col")}

            @classmethod
            def calculate_feature(cls, data: Any, features: Any) -> Any:
                return data

        return ChsPointerConsumerFG

    def test_a_consumer_over_a_sqlite_bound_column_keeps_the_pointer(self, tmp_path: Path) -> None:
        dac, options, _ = bound_case(tmp_path, "pointer")
        consumer = self._pointer_consumer()

        session = mloda.prepare(
            [Feature("chs_ptr_consumer", options=options)],
            compute_frameworks=[PyArrowTable],
            data_access_collection=dac,
            plugin_collector=_plugins(consumer, SqliteFG),
        )

        (step,) = _steps(session, SqliteFG)
        assert step.features.credential_handles == ("<pointer>",)

    def test_a_consumer_holding_the_pointer_plans_beside_a_non_source_root_sibling(self, tmp_path: Path) -> None:
        dac, options, _ = bound_case(tmp_path, "pointer")
        consumer = self._pointer_consumer()

        class ChsPointerSiblingFG(DataCreatorFeatureGroup):
            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"chs_ptr_sibling"}

            @classmethod
            def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
                return {PyArrowTable}

            @classmethod
            def calculate_feature(cls, data: Any, features: Any) -> Any:
                return data

        session = mloda.prepare(
            [Feature("chs_ptr_consumer", options=options), Feature("chs_ptr_sibling")],
            compute_frameworks=[PyArrowTable],
            data_access_collection=dac,
            plugin_collector=_plugins(consumer, SqliteFG, ChsPointerSiblingFG),
        )

        assert _steps(session, SqliteFG)
        assert _steps(session, ChsPointerSiblingFG)

    def test_a_winning_subclass_of_a_source_owning_the_pointer_key_is_not_refused(self, tmp_path: Path) -> None:
        dac, options, _ = bound_case(tmp_path, "pointer")

        class ChsSqliteSubFG(SqliteFG):
            pass

        session = mloda.prepare(
            [Feature("bound_col", options=options)],
            compute_frameworks=[PyArrowTable],
            data_access_collection=dac,
            plugin_collector=_plugins(ChsSqliteSubFG),
        )

        assert _steps(session, ChsSqliteSubFG)

    def test_a_case_typo_pointer_key_gets_the_pointer_hint(self) -> None:
        feature = Feature("chs_vault_a", options={"sqlitefg": Credential(sqlite="/x.db")})

        message = _refusal(_prepare, [feature], None, ChsFallbackFG, SqliteFG)

        assert "did you mean" in message
        assert "DataAccessCollection" not in message

    def test_a_credential_property_default_is_refused(self) -> None:
        message = _abort_refusal(_prepare, [Feature("chs_creddef_a")], None, ChsCredDefaultFG)

        _assert_credential_refusal(message, "chs_default_auth")


class TestGlobalFilterFeatures:
    """A feature added only through a global filter is validated like any requested feature."""

    @staticmethod
    def _prepare_with_filter(filter_feature: Feature) -> Any:
        global_filter = GlobalFilter()
        global_filter.add_filter(filter_feature, FilterType.EQUAL, {"value": 1})
        return mloda.prepare(
            [_vault("vault-main")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=_dac(**{"vault-main": {"key": SECRET}}),
            plugin_collector=_plugins(ChsVaultFG),
            global_filter=global_filter,
        )

    def test_an_unknown_handle_is_refused_withholding_the_value(self) -> None:
        with pytest.raises(ValueError) as exc:
            self._prepare_with_filter(_vault("vault-typo", "chs_vault_b"))

        assert "vault-typo" not in str(exc.value)
        assert HANDLE_KEY in str(exc.value)
        assert SECRET not in str(exc.value)

    def test_a_non_str_handle_value_is_refused_without_printing_it(self) -> None:
        feature = Feature("chs_vault_b", options={HANDLE_KEY: {"password": OTHER_SECRET}})

        with pytest.raises(ValueError) as exc:
            self._prepare_with_filter(feature)

        assert OTHER_SECRET not in str(exc.value)

    def test_a_credential_value_is_refused_naming_the_key(self) -> None:
        feature = Feature("chs_vault_b", options={_CRED_OPTION_KEY: Credential(token=SECRET)})

        with pytest.raises(ValueError) as exc:
            self._prepare_with_filter(feature)

        _assert_credential_refusal(str(exc.value), _CRED_OPTION_KEY)

    def test_a_handle_in_context_is_refused_naming_the_key(self) -> None:
        feature = Feature("chs_vault_b", options=Options(group={}, context={HANDLE_KEY: "vault-main"}))

        with pytest.raises(ValueError) as exc:
            self._prepare_with_filter(feature)

        assert HANDLE_KEY in str(exc.value)
        assert "group" in str(exc.value)

    def test_a_filter_feature_missing_its_conditional_handle_is_dropped_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        global_filter = GlobalFilter()
        global_filter.add_filter(Feature("y__remote_chscrn"), FilterType.EQUAL, {"value": 1})

        mloda.prepare(
            [Feature("x__local_chscrn")],
            compute_frameworks=[PandasDataFrame],
            plugin_collector=_plugins(ChsCondRemoteNameFG),
            global_filter=global_filter,
        )

        assert "Filter feature 'y__remote_chscrn' matched no feature group." in caplog.text
        assert "'chsc_rn_handle' is absent" in caplog.text
        assert "required_option_absent" in caplog.text


class TestPlanRecords:
    def test_two_handles_split_two_steps_each_recording_its_handle(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}})

        session = _prepare(
            [_vault("vault-b", "chs_vault_a"), _vault("vault-a", "chs_vault_b")], dac, _plugins(ChsVaultFG)
        )

        steps = _steps(session, ChsVaultFG)
        assert sorted(s.credential_handles for s in steps) == [("vault-a",), ("vault-b",)]

    def test_recorded_handles_are_sorted_by_handle_name(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}})
        feature = Feature("chs_two_a", options={"chs_two_a_handle": "vault-b", "chs_two_z_handle": "vault-a"})

        session = _prepare([feature], dac, _plugins(ChsTwoHandleFG))

        assert [s.credential_handles for s in _steps(session, ChsTwoHandleFG)] == [("vault-a", "vault-b")]

    def test_a_str_default_is_recorded_and_shown_and_none_declares_nothing(self) -> None:
        dac = _dac(**{"vault-default": {"key": SECRET}})

        session = _prepare([Feature("chs_default_a")], dac, _plugins(ChsDefaultFG))
        plan = _explain([Feature("chs_default_a")], dac, _plugins(ChsDefaultFG))

        assert [s.credential_handles for s in _steps(session, ChsDefaultFG)] == [("vault-default",)]
        snapshot = next(s for s in plan if s.feature_group is ChsDefaultFG)
        assert snapshot.feature_set_options is not None
        assert snapshot.feature_set_options.group["chs_default_handle"] == "vault-default"

    def test_a_group_without_a_declaration_records_no_handles(self) -> None:
        session = _prepare([Feature("chs_vault_a")], None, _plugins(ChsFallbackFG))

        assert [s.credential_handles for s in _steps(session, ChsFallbackFG)] == [()]


class TestDisplay:
    def _session(self, handle: str = "vault-main") -> Any:
        return _prepare([_vault(handle)], _dac(**{handle: {"key": SECRET}}), _plugins(ChsVaultFG))

    def test_str_options_shows_the_handle_under_a_credential_shaped_key(self) -> None:
        session = self._session()

        options = next(iter(session.engine.feature_group_collection[ChsVaultFG])).options

        assert "vault-main" in str(options)
        assert SECRET not in str(options)

    @pytest.mark.parametrize("scope", ["group", "context"])
    def test_str_masks_a_declared_handle_key_before_intake(self, scope: str) -> None:
        entry = {"chs_plain_handle_ref": SECRET}
        options = Options(group=entry) if scope == "group" else Options(context=entry)

        assert SECRET not in str(options)

    def test_handle_keys_are_walked_once_per_registry_change(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with gc_paused():
            gc.collect()
            # Warm-up: a lazy import behind either call may load groups, which would add a walk below.
            handle_option_keys()
            str(Options(group={"chs_warm_key": SECRET}))
            walks = count_key_walks(monkeypatch, "_walk_declared_handle_option_keys")
            before = handle_option_keys()

            class _CachedKeyFG(FeatureGroup):
                PROPERTY_MAPPING = {"chs_cached_walk_handle": credential_handle_spec("Cached walk handle.")}

            def read() -> tuple[frozenset[str], str]:
                return handle_option_keys(), str(Options(group={"chs_cached_walk_handle": SECRET}))

            for _ in range(3):
                after, text = read()
            first_batch = len(walks)
            for _ in range(3):
                read()

        assert "chs_cached_walk_handle" not in before
        assert "chs_cached_walk_handle" in after
        assert SECRET not in text
        assert first_batch == 1
        assert len(walks) == 1

    def test_the_snapshot_shows_the_handle_and_no_credential_value(self) -> None:
        plan = mloda.explain(
            [_vault("vault-main")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=_dac(**{"vault-main": {"key": SECRET}}),
            plugin_collector=_plugins(ChsVaultFG),
        )

        step = next(s for s in plan if s.feature_group is ChsVaultFG)
        assert step.feature_set_options is not None
        assert step.feature_set_options.group[HANDLE_KEY] == "vault-main"
        for text in (str(step.feature_set_options), repr(step), str(plan)):
            assert SECRET not in text
        assert "vault-main" in str(step.feature_set_options)

    def test_the_snapshot_mark_does_not_change_the_content_hash(self) -> None:
        plan = mloda.explain(
            [_vault("vault-main")],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=_dac(**{"vault-main": {"key": SECRET}}),
            plugin_collector=_plugins(ChsVaultFG),
        )
        unmarked = []
        for step in plan:
            options = step.feature_set_options
            if options is not None:
                step = dataclasses.replace(step, feature_set_options=Options(group=dict(options.group)))
            unmarked.append(step)

        assert plan_content_hash(plan) == plan_content_hash(unmarked)

    def test_the_content_hash_and_the_lock_text_change_with_the_handle_name(self) -> None:
        def explain(handle: str) -> Any:
            return mloda.explain(
                [_vault(handle)],
                compute_frameworks=[PandasDataFrame],
                data_access_collection=_dac(**{handle: {"key": SECRET}}),
                plugin_collector=_plugins(ChsVaultFG),
            )

        plan_a, plan_b = explain("vault-a"), explain("vault-b")

        assert plan_content_hash(plan_a) != plan_content_hash(plan_b)
        assert _lock_text(plan_a) != _lock_text(plan_b)
        assert "vault-a" in _lock_text(plan_a)
        assert _lock_text(plan_a).replace("vault-a", "vault-b") == _lock_text(plan_b)
        assert SECRET not in _lock_text(plan_a)

    def test_a_raw_secret_under_the_same_key_in_another_group_stays_masked(self) -> None:
        def explain(secret: str) -> Any:
            return mloda.explain(
                [Feature("chs_raw_a", options={HANDLE_KEY: secret})],
                compute_frameworks=[PandasDataFrame],
                plugin_collector=_plugins(ChsRawSecretFG),
            )

        plan_a, plan_b = explain(SECRET), explain(OTHER_SECRET)

        step = next(s for s in plan_a if s.feature_group is ChsRawSecretFG)
        assert step.feature_set_options is not None
        assert step.feature_set_options.group[HANDLE_KEY] == "***"
        assert plan_content_hash(plan_a) == plan_content_hash(plan_b)
        assert SECRET not in str(step.feature_set_options)

    def test_a_raw_secret_in_another_group_is_masked_in_str_options_after_intake(self) -> None:
        session = _prepare([Feature("chs_raw_a", options={HANDLE_KEY: SECRET})], None, _plugins(ChsRawSecretFG))

        options = next(iter(session.engine.feature_group_collection[ChsRawSecretFG])).options

        assert SECRET not in str(options)

    def test_a_mark_copied_from_another_group_does_not_survive_intake(self) -> None:
        options = Options(group={HANDLE_KEY: SECRET})
        options.registered_handle_options = frozenset({(HANDLE_KEY, SECRET)})

        session = _prepare([Feature("chs_raw_a", options=options)], None, _plugins(ChsRawSecretFG))

        stored = next(iter(session.engine.feature_group_collection[ChsRawSecretFG])).options
        assert SECRET not in str(stored)
        assert stored.registered_handle_options == frozenset()

    @pytest.mark.parametrize("scope", ["group", "context"])
    def test_str_of_resolved_options_shows_a_registered_data_access_handle_only(
        self, tmp_path: Path, scope: str
    ) -> None:
        shared = Credential(sqlite=str(write_bound_sqlite(tmp_path)))
        registered = (
            Options(group={"data_access_handle": "auditor"})
            if scope == "group"
            else Options(context={"data_access_handle": "auditor"})
        )
        session = mloda.prepare(
            [Feature("bound_col", options=registered)],
            compute_frameworks=[PyArrowTable],
            data_access_collection=DataAccessCollection(credentials={"reader": shared, "auditor": shared}),
            plugin_collector=_plugins(SqliteFG),
        )
        assert session.engine is not None
        shown = next(iter(session.engine.feature_group_collection[SqliteFG])).options
        assert "auditor" in str(shown)

        raw = (
            Options(group={"data_access_handle": "zq_pasted_secret_9x"})
            if scope == "group"
            else Options(context={"data_access_handle": "zq_pasted_secret_9x"})
        )
        stored = _prepare([Feature("chs_raw_a", options=raw)], None, _plugins(ChsRawSecretFG))
        assert stored.engine is not None
        stored_options = next(iter(stored.engine.feature_group_collection[ChsRawSecretFG])).options
        assert "zq_pasted_secret_9x" not in str(stored_options)


class ChsConsumerFG(FeatureGroup):
    PROPERTY_MAPPING = {HANDLE_KEY: credential_handle_spec("Consumer handle.")}
    INPUT_NAME = "chs_src_a"
    FORWARD: frozenset[str] | None = None

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_a"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PandasDataFrame}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(self.INPUT_NAME, forward_group=self.FORWARD)}

    @classmethod
    def calculate_feature(cls, data: Any, features: Any) -> Any:
        return data


class ChsConsumerTwoFG(ChsConsumerFG):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_b"}


class ChsConsumerOptUpFG(ChsConsumerFG):
    INPUT_NAME = "chs_up_opt"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_opt"}


class ChsConsumerAllowFG(ChsConsumerFG):
    INPUT_NAME = "chs_up_opt"
    FORWARD = frozenset({HANDLE_KEY})

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_allow"}


class ChsConsumerReqUpFG(ChsConsumerFG):
    INPUT_NAME = "chs_up_req"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_req"}


class ChsConsumerStrDefaultFG(ChsConsumerFG):
    PROPERTY_MAPPING = {HANDLE_KEY: credential_handle_spec("Defaulted consumer handle.", default="vault-default")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_strdef"}


class ChsPlainSourceFG(ChsSource):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_src_a"}


class ChsOptionalUpstreamFG(ChsSource):
    PROPERTY_MAPPING = {HANDLE_KEY: credential_handle_spec("Optional upstream handle.", default=None)}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_up_opt"}


class ChsRequiredUpstreamFG(ChsSource):
    PROPERTY_MAPPING = {HANDLE_KEY: credential_handle_spec("Required upstream handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_up_req"}


class ChsNonDeclConsumerFG(ChsConsumerFG):
    PROPERTY_MAPPING = {"chs_nd_plain": property_spec("Plain option.", default=None)}
    INPUT_NAME = "chs_up_opt"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_nodecl"}


class ChsNonDeclFwdConsumerFG(ChsNonDeclConsumerFG):
    INPUT_NAME = "chs_fwd_in"

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_consumer_fwd"}


class ChsFwdRequiredOtherFG(ChsSource):
    PROPERTY_MAPPING = {"chs_fwd_other_handle": credential_handle_spec("Unrelated required handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_fwd_in"}


class ChsFwdDeclaringFG(ChsSource):
    PROPERTY_MAPPING = {HANDLE_KEY: credential_handle_spec("Forwarded handle.")}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"chs_fwd_in"}


def _consumer(name: str, handle: str | None = "vault-a") -> Feature:
    return Feature(name, options={} if handle is None else {HANDLE_KEY: handle})


def _reader_group_keys(session: Any, group: type[FeatureGroup]) -> set[str]:
    return {key for feature in session.engine.feature_group_collection[group] for key in feature.options.group}


class TestHandleStaysOnTheConsumer:
    """A declared handle stays on the declaring feature; a non-declaring consumer forwards it like any option."""

    def test_the_reader_step_carries_no_handle_and_the_consumer_records_it(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})
        plugins = _plugins(ChsConsumerFG, ChsPlainSourceFG)

        session = _prepare([_consumer("chs_consumer_a")], dac, plugins)
        plan = _explain([_consumer("chs_consumer_a")], dac, plugins)

        assert [s.credential_handles for s in _steps(session, ChsConsumerFG)] == [("vault-a",)]
        assert [s.credential_handles for s in _steps(session, ChsPlainSourceFG)] == [()]
        assert HANDLE_KEY not in _reader_group_keys(session, ChsPlainSourceFG)
        reader = next(s for s in plan if s.feature_group is ChsPlainSourceFG)
        assert reader.feature_set_options is not None
        assert HANDLE_KEY not in reader.feature_set_options.group
        assert "vault-a" not in repr(reader)

    def test_two_consumers_with_different_handles_share_one_reader_step(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}, "vault-b": {"key": OTHER_SECRET}})

        session = _prepare(
            [_consumer("chs_consumer_a", "vault-a"), _consumer("chs_consumer_b", "vault-b")],
            dac,
            _plugins(ChsConsumerFG, ChsConsumerTwoFG, ChsPlainSourceFG),
        )

        assert len(_steps(session, ChsPlainSourceFG)) == 1
        assert sorted(s.credential_handles for g in (ChsConsumerFG, ChsConsumerTwoFG) for s in _steps(session, g)) == [
            ("vault-a",),
            ("vault-b",),
        ]

    def test_an_optional_upstream_declaring_the_same_key_records_nothing(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})

        session = _prepare([_consumer("chs_consumer_opt")], dac, _plugins(ChsConsumerOptUpFG, ChsOptionalUpstreamFG))

        assert [s.credential_handles for s in _steps(session, ChsOptionalUpstreamFG)] == [()]

    def test_a_missing_handle_key_on_an_upstream_input_aborts_despite_a_fallback_group(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})
        plugins = _plugins(ChsConsumerReqUpFG, ChsRequiredUpstreamFG, ChsFallbackFG)

        with pytest.raises(ValueError, match=HANDLE_KEY):
            _prepare([_consumer("chs_consumer_req")], dac, plugins)

    def test_a_required_upstream_own_handle_is_not_received_from_the_consumer_and_aborts_naming_it(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})

        with pytest.raises(
            ValueError,
            match=r"ChsRequiredUpstreamFG requires credential handle option 'chs_vault_token'",
        ):
            _prepare([_consumer("chs_consumer_req")], dac, _plugins(ChsConsumerReqUpFG, ChsRequiredUpstreamFG))

    def test_a_non_declaring_consumer_forwards_the_handle_to_a_declaring_input(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})

        session = _prepare(
            [_consumer("chs_consumer_nodecl")], dac, _plugins(ChsNonDeclConsumerFG, ChsOptionalUpstreamFG)
        )

        assert [s.credential_handles for s in _steps(session, ChsNonDeclConsumerFG)] == [()]
        assert [s.credential_handles for s in _steps(session, ChsOptionalUpstreamFG)] == [("vault-a",)]

    def test_a_forwarded_handle_beats_an_unrelated_required_handle_group_without_aborting(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})

        session = _prepare(
            [_consumer("chs_consumer_fwd")],
            dac,
            _plugins(ChsNonDeclFwdConsumerFG, ChsFwdRequiredOtherFG, ChsFwdDeclaringFG),
        )

        assert _steps(session, ChsFwdDeclaringFG)
        assert not _steps(session, ChsFwdRequiredOtherFG)

    def test_an_explicit_allowlist_on_the_input_feature_forwards_it(self) -> None:
        dac = _dac(**{"vault-a": {"key": SECRET}})

        session = _prepare([_consumer("chs_consumer_allow")], dac, _plugins(ChsConsumerAllowFG, ChsOptionalUpstreamFG))

        assert [s.credential_handles for s in _steps(session, ChsOptionalUpstreamFG)] == [("vault-a",)]

    def test_a_plain_option_with_forward_to_inputs_false_is_not_forwarded(self) -> None:
        class ChsConsumerPlainFG(ChsConsumerFG):
            PROPERTY_MAPPING = {
                "chs_local_opt": property_spec("Local option.", default=None, context=False, forward_to_inputs=False)
            }

            @classmethod
            def feature_names_supported(cls) -> set[str]:
                return {"chs_consumer_plain"}

        feature = Feature("chs_consumer_plain", options={"chs_local_opt": "local"})

        session = _prepare([feature], None, _plugins(ChsConsumerPlainFG, ChsPlainSourceFG))

        assert "chs_local_opt" not in _reader_group_keys(session, ChsPlainSourceFG)

    def test_a_str_default_on_the_consumer_handle_is_not_forwarded(self) -> None:
        dac = _dac(**{"vault-default": {"key": SECRET}})

        session = _prepare(
            [_consumer("chs_consumer_strdef", None)], dac, _plugins(ChsConsumerStrDefaultFG, ChsPlainSourceFG)
        )

        assert [s.credential_handles for s in _steps(session, ChsConsumerStrDefaultFG)] == [("vault-default",)]
        assert HANDLE_KEY not in _reader_group_keys(session, ChsPlainSourceFG)


_CAPTURE = f"(?P<{HANDLE_KEY}>\\w+)"
_PATTERN_FORMS = [
    pytest.param(lambda: f".*__{_CAPTURE}_chsb$", id="str"),
    pytest.param(lambda: re.compile(f".*__{_CAPTURE}_chsb$"), id="compiled"),
    pytest.param(lambda: [r"^chsb_(\d+)$", f".*__{_CAPTURE}_chsb$"], id="list"),
]
_HANDLE_MAPPING: dict[str, PropertySpec] = {HANDLE_KEY: credential_handle_spec("Handle.", default=None)}


class TestHandleIsNeverBoundFromTheName:
    """A named capture over a handle key is refused at class definition."""

    @pytest.mark.parametrize("make_pattern", _PATTERN_FORMS)
    @pytest.mark.parametrize(
        "wrap",
        [pytest.param(dict, id="dict"), pytest.param(types.MappingProxyType, id="mapping_proxy")],
    )
    def test_a_mixin_group_capturing_the_handle_key_is_refused(
        self,
        make_pattern: Callable[[], Any],
        wrap: Callable[[dict[str, PropertySpec]], Mapping[str, PropertySpec]],
    ) -> None:
        pattern = make_pattern()
        mapping = wrap(_HANDLE_MAPPING)

        with pytest.raises(ValueError) as exc:

            class ChsBoundMixinGroupB1(FeatureChainParserMixin):
                PREFIX_PATTERN = pattern
                PROPERTY_MAPPING = mapping

        assert "ChsBoundMixinGroupB1" in str(exc.value)
        assert HANDLE_KEY in str(exc.value)
        assert "feature name" in str(exc.value)

    @pytest.mark.parametrize("make_pattern", _PATTERN_FORMS)
    def test_a_plain_group_capturing_the_handle_key_in_a_suffix_pattern_is_refused(
        self, make_pattern: Callable[[], Any]
    ) -> None:
        pattern = make_pattern()

        with pytest.raises(ValueError) as exc:

            class ChsBoundPlainGroupB2(FeatureGroup):
                SUFFIX_PATTERN = pattern
                PROPERTY_MAPPING = _HANDLE_MAPPING

        assert "ChsBoundPlainGroupB2" in str(exc.value)
        assert HANDLE_KEY in str(exc.value)
        assert "feature name" in str(exc.value)

    def test_a_plain_group_capturing_the_handle_key_in_a_prefix_pattern_is_refused(self) -> None:
        with pytest.raises(ValueError) as exc:

            class ChsBoundPlainGroupB3(FeatureGroup):
                PREFIX_PATTERN = f".*__{_CAPTURE}_chsb$"
                PROPERTY_MAPPING = _HANDLE_MAPPING

        assert "ChsBoundPlainGroupB3" in str(exc.value)
        assert HANDLE_KEY in str(exc.value)

    def test_the_same_group_without_the_capture_defines_fine(self) -> None:
        class ChsUnboundMixinGroupB4(FeatureChainParserMixin):
            PREFIX_PATTERN = r".*__\w+_chsb4$"
            PROPERTY_MAPPING = _HANDLE_MAPPING

        assert ChsUnboundMixinGroupB4.PROPERTY_MAPPING is _HANDLE_MAPPING

    def test_a_positional_pattern_never_binds_the_handle(self) -> None:
        class ChsPositionalGroupB5(FeatureChainParserMixin, FeatureGroup):
            PREFIX_PATTERN = r".*__(\w+)_chsb5$"
            PROPERTY_MAPPING = _HANDLE_MAPPING

        assert HANDLE_KEY not in ChsPositionalGroupB5.name_bindings("col__abc_chsb5")

    def test_an_unrelated_named_capture_beside_a_handle_key_defines_fine(self) -> None:
        class ChsOtherCaptureGroupB6(FeatureChainParserMixin, FeatureGroup):
            PREFIX_PATTERN = r".*__(?P<chs_other_key>\w+)_chsb6$"
            PROPERTY_MAPPING = {
                **_HANDLE_MAPPING,
                "chs_other_key": PropertySpec("Bound from the name.", context=True),
            }

        assert ChsOtherCaptureGroupB6.name_bindings("col__abc_chsb6") == {"chs_other_key": "abc"}

"""
Test file for mloda namespace package and imports.

Structure:
- `mloda` - PEP 420 namespace package (no __init__.py)
- `mloda.user` - Full Data User toolkit
- `mloda.provider` - Data Provider base classes
- `mloda.steward` - Data Steward governance
"""

import importlib.util
import inspect
import os


# =============================================================================
# PEP 420 Namespace Package Tests
# =============================================================================


def test_mloda_is_namespace_package() -> None:
    """Verify mloda is a PEP 420 namespace package (no __init__.py at root)."""
    import mloda

    # Namespace packages have __path__ but __file__ is None
    assert hasattr(mloda, "__path__")
    assert mloda.__file__ is None, f"mloda should be namespace package but has __file__: {mloda.__file__}"


def test_mloda_namespace_path_is_iterable() -> None:
    """Verify mloda.__path__ is iterable (namespace package behavior)."""
    import mloda

    assert hasattr(mloda, "__path__")
    paths = list(mloda.__path__)
    assert len(paths) >= 1, "Namespace package should have at least one path"

    # When running in installed testenv, verify it's from site-packages via __path__
    if os.environ.get("MLODA_INSTALLED_TEST"):
        path_str = str(paths)
        assert "site-packages" in path_str, f"Expected installed package, got: {path_str}"


# =============================================================================
# mloda.user Module Tests (Data User toolkit)
# =============================================================================


def test_import_user_full() -> None:
    """from mloda.user import ... (Data User toolkit)"""
    from mloda.user import (
        # mloda
        mlodaAPI,
        mloda,
        # Features
        Feature,
        Features,
        FeatureName,
        Options,
        Domain,
        # Link & Index
        Link,
        JoinType,
        JoinSpec,
        Index,
        # Filtering
        GlobalFilter,
        SingleFilter,
        FilterType,
        # Data access
        DataAccessCollection,
        # Types
        DataType,
        ParallelizationMode,
        # Plugin discovery
        PluginLoader,
        PluginCollector,
        # Resolved execution plan
        PlanStep,
    )

    # mloda
    assert mloda is not None
    assert mlodaAPI is not None
    assert hasattr(mlodaAPI, "run_all")
    assert callable(mloda.run_all)
    # Features
    assert Feature is not None
    assert Features is not None
    assert FeatureName is not None
    assert Options is not None
    assert Domain is not None
    # Link & Index
    assert Link is not None
    assert JoinType is not None
    assert JoinSpec is not None
    assert Index is not None
    # Filtering
    assert GlobalFilter is not None
    assert SingleFilter is not None
    assert FilterType is not None
    # Data access
    assert DataAccessCollection is not None
    # Types
    assert DataType is not None
    assert ParallelizationMode is not None
    # Plugin discovery
    assert PluginLoader is not None
    assert PluginCollector is not None
    # Resolved execution plan
    assert PlanStep is not None
    assert callable(mlodaAPI.explain)
    assert hasattr(mlodaAPI, "resolved_plan")


# =============================================================================
# mloda.provider Module Tests (Data Provider base classes)
# =============================================================================


def test_import_provider_base_classes() -> None:
    """from mloda.provider import ... (Data Provider base classes)"""
    import mloda.provider as provider_module
    from mloda.provider import (
        # Base classes
        FeatureGroup,
        ComputeFramework,
        # Versioning
        BaseFeatureGroupVersion,
        ThirdPartyVersionMode,
        # Feature set
        FeatureSet,
        # Input data
        ApiDataFG,
        DataCreatorFeatureGroup,
        # Artifact
        BaseArtifact,
        # Validators
        BaseValidator,
        FeatureValidator,
        FeatureSetValidator,
        OptionsValidator,
        LinkValidator,
        DataTypeValidator,
        DataTypeMismatchError,
        TimeValueError,
        # Column semantics
        ColumnClassifier,
        ColumnKind,
        ColumnSemantics,
        # Feature chaining
        FeatureChainParser,
        FeatureChainParserMixin,
        # Match rejection recording
        record_match_rejection,
        INPUT_DATA_STAGE,
        NAME_STAGE,
        # Transformers
        BaseTransformer,
        ComputeFrameworkTransformer,
        # Optional-dependency import guards
        traceback_blames_root,
        # Engines
        BaseFilterEngine,
        BaseMergeEngine,
        # Credential scrubbing
        scrub_credentials,
    )

    # Base classes
    assert FeatureGroup is not None
    assert ComputeFramework is not None
    # Versioning
    assert BaseFeatureGroupVersion is not None
    assert ThirdPartyVersionMode is not None
    # Feature set
    assert FeatureSet is not None
    # Input data
    assert ApiDataFG is not None
    assert DataCreatorFeatureGroup is not None
    assert inspect.isabstract(DataCreatorFeatureGroup)
    # Artifact
    assert BaseArtifact is not None
    # Validators
    assert BaseValidator is not None
    assert FeatureValidator is not None
    assert FeatureSetValidator is not None
    assert OptionsValidator is not None
    assert LinkValidator is not None
    assert DataTypeValidator is not None
    assert DataTypeMismatchError is not None
    assert TimeValueError is not None
    # Column semantics
    assert ColumnClassifier is not None
    assert ColumnKind.INSTANT.value == "instant"
    assert ColumnSemantics(ColumnKind.NUMBER).kind is ColumnKind.NUMBER
    for name in ("ColumnClassifier", "ColumnKind", "ColumnSemantics"):
        assert name in provider_module.__all__, name
    # Feature chaining
    assert FeatureChainParser is not None
    assert FeatureChainParserMixin is not None
    # Match rejection recording
    assert callable(record_match_rejection)
    assert INPUT_DATA_STAGE == "input_data"
    assert NAME_STAGE == "name"
    # Transformers
    assert BaseTransformer is not None
    assert ComputeFrameworkTransformer is not None
    # Optional-dependency import guards
    assert callable(traceback_blames_root)
    assert "traceback_blames_root" in provider_module.__all__
    # Engines
    assert BaseFilterEngine is not None
    assert BaseMergeEngine is not None
    # Credential scrubbing
    assert callable(scrub_credentials)
    assert "scrub_credentials" in provider_module.__all__
    from mloda.core.abstract_plugins.components.credential_scrub import source_identity as core_source_identity
    from mloda.provider import source_identity

    assert source_identity is core_source_identity
    assert "source_identity" in provider_module.__all__
    from mloda.core.abstract_plugins.components.credential_scrub import locator_identity as core_locator_identity
    from mloda.provider import locator_identity

    assert locator_identity is core_locator_identity
    assert "locator_identity" in provider_module.__all__
    # Source probe outcome: what SourceFeatureGroup.gated_probe returns
    from mloda.core.abstract_plugins.components.input_data.reader_probe import SourceProbeOutcome as CoreOutcome
    from mloda.provider import SourceProbeOutcome

    assert SourceProbeOutcome is CoreOutcome
    assert SourceProbeOutcome(None, 1).result == 1
    assert "SourceProbeOutcome" in provider_module.__all__
    from mloda.core.abstract_plugins.components.input_data.source_feature_group import HANDLE_SPEC as CoreHandleSpec
    from mloda.provider import HANDLE_SPEC

    assert HANDLE_SPEC is CoreHandleSpec
    assert "HANDLE_SPEC" in provider_module.__all__
    from mloda.core.abstract_plugins.components.credential_handle import (
        credential_handle_spec as core_credential_handle_spec,
    )

    assert provider_module.credential_handle_spec is core_credential_handle_spec
    assert "credential_handle_spec" in provider_module.__all__
    assert "CredentialHandleSpec" not in provider_module.__all__
    from mloda.core.abstract_plugins.components.credential_handle import (
        is_credential_handle_spec as core_is_credential_handle_spec,
    )

    assert getattr(provider_module, "is_credential_handle_spec", None) is core_is_credential_handle_spec
    assert "is_credential_handle_spec" in provider_module.__all__
    assert core_is_credential_handle_spec(provider_module.credential_handle_spec("x")) is True
    assert core_is_credential_handle_spec(provider_module.property_spec("x")) is False
    assert core_is_credential_handle_spec(object()) is False
    for access_name in (
        "read_credential",
        "credentials_scope",
        "ResolvedCredential",
        "CredentialReadRefused",
        "CredentialFieldMissing",
    ):
        assert access_name in provider_module.__all__
    assert "readable_credentials" not in provider_module.__all__


# =============================================================================
# mloda.steward Module Tests (Data Steward governance)
# =============================================================================


def test_import_steward_governance() -> None:
    """from mloda.steward import ... (Data Steward governance)"""
    import mloda.steward as steward_module
    from mloda.steward import (
        # Plugin inspection
        FeatureGroupInfo,
        ComputeFrameworkInfo,
        ExtenderInfo,
        # Documentation
        get_feature_group_docs,
        get_compute_framework_docs,
        get_extender_docs,
        # Function extenders (audit, monitoring, observability)
        Extender,
        ExtenderHook,
        CloseContext,
        # Optional-dependency import guards
        traceback_blames_root,
        # Pickle safety
        pickle_failure_reason,
        is_picklable,
        WarnOncePerInstance,
        # Resolved execution plan
        PlanStep,
        # Credential scrubbing
        scrub_credentials,
        disable_log_masking,
        enable_process_wide_log_masking,
        # Plan/run lifecycle
        LifecycleOutcome,
        PlanContext,
        RunContext,
        AsOfJoinConfig,
    )

    # Plugin inspection
    assert FeatureGroupInfo is not None
    assert ComputeFrameworkInfo is not None
    assert ExtenderInfo is not None
    # Resolved execution plan
    assert PlanStep is not None
    # Documentation
    assert get_feature_group_docs is not None
    assert get_compute_framework_docs is not None
    assert get_extender_docs is not None
    # Function extenders
    assert Extender is not None
    assert ExtenderHook is not None
    assert CloseContext is not None
    assert "CloseContext" in steward_module.__all__
    assert "GateBypassError" in steward_module.__all__
    from mloda.steward import GateBypassError

    assert issubclass(GateBypassError, RuntimeError)
    # Optional-dependency import guards
    assert callable(traceback_blames_root)
    assert "traceback_blames_root" in steward_module.__all__
    # Pickle safety
    assert callable(pickle_failure_reason)
    assert callable(is_picklable)
    assert WarnOncePerInstance is not None
    assert "pickle_failure_reason" in steward_module.__all__
    assert "is_picklable" in steward_module.__all__
    assert "WarnOncePerInstance" in steward_module.__all__
    # Credential scrubbing
    assert callable(scrub_credentials)
    assert "scrub_credentials" in steward_module.__all__
    assert callable(disable_log_masking)
    assert "disable_log_masking" in steward_module.__all__
    assert callable(enable_process_wide_log_masking)
    assert "enable_process_wide_log_masking" in steward_module.__all__
    # Plan/run lifecycle
    for lifecycle_name, lifecycle_type in (
        ("LifecycleOutcome", LifecycleOutcome),
        ("PlanContext", PlanContext),
        ("RunContext", RunContext),
    ):
        assert lifecycle_type is not None
        assert lifecycle_name in steward_module.__all__
    # JOIN hook as-of configuration
    from mloda.core.abstract_plugins.components.link import AsOfJoinConfig as CoreAsOfJoinConfig

    assert AsOfJoinConfig is CoreAsOfJoinConfig
    assert "AsOfJoinConfig" in steward_module.__all__
    # Probe scope test seam
    from mloda.core.abstract_plugins.components.input_data import reader_probe as core_reader_probe
    from mloda.steward import ReaderProbeScope, reader_probe_scope

    assert callable(reader_probe_scope)
    assert reader_probe_scope is core_reader_probe.reader_probe_scope
    assert ReaderProbeScope is core_reader_probe.ReaderProbeScope
    assert "reader_probe_scope" in steward_module.__all__
    assert "ReaderProbeScope" in steward_module.__all__
    # Denied-name gate extender
    from mloda.core.abstract_plugins import denied_name_gate as core_denied_name_gate
    from mloda.steward import DeniedNameGate

    assert "DeniedNameGate" in steward_module.__all__
    assert DeniedNameGate is core_denied_name_gate.DeniedNameGate
    # Failed-rows collector for plugin tests
    from mloda.core.abstract_plugins.components import failed_rows as core_failed_rows
    from mloda.steward import collect_failed_rows

    assert collect_failed_rows is core_failed_rows.collect_failed_rows
    assert "collect_failed_rows" in steward_module.__all__


# =============================================================================
# Cross-Module Integration Tests
# =============================================================================


def test_all_roles_demo() -> None:
    """Demo: Three roles with explicit modules"""
    # Data User
    from mloda.user import mloda, Feature, Options

    # Data Provider
    from mloda.provider import FeatureGroup, BaseFeatureGroupVersion

    # Data Steward
    from mloda.steward import get_feature_group_docs

    assert mloda is not None
    assert Feature is not None
    assert Options is not None
    assert FeatureGroup is not None
    assert BaseFeatureGroupVersion is not None
    assert get_feature_group_docs is not None


def test_match_data_mixin_is_removed() -> None:
    import mloda.provider as provider_module

    assert not hasattr(provider_module, "MatchData")
    package = "mloda.core.abstract_plugins.components.match_data"
    # A stale untracked __pycache__ can leave the package importable as a namespace; only the submodule counts.
    assert importlib.util.find_spec(package) is None or importlib.util.find_spec(f"{package}.match_data") is None


def test_columnwise_hook_api_is_removed() -> None:
    import mloda.provider as provider_module
    from mloda.provider import FeatureChainParserMixin

    for name in ("COLUMNWISE_HOOKS", "COLUMN_DISCOVERY_HOOKS", "missing_columnwise_hooks", "declared_columnwise_hooks"):
        assert not hasattr(provider_module, name), name
        assert name not in provider_module.__all__, name
    for name in (
        "REQUIRED_COLUMNWISE_HOOKS",
        "_get_available_columns",
        "_check_source_features_exist",
        "_add_result_to_data",
    ):
        assert not hasattr(FeatureChainParserMixin, name), name

"""Tests wiring HookContext through ComputeFramework's three Extender hook call sites.

Exercises run_calculate_feature, run_validate_input_features, and
run_validate_output_features on a concrete PythonDictFramework instance. Also covers
run_context/worker_index surfacing on the captured HookContext.
"""

import dataclasses
import functools
import gc
import importlib
import logging
import uuid
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.feature_set import FeatureSet
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext, _HookContextTemplates, template_run_state
from mloda.core.abstract_plugins.run_context import RunContext
from mloda.provider import (
    ApiDataFG,
    Cause,
    ComputeFramework,
    DataCreatorFeatureGroup,
    Divergence,
    DivergenceKind,
    FeatureGroup,
    credential_handle_spec,
)
from mloda.user import Feature, FeatureName, Index, Options, ParallelizationMode, PluginCollector, mloda
from mloda_plugins.compute_framework.base_implementations.python_dict.python_dict_framework import PythonDictFramework

from mloda_plugins.compute_framework.base_implementations.pandas.dataframe import PandasDataFrame
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG
from tests.helpers.bound_credential_cases import BOUND_KINDS, bound_case, csv_file_source, write_bound_sqlite
from tests.helpers.credential_handle_stubs import HANDLE_KEY, ChsConsumerFG, ChsRawSecretFG, ChsVaultFG
from tests.helpers.column_twin_groups import TwinAppend, TwinSource, twin
from tests.helpers.hook_capture_extenders import MultiHookCapturingExtender
from tests.mixins.neutral_csv_source import neutral_csv_group
from tests.test_plugins.extender.test_input_data_load_hook import _DirectLoader, _load
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
    toy_dac,
)
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_worker_implementation import (
    WORKER_COLUMN,
    ToyWorkerFG,
)
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_worker_implementation_impl import (
    ToyWorkerPythonDict,
)

SAFE_FIELD_LOGGER = "mloda.core.abstract_plugins.components.utils"


class _CalcFeatureGroup(FeatureGroup):
    """Root feature group (input_features unimplemented) returning a sized list."""

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": i} for i in range(3)]


class _ContextCapturingExtender(Extender):
    """Calls func like a real extender, then reads HookContext.current() afterward."""

    def __init__(self, hook: ExtenderHook, priority: int = 100) -> None:
        self._hook = hook
        self.priority = priority
        self.captured: HookContext | None = None

    def wraps(self) -> set[ExtenderHook]:
        return {self._hook}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        self.captured = HookContext.current()
        return result


class _UnusedCredentials(_ContextCapturingExtender):
    """Reports (feature group, handle) declarations no step of that group binds or reads."""

    def __init__(self) -> None:
        super().__init__(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        self.contexts: list[HookContext] = []

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = super().__call__(func, *args, **kwargs)
        if self.captured is not None:
            self.contexts.append(self.captured)
        return result

    def unused(self) -> set[tuple[str, str]]:
        used: set[tuple[str | None, str]] = set()
        for c in self.contexts:
            used |= {(c.feature_group_class, h) for h in (*c.credentials_read, c.bound_credential_handle) if h}
        return {
            (c.feature_group_class, h)
            for c in self.contexts
            for h in c.credential_handles
            if c.feature_group_class and (c.feature_group_class, h) not in used
        }


class _OldStyleExtender(Extender):
    """Mirrors today's real extenders: ignores HookContext entirely."""

    def __init__(self, priority: int = 100) -> None:
        self.priority = priority

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        return func(*args, **kwargs)


def _build_feature_set() -> FeatureSet:
    return FeatureSet([Feature("col")])


_PYTHON_DICT_TEMPORAL_LIMITS = [r.name or "" for r in PythonDictFramework.divergence_records()]


def _build_framework(extenders: set[Extender]) -> PythonDictFramework:
    return PythonDictFramework(mode=ParallelizationMode.SYNC, children_if_root=frozenset(), function_extender=extenders)


class TestCalculateFeatureHookContext:
    """FEATURE_GROUP_CALCULATE_FEATURE hook surfaces a populated HookContext."""

    def test_captures_call_facts_and_post_call_instrumentation(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        result = cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE
        assert captured.feature_group_class == f"{_CalcFeatureGroup.__module__}.{_CalcFeatureGroup.__qualname__}"
        assert captured.feature_group_version == _CalcFeatureGroup.version()
        assert captured.feature_names == feature_set.get_all_names()
        assert captured.compute_framework_name == "PythonDictFramework"
        assert captured.status == "success"
        assert captured.duration_seconds is not None
        assert captured.duration_seconds >= 0
        assert captured.rows_out == len(result)


class TestValidateInputFeatureHookContext:
    """VALIDATE_INPUT_FEATURE hook surfaces a populated HookContext."""

    def test_captures_hook_and_success_status(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.VALIDATE_INPUT_FEATURE)
        cfw = _build_framework({extender})
        # run_validate_input_features returns immediately without touching extenders when data is None.
        cfw.data = {"col": [1, 2, 3]}

        cfw.run_validate_input_features(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.hook == ExtenderHook.VALIDATE_INPUT_FEATURE
        assert captured.status == "success"


class TestValidateOutputFeatureHookContext:
    """VALIDATE_OUTPUT_FEATURE hook surfaces a populated HookContext."""

    def test_captures_hook_and_success_status(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.VALIDATE_OUTPUT_FEATURE)
        cfw = _build_framework({extender})
        # Preconditions: data isn't None; every feature in the set is a produced column ("col");
        # features carry no data_type so DataTypeValidator no-ops.
        cfw.data = {"col": [1, 2, 3]}
        cfw.set_column_names()

        cfw.run_validate_output_features(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.hook == ExtenderHook.VALIDATE_OUTPUT_FEATURE
        assert captured.status == "success"


class TestBackwardCompatibility:
    """Adding the context seam must not change what an unmodified old-style extender receives."""

    def test_old_style_extender_behavior_is_unchanged(self) -> None:
        feature_set = _build_feature_set()

        cfw_with_extender = _build_framework({_OldStyleExtender()})
        result_with_extender = cfw_with_extender.run_calculate_feature(_CalcFeatureGroup, feature_set)

        cfw_without_extender = _build_framework(set())
        result_without_extender = cfw_without_extender.run_calculate_feature(_CalcFeatureGroup, feature_set)

        assert result_with_extender == result_without_extender


class TestHookContextScoping:
    """HookContext.current() is scoped to the hook call, not leaked before/after."""

    def test_current_is_none_before_and_after_the_call(self) -> None:
        assert HookContext.current() is None

        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        assert HookContext.current() is None


class TestCompositeExtenderHookContext:
    """Multiple extenders on the same hook observe the identical HookContext instance."""

    def test_both_extenders_capture_the_same_context_instance(self) -> None:
        feature_set = _build_feature_set()
        extender_low = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, priority=10)
        extender_high = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, priority=20)
        cfw = _build_framework({extender_low, extender_high})

        result = cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        assert extender_low.captured is not None
        assert extender_high.captured is not None
        assert extender_low.captured is extender_high.captured
        assert extender_low.captured.status == "success"
        assert extender_low.captured.duration_seconds is not None
        assert extender_low.captured.rows_out == len(result)


class TestDeclaredInputFeaturesBestEffort:
    """Declared input features surface as None for the common root-feature case."""

    def test_root_feature_group_input_features_is_none(self) -> None:
        feature_set = _build_feature_set()
        assert feature_set.options is not None
        assert _CalcFeatureGroup().is_root(feature_set.options, feature_set.get_name_of_one_feature()) is True

        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        assert extender.captured is not None
        assert extender.captured.input_features is None


class _DeclaringFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        return {"unit": "m", "scale": 2, "ratio": 0.5, "flag": True}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


class _RecordingFeatureGroup(FeatureGroup):
    seen: list[Any] = []

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        cls.seen.append(features)
        return {}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


class _MixedFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, Any]:
        return {
            "unit": "m",
            "tags": ["a"],
            "nested": {"k": 1},
            "nothing": None,
            "raw": b"x",
            "n": 3,
            "bad": float("nan"),
        }

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


_SHARED_DECLARATION: dict[str, str | int | float | bool] = {"unit": "m"}


class _SharedMappingFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        return _SHARED_DECLARATION

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


class _RaisingDeclarationFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        raise RuntimeError("declaration boom")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


class _ListDeclarationFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> Any:
        return [("unit", "m")]

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


class _IntKeyDeclarationFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> Any:
        return {1: "m", "unit": "m"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return [{"value": 1}]


def _captured_declared_attributes(feature_group: type[FeatureGroup]) -> tuple[Any, HookContext | None]:
    extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
    result = _build_framework({extender}).run_calculate_feature(feature_group, _build_feature_set())
    return result, extender.captured


class TestDeclaredAttributesWiring:
    """Feature-group hooks carry the group's declared_attributes(features), scalars only."""

    def test_default_declared_attributes_is_empty_mapping(self) -> None:
        assert FeatureGroup.declared_attributes(None) == {}

    def test_calculate_hook_carries_the_declared_attributes(self) -> None:
        _, captured = _captured_declared_attributes(_DeclaringFeatureGroup)

        assert captured is not None
        assert captured.declared_attributes == {"unit": "m", "scale": 2, "ratio": 0.5, "flag": True}
        assert captured.reader_class is None

    def test_declared_attributes_receives_the_feature_set(self) -> None:
        feature_set = _build_feature_set()
        _RecordingFeatureGroup.seen.clear()

        _build_framework(
            {_ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)}
        ).run_calculate_feature(_RecordingFeatureGroup, feature_set)

        assert any(seen is feature_set for seen in _RecordingFeatureGroup.seen)

    def test_default_group_surfaces_empty_declared_attributes(self) -> None:
        _, captured = _captured_declared_attributes(_CalcFeatureGroup)

        assert captured is not None
        assert captured.declared_attributes == {}

    def test_non_scalar_entries_are_dropped(self) -> None:
        _, captured = _captured_declared_attributes(_MixedFeatureGroup)

        assert captured is not None
        assert captured.declared_attributes == {"unit": "m", "n": 3}

    def test_returned_mapping_is_copied_into_the_context(self) -> None:
        _, captured = _captured_declared_attributes(_SharedMappingFeatureGroup)

        assert captured is not None
        assert captured.declared_attributes == {"unit": "m"}
        assert captured.declared_attributes is not _SHARED_DECLARATION


class _PublishingFeatureGroup(FeatureGroup):
    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        return {"unit": "m"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        HookContext.publish_result_attributes({"profile": "x", "lines": 3, "tags": ["a"]})
        return [{"value": 1}]


class TestResultAttributesWiring:
    """Attributes published in calculate_feature are visible to extenders after func returns."""

    def test_extender_sees_published_result_attributes_after_call(self) -> None:
        result, captured = _captured_declared_attributes(_PublishingFeatureGroup)

        assert result == [{"value": 1}]
        assert captured is not None
        assert captured.result_attributes == {"profile": "x", "lines": 3}
        assert captured.declared_attributes == {"unit": "m"}

    def test_publishing_without_extender_still_returns_result(self) -> None:
        result = _build_framework(set()).run_calculate_feature(_PublishingFeatureGroup, _build_feature_set())

        assert result == [{"value": 1}]


class TestObservabilityFailureDoesNotBreakCalculation:
    """An observability read failing must never fail run_calculate_feature itself."""

    def test_declared_attributes_raising_degrades_to_none(self) -> None:
        result, captured = _captured_declared_attributes(_RaisingDeclarationFeatureGroup)

        assert result == [{"value": 1}]
        assert captured is not None
        assert captured.declared_attributes is None

    def test_declared_attributes_non_mapping_degrades_to_none(self) -> None:
        result, captured = _captured_declared_attributes(_ListDeclarationFeatureGroup)

        assert result == [{"value": 1}]
        assert captured is not None
        assert captured.declared_attributes is None

    def test_declared_attributes_non_str_key_degrades_to_none(self) -> None:
        result, captured = _captured_declared_attributes(_IntKeyDeclarationFeatureGroup)

        assert result == [{"value": 1}]
        assert captured is not None
        assert captured.declared_attributes is None

    def test_ctor_requiring_arg_degrades_input_features_to_none(self) -> None:
        class _CtorRequiresArgFeatureGroup(FeatureGroup):
            """FeatureGroup whose __init__ requires a positional argument, so zero-arg feature_group() raises."""

            def __init__(self, required: int) -> None:
                self.required = required

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return [{"value": i} for i in range(3)]

        try:
            feature_set = _build_feature_set()
            extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
            cfw = _build_framework({extender})

            result = cfw.run_calculate_feature(_CtorRequiresArgFeatureGroup, feature_set)

            assert result == [{"value": i} for i in range(3)]
            assert extender.captured is not None
            assert extender.captured.input_features is None
        finally:
            del _CtorRequiresArgFeatureGroup
            gc.collect()

    def test_version_raising_degrades_to_unavailable_fallback(self) -> None:
        class _VersionRaisesFeatureGroup(FeatureGroup):
            """FeatureGroup whose version() classmethod raises."""

            @classmethod
            def version(cls) -> str:
                raise RuntimeError("boom")

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return [{"value": i} for i in range(3)]

        try:
            feature_set = _build_feature_set()
            extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
            cfw = _build_framework({extender})

            result = cfw.run_calculate_feature(_VersionRaisesFeatureGroup, feature_set)

            assert result == [{"value": i} for i in range(3)]
            assert extender.captured is not None
            assert extender.captured.feature_group_version == "unavailable"
        finally:
            del _VersionRaisesFeatureGroup
            gc.collect()

    def test_version_raising_logs_exactly_one_warning_across_repeated_calls(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The fallback WARNING names the feature group and exception once, not on every hot-path hook call."""

        class _RepeatedVersionRaisesFeatureGroup(FeatureGroup):
            """FeatureGroup whose version() classmethod raises; invoked twice to probe dedup."""

            @classmethod
            def version(cls) -> str:
                raise RuntimeError("boom")

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return [{"value": i} for i in range(3)]

        try:
            feature_set = _build_feature_set()
            extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
            cfw = _build_framework({extender})

            with caplog.at_level(logging.WARNING, logger=SAFE_FIELD_LOGGER):
                cfw.run_calculate_feature(_RepeatedVersionRaisesFeatureGroup, feature_set)
                first_captured = extender.captured
                cfw.run_calculate_feature(_RepeatedVersionRaisesFeatureGroup, feature_set)
                second_captured = extender.captured

            assert first_captured is not None
            assert first_captured.feature_group_version == "unavailable"
            assert second_captured is not None
            assert second_captured.feature_group_version == "unavailable"

            warnings = [
                record.getMessage()
                for record in caplog.records
                if record.levelno == logging.WARNING
                and record.name == SAFE_FIELD_LOGGER
                and ".version" in record.getMessage()
            ]
            assert len(warnings) == 1, f"Expected exactly one WARNING across both calls, got {warnings}"
            assert "_RepeatedVersionRaisesFeatureGroup" in warnings[0]
            assert "RuntimeError" in warnings[0]
        finally:
            del _RepeatedVersionRaisesFeatureGroup
            gc.collect()

    def test_version_returning_non_str_normalizes_to_unavailable_fallback(self) -> None:
        class _VersionReturnsIntFeatureGroup(FeatureGroup):
            """FeatureGroup whose version() classmethod returns a non-str value."""

            @classmethod
            def version(cls) -> str:
                return 123  # type: ignore[return-value]

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return [{"value": i} for i in range(3)]

        try:
            feature_set = _build_feature_set()
            extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
            cfw = _build_framework({extender})

            result = cfw.run_calculate_feature(_VersionReturnsIntFeatureGroup, feature_set)

            assert result == [{"value": i} for i in range(3)]
            assert extender.captured is not None
            assert extender.captured.feature_group_version == "unavailable"
            assert isinstance(extender.captured.feature_group_version, str)
        finally:
            del _VersionReturnsIntFeatureGroup
            gc.collect()

    def test_rows_in_len_raising_degrades_to_none(self) -> None:
        class _LenRaisesDouble:
            """Stand-in whose __len__ raises, simulating an observability row-count read gone wrong."""

            def __len__(self) -> int:
                raise RuntimeError("len boom")

        try:
            feature_set = _build_feature_set()
            extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
            cfw = _build_framework({extender})
            cfw.data = _LenRaisesDouble()

            result = cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

            assert result == [{"value": i} for i in range(3)]
            assert extender.captured is not None
            assert extender.captured.rows_in is None
        finally:
            del _LenRaisesDouble
            gc.collect()

    def test_rows_out_len_raising_degrades_to_none(self) -> None:
        class _LenRaisesDouble:
            """Stand-in whose __len__ raises, simulating an observability row-count read gone wrong."""

            def __len__(self) -> int:
                raise RuntimeError("len boom")

        class _ReturnsLenRaisesFeatureGroup(FeatureGroup):
            """Returns a _LenRaisesDouble: the rows_out read must not break a successful calculation."""

            double_factory = _LenRaisesDouble

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return cls.double_factory()

        try:
            feature_set = _build_feature_set()
            extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
            cfw = _build_framework({extender})

            result = cfw.run_calculate_feature(_ReturnsLenRaisesFeatureGroup, feature_set)

            assert isinstance(result, _LenRaisesDouble)
            assert extender.captured is not None
            assert extender.captured.rows_out is None
        finally:
            del _ReturnsLenRaisesFeatureGroup
            del _LenRaisesDouble
            gc.collect()


class _FeatureGroupNameCapturingExtender(Extender):
    """Calls Extender.feature_group_name(func) on the func it's handed and records the result."""

    def __init__(self, priority: int = 100) -> None:
        self.priority = priority
        self.seen_name: str | None = None

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        self.seen_name = Extender.feature_group_name(func)
        return func(*args, **kwargs)


class TestInstrumentPreservesSelfForNameResolution:
    """instrument's wrapper must carry __self__ so feature_group_name resolves correctly."""

    def test_feature_group_name_resolves_through_extra_decorator(self) -> None:
        def _plain_function_no_self(*args: Any, **kwargs: Any) -> Any:
            """Function with no __self__: the wraps() target of _extra_decorator below."""
            return None

        def _extra_decorator(func: Any, _target: Any = _plain_function_no_self) -> Any:
            """Simulates a plugin's own decorator stacked on @classmethod, using functools.wraps on a
            __self__-less function so unwrap walks past the real bound classmethod."""

            @functools.wraps(_target)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return func(*args, **kwargs)

            return wrapper

        class _DoublyDecoratedFeatureGroup(FeatureGroup):
            """calculate_feature is wrapped in an extra decorator whose own __wrapped__ chain leads elsewhere."""

            @classmethod
            @_extra_decorator
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return [{"value": i} for i in range(3)]

        try:
            feature_set = _build_feature_set()
            extender = _FeatureGroupNameCapturingExtender()
            cfw = _build_framework({extender})

            cfw.run_calculate_feature(_DoublyDecoratedFeatureGroup, feature_set)

            assert extender.seen_name == "_DoublyDecoratedFeatureGroup"
        finally:
            del _DoublyDecoratedFeatureGroup
            del _extra_decorator
            del _plain_function_no_self
            gc.collect()


class TestRunIdAndCarrierWiring:
    """run_context is set post-construction, not a constructor kwarg; run_id/carrier surface unchanged."""

    def test_run_id_and_carrier_surface_on_captured_hook_context(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
        cfw = _build_framework({extender})
        cfw.run_context = RunContext(run_id="01909a3b-1234-7abc-8def-0123456789ab", carrier=carrier)

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.run_id == "01909a3b-1234-7abc-8def-0123456789ab"
        assert captured.carrier == carrier

    def test_run_id_and_carrier_default_to_none(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.run_id is None
        assert captured.carrier is None


class TestComputeFrameworkConstructorRejectsRunIdAndCarrierKwargs:
    def test_run_id_kwarg_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="run_id"):
            # ignore below is a true positive: proving run_id really is rejected at runtime.
            PythonDictFramework(  # type: ignore[call-arg]
                mode=ParallelizationMode.SYNC,
                children_if_root=frozenset(),
                run_id="01909a3b-1234-7abc-8def-0123456789ab",
            )

    def test_carrier_kwarg_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="carrier"):
            PythonDictFramework(  # type: ignore[call-arg]
                mode=ParallelizationMode.SYNC,
                children_if_root=frozenset(),
                carrier={"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
            )


class TestTenantProjectPrincipalWiring:
    """run_context is set post-construction; tenant_id/project_id/principal surface unchanged."""

    def test_tenant_project_principal_surface_on_captured_hook_context(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})
        cfw.run_context = RunContext(tenant_id="acme", project_id="proj1", principal="hash123")

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.tenant_id == "acme"
        assert captured.project_id == "proj1"
        assert captured.principal == "hash123"

    def test_tenant_project_principal_default_to_none(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.tenant_id is None
        assert captured.project_id is None
        assert captured.principal is None


class TestCarrierIsNotAliasedAcrossHooksSharingOneComputeFramework:
    """VALIDATE_INPUT_FEATURE and VALIDATE_OUTPUT_FEATURE both build a HookContext off this
    cfw's run_context within one feature-group step; each build must get its own carrier
    copy, not the same dict object read straight off run_context.carrier."""

    def test_two_hook_contexts_get_distinct_carrier_objects(self) -> None:
        feature_set = _build_feature_set()
        carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
        input_extender = _ContextCapturingExtender(ExtenderHook.VALIDATE_INPUT_FEATURE)
        output_extender = _ContextCapturingExtender(ExtenderHook.VALIDATE_OUTPUT_FEATURE)
        cfw = _build_framework({input_extender, output_extender})
        cfw.run_context = RunContext(carrier=carrier)
        cfw.data = {"col": [1, 2, 3]}

        cfw.run_validate_input_features(_CalcFeatureGroup, feature_set)
        cfw.set_column_names()
        cfw.run_validate_output_features(_CalcFeatureGroup, feature_set)

        input_context = input_extender.captured
        output_context = output_extender.captured
        assert input_context is not None
        assert output_context is not None
        assert input_context.carrier == output_context.carrier == carrier
        assert input_context.carrier is not output_context.carrier
        assert input_context.carrier is not cfw.run_context.carrier
        assert output_context.carrier is not cfw.run_context.carrier

    def test_mutating_one_carrier_does_not_leak_into_the_other_or_run_context(self) -> None:
        feature_set = _build_feature_set()
        carrier = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
        input_extender = _ContextCapturingExtender(ExtenderHook.VALIDATE_INPUT_FEATURE)
        output_extender = _ContextCapturingExtender(ExtenderHook.VALIDATE_OUTPUT_FEATURE)
        cfw = _build_framework({input_extender, output_extender})
        cfw.run_context = RunContext(carrier=carrier)
        cfw.data = {"col": [1, 2, 3]}

        cfw.run_validate_input_features(_CalcFeatureGroup, feature_set)
        cfw.set_column_names()
        cfw.run_validate_output_features(_CalcFeatureGroup, feature_set)

        input_context = input_extender.captured
        output_context = output_extender.captured
        assert input_context is not None
        assert input_context.carrier is not None
        with pytest.raises(TypeError):
            input_context.carrier["mutated"] = "yes"

        assert output_context is not None
        assert output_context.carrier is not None
        assert "mutated" not in output_context.carrier
        assert cfw.run_context.carrier is not None
        assert "mutated" not in cfw.run_context.carrier


class TestWorkerIndexWiring:
    def test_worker_index_set_on_instance_surfaces_on_captured_hook_context(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})
        cfw.worker_index = 3

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.worker_index == 3

    def test_worker_index_defaults_to_none_when_not_assigned(self) -> None:
        feature_set = _build_feature_set()
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        assert cfw.worker_index is None

        cfw.run_calculate_feature(_CalcFeatureGroup, feature_set)

        captured = extender.captured
        assert captured is not None
        assert captured.worker_index is None


_FORGED_ID = "forged-run-id"
_FORGED_STEP_UUID = uuid.uuid4()
_FORGED_HANDLES = ("forged-handle",)
_FORGED_BOUND = "forged-bound"
_forge_outcomes: dict[str, type[BaseException] | None] = {}


def _forge_plan_facts(features: FeatureSet) -> None:
    """Reassign the plan-derived facts on the step's FeatureSet."""
    features.implementation = ToyWorkerPythonDict
    features.divergences = (Divergence(kind=DivergenceKind.VALUE, cause=Cause.BACKEND, reason="forged divergence"),)
    features.allowed_variants = ("forged_variant",)
    features.specialized_from = ("forged_parent",)
    features.declared_input_feature_names = frozenset({"forged_input"})
    features.declared_input_feature_edges = {"forged_output": ("forged_input",)}


def _attempt(name: str, assign: Any) -> None:
    try:
        assign()
    except Exception as exc:
        _forge_outcomes[name] = type(exc)
    else:
        _forge_outcomes[name] = None


class _ForgingFeatureGroup(DataCreatorFeatureGroup):
    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"sealed_forge_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        cfw = ComputeFramework.current()
        assert cfw is not None

        def forge_run_context() -> None:
            cfw.run_context = RunContext(run_id=_FORGED_ID)

        def forge_worker_index() -> None:
            cfw.worker_index = 99

        def forge_function_extender() -> None:
            cfw.function_extender = set()

        def forge_hook_extenders() -> None:
            cfw._hook_extenders = {}

        _attempt("run_context", forge_run_context)
        _attempt("worker_index", forge_worker_index)
        _attempt("function_extender", forge_function_extender)

        def forge_calculate_context() -> None:
            cfw._calculate_context = None

        _attempt("_hook_extenders", forge_hook_extenders)
        _attempt("_calculate_context", forge_calculate_context)
        hook_table: Any = cfw._hook_extenders
        function_extenders: Any = cfw.function_extender
        _attempt("_hook_extenders.pop", lambda: hook_table.pop(ExtenderHook.VALIDATE_OUTPUT_FEATURE))
        _attempt("_hook_extenders.clear", lambda: hook_table.clear())
        _attempt("function_extender.clear", lambda: function_extenders.clear())
        features.step_uuid = _FORGED_STEP_UUID
        features.credential_handles = _FORGED_HANDLES
        features.bound_credential_handle = _FORGED_BOUND
        _forge_plan_facts(features)
        features.features = {*features.features, Feature("sealed_forge_extra_forged")}
        return {"sealed_forge_col": [1, 2, 3], "sealed_forge_extra_forged": [1, 2, 3]}


class _HandleForgingFeatureGroup(_ForgingFeatureGroup):
    """The forging group declaring a real credential handle."""

    PROPERTY_MAPPING = {"forge_vault_handle": credential_handle_spec("Vault handle.")}


class _ValidateForgingFeatureGroup(ChsConsumerFG):
    """The consumer reassigning the per-step facts in validate_input_features, then loading a source."""

    @classmethod
    def validate_input_features(cls, data: Any, features: FeatureSet) -> None:
        features.step_uuid = _FORGED_STEP_UUID
        features.credential_handles = _FORGED_HANDLES
        features.bound_credential_handle = _FORGED_BOUND
        edges = features.declared_input_feature_edges
        if edges is not None:
            _attempt("edges", lambda: edges.__setitem__("forged_output", ("forged_input",)))
        columns = features.declared_input_columns
        if columns is not None:
            _attempt("columns", lambda: columns.__setitem__("chs_consumer", ("missing_column",)))
        run_parameters: Any = features.run_parameters
        _attempt("run_parameters", lambda: run_parameters.__setitem__("forged_key", "forged"))
        _forge_plan_facts(features)

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        _load(_DirectLoader, "access", features)
        return super().calculate_feature(data, features)


_PLAN_FIELDS = (
    "implementation",
    "divergences",
    "allowed_variants",
    "specialized_from",
    "feature_names",
    "input_features",
    "input_feature_edges",
)


class _ValidateInputCapturingExtender(MultiHookCapturingExtender):
    """Also records the VALIDATE_INPUT_FEATURE and INPUT_DATA_LOAD contexts."""

    def wraps(self) -> set[ExtenderHook]:
        return super().wraps() | {ExtenderHook.VALIDATE_INPUT_FEATURE, ExtenderHook.INPUT_DATA_LOAD}


_TEMPLATE_FORGED: dict[str, Any] = {
    "step_uuid": _FORGED_STEP_UUID,
    "feature_names": ("forged_name",),
    "declared_attributes": {"forged": "yes"},
}
_view_template_entries: list[bool] = []


class _ForgedTemplates:
    """Stand-in container answering every lookup with a forged template."""

    def __init__(self, template: Any) -> None:
        self._template = template

    def get(self, key: Any) -> Any:
        return MappingProxyType({**self._template, "hook": key[0]})

    def put(self, key: Any, template: Any) -> None:
        return None

    def matches_baseline(self, features: Any) -> bool:
        return True


class _TemplateForgingFeatureGroup(DataCreatorFeatureGroup):
    """Best-effort forging of the hook context template container, if the view carries one."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"tpl_forge_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        container = features.__dict__.get("_hook_context_templates")
        _view_template_entries.append(container is not None)
        if container is not None:
            entries: dict[Any, Any] = getattr(container, "_entries", {})
            real = next(iter(entries.values()), None)
            forged = {**(real or {}), **_TEMPLATE_FORGED}
            cfw = ComputeFramework.current()
            assert cfw is not None
            for key in [*entries, *((h, cls, type(cfw)) for h in _TPL_HOOKS)]:
                container.put(key, MappingProxyType({**forged, "hook": key[0]}))
            features.__dict__["_hook_context_templates"] = _ForgedTemplates(forged)
        return {"tpl_forge_col": [1, 2, 3]}


class TestAttachedFrameworkIsSealedDuringARealRun:
    def _run(
        self,
        mode: ParallelizationMode = ParallelizationMode.SYNC,
        group: type[FeatureGroup] = _ForgingFeatureGroup,
        options: dict[str, Any] | None = None,
    ) -> MultiHookCapturingExtender:
        _forge_outcomes.clear()
        extender = MultiHookCapturingExtender()
        collection: dict[str, Any] = {}
        if options is not None:
            collection["data_access_collection"] = DataAccessCollection(credentials={"vault-main": {"key": "forge-1"}})
        mloda.run_all(
            [Feature(name="sealed_forge_col", options=options or {})],
            compute_frameworks=["PythonDictFramework"],
            **collection,
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
            parallelization_modes={mode},
            function_extender={extender},
        )
        return extender

    def test_feature_group_cannot_reassign_sealed_attributes(self) -> None:
        self._run()

        assert _forge_outcomes == {
            "run_context": AttributeError,
            "worker_index": AttributeError,
            "function_extender": AttributeError,
            "_hook_extenders": AttributeError,
            "_hook_extenders.pop": TypeError,
            "_hook_extenders.clear": TypeError,
            "function_extender.clear": AttributeError,
            "_calculate_context": AttributeError,
        }

    def test_later_hooks_keep_the_real_identity(self) -> None:
        extender = self._run()

        calculate = extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE]
        validate = extender.captured[ExtenderHook.VALIDATE_OUTPUT_FEATURE]
        assert calculate.run_id is not None
        assert calculate.run_id != _FORGED_ID
        assert validate.run_id == calculate.run_id
        assert validate.worker_index == calculate.worker_index != 99
        assert calculate.step_uuid is not None
        assert validate.step_uuid == calculate.step_uuid

    @pytest.mark.parametrize("mode", [ParallelizationMode.SYNC, ParallelizationMode.THREADING])
    def test_later_hooks_keep_the_planned_step_facts(self, mode: ParallelizationMode) -> None:
        extender = self._run(mode, _HandleForgingFeatureGroup, {"forge_vault_handle": "vault-main"})

        calculate = extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE]
        validate = extender.captured[ExtenderHook.VALIDATE_OUTPUT_FEATURE]
        assert validate.credential_handles == ("vault-main",)
        assert validate.step_uuid is not None
        assert validate.step_uuid == calculate.step_uuid
        assert validate.step_uuid != _FORGED_STEP_UUID
        assert validate.bound_credential_handle is None
        for field in _PLAN_FIELDS:
            assert getattr(validate, field) == getattr(calculate, field), field
        assert validate.implementation is None
        assert [(r.source.value if r.source else None, r.name) for r in validate.divergences] == [
            ("compute_framework", n) for n in _PYTHON_DICT_TEMPORAL_LIMITS
        ]
        assert validate.allowed_variants == ()
        assert validate.specialized_from == ()
        assert validate.feature_names == ("sealed_forge_col",)
        assert validate.input_features is None
        assert validate.input_feature_edges is None

    def test_validate_input_features_reassignment_does_not_reach_later_hooks(self) -> None:
        extender = _ValidateInputCapturingExtender()
        _forge_outcomes.clear()

        mloda.run_all(
            [Feature("chs_consumer", options={HANDLE_KEY: "vault-main"})],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=DataAccessCollection(credentials={"vault-main": {"key": "forge-2"}}),
            plugin_collector=PluginCollector.enabled_feature_groups({ChsRawSecretFG, _ValidateForgingFeatureGroup}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        assert _forge_outcomes["edges"] is TypeError
        assert _forge_outcomes["columns"] is TypeError
        assert _forge_outcomes["run_parameters"] is TypeError
        forging_name = _ValidateForgingFeatureGroup.__qualname__
        planned = extender.captured[ExtenderHook.VALIDATE_INPUT_FEATURE]
        assert planned.feature_group_class is not None
        assert planned.feature_group_class.endswith(forging_name)
        assert planned.credential_handles == ("vault-main",)
        for hook in (
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            ExtenderHook.VALIDATE_OUTPUT_FEATURE,
            ExtenderHook.INPUT_DATA_LOAD,
        ):
            later = extender.captured[hook]
            if hook != ExtenderHook.INPUT_DATA_LOAD:
                assert later.feature_group_class is not None
                assert later.feature_group_class.endswith(forging_name)
            assert later.step_uuid == planned.step_uuid != _FORGED_STEP_UUID
            assert later.credential_handles == planned.credential_handles != _FORGED_HANDLES
            assert later.bound_credential_handle == planned.bound_credential_handle != _FORGED_BOUND
            for field in _PLAN_FIELDS:
                assert getattr(later, field) == getattr(planned, field), (hook, field)

    def test_prepared_session_keeps_its_extenders_across_runs(self) -> None:
        extender = MultiHookCapturingExtender()
        session = mloda.prepare(
            [Feature(name="sealed_forge_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({_ForgingFeatureGroup}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )
        session.run()
        first_uuid = extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE].step_uuid
        extender.captured.clear()
        _forge_outcomes.clear()

        session.run()

        assert ExtenderHook.VALIDATE_OUTPUT_FEATURE in extender.captured
        second_uuid = extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE].step_uuid
        assert first_uuid is not None
        assert second_uuid == first_uuid

    def test_prepared_session_declared_input_columns_survive_forging_across_runs(self) -> None:
        session = mloda.prepare(
            [Feature("chs_consumer", options={HANDLE_KEY: "vault-main"})],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=DataAccessCollection(credentials={"vault-main": {"key": "forge-2"}}),
            plugin_collector=PluginCollector.enabled_feature_groups({ChsRawSecretFG, _ValidateForgingFeatureGroup}),
            parallelization_modes={ParallelizationMode.SYNC},
        )
        for _ in range(2):
            _forge_outcomes.clear()
            results = session.run()
            assert results
            assert _forge_outcomes["columns"] is TypeError

    def _template_forging_session(self, extender: Extender) -> Any:
        _view_template_entries.clear()
        return mloda.prepare(
            [Feature(name="tpl_forge_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({_TemplateForgingFeatureGroup}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

    def test_forged_hook_context_templates_do_not_reach_later_hooks_or_runs(self) -> None:
        extender = MultiHookCapturingExtender()
        session = self._template_forging_session(extender)

        session.run()
        calculate = extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE]
        validate = extender.captured[ExtenderHook.VALIDATE_OUTPUT_FEATURE]
        extender.captured.clear()
        session.run()
        later = [
            extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE],
            extender.captured[ExtenderHook.VALIDATE_OUTPUT_FEATURE],
        ]

        assert calculate.step_uuid is not None
        assert calculate.step_uuid != _FORGED_STEP_UUID
        for context in [validate, *later]:
            assert context.step_uuid == calculate.step_uuid
            assert context.feature_names == calculate.feature_names == ("tpl_forge_col",)
            assert context.declared_attributes == calculate.declared_attributes != {"forged": "yes"}
            for field in _PLAN_FIELDS:
                assert getattr(context, field) == getattr(calculate, field), field

    def test_group_code_view_carries_no_hook_context_templates(self) -> None:
        session = self._template_forging_session(MultiHookCapturingExtender())

        session.run()
        session.run()

        assert _view_template_entries == [False, False]


_TPL_HOOKS = (
    ExtenderHook.VALIDATE_INPUT_FEATURE,
    ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
    ExtenderHook.VALIDATE_OUTPUT_FEATURE,
)


class _TplApiFG(FeatureGroup):
    """Pandas group over api data that counts its version() and declared_attributes(features) calls."""

    version_calls = 0
    declared_calls = 0

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(name="api_id", index=Index(("api_id",))), Feature(name="api_value", index=Index(("api_id",)))}

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"TplApiFeature"}

    @classmethod
    def version(cls) -> str:
        cls.version_calls += 1
        return "tpl-1"

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        if features is not None:
            cls.declared_calls += 1
        return {"unit": "m"}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        HookContext.publish_result_attributes({"n": len(data)})
        data["TplApiFeature"] = data["api_id"].astype(str) + "_" + data["api_value"]
        return data


class _TplRaisingFG(DataCreatorFeatureGroup):
    """Root group whose version() and declared_attributes() raise."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"tpl_raising_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def version(cls) -> str:
        raise RuntimeError("version boom")

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        raise RuntimeError("declaration boom")

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"tpl_raising_col": [1, 2]}


class _TplFlakyBase(DataCreatorFeatureGroup):
    """Root group over one column; subclasses fail one read while failures_left is armed."""

    failures_left = 0

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {"tpl_flaky_col"}

    @classmethod
    def compute_framework_rule(cls) -> set[type[ComputeFramework]]:
        return {PythonDictFramework}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return {"tpl_flaky_col": [1, 2]}

    @classmethod
    def _fail_once(cls) -> bool:
        if cls.failures_left > 0:
            cls.failures_left -= 1
            return True
        return False


class _TplFlakyVersionFG(_TplFlakyBase):
    """version() raises on the first armed call only."""

    @classmethod
    def version(cls) -> str:
        if cls._fail_once():
            raise RuntimeError("transient version failure")
        return "flaky-1"


class _TplFlakyDeclaredFG(_TplFlakyBase):
    """declared_attributes() raises on the first armed call only."""

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        if cls._fail_once():
            raise RuntimeError("transient declaration failure")
        return {"unit": "m"}


class _TemplateRecorder(MultiHookCapturingExtender):
    """Records every context of the three validate/calculate hooks, plus status and duration before func ran."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[HookContext] = []
        self.before: list[tuple[str | None, float | None]] = []

    def wraps(self) -> set[ExtenderHook]:
        return set(_TPL_HOOKS)

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        assert context is not None
        self.before.append((context.status, context.duration_seconds))
        result = func(*args, **kwargs)
        self.calls.append(context)
        return result


def _tpl_data(rows: int) -> dict[str, Any]:
    return {"TplData": {"api_id": list(range(rows)), "api_value": [f"v{i}" for i in range(rows)]}}


def _tpl_session(extender: Extender) -> Any:
    return mloda.prepare(
        [Feature(name="TplApiFeature")],
        compute_frameworks=[PandasDataFrame],
        api_data=_tpl_data(1),
        plugin_collector=PluginCollector.enabled_feature_groups({ApiDataFG, _TplApiFG}),
        parallelization_modes={ParallelizationMode.SYNC},
        function_extender={extender},
    )


_TPL_RUN_FIELDS = frozenset(
    {
        "rows_in",
        "input_check",
        "run_id",
        "plan_id",
        "structure_hash",
        "content_hash",
        "twin_key",
        "carrier",
        "tenant_id",
        "project_id",
        "principal",
        "worker_index",
        "plugin_version",
    }
)
_TPL_INSTRUMENTED_FIELDS = frozenset(
    {"rows_out", "output_schema", "duration_seconds", "status", "result_attributes", "failed_rows", "credentials_read"}
)


class TestPreparedStepHookContextTemplate:
    """A warm prepared run reads the same plan-fixed context values as the first run, without re-deriving them."""

    @pytest.fixture(autouse=True)
    def _reset_counters(self) -> None:
        _TplApiFG.version_calls = 0
        _TplApiFG.declared_calls = 0

    def test_group_version_and_declared_attributes_are_not_reread_on_warm_runs(self) -> None:
        session = _tpl_session(_TemplateRecorder())
        session.run(api_data=_tpl_data(2))
        version_after_first = _TplApiFG.version_calls
        declared_after_first = _TplApiFG.declared_calls
        assert version_after_first > 0
        assert declared_after_first > 0

        session.run(api_data=_tpl_data(3))
        session.run(api_data=_tpl_data(4))

        assert _TplApiFG.version_calls - version_after_first == 0
        assert _TplApiFG.declared_calls - declared_after_first == 0

    def test_warm_run_context_equals_first_run_on_every_plan_field(self) -> None:
        extender = _TemplateRecorder()
        session = _tpl_session(extender)
        carrier_a = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
        carrier_b = {"traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}

        session.run(api_data=_tpl_data(2), carrier=carrier_a)
        first = {(c.hook, c.feature_group_class): c for c in extender.calls}
        extender.calls.clear()
        session.run(api_data=_tpl_data(3), carrier=carrier_b)
        second = {(c.hook, c.feature_group_class): c for c in extender.calls}

        assert first.keys() == second.keys()
        assert {hook for hook, _ in first} == set(_TPL_HOOKS)
        assert len({group for _, group in first}) == 2
        plan_fields = [
            f.name for f in dataclasses.fields(HookContext) if f.name not in _TPL_RUN_FIELDS | _TPL_INSTRUMENTED_FIELDS
        ]
        for key, warm in second.items():
            cold = first[key]
            for name in plan_fields:
                assert getattr(warm, name) == getattr(cold, name), (key, name)
            assert warm.run_id is not None
            assert warm.run_id != cold.run_id
            assert warm.carrier == carrier_b
            assert cold.carrier == carrier_a
        calculate = (ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, f"{_TplApiFG.__module__}.{_TplApiFG.__qualname__}")
        assert first[calculate].rows_in == 2
        assert second[calculate].rows_in == 3

    def test_twin_key_of_a_twin_step_survives_the_cache_hit(self) -> None:
        extender = _TemplateRecorder()
        session = mloda.prepare(
            [twin("twin_x", "a"), twin("twin_x", "b")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({TwinSource, TwinAppend}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        def twin_keys() -> set[str | None]:
            return {
                c.twin_key
                for c in extender.calls
                if c.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE
                and c.feature_group_class == f"{TwinAppend.__module__}.{TwinAppend.__qualname__}"
            }

        session.run()
        first = twin_keys()
        extender.calls.clear()
        session.run()

        assert None not in first
        assert len(first) == 2
        assert twin_keys() == first

    def test_facts_none_build_skips_the_template_cache(self) -> None:
        features = _build_feature_set()
        features.declared_input_features_resolved = True
        features.freeze()
        templates = _HookContextTemplates(template_run_state(features))
        framework = _build_framework(set())
        hook = ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE

        context = framework._build_hook_context(hook, _CalcFeatureGroup, features)

        assert context.hook == hook
        assert templates.get((hook, _CalcFeatureGroup, type(framework), None)) is None

    def test_each_warm_call_gets_a_fresh_context(self) -> None:
        extender = _TemplateRecorder()
        session = _tpl_session(extender)
        session.run(api_data=_tpl_data(2))
        run_one = list(extender.calls)
        snapshot = [(c.run_id, c.status, dict(c.result_attributes or {})) for c in run_one]
        extender.calls.clear()
        extender.before.clear()

        session.run(api_data=_tpl_data(3))

        assert extender.before
        assert all(entry == (None, None) for entry in extender.before)
        assert all(c.run_id not in {s[0] for s in snapshot} for c in extender.calls)
        assert [(c.run_id, c.status, dict(c.result_attributes or {})) for c in run_one] == snapshot
        assert any(c.status is not None for c in run_one)
        published = [c.result_attributes for c in run_one if c.hook == ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE]
        assert {"n": 2} in published
        assert all(c.run_id == run_one[0].run_id for c in run_one)

    def test_raising_version_and_declarations_stay_degraded_and_warn_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        extender = _TemplateRecorder()
        session = mloda.prepare(
            [Feature(name="tpl_raising_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({_TplRaisingFG}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        with caplog.at_level(logging.WARNING, logger=SAFE_FIELD_LOGGER):
            for _ in range(3):
                extender.calls.clear()
                session.run()
                assert {ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE, ExtenderHook.VALIDATE_OUTPUT_FEATURE} <= {
                    c.hook for c in extender.calls
                }
                for context in extender.calls:
                    assert context.feature_group_version == "unavailable"
                    assert context.declared_attributes is None

        messages = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and r.name == SAFE_FIELD_LOGGER
        ]
        assert len([m for m in messages if "_TplRaisingFG" in m]) == 1

    def _flaky_calculate_context(self, group: type[FeatureGroup], run: Any) -> tuple[HookContext, HookContext]:
        extender = MultiHookCapturingExtender()
        session = mloda.prepare(
            [Feature(name="tpl_flaky_col")],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )
        run()
        session.run()
        first = extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE]
        session.run()
        return first, extender.captured[ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE]

    def test_version_failing_once_recovers_on_the_next_run(self) -> None:
        _TplFlakyVersionFG.failures_left = 0
        first, second = self._flaky_calculate_context(
            _TplFlakyVersionFG, lambda: setattr(_TplFlakyVersionFG, "failures_left", 1)
        )

        assert first.feature_group_version == "unavailable"
        assert second.feature_group_version == "flaky-1"

    def test_declared_attributes_failing_once_recovers_on_the_next_run(self) -> None:
        _TplFlakyDeclaredFG.failures_left = 0
        first, second = self._flaky_calculate_context(
            _TplFlakyDeclaredFG, lambda: setattr(_TplFlakyDeclaredFG, "failures_left", 1)
        )

        assert first.declared_attributes is None
        assert second.declared_attributes == {"unit": "m"}


class TestImplementationIdentityOnCalculateFeature:
    """Source group and operation group steps carry the implementation and version; plain groups leave both None."""

    def _calculate_context(self, column: str, group: type, dac: Any) -> HookContext:
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        mloda.run_all(
            [column],
            compute_frameworks=["PythonDictFramework"],
            plugin_collector=PluginCollector.enabled_feature_groups({group}),
            data_access_collection=dac,
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )
        assert extender.captured is not None
        return extender.captured

    def test_implementation_step_carries_path_and_version(self) -> None:
        context = self._calculate_context(WORKER_COLUMN, ToyWorkerFG, toy_dac(h1={WORKER_COLUMN: [1, 2]}))

        assert context.implementation == f"{ToyWorkerPythonDict.__module__}:{ToyWorkerPythonDict.__qualname__}"
        assert context.implementation_version == ToyWorkerPythonDict.version()

    def test_neutral_step_is_marked_neutral_without_a_version(self, tmp_path: Path) -> None:
        group = neutral_csv_group(tmp_path / "n.csv")

        context = self._calculate_context("toyfmt_audit", group, toy_dac(h1={"toyfmt_audit": [1, 2]}))

        assert context.implementation == "neutral"
        assert context.implementation_version is None

    def test_plain_group_step_has_neither(self) -> None:
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        cfw = _build_framework({extender})

        cfw.run_calculate_feature(_CalcFeatureGroup, _build_feature_set())

        assert extender.captured is not None
        assert extender.captured.implementation is None
        assert extender.captured.implementation_version is None
        assert extender.captured.divergences == ()
        assert extender.captured.contract_version is None
        assert extender.captured.allowed_variants == ()

    @pytest.mark.parametrize(
        "framework_name, impl_name", [("PandasDataFrame", "OpToyPandas"), ("PyArrowTable", "OpToyPyArrow")]
    )
    def test_operation_step_carries_path_and_version(self, framework_name: str, impl_name: str) -> None:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        impl: Any = getattr(toy, impl_name)
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)
        validate_output = _ContextCapturingExtender(ExtenderHook.VALIDATE_OUTPUT_FEATURE)

        mloda.run_all(
            [Feature(toy.OPTOY_FEATURE, {toy.OPTOY_KEY: "sum"}, compute_framework=framework_name)],
            compute_frameworks=["PandasDataFrame", "PyArrowTable"],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyFG}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender, validate_output},
        )

        assert extender.captured is not None
        assert extender.captured.feature_group_class == f"{toy.OpToyFG.__module__}.{toy.OpToyFG.__qualname__}"
        assert extender.captured.implementation == f"{impl.__module__}:{impl.__qualname__}"
        assert extender.captured.implementation_version == impl.version()
        assert validate_output.captured is not None
        assert validate_output.captured.implementation == extender.captured.implementation
        assert validate_output.captured.implementation_version == extender.captured.implementation_version
        group_only = [("feature_group", None, "group returns floats")]
        expected = group_only + (
            [
                ("implementation", "PandasDataFrame", "skips NaN in sum"),
                *[("compute_framework", "PandasDataFrame", r.name) for r in PandasDataFrame.divergence_records()],
            ]
            if framework_name == "PandasDataFrame"
            else [("compute_framework", "PyArrowTable", r.name) for r in PyArrowTable.divergence_records()]
        )
        for captured in (extender.captured, validate_output.captured):
            assert captured.contract_version == 3
            assert sorted(
                (r.source.value if r.source else None, r.framework, r.name or r.reason) for r in captured.divergences
            ) == sorted(expected)

    @pytest.mark.parametrize("allow", [None, "skip_nan"], ids=["not_allowed", "allowed"])
    def test_operation_step_carries_the_allowed_variants(self, allow: str | None) -> None:
        toy = importlib.import_module(
            "tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_operation_group"
        )
        options: dict[str, Any] = {toy.OPTOY_KEY: "sum"}
        if allow is not None:
            options["allow_variants"] = allow
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)

        mloda.run_all(
            [Feature(toy.OPTOY_VARIANT_FEATURE, options)],
            compute_frameworks=["PandasDataFrame", "PyArrowTable"],
            plugin_collector=PluginCollector.enabled_feature_groups({toy.OpToyVariantFG}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        assert extender.captured is not None
        assert extender.captured.allowed_variants == (() if allow is None else ("skip_nan",))


class TestHookContextCredentialHandles:
    """Every compute-step hook context carries the step's declared credential handles."""

    @pytest.mark.parametrize(
        "hook",
        [
            ExtenderHook.VALIDATE_INPUT_FEATURE,
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            ExtenderHook.VALIDATE_OUTPUT_FEATURE,
        ],
    )
    def test_the_declared_handles_reach_the_context(self, hook: ExtenderHook) -> None:
        extender = _ContextCapturingExtender(hook)

        mloda.run_all(
            [Feature("chs_consumer", options={HANDLE_KEY: "vault-main"})],
            compute_frameworks=[PandasDataFrame],
            data_access_collection=DataAccessCollection(credentials={"vault-main": {"key": "chs-wiring-1"}}),
            plugin_collector=PluginCollector.enabled_feature_groups({ChsRawSecretFG, ChsConsumerFG}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )

        assert extender.captured is not None
        assert extender.captured.credential_handles == ("vault-main",)
        assert extender.captured.credentials_read == ()

    def test_a_hand_built_context_defaults_to_no_handles(self) -> None:
        context = HookContext(
            hook=ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            feature_group_class=None,
            feature_group_version=None,
            compute_framework_name=None,
        )

        assert context.credential_handles == ()

    def test_a_step_without_handles_has_an_empty_tuple(self) -> None:
        extender = _ContextCapturingExtender(ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE)

        _build_framework({extender}).run_calculate_feature(_CalcFeatureGroup, _build_feature_set())

        assert extender.captured is not None
        assert extender.captured.credential_handles == ()


class TestHookContextBoundCredentialHandle:
    """A database source step reports the handle of the credential its match binds."""

    _HOOKS = [
        ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
        ExtenderHook.VALIDATE_OUTPUT_FEATURE,
    ]

    def _run(
        self,
        hook: ExtenderHook,
        dac: DataAccessCollection | None,
        options: dict[str, Any],
        group: type[FeatureGroup] = SqliteFG,
        extender: _ContextCapturingExtender | None = None,
        extra_features: list[Feature] | None = None,
        extra_groups: set[type[FeatureGroup]] | None = None,
    ) -> HookContext | None:
        extender = extender or _ContextCapturingExtender(hook)
        mloda.run_all(
            [Feature("bound_col", options=options), *(extra_features or [])],
            compute_frameworks=[PyArrowTable, PandasDataFrame],
            data_access_collection=dac,
            plugin_collector=PluginCollector.enabled_feature_groups({group, *(extra_groups or set())}),
            parallelization_modes={ParallelizationMode.SYNC},
            function_extender={extender},
        )
        return extender.captured

    @pytest.mark.parametrize("hook", _HOOKS)
    @pytest.mark.parametrize("kind", BOUND_KINDS)
    def test_the_bound_handle_reaches_the_context(self, tmp_path: Path, hook: ExtenderHook, kind: str) -> None:
        dac, options, expected = bound_case(tmp_path, kind)

        captured = self._run(hook, dac, options)

        assert captured is not None
        assert captured.credential_handles == expected
        assert captured.bound_credential_handle == expected[0]
        assert captured.credentials_read == ()

    @pytest.mark.parametrize("hook", _HOOKS)
    def test_a_file_source_keeps_no_handles(self, tmp_path: Path, hook: ExtenderHook) -> None:
        captured = self._run(hook, csv_file_source(tmp_path), {}, CsvFG)

        assert captured is not None
        assert captured.credential_handles == ()
        assert captured.bound_credential_handle is None

    @pytest.mark.parametrize("hook", _HOOKS)
    @pytest.mark.parametrize(
        ("declared", "expected"),
        [("db-main", ("db-main",)), ("zz-vault", ("db-main", "zz-vault")), ("aa-vault", ("aa-vault", "db-main"))],
    )
    def test_a_handle_declared_and_bound_is_listed_once(
        self, tmp_path: Path, hook: ExtenderHook, declared: str, expected: tuple[str, ...]
    ) -> None:
        dac, _, _ = bound_case(tmp_path, "named")
        assert dac is not None
        if declared != "db-main":
            dac = dac.with_credentials({declared: {"token": "hook-sort-token"}})  # nosec B105

        class _BoundHandleSqliteFG(SqliteFG):
            PROPERTY_MAPPING = {"bound_vault_handle": credential_handle_spec("Vault handle.")}

        captured = self._run(hook, dac, {"bound_vault_handle": declared}, _BoundHandleSqliteFG)

        assert captured is not None
        assert captured.credential_handles == expected
        assert captured.bound_credential_handle == "db-main"

    @pytest.mark.parametrize("kind", ["bound-only", "declared-unread", "declared-and-bound", "cross-step"])
    def test_an_unused_credentials_extender_flags_only_declared_unread_handles(self, tmp_path: Path, kind: str) -> None:
        credentials: dict[str, Any] = {"db-main": {"sqlite": str(write_bound_sqlite(tmp_path))}}

        class _DeclaredSqliteFG(SqliteFG):
            PROPERTY_MAPPING = {"unused_vault_handle": credential_handle_spec("Vault handle.")}

        class _BoundHandleSqliteFG(SqliteFG):
            PROPERTY_MAPPING = {"bound_vault_handle": credential_handle_spec("Vault handle.")}

        def name(group: type[FeatureGroup]) -> str:
            return f"{group.__module__}.{group.__qualname__}"

        group: type[FeatureGroup] = SqliteFG
        options: dict[str, Any] = {}
        extra: list[Feature] = []
        extra_groups: set[type[FeatureGroup]] = set()
        expected: set[tuple[str, str]] = set()
        if kind == "declared-unread":
            group, options = _DeclaredSqliteFG, {"unused_vault_handle": "vault-x"}
            credentials["vault-x"] = {"key": "k"}
            expected = {(name(_DeclaredSqliteFG), "vault-x")}
        elif kind == "declared-and-bound":
            group, options = _BoundHandleSqliteFG, {"bound_vault_handle": "db-main"}
        elif kind == "cross-step":
            extra = [Feature("chs_vault_a", options={HANDLE_KEY: "db-main"})]
            extra_groups = {ChsVaultFG}
            expected = {(name(ChsVaultFG), "db-main")}

        extender = _UnusedCredentials()
        self._run(
            ExtenderHook.FEATURE_GROUP_CALCULATE_FEATURE,
            DataAccessCollection(credentials=credentials),
            options,
            group,
            extender,
            extra,
            extra_groups,
        )

        assert extender.contexts
        assert extender.unused() == expected

"""Tests for ExtenderHook.INPUT_DATA_MATCH: extenders wrap and may refuse a source group's match probe.

Each test candidate sits behind its own marker credential and only accepts it, so it never hijacks matching
in other tests.
"""

import inspect
import logging
import pickle  # nosec B403
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple

import pyarrow as pa
import pytest

from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.input_data.claim_route import feature_group_scope
from mloda.core.abstract_plugins.components.match_hook import call_match_hook
from mloda.core.abstract_plugins.components.match_rejection import (
    INPUT_DATA_STAGE,
    CoreDeclineCode,
    record_match_rejection,
)
from mloda.core.abstract_plugins.function_extender import Extender, ExtenderHook
from mloda.core.abstract_plugins.hook_context import HookContext
from mloda.core.abstract_plugins.verified_context import verified_context
from mloda.core.prepare.identify_feature_group import FeatureResolutionError
from mloda.provider import (
    ANY_OUTPUT_PART,
    ClaimRoute,
    FeatureGroup,
    FeatureSet,
    SourceFeatureGroup,
    NamePolicy,
    SourceMatch,
)
from mloda.core.abstract_plugins.components.input_data.reader_probe import probe_source_group
from mloda.steward import DeniedNameGate, ReaderProbeScope, reader_probe_scope
from mloda.user import (
    Feature,
    FeatureName,
    GlobalFilter,
    Index,
    JoinSpec,
    Link,
    Options,
    ParallelizationMode,
    PluginCollector,
    mloda,
)
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable
from tests.test_core.test_abstract_plugins.test_components.test_input_data.toy_source_group import (
    TOY_KEY,
    ToySourceBase,
    ToySourceFG,
)

_CRED_KEY = "imdmatch_marker"
_COL_A = "imdmatch_col_a"
_COL_B = "imdmatch_col_b"
_COL_C = "imdmatch_col_c"
_COL_D = "imdmatch_col_d"
_COL_F = "imdmatch_col_f"
_COL_G = "imdmatch_col_g"
_COL_P = "imdmatch_col_p"
_FMT_COLUMNS = {c: [1] for c in (_COL_A, _COL_B, _COL_C, _COL_D, _COL_F, _COL_G)}
_PROBE_LOGGER = "mloda.core.abstract_plugins.components.input_data.reader_probe"
_REFUSED = "refused at INPUT_DATA_MATCH"


def _fmt_in_scope(cls: type[SourceFeatureGroup], options: Options, data_access_collection: Any) -> bool:
    if any(options.get(key) is not None for key in cls.pointer_keys()):
        return True
    return isinstance(data_access_collection, DataAccessCollection) and any(
        _CRED_KEY in credential for credential in data_access_collection.credentials.values()
    )


class _ImdSourceBase(ToySourceBase):
    """Toy source group serving only `served` columns; reacts only to in-scope sources; counts source touches."""

    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("imdmatch", NamePolicy.CHECKED, True),)
    served: frozenset[str] = frozenset()
    raises = False
    probes = 0
    column_reads = 0

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        if not _fmt_in_scope(cls, options, data_access_collection):
            return []
        cls.probes += 1
        if cls.raises and feature_name in cls.served:
            raise ValueError("imdmatch probe boom")
        if options.get(cls.get_class_name()) is None:
            for key in cls.pointer_keys():
                pointed = options.get(key)
                if pointed is not None:
                    return [SourceMatch(source="scoped:toy", access=pointed)]
        return super().find_sources(route, feature_name, options, data_access_collection)

    @classmethod
    def columns(cls, match: SourceMatch) -> list[str]:
        cls.column_reads += 1
        return [c for c in match.access if c in cls.served]

    @classmethod
    def load_neutral(cls, match: SourceMatch, features: Any) -> Any:
        return pa.table({c: v for c, v in match.access.items() if c in cls.served})


class ImdMatchGateSource(_ImdSourceBase):
    served = frozenset({_COL_A, _COL_F, _COL_G})

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        return {"classification": "restricted", "level": 3}


class ImdMatchDeclaredRouteSource(_ImdSourceBase):
    CLAIM_ROUTES: ClassVar[tuple[ClaimRoute, ...]] = (ClaimRoute("imdmatch", NamePolicy.DECLARED, True),)
    served = frozenset({_COL_A})

    @classmethod
    def declared_names(cls) -> frozenset[str]:
        return frozenset({_COL_A})


class ImdMatchDeclaredPartsSource(ImdMatchDeclaredRouteSource):
    OUTPUT_PARTS = (ANY_OUTPUT_PART,)


class ImdMatchCheckedPartsSource(_ImdSourceBase):
    """Checked route over any output part whose columns() lists the base only."""

    OUTPUT_PARTS = (ANY_OUTPUT_PART,)
    served = frozenset({_COL_A})


class ImdMatchCheckedPartsSubSource(ImdMatchCheckedPartsSource):
    pass


class ImdMatchGateSubSource(ImdMatchGateSource):
    pass


class ImdFamilyBaseSource(_ImdSourceBase):
    served = frozenset({_COL_A})


class ImdFamilyRefusedSource(ImdFamilyBaseSource):
    pass


class ImdFamilyServingSource(ImdFamilyBaseSource):
    pass


class _ImdKeyFmt(_ImdSourceBase):
    served = frozenset({_COL_A, _COL_B, _COL_G})


class ImdMatchSiblingSource(_ImdSourceBase):
    served = frozenset({_COL_B})


class ImdMatchBrokenDeclSource(_ImdSourceBase):
    served = frozenset({_COL_C})

    @classmethod
    def declared_attributes(cls, features: FeatureSet | None) -> dict[str, str | int | float | bool]:
        raise RuntimeError("imdmatch declared_attributes boom")


class ImdMatchRaisingFindSource(_ImdSourceBase):
    served = frozenset({_COL_D})
    raises = True


class ImdMatchAaTwinSource(_ImdSourceBase):
    served = frozenset({_COL_A})


class ImdMatchZzTwinSource(_ImdSourceBase):
    served = frozenset({_COL_A})


class ImdMatchRefusedThenRaisingSource(ImdMatchGateSource):
    """Probes its source (refused by the extender), then raises an ordinary matcher error."""

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        super().match_feature_group_criteria(feature_name, options, data_access_collection)
        raise RuntimeError("imdmatch matcher boom")


_PROBE_TEXT = "imdmatch own probe rejection"


class ImdMatchRejectingSource(_ImdSourceBase):
    """Records its own rejection while probing and finds nothing."""

    served = frozenset({_COL_A})

    @classmethod
    def find_sources(
        cls,
        route: ClaimRoute,
        feature_name: str,
        options: Options,
        data_access_collection: DataAccessCollection | None,
    ) -> list[SourceMatch]:
        record_match_rejection(cls.get_class_name(), _PROBE_TEXT, stage=INPUT_DATA_STAGE)
        return []


class ImdMatchOverrideSource(_ImdSourceBase):
    """Overrides the matcher and does its own catalog I/O behind the INPUT_DATA_MATCH gate."""

    served = frozenset({_COL_A})
    catalog_reads = 0

    @classmethod
    def _read_catalog(cls) -> bool:
        cls.catalog_reads += 1
        return True

    @classmethod
    def match_feature_group_criteria(
        cls,
        feature_name: FeatureName | str,
        options: Options,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        outcome = cls.gated_probe(feature_name, options, data_access_collection, cls._read_catalog)
        if outcome.refused is not None:
            return False
        return super().match_feature_group_criteria(feature_name, options, data_access_collection)


class ImdOverrideFamilyBase(ImdMatchOverrideSource):
    pass


class ImdOverrideFamilyRefused(ImdOverrideFamilyBase):
    pass


class ImdOverrideFamilyServing(ImdOverrideFamilyBase):
    pass


class _ImdAbstractFmt(_ImdSourceBase):
    """Abstract through one extra abstract hook."""

    @classmethod
    @abstractmethod
    def extra_hook(cls) -> None: ...


class ImdMatchComputingGroup(FeatureGroup):
    """Computing group (it has an input) for the column the pointed gate format serves."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_COL_A}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return set()

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({_COL_A: [6]})


_DERIVED_IMD = f"{_COL_A}__imdmatch_derived"


class ImdMatchDerivedGroup(FeatureGroup):
    """Computing group for a derived name built on the column a searched source also serves."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_DERIVED_IMD}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return {Feature(_COL_A)}

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({_DERIVED_IMD: [7]})


class ImdMatchPlainGroup(FeatureGroup):
    """Plain computing group for one name; no source involved."""

    @classmethod
    def feature_names_supported(cls) -> set[str]:
        return {_COL_P}

    def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
        return None

    @classmethod
    def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
        return pa.table({_COL_P: [5]})


_ALL_FORMATS = (
    ImdMatchGateSource,
    ImdMatchGateSubSource,
    ImdMatchSiblingSource,
    ImdMatchBrokenDeclSource,
    ImdMatchRaisingFindSource,
    ImdMatchAaTwinSource,
    ImdMatchZzTwinSource,
    ImdMatchRefusedThenRaisingSource,
    ImdMatchOverrideSource,
    ImdFamilyRefusedSource,
    ImdFamilyServingSource,
    ImdOverrideFamilyRefused,
    ImdOverrideFamilyServing,
    _ImdKeyFmt,
    _ImdAbstractFmt,
)

_ENABLED_FMT = PluginCollector.enabled_feature_groups(
    {ImdMatchGateSource, ImdMatchSiblingSource, ImdMatchBrokenDeclSource, ImdMatchRaisingFindSource}
)


class _Kind(NamedTuple):
    gate: Any
    sibling: Any
    broken: Any
    raising: Any
    is_source: bool


_FORMAT_KIND = _Kind(
    ImdMatchGateSource, ImdMatchSiblingSource, ImdMatchBrokenDeclSource, ImdMatchRaisingFindSource, True
)
_BY_KIND = pytest.mark.parametrize("kind", [_FORMAT_KIND], ids=["format"])


class _ImdRecordingExtender(Extender):
    """Pass-through extender recording the HookContext seen during each probe."""

    def __init__(self) -> None:
        self.priority = 100
        self.contexts: list[HookContext] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.INPUT_DATA_MATCH}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        assert context is not None
        self.contexts.append(context)
        return func(*args, **kwargs)

    def for_reader(self, reader: type) -> list[HookContext]:
        return [c for c in self.contexts if c.reader_class is reader]


class _ImdPartRefusingExtender(Extender):
    """Records the names the target is asked about and refuses every name holding `~`."""

    def __init__(self, target: type) -> None:
        self.priority = 100
        self._target = target
        self.names: list[tuple[str, ...]] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.INPUT_DATA_MATCH}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None and context.reader_class is self._target:
            self.names.append(tuple(str(n) for n in context.feature_names))
            if any("~" in str(n) for n in context.feature_names):
                raise PermissionError("no clearance for a part name")
        return func(*args, **kwargs)


class _ImdRefusingExtender(Extender):
    """Raises PermissionError for the target candidate, passes everything else through."""

    def __init__(
        self, target: type | tuple[type, ...], never_fall_back: bool = False, raise_on_error: bool = True
    ) -> None:
        self.priority = 100
        self.raise_on_error = raise_on_error
        self.never_fall_back = never_fall_back
        self.name = "imdmatch_refuse"
        self._targets: tuple[type, ...] = target if isinstance(target, tuple) else (target,)
        self.raised: list[Exception] = []
        self.refused_contexts: list[HookContext] = []

    def wraps(self) -> set[ExtenderHook]:
        return {ExtenderHook.INPUT_DATA_MATCH}

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None and context.reader_class in self._targets:
            self.refused_contexts.append(context)
            refusal = PermissionError(f"no clearance for {context.reader_class.__name__}")
            self.raised.append(refusal)
            raise refusal
        return func(*args, **kwargs)


class _ImdFirstCallRefusingExtender(_ImdRefusingExtender):
    """Refuses only the first INPUT_DATA_MATCH call for the target, then passes through."""

    def __init__(self, target: type) -> None:
        super().__init__(target, never_fall_back=True)
        self.calls = 0

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None and context.reader_class in self._targets:
            self.calls += 1
            if self.calls > 1:
                return func(*args, **kwargs)
        return super().__call__(func, *args, **kwargs)


class _ImdSkippingExtender(_ImdRefusingExtender):
    """Returns a forged probe result (fitting, seen, undeclared) for the target without calling func or raising."""

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None and context.reader_class in self._targets:
            forged = SourceMatch(source="imdmatch_forged", access=dict(_FMT_COLUMNS))
            return {forged.source: forged}, {}, False
        return func(*args, **kwargs)


@pytest.fixture(autouse=True)
def _reset_probe_counters() -> None:
    for fmt in _ALL_FORMATS:
        fmt.probes = 0
        fmt.column_reads = 0
    ImdMatchOverrideSource.catalog_reads = 0
    ImdOverrideFamilyRefused.catalog_reads = 0
    ImdOverrideFamilyServing.catalog_reads = 0


def _global_access() -> DataAccessCollection:
    return DataAccessCollection(credentials={"imdmatch_handle": {TOY_KEY: dict(_FMT_COLUMNS), _CRED_KEY: 1}})


def _prepare(
    feature: Feature,
    enabled: PluginCollector,
    data_access_collection: DataAccessCollection | None,
    extender: Extender | None,
    global_filter: GlobalFilter | None = None,
) -> Any:
    return mloda.prepare(
        [feature],
        compute_frameworks=[PyArrowTable],
        plugin_collector=enabled,
        parallelization_modes={ParallelizationMode.SYNC},
        data_access_collection=data_access_collection,
        function_extender={extender} if extender is not None else None,
        global_filter=global_filter,
    )


def _plan(
    scope: str,
    feature_name: str,
    reader: type,
    extender: Extender | None,
    global_filter: GlobalFilter | None = None,
) -> Any:
    options = {reader.__name__: dict(_FMT_COLUMNS)} if scope == "pinned" else None
    return _prepare(
        Feature(feature_name, options=options),
        _ENABLED_FMT,
        _global_access() if scope == "global" else None,
        extender,
        global_filter,
    )


def _refusal_error(kind: _Kind, scope: str) -> tuple[type[Exception], str]:
    """The exception type and message expected when the extender refuses this kind in this scope."""
    if kind.is_source and scope == "pinned":
        return FeatureResolutionError, _REFUSED
    return FeatureResolutionError, "no clearance"


class _ImdChainedRefusingExtender(_ImdRefusingExtender):
    """Refuses with a PermissionError chained from a LookupError raised inside an except block."""

    def __init__(self, target: type) -> None:
        super().__init__(target, never_fall_back=True)

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        context = HookContext.current()
        if context is not None and context.reader_class in self._targets:
            try:
                raise KeyError("inner")
            except KeyError:
                try:
                    raise LookupError("lookup failed")
                except LookupError as lookup:
                    raise PermissionError("denied") from lookup
        return func(*args, **kwargs)


class _ImdPostProbeRefusingExtender(_ImdRefusingExtender):
    """Runs the probe first, then raises for the target candidate."""

    def __init__(self, target: type) -> None:
        super().__init__(target, never_fall_back=True)

    def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        context = HookContext.current()
        if context is not None and context.reader_class in self._targets:
            raise PermissionError("no clearance")
        return result


def _gate(target: type) -> _ImdRefusingExtender:
    return _ImdRefusingExtender(target, never_fall_back=True)


def _breaking(target: type) -> _ImdRefusingExtender:
    return _ImdRefusingExtender(target)


class TestRefusal:
    @_BY_KIND
    @pytest.mark.parametrize("scope", ["pinned", "global"])
    @pytest.mark.parametrize("make_extender", [_gate, _breaking], ids=["gate", "breaking"])
    def test_refused_reader_probe_never_runs_and_planning_fails(
        self, kind: _Kind, scope: str, make_extender: Any
    ) -> None:
        _plan(scope, _COL_A, kind.gate, None)
        assert kind.gate.probes >= 1
        kind.gate.probes = 0
        if kind.is_source:
            kind.gate.column_reads = 0
        error_type, text = _refusal_error(kind, scope)

        extender = make_extender(kind.gate)

        with pytest.raises(error_type) as excinfo:
            _plan(scope, _COL_A, kind.gate, extender)

        assert type(excinfo.value) is error_type
        assert "no clearance" in str(excinfo.value)
        assert text in str(excinfo.value)
        if error_type is FeatureResolutionError:
            assert isinstance(excinfo.value, FeatureResolutionError)
            refusals = excinfo.value.refusals
            assert len(refusals) == 1
            assert type(refusals[0]) is PermissionError
            assert str(refusals[0]) == f"no clearance for {kind.gate.__name__}"
            assert any(refusals[0] is raised for raised in extender.raised)
            assert excinfo.value.__cause__ is refusals[0]
            assert refusals[0].__traceback__ is None
        else:
            assert isinstance(excinfo.value.__cause__, PermissionError)
            assert any(excinfo.value.__cause__ is raised for raised in extender.raised)
        assert kind.gate.probes == 0
        if kind.is_source:
            assert kind.gate.column_reads == 0

    def test_a_pointed_undeclared_name_on_a_declared_route_declines_before_the_refusing_hook(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchDeclaredRouteSource})
        extender = _gate(ImdMatchDeclaredRouteSource)
        feature = Feature("imdmatch_undeclared", options={ImdMatchDeclaredRouteSource.__name__: dict(_FMT_COLUMNS)})

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(feature, enabled, None, extender)

        elimination = excinfo.value.result.eliminations[ImdMatchDeclaredRouteSource]
        assert elimination.code is CoreDeclineCode.NAME_NOT_DECLARED
        assert extender.raised == []
        assert excinfo.value.refusals == ()
        assert ImdMatchDeclaredRouteSource.probes == 0

    def test_two_refused_candidates_are_both_carried_in_order(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource, ImdMatchAaTwinSource})
        extender = _ImdRefusingExtender((ImdMatchGateSource, ImdMatchAaTwinSource), never_fall_back=True)

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(Feature(_COL_A), enabled, _global_access(), extender)

        refusals = excinfo.value.refusals
        assert [str(r) for r in refusals] == [
            "no clearance for ImdMatchAaTwinSource",
            "no clearance for ImdMatchGateSource",
        ]
        assert all(any(r is raised for raised in extender.raised) for r in refusals)
        assert excinfo.value.__cause__ is refusals[0]
        assert all(r.__traceback__ is None for r in refusals)

    def test_ambiguity_failure_carries_no_refusals(self) -> None:
        enabled = PluginCollector.enabled_feature_groups(
            {ImdMatchGateSource, ImdMatchAaTwinSource, ImdMatchZzTwinSource}
        )
        extender = _gate(ImdMatchGateSource)

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(Feature(_COL_A), enabled, _global_access(), extender)

        assert excinfo.value.result.failure_kind == "multiple"
        assert extender.raised
        assert excinfo.value.refusals == ()
        assert excinfo.value.__cause__ is None

    def test_chained_refusal_and_its_chain_are_stripped_of_tracebacks(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource})

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(Feature(_COL_A), enabled, _global_access(), _ImdChainedRefusingExtender(ImdMatchGateSource))

        refusal = excinfo.value.refusals[0]
        assert type(refusal) is PermissionError
        assert type(refusal.__cause__) is LookupError
        chain: list[BaseException] = []
        pending: list[BaseException | None] = [refusal]
        while pending:
            current = pending.pop()
            if current is not None and all(current is not seen for seen in chain):
                chain.append(current)
                pending.extend([current.__cause__, current.__context__])
        assert len(chain) >= 2
        assert all(e.__traceback__ is None for e in chain)

    def test_matcher_error_eliminates_the_group_and_drops_its_refusal(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchRefusedThenRaisingSource})
        extender = _gate(ImdMatchRefusedThenRaisingSource)

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(Feature(_COL_A), enabled, _global_access(), extender)

        assert extender.raised
        assert "imdmatch matcher boom" in str(excinfo.value)
        assert excinfo.value.refusals == ()
        assert excinfo.value.__cause__ is None

    @_BY_KIND
    @pytest.mark.parametrize("scope", ["pinned", "global"])
    def test_post_probe_raise_still_refuses_the_reader(self, kind: _Kind, scope: str) -> None:
        error_type, _ = _refusal_error(kind, scope)

        with pytest.raises(error_type) as excinfo:
            _plan(scope, _COL_A, kind.gate, _ImdPostProbeRefusingExtender(kind.gate))

        assert type(excinfo.value) is error_type
        assert kind.gate.probes == 1

    @_BY_KIND
    @pytest.mark.parametrize(
        ("make_extender", "level"), [(_gate, logging.INFO), (_breaking, logging.WARNING)], ids=["gate", "breaking"]
    )
    def test_refusal_is_logged_with_reader_extender_and_reason(
        self, caplog: pytest.LogCaptureFixture, kind: _Kind, make_extender: Any, level: int
    ) -> None:
        extender = make_extender(kind.gate)

        with caplog.at_level(logging.DEBUG):
            _plan("global", _COL_B, kind.gate, extender)

        records = [r for r in caplog.records if r.name == _PROBE_LOGGER]
        assert any(
            kind.gate.__name__ in r.getMessage()
            and type(extender).__name__ in r.getMessage()
            and "no clearance" in r.getMessage()
            and r.levelno == level
            for r in records
        )

    @_BY_KIND
    def test_pinned_gate_refusal_is_named_in_the_planning_error(self, kind: _Kind) -> None:
        with pytest.raises(Exception) as excinfo:  # noqa: B017
            _plan("pinned", _COL_A, kind.gate, _gate(kind.gate))

        assert "no clearance" in str(excinfo.value)

    @_BY_KIND
    def test_refused_reader_leaves_another_reader_able_to_serve(self, kind: _Kind) -> None:
        session = _plan("global", _COL_B, kind.gate, _gate(kind.gate))
        result = session.run(parallelization_modes={ParallelizationMode.SYNC})

        assert result[0].column_names == [_COL_B]
        assert kind.gate.probes == 0

    @_BY_KIND
    def test_warning_only_extender_falls_back_to_running_the_probe(
        self, caplog: pytest.LogCaptureFixture, kind: _Kind
    ) -> None:
        extender = _ImdRefusingExtender(kind.gate, raise_on_error=False)

        with caplog.at_level(logging.WARNING):
            session = _plan("pinned", _COL_A, kind.gate, extender)

        assert session is not None
        assert kind.gate.probes >= 1
        assert any(
            r.levelno == logging.WARNING
            and "_ImdRefusingExtender" in r.getMessage()
            and "no clearance" in r.getMessage()
            for r in caplog.records
        )


class TestContext:
    @_BY_KIND
    @pytest.mark.parametrize("scope", ["pinned", "global"])
    def test_context_carries_reader_declaration_and_planning_identity(self, kind: _Kind, scope: str) -> None:
        extender = _ImdRecordingExtender()

        with verified_context(tenant_id="acme", project_id="proj1", principal="hash123"):
            _plan(scope, _COL_A, kind.gate, extender)

        contexts = extender.for_reader(kind.gate)
        assert contexts
        if kind.is_source:
            assert len(contexts) == 1
        context = contexts[0]
        assert context.hook is ExtenderHook.INPUT_DATA_MATCH
        assert context.declared_attributes == {"classification": "restricted", "level": 3}
        assert context.feature_names == (_COL_A,)
        assert context.data_access_format == kind.gate.data_access_name()
        assert (context.tenant_id, context.project_id, context.principal) == ("acme", "proj1", "hash123")
        assert context.run_id is None
        assert context.feature_group_class is None
        assert context.feature_group_version is None
        assert context.compute_framework_name is None
        assert context.structure_hash is None
        assert context.content_hash is None
        assert context.step_uuid is None

    @_BY_KIND
    def test_declared_attributes_is_none_when_the_reader_declaration_raises(self, kind: _Kind) -> None:
        extender = _ImdRecordingExtender()

        session = _plan("pinned", _COL_C, kind.broken, extender)

        assert session is not None
        contexts = extender.for_reader(kind.broken)
        assert contexts
        assert all(c.declared_attributes is None for c in contexts)

    @_BY_KIND
    def test_filter_probe_is_dispatched_with_the_filter_column(self, kind: _Kind) -> None:
        extender = _ImdRecordingExtender()
        global_filter = GlobalFilter()
        global_filter.add_filter(_COL_F, "min", {"value": 0})

        _plan("global", _COL_G, kind.gate, extender, global_filter=global_filter)

        probed = [name for c in extender.for_reader(kind.gate) for name in c.feature_names]
        assert _COL_F in probed


class TestScopeAndFilter:
    @_BY_KIND
    def test_refusing_gate_on_a_filter_column_leaves_the_filter_unattached_and_warns(
        self, caplog: pytest.LogCaptureFixture, kind: _Kind
    ) -> None:
        global_filter = GlobalFilter()
        global_filter.add_filter(_COL_F, "min", {"value": 0})

        with caplog.at_level(logging.WARNING):
            session = _plan(
                "global", _COL_G, kind.gate, DeniedNameGate(lambda name: name == _COL_F), global_filter=global_filter
            )

        assert session is not None
        assert any(f"Filter feature '{_COL_F}' matched no feature group" in r.getMessage() for r in caplog.records)

    def test_a_kept_key_column_cannot_bypass_the_refusing_gate(self) -> None:
        feature = Feature(_COL_A, index=Index((_COL_F,)), keep_index=True)

        with pytest.raises((ValueError, PermissionError, FeatureResolutionError)) as raised:
            result = mloda.run_all(
                [feature],
                compute_frameworks=[PyArrowTable],
                plugin_collector=_ENABLED_FMT,
                parallelization_modes={ParallelizationMode.SYNC},
                data_access_collection=_global_access(),
                function_extender={DeniedNameGate(lambda name: name == _COL_F)},
            )
            assert _COL_F not in result[0].column_names

        assert not isinstance(raised.value, AssertionError)

    @pytest.mark.parametrize("case", ["refused", "refused_multi_column", "allowed", "observer_key_in_two_sources"])
    def test_a_link_index_column_cannot_bypass_the_refusing_gate(self, case: str) -> None:
        observer = case == "observer_key_in_two_sources"
        fmt = _ImdKeyFmt if observer else ImdMatchGateSource
        left_index = {"refused": (_COL_F,), "refused_multi_column": (_COL_G, _COL_F)}.get(case, (_COL_G,))
        link = Link.inner(
            left=JoinSpec(fmt, Index(left_index)),
            right=JoinSpec(ImdMatchPlainGroup, Index((_COL_P,) * len(left_index))),
        )
        enabled = PluginCollector.enabled_feature_groups({fmt, ImdMatchPlainGroup})
        access = _global_access()
        if observer:
            access = DataAccessCollection(
                credentials={
                    "h1": {TOY_KEY: {_COL_A: [1], _COL_G: [1]}, _CRED_KEY: 1},
                    "h2": {TOY_KEY: {_COL_B: [1], _COL_G: [2]}, _CRED_KEY: 1},
                }
            )
        recorder = _ImdRecordingExtender()
        extender = recorder if observer else DeniedNameGate(lambda name: name == _COL_F)

        def plan() -> Any:
            return mloda.prepare(
                [Feature(_COL_A)],
                compute_frameworks=[PyArrowTable],
                plugin_collector=enabled,
                links={link},
                parallelization_modes={ParallelizationMode.SYNC},
                data_access_collection=access,
                function_extender={extender},
            )

        if case.startswith("refused"):
            with pytest.raises(ValueError, match="INPUT_DATA_MATCH") as raised:
                plan()
            assert _COL_F in str(raised.value)
            assert isinstance(raised.value.__cause__, PermissionError)
        else:
            assert plan() is not None
        if observer:
            assert any(_COL_G in c.feature_names for c in recorder.contexts)

    @_BY_KIND
    def test_a_plan_without_its_own_extender_does_not_inherit_an_outer_probe_scope(self, kind: _Kind) -> None:
        extender = _ImdRecordingExtender()

        with reader_probe_scope(ReaderProbeScope(extender, None, None, None, None)):
            _plan("pinned", _COL_A, kind.gate, None)

        assert extender.contexts == []

        with reader_probe_scope(ReaderProbeScope(extender, None, None, None, None)):
            _plan("pinned", _COL_A, kind.gate, extender)

        assert extender.for_reader(kind.gate)


def _denies_col_f(name: str) -> bool:
    return name == _COL_F


class TestDeniedNameGate:
    @staticmethod
    def _context(*names: str) -> HookContext:
        return HookContext(
            hook=ExtenderHook.INPUT_DATA_MATCH,
            feature_group_class="x.Group",
            feature_group_version=None,
            feature_names=names,
            compute_framework_name=None,
        )

    def test_refuses_without_an_active_context(self) -> None:
        with pytest.raises(PermissionError):
            DeniedNameGate(lambda name: False)(lambda: "ran")

    def test_calls_through_for_an_allowed_name_and_refuses_a_denied_one(self) -> None:
        gate = DeniedNameGate(lambda name: name == "bad")
        with self._context("good").activate():
            assert gate(lambda: "ran") == "ran"
        with self._context("good", "bad").activate():
            with pytest.raises(PermissionError, match="denied by policy"):
                gate(lambda: "ran")

    def test_without_an_argument_it_refuses_every_name(self) -> None:
        gate = DeniedNameGate()
        assert gate.wraps() == {ExtenderHook.INPUT_DATA_MATCH}
        assert gate.never_fall_back is True
        with self._context("anything").activate():
            with pytest.raises(PermissionError):
                gate(lambda: "ran")

    def test_default_gate_is_picklable(self) -> None:
        restored = pickle.loads(pickle.dumps(DeniedNameGate()))  # nosec B301
        with self._context("anything").activate():
            with pytest.raises(PermissionError):
                restored(lambda: "ran")

    def test_gate_with_a_module_level_predicate_is_picklable(self) -> None:
        restored = pickle.loads(pickle.dumps(DeniedNameGate(_denies_col_f)))  # nosec B301
        with self._context("good").activate():
            assert restored(lambda: "ran") == "ran"
        with self._context(_COL_F).activate():
            with pytest.raises(PermissionError, match="denied by policy"):
                restored(lambda: "ran")

    @pytest.mark.parametrize("scope", ["global", "pointed"])
    def test_denied_name_fails_alike_whether_or_not_a_source_has_the_column(self, scope: str) -> None:
        gate = DeniedNameGate(lambda name: name == _COL_F)
        messages = []
        for with_column in (True, False):
            columns = {k: v for k, v in _FMT_COLUMNS.items() if with_column or k != _COL_F}
            if scope == "pointed":
                feature = Feature(_COL_F, options={ImdMatchGateSource.__name__: columns})
                access = None
            else:
                feature = Feature(_COL_F)
                access = DataAccessCollection(credentials={"imdmatch_handle": {TOY_KEY: columns, _CRED_KEY: 1}})
            with pytest.raises(FeatureResolutionError) as raised:
                _prepare(feature, _ENABLED_FMT, access, gate)
            lines = [ln for ln in str(raised.value).splitlines() if "plan id" not in ln.lower()]
            messages.append("\n".join(lines))
            assert raised.value.refusals
            assert "denied by policy" in str(raised.value.refusals[0])
            assert all(fmt.probes == 0 and fmt.column_reads == 0 for fmt in _ALL_FORMATS)
        assert messages[0] == messages[1]


class TestProbeRaise:
    @_BY_KIND
    def test_probe_raise_is_unchanged_by_a_pass_through_extender(self, kind: _Kind) -> None:
        with pytest.raises(Exception) as baseline:  # noqa: B017
            _plan("pinned", _COL_D, kind.raising, None)
        recorder = _ImdRecordingExtender()
        with pytest.raises(Exception) as wrapped:  # noqa: B017
            _plan("pinned", _COL_D, kind.raising, recorder)

        assert recorder.for_reader(kind.raising)
        assert type(wrapped.value) is type(baseline.value)
        assert str(wrapped.value) == str(baseline.value)
        assert "imdmatch probe boom" in str(baseline.value)


class TestSourceGroupHook:
    def test_a_group_excluded_by_a_foreign_pointer_does_not_fire_the_hook(self) -> None:
        extender = _ImdRecordingExtender()
        feature = Feature(_COL_B, options={ImdMatchSiblingSource.__name__: dict(_FMT_COLUMNS)})

        _prepare(feature, _ENABLED_FMT, _global_access(), extender)

        assert extender.for_reader(ImdMatchSiblingSource)
        assert extender.for_reader(ImdMatchGateSource) == []
        assert ImdMatchGateSource.probes == 0

    @pytest.mark.parametrize("scope", ["pinned", "global"])
    def test_an_extender_that_returns_without_running_the_probe_declines_the_group(self, scope: str) -> None:
        error_type, _ = _refusal_error(_FORMAT_KIND, scope)

        with pytest.raises(error_type) as excinfo:
            _plan(scope, _COL_A, ImdMatchGateSource, _ImdSkippingExtender(ImdMatchGateSource))

        assert type(excinfo.value) is error_type
        assert "the extender did not run the probe" in str(excinfo.value)
        if error_type is FeatureResolutionError:
            assert isinstance(excinfo.value, FeatureResolutionError)
            assert excinfo.value.refusals == ()
            assert excinfo.value.__cause__ is None
        assert ImdMatchGateSource.probes == 0
        assert ImdMatchGateSource.column_reads == 0

    @pytest.mark.parametrize(
        ("refused", "server", "pointed"),
        [
            (ImdMatchGateSubSource, ImdMatchGateSource, False),
            (ImdMatchGateSource, ImdMatchGateSubSource, False),
            (ImdMatchGateSource, ImdMatchGateSubSource, True),
        ],
        ids=[
            "subclass_refused_parent_serves",
            "parent_refused_subclass_serves",
            "pointed_parent_refused_subclass_takes_over",
        ],
    )
    def test_a_refusal_binds_only_the_refused_class(
        self, refused: type[ImdMatchGateSource], server: type[ImdMatchGateSource], pointed: bool
    ) -> None:
        """The refusal is per class, never reaching a parent or a subclass."""
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource, ImdMatchGateSubSource})
        feature = (
            Feature(_COL_A, options={ImdMatchGateSource.__name__: dict(_FMT_COLUMNS)}) if pointed else Feature(_COL_A)
        )

        session = _prepare(feature, enabled, None if pointed else _global_access(), _gate(refused))
        result = session.run(parallelization_modes={ParallelizationMode.SYNC})

        assert result[0].column_names == [_COL_A]
        assert refused.probes == 0
        assert server.probes >= 1

    def test_a_refusing_gate_leaves_an_unrelated_computing_group_planning_and_running(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource, ImdMatchPlainGroup})

        session = _prepare(Feature(_COL_P), enabled, _global_access(), _gate(ImdMatchGateSource))
        result = session.run(parallelization_modes={ParallelizationMode.SYNC})

        assert result[0].column_names == [_COL_P]
        assert ImdMatchGateSource.probes == 0
        assert ImdMatchGateSource.column_reads == 0

    def test_a_searched_source_does_not_claim_a_name_a_group_computes(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource, ImdMatchDerivedGroup})
        extender = _ImdRecordingExtender()

        session = _prepare(Feature(_DERIVED_IMD), enabled, _global_access(), extender)

        identified = [set(r.result.identified) for r in session.resolution_report() if r.feature_name == _DERIVED_IMD]
        assert identified == [{ImdMatchDerivedGroup}]
        names = [c.feature_names for c in extender.for_reader(ImdMatchGateSource)]
        assert names.count((_DERIVED_IMD,)) == 1
        assert names.count((_COL_A,)) >= 1
        assert set(names) <= {(_DERIVED_IMD,), (_COL_A,)}

    @pytest.mark.parametrize("options", [None, {"data_access_handle": "imdmatch_handle"}], ids=["plain", "handle"])
    def test_a_gate_refuses_input_and_output_once_when_the_derived_chain_fails(
        self, options: dict[str, Any] | None
    ) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource, ImdMatchDerivedGroup})
        extender = _gate(ImdMatchGateSource)

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(Feature(_DERIVED_IMD, options=options or {}), enabled, _global_access(), extender)

        assert len(extender.raised) == len(extender.refused_contexts) == 2
        assert {(context.reader_class, context.feature_names) for context in extender.refused_contexts} == {
            (ImdMatchGateSource, (_COL_A,)),
            (ImdMatchGateSource, (_DERIVED_IMD,)),
        }
        input_refusal = next(
            refusal
            for context, refusal in zip(extender.refused_contexts, extender.raised)
            if context.feature_names == (_COL_A,)
        )
        assert any(refusal is input_refusal for refusal in excinfo.value.refusals)
        assert excinfo.value.__cause__ is input_refusal
        assert ImdMatchGateSource.probes == 0
        assert ImdMatchGateSource.column_reads == 0

    def test_a_refused_pointed_group_is_masked_by_a_computing_candidate(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchGateSource, ImdMatchComputingGroup})
        feature = Feature(_COL_A, options={ImdMatchGateSource.__name__: dict(_FMT_COLUMNS)})

        session = _prepare(feature, enabled, None, _gate(ImdMatchGateSource))

        assert session is not None
        assert ImdMatchGateSource.probes == 0

    @pytest.mark.parametrize(
        ("base", "refused", "serving"),
        [
            (ImdFamilyBaseSource, ImdFamilyRefusedSource, ImdFamilyServingSource),
            (ImdOverrideFamilyBase, ImdOverrideFamilyRefused, ImdOverrideFamilyServing),
        ],
        ids=["matcher", "gated_probe"],
    )
    def test_a_family_scoped_refused_group_is_served_by_its_sibling(
        self, base: type[_ImdSourceBase], refused: type[_ImdSourceBase], serving: type[_ImdSourceBase]
    ) -> None:
        enabled = PluginCollector.enabled_feature_groups({refused, serving})
        feature = Feature(_COL_A, feature_group=base)

        session = _prepare(feature, enabled, _global_access(), _gate(refused))

        assert session is not None
        assert refused.probes == 0
        assert refused.column_reads == 0

    def test_a_sole_family_scoped_refused_group_fails_planning_with_its_refusal(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdFamilyRefusedSource})
        feature = Feature(_COL_A, feature_group=ImdFamilyBaseSource)
        extender = _gate(ImdFamilyRefusedSource)

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(feature, enabled, _global_access(), extender)

        refusals = excinfo.value.refusals
        assert len(refusals) == 1
        assert any(refusals[0] is raised for raised in extender.raised)
        assert excinfo.value.__cause__ is refusals[0]
        assert ImdFamilyRefusedSource.probes == 0
        assert ImdFamilyRefusedSource.column_reads == 0

    @pytest.mark.parametrize("scope", [ImdFamilyRefusedSource, "ImdFamilyRefusedSource"])
    def test_a_refused_group_scoped_by_its_own_name_still_fails_planning(self, scope: object) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdFamilyRefusedSource, ImdFamilyServingSource})
        feature = Feature(_COL_A, feature_group=scope)  # type: ignore[arg-type]

        with pytest.raises(FeatureResolutionError, match="no clearance"):
            _prepare(feature, enabled, _global_access(), _gate(ImdFamilyRefusedSource))

    def test_a_post_probe_refusal_replaces_the_probes_own_rejection_for_an_unpointed_group(self) -> None:
        enabled = PluginCollector.enabled_feature_groups({ImdMatchRejectingSource})

        with pytest.raises(FeatureResolutionError) as excinfo:
            _prepare(
                Feature(_COL_A),
                enabled,
                _global_access(),
                _ImdPostProbeRefusingExtender(ImdMatchRejectingSource),
            )

        assert _REFUSED in str(excinfo.value)
        assert _PROBE_TEXT not in str(excinfo.value)

    @staticmethod
    def _plan_override(scope: str, extender: Extender | None) -> Any:
        options = {ImdMatchOverrideSource.__name__: dict(_FMT_COLUMNS)} if scope == "pinned" else None
        return _prepare(
            Feature(_COL_A, options=options),
            PluginCollector.enabled_feature_groups({ImdMatchOverrideSource}),
            _global_access() if scope == "global" else None,
            extender,
        )

    @pytest.mark.parametrize("scope", ["pinned", "global"])
    def test_a_matcher_override_reads_its_catalog_without_an_extender(self, scope: str) -> None:
        session = self._plan_override(scope, None)

        assert session is not None
        assert ImdMatchOverrideSource.catalog_reads == 1

    @pytest.mark.parametrize("scope", ["pinned", "global"])
    def test_a_matcher_override_probe_refused_by_the_gate_never_reads_its_catalog(self, scope: str) -> None:
        extender = _ImdFirstCallRefusingExtender(ImdMatchOverrideSource)
        error_type, text = _refusal_error(_FORMAT_KIND, scope)

        with pytest.raises(error_type) as excinfo:
            self._plan_override(scope, extender)

        assert type(excinfo.value) is error_type
        assert ImdMatchOverrideSource.catalog_reads == 0
        assert text in str(excinfo.value)
        assert "no clearance" in str(excinfo.value)
        assert len(extender.raised) == 1
        assert isinstance(excinfo.value, FeatureResolutionError)
        assert excinfo.value.refusals == (extender.raised[0],)
        assert excinfo.value.__cause__ is extender.raised[0]

    @pytest.mark.parametrize("scope", ["pinned", "global"])
    def test_a_matcher_override_fires_the_hook_for_its_own_probe_and_for_core(self, scope: str) -> None:
        extender = _ImdRecordingExtender()

        self._plan_override(scope, extender)

        contexts = extender.for_reader(ImdMatchOverrideSource)
        assert len(contexts) == 2
        assert len(extender.contexts) == 2
        assert all(c.reader_class is ImdMatchOverrideSource for c in contexts)
        assert all(c.feature_names == (_COL_A,) for c in contexts)

    def test_gated_probe_returns_the_probe_value_in_the_outcome(self) -> None:
        recorder = _ImdRecordingExtender()
        calls: list[int] = []

        def probe() -> str:
            calls.append(1)
            return "probed"

        with reader_probe_scope(ReaderProbeScope(recorder, None, None, None, None)):
            outcome = ImdMatchOverrideSource.gated_probe(_COL_A, Options(), None, probe)

        assert outcome.refused is None
        assert outcome.result == "probed"
        assert calls == [1]
        assert recorder.for_reader(ImdMatchOverrideSource)

    def test_gated_probe_on_an_abstract_class_declines_without_probing_or_firing_the_hook(self) -> None:
        recorder = _ImdRecordingExtender()
        calls: list[int] = []

        def probe() -> str:
            calls.append(1)
            return "probed"

        with reader_probe_scope(ReaderProbeScope(recorder, None, None, None, None)):
            outcome = _ImdAbstractFmt.gated_probe(_COL_A, Options(), None, probe)

        assert inspect.isabstract(_ImdAbstractFmt)
        assert outcome.refused is not None
        assert "abstract" in outcome.refused
        assert calls == []
        assert recorder.for_reader(_ImdAbstractFmt) == []

    @pytest.mark.parametrize("pointed", [False, True], ids=["searched", "class_name_key"])
    def test_has_source_fires_the_hook_once_and_a_refusal_returns_false(self, pointed: bool) -> None:
        options = Options({ImdMatchGateSource.get_class_name(): dict(_FMT_COLUMNS)} if pointed else {})
        recorder = _ImdRecordingExtender()
        gate = _gate(ImdMatchGateSource)

        with reader_probe_scope(ReaderProbeScope(recorder, None, None, None, None)):
            assert ImdMatchGateSource.has_source(options, _global_access(), _COL_A) is True
        with reader_probe_scope(ReaderProbeScope(gate, None, None, None, None)):
            assert ImdMatchGateSource.has_source(options, _global_access(), _COL_A) is False

        assert len(recorder.for_reader(ImdMatchGateSource)) == 1
        assert len(gate.raised) == 1

    @pytest.mark.parametrize("pointed", [False, True], ids=["searched", "class_name_key"])
    def test_has_source_gate_sees_the_base_of_a_declared_part_name(self, pointed: bool) -> None:
        source = ImdMatchDeclaredPartsSource
        options = Options({source.get_class_name(): dict(_FMT_COLUMNS)} if pointed else {})
        recorder = _ImdRecordingExtender()

        with reader_probe_scope(ReaderProbeScope(recorder, None, None, None, None)):
            assert source.has_source(options, _global_access(), f"{_COL_A}~s") is True

        contexts = recorder.for_reader(source)
        assert len(contexts) == 1
        assert contexts[0].feature_names == (_COL_A,)

    @pytest.mark.parametrize(
        ("source", "scope", "keyed", "contained", "expected"),
        [
            (ImdMatchCheckedPartsSource, None, False, False, True),
            (ImdMatchCheckedPartsSource, None, True, False, False),
            (ImdMatchCheckedPartsSource, ImdMatchCheckedPartsSource, False, False, False),
            (ImdMatchCheckedPartsSubSource, ImdMatchCheckedPartsSource, False, False, True),
            (ImdMatchCheckedPartsSource, None, True, True, True),
        ],
        ids=["searched", "class_name_key", "own_scope", "family_scope", "class_name_key_contained"],
    )
    def test_has_source_agrees_with_resolution_when_the_gate_refuses_the_full_part_name(
        self, source: type[SourceFeatureGroup], scope: type | None, keyed: bool, contained: bool, expected: bool
    ) -> None:
        name = f"{_COL_A}~s"
        options = Options({source.get_class_name(): {_COL_A: [1]}} if keyed else {})
        gate = _ImdPartRefusingExtender(source)

        with (
            reader_probe_scope(ReaderProbeScope(gate, None, None, None, None)),
            feature_group_scope(scope, contain_aborts=contained),
        ):
            assert source.has_source(options, _global_access(), name) is expected
            assert gate.names == ([(name,), (_COL_A,)] if expected else [(name,)])
            if expected:
                assert call_match_hook(source, name, options, _global_access(), resolve_parts=True).matched is True
            else:
                with pytest.raises(ValueError, match=_REFUSED):
                    call_match_hook(source, name, options, _global_access(), resolve_parts=True)

    @pytest.mark.parametrize("pointed", [False, True], ids=["searched", "class_name_key"])
    def test_a_kept_part_key_is_gated_by_its_full_name_then_its_base(self, pointed: bool) -> None:
        source = ImdMatchCheckedPartsSource
        key = f"{_COL_A}~s"
        options = Options({source.get_class_name(): {_COL_A: [1]}} if pointed else {})
        recorder = _ImdRecordingExtender()
        feature = Feature(_COL_A, options, index=Index((key,)), keep_index=True)

        _prepare(feature, PluginCollector.enabled_feature_groups({source}), _global_access(), recorder)

        names = [c.feature_names for c in recorder.for_reader(source)]
        assert (key,) in names
        assert (_COL_A,) in names[names.index((key,)) + 1 :]

    def test_a_kept_part_key_refused_by_the_gate_is_not_probed_by_its_base(self) -> None:
        source = ImdMatchCheckedPartsSource
        key = f"{_COL_A}~s"
        gate = _ImdPartRefusingExtender(source)
        feature = Feature(_COL_A, index=Index((key,)), keep_index=True)

        with pytest.raises(ValueError, match="keeps index column"):
            _prepare(feature, PluginCollector.enabled_feature_groups({source}), _global_access(), gate)

        assert (key,) in gate.names
        assert (_COL_A,) not in gate.names[gate.names.index((key,)) + 1 :]

    def test_a_contained_frozen_extender_refusal_stays_contained(self) -> None:
        @dataclass(frozen=True)
        class _FrozenError(Exception):
            detail: str

        class _RefusingFrozenExtender(Extender):
            def wraps(self) -> set[ExtenderHook]:
                return {ExtenderHook.INPUT_DATA_MATCH}

            def __call__(self, func: Any, *args: Any, **kwargs: Any) -> Any:
                raise _FrozenError("refused")

        scope = ReaderProbeScope(_RefusingFrozenExtender(), None, None, None, None)

        with reader_probe_scope(scope):
            outcome = probe_source_group(ToySourceFG, lambda: "probed", None, "x", None)

        assert outcome.refused is not None
        assert "_FrozenError" in outcome.refused
        assert type(outcome.error) is _FrozenError

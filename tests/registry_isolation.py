"""Shared registry-isolation helper (#845) over FeatureGroup, BaseTransformer, Implementation, ComputeFramework, Extender.

A subclass defined inside a test sits in a reference cycle, so it stays in ``root.__subclasses__()`` until
cyclic GC runs and a later test on the same worker trips over it. A creation log replaces per-test tree walks.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import pkgutil
import sys
import types
import weakref
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generic, TypeVar

from mloda.core.abstract_plugins.components.framework_transformer.base_transformer import BaseTransformer
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import FeatureChainParser
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser_mixin import FeatureChainParserMixin
from mloda.core.abstract_plugins.components.property_spec import PropertySpec
from mloda.core.abstract_plugins.components.utils import get_all_subclasses, is_nominal_subclass
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.input_data.file_source_fg import _FileSourceFG
from mloda.core.abstract_plugins.components.input_data.read_db_fg import ReadDBFG
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.function_extender import Extender
from mloda_plugins.feature_group import input_data
from mloda.core.abstract_plugins.implementation import Implementation, loaded_implementations

from tests.helpers.subclass_walks import collect_until

T = TypeVar("T")


class SubclassLog(Generic[T]):
    """Weak log of every subclass of `root` in definition order, filled from __init_subclass__."""

    def __init__(self, root: type[T]) -> None:
        self._refs: list[weakref.ref[type[T]]] = []
        self._hook(root)
        for cls in get_all_subclasses(root):
            if "__init_subclass__" in vars(cls):
                self._hook(cls)

    def _hook(self, owner: type[Any]) -> None:
        original = vars(owner).get("__init_subclass__")
        # The wrapper replaces the owner's own __init_subclass__ in vars(owner) for the test process.
        # A class whose definition raises before any hooked __init_subclass__ runs (a mixin before the root) is not logged.
        if getattr(getattr(original, "__func__", None), "_subclass_log", None) is self:
            return

        def logged(cls: type[Any], /, **kwargs: Any) -> None:
            # Log before delegating: a class the original rejects is already in __subclasses__ and must be reclaimed.
            self._refs.append(weakref.ref(cls))
            if "__init_subclass__" in vars(cls):
                self._hook(cls)
            if original is not None:
                original.__func__(cls, **kwargs)
            else:
                super(owner, cls).__init_subclass__(**kwargs)

        setattr(logged, "_subclass_log", self)
        setattr(owner, "__init_subclass__", classmethod(logged))

    def mark(self) -> int:
        """A snapshot that costs no walk."""
        return len(self._refs)

    def live_since(self, mark: int) -> list[type[T]]:
        """A fresh list of still-alive classes logged after `mark`, deduplicated in order."""
        alive = (ref() for ref in self._refs[mark:])
        return list(dict.fromkeys(cls for cls in alive if cls is not None))


FEATURE_GROUPS = SubclassLog(FeatureGroup)
TRANSFORMERS = SubclassLog(BaseTransformer)  # type: ignore[type-abstract]
IMPLEMENTATIONS = SubclassLog(Implementation)  # type: ignore[type-abstract]
COMPUTE_FRAMEWORKS = SubclassLog(ComputeFramework)
EXTENDERS = SubclassLog(Extender)  # type: ignore[type-abstract]

RECLAIM_LOGS: dict[type[Any], SubclassLog[Any]] = {
    FeatureGroup: FEATURE_GROUPS,
    BaseTransformer: TRANSFORMERS,
    Implementation: IMPLEMENTATIONS,
    ComputeFramework: COMPUTE_FRAMEWORKS,
    Extender: EXTENDERS,
}
EXTRA_RECLAIM_ROOTS: tuple[type[Any], ...] = (ComputeFramework, Extender)
REPORTED_ROOTS: tuple[type[Any], ...] = (FeatureGroup, BaseTransformer, Implementation)
YOUNG_WINDOW_THRESHOLD = 100_000
# Shared per-call subclass builders live under tests/mixins/ (enforced by the guard in test_registry_isolation.py).
SHARED_TEST_MODULE_PREFIX = "tests.mixins."


@contextmanager
def young_window() -> Iterator[None]:
    """Raise the gen-0 threshold so automatic collections do not promote a class the test still holds."""
    saved = gc.get_threshold()
    gc.set_threshold(YOUNG_WINDOW_THRESHOLD, *saved[1:])
    try:
        yield
    finally:
        gc.set_threshold(*saved)


def _is_owned_by_its_module(cls: type[Any]) -> bool:
    """Is this class still bound under its own name in its live module, and so owned by that module?

    A module-owned class lives as long as the module does, so no collection would ever reclaim it. The dict
    lookup here skips a collection the suite otherwise pays hundreds of times (#995).
    """
    if "." in cls.__qualname__:  # a dotted qualname is never the plain module binding this reads
        return False
    module = sys.modules.get(cls.__module__)
    # vars(), not getattr(): a module-level __getattr__ (PEP 562) would run user code inside teardown.
    return vars(module).get(cls.__name__, None) is cls if module is not None else False


def _owned_by(cls: type[Any], module_name: str) -> bool:
    """A type()-built subclass (module 'abc') or one built in a shared mixin module during the test is also its own."""
    return cls.__module__ in (module_name, "abc") or cls.__module__.startswith(SHARED_TEST_MODULE_PREFIX)


def reclaim_leaked_subclasses(log: SubclassLog[T], mark: int, module_name: str) -> list[type[T]]:
    """Collect subclasses logged since `mark`; return the ones from `module_name` that survived."""

    def new_reclaimable() -> list[type[T]]:
        """A fresh list each call, so no survivor is held across a collection and pins what it would reclaim."""
        return [cls for cls in log.live_since(mark) if not _is_owned_by_its_module(cls)]

    def new_from_module() -> list[type[T]]:
        """Everything new this module owns, module-bound or not: a bound one is a leak no collection can fix."""
        return [cls for cls in log.live_since(mark) if _owned_by(cls, module_name)]

    # Cheap path: only collect when something collectable appeared. The gate reads ANY such new subclass, not
    # only this module's; only the RETURN value stays filtered to module_name.
    if not new_reclaimable():
        return sorted(new_from_module(), key=lambda cls: cls.__name__)
    # Youngest generation first: a class the test just defined is almost always still in gen 0, where a
    # collection is bounded by the young generation instead of the whole heap. Escalate to older generations
    # only while any new reclaimable class survives, whichever module owns it. Trade-off: a new class from another
    # module that is genuinely still alive now costs the full ladder in the test that created it.
    collect_until(lambda: not new_reclaimable())
    if not new_from_module():
        return []
    # Something is left, so pay the second collection: it reclaims what the first one only made collectable.
    gc.collect()
    return sorted(new_from_module(), key=lambda cls: cls.__name__)


def snapshot_roots() -> dict[type[Any], int]:
    """Mark the creation log of every reclaimed root."""
    return {root: log.mark() for root, log in RECLAIM_LOGS.items()}


def reclaim_since(snapshot: dict[type[Any], int], module_name: str) -> list[type[Any]]:
    """Reclaim every root since `snapshot`; report survivors of FeatureGroup, BaseTransformer, Implementation only."""
    leaked: list[type[Any]] = []
    for root, mark in snapshot.items():
        survivors = reclaim_leaked_subclasses(RECLAIM_LOGS[root], mark, module_name)
        if root in REPORTED_ROOTS:
            leaked.extend(survivors)
    return leaked


def reclaim_leaked_feature_groups(mark: int, module_name: str) -> list[type[FeatureGroup]]:
    """Collect FeatureGroup subclasses created since `mark`; return the ones from `module_name` that survived."""
    return reclaim_leaked_subclasses(FEATURE_GROUPS, mark, module_name)


def reclaim_leaked_transformers(mark: int, module_name: str) -> list[type[BaseTransformer]]:
    """Same over BaseTransformer: a leftover subclass joins the worker's next ComputeFrameworkTransformer() discovery
    and makes the ComputeFramework carrying it unpicklable for multiprocessing."""
    return reclaim_leaked_subclasses(TRANSFORMERS, mark, module_name)


def reclaim_released_implementations(mark: int, module_name: str) -> list[type[Any]]:
    """Reclaim Implementation subclasses created since `mark`; return those from `module_name` still alive and loaded."""
    reclaim_leaked_subclasses(IMPLEMENTATIONS, mark, module_name)
    loaded = loaded_implementations()
    return sorted(
        (cls for cls in IMPLEMENTATIONS.live_since(mark) if cls in loaded and cls.__module__ == module_name),
        key=lambda c: c.__name__,
    )


SHIPPED_ROOTS = {"mloda", "mloda_plugins"}
TESTS_DIR = Path(__file__).resolve().parent


def loaded_test_modules(modules: Mapping[str, object]) -> list[types.ModuleType]:
    """Modules whose file lives under tests/, whatever their import name (--import-mode append gives bare stems)."""
    found = [
        m
        for m in list(modules.values())
        if isinstance(m, types.ModuleType) and isinstance(vars(m).get("__file__"), str)
    ]
    return [m for m in found if Path(str(m.__file__)).resolve().is_relative_to(TESTS_DIR)]


def _ships(cls: type[Any]) -> bool:
    return cls.__module__.split(".")[0] in SHIPPED_ROOTS


_MIXIN_MATCHER = inspect.unwrap(FeatureChainParserMixin.match_feature_group_criteria.__func__)  # type: ignore[attr-defined]


def _claims_any_configuration_name(cls: type[Any]) -> bool:
    """A chain group on the mixin's matcher whose configuration path needs no option besides in_features."""
    if not (is_nominal_subclass(cls, FeatureGroup) and is_nominal_subclass(cls, FeatureChainParserMixin)):
        return False
    if cls.NAME_ONLY_MATCH:
        return False
    matcher = cls.match_feature_group_criteria
    resolved = inspect.unwrap(getattr(matcher, "__func__", matcher))
    if resolved is not _MIXIN_MATCHER:
        return False
    mapping = getattr(cls, "PROPERTY_MAPPING", None)
    if not isinstance(mapping, Mapping):
        return False
    return all(
        spec.required_when is None and FeatureChainParser._can_skip_required_check(spec)
        for key, spec in mapping.items()
        if key != DefaultOptionKeys.in_features and isinstance(spec, PropertySpec)
    )


def _is_shipped(cls: type[Any]) -> bool:
    return _ships(cls) and not inspect.isabstract(cls)


def _suffix_rival(shipped_suffixes: dict[str, type[Any]], suffixes: Iterable[str]) -> type[Any] | None:
    hits = [c for b, c in shipped_suffixes.items() for a in suffixes if a.endswith(b) or b.endswith(a)]
    return min(hits, key=lambda c: c.__name__, default=None)


def unnarrowed_claimers(modules: Iterable[types.ModuleType]) -> list[str]:
    """Module-level test groups that still claim what a shipped group claims, or any configuration-path name."""
    for info in pkgutil.walk_packages(input_data.__path__, f"{input_data.__name__}."):
        importlib.import_module(info.name)
    shipped = sorted((c for c in get_all_subclasses(SourceFeatureGroup) if _is_shipped(c)), key=lambda c: c.__name__)
    shipped_suffixes = {s: c for c in shipped if is_nominal_subclass(c, _FileSourceFG) for s in c.suffixes()}
    own = ("find_sources", "is_pointed", "has_column", "_candidates")
    flagged: list[str] = []
    for module in modules:
        for name, cls in vars(module).items():
            if not (isinstance(cls, type) and cls.__module__ == module.__name__):
                continue
            if inspect.isabstract(cls):
                continue
            if _claims_any_configuration_name(cls):
                flagged.append(f"{module.__name__}.{name} claims any configuration-path name")
                continue
            if not is_nominal_subclass(cls, SourceFeatureGroup):
                continue
            custom = [k for k in cls.__mro__ if not _ships(k)]
            if any("match_feature_group_criteria" in vars(k) for k in custom):
                continue
            rival: type[Any] | None = None
            if is_nominal_subclass(cls, ReadDBFG):
                probe = (
                    s
                    for s in shipped
                    if is_nominal_subclass(s, ReadDBFG) and cls.is_valid_credentials({s.CREDENTIAL_KEY: "probe"})
                )
                rival = next(probe, None)
            elif is_nominal_subclass(cls, _FileSourceFG):
                rival = _suffix_rival(shipped_suffixes, cls.suffixes())
            elif not any(n in vars(k) for k in custom for n in own):
                rival = next((k for k in cls.__mro__[1:] if _is_shipped(k)), None)
            if rival is not None:
                flagged.append(f"{module.__name__}.{name} collides with {rival.__name__}")
    return flagged

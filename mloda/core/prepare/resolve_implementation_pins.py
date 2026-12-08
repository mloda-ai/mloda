"""Plan-time pass turning Feature(implementation=...) pins into per-step allowed compute frameworks."""

import logging
from copy import copy
from collections import defaultdict
from collections.abc import Collection, Mapping
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.components.divergence import Divergence
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.implementation import (
    Implementation,
    loaded_implementations,
    named_implementations,
    serving_implementation,
    unregistered_named_implementations,
    variant_block_reason,
    variant_fix,
)
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.implementation_pin_error import ImplementationPinError, VariantBlockedPinError
from mloda.core.prepare.graph.graph import Graph

logger = logging.getLogger(__name__)

Framework = type[ComputeFramework]


def _qualified(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _warn_unpinned_use(feature: str, request: str, impl: type) -> None:
    logger.warning(
        "Feature '%s' is used without an implementation pin (requested, or as an input); request '%s' pins it to %s, "
        "which answers both. Pin every use to one implementation, or request them in separate runs.",
        feature,
        request,
        impl.__name__,
    )


def _unregistered_hint(name: str) -> str:
    """Name live subclasses matching the pin that never reached Implementation.__init_subclass__, if any."""
    unregistered = unregistered_named_implementations(name)
    if not unregistered:
        return ""
    names = sorted(_qualified(c) for c in unregistered)
    return (
        f" {names} subclass Implementation without reaching Implementation.__init_subclass__: "
        "an __init_subclass__ override must call super().__init_subclass__()."
    )


class ResolveImplementationPins:
    """Resolves pins on requested features over their transitive inputs; never mutates a Feature."""

    def __init__(
        self,
        graph: Graph,
        accessible: Collection[type[Implementation[Any]]],
        variant_blocks: Mapping[UUID, Mapping[Framework, tuple[Divergence, ...]]] | None = None,
    ) -> None:
        self.variant_blocks = variant_blocks or {}
        self.graph = graph
        self.accessible = list(accessible)
        self.loaded = loaded_implementations()
        self.inputs: dict[UUID, set[UUID]] = defaultdict(set)
        for parent, child in graph.edges:
            self.inputs[child].add(parent)

    def resolve(self) -> tuple[dict[UUID, frozenset[Framework]], set[UUID]]:
        """The allowed frameworks per pinned step uuid, and the pinned uuids."""
        pinned_class: dict[UUID, type[Implementation[Any]]] = {}
        seen: list[tuple[UUID, type[Implementation[Any]], str]] = []
        reached: dict[UUID, str] = {}
        for uuid, node in self.graph.nodes.items():
            pin = node.feature.implementation_pin
            if pin is None:
                continue
            for step, impl in self._assign(uuid, pin):
                feature = self.graph.nodes[step].feature
                served = self._allowed(step, impl, str(node.feature.name), node.feature.resolving_path)
                for other, other_impl, other_request in seen:
                    twin = self.graph.nodes[other].feature
                    if (
                        twin.name == feature.name
                        and twin.options == feature.options
                        and self._allowed(other, other_impl) != served
                    ):
                        raise ImplementationPinError(
                            f"Step {feature.name} is pinned to {other_impl.__name__} by request {other_request} "
                            f"and to {impl.__name__} by request {node.feature.name}."
                        )
                seen.append((step, impl, str(node.feature.name)))
                pinned_class[step] = impl
                if step != uuid and feature.initial_requested_data and feature.implementation_pin is None:
                    request = str(node.feature.name)
                    reached[step] = min(request, reached.get(step, request))
        allowed = {uuid: self._allowed(uuid, impl) for uuid, impl in pinned_class.items()}
        pinning_request: dict[UUID, str] = {}
        for step, _, request in seen:
            pinning_request[step] = min(request, pinning_request.get(step, request))
        warnings: set[tuple[str, str, type[Implementation[Any]]]] = set()
        for step, request in reached.items():
            warnings.add((str(self.graph.nodes[step].feature.name), request, pinned_class[step]))
        by_name: dict[str, list[UUID]] = defaultdict(list)
        for step in sorted(pinned_class, key=lambda u: (pinning_request[u], str(u))):
            by_name[str(self.graph.nodes[step].feature.name)].append(step)
        for uuid, free in self.graph.nodes.items():
            if uuid in pinned_class:
                continue
            for step in by_name.get(str(free.feature.name), ()):
                pinned_node = self.graph.nodes[step]
                if pinned_node.feature_group_class is not free.feature_group_class:
                    continue
                twin = copy(free.feature)
                twin.implementation_pin = pinned_node.feature.implementation_pin
                if twin.equals_ignoring_child_options(pinned_node.feature):
                    allowed[uuid] = allowed[step]
                    warnings.add((str(free.feature.name), pinning_request[step], pinned_class[step]))
                    break
        for name, request, impl in sorted(warnings, key=lambda w: (w[0], w[1], w[2].__name__)):
            _warn_unpinned_use(name, request, impl)
        return allowed, set(allowed)

    def _chain(self, uuid: UUID) -> set[UUID]:
        seen = {uuid}
        todo = [uuid]
        while todo:
            for parent in self.inputs.get(todo.pop(), ()):
                if parent not in seen:
                    seen.add(parent)
                    todo.append(parent)
        return seen

    def _ancestors(self, uuid: UUID) -> set[UUID]:
        return self._chain(uuid) - {uuid}

    def _lookup(self, name: str, request: str) -> type[Implementation[Any]]:
        matches = named_implementations(name, self.loaded)
        if not matches:
            raise ImplementationPinError(
                f"Step {request} pins implementation {name}, which is not a loaded Implementation."
                + _unregistered_hint(name)
            )
        if len(matches) > 1:
            raise ImplementationPinError(
                f"Step {request} pins implementation {name}, which names several loaded classes "
                f"({', '.join(sorted(_qualified(c) for c in matches))}); pin by module:qualname or by the class."
            )
        impl = matches[0]
        if impl not in self.accessible:
            raise ImplementationPinError(
                f"Step {request} pins implementation {impl.__name__}, which is not accessible "
                "(disabled, denied by policy, unregistered, or its compute framework is not enabled)."
            )
        return impl

    def _assign(self, uuid: UUID, pin: tuple[str, ...]) -> list[tuple[UUID, type[Implementation[Any]]]]:
        request = str(self.graph.nodes[uuid].feature.name)
        chain = self._chain(uuid)
        names_by_group: dict[type, list[type[Implementation[Any]]]] = defaultdict(list)
        for name in pin:
            impl = self._lookup(name, request)
            names_by_group[impl.feature_group].append(impl)
        assigned: list[tuple[UUID, type[Implementation[Any]]]] = []
        for group, impls in names_by_group.items():
            steps = [s for s in chain if is_nominal_subclass(self.graph.nodes[s].feature_group_class, group)]
            if not steps:
                raise ImplementationPinError(
                    f"Step {request} pins implementation {impls[0].__name__}, which keys no feature group of its chain."
                )
            if len(impls) == 1:
                assigned.extend((s, impls[0]) for s in steps)
                continue
            if len(impls) != len(steps):
                raise ImplementationPinError(
                    f"Step {request} pins {len(impls)} implementations ({', '.join(i.__name__ for i in impls)}) "
                    f"for {group.__name__}, but its chain has {len(steps)} such steps."
                )
            ordered = sorted(steps, key=lambda s: len(self._ancestors(s) & set(steps)))
            for earlier, later in zip(ordered, ordered[1:]):
                if earlier not in self._ancestors(later):
                    raise ImplementationPinError(
                        f"Step {request} pins {', '.join(i.__name__ for i in impls)} for {group.__name__}, "
                        "but two of its steps are not ordered by input ancestry."
                    )
            assigned.extend(zip(ordered, impls))
        return assigned

    def _serving(self, group: type[FeatureGroup], framework: Framework) -> type[Implementation[Any]] | None:
        stop_after = "load_neutral" if is_nominal_subclass(group, SourceFeatureGroup) else None
        return serving_implementation(group, framework, self.accessible, stop_after=stop_after)

    def _allowed(
        self,
        uuid: UUID,
        impl: type[Implementation[Any]],
        request: str | None = None,
        resolving_path: tuple[str, ...] = (),
    ) -> frozenset[Framework]:
        node = self.graph.nodes[uuid]
        feature = node.feature
        group = node.feature_group_class
        serves = {
            fw
            for fw in feature.compute_frameworks or ()
            if (served := self._serving(group, fw)) is not None and is_nominal_subclass(served, impl)
        }
        if not serves and not feature.framework_pinned:
            fw = impl.compute_framework
            served = self._serving(group, fw)
            found = (
                self.variant_blocks.get(uuid, {}).get(fw, ())
                if fw not in (feature.compute_frameworks or ())
                and served is not None
                and is_nominal_subclass(served, impl)
                else ()
            )
            if found:
                advised = resolving_path[0] if resolving_path else request
                target = f"the options of {advised}" if advised else "the feature's options"
                reason = variant_block_reason(group, {fw: found}, {fw: served}, feature.options, target)
                raise VariantBlockedPinError(
                    f"Step {feature.name} pins implementation {impl.__name__}: {reason}",
                    feature=request or str(feature.name),
                    feature_group=group.__name__,
                    variants=tuple(sorted({str(r.variant) for r in found})),
                    allow_variants=variant_fix(group, {fw: found}, feature.options),
                    resolving_path=resolving_path,
                    planned_names=tuple(dict.fromkeys(str(n.feature.name) for n in self.graph.nodes.values())),
                )
        if not serves:
            reason = (
                "conflicts with the compute_framework of the feature"
                if feature.framework_pinned
                else "is served by no compute framework enabled for this run"
            )
            raise ImplementationPinError(f"Step {feature.name} pins implementation {impl.__name__}, which {reason}.")
        return frozenset(serves)

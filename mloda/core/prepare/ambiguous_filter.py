"""Refuses a plain filter that hits a column and the one made from it."""

from collections.abc import Mapping
from uuid import UUID

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.filter.global_filter import GlobalFilter
from mloda.core.prepare.graph.graph import Graph


def refuse_ambiguous_filters(global_filter: GlobalFilter, graph: Graph, survivors: Mapping[UUID, UUID]) -> None:
    """Raise when a plain filter hits a feature and an ancestor of it that another feature group computes."""
    for declared in sorted(global_filter.filters, key=lambda single: str(single.name)):
        if declared.filter_feature.feature_group_scope is not None or declared.filter_feature.domain is not None:
            continue
        hits: dict[UUID, type[FeatureGroup]] = {}
        names = {str(declared.name)}
        for (group, name, uuid), matched in global_filter.probes.items():
            if any(single.uuid == declared.uuid for single in matched):
                hits[_survivor(uuid, survivors)] = group
                names.add(str(name))

        # Per hit, the other groups among the hits it is computed from.
        made_from = {
            uuid: {hits[a] for a in graph.parent_to_children_mapping.get(uuid, set()) if a in hits} - {group}
            for uuid, group in hits.items()
        }
        if not any(made_from.values()):
            continue
        sources = {group for uuid, group in hits.items() if not made_from[uuid]}
        derived = {group for uuid, group in hits.items() if made_from[uuid]}
        read = set().union(*made_from.values()) & sources
        _refuse(str(declared.name), sources, derived, read, tuple(sorted(names)))


def _survivor(uuid: UUID, survivors: Mapping[UUID, UUID]) -> UUID:
    """The uuid in the graph that a merged-away feature ended up as."""
    while survivors.get(uuid, uuid) != uuid:
        uuid = survivors[uuid]
    return uuid


def _refuse(
    column: str,
    sources: set[type[FeatureGroup]],
    derived: set[type[FeatureGroup]],
    read: set[type[FeatureGroup]],
    planned_names: tuple[str, ...],
) -> None:
    def names(groups: set[type[FeatureGroup]]) -> list[str]:
        return sorted(group.__name__ for group in groups)

    lines = [f'Feature("{column}", feature_group={name})' for name in names(sources) + names(derived - sources)]
    makes, has = "makes a column" if len(derived) == 1 else "make columns", "has" if len(read) == 1 else "have"
    hinted = " and ".join(names(sources))
    hint = f"naming {hinted}" if len(sources) == 1 else f"one filter for each of {hinted}"
    covers = ""
    for base in sorted(sources | derived, key=lambda group: group.__name__):
        subclasses = {group for group in sources | derived if group is not base and is_nominal_subclass(group, base)}
        if subclasses:
            kind = "subclass" if len(subclasses) == 1 else "subclasses"
            covers += f"Naming {base.__name__} also covers its {kind} {' and '.join(names(subclasses))}. "
    raise ColumnCollisionError(
        f"The filter on '{column}' is unclear: {' and '.join(names(derived))} {makes} of that name from data of "
        f"{' and '.join(names(read))}, which {has} one too. Name the group you mean: "
        f"{', '.join(lines[:-1])} or {lines[-1]}. {covers}"
        f"If the values are handed on unchanged, {hint} gives the result of the plain filter.",
        feature=column,
        feature_group=", ".join(names(sources | derived)),
        planned_names=planned_names,
        reason="filter",
    )

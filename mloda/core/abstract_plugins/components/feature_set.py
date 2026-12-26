from collections import Counter
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Protocol
from uuid import UUID

from mloda.core.abstract_plugins.components.divergence import Divergence

from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.hashable_dict import _deep_hashable
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.read_only_dict import _frozen_dict
from mloda.core.abstract_plugins.components.plan_freeze import ReadOnlySet, attribute_write_error
from mloda.core.abstract_plugins.components.validators.feature_set_validator import FeatureSetValidator
from mloda.core.abstract_plugins.components.validators.missing_input_validator import InputCheck
from mloda.core.abstract_plugins.input_data_load_marker import InputDataLoadMarker, current_input_data_load_marker
from mloda.core.filter.filter_engine import BaseFilterEngine
from mloda.core.abstract_plugins.components.mask.base_mask_engine import BaseMaskEngine
from mloda.core.filter.single_filter import SingleFilter

if TYPE_CHECKING:
    from mloda.core.abstract_plugins.implementation import Implementation
    from mloda.core.abstract_plugins.components.input_data.claim_route import DataAccessReader
    from mloda.core.abstract_plugins.feature_group import FeatureGroup


def merge_input_feature_edges(pairs: Iterable[tuple[str, Iterable[str]]]) -> dict[str, tuple[str, ...]] | None:
    """Fold (feature name, declared input names) pairs into output name -> sorted inputs; None when empty."""
    merged: dict[str, set[str]] = {}
    for name, inputs in pairs:
        declared = {str(entry) for entry in inputs}
        if declared:
            merged.setdefault(str(name), set()).update(declared)
    return {name: tuple(sorted(inputs)) for name, inputs in sorted(merged.items())} or None


def option_split_paragraph(hint: tuple[str, frozenset[Any]] | None) -> str:
    """Error-message paragraph naming the root whose option split likely caused a missing-Link failure."""
    if hint is None:
        return ""
    split_feature_group_name, differing_keys = hint
    differing_keys_str = ", ".join(sorted((str(k) for k in differing_keys), key=str))
    return f"""
'{split_feature_group_name}' also ran as a separate step with differing option(s) ({differing_keys_str})
in this run, which is the likely cause. Align the differing option(s) across the requests, or add
a Link if the split is intentional.
"""


class _FinalFiltersPreference(Protocol):
    @classmethod
    def final_filters(cls) -> bool | None: ...


def _reapplying_engine(
    feature_group: type[_FinalFiltersPreference] | None, engine_getter: Callable[[], Any]
) -> BaseFilterEngine | None:
    """The filter engine when the framework applies filters after the step's calculation, else None."""
    preference = feature_group.final_filters() if feature_group is not None else None
    if preference is False:
        return None
    try:
        engine = engine_getter()
        if engine is None:
            return None
        if preference is None:
            preference = engine.final_filters() is not False
    except NotImplementedError:
        return None
    return engine if preference else None


def eliminates_rows(
    feature_group: type[_FinalFiltersPreference] | None,
    engine_getter: Callable[[], Any],
    feature_set: "FeatureSet",
) -> bool:
    """Whether the step's applicable filters drop rows after its calculation; plan time and run time share it."""
    engine = _reapplying_engine(feature_group, engine_getter)
    return engine is not None and bool(engine.applicable_filters(feature_set))


@dataclass(frozen=True)
class ArtifactBinding:
    """A run-time artifact value bound to the feature name that keys it."""

    name: str
    value: Any


class FeatureSet:
    def __init__(self, features: Iterable[Feature] | None = None) -> None:
        self.prepared: bool = False
        self.features: set[Feature] = set()
        self.options: Options | None = None
        # This is just one uuid for easier access
        self.any_uuid: UUID | None = None
        self.step_uuid: UUID | None = None
        self.credential_handles: tuple[str, ...] = ()
        self.bound_credential_handle: str | None = None
        self.runtime_parameters: tuple[str, ...] = ()
        self.run_parameters: Mapping[str, Any] = {}
        self.filters: set[SingleFilter] | None = None
        self.name_of_one_feature: FeatureName | None = None
        self.artifact_to_save: str | None = None
        self.artifact_to_load: str | None = None
        self.artifact_value: Any = None
        self.save_artifact: Any | None = None
        self.filter_engine: type[BaseFilterEngine] = BaseFilterEngine
        self.mask_engine: type[BaseMaskEngine] | None = None
        self.declared_input_feature_names: frozenset[str] | None = None
        self.declared_input_features_resolved: bool = False
        self.declared_input_feature_edges: dict[str, tuple[str, ...]] | None = None
        self.declared_input_columns: dict[str, tuple[str, ...]] | None = None
        self.input_check: InputCheck | None = None
        self.specialized_from: tuple[str, ...] = ()
        self.implementation: type[Implementation[Any]] | None = None
        self.divergences: tuple[Divergence, ...] = ()
        self.allowed_variants: tuple[str, ...] = ()
        self.option_split_hint: tuple[str, frozenset[Any]] | None = None
        # Columns a Link reads from this step's data, stamped by the planner.
        self.link_index_columns: frozenset[str] = frozenset()
        # Split context keys the planner grouped this step's feature group by.
        self.grouping_split_keys: frozenset[str] = frozenset()
        # Keys and filter columns the planner placed into this set; they never name an artifact.
        self.handed_out_ids: frozenset[UUID] = frozenset()
        self._load_marker: InputDataLoadMarker | None = current_input_data_load_marker.get()
        self._calculate_seconds: float | None = None

        if features is not None:
            for feature in features:
                self.add(feature)

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_frozen"):
            raise attribute_write_error("FeatureSet", name)
        object.__setattr__(self, name, value)

    def __copy__(self) -> "FeatureSet":
        duplicate = object.__new__(type(self))
        duplicate.__dict__.update(self.__dict__)
        duplicate.__dict__.pop("_frozen", None)
        return duplicate

    def freeze(self) -> None:
        """Freeze features, options, filters and planned dicts, mark it prepared; copies stay top-level writable."""
        if self.__dict__.get("_frozen"):
            return
        for feature in self.features:
            feature.freeze()
        if self.options is not None:
            self.options.freeze()
            if self.artifact_to_load is not None and self.artifact_to_load in self.options:
                self.artifact_value = self.options[self.artifact_to_load]
        self.features = ReadOnlySet(self.features)
        if self.filters is not None:
            for single_filter in self.filters:
                single_filter.freeze()
            self.filters = ReadOnlySet(self.filters, "filters")
        if self.declared_input_feature_edges is not None:
            self.declared_input_feature_edges = _frozen_dict(self.declared_input_feature_edges)
        if self.declared_input_columns is not None:
            self.declared_input_columns = _frozen_dict(self.declared_input_columns)
        self.run_parameters = _frozen_dict(dict(self.run_parameters))
        self.prepared = True
        self.__dict__["_frozen"] = True

    def filters_reapplied(self, feature_group: type["FeatureGroup"] | None = None) -> bool:
        """Whether the framework applies the filters again after this step's calculation."""
        if self.filter_engine is None:
            return False
        preference = feature_group.final_filters() if feature_group is not None else None
        if preference is not None:
            return bool(preference)
        return _reapplying_engine(None, self.filter_engine) is not None

    def add_artifact_name(self) -> None:
        FeatureSetValidator.validate_options_initialized(self.options, "add_artifact_name")
        assert self.options is not None  # Type narrowing for mypy

        names = self._artifact_names()
        for feature_name in names:
            if feature_name in self.options.keys():
                self.artifact_to_load = feature_name
                self.artifact_value = self.options[feature_name]
                return

        self.reject_part_keyed_artifacts(self.options.keys())
        self.artifact_to_save = names[0] if names else self.get_name_of_one_feature()

    def _artifact_names(self) -> tuple[FeatureName, ...]:
        """The sorted names that may key an artifact."""
        return tuple(sorted({f.name for f in self.features if f.uuid not in self.handed_out_ids}))

    def reject_part_keyed_artifacts(self, keys: Iterable[str]) -> None:
        """Raise when an artifact is keyed by a requested part column instead of the base feature name."""
        keyed = set(keys)
        if keyed & set(self.get_all_names()):
            return
        for feature in self.get_sorted_features():
            for part in sorted(feature.requested_parts):
                if f"{feature.name}~{part}" in keyed:
                    raise ValueError(
                        f"Artifact keyed by the part column '{feature.name}~{part}'; "
                        f"key the artifact by the base feature name '{feature.name}'."
                    )

    def runtime_artifact_binding(self, artifacts: Mapping[str, Any]) -> ArtifactBinding | None:
        """Bind the first feature name present in run(artifacts=...); writes nothing, raises on an Options.group clash."""
        for feature_name in self._artifact_names():
            if feature_name in artifacts:
                # Dedupe by identity: Options equality is group-content-based, so distinct instances must not collapse.
                distinct_options = {id(feature.options): feature.options for feature in self.features}.values()
                for options in distinct_options:
                    if feature_name in options.group:
                        raise ValueError(
                            f"Artifact '{feature_name}' is already stored in Options.group from a previous "
                            "save; supply it either via Options at prepare time or via run(artifacts=...), "
                            f"not both (feature set anchored on '{self.get_name_of_one_feature()}')."
                        )
                return ArtifactBinding(feature_name, artifacts[feature_name])
        return None

    def for_run(self, binding: ArtifactBinding | None, parameters: Mapping[str, Any] | None = None) -> "FeatureSet":
        """Per-run step view: a shallow copy carrying this run's artifact binding and parameters."""
        view = copy(self)
        if parameters:
            view.run_parameters = parameters
        if binding is not None:
            view.artifact_to_load = binding.name
            view.artifact_to_save = None
            view.artifact_value = binding.value
        view.save_artifact = None
        view._calculate_seconds = None
        return view

    def runtime_parameter(self, key: str, feature: Feature | None = None) -> Any:
        """This run's value of a declared runtime parameter, else the baseline of the feature or the set."""
        if key not in self.runtime_parameters:
            raise ValueError(
                f"'{key}' is not a declared runtime parameter of this step: {list(self.runtime_parameters)}."
            )
        if key in self.run_parameters:
            return self.run_parameters[key]
        options = self.options if feature is None else feature.options
        return None if options is None else options.get(key)

    @property
    def input_data_match(self) -> "tuple[DataAccessReader, Any] | None":
        return next((f.input_data_match for f in self.features if f.input_data_match is not None), None)

    def add(self, feature: Feature) -> None:
        self.features.add(feature)
        if self.name_of_one_feature is None or feature.name < self.name_of_one_feature:
            self.name_of_one_feature = feature.name
        if self.options is None:
            self.options = feature.options
        if self.any_uuid is None:
            self.any_uuid = feature.uuid

    def _resolve_option_defaults(
        self, feature_group: "type[FeatureGroup]"
    ) -> tuple[list[tuple[Feature, Options]], Options | None]:
        """Resolve each feature's options and the set-level options with defaults, writing nothing."""
        # The memo holds a strong reference to each source Options so its id cannot be recycled mid-loop.
        memo: dict[tuple[int, Any], tuple[Options, Options]] = {}
        entries_by_source: dict[int, list[Options]] = {}
        resolved_features: list[tuple[Feature, Options]] = []
        for feature in self.features:
            source = feature.options
            bindings = feature_group.name_bindings(feature.name)
            key = (id(source), _deep_hashable(bindings))
            entry = memo.get(key)
            if entry is None:
                entry = (source, feature_group.options_with_defaults(source, bindings))
                memo[key] = entry
            entries_by_source.setdefault(id(source), []).append(entry[1])
            resolved_features.append((feature, entry[1]))
        set_options = self.options
        if set_options is not None:
            resolved = entries_by_source.get(id(set_options))
            if resolved is not None and all(entry is resolved[0] for entry in resolved):
                set_options = resolved[0]
            else:
                # Aliasing features disagree: fill defaults only, never a default for a bound key.
                bindings = feature_group.name_bindings(self.name_of_one_feature) if self.name_of_one_feature else {}
                set_options = feature_group.options_with_defaults(set_options, bindings, fill_bindings=False)
        return resolved_features, set_options

    def materialize_option_defaults(self, feature_group: "type[FeatureGroup]") -> None:
        """Rebind every feature's options through options_with_defaults plus the values its name binds,
        keeping aliased Options aliased. Same-named twins that collapse once a default fills one raise."""
        resolved_features, resolved_options = self._resolve_option_defaults(feature_group)
        rebound = False
        for feature, new_options in resolved_features:
            if new_options is not feature.options:
                feature.options = new_options
                rebound = True
        if rebound:
            # Only GROUP fills change Feature hashes (Options.__hash__ is group-only); a comprehension rehashes,
            # set(self.features) would reuse stale stored hashes. The rebuild also surfaces twin collapses loudly.
            rebuilt = {feature for feature in self.features}
            if len(rebuilt) < len(self.features):
                names = sorted(
                    name for name, count in Counter(str(feature.name) for feature in self.features).items() if count > 1
                )
                raise ValueError(
                    "Materializing declared defaults collapsed duplicate features (same name, previously "
                    "distinguished only by an explicitly-set default value now filled on its twin). "
                    f"Deduplicate the request or set the key explicitly on all twins. Affected: {names}"
                )
            self.features = rebuilt
        options_changed = resolved_options is not self.options
        self.options = resolved_options

        if rebound or options_changed:
            self.declared_input_features_resolved = False
            self.declared_input_feature_names = None
            self.declared_input_feature_edges = None
            self.declared_input_columns = None

    def get_all_feature_ids(self) -> set[UUID]:
        return {feature.uuid for feature in self.features}

    def get_all_names(self) -> tuple[str, ...]:
        """Return the unique feature names as an alphabetically sorted tuple (deterministic order)."""
        return tuple(sorted({feature.name for feature in self.features}))

    def get_sorted_features(self) -> tuple[Feature, ...]:
        """Return all features sorted by name, then data type: deterministic iteration order for callers
        that materialize column or query order."""
        return tuple(sorted(self.features, key=lambda feature: (feature.name, str(feature.data_type))))

    def __str__(self) -> str:
        return f"{self.features}"

    def get_options_key(self, key: str) -> Any:
        """
        Get a value from the shared options across all features in this FeatureSet.

        This method validates that all features in the set have identical options before
        returning the requested value. If features have different options, it raises ValueError.

        Args:
            key: The option key to retrieve

        Returns:
            The value associated with the key, or None if not found

        Raises:
            ValueError: If options are not initialized or if features have different options

        Note:
            Prefer accessing options directly from individual features when possible.
            Only use this when you need to ensure all features share the same option value.
        """
        FeatureSetValidator.validate_options_initialized(self.options, "get_options_key")
        assert self.options is not None  # Type narrowing for mypy
        FeatureSetValidator.validate_equal_options(self.features)
        return self.options.get(key)

    def get_initial_requested_features(self) -> tuple[FeatureName, ...]:
        """Names the initial request selects: the base name, or `<base>~<part>` for a feature asked only by part."""
        names: set[str] = set()
        for feature in self.features:
            if not feature.initial_requested_data:
                continue
            if feature.result_parts is None:
                names.add(feature.name)
            else:
                names.update(f"{feature.name}~{part}" for part in feature.result_parts)
        return tuple(sorted(FeatureName(name) for name in names))

    def get_result_index_columns(self) -> dict[str, tuple[str, ...]]:
        """Key columns kept next to each initially requested feature, by feature name; only non-empty, unioned."""
        columns: dict[str, list[str]] = {}
        for feature in sorted(self.features, key=lambda f: (str(f.name), f.result_index_columns)):
            if feature.initial_requested_data and feature.result_index_columns:
                kept = columns.setdefault(str(feature.name), [])
                kept.extend(column for column in feature.result_index_columns if column not in kept)
        return {name: tuple(kept) for name, kept in columns.items()}

    def get_name_of_one_feature(self) -> FeatureName:
        """Return the alphabetically smallest feature name added to the set (deterministic regardless of add() order)."""
        FeatureSetValidator.validate_feature_added(self.name_of_one_feature, "get_name_of_one_feature")
        assert self.name_of_one_feature is not None  # Type narrowing for mypy
        return self.name_of_one_feature

    def add_filters(self, single_filters: set[SingleFilter]) -> None:
        FeatureSetValidator.validate_filters_not_set(self.filters)
        FeatureSetValidator.validate_filters_is_set_type(single_filters)
        # Copied here, at the storing end: callers hand over the live GlobalFilter.collection set,
        # which keeps growing across sessions and would retroactively change this plan (#910).
        self.filters = set(single_filters)

from contextvars import ContextVar
from copy import copy, deepcopy
from datetime import datetime
from itertools import chain
from typing import Any
from uuid import UUID

from mloda.core.abstract_plugins.compute_framework import ComputeFramework, unavailable_framework_message
from mloda.core.abstract_plugins.feature_group import FeatureGroup
from mloda.core.abstract_plugins.components.domain import Domain
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import option_key_is_present
from mloda.core.abstract_plugins.components.property_spec import is_no_default
from mloda.core.abstract_plugins.components.utils import as_str, contained_raise_reason, is_nominal_subclass, safe_field
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.options import Options, _isolate_forwarded_value, reject_reserved_reader_key
from mloda.core.abstract_plugins.components.contract.time_value import TimeKind, normalize_time_value, time_kind
from mloda.core.abstract_plugins.components.credential_scrub import redact_option_value
from mloda.core.abstract_plugins.components.data_access_collection import DataAccessCollection
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.plan_freeze import ReadOnlyDict, ReadOnlySet, attribute_write_error
from mloda.core.abstract_plugins.components.input_data.claim_route import feature_group_scope
from mloda.core.abstract_plugins.components.input_data.file_source_fg import _FileSourceFG
from mloda.core.abstract_plugins.components.match_hook import probe_match_criteria
from mloda.core.abstract_plugins.components.match_rejection import DeclineCode, MatchRejection
from mloda.core.filter.filter_type_enum import FilterType
from mloda.core.filter.single_filter import SingleFilter
from mloda.core.prepare.identify_feature_group import matches_feature_group_scope, validate_single_framework_pin
from mloda.core.prepare.resolution_failure_renderer import _candidate_sort_key, near_miss_text
from mloda.core.prepare.resolution_types import Elimination, EliminationStage, rejection_elimination_stage
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys


import logging

logger = logging.getLogger(__name__)

_PROBE_HOST_KEY: ContextVar[tuple[Any, str] | None] = ContextVar("_PROBE_HOST_KEY", default=None)

# How far down the gate chain each stage sits, so the nearest miss is the drop that got furthest. A matcher
# defect ranks lowest on purpose: a crash says nothing about how far the filter got.
_STAGE_DEPTH: dict[EliminationStage, int] = {
    "matcher_error": 0,
    "input_data": 1,
    "value_rejection": 2,
    "name": 2,  # same criteria hook as value_rejection
    "domain": 3,
    "scope": 4,
    "capability": 5,
    "frameworks_not_enabled": 5,
    "framework_pin": 6,
    "variant": 7,
    "links": 8,
    "declarations": 9,
    "inputs": 10,
}


# One declared filter against one feature group: the name alone collapses two filters on one column.
_LedgerKey = tuple[type[FeatureGroup], str, UUID]


def _copy_feature_leaf(value: Any) -> Any:
    """Detach a Feature leaf from the host; any other leaf stays shared by reference."""
    return copy(value) if isinstance(value, Feature) else value


class GlobalFilter:
    def __init__(self) -> None:
        """
        This constructor sets up the following attributes:
        1. `filters`: A set to store individual filter objects (`SingleFilter`). Each filter represents a condition
           used to restrict or sort data based on specific features.
        2. `collection`: A dictionary mapping a tuple of feature group types and feature names to a set of filter feature
           names and the uuid to the used single filter. This is used to track which features are associated with which filters for a specific feature group.
           This can be used to check after the fact if a feature is a filter feature for a specific feature group
           e.g. for debugging, logging or quality checks.
        3. `dropped_filters`: maps (feature group, filter feature name, filter uuid) to the `Elimination` naming the
           gate that dropped it and why; a matcher defect outranks a stored near-miss, else the deepest gate wins.
        4. `probes`: maps (feature group, feature name, feature uuid) to the filters that probe matched, empty included.
        5. `matched_filter_uuids`: uuids of filters that cleared every gate at least once this setup.

        These attributes provide the foundation for adding, managing, and applying filters across various feature groups
        and features in the context of a data processing pipeline.
        """
        self.filters: set[SingleFilter] = set()
        self.collection: dict[tuple[type[FeatureGroup], FeatureName], set[SingleFilter]] = {}
        self.dropped_filters: dict[_LedgerKey, Elimination] = {}
        self.probes: dict[tuple[type[FeatureGroup], FeatureName, UUID], set[SingleFilter]] = {}
        self.matched_filter_uuids: set[UUID] = set()
        self._warned_divergences: set[str] = set()
        # Keyed on the rendered line, like `_warned_divergences`: a report the reader cannot tell apart from an
        # earlier one carries no new fact, and anything that does read differently is worth a WARNING of its own.
        # Own state, not `dropped_filters`: a falsy non-bool is an ordinary non-match, never a recorded drop.
        self._reported_falsy_matches: set[str] = set()
        # A WARNING dedupe only. The ledger writes per declaration and never derives its write from this set.
        self._warned_drops: set[str] = set()

    def __setattr__(self, name: str, value: Any) -> None:
        if self.__dict__.get("_frozen"):
            raise attribute_write_error("GlobalFilter", name)
        object.__setattr__(self, name, value)

    def __copy__(self) -> "GlobalFilter":
        duplicate = object.__new__(type(self))
        duplicate.__dict__.update(self.__dict__)
        duplicate.__dict__.pop("_frozen", None)
        for key, value in self.__dict__.items():
            if isinstance(value, ReadOnlySet):
                duplicate.__dict__[key] = set(value)
            elif isinstance(value, ReadOnlyDict):
                duplicate.__dict__[key] = {
                    name: set(item) if isinstance(item, ReadOnlySet) else item for name, item in value.items()
                }
        return duplicate

    def __deepcopy__(self, memo: dict[int, Any]) -> "GlobalFilter":
        duplicate = object.__new__(type(self))
        memo[id(self)] = duplicate
        for key, value in self.__dict__.items():
            if key != "_frozen":
                duplicate.__dict__[key] = deepcopy(value, memo)
        return duplicate

    def copy_for_plan(self) -> "GlobalFilter":
        """Copy with empty match state, so a plan never writes the caller's object."""
        duplicate = copy(self)
        duplicate.filters = {copy(single) for single in self.filters}
        duplicate.collection = {}
        duplicate.probes = {}
        duplicate.dropped_filters = {}
        duplicate.matched_filter_uuids = set()
        duplicate._warned_divergences = set()
        duplicate._reported_falsy_matches = set()
        duplicate._warned_drops = set()
        return duplicate

    def freeze(self) -> None:
        """Make filters and match state read-only; idempotent."""
        if self.__dict__.get("_frozen"):
            return
        stored = chain(self.filters, *self.collection.values(), *self.probes.values())
        for single in stored:
            single.freeze()
        self.filters = ReadOnlySet(self.filters, "filters")
        self.collection = ReadOnlyDict(
            {key: ReadOnlySet(value, "filters") for key, value in self.collection.items()}, "collection"
        )
        self.probes = ReadOnlyDict({key: ReadOnlySet(value, "filters") for key, value in self.probes.items()}, "probes")
        self.dropped_filters = ReadOnlyDict(self.dropped_filters, "dropped_filters")
        self.matched_filter_uuids = ReadOnlySet(self.matched_filter_uuids, "matched_filter_uuids")
        self._warned_divergences = ReadOnlySet(self._warned_divergences, "warned_divergences")
        self._reported_falsy_matches = ReadOnlySet(self._reported_falsy_matches, "reported_falsy_matches")
        self._warned_drops = ReadOnlySet(self._warned_drops, "warned_drops")
        self.__dict__["_frozen"] = True

    def reset_match_tracking(self) -> None:
        """Every match report is scoped to one engine setup, so a later setup names only what it consulted.
        Each dedupe ledger clears with the facts it guards: one outliving them would lose that report for good."""
        self.matched_filter_uuids.clear()
        self.dropped_filters.clear()
        self._warned_divergences.clear()
        self._warned_drops.clear()
        self._reported_falsy_matches.clear()

    def rehash_stored_filters(self) -> None:
        """Reinsert stored filters whose hashes went stale, so each one is findable in its own set again."""
        # list() forces a rehash; set(value) would reuse the stale stored hashes.
        # Duplicates that became equal again intentionally merge here (same declared filter, same predicate).
        self.collection = {key: set(list(value)) for key, value in self.collection.items()}
        self.probes = {key: set(list(value)) for key, value in self.probes.items()}

    def record_probe(
        self,
        feature_group: type[FeatureGroup],
        filtered_feature_name: FeatureName,
        filtered_feature_uuid: UUID,
        matched_filters: set[SingleFilter],
    ) -> None:
        """Record what a probe matched, empty included."""
        if not self.filters:
            return
        # Rehash via list so hashes are recomputed (update(<set>) reuses the caller's stale ones).
        self.probes.setdefault((feature_group, filtered_feature_name, filtered_feature_uuid), set()).update(
            list(matched_filters)
        )

    def add_filter(
        self, filter_feature: Feature | str, filter_type: str | FilterType, parameter: dict[str, Any]
    ) -> None:
        """
        Adds a `SingleFilter` to the `filters` set based on the provided feature, filter type, and parameters.

        Parameters:
        - filter_feature: The feature or its name used for filtering. It can be a string or a `Feature` object.
            To identify if a filter is used, we need to check if the feature is part of the feature group.
            A `Feature` is stored as a snapshot: identify_matched_filters enriches a per-match deepcopy
            with the filtered feature's options, never the filter stored here.
        - filter_type: The type of filtering operation (e.g., equals, greater than). It can be a string or a `FilterType`.
            This filter_type does not need to match the FilterType, but it should be a string that is meaningful in the concrete
            Featuregroup implementation.
        - parameter: A dictionary of filter-specific options.

        A filter feature pinned to more than one compute framework raises `ComputeFrameworkPinError` here.
        """
        _single_filter = SingleFilter(filter_feature, filter_type, parameter)
        # Validated at declaration time: the raise must not depend on any probe running (#851).
        validate_single_framework_pin(_single_filter.filter_feature)
        self.filters.add(_single_filter)

    def add_filter_to_collection(
        self,
        feature_group: type[FeatureGroup],
        filtered_feature_name: FeatureName,
        single_filter: SingleFilter,
    ) -> None:
        """
        The purpose of the functionality is to store the used filter features for a specific feature group and feature.
        This way we can check after the fact if a feature is a filter feature for a specific feature group.
        """
        if (feature_group, filtered_feature_name) not in self.collection:
            self.collection[(feature_group, filtered_feature_name)] = set([single_filter])
        self.collection[(feature_group, filtered_feature_name)].add(single_filter)

    def identify_matched_filters(
        self,
        feature_group: type[FeatureGroup],
        feat: Feature,
        data_access_collection: DataAccessCollection | None = None,
    ) -> set[SingleFilter]:
        """
        We need to figure out if the filter feature is a part of the feature class and thus can be used as filter.

        This is quite similar to identifying the feature itself.
        The filter feature's feature_group scope is honored via the canonical predicate, as in feature resolution.
        Differences are in details:
            -   we use the options of the feature to enrich the filter feature options,
            -   we set the compute framework of the feature to determine the one of the filter feature,
            -   we consult the capability hook over the frameworks the filter would ride (its pin, else the feature's),
            -   we do not check links, as this is done earlier already and not needed anymore.

        The scope gate runs first and skips silently; every later gate records why it closed at its own
        `continue`, so the gate predicates stay pure for other callers.
        """

        matched_filters: set[SingleFilter] = set()
        for filter in self.filters:
            # We are making a deepcopy so that, we do not change the original filter.
            _filter = deepcopy(filter)
            # Host keys imported below are never the filter feature's own declaration.
            _filter.filter_feature.options.lock_own_keys()
            _filter.filter_feature.options = self.unify_options(
                feat.options, _filter.filter_feature.options, frozenset(feature_group.name_bindings(feat.name))
            )

            # An out-of-scope candidate is skipped silently: never probed, no elimination recorded.
            if self.feature_group_scope(_filter, feature_group) is False:
                continue
            # criteria records its own drops: only it can tell a defect from a decline from a plain non-match.
            token = _PROBE_HOST_KEY.set(feat._input_data_match_key())
            try:
                criteria_matched = self.criteria(feature_group, _filter, data_access_collection)
            finally:
                _PROBE_HOST_KEY.reset(token)
            if not criteria_matched:
                continue
            host_key = feat._input_data_match_key()
            filter_key = _filter.filter_feature._input_data_match_key()
            if host_key is not None and filter_key is not None and host_key != filter_key:
                self._record_near_miss(
                    feature_group,
                    _filter,
                    "input_data",
                    f"filter column is served by {filter_key[1]}, the feature by {host_key[1]}",
                )
                continue
            if self.domain(_filter, feat.domain, feature_group) is False:
                self._record_near_miss(
                    feature_group, _filter, "domain", self._domain_reason(_filter, feat, feature_group)
                )
                continue
            supported = self.capability(_filter, feat, feature_group, part=_filter.output_part)
            if supported is not None and not supported:
                self._record_near_miss(feature_group, _filter, "capability", self._capability_reason(_filter, feat))
                continue
            if self.compute_framework(_filter, feat, supported) is False:
                self._record_near_miss(
                    feature_group, _filter, "framework_pin", self._framework_pin_reason(_filter, feat)
                )
                continue
            # we don't check links, because this is not necessary as this is covered by the feature and feature group before

            # After the gates, against the original declared options: only an attaching filter is described.
            self._warn_on_diverging_options(feature_group, feat.options, filter.filter_feature.options)
            self.matched_filter_uuids.add(filter.uuid)
            matched_filters.add(_filter)
        return matched_filters

    def warn_on_unmatched_filters(self) -> None:
        """Warn once per filter that matched no feature group this setup, naming its nearest miss."""
        messages: list[tuple[str, str]] = []
        for filter in self.filters:
            if filter.uuid in self.matched_filter_uuids:
                continue
            message = f"Filter feature '{filter.name}' matched no feature group."
            nearest = self._nearest_miss(filter.uuid)
            if nearest is not None:
                message += f" Nearest miss: {nearest}"
            messages.append((filter.name, message))
        # `filters` is a set, so the emission is sorted. The name stays primary; the rendered message only breaks
        # the tie, which is what makes two filters sharing one name deterministic.
        for _, message in sorted(messages):
            logger.warning(message)

    def _nearest_miss(self, filter_uuid: UUID) -> str | None:
        """The captured fact of the deepest gate this filter reached, as the shared near-miss bullet."""
        captured = [(key[0], elimination) for key, elimination in self.dropped_filters.items() if key[2] == filter_uuid]
        if not captured:
            return None
        feature_group, elimination = min(captured, key=self._nearest_miss_key)
        return near_miss_text(feature_group.__name__, elimination.stage, elimination.reason, elimination.code)

    @staticmethod
    def _nearest_miss_key(captured: tuple[type[FeatureGroup], Elimination]) -> tuple[int, str, str]:
        """Deepest gate first, then the renderer's own candidate order, so insertion order decides nothing."""
        feature_group, elimination = captured
        name, module = _candidate_sort_key(feature_group)
        return -_STAGE_DEPTH.get(elimination.stage, 0), name, module

    def unify_options(
        self, feat_options: Options, filter_options: Options, host_bound_keys: frozenset[str] = frozenset()
    ) -> Options:
        """Add the host options the filter feature omits, except the host's name-bound keys, never rewriting a
        declared value. Layered on that repair, a best-effort detachment of each imported value: the container spine
        is rebuilt and a Feature leaf copied, as far as ``_isolate_forwarded_value`` reaches. ``rehash_stored_filters``
        covers the Features it misses."""
        memo: dict[int, Any] = {}
        # Preserve each key's category so context keys do not leak into group (issue #712).
        for key, value in feat_options.group.items():
            if key not in filter_options and key not in host_bound_keys:
                filter_options.add_to_group(key, _isolate_forwarded_value(value, memo, _copy_feature_leaf))
                if key in feat_options.non_forwarded_group_keys:
                    filter_options.mark_non_forwarded(key)
        for key, value in feat_options.context.items():
            if key not in filter_options and key not in host_bound_keys:
                filter_options.add_to_context(key, _isolate_forwarded_value(value, memo, _copy_feature_leaf))
        return filter_options

    def _warn_on_diverging_options(
        self, feature_group: type[FeatureGroup] | None, feat_options: Options, filter_options: Options
    ) -> None:
        """Report keys the filter feature declares differently, unless intake provably erases the difference."""
        for key, value in chain(feat_options.group.items(), feat_options.context.items()):
            if key not in filter_options:
                continue
            declared = filter_options[key]
            if declared == value:
                continue
            fill = self._intake_fill(feature_group, key, filter_options)
            if self._converges_at_intake(fill, value):
                continue
            masked_declared, masked_value = redact_option_value(declared), redact_option_value(value)
            if fill is None:
                message = f"Options are not the same. {key} is different. {masked_declared} != {masked_value}"
            else:
                # Name the spec default, which is what the filter feature will actually compute with.
                masked_fill = redact_option_value(fill)
                message = (
                    f"Options are not the same. {key} is different. "
                    f"{masked_declared!r} (intake fills {masked_fill!r}) != {masked_value!r}"
                )
            if message in self._warned_divergences:
                continue
            self._warned_divergences.add(message)
            logger.warning(message)

    @staticmethod
    def _intake_fill(feature_group: type[FeatureGroup] | None, key: str, filter_options: Options) -> Any:
        """The value intake materializes for ``key``, None when it fills nothing.

        Mirrors ``FeatureGroup.options_with_defaults``: a concrete spec default fills a key the spec reads
        as absent. Without a resolving group there is no spec to consult, so nothing is suppressed.
        """
        if feature_group is None:
            return None
        spec = (feature_group.PROPERTY_MAPPING or {}).get(key)
        if spec is None or is_no_default(spec.default) or spec.default is None:
            return None
        # Absence, not None-ness: an allow_explicit_none key is present, so its None survives.
        if option_key_is_present(spec, key, filter_options):
            return None
        return spec.default

    @staticmethod
    def _converges_at_intake(intake_fill: Any, feat_value: Any) -> bool:
        """Does intake fill the filter feature with the feature's own value?

        ``default`` is Any, so safe_field keeps an array-like default from raising out of a decision that
        only picks a log line. An uncomparable default is not convergent and keeps warning.
        """
        if intake_fill is None:
            return False
        return safe_field(lambda: bool(intake_fill == feat_value), False)

    def criteria(
        self,
        feature_group: type[FeatureGroup],
        filter: SingleFilter,
        data_access_collection: DataAccessCollection | None = None,
    ) -> bool:
        """A raising match hook is a non-match for this filter only, mirroring the resolution seam (#845).

        The shared probe owns the window and the containment; this seam keeps the filter policy: no option
        rollback (the hook sees a per-match deepcopy) and a defect outranks a harvested decline. A matcher
        defect warns whatever its exception type, unlike the resolution seam, because nothing else surfaces
        it here. A typed decline can flip an attachment verdict.

        A part match leaves `filter.output_part` set for the engine.

        Mark-or-contain policy: see call_match_hook.
        `filter` must be one of this GlobalFilter's declared filters or a per-match copy of one: the drop ledger
        keys on its uuid.
        """
        reject_reserved_reader_key(filter.filter_feature.options)
        filter.output_part = None
        with feature_group_scope(None, contain_aborts=True):
            probe = probe_match_criteria(
                feature_group,
                filter.filter_feature.name,
                filter.filter_feature.options,
                data_access_collection,
                resolve_parts=True,
            )
        probe_options = filter.filter_feature.options
        host_match_key = _PROBE_HOST_KEY.get()
        if (
            host_match_key is not None
            and is_nominal_subclass(feature_group, _FileSourceFG)
            and probe.rejection is not None
            and host_match_key[1] in probe.rejection.candidates
        ):
            # The column is ambiguous across sources: re-probe pinned to the host's own source.
            probe_options = copy(probe_options)
            probe_options.set(feature_group.pointer_keys()[0], host_match_key[1])
            with feature_group_scope(None, contain_aborts=True):
                probe = probe_match_criteria(
                    feature_group,
                    filter.filter_feature.name,
                    probe_options,
                    data_access_collection,
                    resolve_parts=True,
                )
        # The pair carries credentials: it moves off the options onto the filter feature.
        if probe.written is not None:
            filter.filter_feature.input_data_match = probe.written
        if probe.matcher_error is not None:
            reason = contained_raise_reason(probe.matcher_error)
            self._record_dropped_filter(feature_group, filter, reason)
            return False
        # value_rejection is excluded: its returned is the containment's synthetic None, not the hook's.
        if probe.value_rejection is None and not probe.matched and not isinstance(probe.returned, bool):
            self._report_falsy_match(feature_group, filter, probe.returned)
        if probe.rejection is not None:
            self._record_rejected_filter(feature_group, filter, probe.rejection)
            return False
        filter.output_part = probe.part
        return probe.matched

    @staticmethod
    def _ledger_key(feature_group: type[FeatureGroup], filter: SingleFilter) -> _LedgerKey:
        """The declaring filter's own key; the per-match deepcopy carries the declaration's uuid."""
        return feature_group, filter.name, filter.uuid

    def _record_near_miss(
        self,
        feature_group: type[FeatureGroup],
        filter: SingleFilter,
        stage: EliminationStage,
        reason: str,
        code: DeclineCode | None = None,
    ) -> None:
        """Record the gate one filter lost at against one feature group; the deepest gate reached keeps the key,
        matching how `_nearest_miss` reads the ledger back."""
        key = self._ledger_key(feature_group, filter)
        stored = self.dropped_filters.get(key)
        # A stored defect stays pinned to its key, and equal depth keeps the first fact recorded.
        if stored is None or (
            stored.stage != "matcher_error" and _STAGE_DEPTH.get(stored.stage, 0) < _STAGE_DEPTH.get(stage, 0)
        ):
            self.dropped_filters[key] = Elimination(stage=stage, reason=reason, code=code)

    def _record_rejected_filter(
        self, feature_group: type[FeatureGroup], filter: SingleFilter, rejection: MatchRejection
    ) -> None:
        """Record a typed decline in the same ledger at DEBUG: a deliberate rejection is a near-miss, not a defect."""
        self._record_near_miss(
            feature_group, filter, rejection_elimination_stage(rejection.stage), rejection.reason, rejection.code
        )
        logger.debug(
            "%s rejected filter feature '%s': %s; dropping that filter for this feature group.",
            # A plugin-owned read past the hook call's containment, so it degrades instead of escaping the seam.
            safe_field(lambda: feature_group.get_class_name(), "<unnamed feature group>"),
            filter.name,
            rejection.reason,
        )

    @staticmethod
    def _claim_report_level(reported: set[str], message: str) -> int:
        """Record the line and name its level: WARNING the first time it reads this way, DEBUG for a repeat.

        The key is the rendered text, so a reason the reader can tell apart is never muted into a repeat.
        """
        first = message not in reported
        reported.add(message)
        return logging.WARNING if first else logging.DEBUG

    def _record_dropped_filter(self, feature_group: type[FeatureGroup], filter: SingleFilter, reason: str) -> None:
        """Record the drop over a stored near-miss but never over another defect; the rendered line picks the level.

        The ledger keys per declaration and the report on its own text: two declarations on one column that fail
        the same way read identically and the repeat drops to DEBUG, while a new reason warns on its own.
        """
        key = self._ledger_key(feature_group, filter)
        stored = self.dropped_filters.get(key)
        if stored is None or stored.stage != "matcher_error":
            self.dropped_filters[key] = Elimination(stage="matcher_error", reason=reason)
        # A plugin-owned read past the hook call's containment, so it degrades instead of escaping the seam.
        group_name = safe_field(lambda: feature_group.get_class_name(), "<unnamed feature group>")
        message = (
            f"{group_name} {reason} while matching filter feature '{filter.name}'; "
            "dropping that filter for this feature group."
        )
        logger.log(self._claim_report_level(self._warned_drops, message), message)

    def _report_falsy_match(self, feature_group: type[FeatureGroup], filter: SingleFilter, returned: Any) -> None:
        """Report the detached filter: each distinct rendered line warns once, like `_record_dropped_filter`.

        Both fields are plugin-owned reads and this runs past the hook call's containment, so each degrades alone.
        """
        group_name = safe_field(lambda: feature_group.get_class_name(), "<unnamed feature group>")
        # The type name only: the value's own __repr__ is plugin code and must not run here.
        returned_type = safe_field(lambda: type(returned).__name__, "<unreadable type>")
        message = (
            f"{group_name} returned a falsy non-bool ({returned_type}) while matching filter feature "
            f"'{filter.name}'; that filter is not attached. Return True explicitly to keep it."
        )
        logger.log(self._claim_report_level(self._reported_falsy_matches, message), message)

    def domain(self, filter: SingleFilter, feature_domain: None | Domain, feature_group: type[FeatureGroup]) -> bool:
        # We have matched already the feature group and the feature.
        # Thus, we take the feature group domain if the feature domain is not set.
        group_domain = self._read_group_domain(feature_group)
        feature_or_group_domain = None
        if feature_domain:
            feature_or_group_domain = feature_domain
        else:
            if group_domain is not None and group_domain != Domain.get_default_domain():
                feature_or_group_domain = group_domain

        # no domains given -> ok
        if not filter.filter_feature.domain and not feature_or_group_domain:
            return True

        # In case that filter has no domain given, we assume that the feature domain is the one to take.
        # Else the feature group should not have matched the feature domain and thus, we would not be here.
        if not filter.filter_feature.domain and feature_or_group_domain:
            filter.filter_feature.domain = feature_or_group_domain
            return True

        # In case that the filter has a domain and the feature not, it means that the
        # the feature group domain must be equal to the filter feature domain
        if filter.filter_feature.domain and not feature_domain:
            if group_domain == filter.filter_feature.domain:
                return True

        # both domains same -> ok
        if filter.filter_feature.domain == feature_domain:
            return True

        return False

    @staticmethod
    def _read_group_domain(feature_group: type[FeatureGroup]) -> Domain | None:
        """get_domain() is plugin-owned; a raising or malformed read degrades to None instead of failing the gate."""

        def _read() -> Domain | None:
            return feature_group.get_domain()

        return safe_field(_read, None)

    @staticmethod
    def _domain_reason(filter: SingleFilter, feat: Feature, feature_group: type[FeatureGroup]) -> str:
        """Name the filter feature's declared domain and the domain it lost against."""
        declared = filter.filter_feature.domain
        # Only the drop path reaches this, and the gate reaches it only for a filter that declares a domain.
        assert declared is not None
        if feat.domain is not None:
            compared = feat.domain.name
        else:
            # A plugin-owned read the gate already made; degraded because a log line is not worth a crash.
            # as_str inside the guard: an unvalidated name's own __str__ must not run in the f-string below.
            compared = safe_field(
                lambda: as_str(feature_group.get_domain().name),
                "<unreadable domain>",
                field=f"{feature_group.__name__}.get_domain",
            )
        return f"the filter feature's domain '{declared.name}' does not match '{compared}'"

    def feature_group_scope(self, filter: SingleFilter, feature_group: type[FeatureGroup]) -> bool:
        scope = filter.filter_feature.feature_group_scope
        return scope is None or matches_feature_group_scope(feature_group, scope)

    def capability(
        self,
        filter: SingleFilter,
        feat: Feature,
        feature_group: type[FeatureGroup],
        *,
        part: tuple[str, str] | None = None,
    ) -> set[type[ComputeFramework]] | None:
        """The hook removes rejected frameworks from what the filter would ride, as on the resolution seam.
        Unguarded, unlike `criteria`: a raising hook fails loudly."""
        ride_frameworks = filter.filter_feature.compute_frameworks or feat.compute_frameworks
        if not ride_frameworks:
            return None
        if part is not None:
            return {
                cfw
                for cfw in ride_frameworks
                if feature_group.supports_compute_framework(part[0], filter.filter_feature.options, cfw, part=part[1])
            }
        return {
            cfw
            for cfw in ride_frameworks
            if feature_group.supports_compute_framework(filter.filter_feature.name, filter.filter_feature.options, cfw)
        }

    @staticmethod
    def _capability_reason(filter: SingleFilter, feat: Feature) -> str:
        """Name the rejected ride frameworks, worded exactly as the canonical seam words its own drop."""
        # The accepted subset is empty here, so the rejected set is the ride set: no second ask of the hook.
        ride_frameworks = filter.filter_feature.compute_frameworks or feat.compute_frameworks or set()
        rejected_names = sorted(cfw.get_class_name() for cfw in ride_frameworks)
        return f"supports_compute_framework rejected {rejected_names}"

    def compute_framework(
        self, filter: SingleFilter, feat: Feature, supported: set[type[ComputeFramework]] | None = None
    ) -> bool:
        # case that the filter feature has no cf set -> feature defines it
        if not filter.filter_feature.compute_frameworks:
            # Hash-safe: the target is a per-match deepcopy, added to matched_filters only after all mutations.
            # Adoption owns its set and, on the engine path, carries only the hook-accepted subset, mirroring
            # the canonical seam where identified candidates hold only supported frameworks.
            adopted = supported if supported is not None else feat.compute_frameworks
            filter.filter_feature.compute_frameworks = set(adopted) if adopted is not None else None
            return True

        # A pinned filter must name one of the host's allowed frameworks.
        pin = filter.filter_feature.get_compute_framework()
        return pin in (feat.compute_frameworks or set())

    @staticmethod
    def _framework_pin_reason(filter: SingleFilter, feat: Feature) -> str:
        """Name the filter's pinned framework and the host's allowed set."""
        pin = filter.filter_feature.get_compute_framework()
        allowed = sorted(cfw.get_class_name() for cfw in feat.compute_frameworks or ())
        reason = f"pinned compute framework '{pin.get_class_name()}' is not in the feature's allowed set {allowed}"
        return reason if pin.is_available() else f"{reason}; {unavailable_framework_message(pin).rstrip('.')}"

    def add_time_and_time_travel_filters(
        self,
        event_from: datetime,
        event_to: datetime,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
        max_exclusive: bool = True,
        event_time_column: str | Feature = DefaultOptionKeys.reference_time,
        validity_time_column: str | Feature = DefaultOptionKeys.time_travel,
    ) -> None:
        """
        Adds time-based filters (`event_from`, `event_to`) and optionally time-travel filters (`valid_from`, `valid_to`).
        Ensures that both `valid_from` and `valid_to` are provided together, or raises an error.

        This method is useful for filtering data based on time ranges (event) and validity periods (valid).
            Event Time Filter: For historical data (e.g., checking if a customer had a valid contract at the event time), only the event time filter is needed.

            Time Travel Filter: If prior actions (e.g., payments made before the event) are relevant,
            the time travel filter is required.

            Typically, valid_to matches the event timestamp, but in cases like payment plans, where payments occur after creation, some payments may be excluded based on the valid_to data.

        Parameters:
        - event_from (datetime): Start of the time range (with timezone).
        - event_to (datetime): End of the time range (with timezone).
        - valid_from (datetime | None): Start of the validity period (optional, with timezone).
        - valid_to (datetime | None): End of the validity period (optional, with timezone).
        - max_exclusive (bool): If True, the `event_to` and `valid_to` values are treated as exclusive.
        - event_time_column: the column name for the event time filter. Default is DefaultOptionKeys.reference_time.
        - validity_time_column: the column name for the validity time filter. Default is DefaultOptionKeys.time_travel.

        The bounds stored on the created `single_filters` are tz-aware `datetime` objects normalized to UTC,
        so each filter engine can compare them directly against the framework's native temporal column type
        without re-parsing.
        """

        self._add_range_filter(event_time_column, event_from, event_to, max_exclusive)

        # validate that both valid_from and valid_to are provided together
        if (valid_from is not None and valid_to is None) or (valid_from is None and valid_to is not None):
            raise ValueError("Both `valid_from` and `valid_to` must be provided together, or neither should be.")

        if valid_from and valid_to:
            self._add_range_filter(validity_time_column, valid_from, valid_to, max_exclusive)

    def _add_range_filter(
        self, filter_feature: str | Feature, time_from: datetime, time_to: datetime, max_exclusive: bool
    ) -> None:
        _time_from = GlobalFilter._normalize_to_utc(time_from)
        _time_to = GlobalFilter._normalize_to_utc(time_to)
        self.add_filter(
            filter_feature, FilterType.RANGE, {"min": _time_from, "max": _time_to, "max_exclusive": max_exclusive}
        )

    @staticmethod
    def _normalize_to_utc(time_with_tz: datetime) -> datetime:
        """Validate tz-aware datetime and normalize to UTC for filtering."""
        if time_kind(time_with_tz) is not TimeKind.INSTANT:
            raise ValueError(f"Timezone information is missing in {time_with_tz}")

        normalized = normalize_time_value(time_with_tz)
        assert isinstance(normalized, datetime)
        return normalized

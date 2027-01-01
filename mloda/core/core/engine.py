from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import replace
import heapq
import logging
from typing import Any, cast
from uuid import UUID
import uuid

from mloda.core.abstract_plugins.column_collision_error import ColumnCollisionError
from mloda.core.abstract_plugins.components.index.add_index_feature import create_index_feature
from mloda.core.abstract_plugins.components.index.index import Index
from mloda.core.abstract_plugins.components.input_data.reader_probe import (
    ReaderProbeScope,
    SourceProbeOutcome,
    probe_source_group,
    reader_probe_scope,
)
from mloda.core.abstract_plugins.components.plugin_option.plugin_collector import PluginCollector
from mloda.core.filter.global_filter import GlobalFilter
from mloda.core.prepare.accessible_plugins import EnvironmentPreconditionError, PreFilterPlugins
from mloda.core.prepare.ambiguous_filter import refuse_ambiguous_filters
from mloda.core.abstract_plugins.components.feature_name import FeatureName
from mloda.core.abstract_plugins.components.data_access_collection import (
    DataAccessCollection,
    resolve_connection_handle,
)
from mloda.core.abstract_plugins.components.connection_requirement import ConnectionRequirement
from mloda.core.abstract_plugins.components.data_types import DataType
from mloda.core.abstract_plugins.components.default_options_key import DefaultOptionKeys
from mloda.core.abstract_plugins.components.divergence import Divergence
from mloda.core.abstract_plugins.compute_framework import ComputeFramework
from mloda.core.abstract_plugins.function_extender import (
    Extender,
    ExtenderHook,
    _invoke_extender,
    build_hook_extenders,
)
from mloda.core.abstract_plugins.hook_context import HookContext, _no_rows, instrument
from mloda.core.abstract_plugins.plugin_version import resolve_plugin_version
from mloda.core.abstract_plugins.plan_context import PlanContext
from mloda.core.abstract_plugins.run_context import RunContext
from mloda.core.core.step.feature_group_step import FeatureGroupStep
from mloda.core.prepare.execution_plan import ExecutionPlan
from mloda.core.prepare.graph.build_graph import BuildGraph
from mloda.core.prepare.resolve_graph import ResolveGraph
from mloda.core.prepare.resolve_links import ReaderJoins
from mloda.core.abstract_plugins.implementation import (
    accessible_implementations,
    applying_divergences,
    current_implementations,
    serving_implementation,
)
from mloda.core.abstract_plugins.components.framework_transformer.cfw_transformer import ComputeFrameworkTransformer
from mloda.core.abstract_plugins.components.input_data.file_source import FileSource
from mloda.core.abstract_plugins.components.input_data.read_file_fg import ReadFileFG
from mloda.core.prepare.resolve_implementation_pins import ResolveImplementationPins
from mloda.core.prepare.resolution_failure_renderer import _candidate_sort_key
from mloda.core.prepare.stable_text import stable_text
from mloda.core.runtime.run import ExecutionOrchestrator
from mloda.core.prepare.identify_feature_group import resolve_or_raise
from mloda.core.prepare.input_chain import (
    EnvironmentKey,
    declared_inputs,
    input_features_collection,
    input_resolution_scope,
    normalize_input_name,
    resolution_environment,
)
from mloda.core.prepare.resolution_types import (
    EvaluationResult,
    ResolutionRecord,
)
from mloda.core.runtime.flight.runner_flight_server import ParallelRunnerFlightServer
from mloda.core.abstract_plugins.feature_group import FeatureGroup, format_feature_group_class
from mloda.core.abstract_plugins.components.feature import Feature
from mloda.core.abstract_plugins.components.feature_collection import Features
from mloda.core.abstract_plugins.components.hashable_dict import _deep_equal, _deep_hashable
from mloda.core.abstract_plugins.components.input_data.match_cache import run_match_cache
from mloda.core.abstract_plugins.components.handle_option_names import (
    CONNECTION_HANDLE_OPTION,
    DATA_ACCESS_HANDLE_OPTION,
    HANDLE_OPTION_NAMES,
)
from mloda.core.abstract_plugins.components.options import Options
from mloda.core.abstract_plugins.components.property_spec import (
    declared_split_keys,
    group_only_keys,
    group_scoped_keys,
    routing_keys,
    runtime_parameter_keys,
    unforwarded_keys,
)
from mloda.core.abstract_plugins.components.input_data.source_feature_group import SourceFeatureGroup
from mloda.core.abstract_plugins.components.credential_scrub import scrub_credentials
from mloda.core.abstract_plugins.components.credential_handle import (
    credential_handle_keys,
    refuse_credential_option_values,
    refuse_unread_pointer_credentials,
    validate_credential_handles,
)
from mloda.core.abstract_plugins.components.link import JoinType, Link
from mloda.core.abstract_plugins.components.match_rejection import collect_match_rejections
from mloda.core.abstract_plugins.components.input_data.claim_route import (
    current_feature_group_scope,
    feature_group_scope,
)
from mloda.core.abstract_plugins.components.match_hook import call_match_hook
from mloda.core.abstract_plugins.components.validators.link_validator import LinkValidator
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser import (
    COLUMN_SEPARATOR,
    FeatureChainParser,
)
from mloda.core.abstract_plugins.components.feature_chainer.feature_chain_parser_mixin import FeatureChainParserMixin
from mloda.core.abstract_plugins.components.feature_chainer.parsed_feature_name import NameResolution
from mloda.core.abstract_plugins.components.utils import is_nominal_subclass, safe_field


logger = logging.getLogger(__name__)


def _typed_reuse_key(feature: Feature) -> tuple[str, str]:
    return str(feature.data_type), stable_text(feature.child_options)


class Engine:
    def __init__(
        self,
        features: Features,
        compute_frameworks: set[type[ComputeFramework]],
        links: set[Link] | None,
        data_access_collection: DataAccessCollection | None = None,
        global_filter: GlobalFilter | None = None,
        plugin_collector: PluginCollector | None = None,
        column_ordering: str | None = None,
        function_extender: set[Extender] | None = None,
        plan_context: PlanContext | None = None,
        framework_preference: Mapping[type[ComputeFramework], int] | None = None,
        output_framework: type[ComputeFramework] | None = None,
        request_aliases: Sequence[tuple[Feature, Feature]] = (),
    ) -> None:
        self.output_framework = output_framework
        self.transformer = ComputeFrameworkTransformer()
        self.framework_positions: Mapping[type[ComputeFramework], int] = framework_preference or {}
        self.filter_ties: list[tuple[UUID, UUID]] = []
        # (host uuid, link key or index feature uuid) pairs.
        self.key_ties: list[tuple[UUID, UUID]] = []
        self.variant_blocks: dict[UUID, dict[type[ComputeFramework], tuple[Divergence, ...]]] = {}
        self.connection_dropped: dict[UUID, frozenset[type[ComputeFramework]]] = {}
        self.connection_reasons: dict[UUID, dict[type[ComputeFramework], str]] = {}
        # setup variables which track the primary sources and the compute platforms
        self.function_extender = function_extender if function_extender is not None else set()
        self._hook_extenders = build_hook_extenders(self.function_extender)
        self.plan_context = plan_context
        self.run_context = RunContext(plan_id=plan_context.plan_id if plan_context else None)
        # Holds the Feature objects ResolveComputeFrameworks.links rewrites: hash-stale after planning, so only read it before planning (as today).
        self.feature_group_collection: dict[type[FeatureGroup], set[Feature]] = defaultdict(set)

        # use global filters
        self.global_filter = global_filter

        # Tracks feature relation to its parents
        self.feature_link_parents: dict[UUID, set[UUID]] = defaultdict(set)

        # get accessible feature groups and their compute platforms
        pre_filter = PreFilterPlugins(compute_frameworks, plugin_collector)
        self.accessible_plugins = pre_filter.get_accessible_plugins()
        self.implementations = pre_filter.implementations
        self._connection_frameworks = sorted(
            {
                cfw
                for cfws in self.accessible_plugins.values()
                for cfw in cfws
                if cfw.connection_requirement() is not ConnectionRequirement.NONE
            },
            key=lambda cfw: cfw.get_class_name(),
        )
        self.excluded_feature_groups = pre_filter.excluded_feature_groups
        # get links
        LinkValidator.validate_links(links)
        self.links = set(links) if links is not None else None
        # The links each consumer declares on its own inputs; an input is shared, so its own link is the first reader's.
        self.declared_joins: dict[UUID, list[tuple[UUID, Link | None, Index | None]]] = {}

        self.data_access_collection = data_access_collection
        self.column_ordering = column_ordering
        self.request_feature_order: list[str] = [str(f.name) for f in features]
        self._dual_consumption_warned: set[tuple[str, str, frozenset[str]]] = set()
        self._property_mapping_keys_cache: dict[type[FeatureGroup], frozenset[str]] = {}
        # Intake materialization memo: the strong source reference keeps its id stable, so features
        # sharing one pre-default Options share one effective Options.
        self._intake_options_memo: dict[tuple[type[FeatureGroup], int, Any], tuple[Options, Options]] = {}
        # Declared (pre-default) options per uuid for the default-equivalent merge warning; injected twins record none.
        self._declared_options_by_uuid: dict[UUID, Options] = {}
        # Pre-default key presence per (consumer, input) pair, for context delivery diagnostics only.
        self._configured_option_keys_by_pair: dict[tuple[UUID, UUID], set[str]] = defaultdict(set)
        # Per feature uuid, its input names (None: root; no entry: injected filter or index, unless a made link key).
        self.resolved_input_feature_names: dict[UUID, frozenset[str] | None] = {}
        # Per link key uuid, (group, host's declared options, host's path), until _plan_made_link_keys sees it.
        self._unplanned_link_keys: dict[UUID, tuple[type[FeatureGroup], Options, tuple[str, ...]]] = {}
        # Per feature uuid, the sorted columns its declared inputs bind to in the incoming data.
        self.input_feature_columns: dict[UUID, tuple[str, ...]] = {}
        # Per consumer uuid, the names of its inputs declared with forward_group=False.
        self.forward_false_inputs: dict[UUID, frozenset[str]] = {}
        # Per merged-away feature uuid, the uuid of the feature it merged into.
        self._intake_survivors: dict[UUID, UUID] = {}
        # Per input uuid, (consumer, directive, key) of the handle option a directive kept off it.
        self.handle_kept_off: dict[UUID, tuple[str, str, str]] = {}
        # Per input uuid, the reasons its REQUIRED frameworks found no connection; refused if it is a root.
        self.handle_ambiguous: dict[UUID, str] = {}
        # Per feature uuid, the cascade_context_keys it had when its inputs were resolved.
        self._cascade_keys_at_resolution: dict[UUID, frozenset[str]] = {}
        # Per surviving feature uuid, the parents its winning group replaced, unioned over merged duplicates.
        self.specialized_from: dict[UUID, tuple[type[FeatureGroup], ...]] = {}
        self.resolution_records: list[ResolutionRecord] = []
        # Plan request objects, and the caller aliases of them, by id; an input_features return of one plans into it.
        self._requested: dict[int, Feature] = {}
        # Clean snapshots by plan object id; a key means the plan object was already reached once.
        self._snapshots: dict[int, Feature] = {}
        with run_match_cache(), accessible_implementations(self.implementations), input_resolution_scope(self):
            self.execution_planner = self.create_setup_execution_plan(features, request_aliases)
        if self.function_extender:
            self.run_context = replace(self.run_context, plugin_versions=self._resolve_plugin_versions())
        self.connections = self._resolve_connections()
        self.output_connection = self._resolve_output_connection()
        self.execution_planner.freeze()

    def _resolve_plugin_versions(self) -> dict[str, str | None] | None:
        """Resolves each planned feature group module's owning-distribution version at plan time, so hooks only read it."""
        versions = {
            step.feature_group.__module__: resolve_plugin_version(step.feature_group.__module__)
            for step in self.execution_planner
            if isinstance(step, FeatureGroupStep)
        }
        return versions or None

    def _resolve_output_connection(self) -> Any:
        """Resolve the output_framework connection, needed only when a requested step's result is converted."""
        if self.output_framework is None:
            return None
        output = self.output_framework
        converting = [
            step
            for step in self.execution_planner
            if isinstance(step, FeatureGroupStep)
            and step.features.get_initial_requested_features()
            and step.compute_framework.expected_data_framework() is not output.expected_data_framework()
        ]
        if not converting:
            return None
        dac = self.data_access_collection
        picked = [
            output.pick_connection_from_dac(dac, s.features.options) if dac is not None else None for s in converting
        ]
        connection = picked[0]
        if any(other is not connection for other in picked):
            handles = sorted({str(self._resolve_handle(output, s.features.options)[0]) for s in converting})
            raise ValueError(
                f"The results converted to output_framework {output.get_class_name()} select different connections: "
                + " and ".join(f"'{h}'" for h in handles)
                + "."
            )
        if connection is None and output.connection_requirement() is ConnectionRequirement.REQUIRED:
            labels = dict.fromkeys(
                f"{s.feature_group.get_class_name()} on {s.compute_framework.get_class_name()}" for s in converting
            )
            steps = ", ".join(labels)
            raise EnvironmentPreconditionError(
                f"The result of {steps} converts to output_framework {output.get_class_name()}, "
                "which needs a connection, so add a matching connection to the DataAccessCollection.",
                partial_records=self.resolution_records,
            )
        return connection

    def _resolve_connections(self) -> dict[str, Any]:
        """Map each handle a step uses to its DataAccessCollection connection.

        Raises EnvironmentPreconditionError when a converting hop into a REQUIRED-connection framework has none.
        """
        for tfs in self.execution_planner.tfs_collection.values():
            if (
                tfs.connection_handle is None
                and tfs.to_framework.connection_requirement() is ConnectionRequirement.REQUIRED
                and tfs.from_framework.expected_data_framework() is not tfs.to_framework.expected_data_framework()
            ):
                raise EnvironmentPreconditionError(
                    f"The transform from {tfs.from_feature_group.get_class_name()} on "
                    f"{tfs.from_framework.get_class_name()} to {tfs.to_feature_group.get_class_name()} on "
                    f"{tfs.to_framework.get_class_name()} needs a connection, so add a matching connection "
                    "to the DataAccessCollection.",
                    partial_records=self.resolution_records,
                )
        dac = self.data_access_collection
        if dac is None:
            return {}
        handles = {step.connection_handle for step in self.execution_planner if step.connection_handle is not None}
        return {handle: dac.connections[handle] for handle in sorted(handles)}

    def get_function_extender(self, hook: ExtenderHook) -> Extender | None:
        """Select the extender(s) registered for hook, from the table built at init."""
        return self._hook_extenders.get(hook)

    def compute(
        self,
        flight_server: ParallelRunnerFlightServer | None = None,
        data_access_collection: DataAccessCollection | None = None,
    ) -> ExecutionOrchestrator:
        """Build the run's orchestrator; a passed collection overrides the engine's for this run only."""
        orchestrator = ExecutionOrchestrator(
            self.execution_planner,
            flight_server,
            column_ordering=self.column_ordering,
            request_feature_order=self.request_feature_order,
            connections=self.connections,
            run_context=self.run_context,
            output_framework=self.output_framework,
            output_connection=self.output_connection,
            data_access_collection=(
                self.data_access_collection if data_access_collection is None else data_access_collection
            ),
            transformer=self.transformer,
        )
        if isinstance(orchestrator, ExecutionOrchestrator):
            return orchestrator
        raise ValueError("ExecutionOrchestrator setup failed.")

    def create_setup_execution_plan(
        self, features: Features, request_aliases: Sequence[tuple[Feature, Feature]] = ()
    ) -> ExecutionPlan:
        if self.global_filter:
            self.global_filter.reset_match_tracking()

        match_extender = self.get_function_extender(ExtenderHook.INPUT_DATA_MATCH)
        plan = self.plan_context
        probe_scope = (
            None
            if match_extender is None
            else ReaderProbeScope(
                match_extender,
                self.run_context.plan_id,
                plan.tenant_id if plan else None,
                plan.project_id if plan else None,
                plan.principal if plan else None,
            )
        )
        self._requested = {id(f): f for f in features.collection}
        self._requested.update({id(caller): plan_object for caller, plan_object in request_aliases})
        self._snapshots = {}
        with reader_probe_scope(probe_scope):
            self.setup_features_recursion(features)
            self._plan_made_link_keys()
        self._merge_domain_twins()
        self._fold_into_narrower_twins()
        with reader_probe_scope(probe_scope):
            self._load_result_index_columns()

        self._warn_on_uncascaded_context()
        if self.global_filter:
            self.global_filter.warn_on_unmatched_filters()
        self._requested = {}
        self._snapshots = {}

        graph_builder = BuildGraph(self.feature_link_parents, self.feature_group_collection)
        graph_builder.build_graph_from_feature_links()
        graph = graph_builder.graph

        pin_frameworks: dict[UUID, frozenset[type[ComputeFramework]]] = {}
        pinned: set[UUID] = set()
        if any(node.feature.implementation_pin is not None for node in graph.nodes.values()):
            pin_frameworks, pinned = ResolveImplementationPins(
                graph, self.implementations, variant_blocks=self.variant_blocks
            ).resolve()

        reader_joins = self._reader_joins()
        # resolve graph into a queue
        resolver = ResolveGraph(
            graph,
            self.links,
            self.filter_ties,
            self.framework_positions,
            output_framework=self.output_framework,
            connection_dropped=self.connection_dropped,
            pin_frameworks=pin_frameworks,
            pinned=pinned,
            implementations=self.implementations,
            handle_of=self._resolve_handle,
            connection_reasons=self.connection_reasons,
            reader_joins=reader_joins,
        )
        resolver.create_initial_queue()

        resolver.set_nodes_per_feature_group()

        planned_queue = resolver.resolve_links()
        self._split_root_twins_by_context()
        self._split_twins_contradicting_the_name()
        self._reject_twins_sharing_a_frame()
        if self.global_filter:
            refuse_ambiguous_filters(self.global_filter, graph, self._intake_survivors)
        resolver.resolver_links.warn_on_unjoined_links()

        planned_queue = resolver.resolver_compute_framework.links(
            planned_queue, resolver.resolver_links.get_link_trekker()
        )

        if self.global_filter:
            # Setup still shifts a stored hash: a copied option Feature reaches the host's Feature via child_options.
            self.global_filter.rehash_stored_filters()

        execution_planner = ExecutionPlan(
            self.global_filter,
            self.resolved_input_feature_names,
            {
                uuid: tuple(f"{c.__module__}.{c.__qualname__}" for c in classes)
                for uuid, classes in self.specialized_from.items()
            },
            self.implementations,
            self.data_access_collection,
            input_feature_columns=self.input_feature_columns,
            filter_ties=self.filter_ties,
            key_ties=self.key_ties,
            reader_indexes={reader: joins.indexes for reader, joins in reader_joins.items()},
        )
        execution_planner.create_execution_plan(
            planned_queue,
            graph,
            resolver.resolver_links.get_link_trekker(),
            resolver.resolver_compute_framework.get_declared_frameworks(),
        )
        return execution_planner

    def _reader_joins(self) -> dict[UUID, ReaderJoins]:
        """What each planned consumer wrote on its inputs, under the uuids of the features that survived merging."""

        def final(uid: UUID) -> UUID:
            while (survivor := self._intake_survivors.get(uid, uid)) != uid:
                uid = survivor
            return uid

        joins: dict[UUID, ReaderJoins] = {}
        for reader, inputs in self.declared_joins.items():
            joins.setdefault(
                final(reader),
                ReaderJoins(
                    links=[link for _, link, _ in inputs if link is not None],
                    indexes={final(uid): index for uid, _, index in inputs if index is not None},
                ),
            )
        return joins

    def setup_features_recursion(
        self,
        features: Features,
        requested: bool = True,
        depth: int = 0,
        consumer: str | None = None,
        path: tuple[str, ...] = (),
    ) -> None:
        # Register every sibling's own link before processing any, so index injection and feature-group
        # resolution see the whole batch regardless of order. Does not cover a link nested in a
        # co-sibling's input_features() subtree (see xfail
        # test_same_class_feature_link_nested_in_co_siblings_input_features_is_not_seen_in_time): only
        # index injection could defer that way, since identify_feature_group.py's
        # _filter_feature_group_by_links gate runs during resolution itself, before recursion completes.
        for feature in features:
            self.add_feature_link_to_links(feature)
        for feature in self._consumers_first(features) if depth == 0 else features:
            if depth == 0:
                self._snapshot(feature)
            # Stamped right before resolution: a reused instance must name this consumer, not an earlier one.
            feature.resolving_consumer = consumer
            feature.resolving_path = path
            self._process_feature(feature, features, requested, depth)

    def _snapshot(self, plan_object: Feature) -> None:
        """Take the plan object's clean snapshot on first reach."""
        if id(plan_object) not in self._snapshots:
            snapshot = plan_object.copy_for_plan()
            snapshot.initial_requested_data = False
            self._snapshots[id(plan_object)] = snapshot

    def _plan_input(self, entry: Feature | str) -> Feature | str:
        """Resolve a returned request object: the plan object on first reach, a clean snapshot copy after."""
        if not isinstance(entry, Feature) or id(entry) not in self._requested:
            return entry
        plan_object = self._requested[id(entry)]
        if id(plan_object) not in self._snapshots:
            self._snapshot(plan_object)
            return plan_object
        return self._snapshots[id(plan_object)].copy_for_plan()

    @staticmethod
    def _kahn(edges: list[set[int]]) -> list[int]:
        """Topological order, lowest ready index first; nodes on or behind a cycle are omitted."""
        indegree = [0] * len(edges)
        for targets in edges:
            for t in targets:
                indegree[t] += 1
        ready = [i for i, d in enumerate(indegree) if d == 0]
        heapq.heapify(ready)
        order: list[int] = []
        while ready:
            i = heapq.heappop(ready)
            order.append(i)
            for t in edges[i]:
                indegree[t] -= 1
                if indegree[t] == 0:
                    heapq.heappush(ready, t)
        return order

    @staticmethod
    def _reachable(adj: list[set[int]], start: int) -> set[int]:
        """Nodes reachable from start along adj, including start."""
        seen = {start}
        stack = [start]
        while stack:
            for t in adj[stack.pop()]:
                if t not in seen:
                    seen.add(t)
                    stack.append(t)
        return seen

    def _consumers_first(self, features: Features) -> list[Feature]:
        """Each request precedes the requested Features its options name; those naming a shared one keep listed order."""
        requests = list(features)
        index = {id(r): i for i, r in reversed(list(enumerate(requests)))}
        edges: list[set[int]] = [set() for _ in requests]
        for i, request in enumerate(requests):
            seen: set[int] = set()
            stack: list[Any] = [request.options.group, request.options.context]
            while stack:
                value = stack.pop()
                if id(value) in seen:
                    continue
                seen.add(id(value))
                if isinstance(value, Feature):
                    plan_object = self._requested.get(id(value))
                    if plan_object is not None:
                        target = index.get(id(plan_object))
                        if target is not None and target != i:
                            edges[i].add(target)
                    else:
                        stack.extend((value.options.group, value.options.context))
                elif isinstance(value, dict):
                    stack.extend(value.values())
                elif isinstance(value, (list, tuple, set, frozenset)):
                    stack.extend(value)
        stuck = set(range(len(requests))).difference(self._kahn(edges))
        consumers: dict[int, list[int]] = {}
        reverse: list[set[int]] = [set() for _ in requests]
        for i, targets in enumerate(edges):
            for t in targets:
                consumers.setdefault(t, []).append(i)
                reverse[t].add(i)
        naming = [set(targets) for targets in edges]
        for j in range(len(requests)):
            if j in stuck:
                continue
            earlier = sorted({i for t in naming[j] for i in consumers[t] if i < j and i not in stuck}, reverse=True)
            if not earlier:
                continue
            ahead = self._reachable(edges, j)
            behind = self._reachable(reverse, j)
            for i in earlier:
                if i in ahead or i in behind:
                    continue
                edges[i].add(j)
                reverse[j].add(i)
                behind |= self._reachable(reverse, i)
        order = self._kahn(edges)
        placed = set(order)
        order.extend(i for i in range(len(requests)) if i not in placed)
        return [requests[i] for i in order]

    def _process_feature(self, feature: Feature, features: Features, requested: bool, depth: int = 0) -> None:
        """Processes a single feature by delegating tasks to helper methods."""

        # Feature-group matchers write into the options; those writes are never the feature's own declaration.
        feature.options.lock_own_keys()
        self._raise_on_connection_in_options(feature)
        feature_group_class, compute_frameworks, result = self._identify_feature_group_and_frameworks(feature, depth)
        self.resolution_records.append(ResolutionRecord(str(feature.name), requested, result))
        self._warn_on_dual_option_consumption(feature, feature_group_class)
        feature_group = feature_group_class()

        self._set_feature_name(feature, feature_group, result.output_parts.get(feature_group_class))
        self._set_compute_framework_and_data_type(feature, compute_frameworks, feature_group_class)
        if blocks := result.variant_blocks.get(feature_group_class):
            self.variant_blocks[feature.uuid] = blocks

        feature.result_index_columns = self._result_index_columns(feature, feature_group, feature_group_class)

        # Stash the declared pre-default options: dependency declaration and child inheritance observe
        # them; intake materialization canonicalizes default-equivalent twins.
        declared_options = feature.options
        own_uuid = feature.uuid
        added = self.add_feature_to_collection(
            feature_group_class,
            feature,
            features.child_uuid,
            specialized_from=result.specialized_from,
            check_cascade=True,
        )

        if added:
            self._plan_inputs(feature_group_class, feature, declared_options, depth, feature.resolving_path)

        if self.global_filter:
            # A request merged into an injected twin hosts its filters under its own uuid, as any duplicate does.
            host = feature
            if feature.uuid != own_uuid:
                host = copy(feature)
                host.uuid = own_uuid
            self._add_filter_feature(feature_group_class, feature_group, host, features)

        if feature_group.index_columns():
            self._add_index_feature(feature_group_class, feature_group, feature, features)
        elif self.links:
            self._add_index_feature_from_links(feature_group_class, feature_group, feature, features)

    def _plan_inputs(
        self,
        feature_group_class: type[FeatureGroup],
        feature: Feature,
        declared_options: Options,
        depth: int,
        path: tuple[str, ...],
    ) -> None:
        self._cascade_keys_at_resolution[feature.uuid] = feature.options.cascade_context_keys
        input_names = self._handle_input_features_recursion(
            feature_group_class,
            feature.uuid,
            declared_options,
            feature.name,
            parent_domain=feature.domain.name if feature.domain else None,
            depth=depth,
            path=path,
        )
        self.resolved_input_feature_names[feature.uuid] = input_names
        if input_names is None:
            refuse_unread_pointer_credentials(feature_group_class, declared_options)

    def _plan_made_link_keys(self) -> None:
        """Plan the inputs of link keys their group makes; planning them can add further keys."""
        while self._unplanned_link_keys:
            uuid = next(iter(self._unplanned_link_keys))
            group, options, path = self._unplanned_link_keys.pop(uuid)
            if uuid in self.resolved_input_feature_names:
                continue
            key = next(f for f in self.feature_group_collection[group] if f.uuid == uuid)
            if self._makes_link_key(group, key, options):
                self._plan_inputs(group, key, options, 0, path)

    def _makes_link_key(self, group: type[FeatureGroup], key: Feature, options: Options) -> bool:
        """Whether the group claims the key and each of its declared inputs resolves; commits nothing."""

        def makes() -> bool:
            hook = call_match_hook(group, key.name, options._fork(), self.data_access_collection, resolve_parts=True)
            if not hook.matched:
                return False
            probe = key.copy_for_plan()
            probe.options = options._fork()
            entries = declared_inputs(self._input_environment(), group, probe.options, key.name)
            for entry in input_features_collection(group, entries, probe) if entries else ():
                entry.options.lock_own_keys()
                entry.resolving_consumer = group.get_class_name()
                entry.resolving_path = (str(key.name),)
                self._resolve_input_candidate(entry, self.links, 1)
            return bool(entries)

        # Contained on purpose, aborts too: such a key comes from the source as before.
        return safe_field(makes, False)

    def _set_feature_name(
        self, feature: Feature, feature_group: FeatureGroup, output_part: tuple[str, str] | None
    ) -> None:
        """Rename the feature to its base name and record the requested output part."""
        normalize_input_name(self._input_environment(), feature, feature_group, output_part)

    def _input_environment(self) -> EnvironmentKey:
        return resolution_environment(
            self.accessible_plugins, self.links, self.data_access_collection, self.excluded_feature_groups
        )

    def _set_compute_framework_and_data_type(
        self,
        feature: Feature,
        compute_frameworks: set[type[ComputeFramework]],
        feature_group_class: type[FeatureGroup],
    ) -> None:
        """Sets the compute framework and data type for the feature."""
        feature = self.set_compute_framework(feature, compute_frameworks, feature_group_class)
        feature.data_type = self.set_data_type(feature, feature_group_class)

    def _property_mapping_keys(self, feature_group_class: type[FeatureGroup]) -> frozenset[str]:
        """Returns the PROPERTY_MAPPING keys of a feature group class as a frozenset of str."""
        cached = self._property_mapping_keys_cache.get(feature_group_class)
        if cached is not None:
            return cached
        keys = feature_group_class.declared_option_keys()
        self._property_mapping_keys_cache[feature_group_class] = keys
        return keys

    def _warn_on_dual_option_consumption(self, feature: Feature, feature_group_class: type[FeatureGroup]) -> None:
        """Warns when a forwarded option key is declared by both the consumer and the resolved child group."""
        if not feature.consumer_attributions or not feature.options.inherited_group_keys:
            return
        child_keys = self._property_mapping_keys(feature_group_class)
        child_class_name = feature_group_class.get_class_name()
        for consumer_name, entry_keys in feature.consumer_attributions:
            overlap = entry_keys & child_keys
            if not overlap:
                continue
            warned_key = (consumer_name, child_class_name, overlap)
            if warned_key in self._dual_consumption_warned:
                continue
            self._dual_consumption_warned.add(warned_key)
            logger.warning(
                f"Option key(s) {sorted(overlap)} forwarded from consumer feature group "
                f"{consumer_name} to input feature '{feature.name}' resolved by "
                f"{child_class_name} are declared in the PROPERTY_MAPPING of both feature "
                f"groups, so the forwarded value now configures both. If this is unintended, set "
                f"forward_group_exclude={{...}}, an allowlist, or forward_group=False on the child in "
                f"input_features."
            )

    def _warn_on_uncascaded_context(self) -> None:
        """Warn when a requested local context misses a resolved group-scoped consumer."""
        candidates = [
            (group, feature, keys)
            for group, features in self.feature_group_collection.items()
            for feature in features
            if feature.initial_requested_data
            and (
                keys := feature.options.own_context_keys
                - feature.options.cascade_context_keys
                - self._property_mapping_keys(group)
            )
        ]
        if not candidates:
            return
        resolved = {
            feature.uuid: (group, feature)
            for group, features in self.feature_group_collection.items()
            for feature in features
        }
        missing: set[str] = set()
        requested_names: set[str] = set()
        input_groups: set[str] = set()
        refused: set[str] = set()
        for group, feature, keys in candidates:
            pending = [(feature.uuid, parent) for parent in self.feature_link_parents.get(feature.uuid, ())]
            seen: set[tuple[UUID, UUID]] = set()
            while pending:
                pair = pending.pop()
                if pair in seen:
                    continue
                seen.add(pair)
                uuid = pair[1]
                input_group, input_feature = resolved[uuid]
                candidate_keys = keys & group_scoped_keys(input_group).keys()
                if candidate_keys:
                    configured = self._configured_option_keys_by_pair.get(pair, ())
                    restricted = group_only_keys(input_group).keys() | credential_handle_keys(input_group)
                for key in candidate_keys:
                    if key in configured:
                        continue
                    if key in input_feature.options and _deep_equal(
                        input_feature.options.get(key), feature.options.context[key]
                    ):
                        continue
                    missing.add(key)
                    requested_names.add(str(feature.name))
                    input_groups.add(input_group.get_class_name())
                    if key in restricted:
                        refused.add(key)
                pending.extend((uuid, parent) for parent in self.feature_link_parents.get(uuid, ()))
        if not missing:
            return
        remedies = []
        plain = sorted(missing - refused)
        if plain:
            remedies.append(f"Pass {plain} in Options(group=...) or list them in cascade_context_keys.")
        if refused:
            remedies.append(
                f"Pass {sorted(refused)} in Options(group=...); a group-only or credential handle key is "
                "refused in the context."
            )
        logger.warning(
            "Context option(s) %s of requested feature(s) %s do not reach "
            "input feature group(s) %s, which declare them as group options. %s",
            sorted(missing),
            sorted(requested_names),
            sorted(input_groups),
            " ".join(remedies),
        )

    def _identify_feature_group_and_frameworks(
        self, feature: Feature, depth: int = 0
    ) -> tuple[type[FeatureGroup], set[type[ComputeFramework]], EvaluationResult]:
        """Identify the winning feature group via the shared helper; on failure it raises the enriched error."""
        extender = self.get_function_extender(ExtenderHook.FEATURE_GROUP_MATCHED)
        if extender is None:
            result = resolve_or_raise(
                feature,
                self.accessible_plugins,
                self.links,
                self.data_access_collection,
                partial_records=self.resolution_records,
                excluded=self.excluded_feature_groups,
                _input_resolver=self._resolve_input_candidate,
                _input_depth=depth,
            )
        else:
            result = self._resolve_with_match_hook(extender, feature, depth)
        feature_group_class, compute_frameworks = next(iter(result.identified.items()))
        return feature_group_class, compute_frameworks, result

    def _resolve_input_candidate(self, feature: Feature, links: set[Link] | None, depth: int) -> EvaluationResult:
        """Use the run's match extender for an input attempt, without committing nodes or records."""
        extender = self.get_function_extender(ExtenderHook.FEATURE_GROUP_MATCHED)
        if extender is not None:
            return self._resolve_with_match_hook(extender, feature, depth, probe=True, links=links)
        return resolve_or_raise(
            feature,
            self.accessible_plugins,
            links,
            self.data_access_collection,
            excluded=self.excluded_feature_groups,
            _input_resolver=self._resolve_input_candidate,
            _input_depth=depth,
        )

    def _resolve_with_match_hook(
        self,
        extender: Extender,
        feature: Feature,
        depth: int,
        *,
        probe: bool = False,
        links: set[Link] | None = None,
    ) -> EvaluationResult:
        """Run resolve_or_raise through the extender under a HookContext.
        feature_group_class is None until the match resolves, then written post-hoc."""
        plan = self.plan_context
        context = HookContext(
            hook=ExtenderHook.FEATURE_GROUP_MATCHED,
            feature_group_class=None,
            feature_group_version=None,
            plugin_version=None,
            feature_names=(str(feature.name),),
            input_features=None,
            compute_framework_name=None,
            run_id=None,
            plan_id=self.run_context.plan_id,
            carrier=None,
            tenant_id=plan.tenant_id if plan else None,
            project_id=plan.project_id if plan else None,
            principal=plan.principal if plan else None,
            worker_index=None,
            plan_feature_count=len(self.resolution_records),
            plan_node_count=sum(len(features) for features in self.feature_group_collection.values()),
            plan_depth=depth,
        )

        def _resolve(*args: Any, **kwargs: Any) -> EvaluationResult:
            result = resolve_or_raise(*args, **kwargs)
            winner = next(iter(result.identified.items()))[0]
            # Sealed fields: the engine alone writes these post-hoc, bypassing the frozen guard.
            object.__setattr__(context, "feature_group_class", f"{winner.__module__}.{winner.__qualname__}")
            object.__setattr__(
                context,
                "specialized_from",
                tuple(sorted(f"{c.__module__}.{c.__qualname__}" for c in result.specialized_from)),
            )
            return result

        with context.activate():
            return cast(
                EvaluationResult,
                _invoke_extender(
                    extender,
                    instrument(context, _resolve, row_count=_no_rows),
                    feature,
                    self.accessible_plugins,
                    links if probe else self.links,
                    self.data_access_collection,
                    partial_records=() if probe else self.resolution_records,
                    excluded=self.excluded_feature_groups,
                    _input_resolver=self._resolve_input_candidate,
                    _input_depth=depth,
                ),
            )

    def _add_index_feature(
        self,
        feature_group_class: type[FeatureGroup],
        feature_group: FeatureGroup,
        feature: Feature,
        features: Features,
    ) -> None:
        indexes = feature_group_class.index_columns()
        if indexes is None:
            raise ValueError(f"Feature group {format_feature_group_class(feature_group_class)} has no indexes defined.")

        if self.links is None:
            return

        for index in indexes:
            self._process_index_feature(feature_group_class, feature_group, feature, features, index)

    def _link_sides(self, link: Link, feature_group_class: type[FeatureGroup], feature: Feature) -> tuple[bool, bool]:
        """Sides match by class or subclass; discriminators narrow only when the class matches both sides."""
        left = is_nominal_subclass(feature_group_class, link.left_feature_group)
        right = is_nominal_subclass(feature_group_class, link.right_feature_group)

        if left and right:
            left = link.left_discriminator is None or Link.matches_discriminator(
                link.left_discriminator, feature.options
            )
            right = link.right_discriminator is None or Link.matches_discriminator(
                link.right_discriminator, feature.options
            )

        return left, right

    @staticmethod
    def _link_may_raise(link: Link, feature: Feature, discriminator: dict[str, Any] | None, one_sided: bool) -> bool:
        """A missing link key column is an error for a matched discriminator or a one-sided link the feature declares."""
        matched = bool(discriminator and Link.matches_discriminator(discriminator, feature.options))
        return matched or (one_sided and feature.link == link)

    def _add_index_feature_from_links(
        self,
        feature_group_class: type[FeatureGroup],
        feature_group: FeatureGroup,
        feature: Feature,
        features: Features,
    ) -> None:
        """Adds index features derived from JoinSpec links when the feature group has no index_columns defined."""
        if self.links is None:
            return

        # A feature that is a key itself gets no other key, except of a link its consumer chose for it.
        is_key = False
        sides = []
        for link in self.links:
            if link.jointype in (JoinType.APPEND, JoinType.UNION):
                continue
            left, right = self._link_sides(link, feature_group_class, feature)
            for matched, index, discriminator in (
                (left, link.left_index, link.left_discriminator),
                (right, link.right_index, link.right_discriminator),
            ):
                if matched and feature.name in index.index:
                    is_key = True
                elif matched:
                    sides.append((link, index, self._link_may_raise(link, feature, discriminator, left != right)))

        chosen = {f.link for f in features.collection}
        read = {str(f.name) for f in features.collection}
        for link, index, may_raise in sides:
            if not is_key or index == feature.index or (link in chosen and not read.issuperset(index.index)):
                self._create_and_add_index_feature(
                    feature_group_class, feature_group, feature, features.child_uuid, index, link, may_raise
                )

    def _process_index_feature(
        self,
        feature_group_class: type[FeatureGroup],
        feature_group: FeatureGroup,
        feature: Feature,
        features: Features,
        index: Index,
    ) -> None:
        """Processes the index feature for both left and right links."""
        if self.links is None:
            return

        for link in self.links:
            left, right = self._link_sides(link, feature_group_class, feature)
            if left and link.left_index == index:
                self._create_and_add_index_feature(
                    feature_group_class,
                    feature_group,
                    feature,
                    features.child_uuid,
                    index,
                    link,
                    self._link_may_raise(link, feature, link.left_discriminator, left != right),
                )

            if right and link.right_index == index:
                self._create_and_add_index_feature(
                    feature_group_class,
                    feature_group,
                    feature,
                    features.child_uuid,
                    index,
                    link,
                    self._link_may_raise(link, feature, link.right_discriminator, left != right),
                )

    def _index_column_part(
        self, feature_group_class: type[FeatureGroup], feature: Feature, column: str
    ) -> tuple[str, str] | None:
        """The (base, part) a key column resolves to on a group that declares output parts, else None."""
        split = feature_group_class.split_output_part(column)
        if split is None or feature_group_class.output_parts(split[0], feature.options._fork()) is None:
            return None
        return call_match_hook(
            feature_group_class, column, feature.options._fork(), self.data_access_collection, resolve_parts=True
        ).part

    def _create_and_add_index_feature(
        self,
        feature_group_class: type[FeatureGroup],
        feature_group: FeatureGroup,
        feature: Feature,
        child_uuid: UUID | None,
        index: Index,
        link: Link | None,
        may_raise: bool = False,
        part: tuple[str, str] | None = None,
    ) -> None:
        """Creates and adds a new index feature; a link's key columns are probed through the INPUT_DATA_MATCH gate."""
        if link is not None:
            for column in index.index:
                outcome = self._probe_has_column(feature_group_class, feature, column, read=may_raise)
                if outcome is None:
                    break
                if outcome.refused is None:
                    if outcome.result is False:
                        raise ValueError(self._missing_link_column_message(feature_group_class, feature, column, link))
                else:
                    raise ValueError(
                        f"The link index column '{column}' of feature '{feature.name}' on "
                        f"{feature_group_class.get_class_name()} (link {link}) was refused at INPUT_DATA_MATCH: "
                        f"{outcome.refused}"
                    ) from outcome.error
        new_index_feature = create_index_feature(index, feature_group, feature)
        part = part or self._index_column_part(feature_group_class, feature, index.index[0])
        if part is not None:
            self._set_feature_name(new_index_feature, feature_group, part)
        new_index_feature.link_key_only = link is not None
        self.add_feature_to_collection(feature_group_class, new_index_feature, child_uuid, True)
        survivor = self._surviving_feature(feature_group_class, new_index_feature)
        self.key_ties.append((feature.uuid, survivor.uuid))
        if link is not None and link.jointype not in (JoinType.APPEND, JoinType.UNION):
            host_uuid = self._intake_survivors.get(feature.uuid, feature.uuid)
            declared = self._declared_options_by_uuid.get(host_uuid, feature.options)
            self._unplanned_link_keys.setdefault(survivor.uuid, (feature_group_class, declared, feature.resolving_path))
        if feature.uuid in self.variant_blocks:
            self.variant_blocks[new_index_feature.uuid] = self.variant_blocks[feature.uuid]
        if feature.uuid in self.connection_dropped:
            self.connection_dropped[new_index_feature.uuid] = self.connection_dropped[feature.uuid]
        if feature.uuid in self.connection_reasons:
            self.connection_reasons[new_index_feature.uuid] = self.connection_reasons[feature.uuid]

    def _add_filter_feature(
        self,
        feature_group_class: type[FeatureGroup],
        feature_group: FeatureGroup,
        feature: Feature,
        features: Features,
    ) -> None:
        if self.global_filter:
            matched_filters = self.global_filter.identify_matched_filters(
                feature_group_class, feature, self.data_access_collection
            )

            for match in matched_filters:
                # The queue twin is named like host resolution; the stored filter keeps the part column name.
                self._set_feature_name(match.filter_feature, feature_group, match.output_part)
                declared_type = match.filter_feature.data_type
                # A part filter takes the type its group's requests carry, so it shares their step.
                if match.filter_feature.parts_only and match.filter_feature.data_type:
                    match.filter_feature.data_type = self.set_data_type(match.filter_feature, feature_group_class)
                stored_name = match.filter_feature.name
                if match.filter_feature.requested_parts:
                    (part,) = match.filter_feature.requested_parts
                    stored_name = FeatureName(f"{stored_name}{COLUMN_SEPARATOR}{part}")
                # We assign a new UUID to the filter feature to ensure
                # it is treated as a separate instance from the original filter feature
                match.filter_feature.uuid = uuid.uuid4()
                # Intake may materialize declared defaults into the filter feature's options: group fills shift
                # SingleFilter's hash, context fills shift its equality, so intake must run before it is stored.
                self.add_feature_to_collection(
                    feature_group_class, match.filter_feature, features.child_uuid, engine_injected=True
                )
                declared = next((f for f in self.global_filter.filters if f.uuid == match.uuid), None)
                if declared is None:
                    raise ValueError(f"Matched filter on {feature.name} is not declared in the global filter.")
                if declared.filter_feature.compute_frameworks:
                    feature = self._narrow_host_to_pin(feature_group_class, feature, match.filter_feature)
                survivor = self._surviving_feature(feature_group_class, match.filter_feature)
                if features.child_uuid is not None:
                    # The twin carries its host's options, so the keys delivered to the host reach it too.
                    twin_pair = (features.child_uuid, survivor.uuid)
                    host_keys = self._configured_option_keys_by_pair.get((features.child_uuid, feature.uuid), set())
                    self._configured_option_keys_by_pair[twin_pair] |= host_keys
                self.filter_ties.append((feature.uuid, survivor.uuid))
                # The stored filter needs its own Feature: planner rewrites of the queue twin must not shift its hash.
                # handle_filter_feature copies via Feature.__copy__, which owns the containers that decide the hash.
                # The copy keeps the queue twin's uuid on purpose: nothing reads the stored filter feature's uuid.
                match.filter_feature = match.handle_filter_feature(match.filter_feature)
                match.filter_feature.name = stored_name
                match.filter_feature.data_type = declared_type
                self.global_filter.add_filter_to_collection(feature_group_class, feature.name, match)

            # After the loop, so the recorded filters are the renamed ones.
            self.global_filter.record_probe(feature_group_class, feature.name, feature.uuid, matched_filters)

    def _surviving_feature(self, feature_group_class: type[FeatureGroup], feature: Feature) -> Feature:
        """The collected feature that an injected feature was added as or merged into."""
        survivor = self._find_existing_feature(
            feature,
            self.feature_group_collection[feature_group_class],
            allow_untyped_input=True,
            group_class=feature_group_class,
        )
        if survivor is None:
            raise ValueError(f"Injected feature {feature.name} is missing from its group.")
        return survivor

    def _narrow_host_to_pin(
        self, feature_group_class: type[FeatureGroup], host: Feature, filter_feature: Feature
    ) -> Feature:
        """A pinned filter moves its host onto the pin; on a collision the host merges into the equal feature."""
        pin = filter_feature.compute_frameworks
        if not pin:
            return host
        if host.compute_frameworks == pin:
            host.framework_pinned = True
            return host
        collection = self.feature_group_collection[feature_group_class]
        if not any(f is host for f in collection):
            return host
        collection.discard(host)
        host.compute_frameworks = set(pin)
        existing = self._find_existing_feature(host, collection)
        if existing is None:
            host.framework_pinned = True
            collection.add(host)
            return host
        self._merge_host_into(existing, host)
        existing.framework_pinned = True
        return existing

    def _split_root_twins_by_context(self) -> None:
        """Marks differing context keys of read root copies as split keys, giving each context its own frame.
        Twins that are all direct requests are left to _reject_twins_sharing_a_frame."""
        linked = {parent for parents in self.feature_link_parents.values() for parent in parents}
        for group_class, collection in self.feature_group_collection.items():
            buckets: dict[str, list[Feature]] = defaultdict(list)
            for member in collection:
                if not self.feature_link_parents.get(member.uuid) and (
                    member.initial_requested_data or member.uuid in linked
                ):
                    buckets[str(member.name)].append(member)
            for name, members in buckets.items():
                if len(members) < 2 or all(m.initial_requested_data for m in members):
                    continue
                name_derived = self._name_derived_keys(group_class, name)
                first = members[0].options.context
                differing = frozenset(
                    k
                    for m in members
                    for k in m.options.context
                    if str(k) not in name_derived
                    and not all(
                        k in o.options.context and _deep_equal(o.options.context[k], first.get(k)) for o in members
                    )
                )
                for member in members:
                    member.options.twin_split_keys = member.options.twin_split_keys | differing

    def _split_twins_contradicting_the_name(self) -> None:
        """Marks name-bound keys contradicting the name as split keys of same-named copies, unless all are direct."""
        if FeatureChainParserMixin._name_mismatch_allowed():
            return
        linked = {parent for parents in self.feature_link_parents.values() for parent in parents}
        for group_class, collection in self.feature_group_collection.items():
            if is_nominal_subclass(group_class, SourceFeatureGroup):
                continue
            buckets: dict[str, list[Feature]] = defaultdict(list)
            for member in collection:
                if self.feature_link_parents.get(member.uuid) or member.initial_requested_data or member.uuid in linked:
                    buckets[str(member.name)].append(member)
            for name, members in buckets.items():
                if len(members) < 2 or all(m.initial_requested_data for m in members):
                    continue
                resolution = self._name_resolution(group_class, name)
                if resolution is None:
                    continue
                contradicting = frozenset(
                    str(k)
                    for k, bound in resolution.bindings.items()
                    for m in members
                    if k in m.options.context and not self._agrees_with_name(resolution, k, bound, m.options.context[k])
                )
                for member in members:
                    member.options.twin_split_keys = member.options.twin_split_keys | contradicting

    def _reject_twins_sharing_a_frame(self) -> None:
        """Rejects same-named plain context copies sharing one frame; split-key differences go to the planner."""
        read = {parent for parents in self.feature_link_parents.values() for parent in parents}
        for group_class, collection in sorted(
            self.feature_group_collection.items(), key=lambda item: format_feature_group_class(item[0])
        ):
            declared = declared_split_keys(group_class)
            split_keys = declared | frozenset(k for f in collection for k in f.options.split_context_keys)
            buckets: dict[str, list[Feature]] = defaultdict(list)
            for member in collection:
                buckets[str(member.name)].append(member)
            for name, bucket in sorted(buckets.items()):
                # A root copy must be requested: a consumer may push context onto a root it does not read.
                members = [m for m in bucket if self.feature_link_parents.get(m.uuid) or m.initial_requested_data]
                if len(members) < 2:
                    continue
                members.sort(
                    key=lambda f: (
                        str(_deep_hashable(f.options.context)),
                        str(_deep_hashable(f.options.group)),
                        str(f.data_type),
                        str(f.uuid),
                    )
                )
                resolution = (
                    None
                    if is_nominal_subclass(group_class, SourceFeatureGroup)
                    else self._name_resolution(group_class, name)
                ) or NameResolution.miss()
                bindings = resolution.bindings
                name_derived = self._name_derived_keys(group_class, name)
                for i, a in enumerate(members):
                    parents = self.feature_link_parents.get(a.uuid)
                    framework = a.get_compute_framework()
                    for b in members[i + 1 :]:
                        # Copies nobody requests or reads (a made link key per host context) are not compared.
                        if not any(m.initial_requested_data or m.uuid in read for m in (a, b)):
                            continue
                        if not (
                            parents == self.feature_link_parents.get(b.uuid)
                            and framework is b.get_compute_framework()
                            and a._input_data_match_key() == b._input_data_match_key()
                            and a.domain == b.domain
                            and a.requested_parts == b.requested_parts
                            and a.parts_only == b.parts_only
                            and a.options == b.options
                            and not _deep_equal(a.options.context, b.options.context)
                            and a._split_context_hashable(split_keys) == b._split_context_hashable(split_keys)
                        ):
                            continue
                        explicit = (
                            a.options.explicit_split_context_keys | b.options.explicit_split_context_keys | declared
                        )
                        contradicting = {
                            str(k)
                            for k, bound in bindings.items()
                            if any(
                                k in m.options.context
                                and not self._agrees_with_name(resolution, k, bound, m.options.context[k])
                                for m in (a, b)
                            )
                        }
                        keys = sorted(
                            str(k)
                            for k in set(a.options.context) | set(b.options.context)
                            if (str(k) not in name_derived or k in explicit or str(k) in contradicting)
                            and (
                                (k in a.options.context) != (k in b.options.context)
                                or not _deep_equal(a.options.context[k], b.options.context[k])
                            )
                        )
                        if keys:
                            if not parents:
                                remedy = (
                                    "Give every request the same values, mark the keys with split_context_keys, "
                                    "have the feature group declare them with PropertySpec(split_key=True), "
                                    "or make them group options."
                                )
                            elif unforwarded := sorted(
                                self.forward_false_inputs.get(a.uuid, frozenset())
                                | self.forward_false_inputs.get(b.uuid, frozenset())
                            ):
                                remedy = (
                                    "Give every request the same values, mark the keys with split_context_keys, "
                                    "have the feature group declare them with PropertySpec(split_key=True), "
                                    "or push them with cascade_context_keys and declare the input(s) "
                                    f"{unforwarded} with forward_group_exclude or an allowlist instead of "
                                    "forward_group=False, which keeps both pushed context keys and forwarded "
                                    "group options off them."
                                )
                            else:
                                remedy = (
                                    "Give every request the same values, mark the keys with split_context_keys, "
                                    "have the feature group declare them with PropertySpec(split_key=True), "
                                    "push context keys with cascade_context_keys so the inputs split too, or make "
                                    "them group options forwarded to the inputs."
                                )
                            bad = [k for k in keys if k in contradicting]
                            if bad:
                                remedy = (
                                    f"A value for name-bound key(s) {bad} contradicts the name '{name}': drop it "
                                    f"or request the name that encodes it. " + remedy
                                )
                            raise ColumnCollisionError(
                                f"Feature '{name}' of {format_feature_group_class(group_class)} is reached twice with "
                                f"differing values for context key(s) {keys}, but both copies read the same inputs on "
                                f"{framework.get_class_name()}, so they would write the same column into one frame. "
                                + remedy,
                                feature=name,
                                feature_group=group_class.get_class_name(),
                                option_keys=tuple(keys),
                                compute_framework=framework.get_class_name(),
                                inputs=tuple(
                                    sorted(
                                        {
                                            str(m.name)
                                            for c in self.feature_group_collection.values()
                                            for m in c
                                            if m.uuid
                                            in (parents or set()) | (self.feature_link_parents.get(b.uuid) or set())
                                        }
                                    )
                                ),
                                resolving_paths=(a.resolving_path, b.resolving_path),
                                planned_names=(name,),
                                reason="context",
                            )

    @staticmethod
    def _name_resolution(group_class: type[FeatureGroup], name: str | FeatureName) -> NameResolution | None:
        """The name's resolution, or None for an unreadable name."""
        return safe_field(
            lambda: FeatureChainParser.resolve_name(
                name, group_class._get_prefix_patterns(), group_class.PROPERTY_MAPPING
            ),
            None,
        )

    @staticmethod
    def _agrees_with_name(resolution: NameResolution, key: str, bound: Any, value: Any) -> bool:
        """Whether a context value agrees with what the name binds for the key."""
        return bool(
            FeatureChainParserMixin._agrees_with_binding(
                FeatureChainParser._unpack_property_value(value), bound, resolution.value_for(key)
            )
        )

    @staticmethod
    def _name_derived_keys(group_class: type[FeatureGroup], name: str) -> set[str]:
        """Keys the feature name binds; an unreadable name binds nothing, a source group binds its routing keys."""
        if is_nominal_subclass(group_class, SourceFeatureGroup):
            return set(routing_keys(group_class))
        # An unreadable name proves no key came from it: copies split or are rejected, never silently share a value.
        return set(group_class.name_bindings(name)) | {DefaultOptionKeys.in_features.value}

    def _fold_into_narrower_twins(self) -> None:
        """Folds each feature into its unique minimal narrower-framework twin, following fold chains."""
        folds: list[tuple[type[FeatureGroup], Feature, Feature]] = []
        for group_class, collection in self.feature_group_collection.items():
            buckets: dict[int, list[tuple[Feature, frozenset[type[ComputeFramework]]]]] = defaultdict(list)
            for member in collection:
                if member.compute_frameworks is not None:
                    # Buckets only widen; the exact and child-options tiers still compare data_type via _equals.
                    buckets[member._hash(False, include_child_options=False, include_data_type=False)].append(
                        (member, frozenset(member.compute_frameworks))
                    )
            for bucket in buckets.values():
                for host, host_cf in bucket:
                    exact = [
                        (t, t_cf)
                        for t, t_cf in bucket
                        if t is not host and t_cf < host_cf and t.equals_ignoring_compute_frameworks(host)
                    ]
                    # Child-options twins only matter when no exact twin exists.
                    child = [
                        (t, t_cf)
                        for t, t_cf in bucket
                        if t is not host
                        and t_cf < host_cf
                        and t.child_options_differ(host)
                        and t._equals(host, False, include_child_options=False)
                        and self._same_merge_scope(t, host, parts=False)
                    ]
                    # Prefer twins requesting the host's own parts.
                    narrower = exact or [p for p in child if p[0].requested_parts == host.requested_parts] or child
                    # Intake's typed reuse; the resolved-input guard it needs always holds after resolution.
                    narrower = narrower or [
                        (t, t_cf)
                        for t, t_cf in bucket
                        if t is not host
                        and t_cf < host_cf
                        and (
                            (
                                t.initial_requested_data
                                and t.data_type is not None
                                and not host.initial_requested_data
                                and host.data_type is None
                            )
                            or (
                                host.initial_requested_data
                                and host.data_type is not None
                                and not t.initial_requested_data
                                and t.data_type is None
                            )
                        )
                        and t._equals(host, False, include_child_options=False, include_data_type=False)
                        and self._same_merge_scope(t, host)
                    ]
                    minimal = [t for t, t_cf in narrower if not any(o_cf < t_cf for _, o_cf in narrower)]
                    if len(minimal) == 1 and self._same_matched_filters(host, minimal[0], group_class):
                        folds.append((group_class, host, minimal[0]))
        if not folds:
            return
        folds.sort(
            key=lambda fold: (
                fold[0].__module__,
                fold[0].__qualname__,
                str(fold[1].name),
                str(fold[1].data_type),
                sorted(cf.__qualname__ for cf in fold[1].compute_frameworks or ()),
            )
        )
        live = {f.uuid: f for collection in self.feature_group_collection.values() for f in collection}
        owners = {f.uuid: group for group, collection in self.feature_group_collection.items() for f in collection}
        planned = {
            fold_feature.uuid for _, fold_host, fold_survivor in folds for fold_feature in (fold_host, fold_survivor)
        }
        applied: dict[UUID, UUID] = {}

        def final(uid: UUID) -> UUID:
            while uid in applied:
                uid = applied[uid]
            return uid

        # With conflicting typed requests the type whose name sorts first wins; the rest stay alive.
        for group_class, planned_host, planned_survivor in folds:
            host = live[planned_host.uuid]
            survivor = live[final(planned_survivor.uuid)]
            untyped_free = (
                survivor.data_type is None and not survivor.initial_requested_data and host.initial_requested_data
            ) or (host.data_type is None and not host.initial_requested_data)
            if host.data_type != survivor.data_type and not untyped_free:
                continue
            narrow = self._fold_consumers_fit(group_class, host, survivor, live, owners, planned)
            if narrow is None:
                continue
            for consumer in narrow:
                self._narrow_consumer(owners[consumer.uuid], consumer, survivor)
            collection = self.feature_group_collection[group_class]
            if host.data_type != survivor.data_type:
                typed, untyped = (survivor, host) if host.data_type is None else (host, survivor)
                # A type declared for parts only never lands on the own column.
                merged_type = None if typed.parts_only and not untyped.parts_only else typed.data_type
                if survivor.data_type != merged_type:
                    retyped = copy(survivor)
                    retyped.data_type = merged_type
                    collection = {retyped if f is survivor else f for f in collection}
                    live[retyped.uuid] = survivor = retyped
            self._apply_fold(group_class, collection, host, survivor)
            del live[host.uuid]
            applied[host.uuid] = survivor.uuid
        self._remap_filter_ties(final)

    def _apply_fold(
        self, group_class: type[FeatureGroup], collection: set[Feature], host: Feature, survivor: Feature
    ) -> None:
        self.feature_group_collection[group_class] = {f for f in collection if f.uuid != host.uuid}
        self._merge_host_into(survivor, host)
        survivor.framework_pinned = survivor.framework_pinned or host.framework_pinned
        if self.global_filter is not None:
            self.global_filter.probes.pop((group_class, host.name, host.uuid), None)

    def _remap_filter_ties(self, final: Callable[[UUID], UUID]) -> None:
        self.filter_ties = list(dict.fromkeys((final(a), final(b)) for a, b in self.filter_ties))
        self.key_ties = list(dict.fromkeys((final(a), final(b)) for a, b in self.key_ties))

    def _merge_domain_twins(self) -> None:
        """Stamps a group's domain onto its domain-less twins; twins equal but for child options fold into one."""
        applied: dict[UUID, UUID] = {}
        folded = True
        while folded:
            folded = False
            for group_class in list(self.feature_group_collection):
                folded = self._merge_group_domain_twins(group_class, applied) or folded
        if applied:
            self._remap_filter_ties(lambda uid: applied.get(uid, uid))

    def _merge_group_domain_twins(self, group_class: type[FeatureGroup], applied: dict[UUID, UUID]) -> bool:
        """One pass over a group's domain-less members; returns whether any of them folded."""
        collection = self.feature_group_collection[group_class]
        targets = [f for f in collection if f.domain is not None]
        hosts = [f for f in collection if f.domain is None]
        if not targets or not hosts:
            return False
        targets.sort(key=lambda f: (str(f.name), str(f.uuid)))
        hosts.sort(key=lambda f: (str(f.name), str(f.uuid)))
        parents = self.feature_link_parents
        folded = False
        for host in hosts:
            matches = [
                t
                for t in targets
                if t.name == host.name
                and self._same_merge_scope(host, t, parts=False)
                and parents.get(host.uuid) == parents.get(t.uuid)
            ]
            if not matches:
                continue
            stamped = copy(host)
            stamped.domain = matches[0].domain
            fold_target = next(
                (
                    t
                    for t in matches
                    if stamped.equals_ignoring_child_options(t) and self._same_matched_filters(stamped, t, group_class)
                ),
                None,
            )
            collection = self.feature_group_collection[group_class]
            if fold_target is None:
                self.feature_group_collection[group_class] = {stamped if f is host else f for f in collection}
            else:
                self._apply_fold(group_class, collection, stamped, fold_target)
                applied[host.uuid] = fold_target.uuid
                folded = True
        return folded

    def _fold_consumers_fit(
        self,
        group_class: type[FeatureGroup],
        host: Feature,
        survivor: Feature,
        live: Mapping[UUID, Feature],
        owners: Mapping[UUID, type[FeatureGroup]],
        planned: set[UUID],
    ) -> list[Feature] | None:
        """The consumers to narrow onto the survivor's framework for the fold (none if fixed), None to refuse."""
        # Judged on live state at fold time; a consumer also listing the survivor's framework is not guarded.
        survivor_cfs = survivor.compute_frameworks or set()
        host_cfs = host.compute_frameworks or set()
        for consumer, parents in self.feature_link_parents.items():
            if host.uuid not in parents:
                continue
            if consumer in live:
                consumer_cfs = live[consumer].compute_frameworks or set()
                if consumer_cfs & survivor_cfs or not consumer_cfs & host_cfs:
                    continue
            if self._producer_restricts(group_class, host):
                return None
            break
        if (host.parts_only and survivor.parts_only) or not (host.requested_parts or survivor.requested_parts):
            return []
        frameworks = survivor.compute_frameworks
        if not frameworks:
            return None
        folded = {host.uuid, survivor.uuid}
        narrow: list[Feature] = []
        for consumer, parents in self.feature_link_parents.items():
            if not parents & folded:
                continue
            if len(frameworks) != 1 or consumer not in live:
                return None
            if live[consumer].compute_frameworks == frameworks:
                continue
            if not self._can_narrow(live[consumer], frameworks, folded, live, owners, planned):
                return None
            narrow.append(live[consumer])
        # Moving a consumer must not split its group across frameworks.
        moved = {f.uuid for f in narrow}
        groups = {owners[uid] for uid in moved}
        if any(
            owners.get(uid) in groups and uid not in moved and f.compute_frameworks != frameworks
            for uid, f in live.items()
        ):
            return None
        return narrow

    def _can_narrow(
        self,
        consumer: Feature,
        frameworks: set[type[ComputeFramework]],
        folded: set[UUID],
        live: Mapping[UUID, Feature],
        owners: Mapping[UUID, type[FeatureGroup]],
        planned: set[UUID],
    ) -> bool:
        (framework,) = frameworks
        uid = consumer.uuid
        group_class = owners.get(uid)
        if (
            group_class is None
            or consumer.framework_pinned
            or consumer.implementation_pin is not None
            or framework not in (consumer.compute_frameworks or set())
            or not self.feature_link_parents.get(uid, set()) <= folded
            or any(uid in parents for parents in self.feature_link_parents.values())
            or any(f.name == consumer.name and f is not consumer for f in live.values())
            # An absorbed twin leaves no namesake in live, and its filter ties are remapped only after the loop.
            or uid in planned
            or uid in self.connection_dropped
            or any(uid in tie for tie in self.filter_ties)
        ):
            return False
        # The chooser only penalises a declared divergence; narrowing refuses on it.
        return not applying_divergences(group_class, framework, [consumer], self.implementations)

    def _narrow_consumer(self, group_class: type[FeatureGroup], consumer: Feature, survivor: Feature) -> None:
        """Moves a consumer onto the survivor's framework and records why it left the others."""
        (framework,) = survivor.compute_frameworks or set()
        left = (consumer.compute_frameworks or set()) - {framework}
        collection = self.feature_group_collection[group_class]
        collection.discard(consumer)
        consumer.compute_frameworks = {framework}
        collection.add(consumer)
        for cfw in left:
            self.connection_reasons.setdefault(consumer.uuid, {})[cfw] = (
                f"{cfw.get_class_name()}: narrowed to {framework.get_class_name()} "
                f"to share the computation of '{survivor.name}'"
            )

    @staticmethod
    def _producer_restricts(group_class: type[FeatureGroup], host: Feature) -> bool:
        """True when the producer refuses the host (or its requested parts) on some declared framework."""
        parts: list[str | None] = [*sorted(host.requested_parts)] if host.parts_only else [None]
        return any(
            not group_class.supports_compute_framework(host.name, host.options, cf, part=part)
            for cf in group_class.compute_framework_definition()
            for part in parts
        )

    def _same_merge_scope(self, a: Feature, b: Feature, *, parts: bool = True) -> bool:
        """True when cascade keys match, and whole/part requests too unless parts=False."""
        return (
            self._cascade_keys_at_resolution.get(a.uuid, a.options.cascade_context_keys)
            == self._cascade_keys_at_resolution.get(b.uuid, b.options.cascade_context_keys)
            and (not parts or a.requested_parts == b.requested_parts)
            and (not parts or a.parts_only == b.parts_only)
        )

    def _same_matched_filters(self, host: Feature, target: Feature, group_class: type[FeatureGroup]) -> bool:
        """True when host and target matched the same global filters."""
        if self.global_filter is None:
            return True
        probes = self.global_filter.probes

        def ids(f: Feature) -> set[UUID]:
            return {sf.uuid for sf in probes.get((group_class, f.name, f.uuid), set())}

        return ids(host) == ids(target)

    def _result_index_columns(
        self, feature: Feature, feature_group: FeatureGroup, feature_group_class: type[FeatureGroup]
    ) -> tuple[str, ...]:
        """The key columns this request keeps in its result frame: Feature.index, else the group's index_columns."""
        if not (feature.keep_index and feature.initial_requested_data):
            return ()
        if feature.index is not None:
            key = tuple(feature.index.index)
        else:
            key = tuple(dict.fromkeys(c for index in feature_group.index_columns() or [] for c in index.index))
        if not key:
            raise ValueError(
                f"Feature '{feature.name}' sets keep_index, but no key is known for it in feature group "
                f"{format_feature_group_class(feature_group_class)}; set Feature.index or declare index_columns()."
            )
        return key

    def _missing_link_column_message(self, group: type[FeatureGroup], feature: Feature, column: str, link: Link) -> str:
        head = f"The link index column '{column}' of feature '{feature.name}' (link {link}) is in none of the sources"
        if feature.input_data_match is None or not is_nominal_subclass(group, SourceFeatureGroup):
            return head
        match = feature.input_data_match[1]
        pointed = group.is_pointed(str(feature.name), feature.options, self.data_access_collection)
        source = scrub_credentials(match.source) if pointed else group._hidden_source(match)
        return f"{head} of {group.get_class_name()}: {source}"

    def _probe_has_column(
        self, group: type[FeatureGroup], feature: Feature, column: str, read: bool = True
    ) -> SourceProbeOutcome | None:
        """Asks the matched source whether it has the column, through the INPUT_DATA_MATCH gate.
        A False full name falls back to the base when resolution reads the column as a part; a refusal stops it."""
        if feature.input_data_match is None or not is_nominal_subclass(group, SourceFeatureGroup):
            return None
        outcome = self._probe_column_name(group, feature, feature.input_data_match, column, read)
        if outcome.refused is not None or outcome.result is not False:
            return outcome
        with collect_match_rejections(), feature_group_scope(current_feature_group_scope(), contain_aborts=True):
            part = self._index_column_part(group, feature, column)
        if part is None:
            return outcome
        return self._probe_column_name(group, feature, feature.input_data_match, part[0], read)

    def _probe_column_name(
        self, group: type[FeatureGroup], feature: Feature, source: tuple[Any, Any], name: str, read: bool
    ) -> SourceProbeOutcome:
        reader, match = source
        return probe_source_group(
            group,
            lambda: None if not read or reader._declared_name(name) else reader.has_column(match, name),
            self.data_access_collection,
            name,
            feature.options._fork(),
        )

    def _root_column_rank(self, group: type[FeatureGroup], root: Feature, column: str) -> int | None:
        """0 if the root may confirm the column, 1 if its source cannot list columns, None if excluded."""
        outcome = self._probe_has_column(group, root, column)
        if outcome is None:
            return 0
        if outcome.refused is not None or outcome.result is False:
            return None
        declared = root.input_data_match is not None and root.input_data_match[0]._declared_name(column)
        return 1 if outcome.result is None and not declared else 0

    def _load_result_index_columns(self) -> None:
        """Inject each kept key column into the root features of the features that keep it."""
        owners = {f.uuid: (group, f) for group, fs in self.feature_group_collection.items() for f in fs}
        for _, feature in list(owners.values()):
            if not feature.result_index_columns:
                continue
            roots: dict[UUID, tuple[type[FeatureGroup], Feature]] = {}
            seen: set[UUID] = set()
            todo = [feature.uuid]
            while todo:
                current = todo.pop()
                if current in seen:
                    continue
                seen.add(current)
                if not self.resolved_input_feature_names.get(current):
                    roots[current] = owners[current]
                todo.extend(self.feature_link_parents.get(current, ()))
            visited = {str(owners[u][1].name) for u in seen}
            ordered = sorted(roots.values(), key=lambda gr: (format_feature_group_class(gr[0]), str(gr[1].name)))
            for column in feature.result_index_columns:
                if column in visited:
                    continue
                match = None
                for group, root in ordered:
                    rank = self._root_column_rank(group, root, column)
                    if rank is None or (rank == 1 and match is not None):
                        continue
                    hook = call_match_hook(
                        group, column, root.options._fork(), self.data_access_collection, resolve_parts=True
                    )
                    if not hook.matched:
                        continue
                    if rank == 0:
                        match = (group, root, hook.part)
                        break
                    if match is None:
                        match = (group, root, hook.part)
                if match is None:
                    raise ValueError(
                        f"Feature '{feature.name}' keeps index column '{column}', but no input feature group "
                        f"provides it; the column must be matched by one of the feature's root input feature groups."
                    )
                self._create_and_add_index_feature(
                    match[0], match[0](), match[1], None, Index((column,)), None, part=match[2]
                )

    def _merge_host_into(self, existing: Feature, host: Feature) -> None:
        """Folds a displaced host into its equal feature, as the duplicate path of add_feature_to_collection does."""
        self._intake_survivors[host.uuid] = existing.uuid
        declared = self._declared_options_by_uuid.get(host.uuid)
        # An injected twin records no declaration; comparing a lone request with its options would warn falsely.
        if declared is not None and existing.uuid in self._declared_options_by_uuid:
            self._warn_on_default_equivalent_merge(host, declared, existing, at_intake=False)
        existing.options.union_own_keys(host.options)
        existing.options.explicit_split_context_keys |= host.options.explicit_split_context_keys
        existing.absorb_parts(host)
        if existing.index is None:
            existing.index = host.index
        if not host.link_key_only:
            existing.link_key_only = False
        existing.absorb_result_index_columns(host)
        for name, keys in host.consumer_attributions:
            existing.add_consumer_attribution(name, keys)
        if host.initial_requested_data:
            existing.initial_requested_data = True
        merged = set(self.specialized_from.get(existing.uuid, ())) | set(self.specialized_from.pop(host.uuid, ()))
        if merged:
            self.specialized_from[existing.uuid] = tuple(sorted(merged, key=_candidate_sort_key))
        if host.uuid in self.resolved_input_feature_names:
            self.resolved_input_feature_names.setdefault(existing.uuid, self.resolved_input_feature_names[host.uuid])
            del self.resolved_input_feature_names[host.uuid]
        if host.uuid in self.input_feature_columns:
            self.input_feature_columns.setdefault(existing.uuid, self.input_feature_columns[host.uuid])
            del self.input_feature_columns[host.uuid]
        declared = self._declared_options_by_uuid.pop(host.uuid, None)
        if declared is not None:
            self._declared_options_by_uuid.setdefault(existing.uuid, declared)
        for pair in [p for p in self._configured_option_keys_by_pair if host.uuid in p]:
            pair_keys = self._configured_option_keys_by_pair.pop(pair)
            mapped = (
                existing.uuid if pair[0] == host.uuid else pair[0],
                existing.uuid if pair[1] == host.uuid else pair[1],
            )
            self._configured_option_keys_by_pair[mapped].update(pair_keys)
        host_parents = self.feature_link_parents.pop(host.uuid, set())
        self.feature_link_parents[existing.uuid] |= host_parents - {existing.uuid}
        for parents in self.feature_link_parents.values():
            if host.uuid in parents:
                parents.discard(host.uuid)
                parents.add(existing.uuid)

    def add_feature_link_to_links(self, feature: Feature) -> None:
        """With this functionality, we can add links with a feature instead via mloda API."""

        if feature.link is None:
            return

        if self.links is not None and feature.link in self.links:
            return

        candidate = {feature.link} if self.links is None else self.links | {feature.link}
        LinkValidator.validate_links(candidate)
        self.links = candidate

    def add_feature_to_collection(
        self,
        feature_group_class: type[FeatureGroup],
        feature: Feature,
        child_uuid: UUID | None,
        if_index_feature: bool = False,
        specialized_from: tuple[type[FeatureGroup], ...] = (),
        *,
        check_cascade: bool = False,
        engine_injected: bool = False,
    ) -> bool:
        # Materialize declared defaults at intake: default-equivalent twins become equal and merge
        # via the duplicate path below; name-bound values fill too (into context); identity no-op otherwise.
        declared_options = feature.options
        bindings = feature_group_class.name_bindings(feature.name)
        memo_key = (feature_group_class, id(declared_options), _deep_hashable(bindings))
        entry = self._intake_options_memo.get(memo_key)
        if entry is None:
            entry = (
                declared_options,
                feature_group_class.options_with_defaults(declared_options, bindings),
            )
            handle_keys = frozenset(credential_handle_keys(feature_group_class))
            resolved = entry[1]
            refuse_credential_option_values(resolved)
            for key in runtime_parameter_keys(feature_group_class):
                if key in resolved.group:
                    raise ValueError(
                        f"Option '{key}' is a runtime parameter of {feature_group_class.__name__} and must be a "
                        f"context option, or passed per run with run(parameters=...), not a group option."
                    )
            # an index twin carries the host's resolved options, already checked at the host's intake
            for key in () if if_index_feature else group_only_keys(feature_group_class):
                if key in declared_options.context:
                    raise ValueError(
                        f"Option '{key}' of feature '{feature.name}' is group-only for "
                        f"{feature_group_class.__name__} and must be a group option, not a context option: "
                        f"only group options and split-context keys split calls."
                    )
            if handle_keys:
                validate_credential_handles(feature_group_class, resolved, self.data_access_collection)
            named_handles = {key: value for key in HANDLE_OPTION_NAMES if isinstance(value := resolved.get(key), str)}
            registered_handles = (
                self.data_access_collection.handles()
                if named_handles and self.data_access_collection is not None
                else {}
            )
            handles = frozenset(
                (key, value) for key in handle_keys if isinstance(value := resolved.group.get(key), str)
            ) | frozenset((key, value) for key, value in named_handles.items() if value in registered_handles)
            if resolved.registered_handle_options != handles:
                if resolved is declared_options:
                    resolved = declared_options.rebuild(dict(declared_options.group), dict(declared_options.context))
                resolved.registered_handle_options = handles
                entry = (declared_options, resolved)
            self._intake_options_memo[memo_key] = entry
        feature.options = entry[1]
        feature_collection = self.feature_group_collection[feature_group_class]

        existing_feature = self._find_existing_feature(
            feature, feature_collection, allow_untyped_input=True, group_class=feature_group_class
        )
        if (
            existing_feature is not None
            and existing_feature != feature
            and self._cascade_keys_at_resolution.get(existing_feature.uuid, feature.options.cascade_context_keys)
            != feature.options.cascade_context_keys
        ):
            existing_feature = None

        if existing_feature is None:
            self.add_feature_link_to_links(feature)

            self.feature_link_parents[feature.uuid] = set()
            feature_collection.add(feature)
            if not (if_index_feature or engine_injected):
                self._declared_options_by_uuid[feature.uuid] = declared_options
                if child_uuid is not None:
                    self._configured_option_keys_by_pair[(child_uuid, feature.uuid)].update(declared_options)
            if specialized_from:
                self.specialized_from[feature.uuid] = specialized_from
            return True

        if existing_feature is not None:
            self._intake_survivors[feature.uuid] = existing_feature.uuid
            if check_cascade and self.resolved_input_feature_names.get(existing_feature.uuid):
                resolved_keys = self._cascade_keys_at_resolution.get(
                    existing_feature.uuid, existing_feature.options.cascade_context_keys
                )
                if resolved_keys != feature.options.cascade_context_keys:
                    raise ValueError(
                        f"Feature '{feature.name}' is requested with different cascade_context_keys: "
                        f"{sorted(resolved_keys)} and {sorted(feature.options.cascade_context_keys)}. "
                        f"Its inputs were already resolved, so the cascade would depend on request order. "
                        f"Declare the same cascade_context_keys on every request that reaches the feature."
                    )
            if existing_feature.data_type is None and feature.data_type is not None:
                # Other Features may hold the old object in their identity. Copy it without changing the graph UUID.
                promoted = copy(existing_feature)
                promoted.data_type = feature.data_type
                feature_collection = {promoted if f is existing_feature else f for f in feature_collection}
                self.feature_group_collection[feature_group_class] = feature_collection
                existing_feature = promoted
            if specialized_from:
                merged = set(self.specialized_from.get(existing_feature.uuid, ())) | set(specialized_from)
                self.specialized_from[existing_feature.uuid] = tuple(sorted(merged, key=_candidate_sort_key))
            existing_feature.options.union_own_keys(feature.options)
            existing_feature.options.explicit_split_context_keys |= feature.options.explicit_split_context_keys
            existing_feature.absorb_parts(feature)
            if existing_feature.index is None:
                existing_feature.index = feature.index
            if not feature.link_key_only:
                existing_feature.link_key_only = False
            existing_feature.absorb_result_index_columns(feature)
            for name, keys in feature.consumer_attributions:
                existing_feature.add_consumer_attribution(name, keys)
            first_request = False
            if not (if_index_feature or engine_injected):
                first_request = (
                    existing_feature.uuid not in self._declared_options_by_uuid
                    and existing_feature.uuid not in self.resolved_input_feature_names
                )
                # The first request to reach an engine-injected index or filter twin becomes its declaration.
                self._declared_options_by_uuid.setdefault(existing_feature.uuid, declared_options)
                if child_uuid is not None:
                    self._configured_option_keys_by_pair[(child_uuid, existing_feature.uuid)].update(declared_options)
                if existing_feature is not feature:
                    self._warn_on_default_equivalent_merge(feature, declared_options, existing_feature)
            # Propagate the requested flag: filter twins must not displace requested output columns (issue #712).
            if feature.initial_requested_data and not existing_feature.initial_requested_data:
                existing_feature.initial_requested_data = True

            # Injected twins are never graph parents: wiring only repeat intakes made their position order-dependent.
            if child_uuid and not (if_index_feature or engine_injected):
                self._update_feature_link_parents(child_uuid, feature.uuid, existing_feature.uuid)

            # An injected twin may have unresolved inputs: its first request resolves them under the surviving uuid.
            if first_request:
                feature.uuid = existing_feature.uuid
                return True

        return False

    def _find_existing_feature(
        self,
        feature: Feature,
        feature_collection: Iterable[Feature],
        *,
        allow_untyped_input: bool = False,
        group_class: type[FeatureGroup] | None = None,
    ) -> Feature | None:
        """Prefer an equal twin; optionally let a typed request satisfy an untyped input."""
        if feature in feature_collection:
            exact = next((f for f in feature_collection if feature == f), None)
            if exact is not None:
                return exact
        compatible = None
        for f in feature_collection:
            if f is feature or f.options.cascade_context_keys != feature.options.cascade_context_keys:
                continue
            if f.child_options_differ(feature) and f.equals_ignoring_child_options(feature):
                return f
            if (
                allow_untyped_input
                and f.requested_parts == feature.requested_parts
                and f.parts_only == feature.parts_only
                and (
                    (
                        f.initial_requested_data
                        and f.data_type is not None
                        and not feature.initial_requested_data
                        and feature.data_type is None
                    )
                    or (
                        feature.initial_requested_data
                        and feature.data_type is not None
                        and not f.initial_requested_data
                        and f.data_type is None
                    )
                )
                # Cross-type reuse needs completed inputs, not a placeholder or an ancestor still resolving.
                and f.uuid in self.resolved_input_feature_names
                and f.equals_ignoring_child_options(feature, include_data_type=False)
            ):
                if compatible is None or _typed_reuse_key(f) < _typed_reuse_key(compatible):
                    compatible = f
        if compatible is None and group_class is not None:
            return self._find_written_form_twin(feature, feature_collection, group_class, allow_untyped_input)
        return compatible

    def _find_written_form_twin(
        self,
        feature: Feature,
        feature_collection: Iterable[Feature],
        group_class: type[FeatureGroup],
        allow_untyped_input: bool,
    ) -> Feature | None:
        """A same-named member that matches once agreeing written forms of name-bound values are aligned."""
        members = [
            m
            for m in feature_collection
            if m is not feature
            and m.name == feature.name
            and m.options.cascade_context_keys == feature.options.cascade_context_keys
        ]
        if not members:
            return None
        resolution = self._name_resolution(group_class, feature.name)
        if resolution is None or not resolution.bindings:
            return None
        bindings = resolution.bindings
        for member in members:
            aligned: dict[str, Any] = {}
            for key, bound in bindings.items():
                if key not in feature.options.context or key not in member.options.context:
                    continue
                mine, theirs = feature.options.context[key], member.options.context[key]
                if _deep_equal(mine, theirs):
                    continue
                if not all(self._agrees_with_name(resolution, key, bound, value) for value in (mine, theirs)):
                    aligned = {}
                    break
                aligned[key] = theirs
            if not aligned:
                continue
            probe = copy(feature)
            probe.options = feature.options._fork()
            probe.options.context.update(aligned)
            if self._find_existing_feature(probe, [member], allow_untyped_input=allow_untyped_input) is member:
                return member
        return None

    def _warn_on_default_equivalent_merge(
        self, feature: Feature, declared_options: Options, existing_feature: Feature, *, at_intake: bool = True
    ) -> None:
        """Warn when a merge holds only post-materialization: the declared (pre-default) options differ."""
        survivor_declared = self._declared_options_by_uuid.get(existing_feature.uuid, existing_feature.options)
        # Reached only when the feature equality probe matched, so cyclic values arrive here too.
        if _deep_equal(declared_options.group, survivor_declared.group) and _deep_equal(
            declared_options.context, survivor_declared.context
        ):
            return
        when = "at intake" if at_intake else "after resolution"
        advice = (
            "Deduplicate the request; dependency declaration follows the first-listed request."
            if at_intake
            else "Deduplicate the request."
        )
        logger.warning(
            f"Feature '{feature.name}' was requested twice with default-equivalent options: the requests "
            f"differ only in explicitly-set declared defaults or name-bound values and merged into one feature {when}. "
            f"{advice}"
        )

    def _update_feature_link_parents(self, child_uuid: UUID, original_uuid: UUID, wanted_uuid: UUID) -> None:
        """Points the child at the surviving feature instead of its merged duplicate."""
        self.feature_link_parents[child_uuid].discard(original_uuid)
        self.feature_link_parents[child_uuid].add(wanted_uuid)

    def _handle_input_features_recursion(
        self,
        feature_group_class: type[FeatureGroup],
        uuid: UUID,
        options: Options,
        feature_name: FeatureName,
        parent_domain: str | None = None,
        depth: int = 0,
        path: tuple[str, ...] = (),
    ) -> frozenset[str] | None:
        """Handles recursion for input features of a feature group."""
        try:
            input_features = declared_inputs(
                self._input_environment(), feature_group_class, options, feature_name, materialize=True
            )
        except NotImplementedError:  # This means, it is a root feature.
            input_features = None

        if not input_features:
            if uuid in self.handle_ambiguous:
                consumer, directive, kept_key = self.handle_kept_off[uuid]
                raise ValueError(
                    f"Input feature '{feature_name}' of {consumer} has no '{kept_key}' because "
                    f"{directive} kept it off the input, so its connection is ambiguous "
                    f"({self.handle_ambiguous[uuid]}). Set '{kept_key}' on the input in "
                    f"input_features() and keep its directive, e.g. Feature('{feature_name}', "
                    f"Options(group={{'{kept_key}': options.get('{kept_key}')}}), ...)."
                )
            return None

        for entry in input_features:
            if isinstance(entry, Feature) and entry.connection is not None:
                raise ValueError(
                    f"{feature_group_class.get_class_name()}.input_features returned '{entry.name}' with a "
                    f"connection; register it in the DataAccessCollection and set the '{CONNECTION_HANDLE_OPTION}' option."
                )

        ordered: list[Feature | str] = list(input_features)
        if isinstance(input_features, (set, frozenset)):  # set order is hash-seed dependent
            ordered.sort(key=lambda f: str(f.name) if isinstance(f, Feature) else str(f))
        # Captured before recursion renames digit-only ~N part requests to their base (issue #2031).
        declared_names = {str(entry) if isinstance(entry, str) else str(entry.name) for entry in ordered}
        declared_order = [str(entry) if isinstance(entry, str) else str(entry.name) for entry in ordered]
        ordered = [self._plan_input(entry) for entry in ordered]
        consumer_local_keys = unforwarded_keys(feature_group_class.PROPERTY_MAPPING)
        features = Features(
            ordered,
            child_options=options,
            child_uuid=uuid,
            parent_domain=parent_domain,
            consumer_local_keys=consumer_local_keys,
            requested=self._requested,
        )
        consumer_name = feature_group_class.get_class_name()
        self.forward_false_inputs[uuid] = frozenset(
            str(f.name) for f in features.collection if f.forward_group is False
        )
        for input_feature in features.collection:
            if input_feature.options.get(CONNECTION_HANDLE_OPTION) is not None:
                continue
            recorded = False
            for key in self._connection_hint_keys(options):
                kept_by = self._directive_keeping_off(input_feature, consumer_local_keys, key)
                if kept_by is not None:
                    self.handle_kept_off[input_feature.uuid] = (consumer_name, kept_by, key)
                    recorded = True
                    break
            if not recorded and uuid in self.handle_kept_off:
                self.handle_kept_off[input_feature.uuid] = self.handle_kept_off[uuid]
        consumer_property_keys = self._property_mapping_keys(feature_group_class)
        for input_feature in features.collection:
            forwarded_declared_keys = input_feature.forwarded_group_keys & consumer_property_keys
            input_feature.add_consumer_attribution(consumer_name, forwarded_declared_keys)
        if features.child_uuid is None:
            raise ValueError(f"Features {features} has no parent uuid although it should have one.")
        self.feature_link_parents[features.child_uuid] = features.parent_uuids
        self.declared_joins[features.child_uuid] = [(f.uuid, f.link, f.index) for f in features.collection]
        self.setup_features_recursion(
            features, requested=False, depth=depth + 1, consumer=consumer_name, path=(*path, str(feature_name))
        )
        columns: set[str] = set()
        for declared, resolved in zip(declared_order, features.collection, strict=True):
            renamed = str(resolved.name)
            columns.add(declared if renamed == declared or declared.startswith(renamed + "~") else renamed)
        if columns:
            self.input_feature_columns[uuid] = tuple(sorted(columns))
        resolved_names = {str(f.name) for f in features.collection}
        evicted = {FeatureGroup.get_column_base_feature(name) for name in declared_names} - declared_names
        return frozenset((resolved_names - evicted) | declared_names)

    def set_compute_framework(
        self,
        feature: Feature,
        compute_frameworks: set[type[ComputeFramework]],
        feature_group_class: type[FeatureGroup],
    ) -> Feature:
        """
        This function ensures that the feature always has a compute framework set!
        """
        infeasible = self._infeasible_file_frameworks(compute_frameworks, feature_group_class)
        if feature.compute_frameworks:
            if not feature.compute_frameworks & compute_frameworks:
                raise ValueError(
                    f"Feature {feature.name} does not support compute framework {feature.compute_frameworks}."
                )
            for cfw in feature.compute_frameworks & compute_frameworks:
                if cfw in infeasible:
                    raise ValueError(f"Feature {feature.name} cannot use {infeasible[cfw]}")
            if feature.uuid in self.handle_kept_off:
                # Runs only to record the ambiguity of a kept-off input.
                self._drop_unconnected_required(feature, feature.compute_frameworks & compute_frameworks)
        else:
            if infeasible and not compute_frameworks - infeasible.keys():
                raise ValueError(f"Feature {feature.name} cannot use {'; '.join(sorted(infeasible.values()))}")
            # Hash-safe only because this runs before add_feature_to_collection stores the feature.
            feature.compute_frameworks = self._drop_unconnected_required(
                feature, compute_frameworks - infeasible.keys()
            )
            for cfw, reason in infeasible.items():
                self.connection_reasons.setdefault(feature.uuid, {})[cfw] = reason
            dropped = frozenset(compute_frameworks - feature.compute_frameworks - infeasible.keys())
            if dropped:
                self.connection_dropped[feature.uuid] = dropped
        return feature

    @staticmethod
    def _infeasible_file_frameworks(
        compute_frameworks: set[type[ComputeFramework]], feature_group_class: type[FeatureGroup]
    ) -> dict[type[ComputeFramework], str]:
        """REQUIRED frameworks a neutral FileSource load of a file root cannot reach, with the reason."""
        if not (
            is_nominal_subclass(feature_group_class, ReadFileFG)
            and not feature_group_class.overrides_load_neutral(ReadFileFG)
        ):
            return {}
        if not any(cfw.connection_requirement() is ConnectionRequirement.REQUIRED for cfw in compute_frameworks):
            return {}
        transformer = ComputeFrameworkTransformer()
        implementations = list(current_implementations())
        infeasible: dict[type[ComputeFramework], str] = {}
        for cfw in compute_frameworks:
            if cfw.connection_requirement() is not ConnectionRequirement.REQUIRED:
                continue
            if serving_implementation(feature_group_class, cfw, implementations, stop_after="load_neutral"):
                continue
            target = cfw.expected_data_framework()
            if not ComputeFramework.descriptor_reaches(transformer, FileSource, target):
                infeasible[cfw] = (
                    f"{cfw.get_class_name()}: {ComputeFramework.no_transformer_reason(FileSource, target)}"
                )
        return infeasible

    def _raise_on_connection_in_options(self, feature: Feature) -> None:
        """A connection object in the options is no longer read; it belongs in the DataAccessCollection."""
        if not self._connection_frameworks:
            return
        for scope in (feature.options.group, feature.options.context):
            for key, value in scope.items():
                for cfw in self._connection_frameworks:
                    if cfw._connection_matches(value):
                        raise ValueError(
                            f"Option '{key}' of feature '{feature.name}' holds a {cfw.get_class_name()} connection. "
                            f"Put it in the DataAccessCollection and select it with the '{CONNECTION_HANDLE_OPTION}' option."
                        )

    def _resolve_handle(self, framework: type[ComputeFramework], options: Any) -> tuple[str | None, bool]:
        """The DataAccessCollection handle for a framework and whether the options named it."""
        handle, explicit, _ = resolve_connection_handle(framework, self.data_access_collection, options)
        return handle, explicit

    def _connection_hint_keys(self, options: Options) -> tuple[str, ...]:
        """Group option keys of the consumer that act as a connection hint, in priority order."""
        keys: list[str] = []
        if CONNECTION_HANDLE_OPTION in options.group:
            keys.append(CONNECTION_HANDLE_OPTION)
        if (
            self.data_access_collection is not None
            and isinstance(options.group.get(DATA_ACCESS_HANDLE_OPTION), str)
            and options.group[DATA_ACCESS_HANDLE_OPTION] in self.data_access_collection.connections
        ):
            keys.append(DATA_ACCESS_HANDLE_OPTION)
        return tuple(keys)

    @staticmethod
    def _directive_keeping_off(input_feature: Feature, consumer_local_keys: frozenset[str], key: str) -> str | None:
        """The directive that kept the given handle option off this input, or None if none did."""
        forward = input_feature.forward_group
        if forward is False:
            return "forward_group=False"
        if isinstance(forward, frozenset) and key not in forward:
            return "a forward_group allowlist without it"
        if key in input_feature.forward_group_exclude:
            return "forward_group_exclude"
        if not isinstance(forward, frozenset) and key in consumer_local_keys:
            return "PropertySpec(forward_to_inputs=False)"
        return None

    def _drop_unconnected_required(
        self,
        feature: Feature,
        compute_frameworks: set[type[ComputeFramework]],
    ) -> set[type[ComputeFramework]]:
        """Drop REQUIRED frameworks without a connection handle; keep the set if none would remain."""
        kept: set[type[ComputeFramework]] = set()
        reasons: list[str] = []
        for cfw in compute_frameworks:
            if cfw.connection_requirement() is not ConnectionRequirement.REQUIRED:
                kept.add(cfw)
                continue
            handle, _, reason = resolve_connection_handle(cfw, self.data_access_collection, feature.options)
            if handle is not None:
                kept.add(cfw)
            elif reason is not None:
                reasons.append(f"{cfw.get_class_name()}: {reason}")
                self.connection_reasons.setdefault(feature.uuid, {})[cfw] = reasons[-1]
        if not kept and reasons and feature.uuid in self.handle_kept_off:
            self.handle_ambiguous[feature.uuid] = "; ".join(sorted(reasons))
        return kept or compute_frameworks

    def set_data_type(self, feature: Feature, feature_group_class: type[FeatureGroup]) -> DataType | None:
        # The rule reads effective options on a copy: feature.options stay pre-default for input_features.
        options = feature_group_class.options_with_defaults(
            feature.options, feature_group_class.name_bindings(feature.name)
        )
        typed = feature
        if options is not feature.options:
            typed = copy(feature)
            typed.options = options
        fg_data_type = feature_group_class.return_data_type_rule(typed)
        # A part request's type is checked on the part (part_types), never against the rule.
        if feature.parts_only:
            return fg_data_type or feature.data_type
        if feature.data_type and fg_data_type:
            if feature.data_type != fg_data_type:
                raise ValueError(
                    f"Feature {feature.name} has a data type mismatch with feature group {feature_group_class}."
                )
            return fg_data_type
        return fg_data_type or feature.data_type

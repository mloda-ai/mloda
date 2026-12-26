## mlodaAPI

The **mlodaAPI** class serves as the primary interface for interacting with the core system, streamlining the setup and execution of computational workflows

`run_all()` plans and runs a request in one call (**batch run**). `prepare()` and `run()` split planning from execution for realtime needs (**inference**); see [Two-Phase Execution](#two-phase-execution-prepare-run). For incremental result delivery see [Streaming](streaming.md).

#### Configuration for mlodaAPI

-   **requested_features**: Specify the features to process (as names, Feature objects, or a Features container).
-   **compute_frameworks** (optional): Limit the compute frameworks using an ordered list of framework types or names. When several can run a feature, the cheapest plan wins first, then list order. A set or an unknown name raises.
-   **links** (optional): Define dataset merging links with Link objects.
-   **data_access_collection** (optional): Provide data sources for feature identification.
-   **function_extender** (optional): Add function extenders to customize computations. Session-level: accepted by every call that plans (the constructor, `prepare()`, `run_all()`, `stream_all()`, `explain()`, `diagnose()`) and snapshotted then; not accepted by `run()`/`stream_run()`, so changing the set afterwards has no effect.
-   **output_framework** (optional): Name or class of the compute framework results come back in. Session-level like `function_extender`: not accepted by `run()`/`stream_run()`. The final conversion counts as a cost, so a requested feature may run on the output framework directly (its inputs are converted instead); a DuckDB or SQLite step that ran on it returns the relation it computed, the rest are converted once at the end of the run. Without it, results stay in the chosen framework, except that DuckDB, SQLite and Iceberg return a `pa.Table` and lazy Polars a `pl.DataFrame` (see [Result type](compute-framework-integration.md#result-type)).

#### Runner & Execution Configuration

-   parallelization_modes (optional): Choose between sync, threading, or multiprocessing modes. (Default: sync)
    -   Multiprocessing uses `spawn` by default. `MLODA_MP_START_METHOD=forkserver` opts into forkserver (falls back
        to spawn where unavailable; `fork` is rejected because forked children of a threaded parent can deadlock).
    -   `MLODA_MP_PRELOAD` lists modules the forkserver imports once. It replaces the current forkserver preload
        (Python's default `['__main__']`, or any `multiprocessing.set_forkserver_preload` value; list `__main__` to
        keep it); unset or empty leaves it unchanged. Entries whose top-level package is not installed are logged as
        a warning; a preload that raises anything other than `ImportError` (for `__main__`, any exception) stops the
        forkserver and every multiprocessing run fails.
    -   Caveats: preload only modules whose import-time threads are fork-safe (pyarrow's jemalloc thread is; polars
        and duckdb thread pools are not; set `OPENBLAS_NUM_THREADS=1` when preloading numpy or pandas); children
        share preloaded module state (e.g. numpy's global random seed, so seed per process); the environment is fixed
        when the forkserver starts; children skip `atexit`; the preload is process-wide and ignored once the
        forkserver runs.
    -   All multiprocessing runs of one interpreter share one Manager server process, which stops with the
        interpreter. It keeps the modules it loaded, so a class added to an already imported module afterwards is not
        visible to it until `sys.path` changes or the interpreter restarts. Every worker of every multiprocessing
        run of the interpreter can reach that server, so runs are not isolated from each other's plugin code.
-   flight_server (optional): Specify a flight server for multiprocessing only.
    `MLODA_FLIGHT_START_TIMEOUT_SECONDS` (default 9.9) bounds how long a run waits for the Flight server child to
    start; raise it when `__main__` imports slowly, since spawn re-imports it in the child.
-   **column_ordering** (optional): Control the ordering of result columns.
    Accepts `"alphabetical"` (sort columns A-Z) or `"request_order"`
    (preserve the order features were requested). Default: `None` (sorted by name, the same in every process).

```python
from mloda.user import mloda

api_data = {"SampleData": {"FeatureA": [1], "FeatureB": [2], "FeatureC": [3]}}

result = mloda.run_all(
    ["FeatureC", "FeatureA", "FeatureB"],
    compute_frameworks=["PandasDataFrame"],
    api_data=api_data,
    column_ordering="request_order"  # Result columns: FeatureC, FeatureA, FeatureB; "alphabetical" gives A, B, C
)
```

When a run fails, the original exception is re-raised and its scrubbed traceback is logged at `DEBUG`. Without an
original exception (a worker reported a failure it could not hand over), the runner logs at `ERROR` and raises
`MlodaRunError`.

#### Two-Phase Execution: prepare() + run()

For realtime or inference scenarios, split configuration from execution.
`prepare()` builds the execution plan once; `run()` executes it with fresh data each time.

```python
from mloda.user import mloda

# 1. Prepare once, with a representative shape of the data
session = mloda.prepare(
    ["col__mean_aggr"],
    compute_frameworks=["PandasDataFrame"],
    api_data={"MyKey": {"col": [0.0]}},
)

# 2. Run multiple times with different data
result_1 = session.run(api_data={"MyKey": {"col": [1.0, 2.0]}})
result_2 = session.run(api_data={"MyKey": {"col": [3.0, 4.0]}})
```

`run()` and `stream_run()` default to the `parallelization_modes` given to `prepare()` (SYNC if none were given); passing
`parallelization_modes` overrides them for that run. MULTIPROCESSING also needs `flight_server`; a run that sends a
step to a worker without it is refused at run start.

`run()` and `stream_run()` also accept `credentials={handle: Credential | dict}`, a fresh value for a credential handle a
step declares, used for that run only (not accepted by `run_all()`/`stream_all()`). See
[Runtime access versus match-time binding](named-data-access-handles.md#runtime-access-versus-match-time-binding).

`run()` and `stream_run()` accept `parameters={key: value}` for the runtime parameters feature groups declare
(see [Runtime parameters](property-mapping.md#runtime-parameters)). `session.run_surface` lists what `run()` accepts:
`api_data` columns per set, `artifacts`, `parameters` (key to declaring feature groups) and `credentials`.
`on_run_start` receives the names and masked parameter values of a run in `RunContext.run_inputs`.

`run()` also accepts an `artifacts` parameter for switching between artifact
save and load modes across calls; keys must be artifact inputs of the plan (`session.artifact_inputs`). See [Artifacts](artifacts.md#run-time-artifact-switching-with-preparerun) for details.

`run(api_data=...)` needs the same set keys and the same column names per set as `prepare()` (order may differ); otherwise it raises a `ValueError` before the run starts. Each set must be a mapping of column to values. A set whose step loads natively as a dict must stay a dict of lists.

One prepared session may be shared by threads. Each `run()` returns its own results, `artifacts`, `failed_rows` and `step_durations`
(`stream.artifacts`, `stream.failed_rows` and `stream.step_durations` are complete once the stream is exhausted), and the session keeps no
per-run state. Extender hooks of concurrent runs may run concurrently. Connection objects in the `DataAccessCollection` are shared by concurrent runs. Concurrent MULTIPROCESSING runs may share one `flight_server`; each run keeps its own Flight tables. A run that raises returns nothing, so its
artifacts are not readable. The prepared plan is shared by every run and frozen: a write to its steps, FeatureSets, Features or Options from `calculate_feature` raises `FrozenPlanError`; per-run values go through `api_data` or `run(artifacts=...)`. The plan holds its own copies of the requested Features and of the `GlobalFilter` (the match report is on the session's `global_filter`), so planning never writes into the caller's objects. `Link` and `Index` raise `dataclasses.FrozenInstanceError` on writes (build a new one). Plain list, dict and set values of an option (also inside tuples) are frozen too: a write raises `FrozenPlanError` naming the option. `copy.deepcopy(x)` gives a writable copy and `x.copy()` a writable top level only. Feature objects, container subclasses such as `defaultdict` or `OrderedDict`, and other objects held in an option value are not frozen.

`run_all()` is equivalent to `prepare()` followed by a single `run()`.
`stream_all()` is equivalent to `prepare()` followed by a single `stream_run()`.

Every `mlodaAPI` entry point masks the secrets of the `DataAccessCollection` you passed in any exception it lets escape.

For per-step streaming with plan reuse, call `session.stream_run()` instead of `session.run()`: it yields each compute step's result as it completes. See [Streaming](streaming.md) for details.

#### Plugin Discovery

mloda provides functions to discover and inspect available plugins. Import them from `mloda.steward`:

```python
from mloda.steward import (
    get_feature_group_docs,
    get_compute_framework_docs,
    get_extender_docs,
    resolve_feature,
)
```

##### resolve_feature

Resolve a single feature name (or a `Feature`) to its matching FeatureGroup without running the request, reporting failures in `result.error` instead of raising. It takes `feature` (`str | Feature`) positionally plus keyword-only `options`, `plugin_collector`, `feature_group`, `links`, `data_access_collection`, and `compute_frameworks` (a set that only restricts candidates), and returns a `ResolvedFeature` (including `candidates`, `error`, `supported_compute_frameworks`, `subtype`).

See [Discover Plugins](discover-plugins.md#resolving-feature-names) for the full signature, every `ResolvedFeature` field, and worked examples (options-gated groups, scoping, broken framework declarations). `resolve_feature` is exported from `mloda.provider`, `mloda.user`, and `mloda.steward`; the `ResolvedFeature` return type is exported from `mloda.steward`.

##### explain and resolved_plan

The runtime counterpart to `resolve_feature`: `mlodaAPI.explain(...)` builds the execution plan for a request without running it, and `session.resolved_plan()` returns the same records for a prepared session (before or after `run()`). Both return a `list[PlanStep]` in dependency order (independent steps sorted by content, so every process reports the same order). Every `explain` parameter after `features` is keyword-only.

`explain` re-resolves the plan from scratch. It answers "what would this request resolve to", it is not a record of a prior `run_all` execution. For the plan of a run that actually happened, use the return value directly: `run_all` and `session.run()` return a `RunResult` (a `list` with a read-only `plan` property) and `stream_all` and `session.stream_run()` return a `ResultStream` (generator-compatible, `plan` available before consuming). One planning pass serves both the results and the plan, unlike `explain`, which re-resolves.

```python
from mloda.user import mloda

sales_data = {"SalesData": {"sales": [10.0, 20.0, 30.0]}}

results = mloda.run_all(["sales__mean_aggr"], compute_frameworks=["PandasDataFrame"], api_data=sales_data)
for step in results.plan:
    print(step.step_kind, step.feature_names)
```

`RunResult.frames()` pairs each result frame with the compute `PlanStep` that produced it, by `step_uuid`; the list itself is in plan order, one element per step that produced requested output, except that [twins](#twins) fill their slots in request order.

`RunResult.frame_for(feature)` returns the frame that holds a requested feature, matched by name, or by a `Feature` whose group options (and pinned compute framework) are a subset of the step's and whose context agrees with the step's split context values; the closest step wins. A domain or `feature_group` on the `Feature` must match too (a parent class matches its subclasses, but within one domain the exact group wins unless a subclass replaced it). It raises `ValueError` if none or several match (the error notes a feature that was computed but not requested).

`run_id` and `plan_id` on `RunResult` and `ResultStream` (from `run_all`, `stream_all`, `run()` and `stream_run()`) are the run's `HookContext.run_id` and `plan_id`, so a result can be matched to the records extenders wrote for its run; a `ResultStream` has them before its first element.

`step_durations` on `RunResult` and `ResultStream` (from `run_all`, `stream_all`, `run()` and `stream_run()`) holds one `StepDuration(feature_group, step_uuid, duration_seconds)` per feature group step that completed `calculate_feature`, in the order the steps finished. A group can appear more than once; `step_uuid` is `PlanStep.step_uuid`, so join on it to tell steps apart. The field is provisional and may grow into a broader per-step metrics record, so read fields by name.

It times the `calculate_feature` call only, not a `FEATURE_GROUP_CALCULATE_FEATURE` extender's own time, filters, transforms or joins. A nested `INPUT_DATA_LOAD` counts (with its extenders); a file the framework reads after a source group returned an `InputDataDescriptor` does not. A lazy framework measures building the frame, not executing it. A calculate extender that returns without calling `func` leaves no entry, and one that calls `func` more than once reports its last successful call.

Each `FailedRows` entry carries `step_uuid` and `twin_key` of the step that reported it (join on `PlanStep.step_uuid`); both are excluded from equality, and `None` outside a run.

```python
budget_seconds = 5.0
assert results.step_durations
for entry in results.step_durations:
    assert entry.duration_seconds < budget_seconds, f"{entry.feature_group} took {entry.duration_seconds:.3f}s"
```

To pin a resolved plan, see [Plan Lock](plan-lock.md).

To match a `run_all` resolution, pass the same `parallelization_modes`: `run_all` defaults to `{ParallelizationMode.SYNC}`, `prepare`/`explain` default to `None`, and compute frameworks are filtered by mode.

```python
from mloda.user import mloda

# "sales" arrives through api_data here; in your own request it can come from any FeatureGroup.
for step in mloda.explain(["sales__mean_aggr"], compute_frameworks=["PandasDataFrame"], api_data=sales_data):
    print(step.step_kind, step.feature_names, step.feature_group_name, step.compute_framework_name)
```

**Returns:** `PlanStep` dataclass (frozen) with fields:

- **step_kind** (`Literal["compute", "join", "transform"]`).
- **feature_names** (`tuple[str, ...]`): Features computed by a compute step, empty otherwise. This includes engine-injected features (link index features, global-filter features); use the requested/injected split below to tell them apart.
- **requested_feature_names** (`tuple[str, ...]`): The user-requested subset of `feature_names` on a compute step, empty for join and transform steps.
- **injected_feature_names** (`tuple[str, ...]`): The engine-injected/dependency remainder of `feature_names` on a compute step, empty for join and transform steps.
- **input_feature_names** (`tuple[str, ...]`): The sorted, deduplicated names a compute step's FeatureGroup declares as input, empty for a root step and for join and transform steps. It is the prepare-time twin of the run-time `HookContext.input_features`, which reads the same FeatureSet attribute.
- **input_feature_edges** (`Mapping[str, tuple[str, ...]]`): Each output feature name of a compute step mapped to its sorted declared input names (empty for root, join and transform steps; injected features and features declaring no inputs are absent; same-named features in one step merge into one entry). Prepare-time twin of `HookContext.input_feature_edges`.
- **specialized_from** (`tuple[type[FeatureGroup], ...]`): the parent FeatureGroup classes a compute step's FeatureGroup replaced through subclass preference for at least one of its features, sorted by class name; empty when nothing was replaced and for join and transform steps.
- **feature_group** (`type[FeatureGroup] | None`): Resolved FeatureGroup; the destination for a transform step; the link's declared left side for a join.
- **compute_framework** (`type[ComputeFramework] | None`): Selected ComputeFramework; the destination for a transform step; the merge destination for a join.
- **source_feature_group** / **source_compute_framework**: Origin of a transform or join step (unrelated to `SourceFeatureGroup`). For a join: the link's declared right side, and the framework merged in.
- **join_type** (`str | None`): The link's join type (`"inner"`, `"left"`, ...) for a join step, None otherwise.
- **join_destination_side** (`Literal["left", "right"] | None`): the declared side that holds the merge destination, for a join step; None otherwise.
- **join_inverted** (`bool | None`, property): `join_destination_side == "right"`, None without a side.
- **join_token** (`UUID | None`): the join's completion token, the uuid the scheduler tracks, for a join step; None otherwise. Excluded from equality (fresh per planning run).
- **declared_left_frameworks** / **declared_right_frameworks** (`tuple[type[ComputeFramework], ...]`): the compute frameworks each declared side's parent features declared as candidates, sorted by class name, for a join step; empty otherwise, and empty when the plan recorded no candidates for the side. APPEND/UNION sides carry only the index-bearing parent.
- **feature_set_options** (`Options | None`): a group-only, deep-copied snapshot of a compute step's `FeatureSet.options`, None otherwise; a mapping under a source group's name (a pointer) is redacted to its keys, and any other mapping, or `Feature` or `Options` value, has its credential-shaped keys masked. Excluded from equality.
- **divergences** / **contract_version** / **allowed_variants** (`tuple[Divergence, ...]` / `int | None` / `tuple[str, ...]`): the stamped, scrubbed records of the group, its implementation and its compute framework that apply, the group's `CONTRACT_VERSION`, and the sorted rule variants the step's features allow. Part of equality. See [Divergence Records](divergence-records.md).
- **compute_framework_reason** (`str | None`): why the central choice put a compute step on its framework (for example `pinned`, `saves 1 conversion` or `converts later`); None for join and transform steps.
- **data_access_identity** (`str | None`, property): the data access identity of a compute step's input-data match, None otherwise, the same value `HookContext.data_access_identity` carries. Computed at plan build and excluded from equality. Core groups keep credentials out of it; a source group whose paths carry tokens must override `data_access_identity` (see [Extender Reference](extenders.md#input_data_load)).
- **potential_nan_null_loss** (`bool`, derived property): True when the step moves data that can hold both NaN and null onto a framework whose `nan_is_null()` is True, via a transform or a requested result conversion; never for join steps or source loads. See [Divergence Records](divergence-records.md#frameworks-that-hold-nan-as-null).
- **result_framework** (`type[ComputeFramework] | None`): the `output_framework` if set, else the framework whose data type the step's requested features come back in (`PyArrowTable` for DuckDB, SQLite and Iceberg, `PolarsDataFrame` for lazy Polars, the step's own framework otherwise); None without requested features and for join and transform steps.
- **implementation** (`type[Implementation[Any]] | None`): the `Implementation` serving a compute step, None otherwise.
- **implementation_path** (`str | None`, property): its `module:qualname`, `"neutral"` for a source group step loaded without one, None otherwise.
- **implementation_version** / **implementation_hash** / **feature_group_version** (`str | None`): `Implementation.version()`, its code-closure hash (`"unavailable"` when hashing fails) and the group's `version()`. Excluded from equality.
- **feature_group_hash** (`str | None`): the group's code hash, set when an inherited implementation serves a subclass group or a source group loads neutrally (`"unavailable"` if hashing fails). Excluded from equality.
- **implementation_specialized_from** (`tuple[type[Implementation[Any]], ...]`): the winner's concrete `Implementation` ancestors that serve the step's pair, sorted by path; empty otherwise.
- **credential_handles** (`tuple[str, ...]`): the credential handles a compute step declares (could read) plus the one its source binds (reads), `()` otherwise. Excluded from equality.
- **runtime_parameters** (`tuple[str, ...]`): the runtime parameter keys a compute step declares, sorted, `()` otherwise. Excluded from equality.
- **api_data_set** (`str | None`): the api_data set a compute step reads, None otherwise. Excluded from equality.
- **artifact_inputs** (`tuple[str, ...]`): the sorted feature names of a compute step whose group declares an artifact (the names that accept a `run(artifacts=...)` value), `()` otherwise. Excluded from equality.
- **twin_key** (`str | None`): a compute step's 12 hex digit key of its feature names, group options, split-context values and input data match, scrubbed like the content hash and holding no feature group or framework, `None` otherwise. A pseudonym, not an address: a low-entropy value can be found by trying values, and twins that differ only in a scrubbed value, in address-like text or in function identity share a key. Excluded from equality. See [Plan Lock](plan-lock.md).
- **bound_credential_handle** (`str | None`): the handle a compute step's source binds (`<unnamed>`, `<pointer>` for placeholders), `None` otherwise. Excluded from equality.
- **step_uuid** (`UUID | None`): the compute step's uuid, the key `RunResult.frames()` and `ResultStream.frames()` pair by; None otherwise. Excluded from equality (fresh per planning run).
- **feature_group_name** / **compute_framework_name** / **source_feature_group_name** / **source_compute_framework_name** / **result_framework_name** (`str | None`): Class names of the above, None when unset.
- **declared_left_framework_names** / **declared_right_framework_names** (`tuple[str, ...]`): class names of the two tuples above, same order.

`PlanStep` carries no data access, so nothing credential-bearing is in `dataclasses.asdict(step)`; use `data_access_identity` for display. To read a step's source, call `session.describe_columns(step)` or `session.count_rows(step)` on a session from `mloda.prepare(...)` (`explain()` discards its session). They read the source from the session (so the step stays credential-free), pass the step's options to the group, and open the source outside a run, so no input-data-load hooks fire. A step without a source raises `ValueError`; guard with `step.data_access_identity is not None`. The other fields hold names, classes and uuids.

Join semantics:

- `feature_group` / `source_feature_group` are the link's declared left and right sides.
- `compute_framework` is the merge destination and `source_compute_framework` the framework merged in; either may belong to the declared right side.
- APPEND and UNION always report `join_destination_side == "left"`.
- For other join types the side is resolved from the two declared sides' framework candidates (nearest-subclass parents): the side that alone holds the destination framework.
- A RIGHT join queues its destination on the declared right side, so it reports `"right"` in the common case.
- A RIGHT join reports `"left"` when it runs on the left side's framework because one of its consumers cannot run on the right side's (links joining two different FeatureGroups only). Its siblings on the same pair of frameworks then join on the left too.
- Tie, when membership does not decide: both sides silent, or both hold the destination framework. For a RIGHT join whose frameworks differ and that was not moved left, it is also a tie when the left side holds the destination framework and a farther right-side member (excluding the left side's nearest parents) also runs on it.
- In a tie, a RIGHT join resolves to the declared right side.
- In a tie, other join types with differing destination and source frameworks resolve by identity against the trekker key.
- In a tie, other join types with matching frameworks fall back to the link's trekker-key flip flag.
- Carrier and fanned-out option variant cases can override the side afterwards, as can the case helpers for links joining the same FeatureGroup or whose child runs on the link's right-side framework, which override it by framework identity.

##### How the engine tracks request provenance

The requested/injected split above is derived from a per-feature flag, not from re-matching names against the request.

- `Feature.initial_requested_data` (bool, default `False`) marks a feature that the user asked for directly. It also decides which features come back in the run result, which is why a FeatureGroup may set it on a feature it created itself.
- `mlodaAPI._process_features` sets it to `True` on every feature of the incoming request, before resolution. Features created during resolution (input features of a FeatureGroup, link index features, global-filter features) keep the `False` default, unless a FeatureGroup opts one in explicitly: `input_features` may construct a `Feature` with `initial_requested_data=True` to surface it in the results, and then it counts as requested in the split too.
- `FeatureSet.get_initial_requested_features()` returns the sorted, deduplicated names of the flagged features in that set.
- `PlanStep.requested_feature_names` is that accessor's output for a compute step's FeatureSet; `injected_feature_names` is the rest of `feature_names`. Both are sorted, so they do not follow the order of `feature_names`, and both are empty on join and transform steps, which carry no FeatureSet.
- Result frames are pruned to the requested columns, one frame per compute step. The frames are not row-aligned (except some [twins](#twins)): filters, aggregations and reordering change rows (a filter on a derived feature cuts only its frame and its consumers' frames), and pyarrow and polars have no row index. `Feature(..., keep_index=True)` keeps the key next to the feature in its frame: `Feature.index` if set, else the columns of the feature group's `index_columns()`. The key is loaded from the root input features. keep_index with no key raises at planning, and a missing key column in the frame raises a `ValueError`. The key is added to the step's frame, so other requested features computed in the same step come back with it too. It does not change `PlanStep.requested_feature_names` or `RunResult.frame_for`.

```python
from mloda.user import mloda

for step in mloda.explain(["sales__mean_aggr"], compute_frameworks=["PandasDataFrame"], api_data=sales_data):
    print(step.requested_feature_names, step.injected_feature_names)
```

##### Twins

Twins are compute steps of one feature group that write the same feature name, for example one name requested under two option sets (see [Plan Lock](plan-lock.md#what-the-file-holds)). A result frame is one element of the result; a working frame is the compute framework instance a step writes into, and one working frame can give several result frames.

- **One result frame per twin.** Twins that differ in a group option, a split context key (declared, marked or pushed, see [Context propagation](property-mapping.md#context-propagation)) or compute framework each get their own result frame. In a `RunResult` they fill their slots in request order while other results keep plan order; a stream yields in completion order. `frame_for(Feature(...))` returns each twin's frame, matched by its group options and split context values. Split values that differ only in address-like text inside another object's repr (partials, bound methods, default-repr objects, paths, dataclasses) are not told apart. `PlanStep.twin_key` tells twins apart, except those whose values differ only in address-like text or function identity.
- **Fork.** When the differing option forwards to the inputs (the default), the inputs differ too and nothing is shared. When the input `Feature` stops it (`forward_group=False`, a `forward_group` allowlist without the key, `forward_group_exclude`, `PropertySpec(forward_to_inputs=False)`; see [Forwarding](feature-chain-parser.md#forwarding-options-to-input-features)), the source is read once and both twins would write one column into the working frame holding their inputs (a collision). Each twin then forks: it gets its own working frame, seeded from that frame, and its consumers follow it there. Copies pinned to two compute frameworks fork the same way when a framework change carries one copy's column into the other copy's working frame, also when their options differ only in plain context or not at all.
- **Pairing rows.** Two twin result frames can be paired row by row only when the twins forked from one working frame on Python dict, pandas, PyArrow or eager polars, and no filter-owned step, join or `replaces_rows()` step comes between that frame and the result frames (the twin steps included): the seed keeps the frame's rows and their order. Otherwise, and on every other framework, request `keep_index=True` (it needs a key) and join on the key.
- **Cost.** With forwarding, the inputs and the source read run once per option set. A fork shares data with its frame in process, except pandas without copy on write, which copies it, and Iceberg, which hands over a native Iceberg table itself. Under MULTIPROCESSING (Python dict, pandas, polars and PyArrow) each fork runs in its own process and reads the shared frame as a Flight copy.
- **Refusals.** Every built-in compute framework forks. A collision that cannot be forked raises `ColumnCollisionError` (from `mloda.user`) at plan time, from `prepare`, `explain` and also `diagnose` (only reason `held_column`, below, is raised at run time): twins on a framework that keeps the default `seed_frame` (most third-party ones), a step that reads both twins, twins on a join frame or on the side a join merges in, twins of two data types, and plain context twins (no split key) that one call would hold; copies on two compute frameworks that one frame would hold are refused when either framework keeps the default `seed_frame`. Twins that would save one artifact are refused even without a shared frame. A join over an own frame runs on that frame when its `Link` names the frame's ancestor group.
- **Several feature groups.** Different feature groups that write one name (for example in two domains) each get their own working frame, except an ordered chain (each group computes from the one before, and no other step reads an earlier value), which keeps one. Their results follow request order when the requests differ in domain, `feature_group`, options or split context, and `frame_for` selects one by domain or `feature_group`. Steps that cannot be separated raise `ColumnCollisionError` (reason `feature_groups`), for example on a join frame, on a framework without `seed_frame`, or when one step reads two of them. A group that adds one of its own columns that its input frame already holds (it reads it, or the source step also returned it) raises `ColumnCollisionError` (reason `held_column`) at run time on PyArrow, Iceberg, pandas, DuckDB, Spark and SQLite, so replace the column in the returned frame, or return a dict of the group's own columns (this drops the frame's other columns). On DuckDB only a repeat in the last projection is seen: a later operation renames it (`score_1`), so the held column's values are returned.

##### diagnose and resolution_report

`diagnose` and `resolution_report()` are the non-raising counterparts to `explain` and `resolved_plan()`: where the plan-based pair returns `PlanStep` records, these return the resolution facts a failing request would otherwise raise.

`mlodaAPI.diagnose(features, ...)` runs the whole-request preflight without raising and returns a single `ResolutionDiagnosis`. It takes the same arguments as `explain` (every parameter after `features` is keyword-only). On success its `records` equal `session.resolution_report()` and `complete` is `True`; on a resolution failure it carries the records resolved before the failing feature plus `feature_name`, `failed_result`, and `message`; on an environment failure found after planning (a missing connection) it carries the resolved records with only `message` set; on other environment or config failures (redefinition conflict, framework-declaration error, compute-framework pin, source pointer error) it returns `records=[]`, `complete=False`, and only `message`. Any other error, including an exception a breaking extender raises (unless it is one of the projected types), still propagates with collection secrets masked. `message` is always credential-scrubbed: collection secrets show as `***`, and credential-shaped text is masked even without a collection.

`session.resolution_report()` returns the `list[ResolutionRecord]` captured while `prepare()` planned the request, one per feature, available before or after `run()`.

```python
from mloda.user import mlodaAPI

diagnosis = mlodaAPI.diagnose(["sales__mean_aggr"], compute_frameworks=["PandasDataFrame"])
if diagnosis.complete:
    for record in diagnosis.records:
        print(record.feature_name, record.requested)
else:
    print(diagnosis.feature_name, diagnosis.message)
```

When the same request is run rather than diagnosed, the failure raises `FeatureResolutionError` (below).

##### Resolution result types

Import the typed resolution surfaces from `mloda.provider` (also re-exported from `mloda.user` and `mloda.steward`):

```python
from mloda.provider import FeatureResolutionError, ResolutionDiagnosis, ResolutionRecord
```

- **`FeatureResolutionError`** (a `ValueError` subclass): raised during planning (`mlodaAPI(...)` / `prepare()` / `run_all()`) when a feature does not resolve to exactly one FeatureGroup. Attributes: `feature_name` (`str`), `result` (`EvaluationResult`, the captured per-candidate elimination facts), `partial_records` (`tuple[ResolutionRecord, ...]`, features resolved before the failure, capped at the last 1000), `refusals` (`tuple[Exception, ...]`, the exceptions an INPUT_DATA_MATCH extender raised for refused candidates, empty for an ambiguity; `diagnose()` does not carry them). Because it subclasses `ValueError`, existing `except ValueError` handlers keep working; catch `FeatureResolutionError` to read the attributes. See [Feature Group Resolution Errors](troubleshooting/feature-group-resolution-errors.md).
- **`ResolutionDiagnosis`** (frozen dataclass): the return value of `diagnose`, never raised. Fields: `records` (`list[ResolutionRecord]`), `complete` (`bool`), `feature_name` (`str | None`), `failed_result` (`EvaluationResult | None`), `message` (`str | None`).
- **`ResolutionRecord`** (frozen dataclass): one per feature, returned inside `resolution_report()`, `ResolutionDiagnosis.records`, and `FeatureResolutionError.partial_records`; never raised. Fields: `feature_name` (`str`), `requested` (`bool`), `result` (`EvaluationResult`).

`EvaluationResult` is the captured matcher outcome carried by the fields above; it is defined in `mloda.core.prepare.resolution_types` and is not part of the public `__init__` exports. `EvaluationResult.specialized_from` carries, per feature, the parent classes the single winner replaced through subclass preference.

##### get_feature_group_docs

Get documentation for feature groups with optional filtering.

**Parameters:**

- **name** (`str`, optional): Filter by name (case-insensitive partial match).
- **search** (`str`, optional): Search in description (case-insensitive partial match).
- **compute_framework** (`str | type[ComputeFramework]`, optional): Filter by compute framework.
- **version_contains** (`str`, optional): Filter by version substring.
- **plugin_collector** (`PluginCollector`, optional): Filter using the plugin collector's applicability check.
- **registered_only** (`bool`, default `False`): If `True`, only document classes in the collector's injected registry, else the default registry.

**Returns:** `list[FeatureGroupInfo]` sorted by name.

##### get_compute_framework_docs

Get documentation for compute frameworks with optional filtering.

**Parameters:**

- **name** (`str`, optional): Filter by name (case-insensitive partial match).
- **search** (`str`, optional): Search in description (case-insensitive partial match).
- **available_only** (`bool`, default `False`): By default all frameworks are listed (with `is_available` as the flag); set `available_only=True` to filter to available frameworks only.
- **registered_only** (`bool`, default `False`): If `True`, only document classes in the default registry.

**Returns:** `list[ComputeFrameworkInfo]` sorted by name.

##### get_extender_docs

Get documentation for extenders with optional filtering.

**Parameters:**

- **name** (`str`, optional): Filter by name (case-insensitive partial match).
- **search** (`str`, optional): Search in description (case-insensitive partial match).
- **wraps** (`str`, optional): Filter by wrapped function type (case-insensitive exact match).
- **registered_only** (`bool`, default `False`): If `True`, only document classes in the default registry.

**Returns:** `list[ExtenderInfo]` sorted by name.

See [Discover Plugins](discover-plugins.md) for worked examples of all three.

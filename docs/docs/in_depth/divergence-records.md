# Divergence Records and Rule Variants

A divergence record says where a feature group or one of its Implementations differs from the group's reference contract. How a provider declares records and `VARIANTS` is in [Operation Groups](compute-framework-integration.md#operation-groups-one-group-one-implementation-per-framework), and how records rank implementations is in [Choosing among implementations](compute-framework-integration.md#choosing-among-implementations).

## What a record holds

| Field | Meaning |
| --- | --- |
| `source` | `feature_group`, `implementation` or `compute_framework`, stamped by mloda. |
| `framework` | The compute framework an Implementation or compute framework record applies on, stamped by mloda; `None` for a group record. |
| `kind` | `value`, `type`, `variant` (follows a named rule variant) or `gap` (a known shortfall that is shown but never ranks). |
| `cause` | `not_implemented`, `backend`, `environment` or `other`. |
| `reason` | One printable line; `describe()` returns `not implemented` for a reasonless `not_implemented` record, while the surfaces carry an empty reason. |
| `subtypes` / `outputs` | The subtypes or output parts it covers; both empty means the whole plugin. |
| `variant` | The rule variant name, on `variant` records only. |
| `docs` | Further explanation, required for cause `other`. A URL loses its query and fragment when stamped, so it links to a page, not a section. |
| `name` | An optional lower snake case machine key, such as `nan_is_null`; `None` when unset. |

Text fields are credential-scrubbed when stamped. A group may also declare `CONTRACT_VERSION`, an int of at least 1 naming the version of the reference contract it follows.

## Where it shows

| Surface | Fields |
| --- | --- |
| `PlanStep`, and so `explain()` | `divergences`, `contract_version`, `allowed_variants` ([explain and resolved_plan](mloda-api.md#explain-and-resolved_plan)) |
| Plan lock | the same keys on compute records ([What the file holds](plan-lock.md#what-the-file-holds)) |
| `HookContext` | `divergences`, `contract_version`, `allowed_variants` ([Reading call facts via HookContext](extenders.md#reading-call-facts-via-hookcontext)) |
| `FeatureGroupInfo` | `contract_version`, `divergences`, `variants` ([Inspecting Feature Groups](discover-plugins.md#inspecting-feature-groups)) |
| Service, MCP and CLI explain step record | `contract_version`, `divergences`, `allowed_variants` ([MCP Server and CLI](mcp-server.md#tools)) |
| `ComputeFrameworkInfo` | `divergences`, the framework's own records ([Inspecting Compute Frameworks](discover-plugins.md#inspecting-compute-frameworks)) |
| CLI `explain --format text` | each compute framework record once, with the steps it covers ([Command line](mcp-server.md#command-line)) |
| OpenLineage | the registry's `mlodaStep` facet |

`PlanStep`, the plan lock, and the service and CLI step records also carry `potential_nan_null_loss` ([Frameworks that hold NaN as null](#frameworks-that-hold-nan-as-null)).

A step lists the records of its group, its serving Implementation and its compute framework that apply, `gap` records included; `gap` records never rank an Implementation.

## Rule variants

A group lists the rule variants its contract allows in `VARIANTS`. An Implementation that follows one serves a feature only when the feature allows it with the group option `allow_variants`: a non-empty single-line string or a collection of them, read from the group options, never the context. Without it, when every fitting framework follows a variant the feature does not allow, resolution fails with a `FeatureResolutionError` whose eliminated candidates block reads:

```text
  - MyOperationFG (rule variant): MyOperationPandas on PandasDataFrame follows variant 'skip_nan', which this feature does not allow; to allow it add {"allow_variants": ("skip_nan",)} to the feature's options
```

When the group does not list the variant, the line ends `which MyOperationFG.VARIANTS does not list, so it cannot be allowed` and offers no option. The stage is the `rule variant` row of [the eliminated candidates block](troubleshooting/feature-group-resolution-errors.md#the-eliminated-candidates-block); `Elimination.variants` and `Elimination.allow_variants` carry the names ([Feature Group Matching](feature-group-matching.md)). What gets blocked, and when a pin raises, is in [Operation Groups](compute-framework-integration.md#operation-groups-one-group-one-implementation-per-framework). The service reports a `variant_not_allowed` detail with a `fix` of `{"allow_variants": [...]}` only when the group lists every blocking variant and the caller may set the option ([Tools](mcp-server.md#tools)).

## Frameworks that hold NaN as null

`ComputeFramework.nan_is_null()` declares that a framework cannot tell NaN from null (Pandas and SQLite return `True`, every other shipped framework `False`). The plan marks `potential_nan_null_loss` on a transfer or a requested result conversion onto such a framework. A join step is never marked; the transform into its destination carries it. A source load is not marked either: a load is where the data is born, and the plan cannot tell whether the source held both values. The declaration also puts a `gap` record named `nan_is_null` on every compute step the framework serves, source loads included. The mark and the record are advisory: nothing is rerouted and no `allow_variants` is needed.

### State and event

The `nan_is_null` record is a state: the step runs on a framework where NaN and null are one value. `potential_nan_null_loss` is an event: the step itself drops the distinction by moving data onto such a framework. A plan that stays on Pandas carries the record on every compute step and no mark.

A steward checks a plan for the record by `name`:

```python
from mloda.user import mloda

steps = mloda.explain(["sales"], compute_frameworks=["PandasDataFrame"], api_data={"SalesData": {"sales": [1.0]}})
held = [step.compute_framework_name for step in steps if any(r.name == "nan_is_null" for r in step.divergences)]
assert held == ["PandasDataFrame"]
```

The declaration replaces the `nan_as_null` operation records that only restate it: NaN and null merging as partition or group keys, tying in `order_by`, or being treated as the same missing value in fill, offset and smoothing operations. Records for what an operation does with a missing value stay, such as skipping NaN in `sum` or not counting it in `count`.

Known gap: Pandas is declared as folding NaN into null because mloda's transfers into it produce float64. A user-built nullable `Float64` frame moving to SQLite loses the distinction without a mark.

The service `lineage` field is a feature graph and carries no mark; OpenLineage consumers read the `PlanStep` property.

## Temporal limits

`ComputeFramework.temporal_limits()` returns a mapping of `TemporalLimit` (from `mloda.provider`) to a one-line reason, empty by default. Each entry becomes a `gap` record with cause `BACKEND`, named after the limit, after the `nan_is_null` record, and steps carry it the same way. A key that is not a `TemporalLimit` raises a `TypeError` naming the framework.

| Limit | Not held | Declared by |
| --- | --- | --- |
| `nanosecond_timestamps` | sub-microsecond digits | SQLite, Spark, Iceberg, PythonDict, DuckDB 1.x |
| `nanosecond_range` | a key aligned to nanoseconds outside years 1677 to 2262 | Pandas, Polars, PyArrow, DuckDB |
| `timestamp_units` | a timestamp is not held at its own unit (widened, narrowed or raises) | Polars, Spark, Iceberg, PythonDict |
| `date_units` | a date column is not held at its own type | Polars, Spark, Iceberg |
| `time_of_day` | a time-of-day column at its own unit or type | every shipped framework except PyArrow |
| `durations` | a duration column at its own unit or type | DuckDB, SQLite, Iceberg, PythonDict |
| `non_utc_zones` | zones other than UTC | Iceberg |
| `sub_hour_offsets` | fixed offsets such as +05:30 | Polars |
| `nested_aware_timestamps` | aware datetimes inside list or struct cells | Spark |

DuckDB declares `nanosecond_timestamps` only on 1.x, where an aware nanosecond timestamp is held at microseconds.
A committed plan lock on a built-in framework mismatches in `check_plan_lock` until it is rewritten with `write_plan_lock`. A lock written with DuckDB 1.x mismatches on 2.x, and the reverse.

## Upgrading

A third-party test host that declares a BACKEND temporal case now needs its framework to return a matching limit from `temporal_limits()`.

A plugin release that marks a backend behavior as a rule variant can turn a run that worked into this error; add `allow_variants` or use a framework without the variant.

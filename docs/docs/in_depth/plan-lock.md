# Plan Lock

## What it records and why

Strict mode and `PluginPolicy` decide which classes may take part in a request. The plan lock records which class wins per step (feature group, compute framework, specialization, joins, framework transforms) plus input wiring and join keys, and fails when that changes. See [Plugin Registry](plugin_registry.md) for the policy side.

## Usage

```py
from mloda.steward import check_plan_lock

session = mloda.prepare(features, compute_frameworks={PandasDataFrame})
check_plan_lock(session.resolved_plan(), "plan.lock")
session.run()
```

Call `write_plan_lock(plan, path)` to create or update the file, and review the change in the pull request. `check_plan_lock` never writes and raises `PlanLockMismatchError` with a unified diff, or with the expected content when the file is missing.

CI can check `mloda.explain(...)` without running anything. Pass the same `parallelization_modes` as the real run, since `prepare` and `explain` default to `None` and `run_all` to `SYNC`.

```py
from mloda.steward import write_plan_lock

write_plan_lock(mloda.explain(features, parallelization_modes={ParallelizationMode.SYNC}), "plan.lock")
```

## What the file holds

Sorted JSON with a `format` number (not in the content hash), the `requested_features` names (in the content hash), and one record per compute, join and transform step. Class paths are `module:QualName`. Duplicate steps keep one record each. The last column says whether a key enters `plan_content_hash`.

**Compute records**

| Key | Meaning | When present | In content hash |
| --- | --- | --- | --- |
| `feature_names` | The step's feature names, sorted. | always | yes |
| `feature_group` | The feature group class path. | always | yes |
| `compute_framework` | The compute framework class path. | always | yes |
| `compute_framework_reason` | Why the step runs on its framework, for example `pinned`. | always, may be null | no |
| `specialized_from` | Parent groups this group replaced (subclass preference). | always, may be empty | yes |
| `result_framework` | The `output_framework` option if set, else the framework of the returned frame type. | always, may be null | yes |
| `input_feature_edges` | Each output feature's input names. | always, may be empty | yes |
| `leaves_connection` | The handle of the connection a root read or a requested result converted into another framework (including `output_framework`) leaves, `<unnamed>` for an auto-named connection. | always, may be null | no |
| `implementation` | The serving `Implementation` (`module:qualname`), `neutral` for a source group loaded without one. | always, may be null | yes |
| `implementation_hash` | The hash of the first-party code the implementation reaches, its group included, never dependency versions; `unavailable` when the source cannot be read (refused by `write_plan_lock`). | always, null without an implementation | yes |
| `implementation_specialized_from` | The winner's concrete `Implementation` ancestors that serve the step's pair. | always, may be empty | yes |
| `feature_group_hash` | The group's code hash; `unavailable` (not refused) for a group without readable source, whose edits are then not tracked. | only when an inherited implementation serves a subclass group or a source group loads neutrally | yes |
| `credential_handles` | Declared and bound handle names, sorted, `<unnamed>` for an auto handle, `<pointer>` for a credential not in the collection, both reserved so no handle can use them. | only when the step has any | no |
| `runtime_parameters` | The runtime parameter keys the step declares, sorted. | only when the step declares any | no |
| `api_data_set` | The name of the api_data set the step reads. | only on a step that reads one | no |
| `artifact_inputs` | The step's feature names that accept a `run(artifacts=...)` value, sorted. | only when the step's group declares an artifact | no |
| `contract_version` | The group's `CONTRACT_VERSION`. | only when set | yes |
| `divergences` | The stamped, scrubbed records of the group, its serving implementation and its compute framework that apply, each with `source`, `framework`, `kind`, `cause`, `subtypes`, `outputs`, `reason`, `variant`, `docs` and `name`, sorted. | only when non-empty | no |
| `allowed_variants` | The rule variants the step's features allow, sorted. | only when non-empty | no |
| `potential_nan_null_loss` | `true` when the step has a requested result conversion onto a framework that folds NaN into null. | only when true | no |
| `twin_ordinal` | `"<i> of <n>"`, the record's place among its twins, ordered by the record text. | only on twin records | no |

**Join records**

| Key | Meaning | When present | In content hash |
| --- | --- | --- | --- |
| `left_feature_group` | The link's declared left feature group. | always | yes |
| `right_feature_group` | The link's declared right feature group. | always | yes |
| `join_type` | The link's join type. | always | yes |
| `compute_framework` | The merge destination framework. | always | yes |
| `source_compute_framework` | The framework merged in. | always | yes |
| `destination_side` | The declared side holding the destination, `left` or `right`. | always, may be null | yes |
| `join_keys` | The link's `left=right` column pairs. | always, null for append/union | yes |

**Transform records**

| Key | Meaning | When present | In content hash |
| --- | --- | --- | --- |
| `feature_group` | The destination feature group. | always | yes |
| `from_compute_framework` | The framework the data comes from. | always | yes |
| `to_compute_framework` | The framework the data is transformed into. | always | yes |
| `leaves_connection` | The handle of the connection the transform leaves, `<unnamed>` for an auto-named connection. | always, may be null | no |
| `potential_nan_null_loss` | `true` when the destination framework folds NaN into null and the source does not. | only when true | no |

For `leaves_connection`, a step bound implicitly to the same handle as its parent counts as on that connection.

An older lock of a plan whose records carry `feature_group_hash`, `credential_handles` or `divergences` fails once until rewritten; for `credential_handles` that includes a plan whose source binds a handle sorting before a declared one. `allowed_variants` came without a format bump, so existing locks stay valid. `potential_nan_null_loss` also came without one, but a lock of a plan with such a step fails `check_plan_lock` once; rewrite it with `write_plan_lock`. A `format` bump (now 11) makes a lock file written by an older mloda fail `check_plan_lock` until rewritten with `write_plan_lock`. A format 11 lock of a plan with twins fails once for the same reason: it lacks `twin_ordinal`.

**Twins**

Twins are compute steps of one feature group that write the same feature name (including injected ones), transitively, for example one name under two option sets or on two frameworks. The two sides of a link both write its index column but are different groups, so they are not twins.

`PlanStep.twin_key` is a 12 hex digit key of a compute step's feature names, group options, split-context values and input data match, scrubbed like the content hash. It holds no feature group or framework, so read it next to them. It is a pseudonym, not an address: a low-entropy value can be found by trying values, and twins that differ only in a scrubbed value, in address-like text or in function identity, or whose sources have a fallback identity, share a key, so pick their results by request. Values render as in `plan_content_hash`.

The lock holds no option values, so `twin_ordinal` tells twins apart instead: value-free, ordered by the record text, lock-only. It does not say which request a record answers; `explain` and the twin key do. `plan_content_hash` tells twins apart by their option values, and a change of a split-context value shows in `plan_content_hash`, not in the lock.

Since format 11 a compute record has a key for each kind of run input its step takes (`credential_handles`, `runtime_parameters`, `api_data_set`, `artifact_inputs`), so a missing key means the step takes none of that kind. `credential_handles` also lists a handle the source binds, which `run(credentials=...)` refuses. An api_data set passed to `prepare` that no step reads appears in no record, but `run()` still requires it and `session.run_surface` lists it.

When the only difference from the lock is a group's `contract_version`, `check_plan_lock` does not raise: it warns with `PlanLockContractVersionWarning` (from `mloda.steward`), naming each group with its locked and resolved version. A steward makes it fail with `warnings.filterwarnings("error", category=PlanLockContractVersionWarning)`.

`plan_structure_hash` includes the format number, so a bump changes it for every plan; `plan_content_hash` leaves the format out and changes only when the records do.

It never holds option values (except the handle names under `credential_handles` and the variant names under `allowed_variants`), `data_access_identity` (beyond the api_data set name), feature group or implementation versions, per-run ids or the mloda version. An overridden `Implementation.version()` does not reach the lock, which reads the hash.

## What it does not cover

- Code changes inside a feature group class. An implementation's code is covered by `implementation_hash`. For groups use `FeatureGroup.version()` on `HookContext`, see [Feature Group Version](feature-group-version.md).
- The neutral path: a group's own `load_neutral` is not hashed. Use `HookContext.feature_group_version`.
- Data.
- Extenders.

## Declared credential handles

The content hash includes the name of a declared credential handle, never the credential; the lock's `credential_handles` key is left out of it. `PlanStep.bound_credential_handle` is not written to the lock. A credential handle names a role, never an environment, so one lock serves every environment. `explain()` validates
handles like `prepare()`, so a CI lock check registers a placeholder credential (8 characters or longer, with the
required fields) under each declared handle. A credential value in an option is refused at planning. See
[Declaring a credential handle](named-data-access-handles.md#declaring-a-credential-handle).

## Structure hash

`plan_structure_hash(plan)` (from `mloda.steward`) is the sha256 hex of the lock text, so an equal hash means an equal lock file. A session with extenders carries it as `PlanContext.structure_hash`. Like the lock it excludes option values (except the handle names under `credential_handles` and the variant names under `allowed_variants`) and data access values (a user-named connection handle appears in `leaves_connection`, so renaming one changes the lock; auto handles never appear), so it is a plan-shape fingerprint, not a reproducibility or audit fingerprint. It includes the reason text and the lock format number, so it can change between mloda releases. The churn sources below apply.

`plan_content_hash(plan)` (`PlanContext.content_hash`, from `mloda.steward`) is the audit fingerprint. It hashes the lock records (including `implementation_hash`) minus the "no" keys and the format number, and adds each compute step's group option values and, per feature, its context values except runtime keys, scrubbed like group options. A context value without a lossless text (a frame, array, bytes, callable or object) hashes as its type name plus a digest of its pickle, or of its address-free repr when it cannot be pickled. A change in a picklable value changes the hash; an unpicklable value (a lambda, an object holding a lock) hashes by its repr, and a module-level function by its name, so changing its body does not change the hash; equal values built differently can hash apart. Pickling runs a value's own `__reduce__` or `__getstate__` at plan time. The digest is a pseudonym: a low-entropy value inside an opaque object can be found by trying values. A per-request context value such as a trace id changes it unless the group declares it a runtime key, and a changed plugin default changes it. Option values are hashed in full, with two exceptions: a source pointer adds only its key names, and values under credential-shaped keys are masked. A secret under any other key, or inside a URL, is hashed. A `connection_handle` option holding an auto handle hashes as `<unnamed>`, so the order of an unnamed collection does not change it. It excludes the data access value, a link's asof config and discriminators, ids, per-run tokens and `FeatureGroup.version()` (it embeds the mloda version, so an unchanged plan would change on every upgrade; use `HookContext.feature_group_version` for that). Group and context option values render through their repr, with addresses removed (except dates and datetimes, which render as ISO text of their normal form); a `Feature` value renders by its name, options (context included), data type, domain, and compute framework and implementation pins, and `Index` and `Domain` by their values. Any other object without its own repr renders as its class name, so values differing only in it hash alike. Credential-shaped keys are masked inside mappings, lists, tuples, sets and `Feature` and `Options` values.

## Churn sources

- A reason can change without a framework change, for example `saves 1 conversion` to `saves 2 conversions`.
- Moving a class to another module changes its path.
- Classes created at runtime (for example via `DynamicFeatureGroupCreator`) get a module path that does not say where they came from (`abc:<ClassName>`), so two with the same class name share one path.
- Classes defined in `__main__` are refused by `write_plan_lock`, as is an implementation whose `implementation_hash` is `unavailable` (its source cannot be read).
- An edit to first-party code an implementation reaches (`mloda_plugins` or user code, its group included) changes `implementation_hash`. A dependency or mloda upgrade alone does not.
- A mapping option value other than a plain dict (for example `OrderedDict` or `MappingProxyType`) hashes as a plain dict in `plan_content_hash`, so its content hash changed once when masking started to walk it.
- Context values count in `plan_content_hash`, so the content hash of a plan holding one changed once. An upgrade of Python or of the library that owns a value's type can change the digest of a frame, array or other object in context.
- A `Feature`, `Index` or `Domain` option value hashes by its content, so the content hash of a plan holding one changed once.
- Credential-shaped keys inside a `Feature`, `Options` or set option value are masked, so the content hash and twin key of a plan holding one changed once.
- A `date` or `datetime` option value renders as ISO text of its normal form (aware values in UTC) instead of its repr, so the content hash of a plan holding one changed once.

A corrupt lock file raises `json.JSONDecodeError`.

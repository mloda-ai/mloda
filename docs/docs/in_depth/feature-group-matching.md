# Feature Group Matching Criteria

## Overview

The mloda framework uses a sophisticated matching system to determine which feature group should handle a given feature. The modern approach supports both traditional string-based matching and configuration-based matching through the unified `FeatureChainParser`.

## Matching Process

When a feature is requested, the system checks all available feature groups to find the one that should handle the feature. This is done through the `match_feature_group_criteria` method in each feature group, which now typically uses the unified parser approach. Feature and column names match case-sensitively; see [Column name case sensitivity](compute-framework-integration.md#column-name-case-sensitivity).

`match_feature_group_criteria` checks name fit only. Declare dependencies in `input_features`; a derived group's match hook does not need to scan readers or call `has_source`. Resolution caches `input_features` per run, so its result should depend only on its options and feature name.

A loaded subclass replaces its parent whenever both match; see [A loaded subclass replaces its parent](troubleshooting/feature-group-resolution-errors.md#a-loaded-subclass-replaces-its-parent) for what keeps it out. When several candidates remain after subclass takeover and whole-name narrowing, resolution checks each one's input chain in the run's environment. A candidate with an unresolvable input is eliminated with stage `inputs`, and one viable candidate wins; a subclass takeover is final, and a sole candidate reports a failure at its actual dependency.

## Modern Unified Matching

The recommended approach uses `FeatureChainParserMixin`, whose default `match_feature_group_criteria` already does this. Override it only to add your own checks, and reach the parser through `cls.match_parser_criteria`, which reads `PROPERTY_MAPPING` (configuration-based matching) and `PREFIX_PATTERN` / `SUFFIX_PATTERN` (string-based matching) off the class:

### 1. Dual Approach Support

```python
from mloda.provider import DefaultOptionKeys
from mloda.user import Options

@classmethod
def match_feature_group_criteria(cls, feature_name, options, data_access_collection=None):
    return cls.match_parser_criteria(feature_name, options)
```

Do not call `FeatureChainParser.match_configuration_feature_chain_parser` directly from a match hook: it raises on an option value the `PROPERTY_MAPPING` rejects. An exception out of a match hook is contained as a `match hook` near-miss for that candidate instead of taking the whole resolution down, but a contained crash is a worse reason than a rejection. `match_parser_criteria` turns that rejection into a non-match, and the reason still reaches the user in the "No feature groups found" error.

`match_parser_criteria` does not run `match_guard`, the in_features count or name agreement; a widening override keeps the value and guard checks with `cls.passes_option_declarations(options)`.

To report why a `match_guard` declined a value without overriding `match_feature_group_criteria`, declare `expected` on the spec instead; see [PROPERTY_MAPPING Configuration](property-mapping.md).

Containment covers plugin raises only: a framework-owned raise (a forwarded value contradicting the feature name, a rejected effective-options build) still aborts the whole resolution, because it reports a misconfiguration you have to fix. To make a plugin raise behave like one, `escalate_match_abort(exc)` marks the raise and returns the same exception, and `is_match_abort(exc)` reports whether the mark is present (both from `mloda.provider`); this is the supported way to escalate a match-time misconfiguration.

During a candidate's input-chain attempt, only a `FeatureResolutionError` from an input (a missing input, a rejection, or a source refusal, pointed or not) and an unmarked raise of the candidate's own `input_features` or `set_feature_name` (logged) are contained; marked match aborts, framework validation errors and `FEATURE_GROUP_MATCHED` extender raises still abort resolution.

Filter matching contains the same way: a raise is a non-match for that probe and is recorded in `GlobalFilter.dropped_filters` as a `match hook` near-miss, as is a typed decline the matcher records; a framework-owned raise still aborts. Read the report on the prepared session's `global_filter`; `run_all` reports through the WARNING logs only. See [How filters reach your FeatureGroup](filter_data.md#how-filters-reach-your-featuregroup) for the gates and [Filter scope](filter_data.md#filter-scope-is-the-featureset) for how a matched filter attaches to the whole `FeatureSet`.

A filter whose column is served by a different data source than its feature is dropped and recorded in `dropped_filters` as an `input data` near-miss naming both sources. A filter column found in several files of a file-source group resolves to the host feature's file; otherwise the filter is dropped with the warning. A string `feature_group` scope that matches no accessible group adds a `Did you mean one of: ...?` line to the failure message.

Every caller reads the return by truthiness: any falsy value is a non-match, any truthy value a match (filter matching also reports a falsy value that is not `False`).

A recorded rejection can carry a machine-readable `code` (a `DeclineCode` from `mloda.provider`), rendered as ` [code: <value>]` after the reason and available as `Elimination.code`. Tools should match on the code, not the reason text. A plugin subclasses `DeclineCode` with its own prefixed members (for example `"myplugin_stale_cache"`) and passes `code=` to `record_match_rejection`. A `"variant"` elimination, or an `"inputs"` elimination whose input is variant-blocked, also carries `Elimination.variants` (the blocked variant names) and `Elimination.allow_variants` (the `allow_variants` value that would admit the candidate, empty when its group does not list the variant).

A match hook that refuses the feature because of its name, for example an unknown output part, records the reason with `record_match_rejection(cls.__name__, reason, stage=NAME_STAGE)` (both from `mloda.provider`) and returns `False`; the near-miss then reads `feature name` instead of `option value`. Record the reason only when the name is otherwise addressed to the group, for example its base or prefix matches but the output part is unknown; a plain name mismatch returns `False` without recording anything.

In a plugin test, `collect_match_rejections()` (from `mloda.provider`) collects what a direct `match_feature_group_criteria` call recorded. It yields a dict from the owner name (the class name on built-in paths) to a `MatchRejection` (`reason`, `stage`, `candidates`, `refusal`, which equality ignores, and `code`) and restores the previous window on exit. Open one window per call: the first recording per owner wins, so a reason from an earlier call in the same window masks a later call's. It collects nothing around `mloda.run_all`, because the engine opens its own window per candidate. See [Feature Group Testing](feature-group-testing.md) for an example.

Feature resolution passes declared (pre-default) options; filter matching passes effective (post-default) ones, so a hook that reads option values can see different values on the two paths. See [Applying declared defaults](property-mapping.md#applying-declared-defaults).

#### Option writes from a match hook

A match hook may write into the options it is handed. Each candidate matches against its own shallow copy of the request's options, and only the winner's copy (values, non-forwarded marks, own-key provenance) is applied to the feature. A candidate that returns `False`, raises, or is dropped by a later gate leaves nothing behind, and a failed resolution leaves the options as requested. The hook keeps its `bool` return, so existing hooks need no change, but must not keep the options reference after returning. Rebind a value rather than mutating a nested container in place, since the copy is shallow.

### 2. PROPERTY_MAPPING Configuration

`PROPERTY_MAPPING` maps each option key to a `PropertySpec` that validates configuration-based features (strict membership, `element_validator`, `match_guard`); see [PROPERTY_MAPPING Configuration](property-mapping.md) for the full model.

## Default matcher (plain FeatureGroup)

A `FeatureGroup` that does not override `match_feature_group_criteria` matches by these rules:

1. **Class Name Match**: The feature name exactly matches the feature group's class name.
   ```py
   feature_name == FeatureGroup.get_class_name()
   ```

2. **Prefix Match**: The feature name starts with the feature group's class name as a prefix.
   ```py
   feature_name.startswith(FeatureGroup.prefix())  # Default prefix is "ClassName_"
   ```

3. **Explicitly Supported**: The feature name is in the set of explicitly supported feature names. A group that generates its own data subclasses `DataCreatorFeatureGroup` and declares names this way.
   ```py
   feature_name in FeatureGroup.feature_names_supported()
   ```

4. **PROPERTY_MAPPING**: A group matched by rules 1 to 3 must still pass its `PROPERTY_MAPPING`: required options present, present values valid, and every `match_guard` satisfied. See [Property Mapping](property-mapping.md#a-plain-feature-group).

## Matching Examples

### Modern Feature Group (Aggregation)

```python
from mloda.user import Feature, Options

# String-based matching
feature = Feature("sales__sum_aggr")  # Matches via pattern

# Configuration-based matching
feature = Feature(
    "placeholder",
    Options(context={
        "aggregation_type": "sum",
        "in_features": "sales"
    })
)  # Matches via PROPERTY_MAPPING validation
```

Group and context parameters decide which feature group instance a feature joins; see [Parameter classification](property-mapping.md#parameter-classification).

## Declared Attributes and Input Requirements

A feature group can override the classmethod `declared_attributes(features)` to return what its output means, as a mapping of `str` keys to scalar (`str`, `int`, `float`, `bool`) values, for example `{"scale": 5000, "sensor": "Kinect"}`. The default is `{}`, and non-scalar values, non-finite floats (`NaN`, `Infinity`) and integers outside the signed 64-bit range are dropped, so a consumer requiring such a key sees no such key.

A feature states what it must find declared through the `required_declarations` keyword, for example `Feature("depth_raw", required_declarations={"scale": None})`, returned from `input_features()` or passed in a request. The mapping is key to required value: `None` accepts any declared value, anything else must be equal and of the same type (`True` does not satisfy `1`). Resolution checks each input feature against the declarations of the candidate feature group merged with those of its selected reader (the reader wins on a shared key). It calls `declared_attributes(None)`, so a declaration that depends on the runtime `FeatureSet` cannot be checked. A candidate that misses it, a source FeatureGroup included, is refused as its own class, and a sibling group can still match. The elimination is recorded at the `declarations` stage. A `declared_attributes` that raises counts as a miss. When no candidate is left, the run fails before any data is loaded, naming the consumer (or the request) and the key. The requirement belongs to the Feature object, so a shared instance carries it for every consumer that returns it. Features that differ only in `required_declarations` count as the same feature: they merge at intake, and a set keeps one of them. A chained group whose `input_features` builds bare Features from the parsed name must override `input_features` to attach one.

At execution time core calls `declared_attributes(features)` with the runtime `FeatureSet` and exposes the result to extenders (see [Extender Reference](extenders.md#reading-call-facts-via-hookcontext) for `HookContext.declared_attributes`, the feature group's on its calculate and validate hooks, the source group's on `INPUT_DATA_LOAD`). Plan-time checks (`required_declarations`) only see `declared_attributes(None)`, and `FEATURE_GROUP_MATCHED` carries no declarations (`INPUT_DATA_MATCH` carries the candidate source group's `declared_attributes(None)`), so a declaration a governance check relies on (license, classification) must not depend on the `FeatureSet`. On a prepared plan core calls it once per step and hook (and reads the group's `version()` once per step and hook), and again only on a run that binds runtime parameters or artifacts. Declarations describe the data and leave through telemetry, so never put option values or credentials in them.

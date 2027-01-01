## Join datasets

The framework merges data from feature groups automatically when a feature depends on a setup like these:

-   feature groups on different compute frameworks,
-   the same compute framework with different sources,
-   the same feature group with different feature options,
-   one base feature group joined to several right-side feature groups within one framework.

To merge data from feature groups in one of these setups, define a Link; the ComputeFramework performs the merge if it supports it. The sections below cover **Index**, **JoinType**, **Link**, and the **merge** in the ComputeFramework.

#### Index

The Index class defines the keys (columns) used to merge datasets. An index is a tuple of strings.

Properties:
    
-   Multi-Index Support: Supports multi-column keys for complex merges.
-   Comparison Operations: Methods to compare indexes and determine subset relationships.
-   Utility Methods: Provides methods to check if the index is a multi-index.
-   Result keys: `Feature(..., keep_index=True)` returns the key columns with the result, and setting `Feature.index` also decides which link side a feature binds to when links exist. In a feature config: `{"name": "income", "keep_index": true, "index": ["customer_id"]}`.

Example:

```python
from mloda.user import Index

# Create an Index with a single column
single_column_index = Index(('user_id',))

# Create an Index with multiple columns (multi-index)
multi_column_index = Index(('user_id', 'timestamp'))

# Check if an index is a multi-index
is_multi = multi_column_index.is_multi_index()  # Returns True

# Check if single column is a part of a composite index
is_a_part_of = single_column_index.is_a_part_of(multi_column_index) # Returns True
```

#### JoinType

Join Types specify how two datasets are merged based on their keys: `INNER`, `LEFT`, `RIGHT`, `OUTER`, `APPEND`, `UNION` and `ASOF` (point-in-time: equi match on the by-keys, nearest time match on the time columns), all members of `JoinType` (importable from `mloda.user`). Prefer left joins over `RIGHT`; the declared left feature group's data is the merge engine's left argument, whichever compute framework the join executes in.

ASOF joins are created via `Link.asof(...)` / `Link.asof_on(...)`, carrying time columns plus
`direction`/`tolerance`/`allow_exact_matches` (pandas `merge_asof` semantics). The by-keys (the
join `Index`) drive the equi match; the time columns drive the inequality match. ASOF is a LEFT
join: every left row survives, with null right columns when no match is found.

**Backend support.** Implemented for `pandas`, `polars` (eager and lazy), `duckdb`, `python_dict`,
`pyarrow`, `sqlite`, and `spark` (requires Java 17+ on `JAVA_HOME`). `iceberg` has no merge
engine and does not support joins.

Support per backend (`yes`: works; `raises`: `ValueError`):

| Backend | `direction='nearest'` | `allow_exact_matches=False` | Time-column kinds joined |
| --- | --- | --- | --- |
| pandas | yes | yes | number, date, instant, wall time, duration |
| polars | yes | yes | number, date, instant, wall time, duration |
| polars (lazy) | yes | yes | number, date, instant, wall time, duration |
| python_dict | yes | yes | number, date, instant, wall time, duration |
| pyarrow | raises | raises | integer, date, instant, wall time (no durations) |
| duckdb | raises | yes | number, date, instant, wall time, duration |
| sqlite | raises | yes | number, date, instant, wall time (no durations) |
| spark | raises | yes | number, date, instant, wall time (no durations) |

One tolerance rule on every backend, checked once by `merge_asof()` before the engine's `_merge_asof` runs: on a date,
timestamp or duration time column `tolerance` is a `timedelta`; on a numeric one it is a number in the
column's unit. A gap equal to the tolerance matches (the tolerance is inclusive). A `bool`, a negative value (both at `Link.asof(...)` construction), a number on a temporal
column, a `timedelta` on a numeric column and mismatched kinds (date vs timestamp, timestamp vs numeric)
raise `TimeValueError` with the same message on every backend. Each engine converts a `timedelta` to its own
form; `pyarrow` floors it to a whole number of the column's unit (a day on date columns). On two integer
columns a number tolerance is floored, so `2.5` acts as `2`; an integer column against a float column follows the
backend. A `timedelta` tolerance beyond the int64 microsecond range (about 292,000 years), such as
`timedelta.max`, means no limit. `pyarrow` (Acero `Table.join_asof`) and the SQL/Spark backends express only a
directional match. Acero joins only integer, date and timestamp time columns (no float or duration columns). The
remaining errors come from the merge engine at run time.

Migration: a number tolerance on a date, timestamp or duration column, a `timedelta` on a numeric column,
a tolerance on a time-of-day column, a date vs timestamp pair on `sqlite` and `duckdb`, and a timestamp vs
numeric pair on `duckdb` now raise `TimeValueError` (`sqlite` already raised on timestamp vs numeric; only the exception type changed).
A `Decimal` or numpy `timedelta64` tolerance is rejected too. A third-party as-of merge engine needs a `column_classifier` (and `get_column_names`, which enables the missing-time-column and repeated-column checks): without one an as-of join raises `TimeValueError`, with or without `coerce_time_columns`. Leftover `_column_semantics` or `provides_column_semantics` definitions raise `TypeError` at class creation. Time-of-day columns (`time of day`) are no longer as-of keys and raise (they joined on polars, pyarrow and duckdb). A typed all-null column is unknown rather than non-ordered, so the as-of check skips it. pandas non-empty object time columns other than dates raise `TimeValueError` instead of pandas' `MergeError`; object date columns join. python_dict ISO-8601 text is `text`, and a column mixing naive and aware datetimes is `other`. A Spark `TimestampType` column without a recorded zone is an instant: a naive filter bound or a wall time partner raises. Time-window reference columns accept `date`, while forecasting rejects one for hour, minute or second steps; both reject `duration` and `time of day`. A Spark-native `TimestampType` column without a recorded zone now resolves to `TIMESTAMP_MICROS_TZ`, so a strict `TIMESTAMP_MICROS` declaration on it fails. A python_dict column mixing naive and aware datetimes is `other`, so the filter guard does not check it. A pandas timedelta (`duration`) column against a datetime filter bound now raises the awareness error.
A third-party engine renames its `merge_asof` to `_merge_asof` (a leftover `merge_asof` override raises
`TypeError` on an as-of join), and its `validate_asof_time_columns` returns the config as a third item. The
shipped `AsofMergeEngineSuite` checks kinds, tolerance and missing columns.

Other cross-backend caveats:

-   **Overlapping non-key columns (as-of joins).** If the left and right frames share a column name other than the
    by-keys/time columns, `pandas` keeps both with `_x`/`_y` suffixes, whereas `pyarrow` and the
    SQL/`polars`/`python_dict` backends keep the left column and drop the right one. Rename
    conflicting columns upstream if you need both.
-   **`sqlite` text keys**: a text join key or as-of by-key against a date or timestamp key raises `TimeValueError`; two text keys join as text.
-   **`sqlite` date/timestamp columns** (time column and `by` keys) match by instant (UTC offsets and DST respected).
    Naive timestamps and dates are read as UTC (a date is midnight).
-   **Time-column dtype.** As-of time columns must be an instant, wall time, date, number or duration. Any
    other column (e.g. ISO-date strings, time of day) raises a clear `TimeValueError` naming the
    column; cast it to a real datetime or numeric before joining. This is enforced uniformly across
    all backends inside the merge engine at run time.
    A pandas object column holding only dates joins as a date and keeps its date type; any other
    non-empty object column raises. A zero-row `pandas` object time column (on pandas 2 also a zero-row
    string column) joins as the other side's type; a date side keeps its date type.
    Null time values raise, also on typed columns, while other backends keep the left row.
-   **`coerce_time_columns`** (opt-in flag on `Link.asof(...)` / `Link.asof_on(...)` /
    `AsOfJoinConfig`, default `False`). With the default, the strict error above applies.
    When `True`, ISO-8601 text time columns are parsed on every backend (one side or both) and the result keeps
    the original text. The text decides the kind: date-only text is a `date`, text without an offset a
    `wall time`, text with `Z` or an offset an `instant` (UTC). A column that mixes kinds, or a cell outside
    `YYYY-MM-DD[THH:MM[:SS[.f]][Z|+HH:MM]]`, raises `TimeValueError` naming the column. A parsed side then meets
    the other side's kind like a typed column (a `date` against a `wall time` raises). A column without a value
    takes the other side's kind. The tolerance must be a `timedelta`. Migration: `sqlite` no longer yields
    `julianday` numbers, PythonDict CSV ISO dates become `date`, and a third-party engine that coerces needs
    `_project_columns`. Empty text cells are null. When the right time column shares its name with a left column
    and the two time columns differ, the left column wins and the right one stays parsed, not text. See the
    [comparison contract](comparison-contract.md).
-   **Ties.** When two right rows share the identical boundary timestamp within a by-key, the chosen
    row is backend-defined (each engine applies its own internal tie rule). `python_dict`,
    `duckdb`, `sqlite`, and `spark` resolve ties deterministically (smallest surviving right column
    values win); the other backends follow their native `merge_asof` behavior. Do not rely on
    a specific tied row being selected across backends.

#### Link

A Link specifies the relationship of:

-   join type,
-   the feature groups involved,
-   and the indexes to use for the join.

```python
from mloda.user import Link, JoinSpec
from mloda.provider import FeatureGroup

# Assume FeatureGroupA and FeatureGroupB are defined feature groups
feature_group_a = FeatureGroup()
feature_group_b = FeatureGroup()

# JoinSpec accepts multiple index formats:
# - String for single column: "id"
# - Tuple for single/multiple columns: ("id",) or ("col1", "col2")
# - Explicit Index: Index(("id",))

# Simple single-column join using string
link = Link.inner(
    left=JoinSpec(feature_group_a, "id"),
    right=JoinSpec(feature_group_b, "feature_a_id")
)

# Multi-column join using tuple
link = Link.inner(
    left=JoinSpec(feature_group_a, ("id", "timestamp")),
    right=JoinSpec(feature_group_b, ("ref_id", "ref_time"))
)

# Explicit Index syntax (equivalent to string/tuple above)
link = Link.inner(
    left=JoinSpec(feature_group_a, Index(("id",))),
    right=JoinSpec(feature_group_b, Index(("feature_a_id",)))
)
```

For a complete, runnable pipeline from two CSVs to one output table, see the registry's
[table pipeline guide](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/feature-group-patterns/30-table-pipelines.md).

#### Convenience _on Methods

For feature groups that define `index_columns()`, you can use the convenience `_on` methods to automatically derive the join index:

```python
from mloda.user import Link, Index

# Define feature groups with index_columns
class UserFeatureGroup(FeatureGroup):
    @classmethod
    def index_columns(cls):
        return [Index(("user_id",))]

class OrderFeatureGroup(FeatureGroup):
    @classmethod
    def index_columns(cls):
        return [Index(("user_id",)), Index(("order_id",))]

link = Link.inner(
    JoinSpec(UserFeatureGroup, UserFeatureGroup.index_columns()[0]),
    JoinSpec(OrderFeatureGroup, OrderFeatureGroup.index_columns()[0])
)

# The _on method derives the same link:
link = Link.inner_on(UserFeatureGroup, OrderFeatureGroup)

# Select specific index when feature group has multiple (0-based position):
link = Link.inner_on(UserFeatureGroup, OrderFeatureGroup, left_index=0, right_index=1)
```

Available `_on` methods: `inner_on`, `left_on`, `right_on`, `outer_on`, `append_on`, `union_on`, `asof_on`

**Note:** The `_on` methods raise `ValueError` if the feature group doesn't define `index_columns()` or returns an empty list, and `IndexError` if the specified index position is out of range.

**Note:** Explicit `JoinSpec` works regardless of whether the feature group defines `index_columns()`. The engine automatically injects the join columns specified in the `JoinSpec`, and for as-of joins the time columns, into that feature group's feature set. The `_on` shorthand requires `index_columns()`.

#### Star Joins (Link.star)

When several feature groups share one row-index column and all join back to a single hub, `Link.star` builds the whole set of links in one call instead of a hand-rolled loop of `Link.inner(...)`:

```python
from mloda.user import Link, JoinType
from mloda.provider import FeatureGroup

# A hub feature group and two spokes that share the "row_id" column:
class HubFG(FeatureGroup):
    pass

class SpokeAFG(FeatureGroup):
    pass

class SpokeBFG(FeatureGroup):
    pass

# First feature group is the hub; every remaining group is a spoke joined to it
# on the shared index column. Returns a set of Links.
links = Link.star(HubFG, SpokeAFG, SpokeBFG, index_column="row_id")

# Equivalent to building, by hand:
#   Link.inner(JoinSpec(HubFG, Index(("row_id",))), JoinSpec(SpokeAFG, Index(("row_id",))))
#   Link.inner(JoinSpec(HubFG, Index(("row_id",))), JoinSpec(SpokeBFG, Index(("row_id",))))
```

- **`index_column`** is keyword-only and accepts a `str`, a `tuple[str, ...]` (multi-column), or an explicit `Index`. It is normalized once and reused on both sides of every link, so all three forms are equivalent.
- **`jointype`** is keyword-only and defaults to `JoinType.INNER`. It accepts a `JoinType` or its string form and must be one of `inner`, `left`, or `outer`; the same type is applied to every spoke:

```python
links = Link.star(HubFG, SpokeAFG, SpokeBFG, index_column="row_id", jointype=JoinType.LEFT)
```

- `right`, `append`, and `union` are rejected with a `ValueError` (a star anchors on the hub, so they do not fit); `asof` joins need `Link.asof(...)`.
- At least two feature groups are required (a hub plus one spoke), and the hub class cannot also appear as a spoke. Duplicate spokes collapse in the returned set.
- **Scope:** `Link.star` targets joins between distinct feature-group classes and does not carry discriminators, so it cannot disambiguate multiple same-class nodes. For same-class self-joins, use `Link.inner` with discriminators (see below).

The returned set is passed straight to `mlodaAPI` like any other link set.

**Known limits when several links feed one consumer**

Joins feeding one consumer run in sequence, each on the previous join's frame, so the result must not depend on their order. When two links share a group `B`, as in `Link.left(JoinSpec(A, ...), JoinSpec(B, ...))` and `Link.left(JoinSpec(C, ...), JoinSpec(B, ...))`, each join treats `B` as inner, outer, kept (the kept side of a left, right or asof join) or dropped.

-   Planned: inner with inner, outer with outer, kept with kept, and kept with inner.
-   Rejected at plan time: dropped with inner, dropped with outer, inner with outer, and two left or right joins that drop `B` and keep different groups.
-   Rejected only when both joins join `B` on the same index and the dropped or outer join's two keys share one column name: dropped with kept (a chain such as `Link.left(A, B)` plus `Link.left(B, C)`) and kept with outer. Differently named keys, as in a foreign key chain, stay planned.
-   Fix: keep `B` in every left or right join (`Link.star(B, A, C, index_column=..., jointype="left")`; an inner join beside them is fine), use one join type for all links, or read the joins in separate consumers.
-   Two members of one link side (see below) count as two such links.
-   A consumer that skips a join another consumer reads gets its own joins; the plan-time rejection stays for two members of one link side, unless the skipped join is a left, right or asof join keeping the shared group.
-   An input copied into the frames of two others that never meet again (a star whose consumer runs on the framework of two spokes, but not of the hub) is refused at plan time. Fix: compute the hub and the consumer on one framework.

#### Same-Class Joins with Discriminators

When joining a feature group with itself (or two nodes of the same class loading different data sources), you need to distinguish between the left and right instances using **discriminators**.

**Discriminators** are optional dictionary parameters (`left_discriminator` and `right_discriminator`) that match against feature options:

```python
from mloda.user import Feature, Index, Link

# Define an example feature group for demonstration
class UserFeatureGroup(FeatureGroup):
    @classmethod
    def index_columns(cls):
        return [Index(("user_id",))]

# Option 1: Using _on method (recommended when index_columns is defined)
link = Link.inner_on(UserFeatureGroup, UserFeatureGroup,
                     left_discriminator={"side": "left"},
                     right_discriminator={"side": "right"})

# Option 2: Using explicit JoinSpec
left = JoinSpec(UserFeatureGroup, "user_id")
right = JoinSpec(UserFeatureGroup, "user_id")

link = Link("inner", left, right,
            left_discriminator={"side": "left"},
            right_discriminator={"side": "right"})

# Option 3: Derive the discriminators from the two features
left_age = Feature("age", options={"side": "left"})
right_age = Feature("age", options={"side": "right"})
link = Link.from_features("inner", left, right, left_age, right_age)
```

`Link.from_features` uses the group options that differ between the two features as discriminators, and raises if a side has none. It also builds ASOF links when given `asof_config=AsOfJoinConfig(...)`, importable from `mloda.user`.

The execution planner validates that the discriminator key-value pairs exist in the corresponding feature's options to correctly identify which instance belongs to which side of the join.

The two sides may use different key column names: each side's key column is injected only into the nodes matching that side's discriminator.

Discriminators are part of a link's identity, so two links that differ only by their discriminators are distinct in `links=`, letting one node join to several same-class nodes.

#### Polymorphic Link Matching

Links support inheritance-based matching, allowing a link defined with base classes to automatically apply to subclasses. This enables defining generic join relationships that work across feature group hierarchies.

**Matching Rules:**

1. **Exact match first**: If a link's feature groups exactly match the classes being joined, it takes priority over any polymorphic matches.

2. **Balanced inheritance**: For polymorphic matches, both sides must have the same inheritance distance from the link's defined classes. This prevents sibling class mismatches.

3. **Most specific wins**: Among valid balanced matches, the link closest in the inheritance hierarchy is selected.

**Example:**

```python
# Define a base feature group hierarchy
class BaseUserFeatureGroup(FeatureGroup):
    pass

class PremiumUserFeatureGroup(BaseUserFeatureGroup):
    pass

class StandardUserFeatureGroup(BaseUserFeatureGroup):
    pass

# Define a link using base classes
link = Link.inner(
    left=JoinSpec(BaseUserFeatureGroup, "user_id"),
    right=JoinSpec(BaseUserFeatureGroup, "user_id")
)

# This link will match:
# - (PremiumUserFeatureGroup, PremiumUserFeatureGroup) ✓
# - (StandardUserFeatureGroup, StandardUserFeatureGroup) ✓
# - (BaseUserFeatureGroup, BaseUserFeatureGroup) ✓

# This link will NOT match (sibling mismatch):
# - (PremiumUserFeatureGroup, StandardUserFeatureGroup) ✗
```

The balanced inheritance rule ensures that joins only occur between "parallel" subclasses - both sides must be at the same level in the inheritance hierarchy relative to the link definition.

Key injection follows the same subclass rule: a link declared on a base class injects its join columns into subclass nodes on that side just as it would the declared class, so a subclass must provide those columns even when a more specific link also applies. Discriminators narrow the side only when a class matches both sides. A node whose requested feature is itself one of its links' key columns gets the remaining columns of each key that holds it (and the as-of time column) but no key of another link, which keeps batches named after their key column distinguishable. The exception is a key the reading feature group chose: by `link=` on one of its inputs, when it does not already request that key column, or by `index=` on this node. `APPEND` and `UNION` links merge without keys, so at most their first key column is injected.

A feature group can compute a join key from its own inputs. If those inputs are available, the computed key wins over the raw source column of the same name, even if you do not request the key; otherwise the key comes from the source as is. The key and the features joined on it must come from the same sources; if they cannot, put the key in its own feature group. A key must not depend on a context option that differs between the features joined on it.

When multiple batches match (e.g. three subclasses all matching a base-class link), the engine picks the links by their keys: `index=` on an input of either side selects the links with that key on its side (`left_index` or `right_index`), and a link whose key column is requested as another batch of that side belongs to that batch. Give each link a key column that identifies its batch. Members that one link cannot tell apart this way are rejected, see below.

**One consumer joining two members of one link side**

A base class and its subclass can both match one side of a link, for example a consumer reading `A`, `A1(A)` and `B` over one link between `A` and `B`. The members are never joined to each other: each is joined to the other side, and the consumer must read the one frame both joins merge into. Whether that plans depends on the compute frameworks:

| Members | Other side | Consumer | Result |
| --- | --- | --- | --- |
| On different frameworks | On one member's framework | On that framework | Planned; a left or right join that keeps the member side is rejected |
| On different frameworks | On one member's framework | On another framework | Rejected: the consumer must run where that same-framework join runs |
| On different frameworks | One feature group, on a framework no member uses | On the other side's framework, reading both members directly | Planned for inner and outer joins, and for a left or right join that keeps the other side |
| On different frameworks | On a framework no member uses | On a member's framework, or reading a member through a feature in between | Rejected: read one member of the link side per consumer |
| On one framework | Any | Any | Rejected at plan time when one link joins both members: read one member of the link side per consumer, and declare one link per member (links whose `right_index` each name one member are fine) |

Each member's join counts as a separate link into the consumer's frame, so the [known limits when several links feed one consumer](#star-joins-linkstar) apply to the planned layouts.

#### mlodaAPI

```py
from mloda.user import mloda

set_of_links = {link}

mloda.run_all(
    features=["Consumer_of_FeatureGroupA_and_FeatureGroupB"],
    links=set_of_links
    )
```

mloda will then use the merge implementation in the compute framework and use the given links to join datasets, if needed. A join happens only for a feature group whose `input_features()` read both linked groups. Requested features of two linked groups come back as separate frames unless a feature reads both; planning logs a warning then. A reader that stacks (`APPEND`, `UNION`) and also joins on keys runs the stack first.

A feature between a join side and the feature consuming the join runs on that side's compute framework. The one exception is a direct input of the consumer that is pinned to another framework: the join then reads that side through the input's hop. Still rejected at plan time are an off-framework feature below another input of the consumer, one side reaching the consumer through two different frameworks, inputs off the sides' framework when the two sides differ in framework, and any such input for APPEND or UNION links. A requested feature that a feature below a join consumer reads on a frame hopped after a join changing its frame is rejected too, since it would return the joined rows (this holds also for joins that keep the feature's side, as duplicate or extra rows on the other side would still change its rows); allow it on the join's framework or request it separately. If one consumer is requested with options that reach different variants of the join sides, each variant gets its own join, also when the variants differ on one side only, and each consumer waits only on its own join. Consumers of one RIGHT link never split across its two sides; when one consumer cannot run on the right side's framework, siblings on the same side frameworks join on the left with it.

If one feature group produces a Link side and also reads that Link's merged frame, batching can make the side wait on its own join. `mloda.prepare` then names the group and recommends splitting the side feature and the join reader into separate feature groups. For example, keep `g1` in the group named by the Link and put a feature reading `g1` and the other side's columns in a separate reader group. The diagnostic requires an actual dependency cycle, including any intervening framework hops; a class used only as a side with a separate reader remains valid. It is also raised when the group runs in several calls under one set of options, one on the side and another reading the merged frame.

When features of one group need different joins, mloda calls the group once per set of joined sources, and each call returns its own frame. Only features that read the same sources through the same links share a call. `mloda.prepare` raises a `ValueError` for a feature that reads two results computed on different joins, naming the joins of each input. Declare the same inputs on both, so they share one call.

#### Which link a reader gets

A reader is a feature group that reads both sides of a link. For each pair of groups it reads, it gets:

1.  its own link: `Feature(..., link=...)` on one of its inputs,
2.  else the link of a reader it builds on,
3.  else a link of the run: `links=`, or the `link=` of another reader.

`index=` on an input is inherited the same way: the reader's own, else that of a reader it builds on.

So two readers can join the same two groups on different columns, and a reader of one table is not affected by a reader that appends or unions that table with another.

When several links between two different feature groups fit, planning stops with a `ValueError`. Declare the intended link on one input of the reader, or set `index=` on its inputs.

Limits, where planning stops with an error:

-   One pair of groups has links of different join types, two `RIGHT` links, or links declared in opposite directions (`APPEND` and `UNION` may run in opposite directions).
-   A reader writes its own link on top of a reader with another link for the same pair. The `ValueError` names both inputs.

#### Columns both sides return

> **Warning**: After a join, do not read a column that both sides return, unless it is a join key with the same name on both sides. Depending on the backend, the read fails or returns the wrong side's values without an error. Rename the column in one of the two feature groups ([example](access-feature-data.md#reading-the-same-column-from-two-files)).

What an inner, left, right or outer join does today (not a contract, do not rely on it):

-   `pandas` keeps both, renamed with `_x`/`_y`, so the read raises `MissingInputFeatureError`.
-   `pyarrow` and `spark` keep both under one name, so a read by name fails. In `pyarrow`, later joins carry both along, but a join on that name raises a `ValueError` naming the column and the side. `pyarrow` and `spark` drop a differently named right key whose name is also a left non-key column, and keep the left column.
-   `polars` (eager and lazy) keeps the left column. In `polars`, `pyarrow` and `spark`, a name that is a key on both sides in different pairs, such as `(a, b) = (b, a)`, comes back once: a right join takes the right value, and an outer join fills right-only rows from the right (in `spark` only for equal, numeric or untyped key types).
-   `duckdb` and `sqlite` keep the left column, but the right one in a right join. In an outer join, rows without a left match take the right value; `duckdb` also fills other nulls in the left column from the right one.
-   `python_dict` keeps the right column. In a left join, rows without a match keep the left value, so one column mixes both sides.

The shipped `MergeEngineSuite` does not check these values unless the host sets `pins_shared_keys = True`.

As-of joins differ, see the overlapping columns caveat under [JoinType](#jointype). `APPEND` and `UNION` links stack rows, so shared columns are expected there.

#### Merging Data in the Compute Framework

The compute framework uses the base class BaseMergeEngine as configuration.
In this example, we show the PandasMergeEngine.

On DuckDB and SQLite (and the Spark as-of merge under the default `spark.sql.caseSensitive=false`), a merge whose output column names differ only in case raises `ValueError`; see [Column name case sensitivity](compute-framework-integration.md#column-name-case-sensitivity).

```py
class PandasDataFrame(ComputeFramework):
    @classmethod
    def merge_engine(cls) -> type[BaseMergeEngine]:
        return PandasMergeEngine
```

The merge can implement:

-   **_merge_inner**
-   **_merge_left**
-   **_merge_right**
-   **_merge_full_outer**
-   **_merge_append**
-   **_merge_union**
-   **_merge_asof**

Third-party engines rename their `merge_inner`, `merge_left`, `merge_right`, `merge_full_outer`, `merge_append` and `merge_union` overrides to the underscore hooks, and `merge()` raises `TypeError` on a join whose public method is still overridden. A direct `merge_inner`, `merge_left`, `merge_right` or `merge_full_outer` call runs the index-length check and, with a `column_classifier`, the timezone guard and the key alignment below.

An engine whose native join needs identical key types also overrides `_align_time_keys(left_data, right_data, pairs)`, which casts each aware or naive timestamp key pair (for as-of joins, the time pair and the by-key pairs) to the left column's zone and the finer unit and returns both frames. Without it, such keys reach the native join unchanged.

`BaseMergeEngine.merge` dispatches on `link.jointype`; `_merge_asof` receives `link.asof_config` as a fifth argument, after the checks. `merge()` routes each join to its public method (`merge_inner`, ..., `merge_asof`), which runs the checks before the engine's hook.

A simplified MergeEngine implementation looks like this:
```py
class PandasMergeEngine(BaseMergeEngine):
    def _merge_inner(self, left_data: Any, right_data: Any, left_index: Index, right_index: Index) -> Any:
        return self.join_logic("inner", left_data, right_data, left_index, right_index)

    def _merge_left(...)
        ...

    def _merge_right(...)
        ...

    def _merge_full_outer(...)
        ...

    def join_logic(
        self, join_type: str, left_data: Any, right_data: Any, left_index: Index, right_index: Index
    ) -> Any:
        left_idx: str | list[str]
        right_idx: str | list[str]
        if left_index.is_multi_index() or right_index.is_multi_index():
            left_idx = list(left_index.index)
            right_idx = list(right_index.index)
        else:
            left_idx = left_index.index[0]
            right_idx = right_index.index[0]

        left_data = self.pd_merge()(left_data, right_data, left_on=left_idx, right_on=right_idx, how=join_type)
        return left_data
```

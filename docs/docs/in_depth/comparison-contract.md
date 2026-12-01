# Comparison Contract

Operations that assume ordered or temporal semantics (as-of joins, equi-joins, range, min, max, equal and
categorical-inclusion filters, time-window and forecasting reference columns) validate the columns
they touch at the backend boundary through a shared **comparison contract**. This turns a class of
silent-wrongness bugs (for example joining or comparing a timezone-aware column against a
timezone-naive one) into a clear error instead of a cryptic backend failure or a quietly incorrect
result.

The contract decides whether columns may be compared. What a zone means for a computation on a
timezone-aware column (which clock applies, daylight saving lengths, the zone of the result) is the
[time zone computation rule](timezone-computation.md).

These raise `TimeValueError`, a `ValueError` subclass exported from `mloda.provider`:

- zone naming and the builders' zone checks
- the comparison contract (a column that must be temporal, mixed timezone awareness)
- SQLite date/timestamp bounds and SQLite duration cells
- Spark aware datetimes in nested columns
- DuckDB zones it cannot keep, and `with_time_zone` on a column without a zone
- the time rule's `gap`, `repeated` and `month_end` set to `raise`
- the python_dict as-of mix of naive and aware values

## The pieces

- `ComparisonContract` declares the semantics an operation requires: a set of
  `SemanticDimension` values (`ORDERED`, `TEMPORAL`).
- `ColumnSemantics` is the framework-neutral view of one column: `is_ordered`, `is_temporal`,
  `is_tz_aware`, `tz`, `kind` (`numeric`, `date`, `timestamp`, `duration` or `time` (time of day); `None` when unknown, and the as-of checks skip an unknown kind), `is_integer` (integer type, never bool or interval; two integer as-of columns floor a number tolerance). `tz` is the canonical zone name (`UTC`, `+HH:MM` or an IANA key, so `Etc/UTC` is `UTC` and
  `Etc/GMT-2` is `+02:00`); giving it makes the column aware, and `is_tz_aware=True` with `tz=None` means aware in an unknown zone. Each merge and filter engine
  (`BaseMergeEngine` / `BaseFilterEngine` subclass) derives it through the
  `_column_semantics(data, column)` hook from its framework's native schema; sqlite and python_dict
  also read the values.
- `is_ordered`: the column's type (for python_dict, the Python type of every non-null value) is a
  quantity type such as a number, a date, a datetime or a duration; bool does not count. Text is
  never ordered, also when every value parses as ISO-8601; such a column can still be `is_temporal`.
  It does not promise that the engine's as-of join accepts every ordered column. Known gap: sqlite
  stores date and timestamp columns as text; filters, masks, joins, as-of joins and unions compare them
  by instant, as does ordering (`order`, window `order_by` and `partition_by`). A RANGE frame with a
  numeric offset counts days on a date key and is rejected on a timestamp key. Columns without a date
  or timestamp type hint (such as raw SQL projection outputs) still order as text, as do aggregates
  written as raw SQL (such as `MIN` or `MAX` in a `window` function, or GROUP BY in plugin SQL).
- `ComparisonContract.validate(semantics, column)` checks a single column against the required
  dimensions. `require_compatible(left, right, ...)` checks two columns are comparable, using a
  **strict timezone model**: mixing timezone-aware and timezone-naive temporal columns is an error.

## Where it is applied

| Operation | Check |
|-----------|-------|
| As-of joins | time columns must be ordered (opt-in `coerce_time_columns` otherwise); the two time columns must be timezone-compatible |
| Equi-joins (inner/left/right/outer) | when **both** join keys are temporal, they must be timezone-compatible; string / numeric / id keys are never affected |
| Range / min / max / equal / categorical-inclusion filters | when a bound (or any categorical value) is a native `datetime`, its timezone-awareness must match the filtered column |
| Time-window / forecasting | the reference time column must be temporal and ordered |

The timezone check only fires when both sides are genuinely temporal, so ordinary non-temporal
joins and filters are never rejected.

## Per-engine capability

What each backend can determine from its native schema or, where noted, from its values.
`column_semantics` is an opt-in merge- and filter-engine hook: an engine enables the timezone guard
by setting `provides_column_semantics = True` and implementing the hook. Engines that leave the flag
`False` (for example a time-agnostic custom ComputeFramework) skip the guard entirely and are never
forced to implement it. An engine that opts in but forgets to implement the hook raises a clear
error rather than silently skipping validation. As-of joins read `_column_semantics`
regardless of the flag; an as-of engine without it skips the as-of checks. All built-in
backends below opt in.

| Backend | ordered / temporal | timezone-awareness | zone (`tz`) |
|---------|:---:|:---:|:---:|
| pandas | yes (an object column holding only dates: from its values; a zero-row object column: ordered, not temporal) | yes | native |
| polars | yes | yes | native |
| pyarrow | yes | yes | native |
| duckdb | yes | yes (`TIMESTAMP WITH TIME ZONE`) | recorded zone, else unknown |
| sqlite | yes | native timestamp columns, and ISO-8601 text from a value sample | native (Arrow type), unknown for ISO-8601 text |
| spark | yes | only with a recorded zone | recorded zone from the transfer, else not reported |
| python_dict | ordered from all values, temporal from the first non-null value (ISO-8601 text: value sample) | from the first non-null value (ISO-8601 text: value sample) | tzinfo of the first non-null value |

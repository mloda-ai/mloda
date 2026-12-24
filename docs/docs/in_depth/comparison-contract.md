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
- SQLite date/timestamp bounds, SQLite duration cells, and SQLite text against a date or datetime bound or key
- Spark aware datetimes in nested columns
- DuckDB zones it cannot keep, and `with_time_zone` on a column without a zone
- the time rule's `gap`, `repeated` and `month_end` set to `raise`
- the python_dict as-of mix of naive and aware values

## The pieces

- `ComparisonContract` declares the semantics an operation requires: a set of
  `SemanticDimension` values (`ORDERED`, `TEMPORAL`).
- `ColumnSemantics(kind, unit=None, zone=None, is_integer=False)` is the framework-neutral view of one
  column, exported with `ColumnKind` from `mloda.provider`. `kind` is one of nine `ColumnKind` values:

  | Kind | Meaning | `unit` | `zone` |
  |------|---------|:---:|:---:|
  | `instant` | a point on the UTC timeline | yes | yes (`None` is an unknown zone) |
  | `wall time` | a naive timestamp | yes | no |
  | `date` | a calendar date | no | no |
  | `time of day` | a clock time without a date | yes | no |
  | `duration` | an elapsed time | yes | no |
  | `number` | integer, float or decimal (`is_integer` for integers; never bool) | no | no |
  | `text` | strings, also when every value parses as ISO-8601 | no | no |
  | `boolean` | bool | no | no |
  | `other` | anything else (binary, list, struct, Arrow interval, a mix of types) | no | no |

  `unit` is a `TimeUnit` (`s`, `ms`, `us` or `ns`; a plain string is converted). The time kinds
  match `TimeKind`, mapped by `ColumnKind.from_time_kind`. `zone` is the canonical zone name (`UTC`,
  `+HH:MM` or an IANA key, so `Etc/UTC` is `UTC` and `Etc/GMT-2` is `+02:00`). A field that does not
  fit its kind raises `ValueError`. Properties derived from the kind:
  `is_tz_aware` (instant), `is_temporal` (instant, wall time, date, time of day, duration),
  `is_point_in_time` (instant, wall time, date), `is_asof_key` (point in time, duration, number) and
  `is_ordered` (as-of key or time of day). Two integer as-of columns floor a number tolerance.
- A **classifier** is a function `(data, column) -> ColumnSemantics | None` (`ColumnClassifier`). It
  returns `None` for a column with nothing to classify: a null-typed column (Arrow `null`, Polars
  `Null`, DuckDB `NULL`, Spark `NullType`) or, for value-typed data (python_dict, pandas object), a
  column without a non-null value. The as-of and filter checks skip an unknown column; the time-window and forecasting reference check rejects it. A framework sets
  `column_classifier` on itself and on its merge, filter and mask engines to one function, and the engines
  read it from there.
- Text is never ordered, also when every value parses as ISO-8601. It does not promise that the
  engine's as-of join accepts every ordered column. SQLite stores date and timestamp columns as
  text; its classifier reads the Arrow type hint, so a column without that hint is `text` even when its values are
  ISO-8601. A date or datetime bound or join key against such a column raises `TimeValueError`; two text keys
  join as text. Filters, masks, joins, as-of joins and unions compare date and timestamp columns by instant, as does
  ordering (`order`, window `order_by` and `partition_by`). A RANGE frame with a numeric offset counts
  days on a date key and is rejected on a timestamp key. Columns without a date or timestamp type hint
  (such as raw SQL projection outputs) still order as text, as do aggregates written as raw SQL
  (such as `MIN` or `MAX` in a `window` function, or GROUP BY in plugin SQL).
- `ComparisonContract.validate(semantics, column)` checks a single column against the required
  dimensions. `require_compatible(left, right, ...)` checks two columns are comparable, using a
  **strict timezone model**: mixing timezone-aware and timezone-naive temporal columns is an error, and
  so is comparing a date with a timestamp.

## Where it is applied

| Operation | Check |
|-----------|-------|
| As-of joins | time columns must be as-of keys (opt-in `coerce_time_columns` parses ISO `text` into a date, wall time or instant and keeps the text); the two time columns must be of one kind and timezone-compatible |
| Equi-joins (inner/left/right/outer) | when **both** join keys are temporal, they must be timezone-compatible and a date key never meets a timestamp key; string / numeric / id keys are never affected, except that a SQLite text key against a date or timestamp key raises |
| Range / min / max / equal / categorical-inclusion filters | when a bound (or any categorical value) is a native `datetime`, its timezone-awareness must match the filtered column; a `datetime` bound on a date column and a `date` bound on a timestamp column raise (with a `column_classifier`); a day-unit `numpy.datetime64` bound compares as a date on a date column and as a naive midnight on a naive timestamp column (an aware column still raises); a day-unit NaT bound counts as a missing value, except on a text column, where a NaT bound raises (with a `column_classifier`); an ISO-8601 text bound (`value`, `values`, `min`, `max`) on a date or timestamp column is parsed with `parse_iso` by its own shape and then checked like the matching native bound, so date text on a timestamp column, datetime text on a date column, an awareness mismatch or text outside the ISO profile raises `TimeValueError`; a `date` or `datetime` bound on a text column raises `TimeValueError` (parse the column first, for CSV files with the `date_format` option), while an ISO text bound on a text column stays a text comparison |
| Masks (`equal`, comparisons, `is_in`) | a native `datetime` bound's timezone-awareness must match the column, and a `date` bound needs a date column and a `datetime` bound a timestamp column, as for filters; a `numpy.datetime64` bound counts as naive, except a day-unit one, which compares as a date on a date column and as a naive midnight on a naive timestamp column (an aware column still raises); on SQLite a date or datetime bound on a text column raises |
| Time-window / forecasting | the reference time column must be a point in time (instant, wall time or date); forecasting accepts a date only for steps of a day or longer |

The timezone check only fires when both sides are genuinely temporal, so ordinary non-temporal
joins and filters are never rejected.

## Per-engine capability

What each backend can determine from its native schema or, where noted, from its values.
The timezone guard is enabled by a `column_classifier` on the engine. An engine without one (for
example a time-agnostic custom ComputeFramework) skips the equi-join guard. A mask engine without one skips the bound check. Without a classifier an
as-of join raises `TimeValueError`, and so does a filter with a native `datetime` bound. All built-in
backends below have one.

| Backend | kinds | timezone-awareness | zone |
|---------|:---:|:---:|:---:|
| pandas | by dtype; object columns by their values (`date`, `time of day`, ...; a zero-row object column is unknown) | yes | native |
| polars | yes | yes | native |
| pyarrow | yes | yes | native |
| duckdb | yes | yes (`TIMESTAMP WITH TIME ZONE`) | recorded zone, else unknown |
| sqlite | from the Arrow type hint | native timestamp columns only | native (Arrow type) |
| spark | `TimestampType` is `instant`, `TimestampNTZType` is `wall time` | `TimestampType` is aware | recorded zone from the transfer, else unknown |
| python_dict | from all values (a mix of types, or of naive and aware datetimes, is `other`; aware means `utcoffset()` is not None; `pd.NaT` is skipped; ISO-8601 text is `text`) | from the values | tzinfo of the first non-null value |

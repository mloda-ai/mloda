# Time Zone Computation Rule

The [comparison contract](comparison-contract.md) says when timezone-aware and timezone-naive columns
may mix. This page says what a zone means once a computation runs on a timezone-aware column: which
clock applies, how a length is measured across a daylight saving change, and what a compute framework
does with the zone. Feature groups, operation references and compute frameworks follow it.

## The rule

A timezone-aware value is an instant plus a zone. The zone never changes which instant it is, only the
calendar it is read on.

1. **Instant operations ignore the zone and the unit.** Comparing, sorting, joining, as-of matching and
   subtracting two timestamps work on instants, so two aware columns in different zones or units compare
   correctly; joins, as-of joins and filters do so on every compute framework. A join whose engine needs identical key types first casts both
   keys to the zone of the left key and the finer of the two units; a value the finer unit cannot hold
   raises instead of wrapping.
2. **Calendar operations use the column's own zone.** Field extraction (year, month, day, hour,
   weekday), bucket boundaries and calendar arithmetic read the wall clock of the column's zone, never
   UTC and never a session or system zone.
3. **The unit decides the clock.** `second`, `minute` and `hour` are elapsed time. `day`, `week`,
   `month` and `year` are calendar units on the wall clock.
4. **A length or a midpoint is elapsed time between calendar boundaries.** The calendar finds the
   boundaries, the clock measures the distance. A day is 23 to 25 hours and a month 28 to 31 days, and
   rounding compares against half of that real length.
5. **A wall time that does not exist or exists twice is resolved, never an error.** A time inside a
   gap moves forward by the length of the gap. A repeated time keeps the offset of the value it was
   computed from when that offset is one of the two, and is the earlier instant otherwise.
6. **A timestamp result keeps the zone and the unit of its input.** Join keys are the exception: an engine
   that aligns them (rule 1) returns them in the left key's zone and the finer unit.

| Unit | Clock | Adding one |
|------|-------|------------|
| `second`, `minute`, `hour` | elapsed time | exactly that long later |
| `day`, `week` | wall clock of the column's zone | the same wall time on the later date |
| `month`, `year` | wall clock of the column's zone | the same day and wall time in the later month or year, clamped to the month end |

For `day` and `week`, both clocks agree on naive, UTC and fixed-offset columns, so those only differ in a
zone with daylight saving time. `month` and `year` are calendar units on every column (a month is not 30 days).
`24_hour` stays available where `1_day` is not what is meant, and `calendar_units="fixed_length"` gives the
fixed lengths (day 24 hours, week 7 days, month 30 days, year 365 days).

## Worked example: a 23 hour day

America/New_York skips from 02:00 to 03:00 on Sunday 2023-03-12, so that day has 23 hours.

| Computation | Result | Why |
|-------------|--------|-----|
| Saturday 12:00 plus 1 `day` | Sunday 12:00 | calendar unit: the same wall time, 23 hours later |
| Saturday 12:00 plus 24 `hour` | Sunday 13:00 | exact unit: 24 elapsed hours |
| Midpoint of Sunday when rounding to the day | 12:30 | half of 23 hours after local midnight, so 12:00 rounds down |
| A `1_day` window ending Sunday 12:00 | starts after Saturday 12:00 | 23 elapsed hours wide |
| A `24_hour` window ending Sunday 12:00 | starts after Saturday 11:00 | 24 elapsed hours wide |

`DEFAULT_TIME_RULE.shift` is core's reference implementation of rules 3 and 5:

```python
from datetime import datetime
from zoneinfo import ZoneInfo

from mloda.provider import DEFAULT_TIME_RULE

saturday_noon = datetime(2023, 3, 11, 12, tzinfo=ZoneInfo("America/New_York"))

assert DEFAULT_TIME_RULE.shift(saturday_noon, 1, "day").isoformat() == "2023-03-12T12:00:00-04:00"
assert DEFAULT_TIME_RULE.shift(saturday_noon, 24, "hour").isoformat() == "2023-03-12T13:00:00-04:00"
```

Python's own `aware + timedelta(hours=24)` adds on the wall clock, so it gives Sunday 12:00 here. Measure
an elapsed length through UTC.

## Gaps and repeated times

| Wall time in America/New_York | Reached from | Resolved to |
|-------------------------------|--------------|-------------|
| 2023-03-12 02:30 (does not exist) | any value | 03:30 at UTC-4, forward by the one hour gap |
| 2023-11-05 01:30 (exists twice) | 2023-11-04 01:30 at UTC-4 | 01:30 at UTC-4, the earlier instant |
| 2023-11-05 01:30 (exists twice) | 2023-11-06 01:30 at UTC-5 | 01:30 at UTC-5, the offset of the source value |

## Choosing another rule for a feature

A feature can pick another rule through the `time_rule` group option, a mapping of these knobs:

| Knob | Values (default first) | Meaning |
|------|------------------------|---------|
| `calendar_units` | `wall_clock`, `fixed_length` | `fixed_length` makes day 24 hours, week 7 days, month 30 days and year 365 days; the other knobs then never apply |
| `gap` | `forward`, `raise` | a wall time that does not exist moves forward by the gap, or raises `TimeValueError` |
| `repeated` | `source`, `earlier`, `later`, `raise` | a wall time that exists twice keeps the source offset, takes the earlier or the later instant, or raises `TimeValueError` |
| `month_end` | `clamp`, `raise` | a day missing from the target month takes the month's last day, or raises `TimeValueError` |

```python
from datetime import datetime

from mloda.provider import TimeRule
from mloda.user import Feature, Options

rule = {"calendar_units": "fixed_length"}
feature = Feature("value__sum_1_day_window", Options(group={"time_rule": rule}))

assert TimeRule(**rule).shift(datetime(2023, 3, 11, 12), 1, "day") == datetime(2023, 3, 12, 12)
```

The option must be a group option (a `time_rule` in the context is refused at plan time). It applies to the feature
that carries it and is not forwarded to its input features. Spelling out a default makes a different
feature identity than leaving it out.

## Testing against the rule

`mloda.testing.time_rule` holds the pinned cases. `assert_time_rule` runs a backend's own shift through
them, and a `TimeWindowRuleSuite` host runs every window case and window function on a framework.

```py
from mloda.testing.framework_adapter import PandasAdapter
from mloda.testing.compute_framework.time_window_suite import TimeWindowRuleSuite
from mloda.testing.time_rule import assert_time_rule


def test_my_shift() -> None:
    assert_time_rule(shift=my_backend_shift)


class TestMyTimeWindowRule(TimeWindowRuleSuite):
    adapter_class = PandasAdapter
    implementation = MyTimeWindow
```

Raise cases (`expected=None` in a shift case, `members=None` in a window case) expect a `TimeValueError`.
`TimeWindowRuleSuite` also runs `EDGE_WINDOW_CASES` (years 0001 and 9999, date columns).

`TimeRule.shift_count` and `fixed_count` take the `TimeUnit` resolution of the integer counts.

## Time-value primitives

`mloda.provider` exports the standard-library time primitives that the rule and the frameworks share, so a
plugin does not re-implement parsing, epoch math or zone lookup.

| Primitive | What it does |
| --- | --- |
| `time_kind(value)` | The `TimeKind` (instant, wall time, date, time of day, duration) of a scalar, or `None` |
| `normalize_time_value(value, where)` | The plain normal form: UTC `datetime`, naive `datetime`, `date`, `time` or `timedelta`; raises on sub-microsecond digits, NaT or out-of-range values |
| `instant_micros`, `wall_micros`, `epoch_days`, `duration_micros` | Exact integer coordinates since the epoch; the `*_from_*` functions invert them |
| `parse_iso`, `parse_iso_or_none`, `format_iso` | Read and write the strict ISO profile below |
| `ISO_TIME_PATTERN` | The shape of the profile as an anchored regular expression for engine dialects, meant for a full match; field ranges and digits 7 to 9 are checked by `parse_iso` |
| `zone_name`, `zone_info` | A zone to its canonical name (`UTC`, `+HH:MM` or an IANA key) and back |
| `localize(wall, zone, rule)` | A wall time in a zone to an instant under the gap and repeated knobs |
| `elapsed(later, earlier)` | The true elapsed time, correct across a repeated hour |
| `check_time_column(values, column, field)` | Raises naming the column on a date/datetime, naive/aware or two-zone mix; returns the `TimeUnit` the cells need, or `None` when there is nothing to check or the column is nested (it is checked, and needs no unit) |

An IANA key needs a time zone database, either the system one or the `tzdata` package, which mloda installs on Windows. `UTC` and `+HH:MM` offsets need neither. If no database is found, the error names `pip install tzdata`.

`check_time_column` also checks nested list, tuple and struct cells, per field (a struct field is named by its path joined with `.`). A column or field whose first non-gap value is not temporal is not checked.

The strict ISO profile is `YYYY-MM-DD[(T| )HH:MM[:SS[.f]][Z|(+|-)HH:MM]]`, with one to nine fraction digits (the
digits below the microsecond must be zero) and ASCII digits only. Basic form, week and ordinal dates, lowercase `t` or
`z`, comma fractions, hour-only times, offsets without a colon, `24:00` and second `60` raise `TimeValueError`.

## Compute frameworks

A transfer into or out of a compute framework keeps the instant and the zone. A framework does one of:

- hold the zone in its native column type;
- store instants only, carry the zone beside the column, give its Implementations the wall clock of
  that zone and re-attach the zone on the way out;
- reject the column with a `TimeValueError` that names the column.

Handing the same instants back under another zone is not one of them. Every calendar operation then
gives a valid but different answer that nothing downstream can detect, so a
[divergence record](divergence-records.md) does not cover it.

mloda supports `PYARROW_IGNORE_TIMEZONE` (importing pandera or `pyspark.pandas` sets it). Its Arrow
conversions keep instants and zones whether the variable is set or not. Build with `arrow_array` and
`arrow_table` and read to pandas with `arrow_to_pandas`, all from `mloda.user.pyarrow`; nested zoned
columns stay Arrow-backed in pandas.

DuckDB and Spark store instants only. DuckDB records the zone beside the column, Spark in the field
metadata (`mloda.time_zone`), and both re-attach it on the way out. Spark limits: a column Spark
computes, or a key it coalesces in an outer join, loses the recorded zone and reads back in UTC; its
Implementations compute on the session zone; a zone-carrying column against a `TimestampType` column
without a recorded zone is an instant in an unknown zone (aware), so a naive bound or a `TimestampNTZType` column
against it is reported as aware against naive. mloda builds `TimestampNTZType` for naive data, so this only
concerns Spark-native frames.

SQLite stores date and timestamp columns as ISO text with their Arrow type hint and compares them by instant. A column without that hint (a table column declared `DATETIME` or `DATE`, or one a raw SQL projection computes) is text, and a date or datetime bound or join key against it raises `TimeValueError`. A union of timestamp columns of different units keeps the finer unit (and the left zone), and a `date32`/`date64` union gives `date32`.

mloda's Arrow-based builders, Polars and Spark raise a `TimeValueError` (a `ValueError`) naming the column and zones
when a column mixes zones or has a zone that is neither a ZoneInfo zone nor a whole-minute fixed offset. They also
raise, naming the column, when a column mixes naive and aware datetimes (in a datetime column, `None`, `pd.NaT`,
NumPy `NaT` and `pd.NA` count as missing, not naive). In the Arrow-based builders, Polars and DuckDB, list columns
follow the same rules, and gaps count as missing at any list depth and in struct fields. In the Arrow-based builders,
Polars and DuckDB, struct fields follow the same rules too, with the zone decided per field. DuckDB raises a
`TimeValueError`, naming the column, for aware datetimes under any Arrow type other than a list, large list, struct or
map (a fixed-size list, dictionary, list view or union, for example), or in a struct field with an empty or repeated
name. `DuckdbRelation.df()` returns struct and map fields holding aware datetimes as DuckDB converts them, in the
session zone, and DuckDB needs pytz for that conversion. Spark raises a `TimeValueError`, naming the column, for aware
datetimes in list or struct columns, on the dict and the Arrow entry.

Polars keeps a whole-hour fixed offset as an `Etc/GMT-N` zone but reports it as `+05:00`, and raises for
a sub-hour one such as `+05:30`, naming the column, the field (for struct fields) and the zone.

`Etc/GMT-N` and `Etc/UTC` inputs build as `+HH:MM` and `UTC`.

Every framework's dict entry and appended columns raise a `TimeValueError` naming the column for a naive/aware, a
two-zone or a date/datetime mix, whatever the container (list, tuple, NumPy array, pandas Series; typed containers are
trusted). The Arrow-based builders, Polars and SQLite also raise a `TimeValueError` naming the column (and field) for a
time and non-time cell mix, flat or nested, in any order; an explicit Arrow type skips this check. Sub-microsecond
digits are kept where the frame holds nanoseconds (pandas, python_dict, pyarrow, polars, duckdb, iceberg's Arrow frame),
also in nested leaves, and raise on SQLite and Spark. DuckDB 1.x keeps them for naive columns only and raises for aware
ones. Day, week, month and year `np.datetime64` cells, also nested ones, become naive datetimes (the first of the month
or year for M and Y), and raise if the conversion would drop digits; typed `datetime64[D]` containers keep their dtype.
Explicit Arrow types are checked per leaf, also inside lists, structs and maps, and errors name the column and field. A
column or leaf built at nanoseconds from the values raises outside years 1677 to 2262; an explicit `timestamp[ns]` type
is left to Arrow. An explicit date type rejects any datetime cell, and a second, millisecond or microsecond Arrow type
raises if it would drop digits. An Arrow filter value with digits finer than the column's unit is compared exactly, so
it matches no row instead of being truncated; a datetime filter value against a date column matches no row.

`DataTypeValidatorSuite` checks this with a DST zone and a sub-hour offset. `AppendColumnsSuite` has one outcome per
case: an appended DST-zone column keeps instants and zone, mixed columns raise naming the column, sub-microsecond digits
are held or raise. The class variables `holds_nanoseconds`, `holds_aware_nanoseconds` and `holds_sub_hour_offsets` (all default True) declare
the host's backend.

Every declared suite case asserts an outcome. Undeclared, the value is kept exactly. Declared in the host's
`unsupported_cases`, the case asserts either the error (`unsupported_error_types`, default `TimeValueError`; dtype cases
also name the column unless `unsupported_error_names_column` is False) or, when the backend stores the value
differently, the value the host lists in `stored_as` (case id to stored semantics or data type; None when no type
resolves). Hosts that raise another error type on a declared case override `unsupported_error_types`.
A declared temporal case with cause `BACKEND`, or a `holds_*` flag set to False, also needs a matching gap record: the
inherited check `test_declared_temporal_limits_are_gap_records` fails until the framework's `temporal_limits()` returns
a [limit](divergence-records.md#temporal-limits) that case probes.

## Core feature groups

| Group | Application |
|-------|-------------|
| `TimeWindowFeatureGroup` | A row at time `t` aggregates the rows in `(t - span, t]`. Membership is decided on instants (rule 1); `t - span` follows rule 3, so a `1_day` window starts at the same wall time one day earlier and a `1_month` window on the same day of the previous month. The reference column may be an instant, wall time or date in years 0001 to 9999. |
| `ForecastingFeatureGroup` | Horizon steps follow rule 3, and the time features of each step are read on the wall clock of the reference column's zone (rule 2). The reference column may be an instant, wall time or date in years 0001 to 9999; a date column needs a day-or-longer unit. Consecutive rows must be one unit apart in elapsed time (within 25%), so naive local hourly rows across a DST change are rejected; use a zone-aware column. |

Both groups take the `time_rule` option (see [Choosing another rule for a feature](#choosing-another-rule-for-a-feature)).
A reference column in a named zone refuses (`TimeValueError`) rows within two days of 0001-01-01 or 9999-12-31;
naive and fixed-offset columns cover the whole range.

An Implementation that cannot follow the rule declares a [divergence record](divergence-records.md).

"""Value-inspection helpers for dynamically typed backends (epic #518, follow-up).

Dynamically typed backends (e.g. sqlite storing datetimes as ISO TEXT) expose
temporal columns as plain strings under schema-only introspection. These helpers
sample the actual values and classify all-ISO-8601 date/datetime string columns
as temporal with the correct timezone awareness.
"""

from collections.abc import Iterable
from datetime import date, datetime
from typing import Any

from mloda.core.abstract_plugins.components.contract.comparison_contract import ColumnSemantics
from mloda.core.abstract_plugins.components.contract.time_value import parse_iso_or_none


def is_iso8601_string(value: Any) -> bool:
    """True iff ``value`` is a str parseable as an ISO-8601 date/datetime via ``parse_iso_or_none``.

    Uses the strict ISO profile of ``time_value`` (extended form only), so a single non-str or non-ISO
    probe value can fast-reject a column.
    """
    return isinstance(value, str) and parse_iso_or_none(value) is not None


def iso8601_string_semantics(values: Iterable[Any], sample_size: int = 100) -> ColumnSemantics | None:
    """Classify a column of ISO-8601 date/datetime strings from a bounded value sample.

    Returns temporal :class:`ColumnSemantics` when every sampled non-None value is a
    parseable ISO-8601 date/datetime string, otherwise ``None``. The result is temporal, never ordered.
    """
    parsed: list[date | datetime] = []
    for value in values:
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        result = parse_iso_or_none(value)
        if result is None:
            return None
        parsed.append(result)
        if len(parsed) >= sample_size:
            break

    if not parsed:
        return None

    # A date-only value or a naive datetime both count as tz-naive. A sample mixing aware and
    # naive values is not confidently classifiable, so do not assert a timezone state.
    any_aware = any(isinstance(p, datetime) and p.tzinfo is not None for p in parsed)
    any_naive = any(not isinstance(p, datetime) or p.tzinfo is None for p in parsed)
    if any_aware and any_naive:
        return None

    is_tz_aware = all(isinstance(p, datetime) and p.tzinfo is not None for p in parsed)
    return ColumnSemantics(
        is_ordered=False,
        is_temporal=True,
        is_tz_aware=is_tz_aware,
    )

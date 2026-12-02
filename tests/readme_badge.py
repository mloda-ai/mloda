"""Reads the README tests badge floor and checks it against the collected test count."""

import re
from urllib.parse import unquote

_BADGE = re.compile(r"<img alt=\"Tests: ([^\"]*)\" src=\"https://img\.shields\.io/badge/tests-([^-\"'\s]+)-[a-z]+\"")
_MESSAGE = re.compile(r"\d{1,3}(,\d{3})*\+")


def readme_badge_floor(readme: str) -> int:
    """Return the integer floor from the shields.io tests badge."""
    match = _BADGE.search(readme)
    assert match is not None, "README.md has no img.shields.io/badge/tests-<count>-<color> badge"
    message = unquote(match.group(2))
    assert match.group(1) == message, (
        f"README tests badge alt text {match.group(1)!r} must equal the URL message {message!r}"
    )
    assert _MESSAGE.fullmatch(message), f"README tests badge message {message!r} must look like '27,000+'"
    return int(message[:-1].replace(",", ""))


def suggested_badge_floor(count: int) -> int:
    """Return 95% of count rounded down to two significant digits."""
    target = count * 95 // 100
    step: int = 10 ** max(len(str(target)) - 2, 0)
    return target // step * step


def badge_floor_problem(floor: int, count: int) -> str | None:
    """Return a message when floor is outside [0.8 * count, count], else None."""
    if floor <= count and count * 4 <= floor * 5:
        return None
    suggested = suggested_badge_floor(count)
    encoded = f"{suggested:,}".replace(",", "%2C") + "%2B"
    return (
        f"README tests badge floor {floor:,} must be within 20% below the collected count {count:,}. "
        f"Update both the alt text and the URL of the README.md tests badge to {suggested:,}+ (tests-{encoded}). "
        "This check needs the full tox run (CHECK_SKIP_COUNT=1) to count every test."
    )

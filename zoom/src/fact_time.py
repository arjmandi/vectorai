"""Duration comparisons use two fields for each selected person."""

import re
from dataclasses import replace
from datetime import date as calendar

from .fact_answer import date

DATES = ("date of birth", "date of death")
DURATION = re.compile(
    r"\b(?:live(?:d|s)? (?:for )?(?:a )?(?:longer|shorter)|life ?span|longer life|shorter life|older (?:at|when)|age (?:at|when))\b"
)


def duration(frame):
    return bool(DURATION.search(frame.form))


def expand(frame, parts):
    if not duration(frame):
        return parts
    return tuple(replace(a, role=r) for a in parts for r in DATES)


def clock(text):
    """For a missing month or day, use the middle of its possible range."""
    y, m, d = date(text)
    if not y:
        return None
    if y < 0:
        return round(y * 365.2425 + ((m or 7) - 1) * 30.436875 + (d or 15))
    try:
        return calendar(y, m or 7, d or 15).toordinal()
    except ValueError:
        return None


def older(parts, quotes, reverse=False):
    if len(parts) != 4 or len(quotes) != 4 or not all(quotes):
        return ""
    points = [clock(q[3]) for q in quotes]
    if None in points:
        return ""
    x = points[1] - points[0]
    y = points[3] - points[2]
    if min(x, y) < 0:
        return ""
    return parts[0 if (x <= y if reverse else x >= y) else 2].name

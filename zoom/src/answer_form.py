"""Conservative English answer-form checks. A successful parse never certifies a fact."""

import re
from datetime import date

FORMS = ("auto", "text", "exact-date", "year", "integer")
MONTHS = {
    month: i + 1
    for i, month in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        )
    )
}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})
MONTHS["sept"] = 9
ENGLISH = r"([a-z]+)\.?"
DAY = r"(\d{1,2})(st|nd|rd|th)?"
YEAR = r"([0-9]{4})"


def full_date(s):
    """Only unambiguous ISO dates or English month names with day and year."""
    v = " ".join(s.casefold().split()).strip().strip(".")
    match = re.fullmatch(YEAR + r"-([0-9]{2})-([0-9]{2})", v)
    if match:
        year, month, day = map(int, match.groups())
    else:
        normal = re.sub(r"^on (?:the )?", "", v)
        first = re.fullmatch(DAY + r" (?:of )?" + ENGLISH + r",? " + YEAR, normal)
        last = re.fullmatch(ENGLISH + r" " + DAY + r",? " + YEAR, normal)
        if first:
            day, suffix, word, year = first.groups()
        elif last:
            word, day, suffix, year = last.groups()
        else:
            return False
        day = int(day)
        year = int(year)
        month = MONTHS.get(word, 0)
        ordinal = "th" if 11 <= day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        if suffix and suffix != ordinal:
            return False
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def requested(question, form="auto"):
    if form not in FORMS:
        raise ValueError("Unknown answer form")
    if form != "auto":
        return form
    q = " ".join(question.casefold().split())
    if re.search(r"\bexact (?:[a-z-]+ ){0,2}date\b", q):
        return "exact-date"
    return "text"


def matches(answer, kind):
    s = answer.strip()
    if kind == "text":
        return bool(s)
    if kind == "year":
        return bool(re.fullmatch(YEAR, s)) and int(s) > 0
    if kind == "integer":
        return bool(re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", s))
    if kind == "exact-date":
        return full_date(s)
    raise ValueError("Supply a concrete answer form")

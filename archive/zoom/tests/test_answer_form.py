import pytest

from src.answer_form import matches, requested


@pytest.mark.parametrize(
    "s",
    [
        "2024-02-29",
        "December 13, 2026",
        "13th December 2026",
        "On the 21st of Jan. 1907",
        "6 May 1978",
        "2nd July, 2012",
        "Sep. 3rd, 1900",
    ],
)
def test_dates(s):
    assert matches(s, "exact-date")


@pytest.mark.parametrize(
    "s",
    [
        "2023-02-29",
        "1900-02-29",
        "05/09/2018",
        "December",
        "Some time in 1989",
        "provisional",
        "1998",
        "after 2 March 1988",
        "11st January 1991",
        "0 December 1982",
        "February 31, 2020",
        "13th July 2010 or 14th July 2011",
        "",
    ],
)
def test_missing_or_dubious_dates(s):
    assert not matches(s, "exact-date")


def test_request():
    assert requested("What exact opening date did they set?") == "exact-date"
    assert requested("When will it open?") == "text"
    assert requested("What was its exact date?", "text") == "text"
    assert matches("1,234", "integer")
    assert not matches("1.234", "integer")
    assert matches("1972", "year")
    assert not matches("12", "year")
    with pytest.raises(ValueError):
        requested("?", "invalid")

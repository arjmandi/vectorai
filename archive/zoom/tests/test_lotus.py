import pytest

from src.lotus import parts, trial
from src.wisteria import direct, ordered


def enc(s):
    return list(s.encode())


def dec(ids):
    return bytes(ids).decode(errors="replace")


def test_intervention():
    ex = "They waited. Rain fell."
    x = direct([ex], enc, dec, 100)
    v = trial(ex, x)
    assert v["plain"] == v["exact"] == v["both"] == v["period_edit"] == 1
    assert v["paper"] == v["context"] == 0
    v = trial("RAIN, fell", x)
    assert v["paper"] and not v["exact"] and not v["period_edit"]
    with pytest.raises(ValueError):
        trial("", x)


def test_separated_evidence():
    x, y = list(parts(["They waited.", "Rain fell."], [0, 1], enc, dec, [6, 100]))
    assert not trial("waited Rain", x)["plain"]
    v = trial("waited Rain", y)
    assert v["plain"] and not v["plain_piece"] and not v["exact"]


@pytest.mark.parametrize("top", [(1, 0, 1, 2), (2, 1, 0), (2, 2), (1,)])
def test_fast_order(top):
    v = ["there.", "Ørigin\n", "👋"]
    widths = list(range(1, 37))
    ordered_views = [direct(ordered(v, top), enc, dec, k) for k in widths]
    assert list(parts(v, top, enc, dec, widths)) == ordered_views
    with pytest.raises(ValueError):
        list(parts([" bad"], [0], enc, dec))

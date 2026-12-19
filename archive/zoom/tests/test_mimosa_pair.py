import numpy as np

from src.mimosa_grade import CERTS, LABELS, selection
from src.mimosa_pair import describe, differences, panel
from src.mimosa_views import MASS, PLANS, POLICIES, PRIME


def test_reselect_on_original_books_and_independent_control():
    x = np.zeros((60, len(POLICIES), 3, len(LABELS)), dtype="i8")
    x[..., 0] = 10
    i = POLICIES.index(PRIME)
    x[:, i, :, 0] = 11
    x[:30, 0, :, 0], x[30:, 0, :, 0] = 0, 20
    x[:30, 1, :, 0], x[30:, 1, :, 0] = 20, 0
    d = selection(x[:16, ..., 0].sum(0))
    old = np.zeros((60, 2, 3))
    old[:, 0] = 30
    old[:, 1] = 8
    test = dict(
        totals=x,
        books=np.arange(60),
        probability=np.zeros(x.shape[:3]),
        losses=np.zeros((60, len(POLICIES), 2), int),
        account=np.zeros((60, len(PLANS), len(MASS))),
        certificates=np.zeros((60, len(PLANS), len(CERTS)), int),
    )
    counts, cert = describe(test)
    assert len(counts) == 480 and len(cert) == 96 and counts[i]["total"] == 1980
    diff = differences(test)
    check = [r for r in diff if r["plan"] + "__coupled" == PRIME]
    assert len(check) == 3 and all(x["ordered"] == 660 and x["independent"] == 600 for x in check)
    result = panel(test, ["earlier.unprotected", "earlier.normal"], old, d)
    assert len([r for r in result if r["primary"]]) == 10
    (r,) = [r for r in result if r["against"] == "combined" and r["level"] == "48"]
    assert r["methods"] == 421 and r["mine"] == 660 and r["rival"] == 600 and r["lo"] < 0
    (r,) = [r for r in result if r["against"] == "unrestricted" and r["level"] == "average"]
    assert r["mine"] == 1980 and r["rival"] == 5400
    (r,) = [r for r in result if r["against"] == "same_independent" and r["level"] == "48"]
    assert r["positive"] == 10000 and r["rival"] == 600

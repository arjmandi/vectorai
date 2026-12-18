import numpy as np

from src.azalea_compare import weights
from src.azalea_display import policy_names as azalea
from src.freesia_book import LEGACY, PRIMARY
from src.freesia_report import alternatives, resample
from src.magnolia_display import policy_names as magnolia


def test_reselection_keeps_non_integer_f1_and_fixed_competitors_separate():
    v = np.array(
        [
            [[0.4, 0.4, 0.4], [0.3, 0.8, 0.2], [0.6, 0.2, 0.3]],
            [[0.4, 0.4, 0.4], [0.7, 0.3, 0.2], [0.1, 0.3, 0.3]],
        ]
    )
    out = resample(v, ["p", "a", "b"], "p", [("strong", ["a", "b"])], "f1", weights(2, 2000))
    assert len(out) == 5 and np.isclose(out[0]["mine"], 4 / 3)
    assert np.isclose(out[0]["rival"], 5 / 3) and out[0]["hi"] < 0
    assert out[3]["rival"] > out[4]["rival"] and out[4]["policy"] == "a"
    assert out[0]["lo"] < out[0]["delta"]


def test_every_protected_endpoint_and_all_diagnostics_have_places():
    a = ["azalea." + k for k in azalea(LEGACY.split(".")[1])]
    b = ["magnolia." + k for k in magnolia(PRIMARY.split(".")[1])]
    p = dict(
        policy=PRIMARY.split(".")[1],
        rival="direct_near_100_50__coupled",
        endpoint="tangent_exact_100_50__coupled",
    )
    pools = dict(alternatives(a + b + ["displaced", "blank"], p))
    assert len(pools["all"]) == 225 and len(pools["endpoints"]) == 181
    assert len(pools["ordinary_nested"]) == 80
    assert not any("unprotected" in x for x in pools["endpoints"])
    assert "azalea.sentences" in pools["endpoints"] and LEGACY in pools["endpoints"]

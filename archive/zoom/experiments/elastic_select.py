"""Choose alternative word policies using earlier out-of-fold development forecasts only."""

import json
from time import perf_counter

import numpy as np

from src.clause_data import ROOT, read
from src.elastic import DIRECT, LIMITS, TOPIC, display
from src.hinge_plan import decide, prices, render
from src.marker_plan import panels
from src.opinion_buy import order

from .common import write
from .hinge_order import settings
from .marker_fit import DEV, stored
from .marker_inputs import cache

OUT = ROOT / "output" / "elastic.json"
MAIN = "mixed10_16"


def selected():
    return json.loads(OUT.read_bytes())


def fixed_profiles(b, ans):
    length = np.add.reduceat(ans.marked * b.words[:, None], b.ptr[:-1], axis=0).mean(0)
    freq = (ans.tag != 0).mean(0)
    return dict(
        length=length.tolist(),
        frequency=freq.tolist(),
        sqrtlength=np.sqrt(length).tolist(),
        sqrtfrequency=np.sqrt(freq).tolist(),
    )


def summary(b, ans, view):
    n = np.add.reduceat(ans.marked, b.ptr[:-1], axis=0)
    delta = ans.marked[None] & ~view
    miss = np.add.reduceat(delta, b.ptr[:-1], axis=1)
    complete = miss == 0
    hit = complete[:, n > 0].sum(1)
    spent = np.add.reduceat(view * b.words[None, :, None], b.ptr[:-1], axis=1)
    return dict(
        views=hit.sum(),
        hit48=hit[0],
        hit112=hit[1],
        hit224=hit[2],
        zoom=complete[:, n > 0].mean(),
        many=complete[:, n > 1].mean(),
        empty=(spent[:, n > 0] == 0).sum(),
        words=spent.sum(),
        widest=spent.max(),
    )


def screen():
    start = perf_counter()
    b = read("dev")
    ans = b.marks()
    f = stored(DEV)
    prep = stored(cache("dev"))
    groups = panels(b, prep, order(b.text))
    method = settings()["selected"]["rule"]
    assert MAIN == method + "_16"
    rules = [method]
    seen = decide(groups, prep, f, 16, rules, prices(b, f, rules))[method].shown
    p = np.where(seen, f["continuous"], f["plain"]).reshape(ans.marked.shape)
    profiles = fixed_profiles(b, ans)
    found, _ = display(b, p, ["fixed", *DIRECT], profiles)
    np.testing.assert_array_equal(found["fixed"], render(b, p, "log"))
    assert all(found[k].shape[0] == len(LIMITS) for k in found)
    metrics = {name: summary(b, ans, val) for name, val in found.items()}

    def pick(names):
        def rank(v):
            r = metrics[v]
            return -r["views"], -r["hit48"], -r["many"], v

        return min(names, key=rank)

    spec = dict(best=pick(DIRECT), linear=pick(("sum", "log")), static=pick((*TOPIC, "equal")))
    print("chosen", spec, round(perf_counter() - start, 2), flush=True)
    spec["profiles"] = profiles
    text = json.dumps(spec, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if OUT.exists() and OUT.read_text() != text:
        raise ArithmeticError("Frozen choice changed")
    OUT.write_text(text)
    write("elastic_choice", [dict(rule=k, **v) for k, v in metrics.items()])


if __name__ == "__main__":
    screen()

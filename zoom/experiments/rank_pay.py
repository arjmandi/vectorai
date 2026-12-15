"""Time complete numerical purchase decisions. Read cached review outputs only to grade."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import invoice
from src.brush import Artist
from src.flip_price import crossing
from src.native import extension
from src.rank_bracket import bracket
from src.rank_receipt import allocate
from src.review_gradient import diagonal

from .access_eval import load
from .common import write
from .forum_cases import Grade
from .forum_index import DEV, TEST
from .gradient_mesh import purchase
from .rank_select import CARD, DEST, masks, record

METHODS = (
    "crossing",
    "atoms",
    "selected",
    "no_reuse",
    "skip",
    "fixed512",
    "network_check",
    "network",
    "prior",
    "gauss2",
)
NEED = METHODS[:7]
DEFAULT = dict(scheme="impact", start=128, factor=2)


def run_one(method, p, a, b, fee, net, params):
    settings = params.copy()
    proposal = None
    if method == "crossing":
        y = crossing(p, a, b)
    elif method == "atoms":
        lo, hi, _ = bracket(p, a, b, 0, pad=0.0)
        y = (lo + hi) * 0.5
    elif method == "network":
        y = net.draw(p).integral()
    elif method == "prior":
        y = p[:, :-1].copy()
    elif method == "gauss2":
        y = diagonal(p, a, b, 2)
    else:
        if method == "no_reuse":
            settings["reuse"] = False
        elif method == "skip":
            settings["factor"] = 1
        elif method == "fixed512":
            settings = dict(scheme="impact", start=512, factor=1)
        elif method == "network_check":
            proposal = net.draw(p).integral()
        elif method != "selected":
            raise ValueError(method)
        w = allocate(p, a, b, fee, invoice(fee, 0.5), proposal=proposal, **settings)
        return w.paid, w
    return masks(y, fee), None


def rollup(panel, timings, rows):
    frame = pd.DataFrame(rows)
    ts = pd.DataFrame(timings)
    cols = ts.groupby(["method", "name"]).seconds.median().unstack()
    take = np.random.default_rng(8911).integers(cols.shape[1], size=(5000, cols.shape[1]))
    grouped = frame.groupby("method")
    table = []
    for method in METHODS:
        x = grouped.get_group(method)
        g = x.drop(columns=["name", "method", "max_passes", "ndcg10", "max_rounds"]).sum().to_dict()
        g["max_passes"] = x.max_passes.max()
        g["max_rounds"] = x.max_rounds.max()
        u = cols.loc[method].to_numpy()
        v = cols.loc["crossing"].to_numpy()
        s = cols.loc["selected"].to_numpy()
        lower, r = np.quantile(v[take].sum(1) / u[take].sum(1), [0.025, 0.975])
        ll, rr = np.quantile(u[take].sum(1) / s[take].sum(1), [0.025, 0.975])
        table.append(
            dict(
                method=method,
                seconds=u.sum(),
                factor=v.sum() / u.sum(),
                lo=lower,
                hi=r,
                vs_selected=u.sum() / s.sum(),
                lower=ll,
                upper=rr,
                ndcg10=x.ndcg10.mean(),
                **g,
            )
        )
    write(f"rank_pay_{panel}", table)
    assert (frame[frame.method.isin(NEED)][["errors", "order", "winners"]] == 0).all().all()
    if panel == "test":
        assert table[0]["calls"] == 116673 and table[0]["tokens"] == 15714126
    print(
        pd.DataFrame(table)[["method", "seconds", "factor", "lo", "hi", "errors", "ndcg10"]],
        flush=True,
    )


def report(panel):
    if panel not in ("pilot", "test"):
        raise ValueError("pilot or test")
    setup = {}
    t = clock()
    net, roles = load()
    a, b = net.off[0], net.on[0]
    policy = roles["gradient"]
    setup["prior_s"] = clock() - t
    t = clock()
    art = Artist.load("field", DEST / "field.npz")
    setup["network_s"] = clock() - t
    for m in ("flip_price", "rank_bracket", "rank_receipt", "review_gradient"):
        t = clock()
        extension(m)
        setup[m + "_s"] = clock() - t
    pilot = panel == "pilot"
    params = DEFAULT if pilot else json.loads(CARD.read_text())["options"]
    names = DEV[:1] if pilot else TEST
    repeats = 1 if pilot else 5
    t = clock()
    inputs = record(DEV[0])
    for method in METHODS:
        run_one(method, inputs[1][:32], a, b, inputs[0].bcost[:32], art, params)
    setup["warm_s"] = clock() - t
    write(f"rank_setup_{panel}", [setup])
    rng = np.random.default_rng(84123)
    preparation = []
    timings = []
    rows = []
    for name in names:
        t = clock()
        x, p, y, ref = record(name)
        t1 = clock()
        stage = net.stage(x.ids, x.positions, x.bcost)
        t2 = clock()
        np.testing.assert_allclose(stage.p, p, rtol=0.0, atol=1.0e-13)
        paid, rank = purchase(stage, x, policy, y)
        np.testing.assert_array_equal(paid, ref)
        g = Grade.read(x, release_test=not pilot)
        preparation.append(dict(name=name, n=len(p), data_s=t1 - t, incoming_prior_s=t2 - t1))
        saved = {}
        for rep in range(repeats):
            for h, method in enumerate(rng.permutation(METHODS)):
                t = clock()
                result, w = run_one(method, p, a, b, x.bcost, art, params)
                elapsed = clock() - t
                timings.append(
                    dict(name=name, method=method, rep=rep, place=h, n=len(p), seconds=elapsed)
                )
                if rep:
                    np.testing.assert_array_equal(saved[method], result)
                    continue
                saved[method] = result
                t = clock()
                order = stage.order(
                    np.where(result, x.full, np.nan), result, policy.law, policy.readout
                )
                post = clock() - t
                score = g.evaluate(order[:, None, :])[:, 0, 0]
                info = dict(
                    name=name,
                    method=method,
                    n=len(p),
                    readout_s=post,
                    calls=result.sum(),
                    tokens=(result * x.bcost).sum(),
                    errors=(result != ref).sum(),
                    changed=(result != ref).any(1).sum(),
                    winners=(order[:, 0] != rank[:, 0]).sum(),
                    order=(order != rank).any(1).sum(),
                    ndcg10=score.mean(),
                )
                if w is None:
                    info.update(
                        dict.fromkeys(
                            "events initial cells visits refined exact critical max_passes rounds max_rounds cold cold_questions".split(),
                            np.nan,
                        )
                    )
                else:
                    info.update(
                        events=w.events.sum(),
                        initial=w.initial.sum(),
                        cells=w.cells.sum(),
                        visits=w.visits.sum(),
                        refined=((w.passes > 1) | (w.exact > 0)).sum(),
                        exact=w.exact.sum(),
                        critical=w.critical.sum(),
                        max_passes=w.passes.max(),
                        rounds=w.rounds[::50].sum(),
                        max_rounds=w.rounds.max(),
                        cold=(w.first != ref).sum(),
                        cold_questions=(w.first != ref).any(1).sum(),
                    )
                rows.append(info)
            print(name, rep, len(p), flush=True)
        for tag, data in zip(
            ("preparation", "timing", "detail"), (preparation, timings, rows), strict=True
        ):
            write(f"rank_{tag}_{panel}", data)
    rollup(panel, timings, rows)


if __name__ == "__main__":
    report(sys.argv[1])

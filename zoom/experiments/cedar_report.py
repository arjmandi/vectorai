"""Per-question controls, shuffles, oracle and fair fixed-mixture prices."""

import sys

import numpy as np

from src.birch import BASE as TEACHER
from src.birch import SHAPES
from src.cedar import MAX
from src.cedar_shuffle import moments, redistribute
from src.data import OUT, RESULTS
from src.grove import SOURCE
from src.guten import check
from src.guten_price import price_draws
from src.sparse_budget import INDEX
from src.velocity_store import check_seals

from .birch_grade import path as updated_path
from .birch_grade import views as updated_views
from .birch_select import budget
from .cedar_fixed import OLD, PAIRS, load
from .cedar_precision import SEED, evaluate, oracle
from .cedar_prices import estimate
from .cedar_select import choices
from .common import write
from .defer_report import band, div
from .defer_views import REF
from .radial_changes import compare
from .reader_replay import records
from .veto_views import arrays


def shuffle(marks, bill, n, draws):
    outputs = np.stack(
        (marks.sum(2), bill, np.broadcast_to(np.arange(33), bill.shape)), axis=-1
    ).reshape(60, 30, 33, 3)
    counts = n.reshape(60, 30)
    mean, cov = moments(outputs, counts)
    simulations = redistribute(outputs, counts, 201248, 10000)
    actual = outputs[np.arange(60)[:, None], np.arange(30)[None, :], counts].sum(1)
    check(np.all(simulations[:, -1] == n.sum()))
    check(np.allclose(mean[:, -1], counts.sum(1)) and np.allclose(cov[:, -1, -1], 0))
    total = actual.sum(0)
    out = []
    for j, key in enumerate(("hits", "tokens", "reads")):
        x = simulations[:, j]
        exp = mean[:, j].sum()
        sigma = np.sqrt(cov[:, j, j].sum())
        a, b = np.quantile(x, [0.025, 0.975])
        out.append(
            dict(
                metric=key,
                actual=total[j],
                expected=exp,
                deviation=sigma,
                empirical=x.mean(),
                spread=x.std(),
                low=a,
                high=b,
                higher_or_equal=(x >= total[j]).sum(),
                lower_or_equal=(x <= total[j]).sum(),
                **band("gap", draws @ (actual[:, j] - mean[:, j])),
            )
        )
    return out


def evaluate_all():
    check_seals(
        "CEDAR-REPORT-CODE",
        "CEDAR-PRICES-CODE",
        "DEFER-PRICES-CODE",
        "BIRCH-TEST-HITS",
        "BIRCH-GRADE-CODE",
        "RADIAL-CHANGES-CODE",
        "GUTEN-TEST-INSPECTION-HITS",
        "DEFER-VIEWS",
        "DEFER-CORE",
        "CEDAR-CHOICE",
    )
    options, primary = choices()
    draws = price_draws(SEED, 10000, 60)
    results, plans, (_, _, b, hits, macs) = evaluate()
    keys, book_sums = load()
    index = np.arange(len(hits))
    label = ("cedar", primary.name)
    selected = {("cedar", p.name): plans[p.name] for p in options}
    future = updated_views("test")
    updated = budget(future, 0)
    second = arrays(updated_path("test"))["hits"][:, 0].reshape(-1, 33, 3)
    check(np.array_equal(updated.order, b.order) and np.array_equal(updated.cost, b.cost))
    check(np.array_equal(macs[:, 1:], SHAPES[TEACHER].work(np.diff(b.cost, axis=1)).cumsum(1)))
    for mode, cost, truth in ((SOURCE, b, hits), (TEACHER, updated, second)):
        for policy in (*[f"fixed{i}" for i in range(33)], *(name for _, name in OLD)):
            k, r, t = cost.trace(INDEX[policy])
            tag = mode, policy
            ix = index, k
            selected[tag] = k, r, truth[ix], t, macs[ix]
            j = keys.index(tag)
            for column, values in zip(
                ("reads", "rounds", "hits", "tokens", "macs"), selected[tag], strict=True
            ):
                check(np.array_equal(values.reshape(60, -1).sum(1), book_sums[column][:, j]))
    raw = arrays(OUT / "guten-test-inspection-hits.npz")["hits"][:, :, REF]
    check(raw.sum() == 2736 and raw.shape == (60, 30, 3))
    rows = []
    history = []
    names = list(selected)
    winning = selected[label]
    for key, (n, r, h, t, m) in selected.items():
        check(h.shape == (1800, 3) and np.array_equal(t, b.cost[index, n]))
        check(np.array_equal(m, macs[index, n]) and (r <= n).all() and np.array_equal(n > 0, r > 0))
        c = draws @ t.reshape(60, 30).sum(1)
        p = draws @ winning[3].reshape(60, 30).sum(1)
        x, y, z = h.sum(0)
        rows.append(
            dict(
                mode=key[0],
                method=key[1],
                primary=int(key == label),
                short=x,
                mid=y,
                long=z,
                hits=h.sum(),
                skips=(n == 0).sum(),
                reads=n.sum(),
                rounds=r.sum(),
                tokens=t.sum(),
                macs=m.sum(),
                **band("ratio", div(c, p)),
            )
        )
        if key[0] == "cedar" or key in PAIRS:
            for count in range(MAX + 1):
                at = n == count
                h0 = hits[at, 0]
                history.append(
                    dict(
                        mode=key[0],
                        method=key[1],
                        primary=int(key == label),
                        reads=count,
                        questions=at.sum(),
                        hits=h[at].sum(),
                        tokens=t[at].sum(),
                        zero=h0.sum(),
                        full=hits[at, -1].sum(),
                        gained=(h[at] & ~h0).sum(),
                        lost=(~h[at] & h0).sum(),
                    )
                )
    results.update(summary=rows, allocation=history)
    actual = np.stack([x[2].reshape(60, 30, 3) for x in selected.values()], axis=2)
    results["changes"] = compare(names, label, actual, draws)
    results["shuffle"] = shuffle(hits, b.cost, winning[0], draws)
    results["oracle"] = oracle(hits, b.cost, winning[3].sum())
    results["prices"] = []
    results["mixtures"] = []
    for kind, j in (("tokens", 3), ("macs", 4)):
        accounts = {
            ".".join(k): (v[2].reshape(60, -1).sum(1), v[j].reshape(60, 30).sum(1))
            for k, v in selected.items()
            if k[0] == "cedar" or k in PAIRS
        }
        prices, segments = estimate(kind, draws, raw.sum((1, 2)), accounts)
        results["prices"].extend(prices)
        results["mixtures"].extend(segments)
    return results


def validate(name, data, verify):
    if not verify:
        check(not (RESULTS / (name + ".csv")).exists())
        write(name, data)
    table = records(name)
    for r, v in zip(data, table, strict=True):
        check(set(r) == set(v))
        for key, x in r.items():
            if x is None:
                check(not v[key])
            elif isinstance(x, (float, np.floating)):
                check(np.isclose(float(v[key]), x, rtol=1e-10, atol=1e-9))
            else:
                check(v[key] == str(x))
    print("verified", name, len(data))


def main(verify):
    if verify:
        check_seals("CEDAR-REPORT")
    for k, data in evaluate_all().items():
        validate("cedar_" + k, data, verify)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")

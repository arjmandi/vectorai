"""Replay each chosen field with a restricted read callback on the 60 familiar books."""

import sys

import numpy as np

from src.cedar import BASE
from src.data import OUT
from src.guten import check
from src.guten_price import price_draws
from src.larch import FEES, MAX, simulate, surface, train
from src.velocity_store import check_seals

from .cedar_prices import estimate
from .cedar_report import shuffle, validate
from .cedar_select import causal, dataset
from .cedar_select import choices as cedar
from .defer_views import REF
from .larch_select import callback, choices, record, training
from .radial_changes import compare
from .veto_views import arrays

SEED = 201276


def replay():
    check_seals(
        "LARCH-REPORT-CODE",
        "GUTEN-TEST-INSPECTION-HITS",
        "CEDAR-REPORT",
        "CEDAR-PRICES-CODE",
        "DEFER-VIEWS",
        "RADIAL-CHANGES-CODE",
        "DEFER-PRICES-CODE",
    )
    chosen = choices()
    _, old = cedar()
    sets = training()
    s, t, b, h, m = dataset("test")
    index = np.arange(len(s))
    seen = {}
    for field in dict.fromkeys(p.field for p in chosen.values()):
        layers, _ = train(field, *sets[field.source])
        values = surface(field, layers, b.s, b.t)
        for p in dict.fromkeys(x for x in chosen.values() if x.field == field):
            c, r = simulate(p.family, p.first, values)
            j = FEES.index(p.price)
            n, r = c[:, j], r[:, j]
            callback(p, layers, s, t, b, n, r)
            seen[p] = n, r
        del values
    reference, _ = causal(old, s, t, b, BASE)
    old_hits = h[index, reference]
    check(old_hits.sum() == 2701 and b.cost[index, reference].sum() == 613992)
    primary = seen[chosen["option"]][0]
    rows = []
    alloc = []
    combined = {("fixed", str(k)): h[:, k] for k in (0, 1, 2, 3, 4, 7, 8, 32)}
    combined[("cedar", old.name)] = old_hits
    policies = {}
    for role, rule in chosen.items():
        n, r = seen[rule]
        ix = index, n
        actual = h[ix]
        before = h[:, 0]
        a = dict(
            role=role,
            **record(rule, n, r, b, h, m),
            different=np.count_nonzero(n != primary),
            gained=(actual & ~before).sum(),
            lost=(before & ~actual).sum(),
            vs_cedar=(actual & ~old_hits).sum(),
            cedar_lost=(old_hits & ~actual).sum(),
        )
        rows.append(a)
        for i in range(MAX + 1):
            mask = n == i
            alloc.append(
                dict(
                    role=role,
                    count=i,
                    questions=mask.sum(),
                    hits=actual[mask].sum(),
                    zero=before[mask].sum(),
                    eight=h[mask, MAX].sum(),
                    rounds=r[mask].sum(),
                    tokens=b.cost[ix][mask].sum(),
                )
            )
        combined[("larch", role)] = actual
        if not role.startswith(("matched_", "same_price_")):
            policies[role] = tuple(x.reshape(60, -1).sum(1) for x in (actual, b.cost[ix], m[ix]))
    draws = price_draws(SEED, 10000, 60)
    views = np.stack(list(combined.values()), axis=1).reshape(60, 30, len(combined), 3)
    effects = compare(list(combined), ("larch", "option"), views, draws)
    result = dict(
        summary=rows,
        allocation=alloc,
        changes=effects,
        shuffle=shuffle(h, b.cost, primary, draws),
        prices=[],
        mixtures=[],
    )
    raw = arrays(OUT / "guten-test-inspection-hits.npz")["hits"][:, :, REF]
    check(raw.sum() == 2736 and raw.shape == (60, 30, 3))
    for k, j in (("tokens", 1), ("macs", 2)):
        accounts = {role: (values[0], values[j]) for role, values in policies.items()}
        costs, segments = estimate(k, draws, raw.sum((1, 2)), accounts)
        result["prices"].extend(costs)
        result["mixtures"].extend(segments)
    return result


def main(verify):
    if verify:
        check_seals("LARCH-REPORT")
    for k, rows in replay().items():
        validate("larch_" + k, rows, verify)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    main(sys.argv[1] == "verify")

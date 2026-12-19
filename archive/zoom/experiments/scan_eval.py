"""Frozen comparisons and access audit. Fixed challengers may spend the same verification allowance."""

import json
import sys
from itertools import product

import numpy as np

from src.data import RESULTS
from src.frontier import upper
from src.scan_budget import Prefix, allocation, distribution, passages, removal, resolve

from .common import write
from .scan_select import CAPS, SAVE, WEIGHTS, Panel, key, metrics
from .value_eval import ci, resampling


def decode(spec):
    return Prefix(**{k: spec[k] for k in ("kind", "amount", "source", "steps")})


def audit(p, spec, count, response):
    a = p.c.a
    for b in p.blocks:
        x = {k: a[k][b].copy() for k in ("head", "lengths", "question", "prior", "starts", "ends")}
        hide = np.arange(8)[None, :] >= count[b, None]
        x["head"][hide] = np.nan
        for k in ("starts", "ends"):
            x[k][hide] = -1

        def read(i, j, w, group=b, mask=hide):
            assert not mask[i, j].any()
            values = p.c.raw[group[i], j, w - 1]
            return values[:, :5], values[:, 6].astype(int)

        y = resolve(x, count[b], spec, p.models, read)
        observed = [y.rank, y.paid, y.tokens, y.visits]
        for got, wanted in zip(observed, response, strict=True):
            np.testing.assert_array_equal(got, wanted[b])


def numerics(p):
    c = p.c
    a = c.a
    x = passages(a["prior"], a["lengths"], a["question"])
    law = distribution(x, p.models["coef"])
    ref = law[:, :-1].cumsum(1)
    out = []
    base = p.spans(Prefix("locations", 2.5))
    for steps in (0, 1, 2, 4, 8, 16, 32, 128, 1024, 65536):
        est = removal(law, steps)
        count = p.spans(Prefix("locations", 2.5, "cal", steps))
        opened = np.arange(8)[None, :] < count[:, None]
        out.append(
            dict(
                steps=steps,
                n=c.n,
                worst=abs(est - ref).max(),
                mean=abs(est - ref).mean(),
                changed=(base != count).sum(),
                found=(opened * c.gold).sum() / c.n,
                projected=(opened * law[:, :8]).sum() / c.n,
                locations=count.mean(),
                scanned=(a["lengths"] * opened).sum() / c.n,
            )
        )
    return out


def run(split, verify=False):
    p = Panel(split)
    plan = json.loads(SAVE.read_bytes())
    base = "scan_" + split
    write(base + "_grid", numerics(p))
    quality = {}
    asked = []
    for tag, spec in plan.items():
        rule = decode(spec)
        title = key(rule, spec["style"], spec["weight"], spec["cap"])
        asked.append(dict(tag=tag, name=title, **spec))
        quality[title] = spec
    fixed = {cap: [] for cap in CAPS}
    for cap, k, style, w in product(CAPS, range(1, 9), ("reuse", "fit"), WEIGHTS):
        rule = Prefix("fixed", k)
        title = key(rule, style, w, cap)
        fixed[cap].append(title)
        quality[title] = dict(
            kind="fixed", amount=k, source="cal", steps=0, style=style, weight=w, cap=cap
        )
    c = p.c
    chosen = {r["name"] for r in asked}
    rows = []
    series = {}
    records = {}
    for i, (label, spec) in enumerate(quality.items()):
        rule = decode(spec)
        count = p.spans(rule)
        tab = p.offers(spec["style"], count)
        session = p.session(tab, allocation(tab[-1], count, spec["weight"]), spec["cap"], count)
        if verify and label in chosen:
            audit(p, spec, count, session)
        z = metrics(p, count, session)
        rows.append(
            dict(
                name=label, **spec, chosen=label in chosen, verified=verify and label in chosen, **z
            )
        )
        scoring = c.outcome(*session[:2])
        opened = np.arange(8)[None, :] < count[:, None]
        size = (c.a["lengths"] * opened).sum(1)
        available = (c.gold * opened).sum(1)
        series[label] = np.column_stack([scoring[:, 1], scoring[:, 2], available, size, count])
        if label in chosen:
            records[label] = np.column_stack([*session, count]).astype("i")
        if i % 50 == 0:
            print(split, i, len(quality), flush=True)
    by_name = {q["name"]: q for q in rows}
    write(base + "_summary", rows)
    write(base + "_selected", [dict(tag=r["tag"], **by_name[r["name"]]) for r in asked])
    np.savez_compressed(
        RESULTS / (base + "_choices.npz"), ids=list(records), calls=np.stack(list(records.values()))
    )
    collect(p, series, asked, fixed, base)


def collect(p, series, asked, fixed, base):
    c = p.c
    groups = [("all", np.ones(c.n, bool)), ("hard", c.hard), ("late", c.late)]
    labels = {r["tag"]: r["name"] for r in asked}
    block = []
    diff = []
    for cap, static in fixed.items():
        names = list(dict.fromkeys(r["name"] for r in asked if r["cap"] == cap))
        names.extend([k for k in static if k not in names])
        x = np.stack([series[k] for k in names], axis=1)
        ix = {s: j for j, s in enumerate(names)}
        controls = [ix[t] for t in static]
        mat = resampling(c.cluster)(x).reshape(5001, len(names), 5)
        for group, mask in groups:
            if not np.any(mask):
                continue
            if group == "all":
                each = mat
            else:
                each = resampling(c.cluster[mask])(x[mask]).reshape(5001, len(names), 5)
            subset = [r for r in asked if r["cap"] == cap]
            for label in subset:
                tag = label["tag"]
                main = ix[label["name"]]
                if not (
                    tag.startswith("overall")
                    or tag.startswith("reserve")
                    or tag.startswith("calibrated")
                ):
                    continue
                peers = [
                    f"{t}_{cap}"
                    for t in (
                        "prior",
                        "fixed_primary",
                        "gap_primary",
                        "mass_primary",
                        "priorlaw_primary",
                        "overall_primary",
                    )
                ]
                if cap == 96:
                    peers.extend(["paper_0", "paper_5", "limit_4"])
                for rival in peers:
                    if rival == tag:
                        continue
                    idx = ix[labels[rival]]
                    for j, k in enumerate(("f1", "hit", "available", "scanned", "locations")):
                        delta = each[:, main, j] - each[:, idx, j]
                        diff.append(
                            dict(
                                cap=cap,
                                subset=group,
                                n=int(mask.sum()),
                                tag=tag,
                                reference=rival,
                                metric=k,
                                **ci(delta),
                            )
                        )
            for measure, ref in (("locations", 4), ("scanned", 3)):
                ids = [ix[r["name"]] for r in subset]
                cap_matrix = mat[:, ids, ref]
                cost = mat[:, controls, ref]
                for col, label in enumerate(("f1", "hit", "available")):
                    mix = upper(cost, each[:, controls, col], cap_matrix)
                    for i, r in enumerate(subset):
                        delta = each[:, ids[i], col] - mix.value[:, i]
                        block.append(
                            dict(
                                cap=cap,
                                subset=group,
                                n=int(mask.sum()),
                                tag=r["tag"],
                                resource=measure,
                                metric=label,
                                policies=len(controls),
                                price=cap_matrix[0, i],
                                own=each[0, ids[i], col],
                                control=mix.value[0, i],
                                first=static[mix.left[0, i]],
                                other=static[mix.right[0, i]],
                                weight=mix.weight[0, i],
                                **ci(delta),
                            )
                        )
        print(cap, "complete", flush=True)
    write(base + "_frontier", block)
    write(base + "_diff", diff)


if __name__ == "__main__":
    for split in sys.argv[1:]:
        run(split, split == "check")

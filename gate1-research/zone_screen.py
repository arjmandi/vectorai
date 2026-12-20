"""First-decision diagnostic. Evaluate each plan before consulting edit annotations."""

import argparse
import hashlib
import resource
from time import perf_counter as clock

import numpy as np
from angular_bias import angular, inputs
from angular_wire import read as old_read
from angular_wire import write as old_write
from counter_data import split
from counter_reader import DIRECT, METHODS, compatible, probability
from number_options import limits
from relation_assets import shared
from relation_order import shortest
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from zone_planes import PLANS
from zone_wire import read, tag, write

from common import save_csv, save_json

CAPS = (704, 768)
GLOBAL = [k for k, (_, pattern) in enumerate(PLANS) if pattern in ("all", "none")]


def evaluate(doc, assets, cap, i, side):
    start = clock()
    m, _, p, d, _, _, public = assets
    h = context(m, embeddings(m)[doc.ids])
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    rows = []
    for j, (profile, pattern) in enumerate(PLANS):
        w, price = write(p, g, x, cap, profile, pattern, region=region)
        buf = tag(w, "field", False)
        pkt = read(buf, p)
        np.testing.assert_array_equal(g, pkt["g"])
        if j in GLOBAL:
            ref, _ = old_write(
                p,
                g,
                x,
                cap,
                level=1,
                gain=12,
                slope=24.0,
                profile=profile,
                shift=384 if pattern == "all" else 0,
                region=region,
                divisor=128,
            )
            if ref[32:] != buf[32:]:
                raise ValueError("Original observations changed")
            prior = old_read(ref, p)
            for k in ("g", "signs", "center", "log_likelihood"):
                np.testing.assert_array_equal(pkt[k], prior[k])
        groups = p["groups"][pkt["g"]]
        allowed = compatible(p, pkt)
        record = dict(
            j=j,
            profile=profile,
            pattern=pattern,
            rate=price,
            sha256=hashlib.sha256(buf).hexdigest(),
        )
        t = clock()
        guesses = {}
        for name in METHODS:
            q, _ = probability(pkt, p, public, name)
            guesses[name] = groups[np.arange(len(g)), q.argmax(1)]
        record["solve_s"] = clock() - t
        rows.append((record, guesses, pkt, allowed))
    return (
        dict(
            i=i,
            side=side,
            cap=cap,
            n=len(g),
            input=hashlib.sha256(h.tobytes()).hexdigest(),
            uid=doc.uid,
            time_s=clock() - start,
        ),
        rows,
        labels,
    )


def grade(doc, tok, meta, sim):
    receipt, rows, labels = sim
    if receipt["uid"] != doc.uid or len(rows) != len(PLANS):
        raise ValueError("Wrong transaction")
    sites = meta["positions"]
    correct = {k: [] for k in METHODS}
    details = []
    for record, guesses, pkt, allowed in rows:
        day = []
        for k in METHODS:
            ids = guesses[k]
            correct[k].append((ids[sites] == doc.ids[sites]).astype(int).tolist())
        for s in sites:

            def token(a, j=s):
                return decoded(tok, a[j : j + 1])

            day.append(
                dict(
                    position=int(s),
                    true=token(doc.ids),
                    estimate=token(labels),
                    field=token(guesses["field"]),
                    prior=token(guesses["prior"]),
                    n=int((pkt["signs"][s] != 0).sum()),
                    alternatives=int(allowed[s].sum()),
                    translated=int(np.count_nonzero(pkt["center"][s])),
                    hits=[k for k in METHODS if guesses[k][s] == doc.ids[s]],
                )
            )
        details.append(
            dict(
                **record,
                sites=day,
                all_correct={k: int((v == doc.ids).sum()) for k, v in guesses.items()},
            )
        )
    return dict(**receipt, plans=details), correct


def both(a, b, meta):
    target = [s in meta["targets"] for s in meta["positions"]]
    result = []
    for menu, choice in (
        ("global", GLOBAL),
        ("halves", [j for j, (_, m) in enumerate(PLANS) if m not in ("even", "odd")]),
        ("regions", [j for j, (_, m) in enumerate(PLANS) if m not in ("first", "last")]),
        ("all", list(range(len(PLANS)))),
    ):
        for method in (*METHODS, "direct_union"):
            names = DIRECT if method == "direct_union" else [method]
            modes = [(name, j) for name in names for j in choice]
            left = [a[k][j] for k, j in modes]
            right = [b[k][j] for k, j in modes]
            z = limits(left, right, {}, target)
            for outcome, mask in (
                ("edits", np.ones(len(target), bool)),
                ("targets", np.asarray(target, bool)),
            ):
                scores = np.asarray(left)[:, mask] @ np.asarray(right)[:, mask].T
                x, y = np.unravel_index(scores.argmax(), scores.shape)
                if z[outcome]["best"] != scores[x, y]:
                    raise ValueError("Maximum discrepancy")
                first, last = modes[x], modes[y]
                result.append(
                    dict(
                        menu=menu,
                        method=method,
                        outcome=outcome,
                        **z[outcome],
                        before_arm=first[0],
                        before_plan=first[1],
                        after_arm=last[0],
                        after_plan=last[1],
                    )
                )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    assets = shared()
    tok = assets[1]
    docs, spec = split(tok)
    counts = []
    trials = []
    n = 1 if args.pilot else len(docs["dev"])
    for i, pair in enumerate(docs["dev"][:n]):
        meta = spec["dev"]["rows"][i]
        for cap in CAPS:
            predictions = []
            for side, doc in zip(("before", "after"), pair, strict=True):
                output, choices = grade(doc, tok, meta, evaluate(doc, assets, cap, i, side))
                trials.append(output)
                predictions.append(choices)
            counts.extend(dict(i=i, cap=cap, **r) for r in both(*predictions, meta))
            print(i, cap, round(clock() - start, 1), flush=True)
    name = "zone-pilot" if args.pilot else "zone-dev"
    save_csv(ROOT / f"{name}-bounds.csv", counts)
    save_json(
        ROOT / f"{name}-plans.json",
        dict(
            pairs=n,
            plans=list(PLANS),
            cases=trials,
            elapsed=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

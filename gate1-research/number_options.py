"""On the first decisions, separate the four-plan menu from the chosen objective.

Grader only. The oracle can jointly pick a schedule in each version using labels.
It is an upper bound for selection from that menu, never a compression method.
"""

import argparse
import hashlib
import resource
from time import perf_counter as clock

import numpy as np
from counter_data import split
from counter_reader import DIRECT, METHODS, compatible, probability, tag
from counter_write import MENU, prepare
from number_bound import distance
from number_fit import AIMS, RATES, flags
from number_report import all_rows
from number_run import SIDES, state
from relation_assets import shared
from surface_fit import ROOT
from surface_grade import decoded

from common import save_csv, save_json


def limits(left, right, chosen, targets):
    a, b = np.asarray(left), np.asarray(right)
    if a.ndim != 2 or b.shape != a.shape or not len(a) or a.shape[1] != len(targets):
        raise ValueError("Nonconformable schedules")
    if not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("Invalid decisions")
    if any(not (0 <= i < len(a) and 0 <= j < len(b)) for i, j in chosen.values()):
        raise ValueError("Invalid route")
    both = a[:, None, :] * b[None, :, :]
    ans = {}
    for key, mask in (
        ("edits", np.ones(len(targets), bool)),
        ("targets", np.asarray(targets, bool)),
    ):
        x = both[:, :, mask]
        count = x.sum(2)
        best = int(count.max())
        reachable = int(x.max((0, 1)).sum())
        ans[key] = dict(
            n=int(mask.sum()),
            reachable=reachable,
            best=best,
            forced=int(mask.sum()) - reachable,
            conflict=reachable - best,
            **{name: int(count[i, j]) for name, (i, j) in chosen.items()},
        )
    return ans


def simulate(meta, doc, assets, source, read, mask):
    h = state(doc, source, assets)
    m, tok, p, d, _, _, public = assets
    idx = meta["positions"]
    labels, _, plans, _ = prepare(h, m, p, d, source["cap"])
    if hashlib.sha256(labels.astype("<i4").tobytes()).hexdigest() != source["estimated"]:
        raise ValueError("Input direction mismatch")
    routes = {
        k: [source["modes"][a]["outcomes"][k]["write"]["index"] // 2 for a in AIMS] for k in METHODS
    }
    table = {k: [] for k in METHODS}
    details = []
    for j, (wire, _, pkt) in enumerate(plans):
        groups = p["groups"][pkt["g"]]
        ok = compatible(p, pkt)
        local = [
            dict(
                plan=j,
                profile=MENU[j][0],
                shift=MENU[j][1],
                site=int(t),
                required=decoded(tok, doc.ids[t : t + 1]),
                estimated=decoded(tok, labels[t : t + 1]),
                signs=int(np.count_nonzero(pkt["signs"][t])),
                choices=int(ok[t].sum()),
                compatible=int(np.any(ok[t] & (groups[t] == doc.ids[t]))),
            )
            for t in idx
        ]
        for mode in METHODS:
            q, _ = probability(pkt, p, public, mode)
            ids = groups[np.arange(len(groups)), q.argmax(1)]
            edits = (ids[idx] == doc.ids[idx]).astype(int).tolist()
            table[mode].append(edits)
            for a, k in zip(AIMS, routes[mode], strict=True):
                if k != j:
                    continue
                arm = source["modes"][a]["outcomes"][mode]
                w = tag(wire, mode, arm["write"]["soft"])
                r = read["modes"][a]["outcomes"][mode]
                if (
                    hashlib.sha256(w).hexdigest() != arm["sha256"]
                    or edits != r["first_edits"]
                    or int((ids == doc.ids).sum()) != r["initial_correct"]
                    or distance(ids, labels, mask) != arm["write"]["digit_mismatch"]
                ):
                    raise ValueError("Selected route failed to match")
            for t, entry in zip(idx, local, strict=True):
                if mode in ("field", "prior", "tied", "single"):
                    entry[mode] = decoded(tok, ids[t : t + 1])
                entry.setdefault("correct", [])
                if ids[t] == doc.ids[t]:
                    entry["correct"].append(mode)
        details.extend(local)
    return table, routes, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    cohort, writes, reads, price = all_rows(args.pilot, False)
    assets = shared()
    tok = assets[1]
    docs, _ = split(tok)
    mask = flags(tok)
    rows = []
    examples = []
    for i, meta in enumerate(cohort):
        target = [s in meta["targets"] for s in meta["positions"]]
        for cap in RATES:
            t = clock()
            pair = []
            for side, doc in zip(SIDES, docs["dev"][i], strict=True):
                key = (i, cap, side)
                table, routes, detail = simulate(meta, doc, assets, writes[key], reads[key], mask)
                pair.append((table, routes))
                examples.append(dict(i=i, cap=cap, side=side, routes=routes, rows=detail))
            ((a, c), (b, d)) = pair
            for method in (*METHODS, "direct_union"):
                if method == "direct_union":
                    left = [v for m in DIRECT for v in a[m]]
                    right = [v for m in DIRECT for v in b[m]]
                    chosen = {
                        aim: (
                            len(MENU)
                            * DIRECT.index(writes[i, cap, SIDES[0]]["modes"][aim]["selected"])
                            + c[writes[i, cap, SIDES[0]]["modes"][aim]["selected"]][k],
                            len(MENU)
                            * DIRECT.index(writes[i, cap, SIDES[1]]["modes"][aim]["selected"])
                            + d[writes[i, cap, SIDES[1]]["modes"][aim]["selected"]][k],
                        )
                        for k, aim in enumerate(AIMS)
                    }
                else:
                    left = a[method]
                    right = b[method]
                    chosen = {aim: (c[method][k], d[method][k]) for k, aim in enumerate(AIMS)}
                for outcome, result in limits(left, right, chosen, target).items():
                    rows.append(dict(i=i, cap=cap, method=method, outcome=outcome, **result))
            print(i, cap, round(clock() - t, 1), flush=True)
    name = "number-pilot" if args.pilot else "number"
    save_csv(ROOT / f"{name}-limits.csv", rows)
    save_json(
        ROOT / f"{name}-options.json",
        dict(
            source=price["source"],
            aims=list(AIMS),
            plans=list(MENU),
            cases=examples,
            seconds=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

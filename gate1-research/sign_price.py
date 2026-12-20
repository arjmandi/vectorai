"""Oracle code lengths under the actual candidate distributions. No score credit."""

import json
from collections import Counter
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import MAGIC, inspect, read
from cavity_wire import predict
from contrast_wire import GUIDES
from front_read import SHEET
from modifier_wire import header
from scope_sources import prepare
from string_screen import small, source
from string_wire import KEYS
from surface_fit import ROOT
from turn_wire import finish

from common import save_csv, save_json

DEPTHS = (0, 64, 128, 256, 512, 768, 1024, -1)
POWERS = (0.5, 1.0, 1.5)
CAP = 448


def strip(original, free):
    fields, body, tail, _ = header(original)
    if tail or fields[10] % 8 or fields[6] != 32 + len(body):
        raise ValueError("Invalid source")
    if free == -1:
        free = fields[10]
    if free % 8 or not 0 <= free <= fields[10]:
        raise ValueError("Bad sign count")
    fields[0], fields[2], fields[11] = MAGIC, 0, 0
    fields[6] -= free // 8
    fields[7] -= free // 8
    fields[10] -= free
    w = finish(fields, body[: fields[7]])
    inspect(w)
    return w


def price(q, labels, truth, power):
    active = labels > 0
    match = labels == truth[:, None]
    if (match.sum(1) != 1).any():
        raise ValueError("Truth absent in a paid coarse region")
    p = np.where(active, np.maximum(q.astype("f8"), 1.0e-30) ** power, 0.0)
    p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, axis=1, kind="stable")
    indices = np.take_along_axis(match, order, axis=1).argmax(1)
    cost = -np.log2(p[match])
    entropy = -(p[active] * np.log2(p[active])).sum()
    return dict(
        bits=float(cost.sum()),
        entropy=float(entropy),
        max_payment=float(cost.max()),
        exceed=int((cost > 8).sum()),
        **{f"top{k}": int((indices < k).sum()) for k in (1, 2, 4, 8, 16)},
    )


def summarize(rows):
    results = []
    for free in DEPTHS:
        for guide in GUIDES:
            for a in POWERS:
                chosen = [
                    r for r in rows if (r["free"], r["method"], r["power"]) == (free, guide, a)
                ]
                if not chosen:
                    continue
                sizes = [r["bits"] - r["available"] for r in chosen]
                s = Counter()
                for r in chosen:
                    s.update(
                        {
                            k: r[k]
                            for k in (
                                "bits",
                                "entropy",
                                "exceed",
                                "available",
                                "n",
                                "top1",
                                "top2",
                                "top4",
                                "top8",
                                "top16",
                            )
                        }
                    )
                results.append(
                    dict(
                        free=free,
                        method=guide,
                        power=a,
                        cases=len(chosen),
                        fits=sum(int(x <= 0) for x in sizes),
                        surplus=float(max(sizes)),
                        **s,
                    )
                )
    return results


def run():
    start = clock()
    torch.set_num_threads(1)
    tok, p, public, *_ = small()
    docs, meta = prepare(tok)
    cases = [r for r in json.loads(SHEET.read_text())["rows"] if r["cap"] == CAP]
    rows = []
    for item in cases:
        i, v = item["i"], item["version"]
        doc = docs["dev"][i][v]
        if item["uid"] != meta["dev"][i]["uids"][v]:
            raise ValueError("Changed source")
        orig = source(item)
        for free in DEPTHS:
            base = strip(orig, free)
            pkt = read(base, p)
            labels = p["groups"][pkt["g"]]
            for guide in GUIDES:
                q, _ = predict(KEYS[guide], pkt, p, public)
                for a in POWERS:
                    values = price(q, labels, doc, a)
                    rows.append(
                        dict(
                            i=i,
                            version=v,
                            group=meta["dev"][i]["group"],
                            n=len(doc),
                            free=free,
                            method=guide,
                            power=a,
                            available=8 * (CAP - len(base)),
                            **values,
                        )
                    )
        print(i, v, len(rows), round(clock() - start, 1), flush=True)
        if len(rows) == len(DEPTHS) * len(GUIDES) * len(POWERS):
            save_csv(ROOT / "sign-price-pilot.csv", summarize(rows))
    save_csv(ROOT / "sign-price.csv", summarize(rows))
    save_json(ROOT / "sign-price.json", dict(seconds=clock() - start, rows=rows))


if __name__ == "__main__":
    run()

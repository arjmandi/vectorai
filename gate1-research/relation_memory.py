"""How stale counts and an extra latent state change a fixed development packet."""

import hashlib
from time import perf_counter as clock

import numpy as np
import torch
from qa_report import draws, gain
from relation_assets import shared
from relation_blocks import collection
from relation_design import MENU, build
from relation_dev_report import entries
from relation_law import Flow
from relation_wire import tag
from surface_fit import ROOT
from surface_public import context, embeddings

from common import save_csv, save_json

LAWS = ("immediate", "fixed", "latent", "trust")
READERS = ("field", "one", "stack", "deep", "tied")


def trajectory(net, law, reader, steps=4):
    q0 = net.local
    x = torch.stack((q0, q0))
    speed = 0.5
    support = net.p0.clamp_min(1.0e-30).log()
    trust = torch.clamp(4 * (1 - q0.max(1).values[:, None]), max=1.0)

    def update(u):
        q, r = u
        frozen = q0 if law == "fixed" else (r if law == "latent" else q)
        bias = net.prior(frozen).clamp_min(1.0e-30).log()
        raw = bias + net.weight * net.message(q)
        if law == "trust":
            raw = support + trust * (raw - support)
        target = (net.like + raw).masked_fill(~net.valid, -torch.inf).softmax(-1)
        return torch.stack((target - q, speed * (q - r)))

    if reader == "one":
        return x[0] + (1.0 - np.exp(-3.0)) * update(x)[0]
    if reader != "field":
        k = {"stack": 4, "deep": 8, "tied": 16}[reader]
        rate = 1.0 if reader == "stack" else 3.0 / k
        for _ in range(k):
            x = x + rate * update(x)
        return x[0]
    dt = 3.0 / steps
    for _ in range(steps):
        a = update(x)
        b = update(x + dt / 2 * a)
        c = update(x + dt / 2 * b)
        d = update(x + dt * c)
        x = x + dt / 6 * (a + 2 * (b + c) + d)
    return x[0]


def trial(r, doc, bank):
    m, _, p, d, _, _, public = bank
    start = clock()
    t = context(m, embeddings(m)[doc.ids])
    prior = build(t, m, p, d, r["cap"])
    sel = r["outcomes"]["field"]
    w, _, pkt = prior["candidates"][sel["choice"]]
    wire = tag(w, "field")
    assert hashlib.sha256(wire).hexdigest() == sel["sha256"]
    ref = p["groups"][pkt["g"]]
    results = {}
    with torch.inference_mode():
        field = Flow(pkt, p, public)
        for law in LAWS:
            for reader in READERS:
                t = clock()
                q = trajectory(field, law, reader)
                assert q.min() >= -1.0e-6 and float((q.sum(1) - 1.0).abs().max()) < 1.0e-5
                y = ref[np.arange(len(ref)), q.argmax(1).numpy()]
                misses = np.flatnonzero(y != doc.ids)
                if law == "immediate" and reader == "field":
                    assert misses.tolist() == sel["sites"]
                results[law + "-" + reader] = dict(
                    errors=len(misses), sites=misses.tolist(), time_s=clock() - t
                )
    return dict(
        i=r["i"],
        uid=doc.uid,
        n=len(ref),
        cap=r["cap"],
        field=sel["sha256"],
        elapsed_s=clock() - start,
        results=results,
    )


def report(rows):
    summaries = []
    contrasts = []
    for cap in MENU:
        block = [r for r in rows if r["cap"] == cap]
        w = draws(np.arange(len(block)), cap + 62581)
        total = w @ np.array([r["n"] for r in block])
        stats = {}
        for name in block[0]["results"]:
            misses = np.array([r["results"][name]["errors"] for r in block])
            score = 100.0 * (1.0 - w @ misses / total)
            stats[name] = score
            summaries.append(
                dict(
                    cap=cap,
                    policy=name,
                    n=int(total[0]),
                    correct=int(total[0] - misses.sum()),
                    pct=score[0],
                    time_s=sum(r["results"][name]["time_s"] for r in block),
                )
            )
        for law in LAWS:
            for label, opponents in [
                ("fixed_input_direct", [x for x in stats if not x.endswith("-field")]),
                ("same_law", [law + "-" + r for r in READERS[1:]]),
                ("old", ["immediate-field"]),
            ]:
                values = gain(stats, law + "-field", opponents, 1, len(MENU) * len(LAWS) * 3)
                contrasts.append(dict(cap=cap, panel=label, **values))
    save_csv(ROOT / "relation-memory.csv", summaries)
    save_csv(ROOT / "relation-memory-checks.csv", contrasts)


def main():
    bank = shared()
    dev = collection(bank[1])[0]["dev"]
    rows = []
    for cap in MENU:
        for i, (r, doc) in enumerate(zip(entries(cap), dev, strict=True)):
            row = trial(r, doc, bank)
            rows.append(row)
            print(
                cap,
                i + 1,
                len(dev),
                round(row["elapsed_s"], 2),
                *[row["results"][law + "-field"]["errors"] for law in LAWS],
                flush=True,
            )
    save_json(ROOT / "relation-memory.json", rows)
    report(rows)


if __name__ == "__main__":
    main()

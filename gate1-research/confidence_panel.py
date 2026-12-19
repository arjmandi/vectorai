"""One record per selected geometry. Development follow-up on an already scrutinized example."""

import json
from time import perf_counter as clock

import numpy as np
from confidence_probe import loss_table, risk
from drop_data import align, split
from drop_pilot import capacity
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_isolate import worker
from turn_trial import bytecheck, compare
from turn_wire import initial, posterior, tag
from turn_write import prepare, shared, sq

from common import digest, save_json, verify

MODES = ("field", "row", "once", "fast")
RATE = 13


def fit(h, base, m, p, mode):
    elapsed = clock()
    trials = []
    for w, c, pkt in base["candidates"]:
        q, _ = posterior(pkt, p, mode)
        g = pkt["g"]
        penalty = risk(q, g, p, base["labels"])
        for soft in (False, True):
            x, idx = initial(g, p, q, embeddings(m), soft)
            sse = sq(context(m, x) - h)
            mismatch = float((idx != base["labels"]).mean())
            losses = loss_table(sse / base["energy"], mismatch, penalty)
            row = dict(losses=losses, penalty=penalty, sse=sse, rate=c, soft=soft)
            trials.append((tag(w, mode, soft), row))
    picked = {
        loss: min(range(len(trials)), key=lambda i: trials[i][1]["losses"][loss])
        for loss in trials[0][1]["losses"]
    }
    return trials, picked, clock() - elapsed


def trial(i, doc, bank, reader, reference, *, generate=prepare, study="confidence"):
    start = clock()
    m, tok, p, d, _, _ = bank
    folder = CACHE / study / str(i)
    folder.mkdir(parents=True, exist_ok=True)
    cap = capacity(len(doc.ids), RATE)
    h = context(m, embeddings(m)[doc.ids])
    base = generate(h, m, p, d, cap, RATE)
    records = {}
    for mode in MODES:
        trials, picks, dt = fit(h, base, m, p, mode)
        row = records[mode] = dict(
            selection=picks, fit_s=dt, options=[t[1] for t in trials], outcomes={}
        )
        for j in sorted(set(picks.values())):
            w, stat = trials[j]
            bytecheck(stat, cap)
            assert len(w) == cap
            name = folder / f"{mode}-{j}"
            name.write_bytes(w)
            row["outcomes"][str(j)] = dict(sha256=digest(name))
    item = align(tok, doc)
    teacher = reference["teacher"]
    assert doc.uid == reference["uid"]
    prompts = [r["question"] for r in item.question_rows]
    for mode, row in records.items():
        for key, data in row["outcomes"].items():
            w = verify(folder / f"{mode}-{key}", data["sha256"]).read_bytes()
            out = reader.ask(w, prompts)
            stats = compare(item, tok, h, out, teacher)
            assert np.isclose(
                stats["sse"], row["options"][int(key)]["sse"], rtol=1.0e-6, atol=1.0e-8
            )
            data.update(stats, read_s=float(out["read_s"]), peak=int(out["peak"]))
    result = dict(
        group=doc.group,
        i=i,
        n=len(doc.ids),
        uid=doc.uid,
        cap=cap,
        energy=base["energy"],
        rate=RATE,
        pre_s=base["pre_s"],
        teacher=teacher,
        records=records,
        elapsed_s=clock() - start,
    )
    save_json(ROOT / f"{study}-dev" / f"{i:02}.json", result)
    return result


def run(generate=prepare, study="confidence"):
    bank = shared()
    dev = split(bank[1])[0]["dev"]
    index = json.loads((ROOT / "drop-ceiling.json").read_text())
    with worker() as reader:
        for i, doc in enumerate(dev):
            r = trial(i, doc, bank, reader, index[i], generate=generate, study=study)
            print(
                i + 1,
                len(dev),
                round(r["elapsed_s"], 2),
                sum(len(x["outcomes"]) for x in r["records"].values()),
                flush=True,
            )


if __name__ == "__main__":
    run()

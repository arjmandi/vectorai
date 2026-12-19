"""Re-encode the exact alias and seen collections using the fixed protected rate rule."""

import hashlib
import json
import resource
import sys
from time import perf_counter as clock

import numpy as np
import reserve_fit
import reserve_wire as code
from window_alias import PREFIX, QUESTION, ROW, variants
from window_basis import truth
from window_check import assets
from window_data import ROOT, index, material
from window_encode import CACHE, Encoder, load
from window_head import infer
from window_isolate import worker
from window_model import features, run
from window_score import STORE, TOTAL, contrast, masks, metrics
from window_wire import METHODS, relabel
from window_write import CAP, target

from common import digest, save_json, verify
from interpreter import answer
from machine import attributes, words

DEST = ROOT / "reserve"
PACKETS = CACHE / "reserved"


def restore(client, path, packet, header):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(packet)
    receipt = digest(path)
    blob = verify(path, receipt).read_bytes()
    assert blob == packet and len(blob) == CAP and not any(blob[len(blob) - header["padding"] :])
    t = clock()
    r = client.request(blob)
    timing = dict(
        wall_s=clock() - t,
        read_s=float(r["read_s"]),
        solve_s=float(r["solve_s"]),
        reader_peak=int(r["reader_peak"]),
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return r, dict(**timing, sha256=receipt)


def pack(y, off, h, p, q):
    # This shared extraction also computes the original event sizes, charged as setup.
    t = clock()
    _, _, f, _, _, errors = target(y, h, p, off)
    blob, info = code.fit(f, off, q, CAP)
    return blob, dict(**info, adjusted=errors, fit_s=clock() - t)


def experiment(i, data, enc, models, client):
    h, p, q, nets = models
    case = {}
    if i != "dev":
        log = json.loads((STORE / f"{i:02}.json").read_text())
    for version in ("original", "edited"):
        lines, off, bench, pairs = material(data, i, version)
        if i == "dev":
            y, meta = load("dev", version)
        else:
            y = enc(lines)
            assert hashlib.sha256(y.tobytes()).hexdigest() == log[version]["target"]
        if version == "original":
            lines0, y0, base = lines, y, {}
        else:
            mask = masks(lines0, lines)
        wire, cost = pack(y, off, h, p, q)
        n = case[version] = dict(cost=cost, results={})
        true = truth(lines)
        labels = words.codes(lines, h)
        for m in METHODS:
            blob = relabel(wire, m)
            assert blob[32:] == wire[32:]
            r, entry = restore(client, PACKETS / str(i) / version / m, blob, cost)
            result, hit = metrics(r, y, lines, off, bench, pairs, labels, true, h)
            n["results"][m] = dict(**result, **entry)
            if version == "original":
                base[m] = (r["z"], hit)
            else:
                z0, a = base[m]
                n["results"][m]["fixed"] = contrast(y, r["z"], y0, z0, hit, a, mask)
            if m == "ode":
                x, o, c, _, label = code.initial(blob, q)
                inputs = features(x, o, c, label, h).astype(float)
                ref = (
                    x
                    + run(inputs, {k: v.astype(float) for k, v in nets[m].items()}, m, steps=32)
                    @ h["basis"].T
                )
                fr, wr = infer(ref, h)
                audit, hr = metrics(
                    dict(z=ref, fields=fr, slots=wr), y, lines, off, bench, pairs, labels, true, h
                )
                n["results"]["reference"] = dict(
                    **audit,
                    ref_error=float(np.linalg.norm(ref - r["z"]) / np.linalg.norm(ref)),
                    ref_facts=int((fr != r["fields"]).any(1).sum()),
                    ref_clauses=int((wr != r["slots"]).any(1).sum()),
                )
                if version == "original":
                    base["reference"] = (ref, hr)
                else:
                    z0, a = base["reference"]
                    n["results"]["reference"]["fixed"] = contrast(y, ref, y0, z0, hr, a, mask)
    return case


def aliases(data, enc, models, client):
    h, p, q, _ = models
    collection = json.loads((ROOT / "window-alias.json").read_text())
    table = {}
    for room, doc, off in variants(data):
        y = enc(doc)
        assert hashlib.sha256(y.tobytes()).hexdigest() == collection["variants"][room]["target_sha"]
        gt = attributes.typed(truth(doc))
        origin = answer(gt, QUESTION, PREFIX)
        wire, stats = pack(y, off, h, p, q)
        rows = table[room] = dict(target=doc[ROW], expected=origin.answer, cost=stats, results={})
        for m in ("ode", "mean", "stack", "point", "deep"):
            blob = relabel(wire, m)
            r, entry = restore(client, PACKETS / "alias" / room / m, blob, stats)
            f = attributes.typed(r["fields"])
            a = answer(f, QUESTION, PREFIX)
            rows["results"][m] = dict(
                **entry,
                answer=a.answer,
                rows=a.evidence,
                fact=list(f[ROW]),
                verified=a == origin and f[ROW] == gt[ROW],
            )
        print(
            room,
            stats["omitted"],
            stats["shortfall"],
            [r["verified"] for r in rows["results"].values()],
            flush=True,
        )
    save_json(ROOT / "reserve-alias.json", table)


def main():
    data = index()
    enc = Encoder()
    h, p, nets, _ = assets()
    q = {**p, **reserve_fit.weights()}
    models = h, p, q, nets
    start = clock()
    with worker(reserve=True) as client:
        if "pilot" in sys.argv:
            x = experiment("dev", data, enc, models, client)
            save_json(ROOT / "reserve-dev.json", x)
            print(x["original"]["results"]["ode"]["bench"], flush=True)
            aliases(data, enc, models, client)
            return
        assert (ROOT / "reserve-alias.json").is_file()
        for i in range(TOTAL):
            dest = DEST / f"{i:02}.json"
            if dest.exists():
                continue
            outcomes = experiment(i, data, enc, models, client)
            save_json(dest, outcomes)
            a, b = outcomes["original"], outcomes["edited"]
            print(
                i + 1,
                round(clock() - start, 1),
                a["cost"]["omitted"],
                a["cost"]["shortfall"],
                int(np.array(a["results"]["ode"]["bench"])[:, 1].sum()),
                int(np.array(b["results"]["ode"]["fixed"]["pairs"])[:, 1].sum()),
                flush=True,
            )


if __name__ == "__main__":
    main()

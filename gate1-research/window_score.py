"""Grade only after isolation. Preserve each collection and its complete cost and allocation."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from window_basis import truth
from window_check import assets
from window_data import ROOT, index, key, material, split_receipt
from window_encode import CACHE, SPLIT, WINDOW, Encoder
from window_head import infer, lift, project
from window_isolate import assets as public
from window_isolate import worker
from window_model import features, run
from window_wire import METHODS, initial
from window_write import CAP, propose

from common import digest, save_json, verify
from interpreter import answer
from machine import attributes, words

STORE = ROOT / "window"
PACKETS = CACHE / "packets"
RECEIPT = ROOT / "window-freeze.json"
TOTAL = 24
SPANS = (48, 112, 224)


def freeze():
    names = [
        "window.md",
        "window-split.json",
        "window-check.json",
        "window-train.json",
        "window-static.json",
        "window-cost.json",
        "window-basis.json",
    ]
    manifest = {n: digest(ROOT / n) for n in names}
    manifest.update({a.name: digest(a) for a in public()})
    if RECEIPT.exists():
        assert manifest == json.loads(RECEIPT.read_text())
    else:
        save_json(RECEIPT, manifest)


def check(facts, correct, qs, lines):
    trace = np.zeros((len(qs), 3), bool)
    failed = None
    for i, q in enumerate(qs):
        r = answer(facts, q.question, q.prefix)
        ok = r.answer == q.answer
        found = ok and set(r.evidence) == set(q.support)
        strict = found and all(correct[k] for k in q.support)
        trace[i] = (ok, strict, not bool(r.answer))
        if not strict and failed is None:
            failed = dict(
                question=q.question,
                expected=q.answer,
                actual=r.answer,
                expected_rows=q.support,
                observed_rows=r.evidence,
                source=[lines[k] for k in q.support],
                observed=[list(facts[k]) for k in r.evidence],
            )
    return trace, failed


def nested(slots, code, qs, verified):
    # At the same statement prefix require both matching words and original statement positions.
    def prepare(a):
        row, col = np.nonzero(a)
        end = np.r_[0, np.cumsum((a != 0).sum(1))]
        return np.column_stack((row, a[row, col])), end

    pred, b = prepare(slots)
    ref, e = prepare(code)
    indices = np.array([q.prefix for q in qs])
    out = []
    prev = np.ones(len(qs), bool)
    for n in SPANS:
        ok = (b[indices] >= n) & (e[indices] >= n)
        for i in np.flatnonzero(ok):
            j = indices[i]
            ok[i] = np.array_equal(pred[b[j] - n : b[j]], ref[e[j] - n : e[j]])
        assert not np.any(ok & ~prev)
        prev = ok
        out.append([int((e[indices] < n).sum()), int(ok.sum()), int((ok & verified).sum())])
    return out


def metrics(r, y, lines, off, qs, pairs, code, gt, h):
    f, w, z = r["fields"], r["slots"], r["z"]
    assert z.shape == y.shape
    fs = attributes.typed(f)
    good = (f == gt).all(1)
    wgood = (w == code).all(1)
    stats = dict(
        facts=int(good.sum()),
        clauses=int(wgood.sum()),
        rows=len(lines),
        denials=int((gt[:, 0] == 1).sum()),
        retained=int(((gt[:, 0] == 1) & good).sum()),
        inserted=int(((gt[:, 0] != 1) & (f[:, 0] == 1)).sum()),
        sse=float(np.sum((z - y) ** 2, dtype=float)),
        energy=float(np.sum(y * y, dtype=float)),
        center=float(np.sum((y - y.mean(0)) ** 2, dtype=float)),
    )
    if not wgood.all():
        j = int(np.flatnonzero(~wgood)[0])
        stats["word_failure"] = [j, lines[j], words.decode(w[j : j + 1], h)[0]]
    if qs:
        bench, failure = check(fs, good, qs, lines)
        stats["bench"] = bench.reshape(3, -1, 3).sum(1).tolist()
        stats["suffix"] = nested(w, code, qs, bench[:, 1])
        if failure:
            stats["failure"] = failure
    edits, miss = check(fs, good, pairs, lines)
    stats["side"] = edits.reshape(3, -1, 3).sum(1).tolist()
    if miss:
        stats["pair_failure"] = miss
    return stats, edits


def masks(first, second):
    same = np.array(first) == np.array(second)
    affected = np.logical_or.reduceat(~same, np.arange(0, len(same), WINDOW))
    neighbor = same & np.repeat(affected, WINDOW)[: len(same)]
    return dict(word_changed=~same, neighbor=neighbor, distant=same & ~neighbor)


def contrast(y, z, y0, z0, b, a, mask):
    delta = y - y0
    error = delta - (z - z0)
    out = {}
    for name, pick in mask.items():
        out[name] = dict(
            rows=int(pick.sum()),
            sse=float(np.sum(error[pick] ** 2, dtype=float)),
            energy=float(np.sum(delta[pick] ** 2, dtype=float)),
        )
    count = a & b
    out["pairs"] = count[:, :2].reshape(3, -1, 2).sum(1).tolist()
    return out


def reference(blob, h, p, net):
    x, off, conf, m, profile = initial(blob, p)
    assert m == "ode"
    if not conf.any():
        return x
    a = features(x, off, conf, profile, p).astype(float)
    ref = run(a, {k: v.astype(float) for k, v in net.items()}, "ode", steps=32)
    return x + ref @ p["basis"].T


def evaluate(i, data, encoder, assets, client):
    h, p, nets, bank = assets
    base = {}
    out = {}
    for v in ("original", "edited"):
        lines, off, q, pairs = material(data, i, v)
        assert len(q) == (960 if v == "original" else 0) and len(pairs) == 192
        t = clock()
        y = encoder(lines)
        seconds = clock() - t
        if v == "original":
            y0, lines0, pairs0 = y, lines, pairs
        else:
            assert len(lines) == len(lines0)
            for a, b in zip(pairs0, pairs, strict=True):
                assert a.question == b.question and a.prefix == b.prefix and a.answer != b.answer
            mask = masks(lines0, lines)
        code, gt = words.codes(lines, h), truth(lines)
        predictions = {}
        summary = out[v] = dict(
            source=key(lines),
            target=hashlib.sha256(y.tobytes()).hexdigest(),
            encoder_s=seconds,
            source_bytes=len(("\n".join(lines) + "\n").encode()),
            offsets=off,
            versions=len(pairs),
            results=predictions,
        )
        chosen = {}
        payload = {}
        orig = []
        for k, r in (("teacher", y), ("projection", lift(project(y, h), h))):
            fields, slots = infer(r, h)
            orig.append((k, dict(z=r, fields=fields, slots=slots), {}))

        def deployed(y=y, off=off, v=v, payload=payload):
            for method, blob, info in propose(y, off, h, p, nets, bank):
                target = PACKETS / f"{i:02}" / v / method
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(blob)
                info.update(
                    sha256=digest(target),
                    writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                packet = verify(target, info["sha256"]).read_bytes()
                assert packet == blob and len(packet) == CAP
                if "payload" in info:
                    profile = info["profile"]
                    assert payload.setdefault(profile, blob[32:]) == blob[32:]
                begin = clock()
                result = client.request(packet)
                info.update(
                    wall_s=clock() - begin,
                    read_s=float(result["read_s"]),
                    solve_s=float(result["solve_s"]),
                    reader_peak=int(result["reader_peak"]),
                )
                yield method, result, info
                if info["method"] == "ode" and info["selected"]:
                    z = reference(packet, h, p, nets["ode"])
                    g, s = infer(z, h)
                    extra = dict(
                        ref_error=float(np.linalg.norm(z - result["z"]) / np.linalg.norm(z)),
                        ref_facts=int((g != result["fields"]).any(1).sum()),
                        ref_clauses=int((s != result["slots"]).any(1).sum()),
                    )
                    yield "reference", dict(z=z, fields=g, slots=s), extra

        from itertools import chain

        for k, result, entry in chain(orig, deployed()):
            s, hit = metrics(result, y, lines, off, q, pairs, code, gt, h)
            if "geometry" in entry:
                np.testing.assert_allclose(s["sse"] / s["energy"], entry["geometry"], atol=1.0e-10)
            r = predictions[k] = dict(**s, **entry)
            names = [k]
            if entry.get("selected") and entry["method"] in METHODS:
                chosen[entry["method"]] = k
                names.append(entry["method"])
            for name in names:
                if v == "original":
                    base[name] = result["z"], hit
                else:
                    z0, a = base[name]
                    r["fixed" if name == k else "chosen"] = contrast(
                        y, result["z"], y0, z0, hit, a, mask
                    )
        assert set(chosen) == set(METHODS)
        summary["chosen"] = chosen
        if v == "original":
            origbench = predictions[chosen["ode"]]["bench"]
        else:
            evo = predictions[chosen["ode"]]
            direct = [r for k, r in predictions.items() if "method" in r and r["method"] != "ode"]
            print(
                i,
                chosen["ode"],
                round(100 * np.sqrt(evo["sse"] / evo["energy"]), 3),
                round(min(100 * np.sqrt(r["sse"] / r["energy"]) for r in direct), 3),
                np.sum(np.array(origbench)[:, 1]),
                np.sum(np.array(evo["chosen"]["pairs"])[:, 1]),
                flush=True,
            )
    return out


def main():
    freeze()
    data = index()
    assert split_receipt(data) == json.loads(SPLIT.read_text())
    encoder = Encoder()
    weights = assets()
    start = clock()
    with worker() as client:
        for i in range(TOTAL):
            dest = STORE / f"{i:02}.json"
            if dest.exists():
                continue
            outcomes = evaluate(i, data, encoder, weights, client)
            save_json(dest, outcomes)
            print("done", i + 1, TOTAL, round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()

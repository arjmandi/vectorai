"""Paired source-level factor experiment. No updates based on scores."""

import hashlib
import json
import sys
from contextlib import ExitStack

import numpy as np
import scene_codec as sc
from factor_lab import CAP, ROOT, clock, fc, heads, isolated, persist, write_factor
from first import bounds
from panel import LENGTHS, SOURCES, TMP, docs
from product import PRIOR, train
from train_scene import extract

import innovation as ic
from common import digest, save_json, verify
from innovation_fit import inspect, package
from innovation_run import OPTIONS
from interaction_gap import gains, linear_response
from machine import attributes, observations, words
from phase_data import Fixture
from phase_fit import encode
from phase_isolate import worker
from phase_score import compare, observe, oracle

METHODS = (
    "factor_ode",
    "factor_linear",
    "factor_direct",
    "local_ode",
    "local_linear",
    "local_direct",
    "period",
    "tree_0",
    "tree_1",
    "product",
    "product_ode",
    "product_direct",
)
DIRECT = tuple(m for m in METHODS if not m.endswith("_ode"))
DEST = ROOT / "held"
RECORDS = ROOT / "tmp" / "packets"


def write(method, y, head, word, model):
    group, _, family = method.partition("_")
    if group == "factor":
        return write_factor(y, head, word, family)
    if group == "local":
        loss, name, b = inspect(y, head, word, CAP, "meaning", OPTIONS)
        packet, info = package(y, b, family, CAP, "meaning")
        r = b.r + b.k
        return packet, dict(
            header=32,
            layout=name,
            loss=loss,
            indices=2 * b.r,
            scales=2 * r,
            coefficients=12 * r,
            padding=CAP - 32 - 2 * b.r - 14 * r - info["support_bytes"],
            **info,
        )
    if group == "product":
        return sc.encode(*extract(y, head, model), CAP, {"": 0, "ode": 1, "direct": 2}[family])
    fields = attributes.infer(y, head)[0]
    packet, info = encode(y, method, CAP, None, fields)
    return packet, dict(header=32, payload=info["used"] - 32, padding=CAP - info["used"])


def audit(wire, method, y, t, head, word, r):
    result = {}
    if method == "factor_ode":
        g, ids, coef, f = fc.read(wire)

        def project(x):
            return g.expand(ids, g.analyze(x)[ids])

        c = g.expand(ids, coef)
        before = g.expand(ids, g.fit(y, ids, f))
        ref = fc.solve(wire, reference=True)
        from spectral import endpoint

        result.update(unrounded=gains(y, endpoint(before, f), project))
    else:
        b, coef, f = ic.read(wire)
        project = b.project
        c = b.expand(coef)
        before = b.expand(b.fit(y, f))
        ref = ic.solve(wire, reference=True)[0]
    result.update(
        before=bounds(before, y, t),
        after=bounds(c, y, t),
        finite=gains(y, r["z"], project),
        slope=float(2 * np.sum((y - project(y)) * linear_response(y, project))),
    )
    result.update(check(ref, r, t, head, word))
    return result


def check(ref, r, t, head, word):
    exact = oracle(ref, head, word)
    return dict(
        reference_relative=float(np.linalg.norm(ref - r["z"]) / np.linalg.norm(ref)),
        reference_fact_changes=int((exact["fields"] != r["fields"]).any(1).sum()),
        reference_clause_changes=int((exact["slots"] != r["slots"]).any(1).sum()),
        reference_strict=observe(exact, t)[0]["strict"],
    )


def grade(d, y, head, word, model, clients, cache, methods=METHODS):
    t = observations.prepare(d, word)
    out = {}
    for m in (*methods, "teacher"):
        if m == "teacher":
            r = oracle(y, head, word)
            info = dict(bytes=0, fit_s=0)
        else:
            dest = RECORDS / d.key / m
            start = clock()
            wire, meta = write(m, y, head, word, model)
            info = persist(dest, wire, meta, start)
            wire = verify(dest, info["sha256"]).read_bytes()
            assert not any(wire[CAP - info["padding"] :])
            client = clients[m if m.startswith("tree") else m.split("_")[0]]
            r = client.request(wire)
            assert y.shape == r["z"].shape and np.isfinite(r["z"]).all()
        tick = clock()
        stats, pred = observe(r, t)
        grade_s = clock() - tick
        for k, a, _b, _count, exact in observations.suffixes(t, r["slots"]):
            stats[f"span{k}"] = int((exact & pred.verified & (a == k)).sum())
            stats[f"eligible{k}"] = int((a == k).sum())
        if d.order == "structured":
            cache[m] = pred
        if d.order in ("edit42", "reworded"):
            mask = np.repeat(d.edits, 6) if d.order == "edit42" else np.ones(len(pred.values), bool)
            stats["pairs"] = compare(cache[m], pred, mask)
            if d.order == "edit42":
                stats["unchanged"] = compare(cache[m], pred, ~mask)
        failure = np.flatnonzero((r["slots"] != t.slots).any(1))
        if len(failure):
            i = int(failure[0])
            stats["failure"] = [i, d.sentences()[i], words.decode(r["slots"][[i]], word)[0]]
        out[m] = dict(
            **info,
            **stats,
            read_s=float(r["read_s"]),
            solve_s=float(r["solve_s"]),
            grade_s=grade_s,
            reader_peak=int(r.get("reader_peak", 0)),
            sse=float(np.sum((y - r["z"]) ** 2)),
            energy=float(np.sum(y**2)),
            questions=len(t.questions),
            positions=len(y),
        )
        if m in ("local_ode", "factor_ode") and d.order in (
            "reordered",
            "structured",
            "independent",
            "edit42",
            "mixed",
        ):
            out[m]["audit"] = audit(wire, m, y, t, head, word, r)
        if m == "product_ode" and d.index == SOURCES[0]:
            out[m]["audit"] = check(sc.solve(wire, model, True), r, t, head, word)
    return out


def run(indices):
    head, w = heads()
    start = clock()
    model = train(24)
    if not PRIOR.exists():
        np.savez(PRIOR, **model)
    with np.load(PRIOR) as saved:
        assert all(np.array_equal(saved[k], v) for k, v in model.items())
    if not (ROOT / "model.json").exists():
        save_json(
            ROOT / "model.json",
            dict(sha256=digest(PRIOR), bytes=PRIOR.stat().st_size, training_s=clock() - start),
        )
    manifest = json.loads((ROOT / "inputs.json").read_text())["sources"]
    with ExitStack() as stack:
        clients = {k: stack.enter_context(worker(k)) for k in ("period", "tree_0", "tree_1")}
        clients["factor"] = stack.enter_context(isolated("factor_code"))
        clients["local"] = stack.enter_context(isolated("innovation"))
        clients["product"] = stack.enter_context(isolated("scene_codec", PRIOR))
        for index in indices:
            cache = {}
            for d in docs(index):
                file = DEST / (d.key + ".json")
                if file.exists() and d.order != "structured":
                    continue
                raw = ("\n".join(d.sentences()) + "\n").encode()
                assert hashlib.sha256(raw).hexdigest() == manifest[d.key]["source"]
                y = np.load(verify(TMP / (d.key + ".npy"), manifest[d.key]["sha256"]))
                results = grade(d, y, head, w, model, clients, cache)
                if d.order == "independent":
                    for n in LENGTHS[:-1]:
                        short = Fixture(index, d.order, n, d.parts[:n], d.edits[:n])
                        save_json(
                            DEST / (short.key + ".json"),
                            grade(short, y[: 9 * n], head, w, model, clients, cache, ("product",)),
                        )
                save_json(file, results)
                print(d.key, "complete", round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    run(tuple(map(int, sys.argv[1:])) or SOURCES)

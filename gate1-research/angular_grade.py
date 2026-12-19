"""On the two seen inputs, let each reader choose offset and lift without prompts."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
import relation_wire
from angular_bias import angular, inputs
from angular_wire import read, tag, write
from drop_data import align
from public_worker import worker
from relation_assets import shared
from relation_blocks import collection
from relation_law import posterior
from relation_order import shortest
from relation_trial import grade_sample, names
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_trial import bytecheck, compare
from turn_wire import initial
from turn_write import sq

from common import digest, save_json, verify

MODES = ("field", "stack", "frozen", "tied", "prior", "single")
MODULES = ("angular_planes", "angular_wire", "angular_reader")


def choose(h, m, p, public, method, candidates, labels, pre):
    start = clock()
    energy = sq(h - h.mean(0, dtype="f8"))
    options = []
    for w, c, pkt in candidates:
        q, calls = posterior(pkt, p, public, method)
        for soft in (False, True):
            x, idx = initial(pkt["g"], p, q, embeddings(m), soft)
            error = sq(context(m, x) - h)
            mismatch = int((idx != labels).sum())
            loss = error / max(1e-10, energy) + mismatch / len(h)
            info = dict(
                loss=loss, sse=error, mismatch=mismatch, shift=pkt["shift"], soft=soft, calls=calls
            )
            options.append((tag(w, method, soft), c, info))
    i = min(range(len(options)), key=lambda i: options[i][2]["loss"])
    w, c, sel = options[i]
    elapsed = clock() - start
    return w, dict(
        index=i,
        rate=c,
        **sel,
        pre_s=pre,
        fit_s=elapsed,
        write_s=elapsed + pre,
        choices=[o[2] for o in options],
    )


def writer(h, bank, cap, cfg):
    m, _, p, d, _, _, public = bank
    t = clock()
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    region = shortest(g, p)
    candidates = []
    for shift in (0, 384, 768):
        w, c = write(p, g, x, cap, region=region, shift=shift, **cfg)
        pkt = read(w, p)
        np.testing.assert_array_equal(g, pkt["g"])
        candidates.append((w, c, pkt))
    pre = clock() - t
    return {k: choose(h, m, p, public, k, candidates, labels, pre) for k in MODES}


def trial(i, cap, bank, raw, proc):
    start = clock()
    m, tok, p, *_ = bank
    h = context(m, embeddings(m)[raw.ids])
    encoded = clock() - start
    path, folder = names("dev", i, cap)
    receipt = json.loads(path.read_text())
    assert (
        receipt["uid"] == raw.uid and receipt["target"] == hashlib.sha256(h.tobytes()).hexdigest()
    )
    prior = receipt["outcomes"]["field"]
    original = relation_wire.read(verify(folder / "field", prior["sha256"]).read_bytes(), p)
    cfg = {k: original[k] for k in ("level", "gain", "slope", "profile")}
    dest = CACHE / "angular-packets" / str(cap)
    dest.mkdir(parents=True, exist_ok=True)
    outcomes = {}
    for method, (w, c) in writer(h, bank, cap, cfg).items():
        bytecheck(c, cap)
        assert len(w) == cap
        (dest / method).write_bytes(w)
        outcomes[method] = dict(write=c, sha256=digest(dest / method))
    doc = align(tok, raw)
    prompts = [z["question"] for z in doc.question_rows]
    teacher = receipt["teacher"]
    for k, entry in outcomes.items():
        w = verify(dest / k, entry["sha256"]).read_bytes()
        t = clock()
        out = proc.ask(w, prompts)
        wall = clock() - t
        stats = compare(doc, tok, h, out, teacher)
        assert np.isclose(entry["write"]["sse"], stats["sse"], atol=1.0e-6, rtol=1.0e-6)
        loc = slice(23, 27) if i else slice(971, 972)
        entry.update(stats)
        entry.update(grade_sample(doc, tok, out, teacher, stats))
        entry.update({k: float(out[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")})
        entry.update(
            wall_s=wall,
            calls=int(out["calls"]),
            peak=int(out["peak"]),
            peak_mlx=int(out["peak_mlx"]),
            target=decoded(tok, doc.ids[loc]),
            recovered=decoded(tok, out["ids"][loc]),
        )
        if i == 1:
            a, b = entry["trace"][1]["range"]
            entry["answer"] = decoded(tok, out["ids"][a:b])[:45]
        entry["rrse"] = float(100 * np.sqrt(stats["sse"] / receipt["center"]))
        print(
            i,
            cap,
            k,
            entry["write"]["shift"],
            entry["top1"],
            entry["verified"],
            round(entry["rrse"], 3),
            entry["recovered"],
            entry.get("answer", ""),
            flush=True,
        )
    result = dict(
        i=i,
        cap=cap,
        uid=doc.uid,
        cfg=cfg,
        n=len(h),
        source_bytes=receipt["source_bytes"],
        questions=len(prompts),
        center=receipt["center"],
        teacher_verified=teacher["verified"],
        outcomes=outcomes,
        teacher_source=digest(path),
        encoded_s=encoded,
        elapsed_s=clock() - start,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(ROOT / f"angular-grade-{cap}.json", result)


def main():
    bank = shared()
    docs = collection(bank[1])[0]["dev"]
    with worker(MODULES, "angular_reader") as proc:
        for i, cap in ((1, 1792), (0, 2048)):
            trial(i, cap, bank, docs[i], proc)


if __name__ == "__main__":
    main()

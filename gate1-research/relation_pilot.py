"""Original 2,048-byte diagnostic on the first development bundle only."""

import hashlib
import resource
from time import perf_counter as clock

import numpy as np
from drop_data import align
from relation_blocks import collection
from relation_isolate import worker
from relation_wire import read
from relation_write import choose, prepare
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_trial import bytecheck, ceiling, compare
from turn_wire import posterior
from turn_write import shared, sq

from common import digest, save_json, verify


def evidence(doc, tok, ids, scores, teacher):
    out = []
    for prompt, t, q in zip(doc.question_rows, teacher["trace"], scores["trace"], strict=True):
        assert prompt["qid"] == t["qid"] == q["qid"]
        if t["verified"] and not q["verified"] and len(out) < 3:
            out.append(
                dict(
                    qid=q["qid"],
                    required=decoded(tok, doc.ids[slice(*t["range"])])[:50],
                    restored=decoded(tok, ids[slice(*t["range"])])[:50],
                    proposed=decoded(tok, ids[slice(*q["range"])])[:50],
                )
            )
    return out


def describe(w, p, doc, y, method):
    pkt = read(w, p)
    g = pkt["g"]
    q, _ = posterior(pkt, p, "field" if method == "repeat" else method)
    truth = p["groups"][g] == doc.ids[:, None]
    mass = (q * truth).sum(1)
    rank = 1 + np.sum((q > mass[:, None]) & p["valid"][g], 1)
    sizes = np.bincount(g)[g]
    indep = posterior(pkt, p, "row")[0]
    index = p["groups"][g, indep.argmax(1)]
    err = np.flatnonzero(y != doc.ids)
    return dict(
        missing=int(np.sum(~truth.any(1))),
        errors=len(err),
        err_singleton=int((sizes[err] == 1).sum()),
        err_low_rank=int((rank[err] > 3).sum()),
        err_strong=int((q[err].max(1) > 0.99).sum()),
        mean_mass=float(mass.mean()),
        local_correct=int((index == doc.ids).sum()),
        singleton=int(np.sum(sizes == 1)),
        wrong_sites=err.tolist(),
        ranks=rank[err].tolist(),
        counts=sizes[err].tolist(),
    )


def main():
    t = clock()
    m, tok, p, d, _, _ = shared()
    raw = collection(tok)[0]["dev"][0]
    cap = 2048
    folder = CACHE / "relation-pilot"
    folder.mkdir(exist_ok=True, parents=True)
    clock0 = clock()
    h = context(m, embeddings(m)[raw.ids])
    encoded = clock() - clock0
    base = prepare(h, m, p, d, cap)
    records = {}
    for mode in ("repeat", "row", "once", "fast"):
        w, c = choose(h, m, p, mode, base)
        bytecheck(c, cap)
        assert len(w) == cap
        path = folder / mode
        path.write_bytes(w)
        records[mode] = dict(write=c, sha256=digest(path))
        print(mode, len(h), c["index"], c["mismatch"], c["rate"], flush=True)
    item = align(tok, raw)
    prompts = [r["question"] for r in item.question_rows]
    teacher = ceiling(item, h, m, tok, p, d, prompts)
    print("teacher", teacher["top1"], teacher["verified"], teacher["nq"], flush=True)
    with worker() as client:
        for mode, entry in records.items():
            w = verify(folder / mode, entry["sha256"]).read_bytes()
            out = client.ask(w, prompts)
            stats = compare(item, tok, h, out, teacher)
            assert np.isclose(stats["sse"], entry["write"]["sse"], rtol=1.0e-6, atol=1.0e-8)
            entry.update(
                stats,
                audit=describe(w, p, item, out["ids"], mode),
                failures=evidence(item, tok, out["ids"], stats, teacher),
            )
            entry.update({k: float(out[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")})
            entry.update(peak=int(out["peak"]), calls=int(out["calls"]))
            print(
                mode,
                stats["verified"],
                stats["top1"],
                stats["raw_48"],
                entry["failures"][:1],
                flush=True,
            )
    save_json(
        ROOT / "relation-pilot.json",
        dict(
            uid=raw.uid,
            n=len(h),
            nq=len(prompts),
            cap=cap,
            bytes=len(item.text.encode()),
            energy=sq(h),
            center=base["energy"],
            teacher=teacher,
            target=hashlib.sha256(h.tobytes()).hexdigest(),
            encoded_s=encoded,
            outcomes=records,
            elapsed_s=clock() - t,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

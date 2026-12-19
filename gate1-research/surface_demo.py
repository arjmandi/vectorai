"""One source and one edit. Grade only from separate processes reading verified records."""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
from pier_story import document
from qa_rate import combine
from qa_write import sq
from surface_field import Field
from surface_fit import CACHE, ROOT, checked, objects
from surface_grade import decoded, score
from surface_isolate import worker
from surface_observe import observe
from surface_public import context, embeddings
from surface_regions import load
from surface_wire import pack, tag, unpack

from common import digest, save_json, verify

TEMP = CACHE / "demo"
ARMS = ("field", "bp", "once", "row")
RATES = (2048, 1280)
VERSIONS = ("before", "after")


def write():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    TEMP.mkdir(parents=True, exist_ok=True)
    stats = {}
    for i, key in enumerate(VERSIONS):
        doc = document(tok, i)
        t = clock()
        h = context(m, embeddings(m)[doc.ids])
        encode = clock() - t
        file = TEMP / f"{key}.npy"
        np.save(file, h)
        t = clock()
        g, x = observe(h, m, p, d, temperature=4.0)
        base = clock() - t
        periods = stats[key] = dict(
            n=len(h),
            encode_s=encode,
            observe_s=base,
            energy=sq(h),
            state_file=digest(file),
            rates={},
        )
        for cap in RATES:
            trial = periods["rates"][str(cap)] = {}
            for arm in ARMS:
                start = clock()
                r = 0 if arm == "row" else 2
                wire, cost = pack(g, x, p, cap, r=r, mode=arm, slope=6.0)
                fit = base + clock() - start
                path = TEMP / f"{key}-{cap}-{arm}"
                path.write_bytes(wire)
                assert path.stat().st_size == cap
                packet = unpack(path.read_bytes(), p)
                f = Field(p, packet)
                z = f.endpoint()
                initial = f.selected(f.base)
                current = f.selected(z)
                trial[arm] = dict(
                    rate=cost,
                    sha256=digest(path),
                    fit_s=fit,
                    region_correct=int((p["groups"][g] == doc.ids[:, None]).any(1).sum()),
                    listed=int((f.ids == doc.ids[:, None]).any(1).sum()),
                    initial=int((initial == doc.ids).sum()),
                    mode_correct=int((current == doc.ids).sum()),
                )
                if arm == "field":
                    assert (
                        tag(wire, "bp", 6.0, False)
                        == pack(g, x, p, cap, r=2, mode="bp", slope=6.0)[0]
                    )
                    exact = Field(p, packet, dtype="f8")
                    ref = exact.endpoint(steps=64)
                    trial[arm]["audit"] = dict(
                        max_abs=float(np.max(np.abs(z - ref))),
                        relative=float(np.linalg.norm(z - ref) / np.linalg.norm(ref)),
                        changed=int((current != exact.selected(ref)).sum()),
                    )
                print(
                    key,
                    cap,
                    arm,
                    trial[arm]["region_correct"],
                    trial[arm]["initial"],
                    trial[arm]["mode_correct"],
                    flush=True,
                )
        periods["writer_peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_json(TEMP / "manifest.json", stats)


def read():
    tok = checked()
    stats = json.loads((TEMP / "manifest.json").read_text())
    with worker() as client:
        for i, key in enumerate(VERSIONS):
            doc = document(tok, i)
            group = stats[key]
            h = np.load(verify(TEMP / f"{key}.npy", group["state_file"]), allow_pickle=False)
            questions = [q["question"] for q in doc.question_rows]
            for cap in RATES:
                for arm in ARMS:
                    r = group["rates"][str(cap)][arm]
                    path = verify(TEMP / f"{key}-{cap}-{arm}", r["sha256"])
                    w = path.read_bytes()
                    assert len(w) == cap
                    start = clock()
                    got = client.ask(w, questions)
                    r["wall_s"] = clock() - start
                    ids = got["ids"]
                    r.update(score(doc, tok, ids, got["positions"]))
                    r["sse"] = sq(got["y"] - h)
                    r["error_pct"] = 100.0 * (r["sse"] / group["energy"]) ** 0.5
                    r.update(
                        {
                            k: got[k].item()
                            for k in ("calls", "solve_s", "read_s", "peak", "lex_s", "qa_s")
                        }
                    )
                    r["errors"] = [
                        dict(
                            i=int(a),
                            actual=decoded(tok, doc.ids[a : a + 1]),
                            predicted=decoded(tok, ids[a : a + 1]),
                        )
                        for a in np.flatnonzero(ids != doc.ids)
                    ]
                    for a, (lo, hi) in zip(r["trace"], got["positions"], strict=True):
                        a["answer"] = decoded(tok, ids[lo:hi])
                    print(
                        key,
                        cap,
                        arm,
                        round(r["error_pct"], 4),
                        r["top1"],
                        r["verified"],
                        r["raw_48"],
                        r["raw_112"],
                        r["raw_224"],
                        flush=True,
                    )
    save_json(ROOT / "surface-demo.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("write", "read"))
    args = parser.parse_args()
    (write if args.stage == "write" else read)()

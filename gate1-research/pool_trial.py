"""Development deployment. Preserve the minimum-bit success and the later failure."""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
from pier_story import document
from pool_features import prepare
from pool_isolate import worker
from pool_wire import features, pack_observations
from qa_rate import combine
from qa_write import sq
from surface_fit import CACHE, ROOT, checked, objects
from surface_grade import decoded, score
from surface_public import context, embeddings
from surface_regions import load

from common import digest, save_json, verify

TEMP = CACHE / "pool"
ARMS = ("field", "bp", "cover", "damped", "once", "individual")
TREATMENTS = (32, 64, 160)
VERSIONS = ("before", "after")
CAP = 1280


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
        g, x, u = prepare(h, m, p, d)
        base = clock() - t
        periods = stats[key] = dict(
            n=len(h),
            encode_s=encode,
            observe_s=base,
            energy=sq(h),
            state_file=digest(file),
            rates={},
        )
        for bits in TREATMENTS:
            trial = periods["rates"][str(bits)] = {}
            start = clock()
            data = features(g, x, u, d, p, CAP, bits)
            prefix = base + clock() - start
            for arm in ARMS:
                start = clock()
                kind = "separate" if arm == "individual" else "minimum"
                wire = pack_observations(data, p, kind, arm)
                fit = prefix + clock() - start
                path = TEMP / f"{key}-{bits}-{arm}"
                path.write_bytes(wire)
                assert path.stat().st_size == CAP
                trial[arm] = dict(rate=data["rate"], sha256=digest(path), fit_s=fit)
            print(key, bits, flush=True)
        periods["writer_peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_json(TEMP / "manifest.json", stats)


def read():
    tok = checked()
    stats = json.loads((TEMP / "manifest.json").read_text())
    pilot = json.loads((ROOT / "pool-pilot.json").read_text())
    with worker() as client:
        for i, key in enumerate(VERSIONS):
            doc = document(tok, i)
            group = stats[key]
            h = np.load(verify(TEMP / f"{key}.npy", group["state_file"]), allow_pickle=False)
            questions = [q["question"] for q in doc.question_rows]
            for bits in TREATMENTS:
                for arm in ARMS:
                    r = group["rates"][str(bits)][arm]
                    path = verify(TEMP / f"{key}-{bits}-{arm}", r["sha256"])
                    w = path.read_bytes()
                    assert len(w) == CAP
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
                            for k in (
                                "calls",
                                "solve_s",
                                "read_s",
                                "peak",
                                "lex_s",
                                "qa_s",
                                "prior_s",
                                "measure_s",
                            )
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
                    trial = pilot[key]["rates"][str(bits)]["kinds"][
                        "separate" if arm == "individual" else "minimum"
                    ]
                    if arm in ("field", "individual"):
                        assert r["sha256"] == trial["sha256"]
                    r["candidate_correct"] = trial["methods"][arm]["correct"]
                    print(
                        key,
                        bits,
                        arm,
                        round(r["error_pct"], 4),
                        r["top1"],
                        r["verified"],
                        r["raw_48"],
                        r["raw_112"],
                        r["raw_224"],
                        flush=True,
                    )
    save_json(ROOT / "pool-trial.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("write", "read"))
    args = parser.parse_args()
    (write if args.stage == "write" else read)()

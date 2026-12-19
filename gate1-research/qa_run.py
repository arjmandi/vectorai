"""One source at a time. Stop-safe restore and grade only after packet selection."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from qa_data import CACHE, MANIFEST, ROOT, cohorts, freeze
from qa_direct_fit import assets
from qa_encode import encode
from qa_head import inverse
from qa_isolate import worker
from qa_metrics import metrics, word_flags, zoom
from qa_pilot import objects
from qa_rate import combine
from qa_train import learned
from qa_write import ALL, FAMILIES, prepare, sq, write

from common import digest, save_json, verify

RATES = (2048, 1280)
PROBES = [(0, 2048), (14, 1536), (5, 1280)]
PACKETS = CACHE / "packets"
RECEIPT = ROOT / "qa-lock.json"
SCOPE = ("test", "transfer")
FIXED = (
    "qa-registered.md",
    "qa-split.json",
    "qa-static.json",
    "qa-regions.json",
    "qa-encoder.json",
    "qa-training.json",
)


def contract():
    code = [
        f"qa_{m}.py"
        for m in (
            "run",
            "head",
            "metrics",
            "data",
            "encode",
            "wire",
            "rate",
            "direct",
            "direct_fit",
            "flow",
            "conditional",
            "reader",
            "law",
            "isolate",
            "fit",
            "train",
            "write",
            "pilot",
            "report",
        )
    ]
    table = {k: digest(ROOT / k) for k in [*code, *FIXED]}
    return dict(files=table, rates=list(RATES), arms=list(ALL), cohorts=list(SCOPE))


def lock():
    expected = contract()
    if RECEIPT.exists():
        if expected != json.loads(RECEIPT.read_text()):
            raise ValueError("Frozen experiment changed")
    else:
        if any((ROOT / f"qa-{s}").exists() for s in SCOPE):
            raise FileExistsError("Cannot initialize the protocol after grading")
        save_json(RECEIPT, expected)
    return digest(RECEIPT)


def record_grade(doc, tok, flags, res, y, mu):
    ids, loc, z = res["ids"], res["positions"], res["y"]
    assert z.shape == y.shape and np.isfinite(z).all() and len(ids) == len(y)
    stats, trace = metrics(doc, tok, ids, loc, True)
    spans = zoom(doc, tok, flags, ids, loc, trace)
    return dict(**stats, **spans, sse=sq(z - y), center=sq(y - mu), trace=trace)


def grade_ceiling(doc, tok, flags, reader, questions, y, mu):
    start = clock()
    ids = reader.labels(inverse(y, reader.bank))
    coords = reader.coordinates(reader.vec[ids], questions)
    elapsed = clock() - start
    return dict(
        **record_grade(doc, tok, flags, dict(y=y, ids=ids, positions=coords), y, mu), read_s=elapsed
    )


def check_size(w, c, cap):
    r = c["rate"]
    bits = 8 * (r["header"] + r["padding"] + r.get("body", 0) + r.get("regions", 0))
    bits += r.get("signs", 0) + r.get("rounding", 0)
    assert bits == cap * 8 and len(w) == cap and not any(w[cap - r["padding"] :])


def names(scope, i, cap):
    key = f"{i:03}-{cap}"
    return ROOT / f"qa-{scope}" / (key + ".json"), PACKETS / scope / key


def verify_case(entry, folder):
    for method in ALL:
        r = entry["outcomes"][method]
        w = verify(folder / method, r["sha256"]).read_bytes()
        check_size(w, r["write"], entry["cap"])
        assert len(r["trace"]) == entry["questions"]
        assert sum(q["verified"] for q in r["trace"]) == r["verified"]
        if method in FAMILIES:
            assert np.isclose(r["sse"], r["write"]["sse"], rtol=1.0e-6, atol=1.0e-8)
            assert r["write"]["loss"] == min(r["write"]["choices"])
    assert entry["selected"] == min(
        [m for m in FAMILIES if m != "field"], key=lambda m: entry["outcomes"][m]["write"]["loss"]
    )


def passage(scope, i, cap, doc, client, models, receipt):
    model, reader, p, tok, laws, static, flags = models
    filepath, folder = names(scope, i, cap)
    if filepath.exists():
        obj = json.loads(filepath.read_text())
        assert obj["lock"] == receipt and obj["uid"] == doc.uid and obj["cap"] == cap
        verify_case(obj, folder)
        return None
    t = clock()
    y = encode(model, doc.ids)
    encoding = clock() - t
    folder.mkdir(exist_ok=True, parents=True)
    # The writer has a state matrix and the byte limit only. Questions are
    # not supplied until every candidate and selector decision is on disk.
    base = prepare(y, reader, p, cap)
    trials = {}
    for method in ALL:
        w, c = write(y, method, cap, reader, p, laws, static, base)
        check_size(w, c, cap)
        filepath_packet = folder / method
        filepath_packet.write_bytes(w)
        trials[method] = dict(sha256=digest(filepath_packet), write=c)
    best = min((m for m in FAMILIES if m != "field"), key=lambda m: trials[m]["write"]["loss"])
    questions = [q["question"] for q in doc.question_rows]
    mu = y.mean(0, dtype="f8")
    oracle = grade_ceiling(doc, tok, flags, reader, questions, y, mu)
    for method, save in trials.items():
        w = verify(folder / method, save["sha256"]).read_bytes()
        start = clock()
        result = client.ask(w, questions)
        wall = clock() - start
        row = record_grade(doc, tok, flags, result, y, mu)
        row.update(
            peak=int(result["peak"]),
            calls=int(result["calls"]),
            wall_s=wall,
            **{k: float(result[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")},
        )
        save.update(row)
    data = dict(
        scope=scope,
        i=i,
        group=doc.group,
        uid=doc.uid,
        lock=receipt,
        cap=cap,
        energy=sq(y),
        questions=len(questions),
        target=hashlib.sha256(y.tobytes()).hexdigest(),
        source_bytes=len(doc.text.encode()),
        rows=len(y),
        encode_s=encoding,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_s=clock() - t,
        selected=best,
        outcomes=trials,
        teacher=oracle,
    )
    verify_case(data, folder)
    save_json(filepath, data)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["dev", "freeze", *SCOPE])
    parser.add_argument("--cap", type=int, choices=RATES)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.scope == "freeze":
        print(lock())
        return
    scope = args.scope
    if scope != "dev" and not RECEIPT.is_file():
        raise ValueError("Freeze the complete experiment first")
    receipt = lock() if scope != "dev" else "development"
    m, reader, p, tok = objects()
    p = combine(p)
    samples = cohorts(tok, True)
    assert freeze(samples) == digest(MANIFEST)
    if scope != "dev":
        ids = range(len(samples[scope]))[args.start : args.stop]
        cases = [(i, cap) for cap in RATES if not args.cap or cap == args.cap for i in ids]
    else:
        cases = PROBES[args.start : args.stop]
    start = clock()
    models = m, reader, p, tok, learned(), assets(), word_flags(tok)
    with worker() as client:
        for j, (i, cap) in enumerate(cases, 1):
            entry = passage(scope, i, cap, samples[scope][i], client, models, receipt)
            if entry is not None:
                # Do not use partial held quality to make decisions.
                print(
                    scope,
                    j,
                    len(cases),
                    i,
                    cap,
                    round(entry["elapsed_s"], 1),
                    round(clock() - start, 1),
                    flush=True,
                )
                if scope == "dev":
                    for k, r in entry["outcomes"].items():
                        print(
                            k,
                            r["top1"],
                            r["verified"],
                            round(100 * np.sqrt(r["sse"] / entry["energy"]), 5),
                            flush=True,
                        )
    print("checked", len(cases), round(clock() - start, 1), flush=True)


if __name__ == "__main__":
    main()

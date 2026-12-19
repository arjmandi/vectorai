"""One complete date-swap demo with a fixed, hard contextual lift from paid observations."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from angular_grade import MODULES
from angular_wire import tag
from counter_data import split
from counter_packets import filename
from counter_screen import RATES
from drop_data import align
from public_worker import worker
from relation_assets import shared
from relation_trial import bundle, grade_sample, teacher
from relative_pilot import MODES
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_trial import compare
from turn_write import sq

from common import digest, save_json, verify

PILOT = CACHE / "counter-pilot"
SIDES = ("before", "after")


def measure(doc, tok, h, info, out, ref, wall):
    grade = compare(doc, tok, h, out, ref)
    grade.update(grade_sample(doc, tok, out, ref, grade))
    grade.update({k: float(out[k]) for k in ("solve_s", "read_s", "qa_s", "lex_s")})
    grade.update(
        peak=int(out["peak"]),
        peak_mlx=int(out["peak_mlx"]),
        calls=int(out["calls"]),
        wall_s=wall,
        rrse=100 * float(np.sqrt(grade["sse"] / sq(h - h.mean(0, dtype="f8")))),
    )
    grade["edits"] = [int(out["ids"][i] == doc.ids[i]) for i in info["positions"]]
    grade["names"] = [decoded(tok, out["ids"][i : i + 1])[:20] for i in info["positions"]]
    for j, (a, b) in enumerate(zip(doc.ids, out["ids"], strict=True)):
        if a != b:
            grade["piece_example"] = dict(
                i=j,
                truth=decoded(tok, doc.ids[j : j + 1])[:25],
                read=decoded(tok, out["ids"][j : j + 1])[:25],
            )
            break
    return grade


def paired(a, b):
    trace = list(zip(a["trace"], b["trace"], strict=True))
    assert all(x["qid"] == y["qid"] for x, y in trace)
    return dict(
        both=sum(x["verified"] * y["verified"] for x, y in trace),
        views=[sum(x["levels"][j] * y["levels"][j] for x, y in trace) for j in range(3)],
    )


def one(i, cap, docs, info, assets, client):
    m, tok, *_ = assets
    start = clock()
    receipt = json.loads((ROOT / "counter-screen.json").read_text())
    row = next(z for z in receipt["records"] if z["i"] == i and z["cap"] == cap)
    # A common body was generated independently on each side before any question was read.
    results = {}
    for side in SIDES:
        folder = PILOT / str(cap) / side
        folder.mkdir(parents=True, exist_ok=True)
        w = verify(filename(i, cap, side), row[side]["digest"]).read_bytes()
        arm = {}
        for method in MODES:
            target = folder / method
            target.write_bytes(tag(w, method, False))
            assert target.stat().st_size == cap
            arm[method] = dict(sha256=digest(target))
        results[side] = dict(outcomes=arm, rate=row[side]["rate"])
    for side, raw in zip(SIDES, docs, strict=True):
        side_data = results[side]
        t = clock()
        h = context(m, embeddings(m)[raw.ids])
        side_data["encoded_s"] = clock() - t
        side_data["center"] = sq(h - h.mean(0, dtype="f8"))
        doc = align(tok, raw)
        prompts = [q["question"] for q in doc.question_rows]
        ref = teacher(doc, h, assets, prompts)
        side_data["teacher"] = ref
        for method, item in side_data["outcomes"].items():
            w = verify(PILOT / str(cap) / side / method, item["sha256"]).read_bytes()
            t = clock()
            pred = client.ask(w, prompts)
            item.update(measure(doc, tok, h, info, pred, ref, clock() - t))
            print(cap, side, method, item["top1"], item["verified"], item["raw_48"], flush=True)
    stats = {}
    for method in ("teacher", *MODES):
        a, b = [
            r["teacher"] if method == "teacher" else r["outcomes"][method] for r in results.values()
        ]
        stats[method] = dict(
            **paired(a, b),
            verified=a["verified"] + b["verified"],
            correct=a["top1"] + b["top1"],
            rrse=100
            * float(np.sqrt((a["sse"] + b["sse"]) / sum(r["center"] for r in results.values()))),
        )
    report = dict(
        cap=cap,
        i=i,
        n=info["n"],
        questions=info["queries"],
        stats=stats,
        sides=results,
        elapsed_s=clock() - start,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        writer_peak_mlx=assets[-1].peak(),
    )
    save_json(ROOT / f"counter-pilot-{cap}.json", report)


def main():
    assets = bundle(shared())
    docs, spec = split(assets[1])
    with worker(MODULES, "angular_reader") as client:
        for cap in RATES:
            one(0, cap, docs["dev"][0], spec["dev"]["rows"][0], assets, client)


if __name__ == "__main__":
    main()

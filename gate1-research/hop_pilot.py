"""One complete composition example. Only the packet and question text enter the reader."""

import gc
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from hop_grade import prompts, result, support
from hop_packet import ARMS, CAP, FOLDER, SPEC
from hop_split import SPLIT, take
from public_worker import worker
from surface_fit import MODEL, ROOT, checked
from surface_public import context, embeddings, load
from turn_trial import bytecheck
from turn_write import sq

from common import save_json, verify

MODULES = (
    "angular_planes",
    "angular_wire",
    "counter_reader",
    "polarity_wire",
    "modifier_wire",
    "schedule_law",
    "cavity_law",
    "cavity_wire",
    "text_constraint",
    "string_wire",
    "hop_prompts",
    "hop_reader",
)


def target(ids):
    m = load(MODEL)
    return context(m, embeddings(m)[ids])


def measure(actual, raw, doc, tok, pkt, c):
    words = prompts(doc)
    t = clock()
    res = c.ask(pkt, words)
    wall = clock() - t
    if actual.shape != res["y"].shape or not np.isfinite(res["y"]).all():
        raise ValueError("Invalid lift")
    ids = res["ids"]
    truth = support(tok, raw, doc)
    score = result(tok, raw, ids, res["positions"], truth)
    first = res["first"]
    if len(first):
        score.update(first=int((first == raw).sum()), lift_change=int((first != ids).sum()))
    else:
        score.update(first=-1, lift_change=-1)
    return dict(
        **score,
        sse=sq(actual - res["y"]),
        wall_s=wall,
        **{k: float(res[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")},
        **{k: int(res[k]) for k in ("peak", "calls", "feasible")},
    )


def main():
    start = clock()
    tok = checked()
    info, doc, raw = next(take(tok, json.loads(SPLIT.read_text()), "dev"))
    saved = json.loads(SPEC.read_text())
    if info != saved["source"] or len(saved["packets"]) != len(ARMS):
        raise ValueError("Record list mismatch")
    h = target(raw)
    if hashlib.sha256(h.tobytes()).hexdigest() != saved["target"]:
        raise ValueError("Invalid target")
    gc.collect()
    table = {}
    with worker(MODULES, "hop_reader") as c:
        for j, k in enumerate(ARMS, 1):
            t = saved["packets"][k]
            bytecheck(t, CAP)
            buf = verify(FOLDER / k, t["sha256"]).read_bytes()
            if len(buf) != CAP:
                raise ValueError("Budget changed")
            stats = measure(h, raw, doc, tok, buf, c)
            table[k] = stats
            print(
                j,
                len(ARMS),
                k,
                stats["correct"],
                stats["original"],
                stats["steps"],
                stats["supports"],
                round(100 * np.sqrt(stats["sse"] / saved["center"]), 3),
                round(clock() - start, 1),
                flush=True,
            )
    save_json(
        ROOT / "hop-pilot.json",
        dict(
            source=info,
            table=table,
            cap=CAP,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

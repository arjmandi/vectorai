"""Change only region grouping and the common lexical readout, at fixed bytes."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import qa_isolate
import qa_rate
from bias_model import corrected, labels
from pier_story import HERE, document
from qa_data import CACHE
from qa_encode import encode
from qa_head import inverse
from qa_metrics import word_flags
from qa_pilot import objects
from qa_run import check_size, record_grade
from qa_train import learned
from qa_wire import measure, observe, vote
from qa_write import PROFILES, sq, write

from common import digest, save_json, verify

CAP = 2048
METHODS = ("once", "field", "local", "iter16", "stack")


def isolate():
    """Install a different public output map in a fresh copy of the isolated process."""
    qa_isolate.MODULES = (*qa_isolate.MODULES, "bias_model")
    qa_isolate.CMD = (
        'import sys;sys.path.insert(0,".");import qa_reader,bias_model;'
        "qa_reader.predict=bias_model.predict;qa_reader.main()"
    )
    return qa_isolate.worker()


def prepare(h, reader, p, cap):
    start = clock()
    x = observe(h, p)
    u = corrected(h, reader, p, beta=32.0, alpha=0.25)
    g = vote(u, p)
    bits = measure(x, g, p) >= 0.0
    target = reader.labels(inverse(h, p))
    energy = sq(h)
    setup = clock() - start
    choices = []
    for profile in PROFILES:
        stamp = clock()
        packet, rate = qa_rate.encode(g, bits, p, profile=profile, cap=cap)
        choices.append((packet, rate, profile, clock() - stamp))
    return target, energy, choices, setup


def run(i, key, models, client):
    m, reader, p, tok, laws, flags = models
    d = document(tok, i)
    t = clock()
    h = encode(m, d.ids)
    written = dict(pieces=len(h), encode_s=clock() - t, energy=sq(h), cap=CAP)
    path = CACHE / "bias" / key
    path.mkdir(exist_ok=True, parents=True)
    base = prepare(h, reader, p, CAP)
    packets = {}
    for method in METHODS:
        w, r = write(h, method, CAP, reader, p, laws, None, base)
        check_size(w, r, CAP)
        (path / method).write_bytes(w)
        packets[method] = dict(sha256=digest(path / method), write=r)
    written["writer_peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    written["teacher_top1"] = int((labels(h, reader, p) == d.ids).sum())
    queries = [q["question"] for q in d.question_rows]
    for method, r in packets.items():
        w = verify(path / method, r["sha256"]).read_bytes()
        start = clock()
        result = client.ask(w, queries)
        r["wall_s"] = clock() - start
        result.update(
            {k: v.item() for k, v in result.items() if isinstance(v, np.ndarray) and v.ndim == 0}
        )
        r.update(record_grade(d, tok, flags, result, h, h.mean(0)))
        assert np.isclose(r["sse"], r["write"]["sse"], rtol=1.0e-6, atol=1.0e-8)
        r["base_top1"] = int((result["baseline"] == d.ids).sum())
        r["gone"] = {k: tok.id_to_token(int(result[k][215])) for k in ("baseline", "ids")}
        r["wrong"] = [
            dict(
                position=int(j),
                actual=tok.id_to_token(int(d.ids[j])),
                predicted=tok.id_to_token(int(result["ids"][j])),
            )
            for j in np.flatnonzero(result["ids"] != d.ids)
        ]
        r.update(
            {
                k: result[k]
                for k in ("solve_s", "read_s", "peak", "lex_s", "qa_s", "extra_check_s", "calls")
            }
        )
        print(
            key,
            method,
            round(r["sse"], 4),
            r["base_top1"],
            r["top1"],
            r["verified"],
            r["zoom_224"],
            r["gone"],
            flush=True,
        )
    written["methods"] = packets
    json.dumps(written)
    return written


def main():
    m, reader, p, tok = objects()
    models = m, reader, qa_rate.combine(p), tok, learned(), word_flags(tok)
    with isolate() as client:
        records = {key: run(i, key, models, client) for i, key in enumerate(("before", "after"))}
    save_json(HERE / "bias-trial.json", records)


if __name__ == "__main__":
    main()

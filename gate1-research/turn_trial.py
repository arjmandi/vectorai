"""One source and rate per receipt. Reader sees its record and fresh prompts only."""

import hashlib
import resource
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from drop_data import align, split
from drop_grade import grade
from drop_pilot import capacity
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from turn_isolate import worker
from turn_write import METHODS, MODES, shared, sq, writer

from common import digest, save_json, verify

PACKETS = CACHE / "turn-packets"
DEV = ((0, 12), (1, 13), (4, 16), (7, 12))


def bytecheck(info, cap):
    r = info["rate"]
    bits = 8 * sum(r.get(k, 0) for k in ("body", "regions", "header", "padding"))
    assert r["header"] == 32 and r["padding"] >= 0
    assert bits + r.get("signs", 0) + r.get("rounding", 0) == cap * 8


def compare(doc, tok, h, out, teacher=None):
    ids, coords, z = out["ids"], out["positions"], out["y"]
    assert z.shape == h.shape and np.isfinite(z).all() and len(ids) == len(h)
    result = grade(doc, tok, ids, coords)
    idx = out["first"]
    if len(idx):
        result["initial_correct"] = int((idx == doc.ids).sum())
    result["sse"] = sq(z - h)
    if teacher is not None:
        mask = np.asarray([a["verified"] for a in teacher["trace"]], bool)
        now = np.asarray([a["verified"] for a in result["trace"]], bool)
        result.update(
            preserved=int((now & mask).sum()),
            gained=int((now & ~mask).sum()),
            lost=int((~now & mask).sum()),
        )
    result["examples"] = [
        dict(
            i=int(i),
            target=decoded(tok, doc.ids[i : i + 1])[:40],
            got=decoded(tok, ids[i : i + 1])[:40],
        )
        for i in np.flatnonzero(ids != doc.ids)[:2]
    ]
    return result


def ceiling(doc, h, m, tok, p, d, questions):
    start = clock()
    u, _, _ = project(h, m, p, d)
    ids = nearest(u, d)
    loc = spans(m, tok, ids, questions)
    out = compare(doc, tok, h, dict(ids=ids, positions=loc, y=h, first=ids))
    out["read_s"] = clock() - start
    return out


def names(scope, i, b):
    name = f"{i:03}-{b}"
    return ROOT / f"turn-{scope}" / (name + ".json"), PACKETS / scope / name


def check(r, folder=None):
    cap = r["cap"]
    assert cap == capacity(r["n"], r["bits"])
    assert set(r["outcomes"]) == set(MODES)
    for k, item in r["outcomes"].items():
        c = item["write"]
        bytecheck(c, cap)
        if folder is not None:
            w = verify(Path(folder) / k, item["sha256"]).read_bytes()
            assert len(w) == cap and not any(w[cap - c["rate"]["padding"] :])
        assert np.isclose(item["sse"], c["sse"], rtol=1.0e-6, atol=1.0e-8)
        assert len(item["trace"]) == item["nq"] == r["questions"]
        assert item["verified"] == sum(q["verified"] for q in item["trace"])
        assert item["preserved"] + item["lost"] == r["teacher"]["verified"]
        assert item["verified"] == item["preserved"] + item["gained"]
        for j, level in enumerate((48, 112, 224)):
            assert item[f"raw_{level}"] == sum(q["levels"][j] for q in item["trace"])
        if k in METHODS:
            assert c["loss"] == min(c["choices"]) == c["choices"][c["index"]]
    assert r["selected"] == min(
        (k for k in METHODS if k not in ("field", "euler")),
        key=lambda k: r["outcomes"][k]["write"]["loss"],
    )


def measure(i, rate, raw, models, client, scope="dev", pin="development"):
    start = clock()
    m, tok, p, d, _, _ = models
    destination, folder = names(scope, i, rate)
    cap = capacity(len(raw.ids), rate)
    h = context(m, embeddings(m)[raw.ids])
    encoded = clock() - start
    folder.mkdir(exist_ok=True, parents=True)
    records = writer(h, models, cap, rate)
    outcomes = {}
    for k, (w, c) in records.items():
        assert len(w) == cap
        bytecheck(c, cap)
        path = folder / k
        path.write_bytes(w)
        outcomes[k] = dict(sha256=digest(path), write=c)
    selected = min(
        (k for k in METHODS if k not in ("field", "euler")),
        key=lambda k: outcomes[k]["write"]["loss"],
    )
    # Prompt and annotation handling starts only after final packet selection.
    doc = align(tok, raw)
    questions = [q["question"] for q in doc.question_rows]
    teacher = ceiling(doc, h, m, tok, p, d, questions)
    for k, entry in outcomes.items():
        w = verify(folder / k, entry["sha256"]).read_bytes()
        t = clock()
        result = client.ask(w, questions)
        cost = clock() - t
        entry.update(compare(doc, tok, h, result, teacher))
        entry.update({name: float(result[name]) for name in ("read_s", "solve_s", "lex_s", "qa_s")})
        entry.update(peak=int(result["peak"]), calls=int(result["calls"]), wall_s=cost)
    row = dict(
        i=i,
        uid=doc.uid,
        group=doc.group,
        bits=rate,
        cap=cap,
        source_bytes=len(doc.text.encode()),
        scope=scope,
        lock=pin,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        n=len(h),
        questions=len(questions),
        selected=selected,
        encoded_s=encoded,
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        teacher=teacher,
        outcomes=outcomes,
        elapsed_s=clock() - start,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    check(row, folder)
    save_json(destination, row)
    return row


def main():
    models = shared()
    dev = split(models[1])[0]["dev"]
    with worker() as client:
        for i, b in DEV:
            r = measure(i, b, dev[i], models, client)
            print(
                i,
                b,
                r["cap"],
                r["teacher"]["verified"],
                r["questions"],
                round(r["elapsed_s"], 3),
                flush=True,
            )
            for k, v in r["outcomes"].items():
                print(
                    k,
                    round(100 * np.sqrt(v["sse"] / r["center"]), 4),
                    v["top1"],
                    v["verified"],
                    v["raw_48"],
                    v["raw_112"],
                    v["raw_224"],
                    flush=True,
                )


if __name__ == "__main__":
    main()

"""Recreate question-averaged value responses in sealed heads, without answer labels."""

import json
import sys
import time

import numpy as np

from src.scope_pair import QUESTIONS, ROOT, check, encoded, lock, read, sha, stamp
from src.scope_pair_teacher import Layout, Raw
from src.scope_value import BASE, FUNCS, build, emit, filename, rows

from .response_io import tables
from .scope_pair_read import REQUIRED, accept, code, owner, records

PINS = (*REQUIRED, "SCOPE-PAIR-OBSERVED", "SCOPE-VALUE-PLAN", "SCOPE-VALUE-READ-CODE")


def sealed():
    lock(*PINS)
    return stamp(
        {k: np.frombuffer((ROOT / (k + ".sha256")).read_bytes(), dtype="u1") for k in PINS}
    )


def load(h, entry):
    path = filename(h)
    check(int(entry["head"]) == h and sha(path) == entry["sha"])
    x = np.load(path, allow_pickle=False, mmap_mode="r")
    check(
        x.shape == (len(FUNCS), 2, QUESTIONS, 2, 32)
        and x.dtype == np.float64
        and np.isfinite(x).all()
    )
    return x


def matrix():
    stamp0 = sealed()
    lock("SCOPE-VALUE-RESPONSES")
    a, b = rows("read_export"), rows("read_verify")
    check(len(a) == len(b) == 12)
    out = []
    for h, (r, s) in enumerate(zip(a, b, strict=True)):
        check(r["sha"] == s["sha"] and s["code"] == r["code"] == stamp0)
        check(float(s["deviation"]) < 1e-8)
        out.append(load(h, r))
    return out


def source(h, questions, docs, layout):
    def sub(v):
        return np.ascontiguousarray(v[:, h * 32 : (h + 1) * 32], dtype="d")

    raw = [Raw(sub(doc["k"]), sub(doc["v"]), doc["ptr"]) for doc in docs]
    q = sub(questions["q"])[layout.index[: layout.plain]]
    return q, raw


def single(mode, h, tag, questions, docs, layout, where, bank):
    path = filename(h)
    mark = path.with_suffix("." + mode + ".json")
    if mark.is_file():
        row = json.loads(mark.read_bytes())
        check(row["code"] == tag and row["mode"] == mode)
        load(h, row)
        return row
    if mode == "verify":
        check(path.with_suffix(".export.json").is_file())
    t = time.perf_counter()
    q, inputs = source(h, questions, docs, layout)
    original, record = accept(h, code())
    check({k: str(v) for k, v in record["meta"].items()} == read("observations")[h])
    values, meta = build(q, layout, inputs, where, records(h), bank, mode == "verify", original)
    elapsed = time.perf_counter() - t
    if mode == "export" and not path.exists():
        p = path.with_suffix(".new")
        with p.open("xb") as f:
            np.save(f, values, allow_pickle=False)
        p.replace(path)
    summary = dict(head=h, mode=mode, code=tag, sha=sha(path))
    x = load(h, summary)
    dev = float(np.max(abs(x - values)))
    check(dev < 1e-8 and (mode != "export" or dev == 0))
    row = dict(**summary, deviation=dev, read_s=elapsed, bytes=x.nbytes, **meta)
    with mark.open("x") as f:
        json.dump(row, f)
    return row


def run(act):
    check(act in ("export", "verify", "probe"))
    tag = sealed()
    docs = [encoded(k) for k in ("a", "b")]
    questions = encoded("queries")
    layout = Layout.queries(questions["ptr"])
    where = owner()
    bank = tables()
    BASE.mkdir(parents=True, exist_ok=True)
    check(layout.n == QUESTIONS and np.unique(where).size == 664)
    if act == "probe":
        h = 0
        q, inputs = source(h, questions, docs, layout)
        ptr = np.diff(np.asarray(questions["ptr"][:9]))
        tiny = Layout.queries(np.r_[0, np.cumsum(ptr)])
        original = accept(h, code())[0]
        prior = dict(
            stats=original["stats"][..., : tiny.n],
            forecasts=original["forecasts"][..., : tiny.n, :],
        )
        args = q[: tiny.plain], tiny, inputs, where[: tiny.n], records(h), bank
        x, meta = build(*args, False, prior)
        other, again = build(*args, True, prior)
        check(float(np.max(abs(x - other))) < 1e-8)
        print(meta, again, float(np.max(abs(x - other))), flush=True)
        return
    all_rows = []
    for h in range(12):
        r = single(act, h, tag, questions, docs, layout, where, bank)
        all_rows.append(r)
        print(act, h, round(r["read_s"], 3), r["relative_energy_gap"], r["deviation"], flush=True)
    emit("read_" + act, all_rows, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])

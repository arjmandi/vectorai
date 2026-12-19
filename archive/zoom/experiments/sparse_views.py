"""Emit nested display choices for every possible purchase count before grading."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT, RESULTS
from src.guten import Shelf, check, nested
from src.guten_clauses import inputs as geometry
from src.guten_inspect import divide
from src.guten_session import portions
from src.sparse_model import observations
from src.sparse_paths import run
from src.sparse_rank import METHODS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .guten_data import catalog, inputs
from .guten_reveal import join
from .reader_replay import records
from .sparse_capture import load
from .sparse_fit import models
from .sparse_paths import paths
from .sparse_write import HOME
from .veto_views import arrays, save


def place(split):
    check(split in ("val", "test"))
    return OUT / ("sparse-" + split + ".npz")


def name(split):
    return "sparse_" + split + "_views"


def detail(model, lib, questions, data, i, j, t, fee):
    result = [None] * len(i)
    for code, kind in enumerate(("syntax", "reply")):
        keep = t == code
        if not keep.any():
            continue
        z = portions(model, lib, questions, data, i[keep], j[keep], kind)
        for h, a, b in zip(np.flatnonzero(keep), z["extent"][:, 0], z["mass"][:, 0], strict=True):
            result[h] = divide(a, b, fee[h])
    check(all(v is not None for v in result))
    return result


def stream(model, lib, questions, data, n):
    t0 = clock()
    s, t = (model.location(key, observations(data, model.mode, key)) for key in ("initial", "read"))
    cost = data["reader_work"][:, :, 0]
    t1 = clock()
    calls = paths(data["left"], data["right"], n, s, t)
    seconds = 0.0

    def ask(i, j, h, m):
        nonlocal seconds
        start = clock()
        result = detail(model, lib, questions, data, i, j, h, m)
        seconds += clock() - start
        return result

    x, gain, stats = run(calls, ask)
    t2 = clock()
    stats.update(score=t1 - t0, detail=seconds, local=t2 - t1 - seconds, total=t2 - t0)
    return dict(initial=s, reply=t, bill=cost, starts=x, gain=gain), stats


def audit(data, n):
    check(
        tuple(data) == ("initial", "reply", "bill", "starts", "gain")
        and all(np.isfinite(v).all() for v in data.values())
    )
    size = (len(METHODS), 30)
    for k in ("initial", "reply", "bill"):
        check(data[k].shape == (*size, 32))
    check((data["bill"] >= 1).all())
    check(data["starts"].shape == data["gain"].shape == (*size, 33, 3))
    check(nested(data["starts"], n).all() and (data["gain"] >= 0).all())


def compute(m, source, nets):
    _, plans = load(m, source)
    book = inputs(m)
    shelf = Shelf.build(book.chunks)
    lib = geometry(shelf)
    values = []
    rows = []
    for mode in METHODS:
        v, stats = stream(nets[mode], lib, book.questions, plans[mode], shelf.n)
        values.append(v)
        rows.append(dict(book=m["book"], mode=mode, **stats))
    data = join(values)
    audit(data, shelf.n)
    return data, rows


def deliver(m, source, nets):
    f = HOME / (m["book"] + "-views.npz")
    r = f.with_suffix(".json")
    if not r.exists():
        data, rows = compute(m, source, nets)
        temp = f.with_suffix(".writing")
        save(False, temp, data)
        temp.replace(f)
        with r.open("x") as h:
            json.dump(dict(input=m["input"], source=source["sha"], sha=digest(f), rows=rows), h)
    receipt = json.loads(r.read_bytes())
    check(
        m["input"] == receipt["input"]
        and source["sha"] == receipt["source"]
        and digest(f) == receipt["sha"]
    )
    check([x["mode"] for x in receipt["rows"]] == list(METHODS))
    data = arrays(f)
    audit(data, int(m["words"]))
    return data, receipt["rows"]


def main(split):
    check_seals(
        "SPARSE-VIEWS-PLAN",
        "SPARSE-CORE",
        "SPARSE-PATHS-CODE",
        "SPARSE-PATHS",
        "SPARSE-FIT-CODE",
        "SPARSE-FIT",
        "SPARSE-OBSERVATIONS",
        "SPARSE-CAPTURE-CODE",
        "SPARSE-VIEWS-CODE",
        "GUTEN-WINDOWS",
        "GUTEN-INSPECT",
        "GUTEN-SESSION",
    )
    if split == "test":
        check_seals("SPARSE-CHOICE", "SPARSE-SELECT-CODE")
    source = {r["book"]: r for r in records("sparse_capture")}
    nets = {k: models(k) for k in METHODS}
    if split == "pilot":
        m = catalog("train")[0]
        v, rows = compute(m, source[m["book"]], nets)
        print(rows)
        print("shapes", {k: z.shape for k, z in v.items()})
        return
    check(not place(split).exists() and not (RESULTS / (name(split) + ".csv")).exists())
    logs = []
    outputs = []
    ids = []
    for m in catalog(split):
        data, rows = deliver(m, source[m["book"]], nets)
        logs += rows
        outputs.append(data)
        ids.append(int(m["book"]))
        print(
            split,
            len(ids),
            m["book"],
            sum(r["expanded"] for r in rows),
            round(sum(r["total"] for r in rows), 3),
            flush=True,
        )
    data = join(outputs)
    data.update(book=np.array(ids, "i4"), modes=np.array(METHODS))
    save(False, place(split), data)
    write(name(split), logs)
    print(split, place(split).stat().st_size, sum(v["expanded"] for v in logs))


if __name__ == "__main__":
    check(sys.argv[1:] in (["val"], ["test"], ["pilot"]))
    main(sys.argv[1])

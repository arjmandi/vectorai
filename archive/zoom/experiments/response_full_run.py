"""Compute every row twice by head, retaining only the means and numerical checks."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.bearings_bank import ask_path, read_doc, source_ptr
from src.data import RESULTS, ROOT
from src.response_audit import BOOKS, HOME, check, stamp
from src.response_full import max_gap, summary
from src.tangent_data import head
from src.tulip import digest
from src.velocity_store import check_seals

from .response_io import emit, rows, save

HOME_FULL = HOME / "full"
SEALS = (
    "RESPONSE-FULL-PLAN",
    "RESPONSE-FULL-RUN-PLAN",
    "RESPONSE-FULL-CODE",
    "RAYS-RESULTS",
    "BEARINGS-RANKS",
    "RESPONSE-WRITTEN",
    "RESPONSE-READ",
)


def validate():
    check_seals(*SEALS)
    tracks = {r["name"]: r for r in rows("bearings_sources_test")}
    for b in BOOKS:
        files = (
            f"zoom/tmp/bearings/{b}-ask.npz",
            f"zoom/tmp/bearings/{b}-q.npy",
            *[f"zoom/tmp/rays/{b}-{k}.npy" for k in ("k", "v")],
            f"zoom/tmp/rays/{b}-means.npz",
        )
        for file in files:
            check(digest(ROOT.parent / file) == tracks[file]["sha256"], file)
    return stamp(
        {name: np.frombuffer((ROOT / f"{name}.sha256").read_bytes(), dtype="u1") for name in SEALS}
    )


def files(b, h):
    check(b in BOOKS and h in range(12))
    return HOME_FULL / f"{b}-{h:02d}.npz", HOME_FULL / f"{b}-{h:02d}.json"


def open_result(b, h, pin):
    out, receipt = files(b, h)
    item = json.loads(receipt.read_bytes())
    check((item["book"], item["head"], item["frozen"]) == (b, h, pin))
    check(item["sha"] == digest(out))
    with np.load(out, allow_pickle=False) as z:
        data = dict(z)
    check(
        set(data)
        == {
            k + "_" + s
            for k in ("primary", "second")
            for s in ("question", "paragraph", "mass", "energies")
        }
    )
    check(stamp(data) == item["result"])
    for k in ("question", "paragraph", "mass", "energies"):
        check(max_gap(data["primary_" + k], data["second_" + k]) == item["delta_" + k])
    check(max(item["delta_" + k] for k in ("source_y", "query_y", "source_z", "query_z")) < 1e-8)
    return item, data


def measure(b, h, request, ptr, end, pin):
    out, receipt = files(b, h)
    start = clock()
    q, k, v = [head(read_doc(b, s), h).astype("d") for s in ("q", "k", "v")]
    ask = head(request, h).astype("d")
    read = clock()
    u, *x = summary(q, ask, k, v, ptr, end, 64, False)
    first = clock()
    w, *y = summary(q, ask, k, v, ptr, end, 96, True)
    second = clock()
    delta = {
        s: max_gap(j, other)
        for s, j, other in zip(("source_y", "query_y", "query_z", "source_z"), x, y, strict=True)
    }
    check(max(delta.values()) < 1.0e-8)
    delta.update({k: max_gap(u[k], w[k]) for k in u})
    data = {name + "_" + k: v for name, a in (("primary", u), ("second", w)) for k, v in a.items()}
    save(out, data, "export")
    sha = digest(out)
    row = dict(
        book=b,
        head=h,
        positions=len(q),
        questions=len(end) - 1,
        tokens=len(ask),
        paragraphs=len(ptr) - 1,
        source_pairs=len(q) ** 2,
        query_pairs=len(q) * len(ask),
        total_pairs=len(q) * (len(q) + len(ask)),
        **{"delta_" + s: val for s, val in delta.items()},
        seconds_read=read - start,
        seconds_primary=first - read,
        seconds_second=second - first,
        seconds_check=clock() - second,
        result=stamp(data),
        sha=sha,
        frozen=pin,
    )
    tmp = receipt.with_suffix(".writing")
    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
    check(not receipt.exists())
    tmp.replace(receipt)


def run(act):
    check(act in ("export", "verify"))
    pin = validate()
    if act == "verify":
        check_seals("RESPONSE-FULL-TEACHER")
    HOME_FULL.mkdir(exist_ok=True, parents=True)
    records, agreement = [], []
    with np.load(RESULTS / "rays_panels.npz", allow_pickle=False) as z:
        j = list(z["strength"]).index(1.0)
        ref = z["mass"][j, -1]
        owner = z["owner"]
        lengths = z["lengths"]
    check(len(owner) == 406 and len(lengths) == 406)
    for i, b in enumerate(BOOKS):
        with np.load(ask_path(b), allow_pickle=False) as z:
            request, end = z["q"], z["ptr"]
        ptr = source_ptr(b)
        check(np.array_equal(lengths[owner == i], np.diff(end)))
        sums = {k: np.zeros(len(end) - 1) for k in ("primary", "second")}
        for h in range(12):
            if not files(b, h)[1].exists():
                check(act == "export")
                measure(b, h, request, ptr, end, pin)
            info, data = open_result(b, h, pin)
            records.append(info)
            for k, history in sums.items():
                history += data[k + "_mass"]
            print(
                act,
                b,
                h,
                len(records),
                info["total_pairs"],
                round(info["seconds_primary"], 2),
                round(info["seconds_second"], 2),
                info["delta_source_y"],
                flush=True,
            )
        for k, history in sums.items():
            error = max_gap(ref[owner == i, i], history)
            check(error < 1e-8, b, k, error)
            agreement.append(dict(book=b, variant=k, n=len(history), drift=error))
            print("book", b, k, error, flush=True)
    check(len(records) == 48 and sum(z["source_pairs"] for z in records) == 874547378040)
    check(sum(z["query_pairs"] for z in records) == 17939941176)
    emit("full_teacher", records, act)
    emit("full_mass", agreement, act)


if __name__ == "__main__":
    run(sys.argv[1])

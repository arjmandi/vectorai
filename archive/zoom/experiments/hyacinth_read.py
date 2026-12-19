"""Commit every log probability before computing the correctness of repaired answers."""

from hashlib import sha256

import numpy as np

from src.data import CACHE
from src.freesia_pairs import cases
from src.hyacinth import PROBES, check, probes
from src.hyacinth_device import naive, pack, run
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .freesia_probe import load
from .magnolia_inputs import tokenizer
from .rooted_data import tab

HOME = CACHE / "hyacinth"
FILE = HOME / "logp.npz"


def inputs(t):
    members = []
    index = []
    rows = []
    for group in cases():
        for sample in group:
            if sample.kind == "binary":
                trial = probes(sample.question, sample.passage)
                check(tuple(trial) in (PROBES, PROBES[:3]))
                offsets = [-1] * len(PROBES)
                for k, r in trial.items():
                    offsets[PROBES.index(k)] = len(rows)
                    rows.append(r)
                index.append(offsets)
                members.append(sample)
    check(len(members) == 432)
    x, y, pos = pack(t, rows)
    locations = np.array(index, "i")
    ids = np.where(locations >= 0, pos[locations], -1)
    h = sha256(ids.tobytes())
    for q, answers in zip(x, y, strict=True):
        for v in (q, *answers):
            h.update(np.asarray((len(v), *v), dtype="<i4").tobytes())
    return members, ids, x, y, h.hexdigest()


def read(t):
    check_seals("HYACINTH-CODE", "HYACINTH-OBSERVED", "FREESIA-PAIRS-OUTPUT")
    (r,) = tab("hyacinth_record")
    check(digest(FILE) == r["sha"])
    members, ids, x, y, signature = inputs(t)
    check(r["signature"] == signature)
    with np.load(FILE) as f:
        check(np.array_equal(ids, f["ids"]) and np.isfinite(f["logp"]).all())
        v = f["logp"][ids].copy()
    v[ids < 0] = np.nan
    return members, ids, x, y, v


def main():
    check_seals(
        "HYACINTH-PLAN",
        "HYACINTH-CODE",
        "FREESIA-PAIRS-PLAN",
        "FREESIA-PAIRS-OUTPUT",
        "FREESIA-PAIRS-CODE",
        "FREESIA-PROBE-CODE",
        "MAGNOLIA-INPUT-CODE",
    )
    HOME.mkdir(exist_ok=True)
    t = tokenizer()
    members, ids, x, y, sig = inputs(t)
    net = load()
    print("prepared", len(members), len(x), max(map(len, x)), flush=True)
    calls = []
    charges = []
    for j in range(0, len(x), 324):
        v, b = run(net, x[j : j + 324], y[j : j + 324])
        calls.append(v)
        charges.append(b)
        print(j, len(v), round(b["seconds"], 3), flush=True)
    a = np.concatenate(calls)
    want = np.unique(np.linspace(0, len(x) - 1, 28).astype(int))
    norm = np.stack([naive(net, x[i], y[i]) for i in want])
    err = np.max(abs(norm - a[want]))
    moved = int((norm.argmax(1) != a[want].argmax(1)).sum())
    check(err < 0.003)
    temp = FILE.with_suffix(".stage.npz")
    np.savez(temp, ids=ids, logp=a)
    temp.replace(FILE)
    n = dict(
        requests=len(members),
        calls=int((ids >= 0).sum()),
        fallback=int((ids[:, 3] < 0).sum()),
        **{k: sum(r[k] for r in charges) for k in charges[0] if k != "options"},
        options=2,
        checks=len(want),
        max_error=err,
        flips=moved,
        signature=sig,
        sha=digest(FILE),
    )
    write("hyacinth_record", [n])
    print("verified", n)


if __name__ == "__main__":
    main()

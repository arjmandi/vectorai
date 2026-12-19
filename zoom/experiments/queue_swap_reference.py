"""Parity with the authors' threshold routine. The public file is kept outside Git."""

import sys
import textwrap
import types
from urllib.request import urlopen

import numpy as np
import torch

from src.queue_swap import ROOT, check, emit, pins, select, sha

REV = "fc86f12d7786cc68e7bd21885457c06e07c7a38c"
PIN = "7c170f1b6b8aff9c3e720d982f61586ae9792bf676fb2bf4caf9b63145fbe7a4"
SOURCE = f"https://raw.githubusercontent.com/megagonlabs/adaptive-k-retrieval/{REV}/adaptive-k-retrieval/retriever.py"
ORIGINAL = ROOT / "tmp/queue_swap_release/retriever.py"


def release():
    if not ORIGINAL.exists():
        ORIGINAL.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE, timeout=60) as r:
            z = r.read()
        import hashlib

        check(hashlib.sha256(z).hexdigest() == PIN)
        with ORIGINAL.open("xb") as f:
            f.write(z)
    check(sha(ORIGINAL) == PIN)
    # Only the reviewed, pinned threshold method, with no repository imports.
    part = "".join(ORIGINAL.read_text().splitlines(True)[195:226])
    state = {
        "torch": torch,
        "__builtins__": {"int": int, "float": float, "len": len, "isinstance": isinstance},
    }
    exec(compile(textwrap.dedent(part), str(ORIGINAL), "exec"), state)
    attrs = types.SimpleNamespace(
        ignore_below_median=False, ignore_extreme=0.0, ignore_extreme_tail=0.0
    )

    def apply(scores):
        return int(state["find_threshold_largest_gap"](attrs, torch.tensor(scores))) + 1

    return apply


def run(act):
    torch.set_num_threads(1)
    pins("QUEUE-SWAP-PLAN", "QUEUE-SWAP-CODE")
    fn = release()
    r = np.random.default_rng(832)
    cases = []
    for kind, x in (
        ("all_tied", np.ones((8, 8))),
        ("two_equal_gaps", np.tile([1.0, 0.875, 0.875, 0.75, 0.75, 0.75, 0.75, 0.75], (4, 1))),
        ("one_gap", np.array([[float(i <= k) for i in range(8)] for k in range(7)])),
        ("floats", r.random((2048, 8))),
        ("quantized", r.integers(-3, 4, size=(2048, 8)).astype("d") / 8),
    ):
        for t in ("f", "d"):
            z = x.astype(t)
            q, j, n = select(z)
            ranked = np.sort(z, axis=1)[:, ::-1].copy()
            out = np.array([fn(a) for a in ranked])
            check(
                np.array_equal(n, out)
                and np.array_equal(z[q, j], ranked[np.arange(8)[None, :] < n[:, None]])
            )
            cases.append(
                dict(
                    source=REV,
                    sha=PIN,
                    group=kind,
                    precision=t,
                    n=len(z),
                    calls=n.sum(),
                    mismatches=(n != out).sum(),
                    min=n.min(),
                    max=n.max(),
                )
            )
    emit("parity", cases, act)
    print(act, len(cases), sum(z["n"] for z in cases))


if __name__ == "__main__":
    run(*sys.argv[1:])

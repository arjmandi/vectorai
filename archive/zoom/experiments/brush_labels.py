"""Learning data from priors and conditional expectations only. No question grades."""

import hashlib
import sys
import time

import numpy as np

from src.brush import PROBE, WIDTH, artificial, teachings
from src.clause_data import ROOT
from src.review_discount import ranks
from src.review_gradient import evaluate

from .access_eval import load
from .common import write
from .forum_cases import reviews
from .forum_index import DEV, TEST
from .forum_index import path as index_path
from .nano_rank import STATIC

CACHE = ROOT / "tmp/brush"
DEST = ROOT / "output/brush"


def fold(name, i):
    v = hashlib.sha256(f"{name}-{i}".encode()).digest()
    return int.from_bytes(v[:8], "big") % 5 == 0


def produce(stage):
    if stage not in ("fit", "test"):
        raise ValueError(stage)
    net, roles = load()
    keep = DEV if stage == "fit" else TEST
    CACHE.mkdir(exist_ok=True, parents=True)
    items = []
    times = []
    x, w = teachings()
    first_a = first_b = None
    for name in keep:
        with np.load(index_path(name, "full")) as f:
            ids = f["static"][:, :32]
            positions = ranks(ids, [f[k] for k in STATIC])
        with np.load(reviews(name, "full", "full")) as f:
            np.testing.assert_array_equal(ids, f["ids"])
            lengths = f["lengths"].astype("i")
        s = net.stage(ids, positions, lengths)
        a, b = s.law(roles["gradient"].law)
        if items:
            assert np.array_equal(a, first_a) and np.array_equal(b, first_b)
        else:
            first_a, first_b = a, b
        items.append((name, s.p, np.array([fold(name, i) for i in range(len(s.p))])))
    if stage == "fit":
        items.append(("artificial", artificial(2048), np.zeros(2048, bool)))
    else:
        items.extend(
            [
                ("ordinary", artificial(1024, False, 933), np.ones(1024, bool)),
                ("adverse", artificial(1024, True, 1291), np.ones(1024, bool)),
            ]
        )
    for name, p, held in items:
        t = time.perf_counter()
        v, g = evaluate(p, first_a, first_b, np.broadcast_to(x[:, None], (len(x), WIDTH)))
        e = time.perf_counter() - t
        y = np.einsum("ntm,t->nm", g, w)
        gap = np.max(abs(y.sum(1) - (v[:, -1] - v[:, 0])))
        if np.min(g) < -2e-10 or np.max(g - p[:, None, :-1]) > 2e-10 or gap > 2e-10:
            raise ArithmeticError("Teacher violated observations")
        path = CACHE / f"{name}.npz"
        elapsed = 0.0
        if stage == "test":
            t = time.perf_counter()
            other, probe = evaluate(
                p, first_a, first_b, np.broadcast_to(PROBE[:, None], (len(PROBE), WIDTH))
            )
            elapsed = time.perf_counter() - t
        else:
            other = probe = np.empty(0)
        np.savez(path, p=p, g=g, y=y, v=v, held=held, other=other, probe=probe)
        times.append(
            dict(
                name=name,
                n=len(p),
                fit=int((~held).sum()) if stage == "fit" else 0,
                validation=int(held.sum()) if stage == "fit" else 0,
                teacher_s=e,
                extra_s=elapsed,
                gap=gap,
                bytes=path.stat().st_size,
            )
        )
        print(stage, name, len(p), held.sum(), round(e + elapsed, 2), gap, flush=True)
    write(f"brush_{stage}_labels", times)


if __name__ == "__main__":
    produce(sys.argv[1])

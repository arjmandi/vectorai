"""Vary only the segmentation law inside a single frozen joint model."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.clue_reader import RATES, Question, features, signal
from src.coincidence import effective
from src.coincident_reader import Panel
from src.library_direct import Scalar
from src.library_search import order, take

from .clue_fit import assets, books, read
from .clue_scores import HOME, POLICY, probes, slices
from .common import write
from .library_report import Evaluation
from .volume_data import titles


def methods():
    yield ("exact", 0), RATES
    yield ("backward", 1), np.log1p(RATES)
    for n in (2, 4, 16, 64, 256, 4096, 1048576):
        u, v = effective(RATES, n)
        yield ("forward", n), u
        yield ("backward", n), v
    for mult in (0.25, 4.0):
        yield ("range_" + str(mult), 0), RATES / mult
    yield ("no_cuts", 0), np.zeros(3)
    yield ("all_cuts", 0), np.full(3, 1000.0)


def run():
    label = json.loads(POLICY.read_bytes())["static_joint"]["full"]
    group, role, limit = label.split("_")
    assert role == "joint" and limit == "512"
    tree = read(group + "_" + role)
    size, p, ask, v = probes("test")
    offset, active, logp = slices(p, size)
    scores = {name: np.full((*p.shape, 32), -np.inf) for name, _ in methods()}
    locations = {name: np.zeros((*p.shape, 32), "i") for name, _ in methods()}
    log = []
    for j, b in enumerate(titles("test")):
        use = np.flatnonzero(active[:, j])
        h = assets(b)
        w, atom = books(b)
        for lo in range(0, len(use), 40):
            rows = use[lo : lo + 40]
            q = {k: v[k][rows] for k in ("gloss", "sse", "table256", "table1024", "local")}
            x = Question(h.request([ask[i] for i in rows], q), w).panel(group)
            for name, r in methods():
                a = clock()
                peak = signal(atom, q["local"], x.ids, role, r)
                z = Panel(x.ids, features(x, role, peak), None).rank("direct", tree)
                elapsed = clock() - a
                if name == ("exact", 0):
                    goal = peak[31:]
                    reference = z
                delta = np.abs(peak[31:] - goal)
                # The six observed statistics are normalized by expected segment count.
                # Use the joint-gap bound for the sixth, and use numerical padding.
                atoms = peak[0].astype("d") - 1
                cert = 0.0
                for k, rate in enumerate(r):
                    u, c = -np.expm1(-rate), -np.expm1(-RATES[k])
                    bound = 2 * atoms * abs(u - c) / (1 + atoms * max(u, c))
                    diff = delta[6 * k : 6 * k + 6]
                    cert = max(cert, (diff[:5] - bound).max(), (diff[5] - 2 * bound).max())
                assert cert < 2.0e-6
                ix = order(z, 32)
                scores[name][rows, j] = Scalar(1.0, 0.0).mapping(take(z, ix)) + logp[rows, j, None]
                locations[name][rows, j] = take(x.ids, ix) + offset[j]
                log.append(
                    dict(
                        book=b,
                        start=lo,
                        method=name[0],
                        grid=name[1],
                        n=z.size,
                        atoms=int(peak[0].sum()),
                        measures=delta.size,
                        error=float(delta.sum(dtype="d")),
                        maxerr=delta.max(),
                        above=cert,
                        seconds=elapsed,
                        changed=(z != reference).sum(),
                        logit=abs(z - reference).max(),
                    )
                )
        print(j, b, len(use), flush=True)
    truth = Evaluation("test").book
    group = truth.groups["primary"]
    with np.load(HOME / "answers-test.npz") as f:
        ref = f[label]
    write("clue_grid_blocks", log)
    index = pd.DataFrame(log)
    records = []
    for name in scores:
        m = scores[name].reshape(len(p), -1)
        ix = order(m, 32)
        assert np.isfinite(take(m, ix)).all()
        ans = take(locations[name].reshape(len(p), -1), ix)
        if name == ("exact", 0):
            np.testing.assert_array_equal(ans, ref)
        v = index[(index.method == name[0]) & (index.grid == name[1])]
        row = dict(
            model=label,
            method=name[0],
            grid=name[1],
            n=len(ans),
            proposals=v.n.sum(),
            atoms=v.atoms.sum(),
            mae=v.error.sum() / v.measures.sum(),
            worst=v.maxerr.max(),
            above=v.above.max(),
            seconds=v.seconds.sum(),
            changed=v.changed.sum(),
            logit=v.logit.max(),
        )
        for k in (8, 32):
            a = ans[:, :k]
            t = ref[:, :k]
            s = truth.share(a)[group]
            row[f"order{k}"] = (t != a).any(1).sum()
            row[f"sets{k}"] = (np.sort(t, axis=1) != np.sort(a, axis=1)).any(1).sum()
            row[f"complete{k}"] = np.mean(s == 1.0)
            row[f"coverage{k}"] = s.mean()
        records.append(row)
    write("clue_grid", records)


if __name__ == "__main__":
    run()

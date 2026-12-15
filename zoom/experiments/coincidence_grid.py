"""Vary either the integration grid or the semantic window, holding a fitted reader fixed."""

import json
from time import perf_counter as clock

import numpy as np

from src.coincidence import RATES, columns, effective, positional
from src.coincident_reader import Panel
from src.coincident_text import Words
from src.library_direct import Scalar
from src.library_search import order, take

from .coincidence_data import file
from .coincidence_fit import assets, read
from .coincidence_scores import HOME, PLAN, evaluation_inputs, parts, slices, titles
from .common import write
from .library_report import Evaluation


def methods():
    yield ("exact", 0), RATES
    for n in (1, 4, 16, 64, 256, 4096, 1048576):
        a, b = effective(RATES, n)
        yield ("forward", n), a
        yield ("backward", n), b
    yield ("length_x0.25", 0), 4 * RATES
    yield ("length_x4", 0), 0.25 * RATES
    yield ("whole", 0), np.zeros_like(RATES)


def run():
    config = json.loads(PLAN.read_bytes())
    label = config["static_interval"]["full"]
    key, method, level = parts(label)
    assert method in ("pairs", "subsets", "full")
    model = read(key + "_" + method)
    ids = columns(method)
    only = ids[ids >= 10]
    size, p, ask, v = evaluation_inputs("test")
    offset, active, logp = slices(p, size)
    scores = {name: np.full((*p.shape, 32), -np.inf) for name, _ in methods()}
    locations = {name: np.zeros((*p.shape, 32), "i") for name, _ in methods()}
    log = []
    for j, b in enumerate(titles("test")):
        use = np.flatnonzero(active[:, j])
        h = assets(b, [key])
        bank = Words.load(file(b, "word"))
        paths = {name: positional(bank, r) for name, r in methods()}
        for lo in range(0, len(use), 40):
            rows = use[lo : lo + 40]
            query = [ask[k] for k in rows]
            inputs = h.request(query, {k: v[k][rows] for k in ("gloss", "sse")})
            x = inputs.panel(key, "direct", level)
            for name, pointer in paths.items():
                t = clock()
                y = inputs.words(x.ids, method, pointer)
                z = Panel(x.ids, x.x, y).rank(method, model)
                end = clock()
                if name == ("exact", 0):
                    goal = y[only]
                    reference = z
                delta = np.abs(y[only] - goal)
                k = order(z, 32)
                scores[name][rows, j] = Scalar(1.0, 0.0).mapping(take(z, k)) + logp[rows, j, None]
                locations[name][rows, j] = take(x.ids, k) + offset[j]
                log.append(
                    dict(
                        book=b,
                        offset=lo,
                        method=name[0],
                        grid=name[1],
                        rows=len(rows),
                        n=z.size,
                        seconds=end - t,
                        coordinates=delta.size,
                        sum=np.sum(delta, dtype="d"),
                        max=delta.max(),
                        changed=(z != reference).sum(),
                        largest=np.abs(z - reference).max(),
                    )
                )
        print(b, len(use), flush=True)
    truth = Evaluation("test")
    write("coincidence_grid_blocks", log)
    with np.load(HOME / "answers-test.npz") as f:
        ref = f[label]
    result = []
    group = truth.book.groups["primary"]
    for name in paths:
        s = scores[name].reshape(len(p), -1)
        ix = order(s, 32)
        assert np.isfinite(take(s, ix)).all()
        ans = take(locations[name].reshape(len(p), -1), ix)
        if name == ("exact", 0):
            np.testing.assert_array_equal(ans, ref)
        entries = [r for r in log if (r["method"], r["grid"]) == name]
        info = dict(
            model=label,
            method=name[0],
            grid=name[1],
            n=len(ans),
            measurements=sum(r["coordinates"] for r in entries),
            mae=sum(r["sum"] for r in entries) / sum(r["coordinates"] for r in entries),
            worst=max(r["max"] for r in entries),
            changed=sum(r["changed"] for r in entries),
            dose=sum(r["n"] for r in entries),
            logit=max(r["largest"] for r in entries),
        )
        for k in (8, 32):
            a = ans[:, :k]
            t = ref[:, :k]
            v = truth.book.share(a)[group]
            info[f"order{k}"] = (t != a).any(1).sum()
            info[f"sets{k}"] = (np.sort(t, axis=1) != np.sort(a, axis=1)).any(1).sum()
            info[f"complete{k}"] = np.mean(v == 1.0)
            info[f"coverage{k}"] = v.mean()
        result.append(info)
    write("coincidence_grid", result)


if __name__ == "__main__":
    run()

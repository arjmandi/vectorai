"""Freeze the final purchase, scores and four nested levels without reading labels."""

import time

import numpy as np

from src.edge_data import digest
from src.influence_grade import PLAIN, PLANS, Plan
from src.role_features import HOME
from src.role_grade import PRIMARY
from src.vertex_data import titles
from src.vertex_study import verify

from .common import write
from .influence_fit import restore
from .influence_panel import book, extract, rows
from .influence_read import obtain
from .influence_select import correction
from .race_panel import display
from .role_panel import get


def choices():
    verify("INFLUENCE-CHOICES.sha256", ("results/influence_selected.csv",))
    options = [Plan.read(r) for r in rows("selected")]
    if len(options) != 25 or len(set(p.key for p in options)) != 25:
        raise ValueError("Check choices")
    return options + [PLAIN]


def path(b):
    if b not in titles("test"):
        raise ValueError("Unexpected edition")
    return HOME / f"communication-final-{b}.npz"


def store(dest, t):
    tmp = dest.with_suffix(".stage.npz")
    np.savez(tmp, **t)
    tmp.replace(dest)
    with np.load(dest, allow_pickle=False) as f:
        for k, v in t.items():
            np.testing.assert_array_equal(v, f[k])


def freeze(b, adj, trees, options, data, obs):
    start = time.perf_counter()
    panel, stats = book(b, data, obs)
    want = data["title"] == b
    inp = extract(data, want)
    v = extract(obs, want)
    ready = time.perf_counter()
    decisions = {}
    for d in (*PLANS, 0):
        effects = (
            correction(adj, trees, inp, v, panel, d)
            if d
            else {("plain", "none"): np.zeros_like(inp[PRIMARY])}
        )
        for cfg in options:
            if cfg.depth != d:
                continue
            delta = effects[cfg.method, cfg.version]
            decisions[cfg.key] = cfg.scores(inp[PRIMARY], delta)
            priority = cfg.priority(inp[PRIMARY], inp["words"], delta)
            for mode in ("single", "nested"):
                shown = display(priority, inp["words"], mode)
                decisions[cfg.key + "_" + mode] = np.packbits(shown, axis=-1)
    if len(decisions) != 3 * len(options):
        raise ValueError("Incomplete decision record")
    stop = time.perf_counter()
    dest = path(b)
    store(dest, decisions)
    return dict(
        book=b,
        **stats,
        feature=ready - start,
        policies=stop - ready,
        bytes=dest.stat().st_size,
        sha256=digest(dest),
    )


def main():
    for k in ("INFLUENCE-FIT", "INFLUENCE-FEATURES", "INFLUENCE-SELECTION", "INFLUENCE-FINAL"):
        verify(k + ".sha256")
    options = choices()
    data = get("test")
    obs = obtain("test", data)
    adj, trees = restore()
    result = []
    for b in titles("test"):
        record = freeze(b, adj, trees, options, data, obs)
        result.append(record)
        print(
            b,
            round(record["feature"], 3),
            round(record["policies"], 3),
            record["maxerr"],
            flush=True,
        )
    write("influence_decisions", result)


if __name__ == "__main__":
    main()

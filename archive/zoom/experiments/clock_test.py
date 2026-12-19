"""Generate a field with a shared MLP, solve by hitting times, and compare independent axes."""

import time

import numpy as np
import orjson

from src.clock_field import HALF, certified, network, rate, reference, speed, tiers, uniform
from src.data import OUT, RESULTS

from .common import write
from .scidata import load


def fit():
    from sklearn.neural_network import MLPRegressor

    rng = np.random.default_rng(7633)
    x = rng.uniform(-1, 1, (16384, 2))
    y = speed((x[:, 0] + 1) / 2, (x[:, 1] + 1) * HALF / 2) - 1
    m = MLPRegressor(
        hidden_layer_sizes=(20, 16),
        activation="tanh",
        solver="lbfgs",
        alpha=1e-6,
        max_iter=650,
        tol=1e-9,
        random_state=312,
    )
    m.fit(x, y)
    p = {
        f"{a}{i}": v
        for a, array in [("w", m.coefs_), ("b", m.intercepts_)]
        for i, v in enumerate(array)
    }
    np.savez(OUT / "speed.npz", **p)
    print("fit", m.loss_, m.n_iter_, sum(a.size for a in p.values()), flush=True)
    return p


def check():
    params = fit()
    dataset = load("test")
    data = orjson.loads((RESULTS / "inc_test_paths.json").read_bytes())
    paths = [v["path"] for v in data if v["method"] == "increment"]
    lev = []
    coeff = []
    for p, r in zip(paths, dataset, strict=True):
        levels = tiers(p, len(r["sentences"]))
        # A non-secret source attribute controls the shape inside each level.
        rho = np.array([min(1.0, len(s.split()) / 65) for s in r["sentences"]])
        for j in range(3):
            assert np.flatnonzero(levels <= j).tolist() == p[j]
        coeff.extend(rho)
        lev.extend(levels)
    lev = np.array(lev)
    rho = np.array(coeff)
    exact = reference(rho)
    check_ref = reference(rho, 64)
    assert np.max(abs(exact - check_ref)) < 1e-13
    rng = np.random.default_rng(7634)
    x = rng.random(20000)
    y = rng.random(20000) * HALF
    error = abs(network(x, y, params) - speed(x, y))
    print("field", error.mean(), error.max(), flush=True)
    controls = [
        ("formula", None, rho),
        ("learned", params, rho),
        ("permuted", params, rng.permutation(rho)),
    ]
    # A query very near an event is sensitive even if the preset output levels are stable.
    near = exact + rng.uniform(-0.002, 0.002, size=len(rho))
    free = rng.uniform(HALF / 2, HALF, len(rho))
    grid = np.array([1.0, 8.0, 64.0])[:, None] * rate(lev)[None, :]
    gold = lev[None, :] <= np.arange(3)[:, None]
    assert np.array_equal(grid >= exact, gold)
    rows = []
    for name, p, r in controls:
        for nodes in [2, 3, 5, 9, 17, 33, 65, 129]:
            start = time.perf_counter()
            estimate = uniform(r, nodes - 1, p)
            seconds = time.perf_counter() - start
            err = abs(estimate - exact)
            rows.append(
                dict(
                    field=name,
                    nodes=nodes,
                    axes=len(lev),
                    samples=len(lev) * nodes,
                    seconds=seconds,
                    mean_time_error=err.mean(),
                    max_time_error=err.max(),
                    preset_errors=((grid >= estimate) != gold).sum(),
                    ordinary_errors=((free >= estimate) != (free >= exact)).sum(),
                    close_errors=((near >= estimate) != (near >= exact)).sum(),
                    heldout_field_mae=error.mean() if name == "learned" else "",
                    heldout_field_max=error.max() if name == "learned" else "",
                )
            )
            if name != "permuted":
                assert not rows[-1]["preset_errors"]
    write("field_resolution", rows)
    br = []
    for label, t in [("preset", grid), ("ordinary", free), ("close", near)]:
        for depth in [0, 2, 4, 6, 8, 10, 12]:
            begin = time.perf_counter()
            dec, work = certified(rho, t, depth)
            elapsed = time.perf_counter() - begin
            gold = np.where(t >= exact, 1, -1)
            bad = ((dec != 0) & (dec != gold)).sum()
            assert bad == 0
            br.append(
                dict(
                    request=label,
                    depth=depth,
                    n=dec.size,
                    uncertain=(dec == 0).sum(),
                    incorrect=bad,
                    evaluations=work.sum(),
                    mean=work.mean(),
                    p95=np.quantile(work, 0.95),
                    peak=work.max(),
                    seconds=elapsed,
                )
            )
    write("field_certificates", br)
    print("done", len(lev), br[-1], flush=True)


if __name__ == "__main__":
    check()

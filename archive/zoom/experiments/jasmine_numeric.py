"""Independent finite-data tests of a continuum approximation. No human or corpus labels."""

import json
import sys

import numpy as np

from src.jasmine import Decoder, observations, require, witness
from src.jasmine_verify import UNIT, D, bounds
from src.velocity_store import check_seals

from .common import write
from .jasmine_public import CERT, COUNTS
from .reader_replay import records

FILES = ("precision", "query", "pairs")


def problems(m):
    """Point responses, mixtures and differences of mixtures."""
    a = 1 / m
    rng = np.random.default_rng(m + 5967)
    x = np.geomspace(a, 1, 257)
    test = np.r_[0.0, np.geomspace(a / 100, 100, 513), np.inf]
    weights = rng.standard_normal((len(x), 64))
    weights[:, ::2] = np.abs(weights[:, ::2])
    weights /= np.sum(np.abs(weights), axis=0)
    weights = np.column_stack([np.eye(len(x)), weights])
    target = observations(x, test) @ weights
    return x, test, weights, target


def check_case(row, problem):
    m, n, name = row["m"], row["r"], row["method"]
    x, test, w, target = problem
    model = Decoder(1 / m, np.asarray([v / D for v in row["nodes"]]))
    _, _, high = bounds(m, row["nodes"], row["brackets"])
    risk = high / UNIT
    pub = dict(m=m, method=name, additional=n, total=n + 1)
    packed = observations(x, np.r_[0.0, model.gates]) @ w
    decoder = model.coeff(test)
    base = decoder @ packed
    require(np.isfinite(base).all())
    factor = np.abs(decoder).sum(1)
    rounding = np.maximum(abs(base - target) - model.bound(test)[:, None], 0)
    require(
        np.max(rounding / np.maximum(1, factor)[:, None]) < 1e-10, "Ill-formed interpolation law"
    )
    control = model.coeff(np.r_[0.0, model.gates, np.inf])
    require(np.array_equal(control[:-1], np.eye(n + 1)) and not control[-1].any())
    stats = []
    for fmt in ("float64", "float32", "float16"):
        arr = packed.astype(fmt).astype(float)
        est = decoder @ arr
        dev = abs(est - target)
        noise = np.max(abs(arr - packed))
        amp = np.max(abs(est - base))
        require(amp <= (noise + 5e-14) * max(factor))
        stats.append(
            dict(
                **pub,
                dtype=fmt,
                requests=len(test) * w.shape[1],
                point_cases=len(test) * len(x),
                error_bound=risk,
                peak_condition=max(factor),
                worst=dev.max(),
                p99=np.quantile(dev, 0.99),
                mae=dev.mean(),
                point=dev[:, : len(x)].max(),
                mixed=dev[:, len(x) :].max(),
                read_noise=noise,
                propagated=amp,
                noise_bound=max(factor) * noise,
                lost_one_per_million=int((dev > 1e-6).sum()),
            )
        )
    per_query = []
    if name == "best":
        for tag, select in (
            ("all", np.ones(len(test), bool)),
            ("high_dim", test < 1 / m),
            ("near_floor", (test >= 1 / m) & (test <= 100 / m)),
            ("low_dim", test >= 1),
        ):
            per_query.append(
                dict(
                    **pub,
                    part=tag,
                    n=int(select.sum()),
                    columns=w.shape[1],
                    predicted=model.bound(test[select]).max(),
                    actual=abs(base[select] - target[select]).max(),
                    excess=rounding[select].max(),
                    amp=factor[select].max(),
                )
            )
    return stats, per_query


def pairs(row):
    m, n = row["m"], row["r"]
    model = Decoder(1 / m, np.array([i / D for i in row["nodes"]]))
    lo, hi = row["brackets"][n // 2]
    s = (lo + hi) / (2 * D)
    t = (s * s - 1 / m) / (1 - s * s)
    x, b = witness(model, t)
    store = model.store(x, b)
    truth = float(observations(x, [t])[0] @ b)
    radius = float(model.bound([t])[0])
    policy = model.coeff([t])[0]
    err = abs(policy @ store - truth)
    # Opposite signed measures have the same records in exact arithmetic.
    left = 2 * np.maximum(b, 0)
    right = 2 * np.maximum(-b, 0)
    match = np.max(abs(model.store(x, left) - model.store(x, right)))
    require(max(abs(radius - err), match) < 5e-11)
    return dict(
        m=m,
        additional=n,
        total=n + 1,
        atoms=len(b),
        single=max(np.sum(left > 0), np.sum(right > 0)),
        odds=t,
        radius=radius,
        actual=abs(truth),
        record=np.max(abs(store)),
        signed_error=err,
        mismatch=abs(radius - err),
        two_positive_gap=match,
    )


def analyze():
    check_seals(
        "JASMINE-PLAN",
        "JASMINE-MATH",
        "JASMINE-CORE",
        "JASMINE-CODE",
        "JASMINE-CERT",
        "JASMINE-RISK",
        "JASMINE-PROBE",
    )
    precision = []
    query = []
    examples = []
    current = None
    for row in json.loads(CERT.read_bytes())["cases"]:
        if row["method"] == "power" or (row["r"] not in COUNTS and row["method"] != "best"):
            continue
        if current != row["m"]:
            current = row["m"]
            problem = problems(current)
            print("floor", current, flush=True)
        a, b = check_case(row, problem)
        precision.extend(a)
        query.extend(b)
        if row["method"] == "best":
            examples.append(pairs(row))
    return precision, query, examples


def run(cmd):
    require(cmd in ("export", "verify"))
    if cmd == "verify":
        check_seals("JASMINE-PRECISION")
    for name, rows in zip(FILES, analyze(), strict=True):
        title = "jasmine_" + name
        if cmd == "export":
            write(title, rows)
        else:
            old = records(title)
            for x, y in zip(old, rows, strict=True):
                require(x.keys() == y.keys())
                for k, v in y.items():
                    if isinstance(v, str):
                        require(v == x[k])
                    else:
                        require(np.isclose(v, float(x[k]), atol=1e-12, rtol=1e-9))
        print(title, len(rows))


if __name__ == "__main__":
    run(sys.argv[1])

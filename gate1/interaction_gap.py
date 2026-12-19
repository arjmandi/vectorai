"""What fraction of missing variance does an already fitted equation explain?"""

import csv
from collections import defaultdict

import innovation
import numpy as np
import spectral as law
from common import OUTPUT, save_csv, verify
from innovation_data import INDICES, ORDER, path
from innovation_run import cases, location

NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)


def energy(x):
    return float(np.sum(x * x))


def gains(y, prediction, project):
    kept = project(y)
    e = y - kept
    wp = project(prediction)
    w = prediction - wp
    h = wp - kept
    alignment = 2 * float(np.sum(e * w))
    emitted = energy(w)
    damage = energy(h)
    benefit = alignment - emitted - damage
    missed = energy(e)
    observed = energy(y - prediction)
    if not np.isclose(benefit, missed - observed, rtol=1e-8, atol=1e-8):
        raise ArithmeticError("Orthogonal error accounting failed")
    return dict(
        target=energy(y),
        missed=missed,
        observed=observed,
        alignment=alignment,
        emitted=emitted,
        damage=damage,
        off_basis=alignment - emitted,
        benefit=benefit,
    )


def linear_response(y, project, interaction=law.field):
    keep = project(y)
    change = np.zeros_like(y, dtype=float)
    for t, w in zip((NODES + 1) / 2, WEIGHTS / 2, strict=True):
        at = -np.expm1(-law.LAMBDA * t) / law.LAMBDA
        change += w * np.exp(-law.LAMBDA * (1 - t)) * interaction((at / law.A) * keep)
    return change - project(change)


def unpack(key, method, info):
    packet = verify(location(key, method), info["sha256"]).read_bytes()
    if method.startswith("local"):
        basis, code, family = innovation.read(packet)
    else:
        family, n, ids, code = law.read(packet)
        basis = innovation.Basis(ids, np.zeros(n, int))
    return basis, law.endpoint(basis.expand(code), family)


def analyze():
    with (OUTPUT / "exception-outcomes.csv").open(newline="") as stream:
        index = {(r["input"], r["method"]): r for r in csv.DictReader(stream)}
    out = []
    for case in cases():
        key = case["input"]
        y = np.load(verify(path(key), case["sha256"]))
        for kind in ("zoom", "local"):
            results = {}
            rows = []
            reference = None
            for family in law.FAMILIES:
                method = kind + "_" + family
                info = index[key, method]
                basis, z = unpack(key, method, info)
                if reference is None:
                    reference = basis
                    tendency = 2 * float(
                        np.sum((y - basis.project(y)) * linear_response(y, basis.project))
                    )
                else:
                    assert np.array_equal(basis.ids, reference.ids)
                    assert np.array_equal(basis.labels, reference.labels)
                values = gains(y, z, basis.project)
                if not np.isclose(
                    values["observed"], float(info["error_sq"]), rtol=1e-9, atol=1e-10
                ):
                    raise ArithmeticError("Restored error differs")
                results[family] = values
                rows.append(
                    dict(
                        input=key,
                        index=case["index"],
                        order=case["order"],
                        layout=kind,
                        family=family,
                        rank=basis.r + basis.k,
                        slope=tendency,
                        **values,
                    )
                )
            for r in rows:
                r["gain_over_linear"] = results["linear"]["observed"] - r["observed"]
                r["gain_over_direct"] = results["direct"]["observed"] - r["observed"]
                out.append(r)
        if case["order"] == "independent":
            print("verified", case["index"], flush=True)
    return out


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["order"], r["layout"], r["family"]].append(r)
    n = len(INDICES)
    w = np.vstack(
        [np.ones(n), np.random.default_rng(4132634).multinomial(n, np.ones(n) / n, 10000)]
    )
    result = []
    for (order, layout, family), members in groups.items():
        assert tuple(int(r["index"]) for r in members) == INDICES

        def vals(key, members=members):
            return np.array([r[key] for r in members])

        row = dict(
            order=order,
            layout=layout,
            family=family,
            records=n,
            helped=int((vals("off_basis") > 1e-10).sum()),
            better_than_projection=int((vals("benefit") > 1e-10).sum()),
            slope_positive=int((vals("slope") > 1e-10).sum()),
        )
        for key in (
            "alignment",
            "emitted",
            "damage",
            "off_basis",
            "benefit",
            "slope",
            "gain_over_linear",
            "gain_over_direct",
        ):
            pct = 100 * (w @ vals(key)) / (w @ vals("missed"))
            row[key] = pct[0]
            row[key + "_lower"], row[key + "_upper"] = np.quantile(pct[1:], [0.025, 0.975])
        result.append(row)
    assert len(result) == len(ORDER) * 2 * len(law.FAMILIES)
    return result


if __name__ == "__main__":
    rows = analyze()
    save_csv(OUTPUT / "interaction-records.csv", rows)
    save_csv(OUTPUT / "interaction-summary.csv", summarize(rows))

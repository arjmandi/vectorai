"""Verify JS output against Python, the independent C++ count tree and the live archive."""

import json
import subprocess

import numpy as np

from src.brush import Artist, artificial
from src.conserve_curve import Teacher

from .books import OUT
from .field import LAB, payload


def exercise():
    data = payload()
    cases = data["cases"]
    problems = [dict(p=c["p"], j=c["site"], bits=d) for c in cases for d in (0, -4, 4, -0.75, 0.5)]
    extra = np.vstack((artificial(16, False), artificial(16, True), np.eye(33)[[0, -1]]))
    problems.extend(dict(p=p.tolist(), j=i % 32, bits=0) for i, p in enumerate(extra))
    times = [0, 0.0001, 0.1, 0.27, 0.41, 0.5, 0.62, 0.735, 0.90, 0.9876, 1]
    nodes = [1, 2, 7, 32, 128, 4096]
    message = dict(data=data, problems=problems, times=times, nodes=nodes)
    raw = subprocess.run(
        ["node", str(LAB / "field-check.cjs")],
        input=json.dumps(message, allow_nan=False).encode(),
        capture_output=True,
        check=True,
    )
    report = json.loads(raw.stdout)
    rows = report["answers"]
    p = np.asarray([u["p"] for u in rows])
    assert len(rows) == len(problems)
    for problem, x in zip(problems, p, strict=True):
        prob = np.asarray(problem["p"])
        changed = prob[:-1].copy()
        changed[problem["j"]] *= 2 ** problem["bits"]
        changed *= prob[:-1].sum() / (changed.sum() or 1)
        np.testing.assert_allclose(x[:-1], changed, atol=1e-14)
        assert x[-1] == prob[-1]
    net = Artist.load("field", OUT / "brush/field.npz").draw(p)
    truth = Teacher.from_law(p, data["law"]["a"], data["law"]["b"])
    assert np.isclose(p.sum(1), 1).all()
    results = {}
    for h, kind in enumerate(("formula", "neural")):
        fields = [u["fields"][h] for u in rows]
        gold = truth.read if h == 0 else lambda t: (net.gradient(t), net.trajectory(t))
        limits = 2e-13 if h == 0 else 4e-7
        errors = {}

        def check(name, x, y, tolerance=limits, dest=errors):
            xa, ya = np.asarray(x), np.asarray(y)
            assert xa.shape == ya.shape, (name, xa.shape, ya.shape)
            err = np.max(abs(xa - ya))
            assert err < tolerance, (name, err)
            dest[name] = dict(values=xa.size, max_abs=float(err))

        g, z = gold(times)
        check("g", [f["g"] for f in fields], g)
        check("z", [f["z"] for f in fields], z)
        check("final", [f["final"] for f in fields], z[:, -1])
        grid = np.asarray([f["grid"] for f in fields])
        paths = np.asarray([f["paths"] for f in fields])
        selected = grid[np.arange(len(rows)), :, :, [q["j"] for q in problems]]
        check("accumulation", paths, selected, 2e-13)
        for i, n in enumerate(nodes):
            for m, shift in enumerate((0.0, 0.5)):
                t = (np.arange(n) + shift) / n
                # Average the basis first to limit working memory.
                if h == 0:
                    basis = np.polynomial.chebyshev.chebvander(2 * t - 1, 31).mean(0)
                    target = truth.g @ basis
                else:
                    from src.brush import basis

                    target = net.rates @ basis(t, 32).mean(0)
                check(f"grid_{n}_{m}", grid[:, i, m], target)
        results[kind] = errors
    ranking = report["ranking"]
    for i, c in enumerate(cases):
        j = 5 * i
        fee = np.sqrt(c["fee"])
        actual = [truth.read([1])[1][j, 0], net.integral()[j], net.gradient([0])[j, 0]]
        top = [(np.argsort(-values / fee)[:8] + 1).tolist() for values in actual]
        assert ranking[i] == top
    assert len(set(ranking[1][0]) - set(ranking[1][2])) == 2 and ranking[1][0] == ranking[1][1]
    assert len(set(ranking[2][0]) - set(ranking[2][1])) == 2
    assert ranking[4][0][0] != ranking[4][1][0]
    return dict(cases=len(rows), errors=results, ranks=ranking)


if __name__ == "__main__":
    report = exercise()
    (OUT / "field_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    for key, checks in report["errors"].items():
        print(
            key,
            report["cases"],
            sum(t["values"] for t in checks.values()),
            max(t["max_abs"] for t in checks.values()),
        )

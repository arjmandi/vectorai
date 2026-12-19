"""Continue only warning jobs from their witnessed fit. No new test labels."""

import sys
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize

from src.guten import check
from src.lavender import HOME, reopen
from src.lavender_fit import (
    Supervision,
    affine,
    features,
    folds,
    keep,
    normalized,
    objective,
    optimum,
)
from src.sumac_data import table
from src.velocity_store import check_seals

from .common import write
from .lavender_fit import choice
from .lilac_inputs import dataset


def continue_fit(x, y, predict, rec):
    f, kind, penalty, credit = rec["tag"].split("_")
    check(kind in ("log", "joint", "each", "shuffle") and rec["converged"] == "0")
    rho = int(penalty) / 100
    scale = int(credit) / 10
    center, std = normalized(x)
    xx = affine(x, center, std)
    n, k, d = predict.shape
    obs = affine(predict.reshape(n * k, d), center, std)
    base = optimum(xx, y, np.zeros(3 * xx.shape[1]), "log", 0.0, rho)
    start = optimum(xx, y, base.x, kind, scale, rho) if scale else base
    check(sha256(np.r_[center, std, start.x].tobytes()).hexdigest() == rec["sha"])
    check(start.nit == int(rec["steps"]) and start.fun == float(rec["loss"]))
    args = (xx, y.y, y.groups(kind) if scale else None, scale, rho)
    q = minimize(
        objective,
        start.x,
        jac=True,
        method="L-BFGS-B",
        args=args,
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 2000, "maxls": 40},
    )
    check(q.fun <= start.fun + 1e-9 and np.isfinite(q.x).all())
    old, new = [(obs @ a.x.reshape(-1, 3)).argmax(1).reshape(n, k) for a in (start, q)]
    return (
        dict(
            part=rec["part"],
            fold=rec["fold"],
            tag=rec["tag"],
            n=n,
            steps=q.nit,
            converged=int(q.success),
            initial=start.fun,
            improvement=start.fun - q.fun,
            before=np.max(np.abs(start.jac)),
            after=np.max(np.abs(q.jac)),
            **{
                f"changed_{a}": int((old[:, j] != new[:, j]).sum())
                for j, a in enumerate((0, 48, 112, 224))
            },
        ),
        old,
        new,
    )


def audit(part, raw):
    f = folds(raw)
    train = reopen("dev")
    query = train if part == "dev" else reopen("test")
    with np.load(HOME / (part + "-votes.npz")) as d:
        votes = d["votes"]
        tags = d["labels"].tolist()
    results = []
    revised = votes.copy()
    for rec in table("lavender_" + part + "_fit"):
        if rec["converged"] != "0":
            continue
        j = int(rec["fold"])
        fit = np.flatnonzero(f != j)
        test = np.flatnonzero(f == j) if j >= 0 else np.arange(len(votes))
        form = rec["tag"].split("_")[0]
        x = features(train, form)[fit, 1:]
        t = Supervision.make([raw[i] for i in fit])
        z = features(query, form)[test]
        row, before, after = continue_fit(x.reshape(-1, x.shape[-1]), t, z, rec)
        k = tags.index(rec["tag"])
        check(np.array_equal(before, votes[test, :, k]))
        revised[test, :, k] = after
        results.append(row)
        print(part, j, k, row["steps"], row["converged"], flush=True)
    rows = []
    if part == "dev":
        previous = choice(raw, votes, tags)
        check(
            table("lavender_dev_choice")
            == [{k: str(v) for k, v in row.items()} for row in previous]
        )
        for a, b in zip(previous, choice(raw, revised, tags), strict=True):
            rows.append(
                dict(
                    group=a["group"],
                    before=a["name"],
                    after=b["name"],
                    changed=int(a["name"] != b["name"]),
                )
            )
    delta = votes != revised
    changed = keep(votes, query["words"]) != keep(revised, query["words"])
    bounds = []
    for rule, v in (("read", delta), ("keep", changed)):
        for j, k in enumerate((0, 48, 112, 224)):
            m = v[:, j].sum(0)
            bounds.append(
                dict(
                    part=part,
                    rule=rule,
                    width=k,
                    all=int(m.sum()),
                    max_moved=int(m.max()),
                    individual=100 * m.max() / len(v),
                    group=100 * m.max() / (328 if part == "dev" else 2057),
                )
            )
    return results, rows, bounds


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "LAVENDER-FIT-CORE",
        "LAVENDER-FIT-CODE",
        "LAVENDER-DEV-VOTES",
        "LAVENDER-TEST-VOTES",
        "LAVENDER-STABILITY-PLAN",
        "LAVENDER-STABILITY-CODE",
        "LILAC-INPUTS",
    )
    if action == "verify":
        check_seals("LAVENDER-STABILITY")
    raw = dataset("dev")
    a, b, c = audit("dev", raw)
    d, _, e = audit("test", raw)
    for k, item in (("stability", a + d), ("continuation", b), ("bounds", c + e)):
        name = "lavender_" + k
        if action == "export":
            write(name, item)
        check(table(name) == [{k: str(v) for k, v in row.items()} for row in item])
        print("verified", action, k, len(item), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

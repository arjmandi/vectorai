"""Predict sentence changes out of fold, then from training passages only."""

import sys

import numpy as np

from src.catnip_features import FOLDS, HOME, Learner, Store, checksum, design, make_fold, supervised
from src.guten import check
from src.lilac import SPLITS
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write
from .lilac_inputs import requests


def file(part):
    check(part in SPLITS)
    return HOME / (part + "-signals.npz")


def reload(part):
    check_seals("CATNIP-FEATURES")
    (r,) = [row for row in table("catnip_signals") if row["part"] == part]
    check(digest(file(part)) == r["sha"])
    with np.load(file(part)) as f:
        p = f["estimate"]
    panel = Store.from_rows(requests(part))
    check(panel.signature() == (r["features"], r["text"]))
    x = design(panel.x, p)
    check(checksum(x) == r["design"])
    return panel, x


def split(panel, fold, labels, records):
    rank = np.repeat(fold, np.diff(panel.ptr))
    pred = np.full((len(panel.x), 3), np.nan)
    for k in (*range(FOLDS), -1):
        keep = np.where(rank != k)[0]
        fit = Learner(panel.x[keep], [panel.lines[i] for i in keep], labels[keep])
        memo = dict(fold=k, examples=len(keep), **fit.summary())
        if k != -1:
            val = np.where(rank == k)[0]
            pred[val] = fit.predict(panel.x[val], [panel.lines[i] for i in val])
            check(np.isfinite(pred[val]).all())
            # Compare a complete unseen version with the same rows evaluated alone.
            a = panel.location(int(np.where(fold == k)[0][0]))
            solo = fit.predict(panel.x[a], panel.lines[a])
            check(np.allclose(pred[a], solo, rtol=0.0, atol=2e-14))
        records.append(memo)
        print(k, memo["examples"], memo["steps"], memo["coef"], flush=True)
    check(np.isfinite(pred).all())
    return fit, pred


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "CATNIP-PLAN",
        "CATNIP-FIT-PLAN",
        "CATNIP-CORE",
        "CATNIP-MODEL",
        "CATNIP-FIRST-CODE",
        "THISTLE-CORE",
        "BLUEBELL-VIEWS-CODE",
        "LILAC-INPUTS",
        "AZALEA-SCOPE-CODE",
    )
    if action == "verify":
        check_seals("CATNIP-FEATURES")
    HOME.mkdir(exist_ok=True, parents=True)
    from .lilac_inputs import dataset

    training = Store.from_rows(requests("train"))
    raw = dataset("train")
    ids = [r["PassageID"] for r in raw]
    check(len(set(ids)) == 474)
    fold = make_fold(ids)
    edge, members, target, y = supervised(training, raw)
    check(members.shape == (1458, 4) and (np.ptp(fold[members], axis=1) == 0).all())
    records = []
    fit, pred = split(training, fold, y, records)
    summary = []
    for part in SPLITS:
        if part == "train":
            s = training
            p = pred
        else:
            s = Store.from_rows(requests(part))
            p = fit.predict(s.x, s.lines)
            for i in np.linspace(0, len(s.pages) - 1, 11, dtype=int):
                loc = s.location(i)
                check(np.allclose(p[loc], fit.predict(s.x[loc], s.lines[loc]), rtol=0, atol=2e-14))
        z = design(s.x, p)
        if action == "export":
            save(file(part), dict(estimate=p))
        with np.load(file(part)) as source:
            check(np.array_equal(p, source["estimate"]))
        f, t = s.signature()
        row = dict(
            part=part,
            n=len(s.pages),
            sentences=len(p),
            dimension=s.x.shape[1],
            features=f,
            text=t,
            design=checksum(z),
            sha=digest(file(part)),
        )
        summary.append(row)
        print("verified", part, len(p), f, flush=True)
    audit = []
    for j, key in enumerate(("all", "label")):
        for i, k in enumerate(("all", "label", "text")):
            z = pred[:, i]
            truth = y[:, j]
            check(((0 < z) & (z < 1)).all())
            audit.append(
                dict(
                    training=key,
                    head=k,
                    n=len(z),
                    positive=int(truth.sum()),
                    hit=int((truth * (z >= 0.5)).sum()),
                    returned=int((z >= 0.5).sum()),
                    brier=float(np.square(z - truth).mean()),
                    logloss=float(-np.where(truth, np.log(z), np.log1p(-z)).mean()),
                    folds=checksum(fold),
                    answers=checksum(edge, members, target, y),
                )
            )
    for k, rows in (("signals", summary), ("models", records), ("heads", audit)):
        name = "catnip_" + k
        if action == "export":
            write(name, rows)
        check(table(name) == [{k: str(v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Train only on unpaid answers of the first queue. Verify the one-address reduction."""

import sys

import numpy as np

from src import mango, pansy, quince
from src.cherry import COLUMNS, HOME, NAMES, Calibration, bid, select
from src.data import squad
from src.guten import check
from src.pansy_fit import folds
from src.papaya_order import prob
from src.sumac_data import table
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import tokens, write
from .pansy_fit import labeled


def path(stage):
    check(stage in pansy.STAGES)
    return HOME / (stage + "-fit.npz")


def reopen(stage):
    check_seals("CHERRY-" + stage.upper() + "-PREDICTED")
    f = path(stage)
    check({t["sha"] for t in table("cherry_" + stage + "_fit")} == {digest(f)})
    with np.load(f) as z:
        check(tuple(z["names"]) == NAMES)
        return dict(z)


def one(stage):
    obs = pansy.reopen(stage, "input")
    d = mango.reopen(stage)
    state = quince.reopen(stage)
    docs = squad(stage).docs
    priors = prob(state["source"])
    base, rich, weak = (
        priors[quince.NAMES.index(t)] for t in ("blend_75", "gather_field", "rescue_field")
    )
    args = (base, rich, weak, state["opening"], docs, tokens)
    selected, local = select(d, *args)
    ix, lead = selected.T
    check(np.array_equal(lead, obs["chosen"]))
    expected = obs["scores"][0]
    target = expected[:, COLUMNS[1]]
    err = float(np.abs(target - local).max())
    check(err < 1e-14)
    # Quarantine the other seven addresses, even if a public feature was originally archived there.
    disabled = np.arange(8) != lead[:, None]
    for k in ("scores", "choices"):
        d[k][:, disabled] = np.nan
        d[k][1:] = np.nan
    picked, y = select(d, *args)
    check(np.array_equal(picked, selected) and np.array_equal(local, y))
    source = expected.copy()
    source[:, COLUMNS[1]] = local
    return obs, source, dict(available=d["lengths"].sum(1), selected=d["lengths"][ix, lead]), err


def fit(stage):
    train, a, _, _ = one("tune")
    dest, b, counts, err = one(stage)
    scores, correct, group = labeled(train, "tune")
    fold = folds(group)
    pred = np.full((len(NAMES), len(b)), np.nan)
    records = []
    saved = {}
    for i, (name, columns) in enumerate(zip(NAMES, COLUMNS, strict=True)):
        if name == "original":
            pred[i] = dest["raw"][0]
            continue
        x = a if name == "full" else a[:, columns].copy()
        t = b if name == "full" else b[:, columns].copy()
        for k in range(pansy.FOLDS) if stage == "tune" else (-1,):
            chosen = correct & (fold != k)
            use = fold == k if stage == "tune" else np.ones(len(b), bool)
            model, rep = Calibration.fit(x[chosen], scores[0, chosen])
            pred[i, use] = model.apply(t[use])
            delta = max(
                abs(pred[i, j] - model.apply(t[j : j + 1])[0]) for j in np.flatnonzero(use)[::37]
            )
            check(delta < 1e-12)
            if stage == "check":
                for tag in ("center", "scale", "beta"):
                    saved[name + "_" + tag] = getattr(model, tag)
            records.append(
                dict(
                    stage=stage,
                    kind=name,
                    columns=len(columns),
                    fold=k,
                    calibration=int(chosen.sum()),
                    predicted=int(use.sum()),
                    isolated=delta,
                    **rep,
                )
            )
    check(np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all())
    old = pansy.reopen(stage, "prediction")
    prior = old["pred"][0, list(old["names"]).index("local_scores_plain")]
    check(np.allclose(pred[0], prior, rtol=0, atol=1e-11))
    offers = bid(pred)
    opening = pansy.reopen(stage, "opening")
    from src.pansy_rules import schedule

    j, m, u, scale, *_ = schedule(4796)
    check(j == 3 and m == 0 and scale == 1.5)
    check(np.array_equal(offers[0], opening["offers"][m, u] * scale))
    return dict(names=np.array(NAMES), pred=pred, bid=offers, **counts, **saved), records, err


def run(stage, action):
    check(stage in pansy.STAGES and action in ("export", "verify"))
    uid = stage.upper()
    check_seals(
        "CHERRY-PLAN",
        "CHERRY-CORE",
        "CHERRY-FIT-CODE",
        "PANSY-CORE",
        "PANSY-FIT-CODE",
        "PANSY-CALIBRATION",
        "PANSY-OFFERS",
        "MANGO-CORE",
        "QUINCE-CORE",
        "NECTARINE-CORE",
    )
    if action == "verify":
        check_seals("CHERRY-" + uid + "-PREDICTED")
    HOME.mkdir(exist_ok=True)
    data, records, err = fit(stage)
    f = path(stage)
    check(action == "export" or f.exists())
    sha = save(f, data)
    rows = []
    for i, name in enumerate(NAMES):
        rows.append(
            dict(
                stage=stage,
                kind=name,
                columns=len(COLUMNS[i]),
                n=len(data["bid"][i]),
                all_tokens=int(data["available"].sum()),
                one_tokens=int(data["selected"].sum()),
                max_error=err,
                mean=float(data["pred"][i].mean()),
                score=pansy.tag(data["pred"][i]),
                opening=pansy.tag(data["bid"][i]),
                sha=sha,
            )
        )
    for k, items in (("fit", rows), ("calibration", records)):
        name = "cherry_" + stage + "_" + k
        if action == "export":
            write(name, items)
        check(table(name) == [{a: str(v) for a, v in r.items()} for r in items])
    print(stage, action, len(rows), len(records), err, sha, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])

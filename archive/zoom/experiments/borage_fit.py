"""Fit and recompute the original decision targets from new reader observations."""

import hashlib
import sys

import numpy as np

from src.borage import load_models, model_path, public
from src.caraway_rank import params
from src.chervil import FAMILIES, LONG, SHORT, assemble
from src.cumin_read import adapted
from src.guten import check
from src.tulip import digest
from src.velocity_store import check_seals

from .chervil_fit import labels, targets
from .common import write


def examples(stream, encoder=assemble):
    all_x = [[], []]
    all_y = [[], []]
    lengths = []
    cuts = None
    for page, (shard, j, key, t) in zip(stream, labels(), strict=True):
        check((page.shard, page.j, page.s["id"]) == (shard, j, key))
        v = encoder(page)
        if v is None:
            lengths.append([0, 0])
            continue
        y = targets(page, v, t)
        if len(v.tokens):
            if cuts is None:
                cuts = v.ends
            check(cuts == v.ends)
        lengths.append(list(map(len, y)))
        for i, x in enumerate((v.longs, v.tokens)):
            if len(x):
                check(len(x) == len(y[i]))
                all_x[i].append(x)
                all_y[i].append(y[i])
        if len(lengths) % 250 == 0:
            print("pages", len(lengths), flush=True)
    check(len(lengths) == 2615 and cuts is not None)
    return [
        (np.concatenate(x), np.concatenate(y), c)
        for x, y, c in zip(all_x, all_y, cuts, strict=True)
    ], np.asarray(lengths, "i")


def fingerprint(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(str((x.shape, x.dtype.str)).encode())
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def fit(data, lengths, stem="borage"):
    import lightgbm as lgb

    rows = []
    obs = []
    for j, (x, y, cut) in enumerate(data):
        tasks = LONG if j == 0 else SHORT
        check(
            len(x) == len(y) == lengths[:, j].sum()
            and y.shape[1] == len(tasks)
            and np.isfinite(x).all()
        )
        obs.append(
            dict(
                target=tasks[0],
                pages=len(lengths),
                proposals=len(x),
                nonempty=int(np.count_nonzero(lengths[:, j])),
                direct=cut,
                field=x.shape[1],
                sha=fingerprint(lengths, x, y),
            )
        )
        for family in FAMILIES:
            k = cut if family == "direct" else x.shape[1]
            features = np.ascontiguousarray(x[:, :k])
            for i, task in enumerate(tasks):
                rounds = 60 if task in ("yes", "no") else 120
                model = lgb.train(
                    params(), lgb.Dataset(features, label=y[:, i]), num_boost_round=rounds
                )
                check(model.current_iteration() == rounds)
                f = model_path(family, task, stem)
                body = model.model_to_string().encode()
                if not f.exists():
                    with f.open("xb") as dst:
                        dst.write(body)
                check(f.read_bytes() == body)
                rows.append(
                    dict(
                        family=family,
                        task=task,
                        n=len(y),
                        positive=int(y[:, i].sum()),
                        variables=k,
                        trees=rounds,
                        bytes=len(body),
                        sha=digest(f),
                    )
                )
                print(family, task, len(y), rows[-1]["positive"], k, flush=True)
    return {"inputs": obs, "fit": rows}


def run(action):
    check(action in ("export", "verify"))
    check_seals(
        "BORAGE-PLAN",
        "BORAGE-FIT-CODE",
        "CUMIN-TRAINED",
        "CUMIN-READ-CODE",
        "CUMIN-READ-TRAIN",
        "CHERVIL-CORE",
        "CHERVIL-FIT-CODE",
        "CHERVIL-STORE-CODE",
        "CARAWAY-READ-TRAIN",
        "CARAWAY-SCOPES",
        "CARAWAY-RANKINGS",
    )
    if action == "verify":
        check_seals("BORAGE-FITTED")
    data = fit(*examples(adapted("fit")))
    for name, rows in data.items():
        if action == "export":
            write("borage_" + name, rows)
        check(public(name) == [{k: str(v) for k, v in row.items()} for row in rows])
    print("verified", action, len(load_models()))


if __name__ == "__main__":
    run(sys.argv[1])

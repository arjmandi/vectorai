"""Fit and deploy the frozen full-page locators without consulting held-out annotations."""

import sys
from time import perf_counter as clock

import numpy as np

from src.caraway import TRAIN, read, records
from src.caraway import path as source_path
from src.caraway_features import pages
from src.caraway_rank import FAMILY, locate, model_path, observation, params, path, predict
from src.guten import check
from src.tulip import digest, save
from src.velocity_store import check_seals

from .common import write


def training():
    rows = []
    labels = []
    groups = []
    count = 0
    cuts = None
    for r, t in zip(records("source"), records("observations"), strict=True):
        check(r["shard"] == t["shard"])
        if r["split"] != TRAIN:
            continue
        obs = observation(t)
        if cuts is None:
            cuts = obs["cuts"]
        check(np.array_equal(cuts, obs["cuts"]))
        y = np.zeros(len(obs["x"]), "i")
        use = np.full(len(y), -1, dtype="i")
        gen = read(source_path(r["shard"], "gold"), r["gold"])
        for j, ((s, k, _), g) in enumerate(zip(pages(r), gen, strict=True)):
            if k != "fit":
                continue
            count += 1
            check(g["id"] == s["id"])
            a, b = obs["ptr"][j : j + 2]
            use[a:b] = obs["fold"][j]
            mark = g["annotations"]["long_answer"]
            check(len(mark) == 1 and b - a == len(s["candidates"]))
            idx = mark[0]["candidate_index"]
            if idx < 0:
                continue
            check(
                idx < b - a
                and s["candidates"][idx][:2] == [mark[0]["start_token"], mark[0]["end_token"]]
            )
            y[a + idx] = 1
        keep = use >= 0
        rows.append(obs["x"][keep])
        labels.append(y[keep])
        groups.append(use[keep])
    check(count == 2615)
    return np.concatenate(rows), np.concatenate(labels), np.concatenate(groups), cuts


def fit():
    import lightgbm as lgb

    x, y, folds, cuts = training()
    check(set(folds) == set(range(4)) and y.sum() > 0)
    history = []
    for group, cut in zip(FAMILY, cuts, strict=True):
        for k in [-1, 0, 1, 2, 3]:
            t = clock()
            train = folds != k
            data = lgb.Dataset(np.ascontiguousarray(x[train, :cut]), label=y[train])
            model = lgb.train(params(), data, num_boost_round=160)
            f = model_path(group, k)
            body = model.model_to_string().encode()
            if not f.exists():
                with f.open("xb") as out:
                    out.write(body)
            check(f.read_bytes() == body and model.current_iteration() == 160)
            history.append(
                dict(
                    group=group,
                    fold=k,
                    variables=cut,
                    candidates=int(train.sum()),
                    positive=int(y[train].sum()),
                    trees=model.current_iteration(),
                    bytes=len(body),
                    sha=digest(f),
                )
            )
            print(group, k, len(body), round(clock() - t, 3), flush=True)
    return history


def score():
    data = []
    for r, t in zip(records("source"), records("observations"), strict=True):
        start = clock()
        check(r["shard"] == t["shard"])
        d = observation(t)
        keep = np.asarray([k == "fit" for _, k, _ in pages(r)])
        pred = predict(d, keep)
        arrays = locate(d, pred)
        f = path(r["shard"])
        h = save(f, arrays)
        x = arrays["selected"]
        data.append(
            dict(
                shard=r["shard"],
                pages=len(keep),
                oof=int(keep.sum()),
                candidates=len(pred),
                selections=int((x >= 0).sum()),
                controls=arrays["positions"].shape[1],
                bytes=f.stat().st_size,
                sha=h,
            )
        )
        print(r["shard"], f.stat().st_size, round(clock() - start, 3), flush=True)
    return data


def run(which, action):
    check(which in ("fit", "rank") and action in ("export", "verify"))
    check_seals(
        "CARAWAY-LOCATE-PLAN",
        "CARAWAY-SOURCE-CODE",
        "CARAWAY-SOURCES",
        "CARAWAY-OBSERVATION-CODE",
        "CARAWAY-OBSERVATIONS",
        "CARAWAY-RANK-CODE",
    )
    if which == "rank" or action == "verify":
        check_seals("CARAWAY-FITTED")
    if which == "rank" and action == "verify":
        check_seals("CARAWAY-RANKINGS")
    v = fit() if which == "fit" else score()
    if action == "export":
        write("caraway_" + which, v)
    else:
        for x, y in zip(v, records(which), strict=True):
            check(all(str(u) == y[k] for k, u in x.items()))
    print("verified", which, action, len(v))


if __name__ == "__main__":
    run(*sys.argv[1:])

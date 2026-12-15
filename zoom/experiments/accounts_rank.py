"""Learn set scores on cross-fitted hypotheses, comparing free and irreversible reading."""

import argparse
import json
import time
from itertools import product

import numpy as np
from catboost import CatBoostRegressor

from src.data import OUT

from .accounts_data import HOME, books, refs
from .accounts_metrics import normalize, rouge
from .accounts_selection import editors
from .common import write


def bank(ed):
    a, b = set(), set()
    for mix, scale, edge in product([0.05, 0.5, 1.0], [0.6, 1.4], [0.0, 0.8]):
        for kind in ["free", "hierarchy", "independent", "anchor", "lock", "greedy"]:
            small, wide = ed.path(kind, mix=mix, edge=edge, scale=scale)
            a.add(small)
            b.add(wide)
    for k in ["lead", "front"]:
        small, wide = ed.path(k)
        a.add(small)
        b.add(wide)
    for mix in [0.05, 0.5, 1.0]:
        small, wide = ed.path("joint", mix=mix, edge=0.5, scale=1.0, limit=1)
        a.add(small)
        b.add(wide)
    # Include the strongest standalone proposals, plus the first sentence when it fits.
    eligible = [j for j in np.argsort(-ed.y[:, 0, 2]) if ed.words[j] <= ed.caps[0]]
    a.update((int(k),) for k in eligible[:6])
    for first in sorted(a):
        if first:
            b.add(ed.best(1, 0.5, 0.5, 1.0, "linked", first))
    for section in sorted(b):
        # Also examine the best contained headline, conditional on this longer view.
        eligible = [i for i in section if ed.words[i] <= ed.caps[0]]
        if eligible:
            a.add((max(eligible, key=lambda j: ed.y[j, 0, 2]),))
    a = {x for x in a if x} or {()}
    b = {x for x in b if x} or {()}
    return [sorted(a), sorted(b)]


def describe(doc, ed, ids, j):
    n = len(ids)
    m = ed.n
    count = np.array([len(v) for v in ids])
    width = max(1, int(count.max()))
    x = np.array([list(v) + [m] * (width - len(v)) for v in ids])
    legal = x != m
    indicator = np.zeros((n, m + 1), bool)
    indicator[np.arange(n)[:, None], x] = True
    mask = indicator[:, :-1]
    pair = mask[:, :-1] & mask[:, 1:]
    runs = count - pair.sum(1)
    words = mask @ ed.words
    size = mask @ np.array(list(map(len, doc.norm)))
    order = np.arange(n)
    first = x[:, 0]
    last = x[order, np.maximum(0, count - 1)]
    f = [
        count,
        words,
        size,
        runs,
        first,
        last,
        last - first,
        first / m,
        last / m,
        (last - first) / m,
        words / ed.words.sum(),
        count / m,
        mask[:, 0],
        mask[:, -1],
        mask[:, min(1, m - 1)],
        mask[:, min(2, m - 1)],
        mask[:, max(0, m - 2)],
        np.full(n, m),
        np.full(n, ed.words.sum()),
    ]
    for k in [j, 1 - j]:
        z = ed.y[:, k]
        y = mask @ z[:, :3]
        p = pair @ z[:-1, 3:5]
        predicted = np.exp(np.clip(np.median(z[:, 5]), 1.0, 7.0))
        val = np.r_[z, np.zeros((1, 6))][x, :3]
        maxed = np.max(np.where(legal[:, :, None], val, -1.0e6), 1)
        mins = np.min(np.where(legal[:, :, None], val, 1.0e6), 1)
        entries = [
            val[:, 0],
            val[order, np.maximum(0, count - 1)],
            y,
            maxed,
            mins,
            y / np.maximum(count, 1)[:, None],
            y / (size[:, None] + predicted),
            p,
            p / (size[:, None] + predicted),
        ]
        f.extend([v[:, i] for v in entries for i in range(v.shape[1])])
        f.extend(
            [
                np.full(n, predicted),
                size / predicted,
                words / predicted,
                (np.maximum(z[:, 2], 0.0) @ (~mask).T) / m,
            ]
        )
    unique = []
    for path in ids:
        pieces = [doc.norm[i] for i in path]
        terms = [x for u in pieces for x in u]
        para = [int(doc.paragraph[i]) for i in path]
        years = [t for t in terms if len(t) == 4 and t.isnumeric() and t[:2] in {"18", "19", "20"}]
        bigrams = list(zip(terms, terms[1:], strict=False))
        unique.append(
            [
                len(set(terms)),
                len(set(terms)) / max(1, len(terms)),
                len(set(bigrams)) / max(1, len(bigrams)),
                len(set(para)),
                len(years),
                len(set(years)),
                sum(x.isnumeric() for x in terms),
                sum(x in {"it", "this", "that", "she", "he", "they"} for x in terms),
                max((len(t) for t in pieces), default=0),
                min((len(t) for t in pieces), default=0),
            ]
        )
    return np.column_stack([*f, unique]).astype("f")


def prepare(split, docs=None, items=None, dirpath=HOME, train=True):
    if docs is None:
        docs = books(split)
    annotations = refs(split) if train and split == "train" else None
    t = time.perf_counter()
    if items is None:
        items = editors(split, docs)
    xp = [[], []]
    yp = [[], []]
    ptr = [[0], [0]]
    proposals = []
    for i, (doc, ed) in enumerate(zip(docs, items, strict=True)):
        options = bank(ed)
        proposals.append(options)
        for j, paths in enumerate(options):
            xp[j].append(describe(doc, ed, paths, j))
            if annotations is not None:
                r = normalize(annotations[i][j])
                yp[j].extend(
                    rouge([z for k in q for z in doc.norm[k]], r) if r else np.nan for q in paths
                )
            ptr[j].append(ptr[j][-1] + len(paths))
        if (i + 1) % 256 == 0:
            print(
                split, i + 1, ptr[0][-1], ptr[1][-1], round(time.perf_counter() - t, 2), flush=True
            )
    (dirpath / f"bank-{split}.json").write_text(json.dumps(proposals))
    for j in range(2):
        np.savez_compressed(
            dirpath / f"sets-{split}-{j}.npz", X=np.vstack(xp[j]), y=yp[j], ptr=ptr[j]
        )
    return dict(
        split=split,
        docs=len(docs),
        tiny=ptr[0][-1],
        short=ptr[1][-1],
        seconds=time.perf_counter() - t,
    )


def fit(threads, dirpath=HOME):
    rows = []
    for j in range(2):
        with np.load(dirpath / f"sets-train-{j}.npz") as f:
            x, y, ptr = f["X"], f["y"], f["ptr"]
        tick = time.perf_counter()
        good = np.isfinite(y)
        w = np.repeat(1 / np.diff(ptr), np.diff(ptr))[good]
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=360,
            learning_rate=0.07,
            depth=6,
            random_seed=37 + j,
            l2_leaf_reg=6,
            thread_count=threads,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(x[good], y[good], sample_weight=w / w.mean())
        model.save_model(str(dirpath / f"rank-{j}.cbm"))
        rows.append(dict(scale=j, n=int(good.sum()), seconds=time.perf_counter() - tick))
        print(rows[-1], flush=True)
    return rows


def predict(split, dirpath=HOME):
    paths = json.loads((dirpath / f"bank-{split}.json").read_bytes())
    values = []
    for j in range(2):
        with np.load(dirpath / f"sets-{split}-{j}.npz") as f:
            x, ptr = f["X"], f["ptr"]
        net = CatBoostRegressor()
        net.load_model(str(dirpath / f"rank-{j}.cbm"))
        y = net.predict(x, thread_count=2)
        values.append([y[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)])
    for i, path in enumerate(paths):
        tiny, short = [[tuple(p) for p in s] for s in path]
        x, y = [v[i] for v in values]
        valid = np.array([[set(a).issubset(b) for b in short] for a in tiny])
        assert valid.any()
        yield tiny, short, x, y, valid


def decisions(record):
    a, b, x, y, mask = record
    points = {"rank_free": (a[x.argmax()], b[y.argmax()])}
    i = (np.where(mask.any(1), x, -np.inf)).argmax()
    j = (np.where(mask[i], y, -np.inf)).argmax()
    points["rank_greedy"] = (a[i], b[j])
    for weight in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]:
        score = np.where(mask, weight * x[:, None] + y[None, :], -np.inf)
        i, j = np.unravel_index(score.argmax(), score.shape)
        points[f"weight_{weight}"] = (a[i], b[j])
    return points


def select():
    values = {}
    for doc, answers, row in zip(books("dev"), refs("dev"), predict("dev"), strict=True):
        target = [normalize(t) for t in answers]
        for k, path in decisions(row).items():
            values.setdefault(k, []).append(
                [
                    rouge([z for i in p for z in doc.norm[i]], t) if t else np.nan
                    for t, p in zip(target, path, strict=True)
                ]
            )
    grid = []
    for k, x in values.items():
        avg = np.nanmean(x, 0)
        grid.append(
            dict(
                policy=k,
                objective=avg.mean(),
                tiny=avg[0],
                short=avg[1],
                paired=np.nanmean(np.mean(x, 1)),
            )
        )
        print(grid[-1], flush=True)
    write("accounts_rank_grid", grid)
    v = max((z for z in grid if z["policy"].startswith("weight_")), key=lambda z: z["objective"])
    (OUT / "accounts_rank.json").write_text(json.dumps({"key": v["policy"]}, indent=2) + "\n")


def frozen(split):
    key = json.loads((OUT / "accounts_rank.json").read_bytes())["key"]
    for row in predict(split):
        x = decisions(row)
        yield {
            "rank": x[key],
            "rank_equal": x["weight_1.0"],
            "rank_free": x["rank_free"],
            "rank_greedy": x["rank_greedy"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("jobs", nargs="+", choices=["train", "dev", "test", "fit", "select"])
    args = p.parse_args()
    for name in args.jobs:
        if name == "fit":
            write("accounts_rank_fit", fit(args.threads))
        elif name == "select":
            select()
        else:
            write(f"accounts_rank_{name}_prep", [prepare(name)])

"""Fit unit insertion gains in three progressively larger reading contexts."""

import json
import sys
from hashlib import sha256
from time import perf_counter as clock

import numpy as np
from catboost import CatBoostRegressor

from src.data import CACHE
from src.distinction_input import VIEWS, source
from src.distinction_labels import encode, gains, masks, words
from src.distinction_labels import targets as label
from src.native import extension
from src.portrait import ensure
from src.velocity_store import check_seals
from src.word_change import margins

from .address_data import Estimate
from .common import write
from .reader_replay import records
from .story_data import HOME as SHELF
from .story_data import load, targets
from .story_fit import Forecast

HOME = CACHE / "distinction"
SAMPLE = 1400


def inputs(split, bid, edition, ensemble, terms):
    with np.load(SHELF / f"{split}-{bid}-signals.npz") as f:
        ensure(split == "train" or "label" not in f)
        raw = {k: f[k] for k in ("cost", "local", "extra", "central", "adj")}
    return source(edition, raw, ensemble, terms)


def compare(bid, j, units, ref, cost, prior):
    groups = list(map(words, units))
    target = words(ref)
    active = masks(prior, cost, np.random.default_rng(9987 + int(bid)))
    a = clock()
    g, b = gains(groups, target, active)
    mid = clock()
    old, base = margins(groups, target, active)
    end = clock()
    ensure(np.array_equal(g, old[:, :, 0]) and np.array_equal(b, base))
    n, m = len(groups), len(target)
    blocks = max(1, (m + 63) // 64)
    x, _, _ = encode(groups, target)
    return dict(
        book=bid,
        chapter=j + 1,
        source=len(x),
        units=n,
        reference=m,
        draws=len(b),
        new=mid - a,
        old=end - mid,
        new_prefix=(n + 1) * blocks * 8,
        old_prefix=(n + 1) * (m + 1) * 4,
        comparisons=int(g.size),
        changed=int((g != old[:, :, 0]).sum()),
        label_sha=sha256(g.tobytes()).hexdigest(),
    )


def data(limit=None):
    HOME.mkdir(exist_ok=True, parents=True)
    extension("ordered_margins")
    extension("word_change")
    estimates = Estimate()
    predictor = Forecast("flow")
    study = records("address_data")
    inspect = []
    train = []
    diagnostics = []
    t = clock()
    for pos, r in enumerate(study[:limit]):
        bid = r["book"]
        ed = load("train", bid)
        start = clock()
        a = inputs("train", bid, ed, predictor, estimates)
        read = clock()
        ensure(len(a.ranges) == int(r["chapters"]) and len(a.dictionary.index) == int(r["terms"]))
        units = ed.units()
        refs = targets("train", bid)["chapters"]
        result = []
        tested = False
        for j, ((lft, rgt), human) in enumerate(zip(a.ranges, refs, strict=True)):
            sl = slice(lft, rgt)
            seq = [units[v] for v in a.order[sl]]
            rng = np.random.default_rng([73731, int(bid), j])
            if (
                not tested
                and len(inspect) < 24
                and a.cost[sl].sum() < 4500
                and len(human[0].split()) <= 550
            ):
                inspect.append(compare(bid, j, seq, human[0], a.cost[sl], a.prior[sl]))
                tested = True
            y, stat = label(seq, a.prior[sl], a.cost[sl], human, rng)
            diagnostics.append(dict(book=bid, chapter=j + 1, **stat))
            result.append(y)
        y = np.vstack(result)
        ensure(len(y) == len(a.x))
        rng = np.random.default_rng([215927, int(bid)])
        use = np.sort(rng.choice(len(y), min(SAMPLE, len(y)), replace=False))
        path = HOME / f"{bid}-training.npz"
        np.savez(path, x=a.x[use], y=y[use], cost=a.cost[use], order=a.order[use])
        train.append(
            dict(
                book=bid,
                n=len(y),
                chapters=len(refs),
                sample=len(use),
                features=a.x.shape[1],
                design=read - start,
                labels=clock() - read,
                bytes=path.stat().st_size,
                sha=sha256(path.read_bytes()).hexdigest(),
            )
        )
        if limit or pos % 5 == 0:
            print("book", pos, bid, len(y), len(refs), round(clock() - t, 3), flush=True)
    if not limit:
        ensure(len(train) == 128 and len(diagnostics) == 3177 and len(inspect) == 24)
        write("distinction_training", train)
        write("distinction_chapters_fit", diagnostics)
        write("distinction_margins", inspect)
    print("verified", len(train), len(diagnostics), len(inspect), round(clock() - t, 3), flush=True)


def fit():
    check_seals("DISTINCTION-DATA")
    log = records("distinction_training")
    x = np.empty((sum(int(r["sample"]) for r in log), int(log[0]["features"])), "f")
    y = np.empty((len(x), 7), float)
    wt = np.zeros(len(y))
    start = 0
    for r in log:
        f = HOME / (r["book"] + "-training.npz")
        ensure(r["sha"] == sha256(f.read_bytes()).hexdigest())
        with np.load(f) as a:
            n = int(r["sample"])
            use = slice(start, start + n)
            x[use] = a["x"]
            y[use] = a["y"]
            p = np.sqrt(np.clip(a["cost"], 1, 60))
            wt[use] = p / p.sum()
            start += n
    ensure(start == len(y) and np.isfinite(y).all() and (wt > 0).all())
    scale = y.std(0)
    clean = y / scale
    logs = []
    inventory = {}
    for k, index in VIEWS.items():
        t = clock()
        model = CatBoostRegressor(
            loss_function="RMSE" if len(index) == 1 else "MultiRMSE",
            iterations=250,
            learning_rate=0.087,
            depth=6,
            l2_leaf_reg=6,
            random_seed=99457,
            thread_count=1,
            allow_writing_files=False,
            verbose=50,
        )
        model.fit(x, clean[:, index], sample_weight=wt / wt.mean())
        location = HOME / (k + ".cbm")
        model.save_model(str(location))
        h = sha256(location.read_bytes()).hexdigest()
        inventory[k] = dict(digest=h, scale=scale[list(index)].tolist())
        logs.append(
            dict(
                model=k,
                books=len(log),
                observations=len(y),
                features=x.shape[1],
                outputs=len(index),
                seconds=clock() - t,
                bytes=location.stat().st_size,
                sha=h,
            )
        )
        print(k, round(clock() - t, 3), flush=True)
        del model
    meta = HOME / "models.json"
    meta.write_text(json.dumps(inventory, sort_keys=True))
    write(
        "distinction_fit",
        [dict(**row, inventory=sha256(meta.read_bytes()).hexdigest()) for row in logs],
    )


class Models:
    def __init__(self):
        check_seals("DISTINCTION-FIT")
        meta = HOME / "models.json"
        ensure(
            {r["inventory"] for r in records("distinction_fit")}
            == {sha256(meta.read_bytes()).hexdigest()}
        )
        info = json.loads(meta.read_bytes())
        self.tables = {}
        for name in VIEWS:
            f = HOME / (name + ".cbm")
            ensure(sha256(f.read_bytes()).hexdigest() == info[name]["digest"])
            self.tables[name] = (
                CatBoostRegressor().load_model(str(f)),
                np.array(info[name]["scale"]),
            )

    def __call__(self, x):
        return {
            name: model.predict(x, thread_count=1).reshape(len(x), -1) * scale
            for name, (model, scale) in self.tables.items()
        }


if __name__ == "__main__":
    check_seals(
        "DISTINCTION-PLAN",
        "DISTINCTION-SIGNALS",
        "EMPHASIS-CODE",
        "EMPHASIS-LOCAL",
        "PORTRAIT-WRITER",
    )
    ensure(len(sys.argv) == 2 and sys.argv[1] in ("pilot", "data", "fit"))
    if sys.argv[1] == "fit":
        fit()
    else:
        data(3 if sys.argv[1] == "pilot" else None)

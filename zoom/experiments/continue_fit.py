"""Price forecasts. Models for the new holdouts are never fitted on their transcripts."""

import csv
import sys
from time import perf_counter as clock

import numpy as np
import torch
from catboost import CatBoostClassifier
from safetensors.torch import load_file, save_file

from src.audit_policy import trace
from src.data import OUT, RESULTS
from src.rank_forecast import opening
from src.stop_net import MODES, Forecast
from src.stop_path import response, walk

from .witness_data import DEV, read
from .witness_fit import model
from .witness_orders import target

ROOT = OUT / "continuation"
SOURCES = (*DEV, "tune")
SPLITS = (*DEV, "all")
ORDERS = ("cheap", "later")
OFFERS = ("point", "arc")
SEED = (47, 249)
EPOCHS = (4, 12)
FORESTS = ("next", "need", "average", "clairvoyant")


def name(split, order, goal, kind, epoch=None, seed=None):
    lab = f"{split}_{order}_{goal}_{kind}"
    if epoch is None:
        return ROOT / (lab + ".cbm")
    return ROOT / (lab + f"_{epoch}_{seed}.safetensors")


def ordered(c, split, order):
    earlier = model("later", split) if order == "later" else None

    def read_response(i, j):
        return c.raw[i, j, :5]

    t = walk(c.a, read_response, earlier)
    np.testing.assert_array_equal(t.choice, c.score.argmax(1))
    if order == "later":
        ref = trace(c.a, read_response, model=earlier)
        np.testing.assert_array_equal(t.order, ref.order)
        np.testing.assert_array_equal(t.offer[:, 1:], ref.offer[:, 1:])
    else:
        np.testing.assert_array_equal(t.order, opening(c.a))
    return t


def examples(split, order):
    if split not in SPLITS or order not in ORDERS:
        raise ValueError("Check sources")
    inputs = []
    answers = {g: [] for g in OFFERS}
    for task in SOURCES:
        if task == split:
            continue
        c = read(task)
        t = ordered(c, split, order)
        inputs.append(t.x)
        for goal in OFFERS:
            answers[goal].append(response(t.order, target(c, goal)))
    x = np.concatenate(inputs)
    goals = {
        g: {key: np.concatenate([z[key] for z in v]) for key in FORESTS} for g, v in answers.items()
    }
    return x, goals


def record(p, base, kind, start, path, epoch=0, seed=0):
    a = dict(
        **base,
        kind=kind,
        epoch=epoch,
        seed=seed,
        seconds=clock() - start,
        bytes=path.stat().st_size,
    )
    first = not p.exists()
    with p.open("a", newline="") as f:
        out = csv.DictWriter(f, fieldnames=a.keys())
        if first:
            out.writeheader()
        out.writerow(a)
    print(
        *(a[k] for k in ("split", "order", "goal", "kind", "epoch", "seed")),
        round(a["seconds"], 2),
        flush=True,
    )


def neural(base, xt, yt, p):
    n, m, f = xt.shape
    for kind in MODES:
        y = yt[kind if kind in yt else "next"]
        for seed in SEED:
            begin = clock()
            torch.manual_seed(seed)
            mod = Forecast(f, kind)
            mod.normalize(xt)
            opt = torch.optim.AdamW(mod.parameters(), lr=0.003)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
            for e in range(1, 13):
                mod.train()
                for ix in torch.randperm(n).split(256):
                    out = mod.loss(xt[ix], y[ix])
                    opt.zero_grad(set_to_none=True)
                    out.backward()
                    opt.step()
                schedule.step()
                if e in EPOCHS:
                    mod.eval()
                    dest = name(base["split"], base["order"], base["goal"], kind, e, seed)
                    if not torch.isfinite(mod(xt[:128])).all():
                        raise ValueError("Divergence")
                    save_file(mod.state_dict(), str(dest))
                    record(p, base, kind, begin, dest, e, seed)


def train(which, splits):
    if which not in ("neural", "forest"):
        raise ValueError("Unknown estimator")
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for split in splits:
        assert split in SPLITS
        p = RESULTS / f"continuation_{which}_{split}.csv"
        if p.exists():
            raise FileExistsError(p)
        for order in ORDERS:
            x, y = examples(split, order)
            n, m, f = x.shape
            for goal in OFFERS:
                lab = y[goal]
                base = dict(
                    split=split,
                    order=order,
                    goal=goal,
                    n=n,
                    features=f,
                    need=int(lab["next"].sum()),
                )
                if which == "neural":
                    neural(
                        base,
                        torch.from_numpy(x),
                        {k: torch.from_numpy(v) for k, v in lab.items()},
                        p,
                    )
                else:
                    for kind in FORESTS:
                        start = clock()
                        mod = CatBoostClassifier(
                            iterations=128,
                            depth=6,
                            learning_rate=0.08,
                            border_count=64,
                            l2_leaf_reg=4.0,
                            thread_count=2,
                            loss_function="CrossEntropy",
                            random_seed=298601,
                            allow_writing_files=False,
                            verbose=False,
                        )
                        mod.fit(x.reshape(n * m, f), lab[kind].ravel())
                        dest = name(split, order, goal, kind)
                        mod.save_model(str(dest))
                        record(p, base, kind, start, dest)


def load_network(split, order, goal, kind, epoch, seed):
    state = load_file(str(name(split, order, goal, kind, epoch, seed)))
    m = Forecast(state["center"].numel(), kind)
    m.load_state_dict(state)
    return m.eval()


if __name__ == "__main__":
    train(sys.argv[1], tuple(sys.argv[2:]) or SPLITS)

"""Location tests before changing the reader. Positive labels are added only after the fit."""

import json
import time
from itertools import product

import numpy as np
import pandas as pd
import torch

from src.address_kernel import kernel
from src.data import OUT, squad
from src.focus_path import Focus
from src.inside_head import HEADS, STEPS, divergence, partition

from .common import write
from .focus_cpu import Reference
from .inside_data import LAYERS, Data, split_folder
from .inside_fit import Reader, model

WIDTHS = (16, 24, 32, 48, 64, 96)
CHOICE = OUT / "inside" / "choice.json"


def name(k, kind, epoch):
    return f"{k}_{kind}_{epoch}"


@torch.inference_mode()
def predict(data, inputs, kind, net):
    dst = np.empty_like(data.label)
    for _, index, mask, x, prior, future in inputs.blocks():
        if kind == "qa":
            y = net.linear(x, "qa_outputs")
        elif kind == "address":
            y = prior
        elif kind == "teacher":
            y = future
        else:
            y = net(x, prior)
        dst[index[mask.numpy()]] = y[mask].numpy()
    return dst


@torch.inference_mode()
def readings(data, values):
    batch = 64
    order = np.argsort(data.size, kind="stable")
    answer = np.empty((data.n, 6), "f")
    likelihood = np.empty(data.n, "d")
    kl = np.empty(data.n, "d")
    for start in range(0, len(order), batch):
        ix = order[start : start + batch]
        n = data.size[ix]
        good = np.arange(n.max())[None, :] < n[:, None]
        index = data.ptr[ix, None] + np.where(good, np.arange(n.max()), 0)
        raw = values[index]
        z = torch.from_numpy(raw[:, 1:]).double()
        t = torch.from_numpy(data.label[index][:, 1:]).double()
        valid = torch.from_numpy(good[:, 1:])
        loc = np.column_stack(
            [np.arange(len(n)), np.ones_like(n), n, np.zeros((len(n), 2), "i")]
        ).astype("i")
        y = kernel().decode(raw, loc, 30)
        answer[ix] = y
        likelihood[ix] = partition(z, valid)[0].numpy()
        kl[ix] = divergence(z, t, valid, 1.0).numpy()
    return answer, likelihood, kl


def score(data, kind, k, epoch, values, reference, right):
    start = time.perf_counter()
    actual, logz, kl = readings(data, values)
    a = reference[:, 1].astype(int)
    b = reference[:, 2].astype(int)
    left = data.ptr[:-1] + 1 + a
    last = data.ptr[:-1] + b
    nll = logz - values[left, 0] - values[last, 1]
    correct = (reference[:, 1:3] == actual[:, 1:3]).all(1)

    def strength(x):
        return x[:, 3] - 0.5 * x[:, 4]

    rec = dict(
        name=name(k, kind, epoch),
        layer=k,
        kind=kind,
        epoch=epoch,
        pairs=data.n,
        right=right.sum(),
        same=correct.mean(),
        right_same=correct[right].mean(),
        nll=nll.mean(),
        right_nll=nll[right].mean(),
        divergence=kl.mean(),
        strength_mae=np.abs(strength(actual) - strength(reference)).mean(),
    )
    result = {}
    for width in WIDTHS:
        rule = Focus((3,), ((width,),))
        windows = np.array(
            [
                rule.get(values[j + 1 : t])[0]
                for j, t in zip(data.ptr[:-1], data.ptr[1:], strict=True)
            ]
        )
        keep = (a >= windows[:, 0]) & (b <= windows[:, 1])
        rec[f"same_{width}"] = keep.mean()
        rec[f"right_{width}"] = keep[right].mean()
        rec[f"forecast_{width}"] = windows[:, 2].mean()
        result[width] = windows[:, :2].astype("i")
    rec["objective"] = np.mean([rec[f"same_{w}"] for w in WIDTHS[:3]])
    rec["score_seconds"] = time.perf_counter() - start
    return rec, result


def run():
    data = Data("check")
    old = squad("check")
    from .clip_qa import HOME

    with np.load(HOME / "check_main_anchors.npz") as f:
        ids = f["ids"][tuple(data.address.T)]
    right = old.labels[data.address[:, 0]] == ids
    truth = readings(data, data.label)[0]
    net = Reference()
    rows = []
    for k in LAYERS:
        inputs = Reader(data, k)
        jobs = [("qa", 0)]
        if k == LAYERS[0]:
            jobs.extend([("teacher", 0), ("address", 0)])
        jobs.extend(product(HEADS, STEPS))
        for kind, epoch in jobs:
            tag = name(k, kind, epoch)
            before = time.perf_counter()
            forecaster = net if epoch == 0 else model(k, kind, epoch)
            values = predict(data, inputs, kind, forecaster)
            elapsed = time.perf_counter() - before
            np.save(split_folder("check") / f"guess-{tag}.npy", values)
            row, win = score(data, kind, k, epoch, values, truth, right)
            row["forecast_seconds"] = elapsed
            rows.append(row)
            print(
                tag,
                *(
                    round(row[col], 6)
                    for col in ("objective", "same", "same_32", "right_32", "nll", "score_seconds")
                ),
                flush=True,
            )
            write("inside_check", rows)
    df = pd.DataFrame(rows)
    fitted = df[df.epoch > 0]
    best = fitted.sort_values(
        ["objective", "nll", "epoch", "name"], ascending=[False, True, True, True]
    )
    chosen = best.drop_duplicates(["kind", "layer"])
    write("inside_selection", chosen.to_dict("records"))
    choices = {
        k: dict(layer=int(k), kind=group.kind.iloc[0], epoch=int(group.epoch.iloc[0]))
        for k, group in chosen.groupby("layer")
    }
    families = {
        k: {r.kind: int(r.epoch) for r in group.itertuples()}
        for k, group in chosen.groupby("layer")
    }
    CHOICE.write_text(
        json.dumps(dict(first=choices, each=families), indent=2, sort_keys=True) + "\n"
    )
    print(choices, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()

"""Learn a local query-to-sentence distribution on fitting books only."""

import sys
from time import perf_counter as clock

import numpy as np

from src.data import OUT
from src.finish_attention import Attention, Bank, probs, target

from .common import write
from .fragment_design import ROOT as FRAG
from .hop_data import titles
from .turn_inputs import answers
from .volume_data import BASE, full, gold

WEIGHTS = OUT / "finish-attention.npz"
NAMES = ("length", "dense", "lexical", "attention", "sharp", "soft", "neighbor", "permuted")


def bank(j, x):
    return Bank(x, FRAG / f"stage-{j}.npz", BASE / f"bge-{j}.npz")


def examples(j, refs, log):
    if j not in titles("train") + titles("val"):
        raise ValueError("This model cannot train or choose by evaluation answers")
    a = clock()
    x, y = full(j), gold(j)
    b = bank(j, x)
    passages = 0
    exposed = 0
    n = 0
    size = 0
    for i, ids in enumerate(y["target"]):
        q = x["questions"][i]
        response = refs.get(q)
        if not response:
            continue
        for g in ids:
            aligned = y["aligned"][g]
            if len(aligned) != 1:
                continue
            passages += 1
            v, features, lex, dense = b.get(i, aligned[0])
            r = target(v, q, response)
            if r is not None:
                exposed += 1
            if len(v.words) < 2 or r is None:
                continue
            size += len(v.words)
            n += 1
            yield features, np.array(v.words), r, lex, dense
    line = dict(
        book=j,
        questions=len(x["questions"]),
        passages=passages,
        exposed=exposed,
        groups=n,
        sentences=size,
        seconds=clock() - a,
    )
    log.append(line)
    print(line, flush=True)


def tables(data):
    x, w, p, overlap, d = zip(*data, strict=True)
    offsets = np.cumsum([0, *[len(a) for a in w]])
    return tuple(map(np.concatenate, (x, w, p, overlap, d))), offsets


def measure(data, offsets, z, name):
    x, w, p, lex, dense = data
    credit = []
    exact = []
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        t = slice(a, b)
        probs_i = probs(name, w[t], z[t], lex[t], dense[t])
        credit.append(-p[t] @ np.log(probs_i.clip(1e-20)))
        exact.append(p[t][np.argmax(probs_i)])
    return dict(n=len(exact), loss=np.mean(credit), top=np.mean(exact))


def run():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(50219)
    random = np.random.default_rng(546)
    refs = answers()
    logs = []
    group = {}
    for split in ("train", "val"):
        group[split] = tables([v for j in titles(split) for v in examples(j, refs, logs)])
    write("finish_attention_books", logs)
    train, index = group["train"]
    val, val_idx = group["val"]
    x, cost, y, *_ = train
    mean = x.mean(0)
    sd = x.std(0).clip(0.05)
    model = torch.nn.Sequential(
        torch.nn.Dropout(0.08),
        torch.nn.Linear(x.shape[1], 40),
        torch.nn.Tanh(),
        torch.nn.Dropout(0.14),
        torch.nn.Linear(40, 1, bias=False),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)

    def embed(x):
        return torch.from_numpy(((x - mean) / sd).clip(-5.0, 5.0).astype("f"))

    tx = embed(x)
    ty = torch.from_numpy(y.astype("f"))
    tw = torch.from_numpy(np.log(cost).astype("f"))
    held = embed(val[0])
    rows = []
    best = np.inf
    n = len(index) - 1
    lengths = np.diff(index)
    start = clock()
    for epoch in range(1, 21):
        model.train()
        order = random.permutation(n)
        total = 0.0
        for j in range(0, n, 64):
            keys = order[j : j + 64]
            pos = np.arange(lengths[keys].max())
            active = pos < lengths[keys, None]
            names = torch.from_numpy((index[keys, None] + pos).clip(max=len(x) - 1))
            clip = torch.from_numpy(~active)
            out = model(tx[names]).squeeze(-1) + tw[names]
            log = torch.log_softmax(out.masked_fill(clip, -1e9), dim=1)
            loss = -(log * ty[names].masked_fill(clip, 0.0)).sum() / len(keys)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(keys)
        model.eval()
        with torch.no_grad():
            z = model(held).numpy().ravel()
        metrics = measure(val, val_idx, z, "attention")
        update = bool(metrics["loss"] < best)
        if update:
            best = metrics["loss"]
            np.savez(
                WEIGHTS,
                mean=mean,
                sd=sd,
                linear=model[1].weight.detach().numpy().T,
                bias=model[1].bias.detach().numpy(),
                out=model[4].weight.detach().numpy().T,
                epoch=epoch,
            )
            restored = Attention(WEIGHTS).values(val[0])
            np.testing.assert_allclose(z, restored, atol=2e-5, rtol=0.0)
        rows.append(
            dict(
                epoch=epoch,
                fit=n,
                features=x.shape[1],
                train=total / n,
                **metrics,
                update=int(update),
                elapsed=clock() - start,
            )
        )
        print(epoch, total / n, metrics, update, flush=True)
    write("finish_attention_fit", rows)
    z = Attention(WEIGHTS).values(val[0])
    controls = [dict(method=name, **measure(val, val_idx, z, name)) for name in NAMES]
    write("finish_attention_val", controls)
    print(controls, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise ValueError("Use only preassigned fitting and development works")
    run()

"""Cross-layer distillation. Training states and token targets never enter the reader file."""

import argparse
import math
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import orjson

from src.data import CACHE, squad
from src.net import Net
from src.split import Blocks, combine, prepare, projected, restore_weights, upper_keys

from .candidates import sample
from .common import write


def annotations():
    data = orjson.loads((CACHE / "train.json").read_bytes())["data"]
    return {
        q["id"]: [(a["answer_start"], a["answer_start"] + len(a["text"])) for a in q["answers"]]
        for r in data
        for p in r["paragraphs"]
        for q in p["qas"]
    }


def train_labels(d, qs, docs, answers):
    starts = np.full((len(d.ids), 2), -1, dtype="i4")
    for i, ident in enumerate(d.ids):
        j = d.labels[i]
        offset = docs.offset[docs.ptr[j] : docs.ptr[j + 1] - 1]
        for lo, hi in answers[ident]:
            span = np.flatnonzero((offset[:, 1] > lo) & (offset[:, 0] < hi))
            if len(span) and offset[span[-1], 1] >= hi and offset[span[0], 0] <= lo:
                starts[i] = span[[0, -1]] + qs.ptr[i + 1] - qs.ptr[i]
                break
    return starts


def records(net, name, cut, anchor, answers):
    path = CACHE / f"splice-{cut}-{anchor}-{name}.npz"
    d = squad(name)
    if not path.exists():
        t = time.perf_counter()
        q = prepare(net, d.queries, "query", cut, batch=64)
        docs = prepare(net, d.docs, "doc", cut, anchor)
        targets = train_labels(d, q, docs, answers)
        np.savez(
            path,
            q=np.array(q.hidden),
            d=np.array(docs.hidden),
            qp=q.ptr,
            dp=docs.ptr,
            qt=q.token,
            dt=docs.token,
            y=targets,
        )
        print(
            name,
            len(d.docs),
            len(d.ids),
            "located",
            round(np.mean(targets[:, 0] >= 0), 4),
            "encode s",
            round(time.perf_counter() - t, 1),
            flush=True,
        )
    with np.load(path) as a:
        q = Blocks(mx.array(a["q"]), a["qp"], a["qt"])
        docs = Blocks(mx.array(a["d"]), a["dp"], a["dt"])
        y = a["y"]
    mx.eval(q.hidden, docs.hidden)
    pp = np.load(CACHE / f"{name}-rank.npz")["prior"][:, :8]
    return d, q, docs, y, pp


def training_rows(d, rank, rng, limit=0, negative=0.65):
    # Sort later only for padding. All examples preserve the real string and original context.
    use = sample(d, limit)
    right = d.labels[use]
    hard = rank[use][np.arange(len(use)), (rank[use, 0] == right).astype(int)]
    assert np.all(hard != right)
    sub = rng.uniform(size=len(use)) < negative
    return np.concatenate(
        [
            np.column_stack([use, right, np.ones(len(use), int)]),
            np.column_stack([use[sub], hard[sub], np.zeros(sub.sum(), int)]),
        ]
    ).astype("i4")


def loss_terms(y, target, mask, label, positive, temp=1.6):
    # The null location is token 0. Only context tokens and the null are legal.
    t = target.astype(mx.float32)
    y = y.astype(mx.float32)
    z = mask[:, :, None]

    def logprob(x, temperature):
        v = mx.where(z, x / temperature, -1.0e6)
        return v - mx.logsumexp(v, axis=1, keepdims=True)

    teacher = logprob(t, temp)
    student = logprob(y, temp)
    distill = (mx.exp(teacher) * (teacher - student)).sum(axis=1).mean() * temp**2
    jj = mx.maximum(0, label)
    true = mx.take_along_axis(logprob(y, 1.0), jj[:, None, :], axis=1)[:, 0, :]
    # Avoid imposing a false negative if the teacher can read another valid occurrence.
    maxspan = mx.max(mx.where(z, t, -1.0e6)[:, 1:, :], axis=1).sum(axis=1)
    valid = mx.where(positive, label[:, 0] >= 0, maxspan < t[:, 0, :].sum(axis=1) + 3.0)
    hard = -(true.mean(axis=1) * valid.astype(mx.float32)).sum() / mx.maximum(valid.sum(), 1)
    diff = (y - t) ** 2
    score = (diff * z).sum() / (2 * mask.sum()) + diff[:, 0, :].mean()
    return distill + 0.4 * hard + 0.045 * score


def fit(
    names,
    cut=8,
    anchor="short",
    lr=4.0e-5,
    batch=24,
    epochs=1,
    limit=0,
    tag="d8",
    resume=None,
    iterations=0,
):
    mx.random.seed(9931)
    rng = np.random.default_rng(9521)
    teacher = Net("reader")
    net = Net("reader")
    if resume:
        restore_weights(net, CACHE / f"student-{resume}.safetensors", cut, anchor)
    fixed = {k: v for k, v in net.w.items() if not upper_keys(k, cut)}
    weights = {k: v.astype(mx.float32) for k, v in net.w.items() if upper_keys(k, cut)}
    print("parameters", sum(x.size for x in weights.values()), flush=True)
    teacher.w = {**teacher.w, **fixed}
    scale = 64.0

    def objective(w, h, mask, t, legal, labels, pos):
        net.w = {**fixed, **{k: v.astype(mx.float16) for k, v in w.items()}}
        y = projected(net, h, mask, cut)
        return scale * loss_terms(y, t, legal, labels, pos)

    step = mx.value_and_grad(objective)
    opt = optim.AdamW(learning_rate=lr, weight_decay=0.01, bias_correction=True)
    answers = annotations()
    folders = {}
    jobs = []
    for name in names:
        assert name in ["fit", "spare", "extra", "stress"]
        d, q, docs, y, rank = records(net, name, cut, anchor, answers)
        folders[name] = (q, docs, y)
        for _e in range(epochs):
            rows = training_rows(d, rank, rng, limit)
            sizes = q.sized(rows[:, 0]) + docs.sized(rows[:, 1])
            order = np.argsort(sizes + rng.normal(0, 7, len(rows)))
            for i in range(0, len(order), batch):
                sel = rows[order[i : i + batch]]
                if len(sel):
                    jobs.append((name, sel))
    rng.shuffle(jobs)
    if iterations:
        jobs = jobs[:iterations]
    count = len(jobs)
    warm = min(125, max(5, int(count * 0.08)))
    log = []
    t0 = time.perf_counter()
    for i, (name, indices) in enumerate(jobs):
        q, docs, label = folders[name]
        qi, di, positive = indices.T
        h, mask, ids, types, legal = combine(q, docs, qi, di, True)
        y = np.where(positive[:, None].astype(bool), label[qi], 0).astype("i4")
        target = mx.stop_gradient(teacher.forward(ids, types, mask))
        val, grads = step(
            weights, h, mask, target, legal, mx.array(y), mx.array(positive.astype(bool))
        )
        g, mag = optim.clip_grad_norm({k: v / scale for k, v in grads.items()}, 1.0)
        opt.learning_rate = (
            lr
            * min(1, (i + 1) / warm)
            * (0.12 + 0.88 * min(1.0, (count - i) / max(1, count - warm)))
        )
        weights = opt.apply_gradients(g, weights)
        mx.eval(weights, opt.state, mag, val)
        error = val.item() / scale
        if not math.isfinite(error + mag.item()):
            raise ArithmeticError("Unstable gradients")
        log.append(
            dict(
                step=i + 1,
                source=name,
                size=len(qi),
                positive=int(positive.sum()),
                tokens=int(np.sum(q.sized(qi) + docs.sized(di))),
                width=ids.shape[1],
                loss=error,
                norm=mag.item(),
                elapsed=time.perf_counter() - t0,
            )
        )
        if i < 3 or (i + 1) % 100 == 0 or i + 1 == count:
            print(
                "step",
                i + 1,
                "of",
                count,
                "loss",
                round(np.mean([r["loss"] for r in log[-100:]]), 4),
                "norm",
                round(mag.item(), 3),
                "elapsed",
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
        if (i + 1) % 500 == 0 or i + 1 == count:
            tmp = CACHE / f"student-{tag}-next.safetensors"
            mx.save_safetensors(
                str(tmp),
                {k: v.astype(mx.float16) for k, v in weights.items()},
                metadata=dict(cut=str(cut), anchor=anchor, steps=str(i + 1)),
            )
            tmp.replace(CACHE / f"student-{tag}.safetensors")
            write("student_training_" + tag, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--cut", type=int, default=8)
    p.add_argument("--anchor", default="short")
    p.add_argument("--lr", type=float, default=4.0e-5)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--iterations", type=int, default=0)
    p.add_argument("--tag", default="d8")
    p.add_argument("--resume")
    fit(**vars(p.parse_args()))

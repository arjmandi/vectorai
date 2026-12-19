"""Train the three MiniLM readers using only the expanded training split."""

import hashlib
import math
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from src.edge_data import digest
from src.enumeration import DIR, encode, records
from src.enumeration_model import MODELS, Network, emit, loss, partition

from .common import write
from .enumeration_fetch import verify

SEED = 41388
EPOCHS = 4
ROWS = 16
RATE = 3e-5


def weights(name, epoch):
    if name not in MODELS or epoch not in range(1, EPOCHS + 1):
        raise ValueError("Check model and epoch")
    return DIR / f"{name}-{epoch}.safetensors"


def predictions(split, name, epoch):
    if split not in ("reserve", "valid", "probe"):
        raise ValueError("Check observation panel")
    return DIR / f"{split}-{name}-{epoch}.npz"


def restore(name, epoch):
    model = Network(name).initial()
    keys = model.load_state_dict(load_file(weights(name, epoch)), strict=False)
    if keys.missing_keys != ["words.weight"] or keys.unexpected_keys:
        raise ArithmeticError("Incomplete checkpoint")
    return model.eval()


def progress(iteration, total):
    if not 1 <= iteration <= total:
        raise ValueError("Bad learning rate step")
    warm = math.ceil(0.08 * total)
    if iteration <= warm:
        return RATE * iteration / warm
    return RATE * (total - iteration + 1) / (total - warm + 1)


def batches(work, epoch):
    # Break ties randomly. Every chunk of adjacent lengths appears exactly once.
    rng = np.random.default_rng(SEED + epoch)
    order = sorted(rng.permutation(len(work)).tolist(), key=lambda i: work[i][::-1])
    ids = [order[i : i + ROWS] for i in range(0, len(order), ROWS)]
    rng.shuffle(ids)
    return ids


def hash_order(data):
    return hashlib.sha256("\n".join(x.key for x in data).encode()).hexdigest()


def infer(model, inputs):
    work = [x.work() for x in inputs]
    order = sorted(range(len(work)), key=lambda i: work[i][::-1])
    replies = [None] * len(work)
    padded = 0
    for g in partition(work, order, 3072):
        packet, n = emit(model, [inputs[i] for i in g])
        padded += n
        for i, z in zip(g, packet, strict=True):
            replies[i] = z
    return replies, padded


def observe(model, inputs, data, split, epoch):
    start = perf_counter()
    replies, padded = infer(model, inputs)
    duration = perf_counter() - start
    if len(replies) != len(data) or any(
        len(x.x.words) != len(r) for x, r in zip(data, replies, strict=True)
    ):
        raise ArithmeticError("Predictions missing")
    path = predictions(split, model.method, epoch)
    ptr = np.r_[0, np.cumsum(list(map(len, replies)))]
    scores = np.concatenate(replies)
    source = digest(weights(model.method, epoch))
    tmp = path.with_suffix(".stage.npz")
    np.savez_compressed(tmp, ptr=ptr, scores=scores, inventory=hash_order(data), source=source)
    tmp.replace(path)
    return dict(
        observed=split,
        rows=len(data),
        padded_eval=padded,
        words=int(ptr[-1]),
        eval_time=duration,
        minimum=float(scores.min()),
        maximum=float(scores.max()),
        model_hash=source,
        output_hash=digest(path),
    )


def learn(name, take=0):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    verify("MultiSpanQA_expand_data.zip")
    source = list(records("train"))
    if take:
        source = source[:take]
    data = [x for x in source if not x.x.held]
    checks = [x for x in source if x.x.held]
    if not take and (len(data) != 14116 or len(checks) != 1574):
        raise ValueError("Unexpected split")
    del source
    inputs = [encode(x.x) for x in data]
    other = [encode(x.x) for x in checks]
    work = [x.work() for x in inputs]
    print(
        "inventory", name, len(data), len(other), hash_order(data), hash_order(checks), flush=True
    )
    model = Network(name).initial()
    groups = [
        dict(
            params=[v for v in model.parameters() if v.requires_grad and (v.ndim > 1) == decay],
            weight_decay=0.01 if decay else 0.0,
        )
        for decay in [True, False]
    ]
    opt = torch.optim.AdamW(groups, lr=RATE)
    count = math.ceil(len(inputs) / ROWS)
    epochs = 1 if take else EPOCHS
    traces = []
    resume = DIR / f"stage-{name}.pt"
    if not take and resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        traces = state["steps"]
        last = traces[-1]["epoch"]
        if traces[-1]["model_hash"] != digest(weights(name, last)):
            raise ValueError("Wrong saved state")
        model.load_state_dict(restore(name, last).state_dict())
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        print("resume", last, flush=True)
        del state
    for epoch in range(len(traces) + 1, epochs + 1):
        begin = perf_counter()
        model.train()
        meter = []
        actual = 0
        for j, g in enumerate(batches(work, epoch), 1):
            step = (epoch - 1) * count + j
            rate = progress(step, max(epochs * count, 12))
            for group in opt.param_groups:
                group["lr"] = rate
            opt.zero_grad(set_to_none=True)
            value = 0.0
            for part in partition(work, g):
                z, paid = loss(model, [inputs[i] for i in part], [data[i] for i in part])
                obj = z.sum() / len(g)
                value += float(obj.detach())
                obj.backward()
                actual += paid
            norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            )
            opt.step()
            meter.append((value, norm))
            if take or j in (1, 5, 20) or j % 40 == 0 or j == count:
                print(
                    name,
                    epoch,
                    j,
                    count,
                    round(perf_counter() - begin, 3),
                    actual,
                    round(value, 6),
                    round(norm, 5),
                    flush=True,
                )
        spent = perf_counter() - begin
        model.eval()
        totals = np.asarray(meter)
        print("epoch", name, epoch, spent, actual, totals.mean(0), flush=True)
        if take:
            out, paid = infer(model, other)
            print("observed", name, len(out), paid, flush=True)
            continue
        path = weights(name, epoch)
        temp = path.with_suffix(".stage")
        save_file({k: v for k, v in model.state_dict().items() if k != "words.weight"}, temp)
        temp.replace(path)
        fields = observe(model, other, checks, "reserve", epoch)
        row = dict(
            name=name,
            epoch=epoch,
            fit=len(data),
            updates=count,
            seconds=spent,
            padded=actual,
            mean_loss=totals[:, 0].mean(),
            mean_grad=totals[:, 1].mean(),
            max_grad=totals[:, 1].max(),
            seed=SEED,
            **fields,
        )
        print(row, flush=True)
        traces.append(row)
        write(f"enumeration_{name}_fit", traces)
        temp = resume.with_suffix(".stage.pt")
        torch.save(dict(optimizer=opt.state_dict(), steps=traces, rng=torch.get_rng_state()), temp)
        temp.replace(resume)


if __name__ == "__main__":
    learn(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)

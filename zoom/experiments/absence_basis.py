"""Frozen semantic embedding of an open question, followed by matched fact writers."""

import sys
from time import perf_counter

import numpy as np
import torch

from src.absence import HOME
from src.absence_basis import BGE, Basis, pattern
from src.absence_field import Panel, nll

from .absence_data import entries
from .absence_tokens import where
from .common import write
from .fact_fit import persist

METHODS = ("flow", "local", "joint")


def names(fold, job):
    return [pattern(v.request()) for v in entries(fold, job)]


def lookup(fold, job):
    data = torch.from_numpy(np.load(HOME / "requests.npy"))
    i = np.load(HOME / f"patterns-{fold}-{job}.npy")
    return data[torch.from_numpy(i.astype("l"))]


def encode(threads=1):
    torch.set_num_threads(threads)
    start = perf_counter()
    labels = {}
    counts = []
    for fold in range(10):
        for job in ("fit", "check", "dev", "test"):
            requests = names(fold, job)
            addresses = np.asarray([labels.setdefault(r, len(labels)) for r in requests], "i")
            np.save(HOME / f"patterns-{fold}-{job}.npy", addresses)
            counts.append(dict(fold=fold, split=job, n=len(addresses), unique=len(set(requests))))
    stop = perf_counter()
    model = BGE().initial()
    init = perf_counter()
    values = model.queries(list(labels))
    end = perf_counter()
    np.save(HOME / "requests.npy", values.numpy())
    write("absence_templates", counts)
    print(
        len(labels), round(stop - start, 3), round(init - stop, 3), round(end - init, 3), flush=True
    )


def checkpoint(fold, mode):
    return HOME / f"basis-{fold}-{mode}.safetensors"


def restore(fold, mode, threads=2, fast=True):
    from safetensors.torch import load_file

    torch.set_num_threads(threads)
    model = Basis(mode).initial()
    result = model.load_state_dict(load_file(checkpoint(fold, mode)), strict=False)
    if result.missing_keys != ["words.weight"] or result.unexpected_keys:
        raise KeyError("Unexpected checkpoint")
    model.eval()
    return model.compile_table() if fast else model


def train(fold, rule, threads=2, epochs=4, seed=98514):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    here = f"basis_{fold}_{rule}"
    data = Panel.load(where(fold, "fit", "base"))
    q = lookup(fold, "fit")
    plans = [data.plan(seed + i) for i in range(epochs)]
    total = sum(map(len, plans))
    model = Basis(rule).initial().train()
    free = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in free)
    opt = torch.optim.AdamW(free, lr=0.0016, weight_decay=0.012)
    step = 0
    history = []
    for epoch, batches in enumerate(plans, 1):
        seen = tokens = 0
        cost = 0.0
        start = perf_counter()
        for rows in batches:
            ids, shape, _, valid, mark = data.training(rows)
            opt.zero_grad(set_to_none=True)
            z = nll(model(ids, shape, q[rows]), valid, mark, "many").mean()
            if not torch.isfinite(z):
                raise ArithmeticError("Nonfinite loss")
            z.backward()
            torch.nn.utils.clip_grad_norm_(free, 1.0, error_if_nonfinite=True)
            step += 1
            base = min(1.0, step / 75, max(0.08, (total - step) / (0.8 * total)))
            opt.param_groups[0]["lr"] = 0.0016 * base
            opt.step()
            seen += len(rows)
            tokens += ids.numel()
            cost += len(rows) * float(z.detach())
        end = perf_counter()
        print(here, epoch, seen, round(end - start, 3), round(cost / seen, 4), flush=True)
        history.append(
            dict(
                fold=fold,
                method=rule,
                seed=seed,
                threads=threads,
                epoch=epoch,
                examples=seen,
                total_tokens=tokens,
                trainable=count,
                training_s=end - start,
                nll=cost / seen,
            )
        )
        if epoch == epochs:
            target = checkpoint(fold, rule)
            tmp = target.with_suffix(".temporary")
            persist(model, tmp)
            tmp.replace(target)
        write(f"absence_{here}_fit", history)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "encode":
            encode()
        else:
            for mode in METHODS:
                train(int(job), mode)

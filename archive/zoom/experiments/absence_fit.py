"""Train the fixed-property writers against presence and literal positions."""

import sys
from time import perf_counter

import numpy as np
import torch

from src.absence import HOME
from src.absence_field import Panel, nll
from src.flow_model import Flow

from .absence_tokens import where
from .common import write
from .fact_fit import persist

WIDTH, DEPTH, SEED = 64, 4, 16231
OBJECTIVES = ("many", "ends", "one")


def name(rule, loss):
    if rule not in ("flow", "local") or loss not in OBJECTIVES:
        raise ValueError("Check writer")
    return f"absence_{rule}_{loss}"


def restore(rule, loss, fast=True):
    from safetensors.torch import load_file

    model = Flow(WIDTH, DEPTH, rule).initial()
    keys = model.load_state_dict(
        load_file(HOME / (name(rule, loss) + ".safetensors")), strict=False
    )
    if keys.missing_keys != ["words.weight"] or keys.unexpected_keys:
        raise KeyError("Unexpected checkpoint")
    model.eval()
    return model.compile_table() if fast else model


def objective(model, panel, rows, kind):
    ids, shape, role, valid, mark = panel.training(rows)
    out = model(ids, shape)
    z = out.permute(0, 2, 1, 3)[torch.arange(len(rows)), role]
    return nll(z, valid, mark, kind), ids.numel()


@torch.inference_mode()
def monitor(model, panel, kind, cap):
    values = []
    model.eval()
    for batch in panel.plan(SEED, cap, train=False):
        rows = batch[panel.data["usable"][batch]]
        if len(rows):
            values.append(objective(model, panel, rows, kind)[0].numpy())
    return float(np.concatenate(values).mean())


def run(rule, loss, threads=2, epochs=4, capacity=4096):
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    stage = name(rule, loss)
    fit = Panel.load(where("closed", "fit", "closed"))
    check = Panel.load(where("closed", "check", "closed"))
    plans = [fit.plan(SEED + i, capacity) for i in range(epochs)]
    total = sum(map(len, plans))
    model = Flow(WIDTH, DEPTH, rule).initial()
    free = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in free)
    opt = torch.optim.AdamW(free, lr=0.0016, weight_decay=0.012)
    step = 0
    history = []
    for epoch, batches in enumerate(plans, 1):
        model.train()
        seen = pos = 0
        cost = 0.0
        start = perf_counter()
        for i, rows in enumerate(batches, 1):
            opt.zero_grad(set_to_none=True)
            z, n = objective(model, fit, rows, loss)
            point = z.mean()
            if not torch.isfinite(point):
                raise ArithmeticError("Nonfinite loss")
            point.backward()
            torch.nn.utils.clip_grad_norm_(free, 1.0, error_if_nonfinite=True)
            step += 1
            scale = min(1.0, step / 160, max(0.08, (total - step) / (0.8 * total)))
            opt.param_groups[0]["lr"] = 0.0016 * scale
            opt.step()
            seen += len(rows)
            pos += n
            cost += len(rows) * float(point.detach())
            if i == 1 or i % 250 == 0:
                print(
                    stage,
                    epoch,
                    i,
                    len(batches),
                    round(perf_counter() - start, 3),
                    round(cost / seen, 4),
                    flush=True,
                )
        end = perf_counter()
        check_nll = monitor(model, check, loss, capacity)
        result = dict(
            name=stage,
            parameters=count,
            seed=SEED,
            threads=threads,
            epoch=epoch,
            n=seen,
            padded_tokens=pos,
            train_nll=cost / seen,
            check_nll=check_nll,
            seconds=end - start,
            monitor=perf_counter() - end,
        )
        if epoch == epochs:
            persist(model, HOME / (stage + ".safetensors"))
        history.append(result)
        print(result, flush=True)
        write(stage + "_fit", history)


if __name__ == "__main__":
    for job in sys.argv[1:] or OBJECTIVES:
        for mode in ("flow", "local"):
            run(mode, job)

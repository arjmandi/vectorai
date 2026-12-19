"""Matched fine-tuning on each relation fold independently, with a warmup on fitting rows only."""

import sys
from time import perf_counter

import torch

from src.absence import HOME
from src.absence_field import Panel
from src.absence_model import HALTS, Deep

from .absence_tokens import where
from .common import write


def checkpoint(fold):
    return HOME / f"open-{fold}-depth.safetensors"


def restore(fold, threads=2):
    from safetensors.torch import load_file

    torch.set_num_threads(threads)
    model = Deep().initial()
    if fold is not None:
        model.heads.load_state_dict(load_file(checkpoint(fold)), strict=True)
    return model.eval()


def run(fold, threads=2, epochs=2, seed=61086, cap=3072, pilot=False):
    from safetensors.torch import save_file

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    here = f"depth_{fold}"
    data = Panel.load(where(fold, "fit", "joint"))
    plans = [data.plan(seed + i, cap, maximum=64) for i in range(epochs)]
    total = sum(map(len, plans))
    model = Deep().initial().train()
    high = {
        "ends": 2.5e-5,
        "many": 2.5e-5,
        "early_linear": 0.0015,
        "mid_linear": 0.0015,
        "early_flow": 0.001,
        "mid_flow": 0.001,
    }
    opt = torch.optim.AdamW(
        [dict(params=model.heads[k].parameters(), lr=high[k]) for k in HALTS], weight_decay=0.01
    )
    count = sum(p.numel() for p in model.heads.parameters())
    prec = sum(p.numel() for p in model.basis.parameters())
    groups = list(model.heads.values())
    step = 0
    history = []
    for epoch, batches in enumerate(plans, 1):
        cost = dict.fromkeys(HALTS, 0.0)
        seen = tokens = 0
        start = perf_counter()
        for b, rows in enumerate(batches, 1):
            ids, shape, _, valid, mark = data.training(rows)
            opt.zero_grad(set_to_none=True)
            losses = model.losses(ids, shape, valid, mark)
            z = torch.stack([losses[k].mean() for k in HALTS])
            if not torch.isfinite(z).all():
                raise ArithmeticError("Nonfinite training log probability")
            z.sum().backward()
            step += 1
            base = min(1.0, step / (0.08 * total), max(0.10, (total - step) / (0.8 * total)))
            for key, group, head in zip(HALTS, opt.param_groups, groups, strict=True):
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                group["lr"] = high[key] * base
            opt.step()
            seen += len(rows)
            tokens += ids.numel()
            for k, loss in zip(HALTS, z.detach().tolist(), strict=True):
                cost[k] += loss * len(rows)
            if b in (1, 5, 20) or b % 100 == 0 or b == len(batches):
                s = perf_counter() - start
                print(
                    here,
                    epoch,
                    b,
                    len(batches),
                    round(s, 2),
                    round(tokens / s),
                    *[round(v / seen, 4) for v in cost.values()],
                    flush=True,
                )
            if pilot and b == 5:
                return
        end = perf_counter()
        history.append(
            dict(
                fold=fold,
                seed=seed,
                threads=threads,
                epoch=epoch,
                examples=seen,
                total_tokens=tokens,
                trainable=count,
                shared=prec,
                training_s=end - start,
                **{k: v / seen for k, v in cost.items()},
            )
        )
        if epoch == epochs:
            target = checkpoint(fold)
            tmp = target.with_suffix(".temporary")
            save_file(
                {k: v.detach().contiguous() for k, v in model.heads.state_dict().items()}, tmp
            )
            tmp.replace(target)
        write(f"absence_{here}_fit", history)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(int(job) if job != "pilot" else 0, pilot=job == "pilot")

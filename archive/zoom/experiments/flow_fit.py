"""Matched fitting of token flow and finite-range interpolation from the same training rows."""

import sys
from time import perf_counter

import torch

from src.flow_model import Flow

from .common import write
from .fact_data import WORK
from .fact_fit import Library, persist


def tune(method, width, depth, epochs, threads, seed, capacity=4096, trial=0):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    here = f"{method}_{width}_{depth}_{seed}"
    data = Library("fit")
    validation = Library("probe")
    plans = [data.plan(seed + i, capacity) for i in range(epochs)]
    steps = sum(map(len, plans))
    model = Flow(width, depth, method).initial()
    free = [p for p in model.parameters() if p.requires_grad]
    count = sum(p.numel() for p in free)
    opt = torch.optim.AdamW(free, lr=0.0016, weight_decay=0.012)
    records = []
    step = 0
    for epoch, batches in enumerate(plans):
        model.train()
        seen = pos = 0
        total = 0.0
        begin = perf_counter()
        for i, docs in enumerate(batches):
            batch = data.gather(docs)
            opt.zero_grad(set_to_none=True)
            z = batch.score(model, "span")
            if not torch.isfinite(z):
                raise ArithmeticError("Nonfinite loss")
            z.backward()
            torch.nn.utils.clip_grad_norm_(free, 1.0, error_if_nonfinite=True)
            step += 1
            scale = min(1.0, step / 160, max(0.08, (steps - step) / (0.8 * steps)))
            opt.param_groups[0]["lr"] = 0.0016 * scale
            opt.step()
            total += float(z.detach()) * len(batch.labels)
            seen += len(batch.labels)
            pos += batch.ids.numel()
            if (i + 1) % 500 == 0 or i in (0, 49) or step == trial:
                elapsed = perf_counter() - begin
                print(
                    here,
                    epoch + 1,
                    i + 1,
                    len(batches),
                    round(elapsed, 3),
                    round(pos / elapsed),
                    round(total / seen, 4),
                    flush=True,
                )
            if step == trial:
                return
        end = perf_counter()
        target = WORK / f"{here}_{epoch + 1}.safetensors"
        persist(model, target)
        result = validation.monitor(model, "span", limit=4096)
        row = dict(
            model=here,
            epoch=epoch + 1,
            seed=seed,
            capacity=capacity,
            threads=threads,
            padded=pos,
            training=seen,
            training_nll=total / seen,
            batches=len(batches),
            seconds=end - begin,
            validation_s=perf_counter() - end,
            parameters=count,
            bytes=target.stat().st_size,
            **result,
        )
        records.append(row)
        write(here + "_fit", records)
        print(row, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        for w in [64, 96, 128]:
            tune("flow", w, 4, 4, 2, 1856, 4096, 100)
    else:
        tune(sys.argv[1], *map(int, sys.argv[2:]))

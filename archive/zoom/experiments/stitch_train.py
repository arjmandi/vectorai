"""Fit upper QA layers and the query/document adapters on independent retrieval states."""

import argparse
import hashlib
import math
import time

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn.functional import pad

from .aperture_head import FIT, Pairs
from .common import write
from .distill import Examples
from .stitch_align import BRIDGE, CUTS
from .stitch_net import FOLDER, MAIN, Reader, get_batch, objective


def path(cut, mode="trained"):
    return FOLDER / f"{mode}_{cut}.safetensors"


def chunks(examples, rows, batch, random=None):
    """Shuffle small length-similar batches. No future request is visible as a feature."""
    lengths = examples.d.length[rows[:, 1]] + examples.q.length[rows[:, 0]]
    if random is not None:
        lengths = lengths + random.normal(0, 5, len(lengths))
    ix = np.argsort(lengths, kind="stable")
    return [rows[ix[i : i + batch]] for i in range(0, len(ix), batch)]


@torch.inference_mode()
def inspect(net, examples, trial, batch, kind, epoch, bits=8):
    net.eval()
    total = 0.0
    records = []
    t = time.perf_counter()
    for data in chunks(examples, trial, batch):
        x, y = get_batch(examples, data)
        z = net(*x, bits=bits)
        total += float(objective(z, y)) * len(data)
        hit = z.argmax(1) == y
        span = hit.all(1)
        yes = y[:, 0] > 0
        correct = (z.argmax(1) > 0).all(1) == yes
        records.append(torch.column_stack([hit, span, yes, correct]))
    base = torch.cat(records)
    sel = base[:, 3] > 0
    return dict(
        cut=net.cut,
        mode=kind,
        epoch=epoch,
        bits=bits,
        n=len(base),
        loss=total / len(base),
        positive=int(sel.sum()),
        exact=base[:, 2].float().mean().item(),
        span=base[sel, 2].float().mean().item(),
        null=base[~sel, 2].float().mean().item(),
        start=base[sel, 0].float().mean().item(),
        end=base[sel, 1].float().mean().item(),
        classified=base[:, 4].float().mean().item(),
        seconds=time.perf_counter() - t,
    )


def train(cut=MAIN, epochs=5, batch=24, smoke=False):
    torch.manual_seed(52145)
    rng = np.random.default_rng(85671)
    use = FIT[:1] if smoke else FIT
    valid = Pairs("tune").labels()
    test = valid.train(np.random.default_rng(745), neg=0.4, limit=96 if smoke else 1536)
    table = []
    progress = []
    net = Reader(cut)
    tag = f"stitch_{cut}"
    start = time.perf_counter()

    def audit(name, step):
        found = inspect(net, valid, test, batch, name, step)
        table.append(found)
        print(
            name,
            step,
            *(round(found[k], 5) for k in ("loss", "exact", "span", "null", "seconds")),
            flush=True,
        )
        if not smoke:
            write(tag + "_check", table)
        return found["loss"]

    audit("identity", 0)
    with np.load(BRIDGE) as f:
        net.seed(f)
    best = audit("mapped", 0)
    if not smoke:
        save_file(net.state_dict(), str(path(cut)))
    base = list(net.blocks.parameters())
    adapters = [p for name, p in net.named_parameters() if not name.startswith("blocks.")]
    groups = [dict(params=base, lr=6.0e-5), dict(params=adapters, lr=2.0e-4)]
    opt = torch.optim.AdamW(groups, weight_decay=0.012, eps=1.0e-7)
    settings = (6.0e-5, 2.0e-4)
    seen = 0
    updates = 0
    size = 0
    # Retain all four title groups in CPU memory for cross-group randomization.
    pool = [Examples(split) for split in use]
    for epoch in range(1, epochs + 1):
        schedule = []
        for j, s in enumerate(pool):
            rows = s.train(rng, neg=0.45, limit=320 if smoke else None)
            schedule.extend((j, data) for data in chunks(s, rows, batch, rng))
        rng.shuffle(schedule)
        size = size or len(schedule) * epochs
        net.train()
        train_loss = gradients = 0.0
        samples = 0
        t = time.perf_counter()
        for i, (j, rows) in enumerate(schedule, 1):
            examples = pool[j]
            x, y = get_batch(examples, rows)
            soft, visible = examples.targets(rows, x[2].shape[1])
            if not torch.equal(pad(x[3], (1, 0), value=True), visible):
                raise ValueError("Student and teacher visibility differ")
            scale = min(1.0, (updates + 1) / min(250, max(size // 10, 1)))
            scale *= 0.20 + 0.40 * (1 + math.cos(math.pi * updates / size))
            for group, initial in zip(opt.param_groups, settings, strict=True):
                group["lr"] = initial * scale
            opt.zero_grad(set_to_none=True)
            out = net(*x, bits=8)
            val = objective(out, y, soft, visible)
            val.backward()
            step = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            samples += len(rows)
            updates += 1
            seen += len(rows)
            train_loss += float(val.detach()) * len(rows)
            gradients += float(step) * len(rows)
            if i in (2, 20) or i % 200 == 0:
                print(
                    "train",
                    cut,
                    epoch,
                    i,
                    len(schedule),
                    round(train_loss / samples, 4),
                    round(gradients / samples, 3),
                    round(time.perf_counter() - t, 1),
                    flush=True,
                )
        elapsed = time.perf_counter() - t
        loss = audit("trained", epoch)
        if loss < best and not smoke:
            tmp = path(cut).with_suffix(".part")
            save_file(net.state_dict(), str(tmp))
            tmp.replace(path(cut))
        progress.append(
            dict(
                cut=cut,
                epoch=epoch,
                examples=samples,
                batches=len(schedule),
                total=seen,
                fit=train_loss / samples,
                avg_gradient=gradients / samples,
                held=loss,
                improved=int(loss < best),
                seconds=elapsed,
                elapsed=time.perf_counter() - start,
            )
        )
        best = min(best, loss)
        if not smoke:
            write(tag + "_fit", progress)
    if not smoke:
        data = path(cut).read_bytes()
        write(
            tag + "_model",
            [
                dict(
                    cut=cut,
                    best=best,
                    parameters=sum(p.numel() for p in net.parameters()),
                    bytes=len(data),
                    digest=hashlib.sha256(data).hexdigest(),
                )
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--cut", type=int, choices=CUTS, default=MAIN)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    train(args.cut, 1 if args.smoke else args.epochs, args.batch, args.smoke)

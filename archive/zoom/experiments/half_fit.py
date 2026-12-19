"""Fit and emit a four-way contrast at a common fixed depth. No evaluation labels."""

import hashlib
import sys
from time import perf_counter

import numpy as np
import torch

from src.absence import HOME
from src.absence_field import Panel
from src.half import NAMES, Half, loss

from .absence_depth import restore as full
from .absence_offer import emit, save
from .absence_tokens import where
from .common import write


def checkpoint(fold, name):
    if name not in NAMES or not 0 <= fold < 10:
        raise ValueError("Check fold and objective")
    return HOME / f"half-{fold}-{name}.safetensors"


def evidence(fold, key):
    if key not in ("ends", "many"):
        raise ValueError("Only final heads")
    return HOME / f"half-{fold}-{key}-teacher.npy"


def student(fold, name):
    from safetensors.torch import load_file

    model = Half().initial()
    keys = model.load_state_dict(load_file(checkpoint(fold, name)), strict=False)
    if keys.missing_keys != ["words.weight"] or keys.unexpected_keys:
        raise ValueError("Corrupt student")
    return model.eval()


@torch.inference_mode()
def prepare(fold, threads):
    data = Panel.load(where(fold, "fit", "joint"))
    tick = perf_counter()
    model = full(fold, threads)
    start = perf_counter()
    keys = ("ends", "many")
    raw = {k: np.full((data.ptr[-1], 2), np.nan, np.float32) for k in keys}
    padded = 0
    for rows in data.plan(0, 4096, False):
        ids, shape, _, idx = data.bundle(rows)
        padded += ids.numel()
        mask = shape != 0
        x = model.middle(model.start(ids, shape), mask)
        for k in keys:
            score = model.answer(k, x, mask).numpy()
            raw[k][idx[mask.numpy()]] = score[mask.numpy()]
    seconds = perf_counter() - start
    report = []
    for k in keys:
        if not np.isfinite(raw[k]).all():
            raise ArithmeticError("Missing or non-finite target")
        dest = evidence(fold, k)
        tmp = dest.with_suffix(".temporary.npy")
        np.save(tmp, raw[k])
        tmp.replace(dest)
        report.append(
            dict(
                fold=fold,
                branch=k,
                n=data.n,
                tokens=int(data.ptr[-1]),
                padded=padded,
                threads=threads,
                shared_load_s=start - tick,
                both_teacher_s=seconds,
                file_bytes=dest.stat().st_size,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
        )
    write(f"half_{fold}_targets", report)
    print("prepared", fold, padded, round(seconds, 3), flush=True)


def train(fold, name, threads, seed=61086, cap=3072, epochs=2, lr=4e-5, pilot=False):
    from safetensors.torch import save_file

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    data = Panel.load(where(fold, "fit", "joint"))
    teacher = None
    if name.startswith("taught"):
        teacher = np.load(evidence(fold, name.split("_")[1]))
        if teacher.shape != (data.ptr[-1], 2) or not np.isfinite(teacher).all():
            raise ArithmeticError("Incomplete teacher")
    plans = [data.plan(seed + i, cap, maximum=64) for i in range(epochs)]
    total = sum(map(len, plans))
    model = Half().initial().train()
    free = [x for x in model.parameters() if x.requires_grad]
    count = sum(x.numel() for x in free)
    opt = torch.optim.AdamW(free, lr=lr, weight_decay=0.01)
    step = 0
    history = []
    for epoch, batches in enumerate(plans, 1):
        seen = tokens = 0
        costs = np.zeros(3)
        start = perf_counter()
        for b, rows in enumerate(batches, 1):
            ids, shape, _, idx = data.bundle(rows)
            valid = shape >= 3
            mark = torch.from_numpy(data.data["mark"][idx]) & valid[..., None]
            extra = None if teacher is None else torch.from_numpy(teacher[idx])
            opt.zero_grad(set_to_none=True)
            out = model(ids, shape)
            objective, hard, kl = loss(name, out, valid, mark, extra)
            z = objective.mean()
            if not torch.isfinite(z):
                raise ArithmeticError("Nonfinite student loss")
            z.backward()
            step += 1
            base = min(1.0, step / (0.08 * total), max(0.10, (total - step) / (0.8 * total)))
            torch.nn.utils.clip_grad_norm_(free, 1.0, error_if_nonfinite=True)
            opt.param_groups[0]["lr"] = lr * base
            opt.step()
            seen += len(rows)
            tokens += ids.numel()
            costs += [
                float(objective.detach().sum()),
                float(hard.sum()),
                0 if kl is None else float(kl.sum()),
            ]
            if b in (1, 5, 20) or b % 100 == 0 or b == len(batches):
                s = perf_counter() - start
                print(
                    fold,
                    name,
                    epoch,
                    b,
                    len(batches),
                    round(s, 2),
                    round(tokens / s),
                    *np.round(costs / seen, 4),
                    flush=True,
                )
            if pilot and b == 5:
                return
        end = perf_counter()
        history.append(
            dict(
                fold=fold,
                name=name,
                seed=seed,
                threads=threads,
                epoch=epoch,
                examples=seen,
                padded=tokens,
                trainable=count,
                frozen=model.words.weight.numel(),
                training_s=end - start,
                loss=costs[0] / seen,
                nll=costs[1] / seen,
                kl=costs[2] / seen if teacher is not None else "",
            )
        )
        if epoch == epochs:
            target = checkpoint(fold, name)
            tmp = target.with_suffix(".temporary")
            save_file(
                {
                    k: v.detach().contiguous()
                    for k, v in model.named_parameters()
                    if v.requires_grad
                },
                tmp,
            )
            tmp.replace(target)
        write(f"half_{fold}_{name}_fit", history)


def run(fold, name, threads):
    torch.set_num_threads(threads)
    model = student(fold, name)
    records = []
    for job in ("check", "dev", "test"):
        data = Panel.load(where(fold, job, "joint"))
        results, details = emit(
            data, (name,), lambda ids, shape, role, rows: {name: model(ids, shape)}, 3072
        )
        save(fold, job, "half_" + name, results[name])
        print("emit", fold, name, job, round(details["seconds"], 3), flush=True)
        records.append(dict(fold=fold, method=name, split=job, threads=threads, **details))
    write(f"half_{fold}_{name}_emit", records)


def work(tasks):
    threads = int(tasks[0])
    for job in tasks[2:]:
        fold = int(job)
        if tasks[1] in ("all", "targets", "pilot"):
            prepare(fold, threads)
        if tasks[1] == "targets":
            continue
        if tasks[1] == "pilot":
            for k in ("plain_ends", "taught_many"):
                train(fold, k, threads, pilot=True)
            continue
        for name in NAMES if tasks[1] == "all" else tasks[1].split("+"):
            train(fold, name, threads)
            run(fold, name, threads)


if __name__ == "__main__":
    work(sys.argv[1:])

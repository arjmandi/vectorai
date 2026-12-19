"""Train coarse verifiers against cached full replies, using frozen observations of intermediate states."""

import argparse
import hashlib
import math
import time

import numpy as np
import torch
from safetensors.torch import save_file

from src.address_kernel import kernel
from src.shortcut import Student, error

from .common import write
from .focus_check import Ordered
from .focus_cpu import Reference
from .inside_data import LAYERS
from .inside_paths import HOME
from .inside_schedule import Scores
from .shortcut_plan import DIR, Samples, path_for, reconstruct

RULES = ("plain", "boundary", "dynamics", "both")


def prefix(size, kind, form="chosen", smoke=False):
    return (
        f"shortcut_{size}_{kind}"
        + ("" if form == "chosen" else "_" + form)
        + ("_smoke" if smoke else "")
    )


class Grade:
    def __init__(self):
        self.data = Samples("check")
        fixed = Ordered(128)
        self.s = Scores(fixed)
        self.full = np.load(HOME / "paths" / "uncut.npz")["raw"]
        self.s.full = self.s.materialize(self.full)
        self.output = self.s.collapse(self.s.full)

    @torch.inference_mode()
    def test(self, net, short=False):
        net.eval()
        begin = time.perf_counter()
        raw = np.empty_like(self.full)
        t = 0.0
        spent = 0
        count = 0
        seen = []
        subset = np.arange(128) if short else None
        for b in self.data.blocks(fold=subset):
            z, _ = net(b.ids, b.types, b.pick)
            t += float(error(z, b.label, b.mask, "boundary")) * len(b.ix)
            y = kernel().decode(reconstruct(b, z), b.regions, 30)
            raw[b.ix] = y
            spent += int(b.ids.numel())
            count += len(b.ix)
            seen.append(b.ix)
        ix = np.concatenate(seen)

        def strength(u):
            return u[ix, 3] - 0.5 * u[ix, 4]

        delta = abs(strength(raw) - strength(self.full)).mean()
        if short:
            summary = dict(
                f1=0.0,
                hit=0.0,
                answer_change=np.any(raw[ix, :3] != self.full[ix, :3], axis=1).mean(),
            )
        else:
            assert count == len(raw)
            summary = self.s.summary(self.s.materialize(raw), self.output)
        return dict(
            check_seconds=time.perf_counter() - begin,
            check_tokens=spent,
            check_pairs=count,
            gate=t / count,
            strength=delta,
            **summary,
        ), raw


def learn(size, kind, epochs=4, lr=6.0e-5, form="chosen", smoke=False):
    path = path_for(size, form)
    title = prefix(size, kind, form, smoke)
    start = time.perf_counter()
    torch.manual_seed(217481)
    rng = np.random.default_rng(625047)
    train = Samples("tune")
    grade = Grade()
    net = Student(Reference().w, path)
    keys = sum(v.numel() for v in net.parameters())
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, eps=1.0e-8)
    n = 256 if smoke else train.n
    subset = np.arange(n)
    total = math.ceil(n / 32) * epochs
    count = 0
    best = -np.inf
    rows = []
    for epoch in range(epochs + 1):
        err = cost = seen = 0
        norm = 0.0
        t0 = time.perf_counter()
        if epoch:
            net.train()
            trace = LAYERS if kind in ("dynamics", "both") else ()
            for j, b in enumerate(train.blocks(rng, fold=subset, trace=bool(trace))):
                count += 1
                factor = min(1.0, count / max(1, 0.05 * total)) * (
                    0.15 + 0.85 * min(1.0, (total - count) / (0.90 * total))
                )
                optimizer.param_groups[0]["lr"] = factor * lr
                optimizer.zero_grad(set_to_none=True)
                scores, hidden = net(b.ids, b.types, b.pick, trace)
                loss = error(scores, b.label, b.mask, kind, hidden, b.target)
                loss.backward()
                norm += float(
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                )
                optimizer.step()
                err += float(loss.detach()) * len(b.ix)
                cost += int(b.ids.numel())
                seen += len(b.ix)
                if j % 60 == 0:
                    print(
                        title,
                        epoch,
                        j,
                        seen,
                        round(err / seen, 4),
                        round(time.perf_counter() - t0, 1),
                        flush=True,
                    )
            assert seen == n
        elapsed = time.perf_counter() - t0
        metrics, raw = grade.test(net, smoke)
        score = metrics["f1"] + 0.25 * metrics["hit"]
        update = score > best or smoke
        amount = 0
        digest = ""
        if update:
            best = score
            where = DIR / (title + ".safetensors")
            save_file(net.export(), str(where))
            amount = where.stat().st_size
            with where.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
        if not smoke:
            np.save(DIR / f"{title}_{epoch}.npy", raw)
        entry = dict(
            name=title,
            size=size,
            kind=kind,
            form=form,
            lr=lr,
            epoch=epoch,
            layers=" ".join(map(str, path.layers)),
            parameters=keys,
            training_seconds=elapsed,
            visited=seen,
            padded=cost,
            training_loss=err / max(1, seen),
            grad_norm=norm / max(1, math.ceil(seen / 32)),
            objective=score,
            best=update,
            bytes=amount,
            sha256=digest,
            total=time.perf_counter() - start,
            **metrics,
        )
        print(
            title,
            "report",
            epoch,
            *[
                round(entry[k], 5)
                for k in ("training_loss", "gate", "f1", "hit", "answer_change", "total")
            ],
            flush=True,
        )
        rows.append(entry)
        write(title, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=(4, 6, 8))
    p.add_argument("kind", choices=RULES)
    p.add_argument("--form", default="chosen")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=6.0e-5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    learn(args.size, args.kind, args.epochs, args.lr, args.form, args.smoke)

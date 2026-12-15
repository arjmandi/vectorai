"""Single pass predictors of many fact types. CPU tuning and fitting only."""

import sys
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from src.fact_model import Writer, loss

from .common import write
from .fact_data import WORK


@dataclass
class Batch:
    ids: torch.Tensor
    shape: torch.Tensor
    lines: torch.Tensor
    labels: torch.Tensor

    def score(self, model, method):
        return loss(model(self.ids, self.shape), self.lines, self.labels, method)


class Library:
    def __init__(self, split):
        with np.load(WORK / f"tokens-{split}.npz") as f:
            self.data = {k: f[k] for k in f.files}
        self.ptr = self.data["ptr"]
        self.length = np.diff(self.ptr)
        edges = self.data["targets"]
        if not (np.diff(edges[:, 0]) >= 0).all():
            raise ValueError("Check label order")
        self.starts = np.searchsorted(edges[:, 0], np.arange(len(self.ptr)))
        self.lookup = (self.starts[1:] > self.starts[:-1]).nonzero()[0]

    def plan(self, seed, capacity=4096, limit=0, shuffle=True, maximum=512):
        rng = np.random.default_rng(seed)
        active = self.lookup[self.length[self.lookup] <= maximum]
        rows = rng.permutation(active) if shuffle or limit else active
        if limit:
            rows = rows[:limit]
        batches = []
        for i in range(0, len(rows), 4096):
            pool = rows[i : i + 4096]
            group = pool[np.argsort(-self.length[pool], kind="stable")]
            j = 0
            while j < len(group):
                size = max(1, min(96, capacity // int(self.length[group[j]])))
                batches.append(group[j : j + size])
                j += size
        if shuffle:
            rng.shuffle(batches)
        return batches

    def gather(self, docs):
        length = self.length[docs]
        width = int(length.max())
        column = np.arange(width)
        pos = self.ptr[docs, None] + column
        valid = column < length[:, None]
        pos[~valid] = 0
        parts = []
        for key, pad in (("ids", 0), ("flags", 0), ("lines", -1)):
            a = self.data[key][pos]
            a[~valid] = pad
            parts.append(torch.from_numpy(a.astype("l")))
        locations = np.concatenate([np.arange(self.starts[i], self.starts[i + 1]) for i in docs])
        y = self.data["targets"][locations].astype("l")
        y[:, 0] = np.repeat(np.arange(len(docs)), self.starts[docs + 1] - self.starts[docs])
        return Batch(*parts, torch.from_numpy(y))

    def monitor(self, model, method, limit=2048):
        model.eval()
        n = zero = one = matches = boundary = inside = 0
        total = 0.0
        with torch.no_grad():
            for docs in self.plan(859, 4096, limit, shuffle=False):
                batch = self.gather(docs)
                y = model(batch.ids, batch.shape)
                g, r, a, b = batch.labels.T
                idx = torch.arange(len(g))
                v = y.permute(0, 2, 1, 3)[g, r]
                s = batch.lines[g]
                left, right = v.masked_fill((s < 0).unsqueeze(-1), -1e4).argmax(1).T
                valid = s[idx, a] == s[idx, left]
                expected = s[idx, a] != 0
                total += float(loss(y, batch.lines, batch.labels, method)) * len(g)
                n += len(g)
                matches += int(valid.sum())
                boundary += int(((left == a) & (right == b)).sum())
                inside += int(((left >= a) & (left <= b)).sum())
                zero += int(expected.sum())
                one += int((valid & expected).sum())
        return dict(
            n=n,
            loss=total / n,
            matched=matches / n,
            late_n=zero,
            later=one / zero,
            span=boundary / n,
            inside=inside / n,
        )


def pilot():
    data = Library("probe")
    for threads, depth in [(3, 6), (4, 6), (2, 6), (3, 3)]:
        torch.set_num_threads(threads)
        torch.manual_seed(1856)
        model = Writer(depth).initial().train()
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.00002)
        batches = data.plan(1857)
        paid = 0
        for i, docs in enumerate(batches[:7]):
            if i == 1:
                start = perf_counter()
            batch = data.gather(docs)
            opt.zero_grad(set_to_none=True)
            z = batch.score(model, "span")
            z.backward()
            opt.step()
            if i:
                paid += batch.ids.numel()
        duration = perf_counter() - start
        print(
            "pilot",
            threads,
            depth,
            paid,
            round(duration, 3),
            round(paid / duration),
            float(z.detach()),
            flush=True,
        )


def persist(model, path):
    from safetensors.torch import save_file

    state = {
        k: v.detach().contiguous() for k, v in model.state_dict().items() if k != "words.weight"
    }
    save_file(state, path)


def train(mode, depth=6, epochs=2, threads=3, seed=1856, cap=512):
    if mode not in ("line", "span"):
        raise ValueError(mode)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    here = f"fact_{mode}_{depth}_{cap}"
    data = Library("fit")
    validation = Library("probe")
    runs = [data.plan(seed + i, 4096, maximum=cap) for i in range(epochs)]
    steps = sum(map(len, runs))
    model = Writer(depth).initial()
    head = list(model.out.parameters()) + list(model.case.parameters())
    initial = [p for p in model.parameters() if p.requires_grad and not any(p is h for h in head)]
    opt = torch.optim.AdamW([{"params": initial}, {"params": head}], weight_decay=0.01)
    stats = []
    step = 0
    start = perf_counter()
    for epoch, batches in enumerate(runs):
        model.train()
        pos = seen = 0
        total = 0.0
        begin = perf_counter()
        for i, docs in enumerate(batches):
            batch = data.gather(docs)
            opt.zero_grad(set_to_none=True)
            z = batch.score(model, mode)
            if not torch.isfinite(z):
                raise ArithmeticError("Nonfinite loss")
            z.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            step += 1
            rate = min(1.0, step / 300, max(0.12, (steps - step) / (steps * 0.88)))
            for group, base in zip(opt.param_groups, (4.5e-5, 6.0e-4), strict=True):
                group["lr"] = rate * base
            opt.step()
            total += float(z.detach()) * len(batch.labels)
            seen += len(batch.labels)
            pos += batch.ids.numel()
            if (i + 1) % 200 == 0 or i in (0, 25):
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
        end = perf_counter()
        persist(model, WORK / f"{here}_{epoch + 1}.safetensors")
        result = validation.monitor(model, mode, limit=4096)
        rec = dict(
            name=here,
            epoch=epoch + 1,
            seed=seed,
            threads=threads,
            batches=len(batches),
            padded=pos,
            training=seen,
            training_nll=total / seen,
            seconds=end - begin,
            validation_s=perf_counter() - end,
            **result,
        )
        stats.append(rec)
        write(here + "_fit", stats)
        print(rec, "elapsed", round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pilot()
    else:
        train(sys.argv[1], *map(int, sys.argv[2:]))

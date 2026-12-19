"""Low-capacity residual scoring of entire novels, using the CPU reference environment."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import normalize

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
RESULTS = ROOT / "results"
OUT = ROOT / "output"


def load(split, partial=False):
    with open(RESULTS / "relic_inventory.csv") as f:
        inv = list(csv.DictReader(f))
    if split == "adapt":
        take = [x for x in inv if x["tag"] == "train"] + [x for x in inv if x["tag"] == "extra"][
            10000:
        ]
    else:
        take = [x for x in inv if x["tag"] == split]
    rows = {int(x["row"]) for x in take}
    labels = json.loads((CACHE / "relic_labels.json").read_bytes()) if split != "test" else None
    data = {}
    for path in sorted((CACHE / "novel_encoding").glob(split + "_*.npz")):
        if path.name.endswith(".partial.npz"):
            continue
        with np.load(path) as a:
            book = path.stem[len(split) + 1 :]
            r = a["rows"]
            assert set(r).issubset(rows)
            x = {k: torch.from_numpy(a[k].astype("f")) for k in ("doc", "query")}
            x["start"] = torch.from_numpy(a["start"])
            x["rows"] = r
            if labels is not None:
                x["truth"] = torch.tensor([[labels[i]["repaired"], labels[i]["count"]] for i in r])
            rows.difference_update(r)
            data[book] = x
    if not partial:
        assert not rows
    return data


class Adapter(nn.Module):
    """Use the same query-independent text projections at all retrieval depths."""

    def __init__(self, width=96):
        super().__init__()
        self.register_buffer("query_mean", torch.zeros(5, 384))
        self.mix = nn.Parameter(torch.tensor([0.0, 0.5, -0.75, -0.75, 0.5]))
        self.q = nn.Sequential(
            nn.Dropout(0.18),
            nn.Linear(384 * 3, width, bias=False),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(width, 384, bias=False),
        )
        self.d = nn.Sequential(
            nn.Dropout(0.18),
            nn.Linear(384 * 2, width, bias=False),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(width, 384, bias=False),
        )
        self.focus = nn.Parameter(torch.tensor([0.0, 0.0, 0.0]))
        self.temperature = nn.Parameter(torch.tensor(3.55))
        self.length_bias = nn.Linear(384, 1, bias=False)
        self.length_bias.weight.data.zero_()

    def encode(self, doc):
        raw = normalize(doc - doc.mean(0))
        left = torch.cat([raw[:1], raw[:-1]])
        right = torch.cat([raw[1:], raw[-1:]])
        window = (left + right) * 0.5
        a, b, c = self.focus
        delta = self.d(torch.cat([raw, window], dim=-1))
        z = normalize(raw + delta + a * left + b * right)
        return z, self.length_bias(raw).T, c * window

    def request(self, q):
        views = normalize(q - self.query_mean, dim=-1)
        plain = normalize((views * self.mix.softmax(0)[None, :, None]).sum(1))
        delta = self.q(torch.cat([plain, views[:, 2], views[:, 3]], dim=-1))
        return normalize(plain + delta)

    def forward(self, query, doc):
        z, bias, window = self.encode(doc)
        q = self.request(query)
        return self.temperature.exp().clamp(5, 90) * (q @ (z + window).T + bias)


def loss(scores, y, pos):
    a = y[:, 0, None]
    b = a + y[:, 1, None]
    # Include every exact covering window. Omit the few stride-two labels for which
    # no window has the right parity. Do not penalize near misses as negatives.
    m = (pos <= a) & (pos + 5 >= b)
    keep = m.any(1)
    if not bool(keep.any()):
        return None, 0
    legal = m | (pos + 5 <= a - 2) | (pos >= b + 2)
    s = scores[keep]
    return (
        s.masked_fill(~legal[keep], -torch.inf).logsumexp(1)
        - s.masked_fill(~m[keep], -torch.inf).logsumexp(1)
    ).mean(), int(keep.sum())


@torch.inference_mode()
def measure(model, records, emit=None):
    model.eval()
    seen = 0
    agg = np.zeros(4)
    for book, row in records.items():
        t0 = time.perf_counter()
        z, bias, window = model.encode(row["doc"])
        t1 = time.perf_counter()
        q = model.request(row["query"])
        pred = model.temperature.exp().clamp(5, 90) * (q @ (z + window).T + bias)
        basic = (
            normalize((row["query"] - model.query_mean).mean(1))
            @ normalize(row["doc"] - row["doc"].mean(0)).T
        )
        assert torch.isfinite(pred).all()
        t2 = time.perf_counter()
        if emit:
            # Keep full precision when selecting tied positions and measuring parity.
            np.savez(
                CACHE / f"adapt_scores_{emit}_{book}.npz",
                rows=row["rows"],
                start=row["start"].numpy(),
                adapt=pred.numpy(),
                basic=basic.numpy(),
                times=[t1 - t0, t2 - t1],
            )
        if "truth" not in row:
            continue
        p = row["start"][pred.topk(80, dim=1).indices]
        a = row["truth"][:, 0, None]
        hit = (p <= a) & (p + 5 >= a + row["truth"][:, 1, None])
        agg += np.array([int(hit[:, :k].any(1).sum()) for k in (1, 8, 32, 80)])
        seen += len(q)
    return agg / max(1, seen)


def train(train, val, epochs, smoke=False):
    assert not set(train).intersection(val)
    torch.manual_seed(69631)
    rng = np.random.default_rng(8149)
    model = Adapter()
    model.query_mean.copy_(torch.cat([row["query"] for row in train.values()]).mean(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.08)
    t0 = time.perf_counter()
    tasks = []
    for name, row in train.items():
        for offset in range(0, len(row["rows"]), 384):
            tasks.append((name, offset))
    best = -np.inf
    log = []
    for epoch in range(epochs + 1):
        total = 0.0
        n = 0
        if epoch:
            model.train()
            rng.shuffle(tasks)
            shuf = {book: rng.permutation(len(r["rows"])) for book, r in train.items()}
            for book, lo in tasks:
                r = train[book]
                z = shuf[book][lo : lo + 384]
                pred = model(r["query"][z], r["doc"])
                value, count = loss(pred, r["truth"][z], r["start"])
                if count:
                    opt.zero_grad(set_to_none=True)
                    value.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    n += count
                    total += count * value.item()
        result = measure(model, val)
        criterion = float(result @ [0.5, 0.25, 0.125, 0.125])
        if criterion > best and not smoke:
            best = criterion
            save_file(model.state_dict(), str(OUT / "literary.safetensors"))
        log.append(
            dict(
                epoch=epoch,
                usable=n,
                loss=total / max(1, n),
                val_1=result[0],
                val_8=result[1],
                val_32=result[2],
                val_80=result[3],
                criterion=criterion,
                seconds=time.perf_counter() - t0,
            )
        )
        print(log[-1], flush=True)
        if not smoke:
            with open(RESULTS / "adapt_training.csv", "w", newline="") as out:
                w = csv.DictWriter(out, fieldnames=log[0].keys())
                w.writeheader()
                w.writerows(log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("jobs", nargs="+", choices=["smoke", "fit", "adapt", "val", "test"])
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for task in a.jobs:
        if task == "smoke":
            data = load("adapt", True)
            names = sorted(data, key=lambda x: len(data[x]["doc"]))
            train({i: data[i] for i in names[:4]}, {names[4]: data[names[4]]}, 2, True)
        elif task == "fit":
            train(load("adapt"), load("val"), a.epochs)
        else:
            model = Adapter()
            model.load_state_dict(load_file(str(OUT / "literary.safetensors")))
            print(task, measure(model, load(task), task), flush=True)

"""Independent word sensors for three reading depths with a controlled concept interaction."""

import argparse
import math
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from src.data import key

from .common import write
from .ladder_data import NEW, ROOT, TRAIN, VALID
from .ladder_inputs import name

CREDIT = ("hard", "soft", "shap", "near")
LOCAL = (*CREDIT, "context", "attention", "effect", "rich", "rich_hard", "rich_shap", "rich_near")
ARMS = LOCAL + ("pool", "flow", "scramble")
CONTROL = {"context": np.arange(72), "attention": np.arange(144), "effect": np.r_[0:72, 144:216]}
SEED = 1401


def checkpoint(arm):
    return ROOT / f"writer-{arm}.safetensors"


def outputs(part, arm):
    return ROOT / f"pred-{arm}-{part}.npz"


def blocks(parts):
    out = []
    for part in parts:
        sizes = sorted(int(p.stem.rsplit("-", 1)[1]) for p in ROOT.glob(f"source-{part}-*.npz"))
        if not sizes or sizes != list(range(0, sizes[-1] + 1, 12)):
            raise ValueError(f"Missing features for {part}")
        out.extend((part, i) for i in sizes)
    return out


def read(part, lo, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    kind = arm.removeprefix("rich_")
    label = CREDIT.index(kind) if kind in CREDIT else 1
    y = None
    with np.load(name(part, lo)) as data:
        ids = data["ids"]
        ptr = data["ptr"]
        length = data["length"]
        size = data["size"][:, None]
        cluster = data["concept"].astype("int64")
        xs = [data["word"], np.repeat(data["sentence"], length, axis=0)]
        if part in TRAIN and label < 2:
            y = data["label"][:, label].astype("f")
    if part in TRAIN and label >= 2:
        with np.load(ROOT / f"derivative-{part}-{lo}.npz") as f:
            np.testing.assert_array_equal(ptr, f["ptr"])
            y = f["label"][:, label - 2].astype("f")
    if y is not None:
        y[:, :, 0] /= size
        y[:, :, 3] /= size
        if not (y.min() >= 0 and y.max() <= 1.0001):
            raise ValueError("Check count normalization")
    if arm not in CREDIT:
        with np.load(ROOT / f"head-{part}-{lo}.npz") as f:
            np.testing.assert_array_equal(ptr, f["ptr"])
            sel = CONTROL.get(arm, slice(None))
            xs.append(
                f["code"][:, sel].astype("f") * np.repeat(f["scale"][:, sel], np.diff(ptr), axis=0)
            )
    if arm == "scramble":
        for ident, s, t in zip(ids, ptr[:-1], ptr[1:], strict=True):
            np.random.default_rng(int(key("shuffle" + str(ident))[:12], 16)).shuffle(cluster[s:t])
    x = np.concatenate(xs, axis=1, dtype="f")
    if len(x) != ptr[-1] or not np.isfinite(x).all():
        raise ValueError("Misaligned features")
    return x, ptr, cluster, y, size


def pieces(batch, rng=None, budget=6400):
    x, ptr, cluster, y, _ = batch
    lengths = np.diff(ptr)
    order = np.argsort(lengths, kind="stable")[::-1]
    result = []
    while len(order):
        count = max(1, budget // lengths[order[0]])
        result.append(order[:count])
        order = order[count:]
    if rng is not None:
        rng.shuffle(result)
    for indices in result:
        step = np.arange(lengths[indices[0]])
        ok = step[None, :] < lengths[indices, None]
        pos = np.where(ok, ptr[indices, None] + step[None, :], 0)
        group = np.where(ok, cluster[pos], 0)
        if group.max() >= len(step) or group.min() < 0:
            raise ValueError("Document-local groups required")
        arrays = (torch.from_numpy(x[pos]), torch.from_numpy(ok), torch.from_numpy(group))
        yield arrays, pos, None if y is None else torch.from_numpy(y[pos])


def evolve(z, a, address, good, t=1.0):
    """Fixed positive rates, disjoint books. The extra zero mass in padding has no effect."""
    b, n, d = z.shape
    index = (address + torch.arange(b, device=z.device)[:, None] * n).flatten()
    m = a * good[:, :, None]
    items = torch.cat([m * z, m], dim=-1).reshape(-1, d + 1)
    total = torch.zeros_like(items).index_add_(0, index, items)
    mean = (total[:, :-1] / total[:, -1:].clamp_min(1.0e-9)).index_select(0, index).reshape(b, n, d)
    return (z + (-math.expm1(-t)) * (mean - z)) * good[:, :, None]


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.drop = nn.Dropout(0.15)

    def forward(self, h, ok):
        x = self.norm(h) * ok
        return (h + self.drop(F.silu(self.conv(x.transpose(1, 2)).transpose(1, 2)))) * ok


class Sensor(nn.Module):
    def __init__(self, features, arm, width=64):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.inp = nn.Linear(features, width)
        self.stack = nn.ModuleList(Block(width, d) for d in (1, 2, 4, 8))
        self.msg = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 25))
        self.out = nn.Sequential(nn.Linear(24, width), nn.Dropout(0.15))
        self.end = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 12))
        self.bias()

    @torch.no_grad()
    def bias(self):
        for j, c in enumerate((-4.4, -3.0, -2.5)):
            self.end[-1].bias[4 * j : 4 * j + 4] = torch.tensor([c, c, c - 0.8, -0.5])

    def forward(self, x, valid, group):
        good = valid.unsqueeze(-1)
        h = F.silu(self.inp(torch.clamp((x - self.center) * self.scale, -6, 6))) * good
        for j, layer in enumerate(self.stack):
            h = layer(h, good)
            if j == 1:
                raw = self.msg(h)
                logit = raw[:, :, :1]
                z = F.silu(raw[:, :, 1:])
                if self.arm not in LOCAL:
                    a = (
                        torch.ones_like(logit)
                        if self.arm == "pool"
                        else (3 * torch.tanh(logit)).exp()
                    )
                    z = evolve(z, a, group, valid)
                h = (h + self.out(z * torch.sigmoid(logit))) * good
        return self.end(h).view(*h.shape[:2], 3, 4)


def train(arm, epochs=5, smoke=False):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    begin = time.perf_counter()
    labels = blocks(TRAIN)
    if smoke:
        labels = labels[:2]
    base = np.concatenate([read(p, lo, arm)[0][::5] for p, lo in labels[:10]]).astype("d")
    net = Sensor(base.shape[1], arm)
    net.center.copy_(torch.from_numpy(base.mean(0)))
    net.scale.copy_(torch.from_numpy(1 / np.maximum(0.035, base.std(0))))
    del base
    opt = torch.optim.AdamW(net.parameters(), lr=9e-4, weight_decay=0.012)
    record = []
    weights = torch.tensor([1.0, 0.5, 1.0, 0.25])
    for epoch in range(1, epochs + 1):
        steps = words = n = 0
        total = 0.0
        for j, k in enumerate(rng.permutation(len(labels))):
            batch = read(*labels[k], arm)
            n += len(batch[1]) - 1
            progress = (epoch - 1 + j / len(labels)) / epochs
            opt.param_groups[0]["lr"] = 8.5e-4 * (
                0.15 + 0.85 * min(1.0, 0.15 + 30 * progress, (1 - progress) * 2)
            )
            for arrays, _, target in pieces(batch, rng):
                opt.zero_grad(set_to_none=True)
                scores = net(*arrays)
                raw = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
                num = int(arrays[1].sum())
                loss = (raw * weights * arrays[1][:, :, None, None]).sum() / (
                    num * 3 * weights.sum()
                )
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                steps += 1
                words += num
                total += loss.item() * num
        row = dict(
            model=arm,
            epoch=epoch,
            papers=n,
            words=words,
            steps=steps,
            loss=total / words,
            seconds=time.perf_counter() - begin,
            params=sum(p.numel() for p in net.parameters()),
            features=len(net.center),
        )
        print(row, flush=True)
        record.append(row)
        if not smoke:
            if n != 1792:
                raise ValueError("Training inventory changed")
            save_file(net.state_dict(), checkpoint(arm))
            write("ladder_fit_" + arm, record)
    return net


@torch.inference_mode()
def predict(part, arm):
    state = load_file(checkpoint(arm))
    net = Sensor(len(state["center"]), arm)
    net.load_state_dict(state)
    net.eval()
    preds = []
    ptr = [0]
    elapsed = 0.0
    start = time.perf_counter()
    for p, lo in blocks([part]):
        batch = read(p, lo, arm)
        x, o, _, target, size = batch
        assert target is None
        a = time.perf_counter()
        z = np.full((len(x), 3, 4), np.nan, dtype="f")
        for arrays, pos, _ in pieces(batch):
            good = arrays[1].numpy()
            z[pos[good]] = net(*arrays).sigmoid().numpy()[good]
        assert np.isfinite(z).all()
        z[:, :, 0] *= size
        z[:, :, 3] *= size
        preds.append(z)
        ptr.extend((ptr[-1] + o[1:]).tolist())
        elapsed += time.perf_counter() - a
    rec = dict(
        model=arm,
        part=part,
        rows=len(ptr) - 1,
        words=ptr[-1],
        network=elapsed,
        with_loading=time.perf_counter() - start,
    )
    np.savez(outputs(part, arm), pred=np.vstack(preds), ptr=np.array(ptr))
    write(f"ladder_predict_{part}_{arm}", [rec])
    print(rec, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=ARMS)
    parser.add_argument(
        "--jobs", nargs="+", choices=("train", "dev", "audit"), default=["train", "dev"]
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for arm in args.models:
        if args.smoke:
            train(arm, 1, True)
            continue
        for job in args.jobs:
            if job == "train":
                train(arm)
                continue
            for part in NEW if job == "audit" else VALID:
                predict(part, arm)

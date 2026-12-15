"""Fit predictive experiments from tune. Do not select or grade on the test set."""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.data import OUT
from src.opportunity import BINS, design, signal
from src.opportunity_net import Estimator

from .common import write
from .value_data import get

SAVED = OUT / "value"
EPOCHS = (8, 20, 40)
SEEDS = (4694, 5190, 9175)


def weights(epoch, seed):
    return SAVED / f"reader-{seed}-{epoch}.npz"


class Reader(nn.Module):
    def __init__(self, width, w):
        super().__init__()
        self.stem = nn.Linear(width, 48)
        self.mix = nn.Linear(48, 48)
        self.first = nn.Linear(48, 2)
        self.condition = nn.Linear(48, 40)
        self.width = nn.Linear(w, 40)
        self.report = nn.Linear(40, 4 * BINS)
        self.drop = nn.Dropout(0.10)

    def forward(self, x, opened, window):
        z = F.silu(self.stem(x))
        y = z + F.silu(self.mix(self.drop(z)))
        p, q = self.first(self.drop(y)).unbind(-1)
        p = p + 3.25 * x[..., 0] + 2.25 * x[..., 7]
        q = q + 1.35 + 1.5 * x[..., 8]
        p = p.masked_fill(~opened, -1e4)
        scores = F.pad(p, (0, 1))
        r = F.silu(self.condition(y)[:, :, None] + self.width(window))
        return scores, q, self.report(self.drop(r))


def loss(forecast, view, answer, source, codes):
    p, q, res = forecast
    pos = source * view
    neg = (1 - source) * view
    N = pos.sum().clamp(min=1)
    K = neg.sum().clamp(min=1)
    label = torch.cat((pos, 1 - pos.sum(1, keepdim=True)), dim=1)
    address = -(label * F.log_softmax(p, dim=1)).sum(1).mean()
    cheap = (
        F.binary_cross_entropy_with_logits(q, answer[:, :, 0], reduction="none") * pos
    ).sum() / N
    true, false, bg, reader = res.chunk(4, -1)

    def take(z):
        return z.gather(-1, codes[..., None]).squeeze(-1)

    a = take(F.log_softmax(true, -1))
    b = take(F.log_softmax(false, -1))
    y = answer[:, :, 0, None]
    correct = -((y * a + (1 - y) * b).mean(-1) * pos).sum() / N
    wrong = -(take(F.log_softmax(bg, -1)).mean(-1) * neg).sum() / K
    s = F.binary_cross_entropy_with_logits(take(reader), answer[:, :, 1:], reduction="none")
    # Identical spans have the same utility by construction.
    paid = (s * (codes % 3 != 2) * pos[:, :, None]).sum() / (N * answer.shape[2] - N)
    return torch.stack([address, cheap, correct, wrong, paid])


def labels(split):
    a, b, c = get(split)
    q = np.stack([a["starts"], a["ends"]], -1)[:, :, None]
    return (
        a,
        torch.from_numpy(c["grade"][:, :, :, 1]),
        torch.from_numpy(c["source"]).float(),
        torch.from_numpy(signal(q, b)).long(),
    )


def matching(net, batch, path=None):
    net.eval()
    weights = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    x = Estimator(weights)
    before = x.apply(batch)
    if path:
        np.savez(path, **weights)
        after = Estimator.load(path).apply(batch)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
    with torch.inference_mode():
        truth = net(*map(torch.from_numpy, batch))
    return max(float(abs(a - b.numpy()).max()) for a, b in zip(before, truth, strict=True))


def fit(smoke):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data, answer, source, bins = labels("tune")
    n = len(source)
    if not smoke:
        SAVED.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        x, m, w = design(data, 8)
        net = Reader(x.shape[-1], w.shape[-1])
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.025)
        for t in range(1, 3 if smoke else max(EPOCHS) + 1):
            t0 = time.perf_counter()
            if t == 21:
                opt.param_groups[0]["lr"] = 0.0016
            depth = rng.choice([1, 2, 4, 8], size=n, p=[0.05, 0.10, 0.15, 0.70])
            x, m, w = design(data, depth)
            inputs = list(map(torch.from_numpy, (x, m, w)))
            seq = rng.permutation(n)
            errors = []
            net.train()
            for start in range(0, n, 128):
                h = seq[start : start + 128]
                out = net(*(a[h] for a in inputs))
                costs = loss(out, inputs[1][h], answer[h], source[h], bins[h])
                total = costs @ costs.new_tensor([1.25, 1.0, 0.75, 0.75, 0.9])
                opt.zero_grad()
                total.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
                errors.append(costs.detach().numpy())
                if smoke and start >= 256:
                    break
            gap = np.nan
            if t in EPOCHS or smoke:
                gap = matching(net, (x[:96], m[:96], w[:96]), None if smoke else weights(t, seed))
                if not gap < 1.0e-4:
                    raise ArithmeticError("Portable forecast mismatch")
            row = dict(seed=seed, epoch=t, n=n, seconds=time.perf_counter() - t0, gap=gap)
            row.update(
                dict(
                    zip(
                        ("address", "cheap", "positive", "negative", "paid"),
                        np.mean(errors, 0),
                        strict=True,
                    )
                )
            )
            print(
                seed,
                t,
                round(row["seconds"], 3),
                round(row["address"], 4),
                round(row["cheap"], 4),
                gap,
                flush=True,
            )
            records.append(row)
    if not smoke:
        write("value_fit", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    x = p.parse_args()
    fit(x.smoke)

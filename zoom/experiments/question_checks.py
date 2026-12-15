"""Independent references for the differentiable field. Run in the Torch environment."""

import csv
import time

import torch

from .question_field import RESULTS, smooth, transition


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(249)
    rows = []
    for trial in range(50):
        length = 1 + trial * 7 % 54
        q = 1 + trial % 11
        ccount = 1 + trial % 5
        a = torch.randn(4, length, q, dtype=torch.float64, requires_grad=True)
        f = torch.randn(4, length, ccount, dtype=torch.float64, requires_grad=True)
        mask = torch.arange(length)[None, :] < torch.randint(1, length + 1, (4, 1))
        qmask = torch.arange(q)[None, :] < torch.randint(1, q + 1, (4, 1))
        c, d = transition(a, qmask, mask)
        p = c @ d
        alpha = [0, 0.25, 0.5, 0.75, 0.9][trial % 5]
        small = smooth(c, d, f, alpha)
        full = p @ torch.linalg.solve(torch.eye(length) - alpha * p, (1 - alpha) * f)
        expected = (p.sum(-1) - mask.double()).abs().max()
        assert expected < 2e-14
        assert torch.allclose(small, full, atol=2e-13, rtol=0.0)
        noise = torch.randn_like(full)
        first = torch.autograd.grad((noise * small).sum(), [a, f], retain_graph=True)
        second = torch.autograd.grad((noise * full).sum(), [a, f], retain_graph=True)
        delta = max(float((x - y).abs().max()) for x, y in zip(first, second, strict=True))
        assert delta < 2.0e-12
        if q > 1:
            perm = torch.randperm(q)
            permuted = smooth(c[:, :, perm], d[:, perm], f, alpha)
            assert torch.allclose(small, permuted, atol=1.0e-13, rtol=0)
        zero = torch.zeros_like(a).masked_fill(~(mask[:, :, None] & qmask[:, None, :]), -torch.inf)
        degree = (a.detach() + zero).exp().sum(-1)
        w = degree[:, :, None] * p.detach()
        assert (w - w.transpose(-1, -2)).abs().max() < 1.0e-12
        check = dict(
            index=trial,
            n=length,
            q=q,
            alpha=alpha,
            error=float((small - full).abs().max().detach()),
            gradient_error=delta,
        )
        for t in (0, 1, 2, 4, 8, 16):
            estimate = smooth(c, d, f, alpha, t)
            err = (estimate - small).abs().max()
            residual = ((1 - alpha) * (p @ f) + alpha * (p @ estimate) - estimate).abs().max()
            assert err <= residual / (1.0 - alpha) + 1.0e-12
            check["error_" + str(t)] = float(err.detach())
        rows.append(check)
    with (RESULTS / "question_gradient.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(
        "verified", len(rows), max(x["error"] for x in rows), max(x["gradient_error"] for x in rows)
    )


@torch.inference_mode()
def measure():
    torch.manual_seed(2415)
    torch.set_num_threads(1)
    rows = []
    for n, q in [
        (32, 32),
        (64, 16),
        (128, 16),
        (256, 16),
        (384, 16),
        (512, 16),
        (1024, 16),
        (2048, 16),
        (4096, 16),
        (4096, 64),
        (16384, 16),
        (65536, 16),
    ]:
        scores = torch.randn(1, n, q)
        f = torch.randn(1, n, 40)
        c, d = transition(
            scores, torch.ones(1, q, dtype=torch.bool), torch.ones(1, n, dtype=torch.bool)
        )

        def dispatch(s, c=c, d=d, f=f, n=n):
            if s == "solve":
                return smooth(c, d, f)
            if s == "once":
                return smooth(c, d, f, steps=0)
            if s == "iter":
                return smooth(c, d, f, steps=6)
            if s == "full":
                p = c @ d
                return p @ torch.linalg.solve(torch.eye(n) - 0.75 * p, 0.25 * f)
            raise ValueError(s)

        methods = ["once", "solve", "iter"] + (["full"] if n <= 2048 else [])
        answer = dispatch("solve")
        dur = {m: [] for m in methods}
        dif = {}
        for i in range(8):
            for h in torch.randperm(len(methods)):
                name = methods[h]
                now = time.perf_counter_ns()
                result = dispatch(name)
                dt = (time.perf_counter_ns() - now) * 1.0e-6
                if i:
                    dur[name].append(dt)
                dif[name] = (result - answer).abs().max().item()
        for m in methods:
            rows.append(
                dict(
                    n=n,
                    q=q,
                    method=m,
                    repeats=len(dur[m]),
                    median_ms=sorted(dur[m])[3],
                    error=dif[m],
                    dimension=n if m == "full" else q,
                )
            )
        if "full" in methods:
            assert dif["full"] < 1.0e-4
    with (RESULTS / "question_scale.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    verify()
    measure()

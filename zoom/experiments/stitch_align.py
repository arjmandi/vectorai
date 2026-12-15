"""Estimate a layer bridge from teacher hidden states, training articles only."""

import argparse
import time

import numpy as np
import torch

from .aperture_head import FIT
from .common import write
from .distill import Examples
from .stitch_net import FOLDER, H, Teacher, prefix_batch

CUTS = (6, 8, 9, 10, 11)
MAPS = ("question", "document", "null")
RIDGE = 0.005
BRIDGE = FOLDER / "warm.npz"


class Regression:
    def __init__(self, width=H):
        self.gram = np.zeros((width + 1, width + 1))
        self.target = {cut: np.zeros((width + 1, width)) for cut in CUTS}
        self.square = {cut: np.zeros(width) for cut in CUTS}

    def update(self, x, y):
        a = torch.nn.functional.pad(x, (0, 1), value=1.0)
        self.gram += (a.T @ a).numpy()
        for cut, b in y.items():
            self.target[cut] += (a.T @ b).numpy()
            self.square[cut] += (b * b).sum(0).numpy()

    def estimate(self, cut):
        penalty = np.eye(len(self.gram)) * self.gram[-1, -1] * RIDGE
        penalty[-1, -1] = 0
        return np.linalg.solve(self.gram + penalty, self.target[cut])

    def fidelity(self, cut, b):
        cross = self.target[cut]
        total = self.square[cut].sum()
        if total <= 0 or self.gram[-1, -1] <= 0:
            raise ValueError("No validation observations")
        baseline = total - np.sum(cross[-1] ** 2) / self.gram[-1, -1]
        loss = total + np.sum((self.gram @ b) * b) - 2 * np.sum(b * cross)
        return 1 - loss / baseline


def verify(net, data, rows):
    ids, side, masks, x = prefix_batch(data, rows)
    hidden, out = net(ids, side, CUTS)
    use = masks["document"] | masks["null"]
    record = rows[:, 0] * 2 + (data.truth[rows[:, 0]] != rows[:, 1]).astype(int)
    cols = np.concatenate([np.arange(data.ptr[k], data.ptr[k + 1]) for k in record])
    wanted = data.teacher[cols].float()
    error = (out[use] - wanted).abs()
    assert error.shape == wanted.shape and error.mean() < 0.12 and error.max() < 1.25
    return dict(n=len(rows), cols=len(cols), mean=float(error.mean()), maximum=float(error.max()))


@torch.inference_mode()
def run(quick=False):
    rng = np.random.default_rng(312195)
    net = Teacher()
    splits = FIT[:1] if quick else FIT
    seen = {key: {m: Regression() for m in MAPS} for key in ("fit", "hold")}
    separators = {k: np.zeros((2, H)) for k in CUTS}
    checks = []
    stats = []
    nsep = 0
    for part in splits:
        start = time.perf_counter()
        data = Examples(part)
        table = np.column_stack([data.rows, data.cols])
        sample = rng.choice(len(data.truth), size=32 if quick else 512, replace=False)
        # Keep both instances of the same question on the same side of this diagnostic.
        live = np.flatnonzero(np.isin(data.rows, sample))
        hide = np.isin(data.rows, sample[::8])
        assert len(live) == 2 * len(sample)
        audit = verify(net, data, table[live[:12]])
        checks.append(dict(part=part, **audit))
        print("parity", part, audit, flush=True)
        length = data.q.length[data.rows] + data.d.length[data.cols]
        for mode, mask in (("fit", ~hide), ("hold", hide)):
            ix = live[mask[live]]
            order = ix[np.argsort(length[ix], kind="stable")]
            for lo in range(0, len(order), 24):
                rows = table[order[lo : lo + 24]]
                ids, side, geo, src = prefix_batch(data, rows)
                hidden, _ = net(ids, side, CUTS, max(CUTS))
                for key in MAPS:
                    observed = {cut: hs[geo[key]] for cut, hs in hidden.items()}
                    seen[mode][key].update(src[key], observed)
                if mode == "fit":
                    nsep += len(rows)
                    for cut, hs in hidden.items():
                        for j, tag in enumerate(["qsep", "dsep"]):
                            separators[cut][j] += hs[geo[tag]].sum(0).numpy()
                if lo % 240 == 0:
                    print(
                        part,
                        mode,
                        lo,
                        len(order),
                        round(time.perf_counter() - start, 2),
                        flush=True,
                    )
        stats.append(
            dict(
                part=part,
                pairs=len(live),
                held=int(hide[live].sum()),
                seconds=time.perf_counter() - start,
            )
        )
        del data
    values = {}
    results = []
    for cut in CUTS:
        values[f"{cut}.sep"] = (separators[cut] / nsep).astype("f")
        for key in MAPS:
            fit, hold = (seen[k][key] for k in ("fit", "hold"))
            ident = np.eye(H + 1, H)
            b = fit.estimate(cut)
            values[f"{cut}.{key}"] = b.astype("f")
            report = dict(
                layer=cut,
                role=key,
                n=int(fit.gram[-1, -1]),
                n_check=int(hold.gram[-1, -1]),
                train=fit.fidelity(cut, b),
                held=hold.fidelity(cut, b),
                identity=hold.fidelity(cut, ident),
                ridge=RIDGE,
            )
            results.append(report)
            print(report, flush=True)
    FOLDER.mkdir(exist_ok=True, parents=True)
    np.savez((FOLDER / "warm_pilot.npz") if quick else BRIDGE, **values)
    if not quick:
        write("stitch_maps", results)
        write("stitch_sampling", stats)
        write("stitch_teacher", checks)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--threads", type=int, default=3)
    a.add_argument("--quick", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run(args.quick)

"""Independent answer-model evaluation on disjoint crops of the actual top candidates."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering

from src.ribbon import decode, encode, plan, posteriors
from src.windows import positive

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp"
HOME = CACHE / "aperture"
CONTROLS = {
    "one64": dict(limit=65, method="single"),
    "one96": dict(limit=97, method="single"),
    "one144": dict(limit=145, method="single"),
    "prior96": dict(limit=97, method="single", weight=0.0),
    "equal96": dict(limit=98, method="equal2"),
    "equal160": dict(limit=162, method="equal2"),
    "drop160": dict(limit=162, method="gap"),
    "pack80": dict(limit=82),
    "pack96": dict(limit=98),
    "pack128": dict(limit=131),
    "pack160": dict(limit=163),
    "pack224": dict(limit=228),
    "coverage": dict(limit=228, mass=0.91),
    "price": dict(limit=228, price=0.0017),
    "spread": dict(limit=163, temperature=2.2, sharp=0.75),
}


class Set:
    """The input has source addresses. The query object contains no annotation."""

    def __init__(self, split, tag, limit=None):
        self.split = split
        with np.load(CACHE / f"{split}-reader-cache.npz") as f:
            # Hash sample that already has the direct counterfactual reader scores.
            self.rows = np.unique(f["values"][:, 0].astype(int))[:limit]
        with np.load(HOME / f"{split}_posterior_{tag}.npz") as f:
            self.pos = f["ptr"]
            self.x = f["logit"]
            self.ids = f["ids"]
            self.evidence = f["evidence"]
        with np.load(CACHE / f"{split}-rank.npz") as f:
            self.prior = f["b"][:, :8]
            assert np.array_equal(f["prior"][:, :8], self.ids)
        with np.load(HOME / f"{split}_doc.npz") as f:
            self.addresses = f["slots"]
            self.doc = f["ids"]
            self.dp = f["ptr"]
        with np.load(HOME / f"{split}_query.npz") as f:
            self.query = f["ids"]
            self.qp = f["ptr"]

    def assign(self, row, weight=0.5, sharp=1.0, temperature=1.5, depth=4, **options):
        extra = self.evidence[row]
        score = (self.prior[row] + weight * extra) * sharp
        order = np.argsort(-score, kind="stable")[:depth]
        indices = row * 8 + order
        raw = [self.x[self.pos[k] : self.pos[k + 1]] for k in indices]
        forecast = posteriors(raw, temperature=temperature)
        cap = 384 - (self.qp[row + 1] - self.qp[row] + 2)
        options["limit"] = min(cap, options["limit"])
        parts = plan(forecast, score[order], **options)
        q = self.query[self.qp[row] : self.qp[row + 1]]
        docs = [self.doc[self.dp[i] : self.dp[i + 1]] for i in self.ids[row, order]]
        ids, ty, ranges = encode(q, docs, parts)
        spans = [(a, b, int(order[k]), off) for a, b, k, off in ranges]
        probs = positive(score)
        return (
            ids,
            ty,
            spans,
            (
                len(parts),
                sum(r.mass for r in parts),
                probs[order].sum(),
                probs[order[0]],
                score[order[0]] - score[order[1]],
            ),
        )


@torch.inference_mode()
def score(net, panel, job, config, tag, n=64, save=True):
    path = HOME / f"probe_{tag}_{panel.split}_{job}.npz"
    settings = json.dumps(config, sort_keys=True)
    if path.exists() and save:
        with np.load(path) as a:
            assert settings == a["params"].item() and np.array_equal(panel.rows, a["rows"])
        return
    t0 = time.perf_counter()
    sequences = [panel.assign(q, **config) for q in panel.rows]
    widths = np.array([len(z[0]) for z in sequences])
    order = np.argsort(widths, kind="stable")
    out = np.zeros((len(panel.rows), 12), dtype="f")
    t1 = time.perf_counter()
    for lo in range(0, len(order), n):
        ix = order[lo : lo + n]
        ids = np.zeros((len(ix), widths[ix[-1]]), np.int64)
        ty = np.zeros_like(ids)
        for k, r in enumerate(ix):
            ids[k, : widths[r]], ty[k, : widths[r]] = sequences[r][:2]
        x = torch.from_numpy(ids)
        model = net(
            input_ids=x, token_type_ids=torch.from_numpy(ty), attention_mask=(x != 0).long()
        )
        logits = torch.stack([model.start_logits, model.end_logits], dim=-1).numpy()
        for k, r in enumerate(ix):
            row = panel.rows[r]
            where = sequences[r][2]
            j, a, b, value, null, gap = decode(logits[k], where)
            doc = panel.ids[row, j]
            left = panel.addresses[panel.dp[doc] + a, 0]
            right = panel.addresses[panel.dp[doc] + b - 1, 1]
            out[r] = [j, left, right, value, null, gap, widths[r], *sequences[r][3]]
    t2 = time.perf_counter()
    print(job, len(out), round(widths.mean(), 2), round(t1 - t0, 2), round(t2 - t1, 2), flush=True)
    if save:
        origins = np.zeros((len(sequences), 8, 2), dtype="i")
        for r, seq in enumerate(sequences):
            for a, b, j, off in seq[2]:
                origins[r, j] = [off, off + b - a]
        tmp = path.with_suffix(".temporary.npz")
        np.savez(
            tmp,
            values=out,
            rows=panel.rows,
            params=settings,
            times=[t1 - t0, t2 - t1],
            origins=origins,
        )
        tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--plan")
    p.add_argument("--limit", type=int)
    p.add_argument("--tag", default="main")
    p.add_argument("split", choices=["tune", "check", "test"])
    p.add_argument("jobs", nargs="*")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = AutoModelForQuestionAnswering.from_pretrained(
        str(CACHE / "reader"), local_files_only=True
    ).eval()
    records = Set(a.split, a.tag, a.limit)
    cfg = CONTROLS if not a.plan else json.loads(Path(a.plan).read_text())
    for name in a.jobs or cfg:
        score(model, records, name, cfg[name], a.tag, save=not a.limit)

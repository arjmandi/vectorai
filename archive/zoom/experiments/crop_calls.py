"""Independent reader logits on individual source excerpts, for exact adaptive replay."""

import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering

from src.ribbon import cropped, decode

from .clip_qa import CACHE, HOME, Set

CROPS = {
    "short": dict(method="credible", mass=0.95, shoulder=10, limit=193),
    "careful": dict(method="credible", mass=0.99, shoulder=14, limit=225),
    "tight": dict(method="credible", mass=0.90, shoulder=8, limit=177),
    **{f"w{w}": dict(method="single", limit=w + 1) for w in [48, 64, 80, 96, 128]},
}


def encode(panel, r, j, config):
    i = panel.ids[r, j]
    q = panel.query[panel.qp[r] : panel.qp[r + 1]]
    words = panel.doc[panel.dp[i] : panel.dp[i + 1]]
    k = r * 8 + j
    raw = panel.x[panel.pos[k] : panel.pos[k + 1]]
    return cropped(q, words, j, raw, **config)


@torch.inference_mode()
def score(net, panel, job, config, tag, batch=64, save=True):
    path = HOME / f"crop_{tag}_{panel.split}_{job}.npz"
    settings = json.dumps(config, sort_keys=True)
    if path.exists() and save:
        with np.load(path) as a:
            assert settings == a["params"].item() and np.array_equal(panel.rows, a["rows"])
        return
    t0 = time.perf_counter()
    sequences = [encode(panel, r, j, config) for r in panel.rows for j in range(8)]
    widths = np.array([len(z[0]) for z in sequences])
    order = np.argsort(widths, kind="stable")
    out = np.zeros((len(order), 8), dtype="f")
    seen = np.zeros((len(order), 2), "i")
    t1 = time.perf_counter()
    for lo in range(0, len(order), batch):
        ix = order[lo : lo + batch]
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
            row = panel.rows[r // 8]
            where = sequences[r][2]
            j, a, b, value, null, gap = decode(logits[k], where)
            assert j == r % 8
            i = panel.ids[row, j]
            left = panel.addresses[panel.dp[i] + a, 0]
            right = panel.addresses[panel.dp[i] + b - 1, 1]
            u, v, _, start = where[0]
            end = start + v - u
            seen[r] = [start, end]
            out[r] = [
                left,
                right,
                value,
                null,
                gap,
                b - a,
                widths[r],
                int(start > 0 or end < panel.dp[i + 1] - panel.dp[i]),
            ]
        if lo % (batch * 64) == 0:
            print(
                "calls",
                panel.split,
                job,
                lo,
                int(widths[ix[-1]]),
                round(time.perf_counter() - t0, 2),
                flush=True,
            )
    t2 = time.perf_counter()
    print(job, len(out), round(widths.mean(), 2), round(t1 - t0, 2), round(t2 - t1, 2), flush=True)
    assert np.all((seen[:, 0] < seen[:, 1]) & (out[:, 0] < out[:, 1]))
    if save:
        tmp = path.with_suffix(".temporary.npz")
        np.savez(
            tmp,
            values=out.reshape(-1, 8, 8),
            rows=panel.rows,
            params=settings,
            times=[t1 - t0, t2 - t1],
            origins=seen.reshape(-1, 8, 2),
        )
        tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--tag", default="main")
    p.add_argument("split", choices=["tune", "check", "test", "adv"])
    p.add_argument("jobs", nargs="*")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model = AutoModelForQuestionAnswering.from_pretrained(
        str(CACHE / "reader"), local_files_only=True
    ).eval()
    records = Set(a.split, a.tag, a.limit)
    for name in a.jobs or CROPS:
        score(model, records, name, CROPS[name], a.tag, save=not a.limit)

"""Learn a low-rank fact by residual interaction from public training embeddings."""

import numpy as np
from factor_lab import ROOT, clock, heads, isolated
from first import bounds
from scene_codec import encode, indices
from scipy.optimize import linear_sum_assignment
from train_scene import extract, fit, training

from common import digest, save_json
from innovation_data import items
from innovation_run import path
from machine import attributes, observations, words
from phase_score import observe

PRIOR = ROOT / "tmp" / "product.npz"


def train(rank=12):
    head, w = heads()
    model = fit(head, w)
    z = training()
    facts = attributes.infer(z, head)[0]
    loc = np.array(
        [" is in " in s or " is not in " in s for s in words.decode(words.predict(z, w), w)]
    )
    keep = (~loc) & np.isin(facts[:, 0], [0, 2, 4])
    ids = indices(facts[keep], model)
    residual = z[keep] - model["means"][ids]
    table = np.zeros((len(model["means"]), 5, 24))
    for typ, k in [(0, 5), (2, 4), (4, 3)]:
        keys = np.unique(ids[facts[keep, 0] == typ])
        X = np.stack([residual[ids == i] for i in keys])
        assert X.shape == (len(keys), k, 24)
        centers = model["residual"][typ, :k].astype(float)
        for _ in range(10):
            aligned = np.stack(
                [
                    block[linear_sum_assignment(((centers[:, None] - block) ** 2).sum(2))[1]]
                    for block in X
                ]
            )
            centers = aligned.mean(0)
        model["residual"][typ, :k] = centers
        table[keys, :k] = aligned - centers
    u, s, v = np.linalg.svd(table.reshape(len(table), -1), full_matrices=False)
    model["left"] = (u[:, :rank] * s[:rank]).astype("<f2")
    model["right"] = v[:rank].astype("<f2")
    return model


def run():
    head, w = heads()
    out = []
    for rank in [0, 4, 8, 12, 16, 24]:
        t0 = clock()
        model = train(rank)
        dest = PRIOR.with_name(f"rank{rank}.npz")
        np.savez(dest, **model)
        seconds = clock() - t0
        with isolated("scene_codec", dest) as c:
            for d in items(16):
                if d.order not in ["reordered", "independent"]:
                    continue
                y = np.load(path(d.key))
                t = observations.prepare(d, w)
                for cap in [2048, 4096] if d.order == "independent" else [2048]:
                    wire, meta = encode(*extract(y, head, model), cap)
                    r = c.request(wire)
                    stats = observe(r, t)[0]
                    ratio = float(np.linalg.norm(r["z"] - y) / np.linalg.norm(y))
                    bad = np.flatnonzero((r["slots"] != t.slots).any(1))
                    failure = (
                        None
                        if not len(bad)
                        else [d.sentences()[bad[0]], words.decode(r["slots"][bad[:1]], w)[0]]
                    )
                    print(
                        rank,
                        d.order,
                        cap,
                        stats["strict"],
                        stats["clauses"],
                        round(ratio, 5),
                        failure,
                        flush=True,
                    )
                    out.append(
                        dict(
                            rank=rank,
                            order=d.order,
                            cap=cap,
                            stats=stats,
                            meta=meta,
                            rrse=ratio,
                            shared=dest.stat().st_size,
                            training_s=seconds,
                            sha256=digest(dest),
                            failure=failure,
                            bound=bounds(r["z"], y, t),
                        )
                    )
    save_json(ROOT / "rank.json", out)


if __name__ == "__main__":
    run()

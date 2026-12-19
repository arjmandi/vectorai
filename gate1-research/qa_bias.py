"""Dev only. Separate true context bias from bias inferred at off-manifold inputs."""

from collections import Counter

import numpy as np
from qa_data import ROOT, cohorts
from qa_encode import encode
from qa_flow import Equation, mix, probability
from qa_pilot import objects
from qa_wire import measure, observe, parse, write

from common import save_json


def collisions(doc, p, w):
    _, _, g, b = parse(w)
    labels = doc.ids
    r = p["groups"][g]
    in_cell = ((r == labels[:, None]) & p["valid"][g]).any(1)
    j = np.argmax((r == labels[:, None]) & p["valid"][g], 1)
    out = {}
    for i in range(len(doc.ids)):
        key = (int(g[i]), b[i].tobytes())
        out.setdefault(key, Counter())[int(labels[i])] += 1
    row_bound = sum(sum(a.values()) - max(a.values()) for a in out.values())
    return (
        in_cell,
        j,
        dict(
            correct_region=int(in_cell.sum()),
            distinct=len(out),
            conflicts=sum(len(a) > 1 for a in out.values()),
            forced=row_bound,
        ),
    )


def run():
    model, reader, p, tok = objects()
    store = []
    for i, doc in enumerate(cohorts(tok)["dev"]):
        h = encode(model, doc.ids)
        w, cost = write(h, p)
        eq = Equation(w, p, model)
        keep, j, stat = collisions(doc, p, w)
        idx = np.arange(len(h))
        training = eq.pos
        obs = measure(observe(h, p), eq.g, p)
        target = obs - training[idx, j]
        mean = eq.lift(eq.x0)
        est = measure(observe(mean, p), eq.g, p) - mix(probability(eq.x0), training)
        hard = np.where(np.arange(training.shape[1]) == eq.x0.argmax(1)[:, None], 0.0, -1000.0)
        hard_est = measure(observe(eq.lift(hard), p), eq.g, p) - mix(probability(hard), training)
        local = p["groups"][eq.g, eq.x0.argmax(1)] == doc.ids
        valid = (eq.b != 0) & keep[:, None]
        stats = dict(rows=len(h), **stat)
        for tag, d in [("ideal", target), ("mean", est), ("hard", hard_est)]:
            out = {}
            for part, r in [("all", keep), ("known", local), ("miss", ~local)]:
                selected = valid & r[:, None]
                a = target[selected].astype(float)
                b = d[selected].astype(float)
                out[part] = dict(n=len(a), a2=float(a @ a), b2=float(b @ b), ab=float(b @ a))
            for scale in (0.0, 0.25, 0.5, 1.0):
                x = eq.score(scale * d[:, None, :])
                pred = p["groups"][eq.g, x.argmax(1)] == doc.ids
                y = eq.lift(x)
                ids = reader.labels(y @ p["inverse"] + p["position"][idx % 128])
                out[str(scale)] = dict(
                    correct=int(pred.sum()),
                    added=int((pred & ~local).sum()),
                    lost=int((~pred & local).sum()),
                    top1=int((ids == doc.ids).sum()),
                    sse=float(np.sum((h - y).astype(float) ** 2)),
                    energy=float(np.sum(h.astype(float) ** 2)),
                )
            stats[tag] = out
        store.append(stats)
        print(
            i,
            stat,
            *[
                [stats[k][str(t)]["correct"] for t in (0.0, 0.25, 0.5, 1.0)]
                for k in ("ideal", "mean", "hard")
            ],
            flush=True,
        )
    save_json(ROOT / "qa-bias.json", store)


if __name__ == "__main__":
    run()

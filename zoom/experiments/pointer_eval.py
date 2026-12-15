"""Can a trained location head itself answer a useful fraction of queries?"""

import argparse
import json
import time

import numpy as np

from src.data import OUT, RESULTS, squad
from src.pointer import anchors, votes
from src.read import LENGTH

from .aperture_eval import HOME, Data
from .bounded import policies
from .common import Trial, bootstrap, score, write


def tokens(data, tag):
    name = HOME / f"{data.split}_{tag}_anchors.npz"
    if name.exists():
        a = np.load(name)
        assert np.array_equal(a["ids"], data.ids)
        return a["raw"]
    t0 = time.perf_counter()
    length = np.diff(data.ptr)
    order = np.argsort(length, kind="stable")
    result = np.zeros((len(order), 6))
    for j in range(0, len(order), 160):
        use = order[j : j + 160]
        steps = np.arange(length[use[-1]])[None, :]
        mask = steps < length[use, None]
        index = data.ptr[use, None] + np.where(mask, steps, 0)
        x = np.where(mask[:, :, None], data.logit[index], -10000.0)
        result[use] = anchors(x)
    raw = result.reshape((*data.ids.shape, 6))
    assert np.abs(raw[:, :, 2] - data.evidence).max() < 0.01
    print("spans", len(order), round(time.perf_counter() - t0, 1), flush=True)
    np.savez(name, raw=raw, ids=data.ids)
    return raw


def response(data, record, pointers, rows):
    actual = np.empty((len(rows), 8, 4))
    for i, r in enumerate(rows):
        for j in range(8):
            doc = data.ids[r, j]
            a, b = pointers[i, j, :2].astype(int)
            assert 0 <= a < b <= data.lengths[doc]
            x = data.spans[data.dp[doc] + a, 0]
            y = data.spans[data.dp[doc] + b - 1, 1]
            text = record.docs[doc][x:y]
            em, f1 = score(text, record.refs[r])
            hit = float(record.labels[r] == doc)
            actual[i, j] = [em, f1, hit, f1 * hit]
    return actual


def references(trial):
    cfg = json.loads((OUT / "bounded.json").read_text())
    out = {}
    raw = trial.o[:, :, 2] - 0.5 * trial.o[:, :, 3]
    for name in ["fixed1", "fixed2", "fixed4", "fixed8", "two-1.5", "two-1.7", "dual-1.5"]:
        if name.startswith("fixed"):
            n = int(name[-1])
            depth = np.full(len(raw), n)
            w = (trial.p[:, :n] + 1.5 * raw[:, :n]).argmax(1)
        else:
            w, depth = policies(trial, cfg[name])
        pos = trial.i, w
        merit = np.column_stack([m[pos] for m in [trial.em, trial.f1, trial.hit, trial.support]])
        charge = trial.o[:, :, LENGTH].cumsum(1)[trial.i, depth - 1]
        out[name] = (merit, depth, charge, w)
    return out


def population(name):
    if name == "test":
        return np.arange(len(squad(name).ids))
    from src.data import CACHE

    return np.unique(np.load(CACHE / f"{name}-reader-cache.npz")["values"][:, 0].astype(int))


def build(name, tag):
    panel = Data(name, tag)
    rows = population(name)
    t = Trial(name, rows=rows)
    assert np.array_equal(t.ids, panel.ids[rows])
    x = tokens(panel, tag)[rows]
    outcome = response(panel, t.data, x, rows)
    return t, x, outcome, references(t)


def compare(split, tag, choose):
    t, x, y, refs = build(split, tag)
    base = refs["fixed8"][0]
    scan = []
    name = OUT / f"pointer_{tag}.json"
    if choose:
        settings = []
        for w in [0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]:
            for a in [0.0, 0.15, 0.5, 1.0]:
                j, stats = votes(t.p, x, w, a)
                z = y[t.i, j]
                scan.append(
                    dict(
                        weight=w,
                        peak=a,
                        em=z[:, 0].mean(),
                        f1=z[:, 1].mean(),
                        hit=z[:, 2].mean(),
                        grounded=z[:, 3].mean(),
                    )
                )
                settings.append((w, a))
        write(f"pointer_{tag}_choice", scan)
        w, a = settings[int(np.argmax([p["grounded"] for p in scan]))]
        name.write_text(json.dumps(dict(weight=w, bonus=a), indent=2) + "\n")
    c = json.loads(name.read_text())
    idx, confidence = votes(t.p, x, **c)
    r = y[t.i, idx]
    table = []
    for head, levels in [
        (
            0,
            [
                -10.0,
                -3.0,
                -2.0,
                -1.0,
                -0.7,
                -0.5,
                -0.35,
                -0.2,
                -0.12,
                -0.07,
                -0.04,
                -0.02,
                -0.01,
                -0.005,
                0.0,
            ],
        ),
        (3, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (5, [-20.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    ]:
        for level in levels:
            stop = confidence[:, head] >= level
            for fallback in ["fixed8", "two-1.5", "two-1.7", "dual-1.5", "fixed2"]:
                o, reads, price, _ = refs[fallback]
                v = np.where(stop[:, None], r, o)
                late = (t.hit[:, 4:] > 0).any(1)
                d = v - base
                table.append(
                    dict(
                        head=head,
                        threshold=level,
                        fallback=fallback,
                        n=len(v),
                        accepted=stop.mean(),
                        accepted_f1=r[stop, 1].mean() if stop.any() else 0.0,
                        used=(reads * ~stop).mean(),
                        tokens=(price * ~stop).mean(),
                        em=v[:, 0].mean(),
                        f1=v[:, 1].mean(),
                        hit=v[:, 2].mean(),
                        grounded=v[:, 3].mean(),
                        delta_f1=d[:, 1].mean(),
                        delta_hit=d[:, 2].mean(),
                        late_hit=v[late, 2].mean(),
                    )
                )
    root = f"pointer_{tag}_{split}"
    write(root, table)
    np.savez_compressed(
        RESULTS / (root + ".npz"), rows=t.rows, winner=idx, accuracy=r, stats=confidence
    )
    for z, o in [("only", r), ("top", y[:, 0])]:
        print(z, len(o), o.mean(0), bootstrap(o[:, 2] - base[:, 2], t.cluster), flush=True)
    for tol in [0.01, 0.005, 0.0]:
        ok = [v for v in table if min(v["delta_f1"], v["delta_hit"]) >= -tol]
        if ok:
            print(tol, min(ok, key=lambda z: z["tokens"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="main")
    p.add_argument("splits", nargs="+")
    a = p.parse_args()
    for part in a.splits:
        compare(part, a.tag, part == "tune")

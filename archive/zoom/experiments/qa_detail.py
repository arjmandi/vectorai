"""Additional comparisons on the same panels. No model fits on test labels."""

import json

import numpy as np

from src.data import CACHE, OUT, RESULTS, squad
from src.flow import penalty
from src.read import NULL, SCORE

from .bounded import policies
from .candidates import get
from .common import Trial, bootstrap, write


def retrieval():
    stats = []
    corrections = []
    for split in ["tune", "check", "test", "adv", "v2"]:
        d = squad(split)
        z = np.load(CACHE / f"{split}-rank.npz")
        y = d.labels
        for label in ["bm", "bge", "quant", "hybrid", "mixed", "prior"]:
            a = z[label]
            rank = a == y[:, None]
            stats.append(
                dict(
                    split=split,
                    ranker=label,
                    n=len(y),
                    **{f"hit{k}": rank[:, :k].any(1).mean() for k in (1, 3, 4, 8, 24)},
                    mrr=(rank / (1 + np.arange(a.shape[1]))).sum(1).mean(),
                )
            )
        if split not in ("test", "adv"):
            continue
        t = Trial(split)
        cfg = json.loads((OUT / "bounded.json").read_text())["two-1.7"]
        w, n = policies(t, cfg)
        raw = t.o[:, :, SCORE] - 0.5 * t.o[:, :, NULL]
        direct = (t.p + 1.5 * raw).argmax(1)
        capped = np.maximum(-16.0, penalty(t.o, 1.0, 13.0, 0.5))
        assert np.all((t.p + capped).argmax(1) == w)
        rank = np.where(t.hit.max(axis=1) > 0, t.hit.argmax(axis=1), 8)
        for label, mask in [
            ("all", rank >= 0),
            ("top", rank == 0),
            ("2-4", (rank >= 1) & (rank <= 3)),
            ("5-8", (rank >= 4) & (rank <= 7)),
            ("miss", rank > 7),
        ]:
            if not mask.any():
                continue
            for metric, arr in [
                ("f1", t.f1),
                ("em", t.em),
                ("hit", t.hit),
                ("grounded", t.support),
            ]:
                x, y = arr[t.i, w][mask], arr[t.i, direct][mask]
                a, lower_ci, u = bootstrap(x - y, t.cluster[mask])
                corrections.append(
                    dict(
                        split=split,
                        quartile=label,
                        n=mask.sum(),
                        metric=metric,
                        reads=n[mask].mean(),
                        adaptive=x.mean(),
                        fixed=y.mean(),
                        diff=a,
                        lo=lower_ci,
                        hi=u,
                    )
                )
        np.savez_compressed(
            RESULTS / f"bounded_{split}_decisions.npz",
            depth=n,
            winner=w,
            direct=direct,
            f1=t.f1[t.i, w],
            hit=t.hit[t.i, w],
            source_rank=rank + 1,
        )
    write("qa_retrieval", stats)
    write("bounded_sources", corrections)


def cross():
    rows = []
    for name, n in [("ettin", 0), ("msmarco", 2048), ("colbert", 0)]:
        if name == "colbert" and not (CACHE / "test-colbert-cache.npz").exists():
            continue
        t = Trial("test", n)
        teacher = get("test", name, t.rows, t.ids)[:, :, 0]
        if name == "ettin":
            train = Trial("tune", 2048)
            val = get("tune", name, train.rows, train.ids)[:, :, 0]
            options = []
            for weight in [0, 0.15, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8, 16]:
                win = (train.p * weight + val).argmax(1)
                options.append((train.hit[train.i, win].mean(), weight))
            knobs = [("trained", max(options)[1])]
        else:
            knobs = []
        for label, a in [("pure", 0), ("fusion", 1), *knobs]:
            vals = teacher + a * t.p
            w = vals.argmax(1)
            ids = np.argsort(-vals, axis=1)
            top3 = np.take_along_axis(t.hit, ids[:, :3], axis=1).max(1)
            details = dict(
                method=name,
                kind=label,
                weight=a,
                hit3=float(top3.mean()),
                cross=8,
                **t.measure(w, 1),
            )
            rows.append(details)
        for key in ["one", "four", "eight", "two-1.7"]:
            if key == "two-1.7":
                w, depth = policies(t, json.loads((OUT / "bounded.json").read_text())[key])
            else:
                depth = dict(one=1, four=4, eight=8)[key]
                w = (t.p + 1.5 * (t.o[:, :, SCORE] - 0.5 * t.o[:, :, NULL]))[:, :depth].argmax(1)
            rows.append(
                dict(method="reader", kind=key, weight="", hit3="", cross=0, **t.measure(w, depth))
            )
    write("qa_cross", rows)


if __name__ == "__main__":
    retrieval()
    cross()

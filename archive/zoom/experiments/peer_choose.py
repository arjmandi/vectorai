"""Development on NanoBEIR-en only. No imports from forum evaluation."""

import json
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from src.data import OUT
from src.peer_spend import Rule, hindsight, paths, serve

from .common import write
from .nano_data import DOMAINS
from .nano_purchase import cache
from .nano_review import path

POINTS = (6, 8, 12, 16, 24)
CORE = (8, 12, 16)
MAIN = Rule()
PICK = OUT / "peer.json"


def space():
    for (begin, step), alpha, beta, floor, mode, adapt in product(
        [(2, 2), (4, 2), (4, 4), (8, 2), (8, 4)],
        (0.5, 1.0, 1.5, 2.0, 3.0),
        (0.5, 1.0, 2.0, 4.0),
        (0.0, 0.1),
        ("best", "individual", "gap", "absolute", "prior"),
        (False, True),
    ):
        if mode == "prior" and adapt:
            continue
        yield Rule(begin, step, alpha, beta, floor, mode, adapt)


@dataclass
class Study:
    name: str
    z: np.ndarray
    prior: np.ndarray
    bill: np.ndarray
    raw: np.ndarray
    late: np.ndarray

    @classmethod
    def load(cls, task, model):
        with np.load(path(task, model)) as f, np.load(cache(task, model)) as c:
            fee = np.column_stack([np.zeros(len(f["ids"]), "i"), f["lengths"].cumsum(1)])
            return cls(
                task, f["logits"].astype("d"), c["prior"][:, :-1].max(1), fee, c["raw"], c["late"]
            )


def address(z, rule, reward, target):
    _, n = rule.size(z.shape[1], target, len(z))
    return rule.start + rule.step * hindsight(reward, n)


def development():
    sets = [Study.load(k, "static") for k in DOMAINS]
    keys = list(space())
    rows = []
    for j, r in enumerate(keys):
        values = {a: [] for a in POINTS if a >= r.start}
        for b in sets:
            v = paths(b.z, r, b.prior)
            ix = np.arange(len(v))
            for cap in values:
                w = address(b.z, r, v, cap)
                hit = b.raw[ix, w, 0]
                values[cap].append(
                    [
                        hit.mean(),
                        hit[b.late].mean() if b.late.any() else np.nan,
                        w.mean(),
                        b.bill[ix, w].mean(),
                    ]
                )
        record = dict(code=j, **asdict(r))
        for cap, tar in values.items():
            pooled = np.nanmean(tar, axis=0)
            for k, x in zip(("ndcg", "late", "calls", "tokens"), pooled, strict=True):
                record[k + str(cap)] = x
        for field in ("ndcg", "late"):
            record[field] = np.mean([record[field + str(t)] for t in CORE])
        rows.append(record)
        if j % 200 == 0:
            print(j, flush=True)
    t = pd.DataFrame(rows)
    t = t.sort_values(["ndcg", "late", "code"], ascending=[False, False, True])
    write("peer_development", t.to_dict("records"))

    def best(s):
        return keys[int(t[s].iloc[0].code)]

    # Only the highest-confidence prior control needs a learned reader.
    chosen = dict(
        original=MAIN,
        adaptive=best(t["update"]),
        one=best(~t["update"]),
        margin=best(t["mode"] == "gap"),
        maximum=best(t["mode"] == "best"),
        simple=best(t["mode"] != "prior"),
        strong=best((t["mode"] == "best") & ~t["update"]),
    )
    chosen["withheld"] = replace(chosen["adaptive"], update=False)
    chosen["initial"] = replace(MAIN, update=False)
    PICK.write_text(
        json.dumps({k: asdict(r) for k, r in chosen.items()}, indent=2, sort_keys=True) + "\n"
    )
    for key, r in chosen.items():
        print(key, r, flush=True)


def chosen():
    return {k: Rule(**v) for k, v in json.loads(PICK.read_bytes()).items()}


def audit(model):
    log = []
    for task in DOMAINS:
        b = Study.load(task, model)
        n = len(b.z)
        ix = np.arange(n)

        def read(i, j, z=b.z):
            return z[i, j]

        for name, r in chosen().items():
            reward = paths(b.z, r, b.prior)
            for cap in POINTS:
                if cap < r.start:
                    continue
                answer = address(b.z, r, reward, cap)
                for grid in (
                    [0, 1, 2, 4, 16, 64, 256, 4096] if name in ("adaptive", "original") else [0]
                ):
                    w, seen, rounds = serve(n, 32, cap, r, read, b.prior, True, grid)
                    actual = paths(b.z, r, b.prior, grid)
                    np.testing.assert_array_equal(w, address(b.z, r, actual, cap))
                    if not grid:
                        slow, _, trace = serve(n, 32, cap, r, read, b.prior, False, 0)
                        np.testing.assert_array_equal(w, slow)
                    diff = abs(actual - reward)
                    lost = 0.0
                    for goal, sign in ((answer, 1), (w, -1)):
                        count = (goal[:, None] - r.start) // r.step
                        lost += sign * (reward * (np.arange(reward.shape[1])[None] < count)).sum()
                    assert (
                        lost >= -1.0e-11
                        and lost <= 2 * diff.max() * (w.sum() - r.start * n) / r.step + 1e-10
                    )
                    log.append(
                        dict(
                            task=task,
                            method=name,
                            cap=cap,
                            grid=grid,
                            n=n,
                            mean=w.mean(),
                            rounds=len(rounds),
                            sequential=len(trace),
                            most=max(rounds),
                            extra=len(rounds) - 1,
                            after=rounds[1] if len(rounds) > 1 else 0,
                            bill=int(w.sum()),
                            tokens=b.bill[ix, w].sum(),
                            ndcg=b.raw[ix, w, 0].mean(),
                            late=b.raw[ix, w, 0][b.late].mean() if b.late.any() else np.nan,
                            maxerr=diff.max(),
                            changed=(answer != w).sum(),
                            loss=lost,
                        )
                    )
    write("peer_audit_" + model, log)


if __name__ == "__main__":
    development()
    audit("static")

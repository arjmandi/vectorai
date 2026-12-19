"""Fixed original readers and bounded output files for the two-title attribution audit."""

import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from .common import RESULTS, TMP

NODES = (2, 3, 5, 9, 17, 33, 65, 129, 513, 4097, 65537)
CACHE = TMP / "attribution"
ROOT = Path(__file__).resolve().parents[1]
NEGATION = ("no", "never", "not", "nothing", "nobody", "neither", "none")


def check(ok, *message):
    if not ok:
        raise ValueError(message or "Attribution check failed")


def checksum(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_plan():
    for line in (ROOT / "ATTRIBUTION-PLAN.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        check(checksum(ROOT / name) == sha, name)


def record(tag, arrays, mode):
    """Retry-safe. Never change a completed prediction. Verification requires a full replay."""
    check(mode in ("export", "verify"))
    CACHE.mkdir(exist_ok=True, parents=True)
    file = CACHE / f"{tag}.npz"
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    for k, v in arrays.items():
        check(v.dtype.kind in "bifu" and np.isfinite(v).all(), tag, k)
    if mode == "export" and not file.exists():
        pending = file.with_suffix(".pending")
        with pending.open("wb") as f:
            np.savez_compressed(f, **arrays)
        pending.replace(file)
    with np.load(file, allow_pickle=False) as copy:
        check(set(copy) == set(arrays), tag)
        for k, v in arrays.items():
            a = copy[k]
            check(a.dtype == v.dtype and np.array_equal(a, v), tag, k)


def get(tag):
    with np.load(CACHE / f"{tag}.npz", allow_pickle=False) as copy:
        return dict(copy)


def report(tag, rows, mode):
    check(mode in ("export", "verify") and len(rows))
    file = RESULTS / f"attribution_{tag}.csv"
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        check(list(row) == list(rows[0]), tag)
        writer.writerow(row)
    data = text.getvalue().encode()
    if mode == "export" and not file.exists():
        with file.open("xb") as f:
            f.write(data)
    check(file.read_bytes() == data, file.name)


def ranks(scores):
    """Stable in passage order. The selected set uses source ids in ascending tie order."""
    check(scores.ndim == 2 and np.isfinite(scores).all())
    return np.argsort(-scores, axis=1, kind="stable")


def pooled(values, cuts):
    check(cuts[0] == 0 and cuts[-1] == len(values) and (np.diff(cuts) > 0).all())
    return np.add.reduceat(values.astype("d"), cuts[:-1], axis=0) / np.diff(cuts)[:, None]


def decisions(scores, ref, gold):
    """Compare equal-size choices with the corresponding direct reader."""
    order, target = ranks(scores), ranks(ref)
    check(order.shape == target.shape and len(gold) == len(scores) and scores.shape[1] > 3)
    change = np.max(np.abs(scores.astype("d") - ref), axis=1)
    ends = np.take_along_axis(ref.astype("d"), target[:, 2:4], axis=1)
    gaps = ends[:, 0] - ends[:, 1]
    result = []
    for i, g in enumerate(gold):
        check(bool(g) and 0 <= min(g) and max(g) < order.shape[1])
        top = set(order[i, :3])
        rank = next(j + 1 for j, p in enumerate(order[i]) if p in g)
        certified = gaps[i] > 2 * change[i] + 1e-12
        same = top == set(target[i, :3])
        check(not certified or same, i)
        result.append(
            dict(
                rank=rank,
                any1=int(rank == 1),
                any3=int(rank <= 3),
                all3=int(g <= top),
                any10=int(rank <= 10),
                same3=int(same),
                certified=int(certified),
                gap=float(gaps[i]),
                perturb=float(change[i]),
                ids=" ".join(map(str, order[i, :3])),
            )
        )
    return result


def compare(first, second, n=10000, seed=182887):
    """Two equal-status titles. Report each component as well as a descriptive paired interval."""
    check(len(first) == len(second) == 2 and n >= 2000)
    diff = []
    wins = losses = 0
    for a, b in zip(first, second, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        check(a.ndim == 1 and a.shape == b.shape and len(a))
        check(np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all())
        diff.append(100 * (a.mean() - b.mean()))
        wins += int((a > b).sum())
        losses += int((a < b).sum())
    rng = np.random.default_rng(seed)
    sim = np.asarray(diff)[rng.integers(2, size=(n, 2))].mean(axis=1)
    lo, hi = np.quantile(sim, [0.025, 0.975])
    return dict(
        n=sum(map(len, first)),
        wins=wins,
        losses=losses,
        alice=diff[0],
        oz=diff[1],
        mean=np.mean(diff),
        lo=lo,
        hi=hi,
        draws=n,
        seed=seed,
    )


def passage_masks(guess, truth, offsets, neg):
    """At each fixed passage record perfect reconstruction, negative words and spurious ones."""
    check(guess.shape == truth.shape and guess.ndim == 1)
    check(offsets[0] == 0 and offsets[-1] == len(truth) and (np.diff(offsets) > 0).all())
    is_neg, says_neg = np.isin(truth, neg), np.isin(guess, neg)
    good = guess == truth
    neg_good = good | ~(is_neg | says_neg)
    start = offsets[:-1]
    return dict(
        tokens=good,
        target=is_neg,
        inserted=(~is_neg & says_neg),
        removed=(is_neg & ~says_neg),
        substituted=is_neg & says_neg & ~good,
        clean=np.logical_and.reduceat(good, start),
        negative_clean=np.logical_and.reduceat(neg_good, start),
        marked=np.logical_or.reduceat(is_neg, start),
    )


def combined(orders, gold, masks):
    outcome = []
    for choice, targets in zip(orders, gold, strict=True):
        check(len(choice) == len(set(choice)) == 3)
        found = set(choice) & targets
        has_neg = {t for t in targets if masks["marked"][t]}
        outcome.append(
            dict(
                retrieved=int(bool(found)),
                exact=int(any(masks["clean"][p] for p in found)),
                protected=int(any(masks["negative_clean"][p] for p in found)),
                eligible=int(bool(has_neg)),
                retrieved_negative=int(bool(found & has_neg)),
                protected_negative=int(any(masks["negative_clean"][p] for p in found & has_neg)),
            )
        )
    return outcome

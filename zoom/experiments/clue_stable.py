"""Separate changes due to spacing, cancellation, learned splits and final ties."""

import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.clue_reader import RATES, Question, features, signal
from src.clue_text import Sections
from src.coincidence import effective
from src.coincident_reader import Panel
from src.fragment_rank import marks, sample
from src.library_direct import Scalar
from src.library_search import order, take
from src.native import extension

from .clue_data import HOME, path
from .clue_fit import assets, books, file, read, sample_path, vectors
from .clue_scores import probes, slices
from .common import write
from .dictionary_parity import load
from .library_report import Evaluation
from .volume_data import full, gold, titles

GAPS = np.array([36, 42, 48])
MODELS = ("original", "positive", "clipped", "retrained", "drop")


def solver(j):
    t = Sections.read(path(j, "local"))
    return extension("clue_stable").Positive(t.ptr, t.x)


def omit(x):
    return np.delete(x, len(x) - 49 + GAPS, axis=0)


def fit():
    start = clock()
    tables = {k: load(k) for k in ("sse", "shimmer")}
    records = []
    parts = []
    for j in titles("train"):
        qs = full(j)["questions"]
        w, _ = books(j)
        u = vectors(j, qs, tables)
        p = Question(assets(j).request(qs, u, False), w).panel("wide")
        keep, match, count = marks(gold(j), p.ids)
        rows, cols, weight = sample(match, seed=7231 + 17 * j)
        idx = keep[rows] * p.ids.shape[1] + cols
        v = solver(j).values(u["local"], p.ids, RATES)[:, idx].astype("f")
        with np.load(sample_path(j, "wide")) as f:
            peak, y = f["peak"], f["y"]
            np.testing.assert_array_equal(f["w"], weight)
            np.testing.assert_array_equal(y, match[rows, cols])
            np.testing.assert_allclose(f["x"], p.x[:, idx], atol=2e-6)
            np.testing.assert_allclose(f["extra"], p.extra[:, idx], atol=2e-6)
            old = peak[GAPS]
            np.testing.assert_allclose(old, v, atol=2e-7)
            assert v.min() >= 0
            records.append(
                dict(
                    book=j,
                    pairs=len(y),
                    n=old.size,
                    negative=(old < 0).sum(),
                    structural=(v == 0).sum(),
                    fake=((v == 0) & (old != 0)).sum(),
                    lost=((v > 0) & (old <= 0)).sum(),
                    maxerr=abs(v - old).max(),
                    lastneg=(old[-1] < 0).sum(),
                )
            )
            peak[GAPS] = v
            parts.append((features(Panel(None, f["x"], f["extra"]), "joint", peak), y, weight))
        print("reconstructed", j, records[-1], flush=True)
    write("clue_stable_train", records)
    x, y, weight = [np.concatenate(t, axis=-1) for t in zip(*parts, strict=True)]
    del parts
    elapsed = clock() - start
    rows = []
    for key, z in (("wide_stable", x), ("wide_drop", omit(x))):
        s = clock()
        m = CatBoostClassifier(
            iterations=210,
            depth=6,
            learning_rate=0.1,
            l2_leaf_reg=2,
            thread_count=2,
            random_seed=724,
            allow_writing_files=False,
            verbose=False,
        )
        m.fit(Pool(z.T, label=y, weight=weight))
        m.save_model(str(file(key)))
        rows.append(
            dict(
                model=key,
                features=len(z),
                n=len(y),
                positive=y.sum(),
                preparation=elapsed,
                seconds=clock() - s,
                bytes=file(key).stat().st_size,
            )
        )
    write("clue_stable_fits", rows)


def stress():
    m = extension("clue_stable")
    rng = np.random.default_rng(6920)
    out = []
    for power in [3, 4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20]:
        n = 1 << power
        for mode in ("random", "nested", "alternate", "tiny"):
            x = rng.random((n, 2))
            if mode == "nested":
                x.sort(axis=1)
            if mode in ("alternate", "tiny"):
                low = 0 if mode == "alternate" else 1.0 - 1.0e-13
                x[::2] = [low, 1.0]
                x[1::2] = [1.0, low]
            # Three rates. Warm up on short inputs and amortize call overhead.
            m.sweep(x[:8], RATES)
            m.direct(x[:8], RATES)
            row = dict(mode=mode, n=n, closed=None)
            for key, f in (("sweep", m.sweep), ("direct", m.direct)):
                if key == "direct" and n > 16384:
                    continue
                count = max(1, 8192 // n)
                times = []
                for _ in range(3 if n <= 16384 else 1):
                    s = clock()
                    for _ in range(count):
                        got = f(x, RATES)
                    times.append((clock() - s) / count)
                if key == "sweep":
                    ref = got
                    for k, g in enumerate(got):
                        row["value" + str(k)] = g
                    assert np.all(got >= 0)
                    if mode == "nested":
                        assert not np.any(got)
                    if mode in ("alternate", "tiny"):
                        # All components longer than a singleton are eligible.
                        p = -np.expm1(-RATES)
                        mean = 1 + (n - 1) * p
                        exact = (1.0 - low) * (1.0 - (2 * p + (n - 2) * p * p) / mean)
                        np.testing.assert_allclose(got, exact, rtol=2e-12, atol=1e-27)
                        row["closed"] = abs(got - exact).max()
                else:
                    np.testing.assert_allclose(got, ref, rtol=5.0e-12, atol=1e-25)
                    row["error"] = abs(got - ref).max()
                row[key] = np.median(times)
                row[key + "_calls"] = count * len(times)
            out.append(row)
            print(n, mode, row["sweep"], flush=True)
    write("clue_stable_stress", out)


def laws():
    yield ("exact", 0), RATES
    for n in (2, 16, 256, 4096, 1048576, 2**48):
        u, v = effective(RATES, n)
        yield ("forward", n), u
        yield ("backward", n), v
    yield ("no_cuts", 0), np.zeros(3)
    yield ("all_cuts", 0), np.full(3, 1000.0)


def rank(p, peak, new, trees):
    cache = features(p, "joint", peak)

    def score(data, key):
        return Panel(p.ids, data, None).rank("direct", trees[key])

    yield "original", score(cache, "wide_joint")
    yield "drop", score(omit(cache), "wide_drop")
    index = len(cache) - 49 + GAPS
    cache[index] = np.where(peak[GAPS] < 1.0e-10, 0.0, peak[GAPS])
    yield "clipped", score(cache, "wide_joint")
    cache[index] = new
    yield "positive", score(cache, "wide_joint")
    yield "retrained", score(cache, "wide_stable")


def compare(a, b, out, tag=""):
    for k in (8, 32):
        u, v = a[:, :k], b[:, :k]
        out[tag + "order" + str(k)] = (u != v).any(1).sum()
        out[tag + "sets" + str(k)] = (np.sort(u, 1) != np.sort(v, 1)).any(1).sum()


def run():
    opts = list(laws())
    trees = {k: read(k) for k in ("wide_joint", "wide_drop", "wide_stable")}
    size, p, ask, v = probes("test")
    offset, active, logp = slices(p, size)
    score = {(k, *key): np.full((len(p), 32), -np.inf) for k in MODELS for key, _ in opts}
    loc = {key: np.zeros((len(p), 32), "i") for key in score}
    log = []
    audit = []
    for j, b in enumerate(titles("test")):
        use = np.flatnonzero(active[:, j])
        h = assets(b)
        w, atom = books(b)
        stable = solver(b)
        for lo in range(0, len(use), 40):
            rows = use[lo : lo + 40]
            q = {k: v[k][rows] for k in ("gloss", "sse", "table256", "table1024", "local")}
            x = Question(h.request([ask[i] for i in rows], q), w).panel("wide")
            s = clock()
            all_pos = stable.values(q["local"], x.ids, np.concatenate([r for _, r in opts]))
            charged = clock() - s
            s = clock()
            once = stable.values(q["local"], x.ids, RATES)
            extra = clock() - s
            np.testing.assert_array_equal(once, all_pos[:3])
            ref = {}
            for index, ((mode, n), r) in enumerate(opts):
                s = clock()
                peak = signal(atom, q["local"], x.ids, "joint", r)
                bill = clock() - s
                new = all_pos[3 * index : 3 * index + 3].astype("f")
                assert new.min() >= 0
                old = peak[GAPS]
                total = abs(old - new)
                assert total.max() < 2e-7
                audit.append(
                    dict(
                        book=b,
                        start=lo,
                        method=mode,
                        grid=n,
                        n=old.size,
                        atoms=int(peak[0].sum()),
                        negative=(old < 0).sum(),
                        zero=(new == 0).sum(),
                        fake=((new == 0) & (old != 0)).sum(),
                        lost=((new > 0) & (old <= 0)).sum(),
                        small=((new > 0) & (new < 1e-10)).sum(),
                        maxerr=total.max(),
                        old_seconds=bill,
                        added_seconds=(extra if index == 0 else 0.0),
                        shared_seconds=(charged if index == 0 else 0.0),
                    )
                )
                it = rank(x, peak, new, trees)
                for _ in MODELS:
                    s = clock()
                    k, z = next(it)
                    elapsed = clock() - s
                    if index == 0:
                        ref[k] = z
                    diff = abs(z - ref[k])
                    key = (k, mode, n)
                    ix = order(z, 32)
                    logits = Scalar(1.0, 0.0).mapping(take(z, ix)) + logp[rows, j, None]
                    starts = take(x.ids, ix) + offset[j]
                    m = np.hstack([score[key][rows], logits])
                    ids = np.hstack([loc[key][rows], starts])
                    keep = order(m, 32)
                    score[key][rows] = take(m, keep)
                    loc[key][rows] = take(ids, keep)
                    log.append(
                        dict(
                            book=b,
                            start=lo,
                            model=k,
                            method=mode,
                            grid=n,
                            n=z.size,
                            seconds=elapsed,
                            changed=(diff != 0).sum(),
                            logit=diff.max(),
                            old_changed=(z != ref["original"]).sum(),
                            old_logit=abs(z - ref["original"]).max(),
                        )
                    )
        print("stable", j, b, len(use), flush=True)
    truth = Evaluation("test").book
    primary = truth.groups["primary"]
    with np.load(HOME / "answers-test.npz") as f:
        orig = f["wide_joint_512"]
    np.testing.assert_array_equal(loc["original", "exact", 0], orig)
    write("clue_stable_blocks", log)
    write("clue_stable_gaps", audit)
    index = pd.DataFrame(log)
    records = []
    for (k, mode, n), ans in loc.items():
        assert np.isfinite(score[k, mode, n]).all()
        sub = index[(index.model == k) & (index.method == mode) & (index.grid == n)]
        out = dict(
            model=k,
            method=mode,
            grid=n,
            n=len(ans),
            proposals=sub.n.sum(),
            seconds=sub.seconds.sum(),
            changed=sub.changed.sum(),
            logit=sub.logit.max(),
            old_changed=sub.old_changed.sum(),
            old_logit=sub.old_logit.max(),
        )
        compare(ans, loc[k, "exact", 0], out)
        compare(ans, orig, out, "old_")
        compare(ans, loc["positive", mode, n], out, "positive_")
        for d in (8, 32):
            share = truth.share(ans[:, :d])[primary]
            out["complete" + str(d)] = (share == 1.0).mean()
            out["coverage" + str(d)] = share.mean()
        records.append(out)
    write("clue_stable", records)
    np.savez_compressed(HOME / "stable-exact.npz", **{k: loc[k, "exact", 0] for k in MODELS})


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"fit": fit, "stress": stress, "run": run}[job]()

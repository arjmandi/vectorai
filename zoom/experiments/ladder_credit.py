"""Training-only derivative signals and integration checks in a separate word game."""

import sys
import time

import numpy as np
from rapidfuzz.distance import LCSseq

from src.data import key
from src.overview import BUDGETS, tokens
from src.word_change import labels, prior

from .article_fit import chunks
from .common import write
from .ladder_data import ROOT, TRAIN
from .ladder_inputs import name


def compute(part, offset, docs, strata=16):
    if part not in TRAIN:
        raise ValueError("The writer never has access to these signals on new papers")
    with np.load(name(part, offset)) as data:
        lengths = data["length"]
        choice = data["choice"]
        ptr = data["ptr"]
        s = data["sent"]
        local = data["sentence"][:, 7:10].astype("f")
        assert np.array_equal(data["ids"], [a["id"] for a in docs])
    stats = []
    output = []
    for i, d in enumerate(docs):
        group = slice(s[i], s[i + 1])
        used = choice[group]
        g = [tokens(w) for k in used for w in d["sentences"][k].split()]
        assert len(g) == ptr[i + 1] - ptr[i]
        h = lengths[group]
        z = []
        for k, cap in enumerate(BUDGETS):
            seed = int(key(d["id"] + "-" + str(k))[:12], 16)
            rng = np.random.default_rng(seed)
            truth = tokens(d["targets"][k])
            rate = prior(local[group, k], h)
            start = time.perf_counter()
            targets, interaction, base = labels(g, truth, rate, int(cap), rng, n=strata)
            stop = time.perf_counter()
            last = h.cumsum() - 1
            targets[last, :, 2] = 0.0
            joint = np.delete(interaction, last, axis=1)
            total = LCSseq.similarity([w for row in g for w in row], truth)
            stats.append(
                dict(
                    part=part,
                    index=offset + i,
                    level=k,
                    n=len(g),
                    strata=strata,
                    match=total,
                    expected=targets[:, 0, 0].sum(),
                    near=targets[:, 1, 0].sum(),
                    uniform=base[0],
                    local=base[1],
                    complementary=(joint[0] > 0).sum(),
                    substitutes=(joint[0] < 0).sum(),
                    seconds=stop - start,
                )
            )
            z.append(targets)
        output.append(np.stack(z, axis=2))
    ans = np.concatenate(output)
    if ans.shape != (int(ptr[-1]), 2, 3, 4) or np.any(ans < 0) or not np.isfinite(ans).all():
        raise ValueError("Invalid training labels")
    return ptr, ans, stats


def verify():
    log = []
    for part, offset, docs, _ in chunks(TRAIN):
        ptr, reference, _ = compute(part, offset, docs, 256)
        for n in (1, 4, 8, 16, 32, 64):
            p, estimate, stats = compute(part, offset, docs, n)
            np.testing.assert_array_equal(ptr, p)
            for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
                for k in range(3):
                    stat = stats[i * 3 + k]
                    for j, mode in enumerate(("full", "near")):
                        x = estimate[a:b, j, k, 0]
                        y = reference[a:b, j, k, 0]
                        log.append(
                            dict(
                                part=part,
                                index=offset + i,
                                level=k,
                                mode=mode,
                                n=len(x),
                                strata=n,
                                mae=abs(x - y).mean(),
                                rmse=np.sqrt(((x - y) ** 2).mean()),
                                worst=abs(x - y).max(),
                                residual=abs(stat["match"] - stat["expected"]),
                                mass=y.sum(),
                                seconds=stat["seconds"],
                            )
                        )
        print(part, offset, len(log), flush=True)
        if offset >= 12:
            break
    write("ladder_integral", log)


def train():
    start = time.perf_counter()
    log = []
    for part, offset, docs, _ in chunks(TRAIN):
        ptr, y, stats = compute(part, offset, docs)
        file = ROOT / f"derivative-{part}-{offset}.npz"
        tmp = file.with_suffix(".temporary.npz")
        np.savez(tmp, ptr=ptr, label=y.astype("f2"))
        tmp.replace(file)
        log += stats
        if offset % 96 == 0 or len(docs) < 12:
            print(part, offset, int(ptr[-1]), round(time.perf_counter() - start, 1), flush=True)
    write("ladder_derivative", log)


if __name__ == "__main__":
    {"train": train, "verify": verify}[sys.argv[1]]()

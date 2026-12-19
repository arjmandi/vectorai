"""Independent scoring for the frozen GutenQA rankings. Preserve the exact source contract."""

import hashlib
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CUTS = (1, 2, 5, 10, 20)
CHECKSUMS = {
    "gutenqa_chunks": "ee544a9c7e046464c3ff9329b33e848a9d7a29d7936d4cff92ed1b984549397d",
    "questions": "7d5b9ab95cfd78afa606e77c84d67ff12f0235978d9ab9b03f483af7952ff516",
    "guten_ranks": "e6c265bfd688c80c6e6b57d24c9e09ad1068d4248e3c8782fa9d0463e622377a",
}
REASONS = ("literal", "space_only", "compatibility", "still_absent")


def ensure(x, msg="Inconsistent published data or ranks"):
    if not x:
        raise ValueError(msg)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(t):
    return hashlib.sha256(t.encode()).hexdigest()


def open_release(folder):
    """Read the public files only. No private model tensors, pickles or source code."""
    import pyarrow.parquet as pq

    columns = {
        "gutenqa_chunks": ("Chunk",),
        "questions": ("Question", "Chunk Must Contain"),
    }
    groups = {}
    for stem, cols in columns.items():
        path = folder / (stem + ".parquet")
        ensure(sha(path) == CHECKSUMS[stem], f"Wrong data revision for {stem}")
        rows = defaultdict(list)
        table = pq.ParquetFile(path)
        for part in table.iter_batches(columns=["Book ID", "Chunk ID", *cols], use_threads=False):
            for r in part.to_pylist():
                rows[int(r["Book ID"])].append(r)
        ensure(sorted(rows) == list(range(100)))
        groups[stem] = rows
    ensure(sum(map(len, groups["gutenqa_chunks"].values())) == 36917)
    for book_id in sorted(range(100), key=lambda k: key(f"guten:v1:{k}")):
        passages = groups["gutenqa_chunks"][book_id]
        questions = groups["questions"][book_id]
        ensure([r["Chunk ID"] for r in passages] == list(range(len(passages))))
        ensure(len(questions) == 30 == len({r["Question"] for r in questions}))
        yield (
            book_id,
            [r["Chunk"] for r in passages],
            sorted(questions, key=lambda x: key(x["Question"])),
        )


def space(t):
    return " ".join(t.split())


def compat(t):
    return space(unicodedata.normalize("NFKC", t).lower())


def locate(words, rows):
    """Only 'literal' is eligible for credit. Test other text conventions separately."""
    folded = [s.lower() for s in words]
    spaced = list(map(space, folded))
    normalized = [compat(t) for t in words]
    match = np.zeros((len(rows), len(words)), dtype=bool)
    stats = dict.fromkeys(REASONS, 0)
    stats.update(annotated=0, duplicate=0, adjacent_space=0)
    for i, row in enumerate(rows):
        phrase = row["Chunk Must Contain"]
        ref = row["Chunk ID"]
        ensure(phrase and phrase.strip() and int(ref) == ref and 0 <= ref < len(words))
        text = phrase.lower()
        match[i] = [text in t for t in folded]
        if match[i].any():
            stats["literal"] += 1
            stats["annotated"] += int(match[i, int(ref)])
            stats["duplicate"] += int(match[i].sum() > 1)
        elif any(space(text) in t for t in spaced):
            stats["space_only"] += 1
        elif any(compat(phrase) in t for t in normalized):
            stats["compatibility"] += 1
        else:
            stats["still_absent"] += 1
        if not match[i].any() and not any(space(text) in t for t in spaced):
            pair = space(text)
            stats["adjacent_space"] += int(
                any(pair in (spaced[j] + " " + spaced[j + 1]) for j in range(len(words) - 1))
            )
    ensure(sum(stats[k] for k in REASONS) == len(rows))
    return match, stats


def evaluate(ids, match, labels, size, target_words):
    """Use first-hit ranks, one-based. Zero means no hit in the submitted list."""
    n, m, d = ids.shape
    ensure(match.shape == (n, len(size)) and d == 20 and ids.dtype.kind in "iu")
    ensure(ids.min() >= 0 and ids.max() < len(size))
    ensure((np.diff(np.sort(ids, axis=-1), axis=-1) > 0).all(), "Repeated candidate")
    ensure(size.min() > 0 and len(labels) == n == len(target_words))
    ix = np.arange(n)[:, None, None]
    flag = match[ix, ids]
    original = ids == labels[:, None, None]
    rank = np.where(flag.any(-1), flag.argmax(-1) + 1, 0)
    source = np.where(original.any(-1), original.argmax(-1) + 1, 0)
    lengths = size[ids]
    j = np.maximum(0, rank - 1)
    first = lengths[np.arange(n)[:, None], np.arange(m)[None], j]
    penalty = np.minimum(1, target_words[:, None] / first)
    totals = []
    for k in CUTS:
        hit = (rank > 0) & (rank <= k)
        discount = hit / np.log2(1 + np.maximum(1, rank))
        totals.append(
            dict(
                hits=hit.sum(0),
                original=((source > 0) & (source <= k)).sum(0),
                words=lengths[:, :, :k].sum((0, 2)),
                discount=discount.sum(0),
                penalty=(penalty * hit).sum(0),
                weighted=(penalty * discount).sum(0),
            )
        )
    return rank, source, lengths[:, :, 0], totals


def summaries(methods, ranks, first_words, original):
    check_shape = (100, 30, len(methods))
    ensure(ranks.shape == first_words.shape == original.shape == check_shape)
    out = []
    for j, name in enumerate(methods):
        ok = ranks[:, :, j] == 1
        counts = dict(
            method=name,
            n=ok.size,
            top1=int(ok.sum()),
            generating=int((original[:, :, j] == 1).sum()),
            mean_words=first_words[:, :, j].mean(),
        )
        for cap in (48, 112, 224):
            fits = first_words[:, :, j] <= cap
            counts[f"fits_{cap}"] = int(fits.sum())
            counts[f"hit_fits_{cap}"] = int((ok & fits).sum())
        out.append(counts)
    return out


def paired(names, rank, tests, seed=120301):
    """Draw all 30 queries in a book together. Reselect the competitor on every draw."""
    n, q, m = rank.shape
    ensure(len(names) == len(set(names)) == m and (rank >= 0).all() and (rank <= 20).all())
    boot = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=10000).astype(float)
    out = []
    for k in CUTS:
        ok = (rank <= k) & (rank > 0)
        counts = ok.sum(1)
        sums = boot @ counts
        for primary, group, alts in tests:
            j = names.index(primary)
            rival = np.array([names.index(a) for a in alts])
            ensure(len(rival) and j not in rival and len(set(alts)) == len(rival))
            best = rival[counts[:, rival].sum(0).argmax()]
            mine = ok[:, :, j]
            other = ok[:, :, best]
            gains = int((mine & ~other).sum())
            losses = int((other & ~mine).sum())
            d = (sums[:, j] - sums[:, rival].max(1)) * (100 / (n * q))
            lo, hi, lo_two, hi_two = np.quantile(d, [0.025, 0.975, 0.0125, 0.9875])
            out.append(
                dict(
                    method=primary,
                    against=group,
                    k=k,
                    n=n * q,
                    rivals=len(alts),
                    best=names[best],
                    mine=int(mine.sum()),
                    other=int(other.sum()),
                    gains=gains,
                    losses=losses,
                    delta=100 * (gains - losses) / (n * q),
                    lo=lo,
                    hi=hi,
                    lower_two=lo_two,
                    upper_two=hi_two,
                    draws=len(d),
                    seed=seed,
                )
            )
    return out

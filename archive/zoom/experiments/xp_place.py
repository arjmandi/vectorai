"""Lock every sentence position before looking at development or test references."""

import sys
import time

import numpy as np

from src.guten import WIDTHS
from src.scope_pair import check, lock, save, sha, stamp
from src.xp_budget import labels
from src.xp_data import HOME, PARTS, SETTINGS, SIZES, emit, read
from src.xp_model import THRESHOLDS, posterior
from src.xp_place import NATIVE_FIELDS, Page, measure, place

from .xp_read import load
from .xp_source import reopen

PINS = (*SETTINGS, "XPROVENCE-BOUNDARIES-PLAN", "XPROVENCE-SCORED", "XPROVENCE-PLACE-CODE")


def path(part):
    check(part in PARTS)
    return HOME / (part + "-placed.npz")


def sequence(part, rows):
    if part.startswith("books"):
        from .guten_data import catalog, inputs

        i = 0
        for meta in catalog("val" if part.endswith("dev") else "test"):
            obj = inputs(meta)
            page = Page.from_text(obj.chunks)
            for q in obj.questions:
                check(rows[i].book == int(meta["book"]) and rows[i].question == q)
                yield i, page
                i += 1
        check(i == len(rows))
    else:
        for i, row in enumerate(rows):
            yield i, Page.from_text(row.texts)


def observations(a, rank, tokens):
    """Match the authors' CPU softmax and cumsum decision using a second implementation."""
    import torch

    torch.set_num_threads(1)
    prob = torch.softmax(torch.from_numpy(tokens), dim=-1).numpy()[:, 1].copy()
    check(prob.dtype == np.float32)
    raw = posterior(tokens)
    delta = float(np.max(np.abs(raw - prob)))
    check(delta <= 5.0e-7)
    values = measure(a, rank, tokens, prob)
    meta = dict(max_posterior_delta=delta)
    for j, t in enumerate(THRESHOLDS):
        cut = np.float32(t)
        bits = prob > cut
        count = np.r_[0, np.cumsum(bits, dtype="i8")]
        u, v = a.spans[:, 2:].T
        x = (count[v] - count[u]) / (v - u)
        check(np.array_equal(values.features[:, 1 + j], x))
        check(np.array_equal(values.features[:, 3 + j], x > t))
        tag = str(int(round(100 * t)))
        meta["token_changes_" + tag] = int((bits != (raw > cut)).sum())
        meta["token_margin_" + tag] = float(np.min(np.abs(prob - cut)))
        meta["sentence_ties_" + tag] = int((x == t).sum())
        c = np.r_[0, np.cumsum(raw > cut, dtype="i8")]
        meta["sentence_changes_" + tag] = int(((x > t) != ((c[v] - c[u]) / (v - u) > t)).sum())
    return values, meta


def pack(parts, book):
    cuts, extra, answer, touched, native, visible = zip(*parts, strict=True)
    mask = np.concatenate(answer, axis=-1)
    return dict(
        ptr=np.r_[0, np.cumsum(list(map(len, cuts)))],
        cuts=np.concatenate(cuts),
        extra=np.concatenate(extra),
        mask=np.packbits(mask, axis=-1, bitorder="little"),
        touched=np.concatenate(touched, axis=1),
        native=np.stack(native),
        v_ptr=np.r_[0, np.cumsum(list(map(len, visible)))],
        visible=np.concatenate(visible),
        labels=np.array(labels(book)),
        native_fields=np.array(NATIVE_FIELDS),
    )


def unpack(x, book, n):
    check(x["labels"].tolist() == list(labels(book)))
    check(x["native_fields"].tolist() == list(NATIVE_FIELDS))
    ptr = x["ptr"]
    u = len(x["cuts"])
    check(ptr.shape == x["v_ptr"].shape == (n + 1,))
    check(ptr[0] == x["v_ptr"][0] == 0 and ptr[-1] == u and x["v_ptr"][-1] == len(x["visible"]))
    check((np.diff(ptr) > 0).all() and (np.diff(x["v_ptr"]) >= 0).all())
    check(x["extra"].shape == (u,) and x["cuts"].shape == (u, 2))
    check(x["native"].shape == (n, 2, len(NATIVE_FIELDS)) and x["touched"].shape == (2, u))
    check(x["visible"].shape[1] == 4 and len(x["visible"].shape) == 2)
    check(x["mask"].shape == (len(labels(book)), 3, (u + 7) // 8))
    mask = np.unpackbits(x["mask"], axis=-1, count=u, bitorder="little").astype(bool)
    check(np.array_equal(x["mask"], np.packbits(mask, axis=-1, bitorder="little")))
    half = len(mask) // 2
    check((mask[:half, :-1] <= mask[:half, 1:]).all())
    check(np.array_equal(mask[:half, 0], mask[half:, 0]))
    check((x["extra"] >= 0).all())
    lengths = (x["cuts"][:, 1] - x["cuts"][:, 0]).astype("i8")
    check((x["extra"] < lengths).all() and (x["cuts"] >= 0).all())
    if not book:
        check(not x["extra"].any())
        check((np.add.reduceat(lengths, ptr[:-1]) <= WIDTHS[-1]).all())
        check((np.diff(ptr) <= 12).all())
    widths = np.add.reduceat(mask * lengths, ptr[:-1], axis=2)
    check((widths <= np.array(WIDTHS)[:, None]).all())
    total = np.add.reduceat(x["touched"] * lengths, ptr[:-1], axis=1)
    check(np.array_equal(total.T, x["native"][:, :, 5]))
    check(np.array_equal(total.T == 0, x["native"][:, :, 7]))
    return dict(x, mask=mask)


def sample(z, i):
    a, b = z["ptr"][i : i + 2]
    u, v = z["v_ptr"][i : i + 2]
    return (
        z["cuts"][a:b],
        z["extra"][a:b],
        z["mask"][:, :, a:b],
        z["touched"][:, a:b],
        z["native"][i],
        z["visible"][u:v],
    )


def opened(part):
    lock("XPROVENCE-PLACED")
    meta = next(r for r in read("placed") if r["part"] == part)
    check(sha(path(part)) == meta["sha"])
    with np.load(path(part), allow_pickle=False) as f:
        x = dict(f)
    check(stamp(x) == meta["digest"])
    return unpack(x, part.startswith("books"), SIZES[part])


def project(part, mode):
    book = part.startswith("books")
    items = reopen(part)
    a, rank, tokens = load(part)
    t0 = time.perf_counter()
    values, meta = observations(a, rank, tokens)
    del a, tokens
    elapsed = time.perf_counter() - t0
    check(len(rank) == len(items) * (5 if book else 1))
    checks = 0
    results = []
    t0 = time.perf_counter()
    for i, page in sequence(part, items):
        check(i == len(results))
        dp = i % 199 == 0
        result = place(page, items[i], values, i * (5 if book else 1), check_dp=dp)
        checks += int(dp)
        results.append(result)
    placement = time.perf_counter() - t0
    x = pack(results, book)
    save(path(part), x, mode)
    z = unpack(x, book, len(items))
    for i, ans in enumerate(results):
        for v, w in zip(ans, sample(z, i), strict=True):
            check(np.array_equal(v, w))
    summary = dict(
        part=part,
        questions=len(items),
        sentences=len(x["cuts"]),
        signals=len(values.features),
        choices=len(x["labels"]),
        extra_candidates=int((x["extra"] > 0).sum()),
        extra_words=int(x["extra"].sum()),
        checked_dp=checks,
        **meta,
        sha=sha(path(part)),
        digest=stamp(x),
    )
    return summary, dict(part=part, posterior_s=elapsed, placement_s=placement)


def run(mode):
    check(mode in ("export", "verify"))
    lock(*PINS)
    records, clocks = [], []
    for part in PARTS:
        row, counts = project(part, mode)
        print(mode, row, counts, flush=True)
        records.append(row)
        clocks.append(counts)
    emit("placed", records, mode)
    emit("placement_time_" + mode, clocks, "export")


if __name__ == "__main__":
    run(*sys.argv[1:])

"""Bind existing predictions and raw books, without source labels or the answer key."""

import csv
import io
import sys

import numpy as np

from src.data import CACHE, RESULTS
from src.novel_control_data import CAPS, TEST, VOLUMES, WORK, check, edition, sha, tokenizer
from src.velocity_store import check_seals


def rows(k):
    with (RESULTS / f"{k}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(tag, data, mode):
    check(mode in ("export", "verify", "replay") and data)
    check(all(list(r) == list(data[0]) for r in data))
    path = RESULTS / f"novel_controls_{tag}.csv"
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if mode == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode == "replay":
        saved = rows("novel_controls_" + tag)
        for a, b in zip(saved, csv.DictReader(io.StringIO(buf.getvalue())), strict=True):
            check(list(a) == list(b))
            for key in a:
                if a[key] != b[key]:
                    check(
                        np.isclose(float(a[key]), float(b[key]), atol=5.0e-9, rtol=3.0e-9),
                        key,
                        a[key],
                        b[key],
                    )
    else:
        check(path.read_bytes() == buf.getvalue().encode(), path)


def save(path, data, mode):
    if mode == "export" and not path.exists():
        tmp = path.with_suffix(".pending")
        with tmp.open("xb") as f:
            np.savez_compressed(f, **data)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == set(data))
        for k, v in data.items():
            check(np.array_equal(z[k], v), path, k)


def by_book(k, b):
    v = [x for x in rows(k) if int(x["book"]) == b]
    check(len(v) == 1, k, b)
    return v[0]


def paths(b):
    def at(prefix):
        return VOLUMES / f"{prefix}-{b}.npz"

    return dict(
        raw=VOLUMES / f"source-{b}.json",
        scores=at("scores"),
        bge=at("bge"),
        colbert=at("colbert"),
        path=at("explanations/signals"),
        cross=at("review"),
        roles=CACHE / "roles" / f"scores-{b}.npz",
        scatter=CACHE / "roles" / f"scatter-{b}.npz",
    )


def signal_loader(b):
    files = paths(b)
    data = {}

    def take(name, keys):
        with np.load(files[name], allow_pickle=False) as f:
            return {k: f[k] for k in keys.split()}

    data["full"] = take("scores", "bm dense late tfidf mixed")
    data["path"] = take("path", "ids uses tree")
    data["cross"] = take(
        "cross", "ids bare ettin ettin400 large_local large_all both_local both_all"
    )
    data["roles"] = take("roles", "ids words faces_relative baseline static_relative")
    data["roles"].update(take("scatter", "z price"))
    return data


def pinned(b):
    files = paths(b)
    return {f"{name}_sha": sha(p) for name, p in files.items()}


def load(b):
    stored = by_book("novel_controls_inputs", b)
    check(all(stored[k] == v for k, v in pinned(b).items()), b)
    return signal_loader(b)


def source(b, codec):
    expected = by_book("novel_controls_inputs", b)
    hand = edition(b, codec)
    check(hand.digest == expected["fingerprint"] and sha(paths(b)["raw"]) == expected["raw_sha"])
    return hand


def verify(b, codec, archived):
    doc = edition(b, codec)
    data = signal_loader(b)
    old = by_book("volume_inventory", b)
    n, m = len(doc.queries) // 2, len(doc.words)
    check(n == int(old["questions"]) and m == int(old["paragraphs"]) and old["split"] == "test")
    sizes = doc.words
    files = paths(b)
    code = pinned(b)
    for k, name in [("roles", "role_test_records"), ("scatter", "scatter_test_read")]:
        check(code[k + "_sha"] == by_book(name, b)["sha256"], name, b)
    full = data["full"]
    check(all(v.shape == (n, m) for v in full.values()))
    for label, k in (("bge", "dense"), ("colbert", "late")):
        with np.load(files[label], allow_pickle=False) as t:
            check(np.array_equal(t["scores"], full[k]), b, label)
    for label, x in data.items():
        check(all(np.isfinite(v).all() for v in x.values()))
        if label != "full":
            ids = x["ids"]
            check(all(v.shape == ids.shape for v in x.values()))
            check(ids.shape == (n, 32 if label == "cross" else 512))
            check(
                ids.min() >= 0
                and ids.max() < m
                and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
            )
    q = data["path"]
    check((q["uses"] >= 0).all() and np.max(np.abs(q["uses"].sum(axis=1) - 1)) < 1e-8)
    check((q["tree"] >= 0).all() and (q["tree"] <= 1).all())
    ordered = np.argsort(-full["mixed"], axis=1, kind="stable")
    check(np.array_equal(ordered[:, :32], data["cross"]["ids"]))
    rows_for_b = archived["book"] == b
    check(np.array_equal(archived["index"][rows_for_b], np.arange(n)))
    check(np.array_equal(archived["ids"][rows_for_b], q["ids"]))
    s = data["roles"]
    check(np.array_equal(sizes[s["ids"]], s["words"]))
    check((s["price"] >= 3).all() and (s["price"] <= 384).all())
    in_pool = sum(len(np.intersect1d(u, v)) for u, v in zip(q["ids"], s["ids"], strict=True))
    same = sum(len(np.intersect1d(u, v)) for u, v in zip(q["ids"], ordered[:, :512], strict=True))
    return dict(
        book=b,
        n=n,
        paragraphs=m,
        words=int(doc.words.sum()),
        wordpieces=len(doc.tokens),
        blocks=len(doc.blocks) - 1,
        last=int(np.diff(doc.blocks)[-1]),
        segments=len(doc.parts) - 1,
        split_paragraphs=int((np.diff(doc.ptr) > 1).sum()),
        max_request=max(map(len, doc.queries)),
        candidates=q["ids"].size,
        overlap_hybrid=same,
        overlap_roles=in_pool,
        scatter_pairs=s["z"].size,
        scatter_content=int(s["price"].sum()),
        fingerprint=doc.digest,
        **code,
    )


def run(mode):
    check(mode in ("pilot", "export", "verify"))
    check_seals("NOVEL-CONTROLS-PLAN", "NOVEL-CONTROLS-SOURCES")
    WORK.mkdir(exist_ok=True, parents=True)
    codec = tokenizer()
    report = []
    with np.load(RESULTS / "window_addresses.npz", allow_pickle=False) as z:
        archive = {k: z[k] for k in ("book", "index", "ids", "cap")}
    check(tuple(archive["cap"]) == CAPS["long"])
    for b in TEST:
        r = verify(b, codec, archive)
        print(mode, b, r["words"], r["wordpieces"], r["blocks"], r["fingerprint"][:12], flush=True)
        if mode == "pilot":
            return
        report.append(r)
    check(
        [sum(r[k] for r in report) for k in ("n", "paragraphs", "words", "candidates")]
        == [1953, 92372, 4696379, 999936]
    )
    emit("inputs", report, mode)


if __name__ == "__main__":
    run(sys.argv[1])

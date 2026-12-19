"""Independent DensePhrases encoder. Distinct from the expert excerpt-word encoder."""

import argparse
import time

import numpy as np

from src.data import CACHE, squad

from .candidates import sample


def arrays(split):
    with np.load(CACHE / f"{split}-phrases.npz") as f:
        ptr, off = f["ptr"], f["offsets"]
    with np.load(CACHE / f"{split}-phrase-q.npz") as f:
        q, ix = f["q"], f["rows"]
    docs = np.memmap(CACHE / f"{split}-token.bin", dtype="f2", mode="r").reshape(-1, 768)
    if ptr[-1] != len(docs) or len(off) != len(docs) or q.shape != (len(ix), 2, 768):
        raise ValueError("Incomplete token cache")
    return docs, ptr, off, q, ix


def documents(split, verify=False, batch=16):
    from src.net import Net

    d = squad(split)
    net = Net("phrase")
    t0 = time.perf_counter()
    w = np.array(net.w["filter_linear.weight"]).astype("f")
    b = np.array(net.w["filter_linear.bias"]).astype("f")
    if verify:
        docs, ptr, off, _, _ = arrays(split)
        expected = np.load(CACHE / f"{split}-phrases.npz")["salience"]
    path = CACHE / f"{split}-token.bin"
    target = path.with_suffix(".temporary")
    head = [0]
    offsets = []
    threshold = []
    truncated = 0
    worst = 0.0
    changed = 0

    def title(s):
        s = s.replace("_", " ")
        t = net.t.encode(s, add_special_tokens=False)
        return s[: t.offsets[9][1]] if len(t.ids) > 10 else s

    context = [(title(s), t) for s, t in zip(d.title, d.docs, strict=True)]
    with target.open("wb") if not verify else path.open("rb") as raw:
        for i in range(0, len(context), 256):
            blobs = net.batch(context[i : i + 256], batch, 512, detail=True, raw=True)
            for j, (z, t) in enumerate(blobs, i):
                mask = np.array(t.sequence_ids) == 1
                arr = z[mask]
                limits = np.asarray(t.offsets, dtype=np.int32)[mask]
                head.append(head[-1] + len(arr))
                truncated += int(bool(t.overflowing))
                offsets.append(limits)
                threshold.append(arr @ w.T + b)
                if verify:
                    s = slice(*ptr[j : j + 2])
                    np.testing.assert_array_equal(off[s], limits)
                    error = np.abs(docs[s].astype("f") - arr)
                    worst = max(worst, error.max())
                    changed += int((error.max(axis=1) > 0).sum())
                else:
                    arr.astype("f2").tofile(raw)
            print(
                split, "phrases", i, round(time.perf_counter() - t0, 2), worst, changed, flush=True
            )
    metadata = dict(
        ptr=np.array(head),
        offsets=np.vstack(offsets),
        salience=np.vstack(threshold),
        truncated=truncated,
    )
    if verify:
        np.testing.assert_array_equal(ptr, metadata["ptr"])
        print(split, "salience error", abs(expected - metadata["salience"]).max(), flush=True)
        assert not changed, "Token codes differ"
    else:
        target.replace(path)
        np.savez(CACHE / f"{split}-phrases.npz", **metadata)
    print(split, "document tokens", head[-1], "truncated", truncated, flush=True)


def queries(split, verify=False, batch=64):
    from src.net import Net

    d = squad(split)
    ix = sample(d, 3072 if split == "tune" else 0)
    text = [d.queries[i].removesuffix("?") for i in ix]
    encoded = []
    for arm in ["query_start", "query_end"]:
        t0 = time.perf_counter()
        net = Net(arm)
        x = np.concatenate(
            [net.batch(text[i : i + 1024], batch, 64) for i in range(0, len(text), 1024)]
        )
        encoded.append(x)
        print(split, arm, round(time.perf_counter() - t0, 2), flush=True)
        del net
    q = np.stack(encoded, 1)
    if verify:
        expected, rows = arrays(split)[3:]
        np.testing.assert_array_equal(ix, rows)
        e = np.abs(q - expected)
        print(
            split,
            "queries",
            len(ix),
            "changed",
            int((e.max((1, 2)) > 0).sum()),
            "peak",
            float(e.max()),
            flush=True,
        )
        np.testing.assert_array_equal(q, expected)
    else:
        np.savez(CACHE / f"{split}-phrase-q.npz", q=q, rows=ix)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["tune", "check", "test", "adv"])
    p.add_argument("--verify", action="store_true")
    p.add_argument("--only", choices=["documents", "queries"])
    p.add_argument("--documents", type=int, default=16)
    p.add_argument("--queries", type=int, default=64)
    a = p.parse_args()
    for part in a.splits:
        if a.only != "queries":
            documents(part, a.verify, a.documents)
        if a.only != "documents":
            queries(part, a.verify, a.queries)

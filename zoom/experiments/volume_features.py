"""Exact per-book rankings including every edition paragraph. Bounded-memory feature blocks."""

import sys
import time

import numpy as np

from src.novel_hops import features, lexical, mixture, refine, standard

from .address_data import Estimate
from .common import write
from .hop_data import titles
from .hop_eval import DIRECT, order
from .hop_fit import MODES, candidates, fit, gather
from .volume_data import BASE, full, gold

LEX = 70
BASIC = 94


def scores(j, wait=False):
    a = BASE / f"scores-{j}.npz"
    if a.exists():
        with np.load(a) as f:
            return dict(f)
    if wait:
        while not (BASE / f"colbert-{j}.npz").exists():
            time.sleep(20)
    x = full(j)
    t0 = time.perf_counter()
    d = lexical(x["docs"], x["questions"], Estimate())
    d["elapsed"] = time.perf_counter() - t0
    with np.load(BASE / f"bge-{j}.npz") as f:
        d.update(dense=f["scores"], raw=f["raw"] @ f["d"].T)
    with np.load(BASE / f"colbert-{j}.npz") as f:
        d.update(late=f["scores"])
    d["mixed"] = mixture(d)
    d["sparse_dense"] = standard(d["tfidf"]) + standard(d["dense"])
    d["bm_dense"] = standard(d["bm"]) + standard(d["dense"])
    d["full"] = np.argsort(-d["mixed"], axis=1, kind="stable")[:, :32]
    assert all(np.isfinite(a).all() for a in d.values())
    tmp = a.with_suffix(".temporary.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(a)
    return d


def representations(book, s, tokens):
    idx = candidates(s, "mixed")
    text = candidates(s, "lex")
    x = features(book, s, tokens, "local")
    out = {"lex": gather(x[:, :, :LEX], text), "local": gather(x, idx)}
    z = np.stack(
        [standard(s[key]) for key in ("late", "dense", "bm", "chapter", "mixed", "tfidf")], axis=-1
    )
    for mode, y in zip(
        ("once", "flow", "scrambled"),
        [*refine(tokens, z, (1, 16)), *refine(tokens[:, ::-1], z, (16,))],
        strict=True,
    ):
        keep = []
        for i in range(y.shape[-1]):
            v = y[:, :, i]
            keep.extend([v, v - z[:, :, i], standard(v)])
        out[mode] = gather(np.stack(keep, axis=-1), idx)
    return out


def assemble(j, s):
    dest = BASE / f"design-{j}.npz"
    if not dest.exists():
        t0 = time.perf_counter()
        book = full(j)
        with np.load(BASE / f"colbert-{j}.npz") as f:
            tokens = f["tokens"]
        result = []
        n, m = s["mixed"].shape
        block = max(1, 28000 // m)
        for start in range(0, n, block):
            sl = slice(start, start + block)
            part = {k: v[sl] for k, v in s.items() if k != "elapsed"}
            src = dict(docs=book["docs"], questions=book["questions"][sl])
            result.append(representations(src, part, tokens[sl]))
        packed = {k: np.concatenate([x[k] for x in result]) for k in result[0]}
        tmp = dest.with_suffix(".temporary.npz")
        np.savez_compressed(
            tmp,
            **packed,
            elapsed=time.perf_counter() - t0,
            idx=s["full"],
            text=candidates(s, "lex"),
        )
        tmp.replace(dest)
    with np.load(dest) as f:
        return float(f["elapsed"])


def load(j, mode):
    with np.load(BASE / f"design-{j}.npz") as a:
        if mode == "lex":
            return a["text"], a["lex"]
        x = a["local"]
        if mode == "basic":
            x = x[:, :, :BASIC]
        elif mode != "local":
            x = np.concatenate([x, a[mode]], axis=-1)
        return a["idx"], x


def prepare(wait):
    stats = []
    for j in titles("all"):
        s = scores(j, wait)
        t = assemble(j, s)
        row = dict(
            book=j,
            n=len(s["full"]),
            passages=s["bm"].shape[1],
            lexical=float(s["elapsed"]),
            design=t,
            stored=sum((BASE / f"{prefix}-{j}.npz").stat().st_size for prefix in ("scores", "design")),
        )
        stats.append(row)
        print(j, row["passages"], round(row["lexical"], 1), round(t, 1), flush=True)
        write("volume_features", stats)
        del s


def target(j, idx):
    if j not in titles("train"):
        raise ValueError("Only training titles may provide fitting labels")
    y = gold(j)
    rows = []
    for i, marked in enumerate(y["target"]):
        valid = [y["aligned"][k] for k in marked]
        rows.append(
            np.isin(idx[i], sum(valid, [])).astype("i1")
            if all(valid)
            else np.full(idx.shape[1], -1)
        )
    return np.array(rows)


def train(mode):
    xx, yy = [], []
    t0 = time.perf_counter()
    for j in titles("train"):
        idx, x = load(j, mode)
        y = target(j, idx)
        xx.append(x[y >= 0])
        yy.append(y[y >= 0])
    x, y = np.concatenate(xx), np.concatenate(yy)
    model = fit(x, y)
    model.save_model(str(BASE / f"{mode}.cbm"))
    fit_cost = time.perf_counter() - t0
    for j in titles("val") + titles("test"):
        idx, z = load(j, mode)
        raw = model.predict(
            z.reshape(-1, z.shape[-1]), prediction_type="RawFormulaVal", thread_count=2
        )
        np.savez(BASE / f"pred-{mode}-{j}.npz", ids=idx, score=raw.reshape(idx.shape))
    res = dict(
        method=mode,
        n=len(y),
        positive=int(y.sum()),
        features=x.shape[1],
        fit=fit_cost,
        elapsed=time.perf_counter() - t0,
    )
    print(res, flush=True)
    return res


def ranks(j, modes=MODES):
    x = scores(j)
    d = {k: order(x[k]) for k in DIRECT}
    for mode in modes:
        with np.load(BASE / f"pred-{mode}-{j}.npz") as f:
            d[mode] = order(f["score"], f["ids"])
    return d


if __name__ == "__main__":
    if "build" in sys.argv:
        prepare("--wait" in sys.argv)
    if "train" in sys.argv:
        write("volume_training", [train(mode) for mode in MODES])

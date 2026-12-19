"""Exploratory value fitting. Query splits are other books, evaluation is all token positions."""

import time

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention

from src.attention_flow import lookup, probability, read_head
from src.encoder import Encoder

from .common import BOOKS, OUT, labels, token, write


def projections(b, which="q"):
    return np.array(token(b, which)[:, :32], dtype="f", order="C")


def sample(book, num, seed):
    x = projections(book)
    return x[np.random.default_rng(seed).choice(len(x), num, replace=False)]


def context(q, k, v, logcounts=None):
    """Batched SDPA in PyTorch, with equal inputs and dtype for both sizes."""
    with torch.inference_mode():
        return scaled_dot_product_attention(
            q[None, None], k[None, None], v[None, None], attn_mask=logcounts
        )[0, 0]


def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x, dtype="f"))


def teacher(x, k, v):
    return torch.cat([context(q, k, v) for q in tensor(x).split(256)]).numpy()


def design(x, model):
    return probability(x @ model["keys"].T / np.sqrt(32) + np.log(model["counts"]), mode="softmax")


def fit(x, y, xval, yval, model):
    a = design(x, model)
    b = design(xval, model)
    mean = model["values"].astype(float)
    gram = a.T @ a
    penalty = np.trace(gram) / len(gram)
    rhs = a.T @ (y - a @ mean)
    candidates = []
    for factor in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        w = mean + np.linalg.solve(gram + np.eye(len(gram)) * penalty * factor, rhs)
        loss = np.linalg.norm(b @ w - yval) / np.linalg.norm(yval)
        candidates.append((loss, factor, w))
    loss, factor, w = min(candidates, key=lambda x: x[0])
    return dict(model, values=w.astype("f")), float(loss), float(factor)


def err(est, ref):
    return float(np.linalg.norm(est - ref) / np.linalg.norm(ref))


def evaluate(q, model, method):
    return np.concatenate(
        [read_head(q[i : i + 512], **model, r=33, mode=method) for i in range(0, len(q), 512)]
    )


def median(f, n):
    val = f()
    samples = []
    for _ in range(n):
        start = time.perf_counter_ns()
        val = f()
        samples.append((time.perf_counter_ns() - start) * 1e-6)
    return val, float(np.median(samples))


def main():
    torch.set_num_threads(4)
    enc = Encoder()
    a = sample("wild", 8192, 316)
    b = sample("glass", 2048, 855)
    records = []
    times = []
    lookup(33, True)
    for book in BOOKS:
        q = projections(book)
        k = tensor(projections(book, "k"))
        v = tensor(projections(book, "v"))
        # Compute labels from the memory being written, on out-of-book probe queries.
        start = time.perf_counter()
        y = teacher(a, k, v)
        yval = teacher(b, k, v)
        teach_s = time.perf_counter() - start
        ref = teacher(q, k, v)
        _, qdata = enc.features([e["question"] for e in labels(book)], details=True)
        other = np.array(qdata["q"][:, :32], "f", order="C")
        oref = teacher(other, k, v)
        check = read_head(q[:16], k.numpy(), v.numpy(), np.ones(len(k)), mode="softmax")
        assert abs(check - ref[:16]).max() < 2e-5
        print(book, len(q), len(other), teach_s, flush=True)
        qa = np.column_stack([a, np.ones(len(a))])
        affine = np.linalg.lstsq(qa, y, rcond=None)[0].astype("f")
        for n in (8, 64, 512):
            with np.load(OUT / f"{book}-head-{n}.npz") as raw:
                original = dict(raw)
            start = time.perf_counter()
            m, loss, factor = fit(a, y, b, yval, original)
            fit_s = time.perf_counter() - start
            path = OUT / f"{book}-fit-{n}.npz"
            np.savez(path, **m)
            assert path.stat().st_size == (OUT / f"{book}-head-{n}.npz").stat().st_size
            with np.load(path) as saved:
                m = dict(saved)
            for name, test, gold in [("novel", q, ref), ("questions", other, oref)]:
                raw_values = evaluate(test, original, "softmax")
                vals = evaluate(test, m, "softmax")
                field = evaluate(test, m, "ddim")
                row = dict(
                    book=book,
                    group=name,
                    queries=len(test),
                    cells=n,
                    bytes=path.stat().st_size,
                    ratio=128 * len(k) / path.stat().st_size,
                    teacher_seconds=teach_s,
                    fit_seconds=fit_s,
                    reg=factor,
                    validation=loss,
                    affine_rel=err(test @ affine[:-1] + affine[-1], gold),
                    original_rel=err(raw_values, gold),
                    fitted_rel=err(vals, gold),
                    field_rel=err(field, gold),
                    solver_rel=err(field, vals),
                )
                print(name, n, row["original_rel"], row["fitted_rel"], row["field_rel"], flush=True)
                records.append(row)
            mk = tensor(m["keys"])
            mv = tensor(m["values"])
            counts = tensor(m["counts"]).log().reshape(1, -1)
            for size in (1, 256):
                t = tensor(q[:size])
                g = ref[:size]
                full, ms = median(lambda t=t, k=k, v=v: context(t, k, v), 31 if size == 1 else 11)
                small, ms_small = median(
                    lambda t=t, mk=mk, mv=mv, counts=counts: context(t, mk, mv, counts), 31
                )
                field, ms_field = median(
                    lambda t=t, m=m: read_head(t.numpy(), **m, r=33, mode="ddim"), 31
                )
                direct = read_head(t.numpy(), **m, mode="softmax")
                assert abs(small.numpy() - direct).max() < 2e-5
                assert err(full.numpy(), g) < 2e-5
                times.append(
                    dict(
                        book=book,
                        cells=n,
                        queries=size,
                        full_ms=ms,
                        small_ms=ms_small,
                        field_ms=ms_field,
                        small_speed=ms / ms_small,
                        field_speed=ms / ms_field,
                    )
                )
            write("calibrated", records)
            write("sdpa", times)


if __name__ == "__main__":
    main()

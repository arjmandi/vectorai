"""Audit the promising fit across every head, including queries outside the fitted distribution."""

import time

import numpy as np
import torch

from src.attention_flow import lookup, read_head
from src.encoder import Encoder

from .common import BOOKS, OUT, labels, token, write
from .compress_head import compress, partitions
from .distill import context, err, evaluate, fit, median, teacher, tensor


def get(b, f, h):
    return np.array(token(b, f)[:, 32 * h : 32 * (h + 1)], dtype="f", order="C")


def probes(b, h, n, seed):
    x = get(b, "q", h)
    return x[np.random.default_rng(seed).choice(len(x), n, replace=False)]


def main():
    torch.set_num_threads(4)
    enc = Encoder()
    lookup(33, True)
    rec = []
    rates = []
    ranges = []
    times = []
    for book in BOOKS:
        _, detail = enc.features([e["question"] for e in labels(book)], details=True)
        models = []
        for head in range(12):
            q = get(book, "q", head)
            k = get(book, "k", head)
            v = get(book, "v", head)
            kt = tensor(k)
            vt = tensor(v)
            a = probes("wild", head, 8192, 316)
            b = probes("glass", head, 2048, 855)
            other = np.array(detail["q"][:, 32 * head : 32 * (head + 1)], dtype="f", order="C")
            started = time.perf_counter()
            cells = next(c for c in partitions(k) if len(c) == 512)
            origin = compress(k, v, cells)
            partition_s = time.perf_counter() - started
            start = time.perf_counter()
            y = teacher(a, kt, vt)
            val = teacher(b, kt, vt)
            labels_s = time.perf_counter() - start
            start = time.perf_counter()
            model, loss, factor = fit(a, y, b, val, origin)
            fit_s = time.perf_counter() - start
            models.append(model)
            for name, test in [("novel", q), ("questions", other), ("double_norm", 2 * other)]:
                ref = teacher(test, kt, vt)
                avg = evaluate(test, origin, "softmax")
                fitted = evaluate(test, model, "softmax")
                field = evaluate(test, model, "ddim")
                base = float(np.sum(ref.astype("d") ** 2))
                spread = float(np.sum((ref - ref.mean(0)) ** 2, dtype="d"))
                rec.append(
                    dict(
                        book=book,
                        head=head,
                        query=name,
                        N=len(ref),
                        pairs=len(k) * len(ref),
                        cells=512,
                        energy=base,
                        variation=spread,
                        lambda_ratio=factor,
                        validation=loss,
                        partition_s=partition_s,
                        labels_s=labels_s,
                        fit_s=fit_s,
                        mean_rel=err(avg, ref),
                        fitted_rel=err(fitted, ref),
                        field_rel=err(field, ref),
                        solver_rel=err(field, fitted),
                    )
                )
                if name == "novel":
                    print(
                        book,
                        head,
                        len(test),
                        round(err(avg, ref), 5),
                        round(err(fitted, ref), 5),
                        round(err(field, ref), 5),
                        flush=True,
                    )
                if name == "questions":
                    for r in (2, 3, 5, 9, 17, 33, 65, 129, 513):
                        for mode in ("ddim", "grid"):
                            est = read_head(test, **model, r=r, mode=mode)
                            ranges.append(
                                dict(
                                    book=book,
                                    head=head,
                                    nodes=r,
                                    model=mode,
                                    N=len(test),
                                    energy=base,
                                    relative=err(est, ref),
                                    solver=err(est, fitted),
                                )
                            )
            mk = tensor(model["keys"])
            mv = tensor(model["values"])
            counts = tensor(model["counts"]).log().reshape(1, -1)
            t = tensor(q[:256])
            full, mf = median(lambda t=t, kt=kt, vt=vt: context(t, kt, vt), 7)
            small, ms = median(lambda t=t, mk=mk, mv=mv, c=counts: context(t, mk, mv, c), 13)
            field, md = median(
                lambda t=t, m=model: read_head(t.numpy(), **m, r=33, mode="ddim"), 13
            )
            assert (
                abs(small.numpy() - read_head(t.numpy(), **model, mode="softmax")).max() < 0.00015
            )
            times.append(
                dict(book=book, head=head, batch=len(t), full_ms=mf, small_ms=ms, field_ms=md)
            )
            write("all_heads", rec)
            write("all_grids", ranges)
            write("all_latency", times)
        merged = {key: np.stack([m[key] for m in models]) for key in models[0]}
        path = OUT / f"{book}-responses.npz"
        np.savez(path, **merged)
        for group in ("novel", "questions", "double_norm"):
            batch = [r for r in rec if r["book"] == book and r["query"] == group]

            def agg(name, batch=batch):
                return np.sqrt(
                    sum(r["energy"] * r[name] ** 2 for r in batch) / sum(r["energy"] for r in batch)
                )

            norm = sum(r["energy"] for r in batch)
            variation = sum(r["variation"] for r in batch)
            rates.append(
                dict(
                    book=book,
                    group=group,
                    N=batch[0]["N"],
                    pairs=sum(r["pairs"] for r in batch),
                    original_bytes=len(k) * 32 * 2 * 2 * 12,
                    bytes=path.stat().st_size,
                    ratio=len(k) * 32 * 2 * 2 * 12 / path.stat().st_size,
                    centroid=agg("mean_rel"),
                    fitted=agg("fitted_rel"),
                    field=agg("field_rel"),
                    fitted_variation=agg("fitted_rel") * np.sqrt(norm / variation),
                    field_variation=agg("field_rel") * np.sqrt(norm / variation),
                    worst_fitted=max(r["fitted_rel"] for r in batch),
                    worst_field=max(r["field_rel"] for r in batch),
                )
            )
        write("all_results", rates)


if __name__ == "__main__":
    main()

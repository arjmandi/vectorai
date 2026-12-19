"""Exploratory study of an actual compressed attention head, separate from semantic ranking."""

import numpy as np
import torch

from src.attention_flow import CAP, integrate, mass, probability, read_head, velocity
from src.field import WEIGHTS
from src.memory import get_level

from .common import BOOKS, OUT, TMP, metrics, supports, token, write


def partitions(k):
    """Balanced recursive principal splits, determined by keys only."""
    cells = [np.arange(len(k))]
    for depth in range(13):
        if depth % 3 == 0:
            yield cells
        if depth == 12:
            break
        result = []
        for ids in cells:
            x = k[ids]
            x = x - x.mean(0)
            _, vec = np.linalg.eigh(x.T @ x)
            n = len(x) // 2
            # Make the sign convention independent of the numerical library.
            u = vec[:, -1]
            u = u * np.sign(u[np.argmax(abs(u))])
            order = ids[np.argsort(x @ u, kind="stable")]
            result.extend([order[:n], order[n:]])
        cells = result


def compress(k, v, cells):
    count = np.asarray([len(i) for i in cells], np.uint32)
    key = np.stack([k[i].mean(0) for i in cells])
    value = np.stack([v[i].mean(0) for i in cells])
    return dict(keys=key, values=value, counts=count)


def error(est, ref):
    diff = est - ref
    return dict(
        relative=float(np.linalg.norm(diff) / np.linalg.norm(ref)),
        rmse=float(np.sqrt((diff**2).mean())),
        max_coord=float(abs(diff).max()),
    )


def main():
    torch.set_num_threads(4)
    memory = []
    retrieval = []
    accuracy = []
    d = np.linspace(0, 32, 8193, dtype="f")
    for r in [2, 3, 5, 9, 17, 33, 65, 129, 257, 513]:
        direct = velocity(d, r, False)
        for key, neural in [("grid", False), ("ddim", True)]:
            v = velocity(d, r, neural)
            z = integrate(v)
            e = abs(mass(z) - np.exp(-d.astype("d")))
            accuracy.append(
                dict(
                    method=key,
                    nodes=r,
                    mean_zerror=abs(z - np.tanh(d / 8)).mean(),
                    max_zerror=abs(z - np.tanh(d / 8)).max(),
                    mean_mass_error=e.mean(),
                    max_mass_error=e.max(),
                    max_field_error=abs(direct - v).max(),
                    order_violations=int(sum(np.diff(mass(z)) > 0)),
                )
            )
    write("gate", accuracy)
    for book in BOOKS:
        q, k, v = [np.asarray(token(book, f)[:, :32], "f") for f in ("q", "k", "v")]
        qs = q[np.random.default_rng(550).choice(len(q), 256, replace=False)].copy()
        ref = read_head(qs, k, v, np.ones(len(k)), mode="softmax")
        scratch = ref - v.mean(0)
        ref_norm = np.linalg.norm(scratch)
        print(book, len(k), ref_norm, flush=True)
        for cells in partitions(k):
            m = compress(k, v, cells)
            path = OUT / f"{book}-head-{len(cells)}.npz"
            np.savez(path, **m)
            # Read back only the centroids, counts and values required by the equation.
            with np.load(path) as a:
                model = dict(a)
            direct = read_head(qs, **model, mode="softmax")
            logits = qs @ model["keys"].T / np.sqrt(32) + np.log(model["counts"])
            delta = logits.max(-1, keepdims=True) - logits
            for key, r in [("softmax", 0), ("grid", 33), ("ddim", 5), ("ddim", 33), ("ddim", 129)]:
                val = read_head(qs, **model, r=r, mode=key)
                memory.append(
                    dict(
                        book=book,
                        clusters=len(cells),
                        bytes=path.stat().st_size,
                        teacher_fp16=k.size * 4,
                        model=key,
                        nodes=r,
                        queries=len(qs),
                        exceed=int((delta > CAP).sum()),
                        maxgap=delta.max(),
                        relative_to_mean=float(np.linalg.norm(val - ref) / ref_norm),
                        solver_relative=float(
                            np.linalg.norm(val - direct) / np.linalg.norm(direct)
                        ),
                        **error(val, ref),
                    )
                )
            print(
                book, len(cells), memory[-2]["relative"], memory[-2]["solver_relative"], flush=True
            )
        h = get_level(book)
        s, b = h.params(np.load(TMP / f"{book}-questions.npz")["hidden"])
        for key, logits in [("direct", 10 * s), ("blended", 4 * (b @ WEIGHTS))]:
            ref = probability(logits, mode="softmax")
            order = np.argsort(-ref, axis=-1, kind="stable")
            for mode in ("grid", "ddim"):
                for r in [2, 3, 5, 9, 17, 33, 65, 129, 257, 513]:
                    out = probability(logits, r, mode)
                    rank = np.argsort(-out, axis=-1, kind="stable")
                    same = (np.sort(rank[:, :3]) == np.sort(order[:, :3])).all(1)
                    retrieval.append(
                        dict(
                            book=book,
                            logits=key,
                            mode=mode,
                            nodes=r,
                            same3=int(same.sum()),
                            mean_tv=float(abs(out - ref).sum(1).mean() / 2),
                            max_tv=float(abs(out - ref).sum(1).max() / 2),
                            **metrics(rank, supports(book)),
                        )
                    )
    write("compression", memory)
    write("flow_retrieval", retrieval)


if __name__ == "__main__":
    main()

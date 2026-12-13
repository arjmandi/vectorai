"""Does a faithful head response help retrieval? Hold positions and pooling fixed across routes."""

import numpy as np
import torch

from src.encoder import Encoder
from src.memory import coefficients, pack, rotation, unit
from src.response import Response

from .all_heads import get
from .common import BOOKS, OUT, labels, metrics, supports, token, write
from .distill import teacher, tensor


def pool(rows, start):
    return (
        np.add.reduceat(rows.astype("d"), start, axis=0) / np.diff(np.r_[start, len(rows)])[:, None]
    )


def main():
    torch.set_num_threads(4)
    enc = Encoder()
    records = []
    for b in BOOKS:
        memory = Response(b)
        texts = [q["question"] for q in labels(b)]
        _, features = enc.features(texts, True)
        cuts = np.r_[
            0, np.cumsum([len(enc.tok.encode(t, add_special_tokens=False)) for t in texts])[:-1]
        ]
        assert cuts[-1] + len(enc.tok.encode(texts[-1], add_special_tokens=False)) == len(
            features["q"]
        )
        with np.load(OUT / f"{b}-exact.npz") as data:
            begin = data["offsets"][:-1].astype(int)
        # Book projection queries are a one-time cost used only for writing the retrieval index.
        xbook = np.asarray(token(b, "q"), dtype="f")
        xquestion = features["q"].astype("f")
        q = np.concatenate((xbook, xquestion))
        heads = []
        for i in range(12):
            k = tensor(get(b, "k", i))
            v = tensor(get(b, "v", i))
            heads.append(teacher(q[:, i * 32 : (i + 1) * 32], k, v))
        y = np.concatenate(heads, axis=1)
        yt = memory(q, method="softmax")
        yf = memory(q, method="ddim")
        print(b, len(y), flush=True)
        methods = {}
        for name, all_rows in [("query", q), ("global", y), ("fitted", yt), ("flow", yf)]:
            methods[name] = (
                pool(all_rows[: len(xbook)], begin),
                pool(all_rows[len(xbook) :], cuts),
            )
        for name in ["hidden", "context"]:
            methods[name] = (pool(token(b, name), begin), pool(features[name], cuts))
        methods["flow_on_full"] = (methods["global"][0], methods["flow"][1])
        ref = unit(methods["global"][1]) @ unit(methods["global"][0]).T
        gold = supports(b)
        ref_order = np.argsort(-ref, axis=1, kind="stable")
        direct = unit(methods["hidden"][1]) @ unit(methods["hidden"][0]).T

        def keep(key, score, b=b, ref_order=ref_order, gold=gold):
            order = np.argsort(-score, axis=1, kind="stable")
            agree = (np.sort(order[:, :3]) == np.sort(ref_order[:, :3])).all(1)
            records.append(
                dict(book=b, method=key, agree_global=int(agree.sum()), **metrics(order, gold))
            )

        for key, (a, c) in methods.items():
            s = unit(c) @ unit(a).T
            keep(key, s)
            center = a.mean(0)
            keep(key + "_centered", unit(c - center) @ unit(a - center).T)
            if key == "flow":
                keep("half_hidden_half_flow", (s + direct) / 2)
                code = pack((unit(a) @ rotation()).astype("f"))
                np.save(OUT / f"{b}-flow-address.npy", code)
                keep("flow_projected", unit(c) @ rotation() @ unit(coefficients(code)).T)
        write("downstream", records)


if __name__ == "__main__":
    main()

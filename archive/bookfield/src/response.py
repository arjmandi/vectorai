"""Query an entire fitted vector response without reading the full book, attention or original KV."""

import argparse
import json

import numpy as np
import torch

from .attention_flow import read_head
from .field import ROOT


class Response:
    """Each input row is one ordered 12 x 32 final-layer query. Output has matching dimensions."""

    def __init__(self, book):
        if book not in ("alice", "oz"):
            raise ValueError("choose alice or oz")
        self.book = book
        with np.load(ROOT / f"output/{book}-responses.npz") as data:
            arrays = dict(data)
        self.heads = [{name: arr[i] for name, arr in arrays.items()} for i in range(12)]

    def __call__(self, features, nodes=33, method="ddim"):
        x = np.asarray(features, dtype="f")
        if x.ndim != 2 or x.shape[1] != 384 or len(x) == 0:
            raise ValueError("Supply one or more rows of 384 query coordinates")
        if not np.isfinite(x).all():
            raise ValueError("input must be finite")
        if not 2 <= nodes <= 65537:
            raise ValueError("choose 2 through 65537 state samples")
        out = []
        for i in range(0, len(x), 256):
            section = x[i : i + 256]
            out.append(
                np.concatenate(
                    [
                        read_head(section[:, j * 32 : (j + 1) * 32], **h, r=nodes, mode=method)
                        for j, h in enumerate(self.heads)
                    ],
                    axis=1,
                )
            )
        return np.concatenate(out)

    def search(self, response, channel="latent", count=3):
        """Experimental retrieval on the averaged response. The extra coded address index is required."""
        from .memory import coefficients, rotation, unit
        from .reader import Reader

        code = np.load(ROOT / f"output/{self.book}-flow-address.npy")
        if not 1 <= count <= len(code):
            raise ValueError("Invalid passage count")
        scores = (
            unit(np.asarray(response, dtype=float).mean(0))
            @ rotation()
            @ unit(coefficients(code)).T
        )
        ids = np.argsort(-scores, kind="stable")[:count]
        reader = Reader(self.book, channel)
        decoded = reader.decode(ids)
        for i, row in zip(ids, decoded, strict=True):
            row["score"] = float(scores[i])
        return decoded

    def text(self, question, nodes=33, method="ddim"):
        from .encoder import Encoder

        enc = Encoder()
        if not question.strip():
            raise ValueError("a request is needed")
        _, rows = enc.features([question], True)
        y = self(rows["q"], nodes, method)
        return enc.tok.convert_ids_to_tokens(rows["ids"].tolist()), y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book", choices=["alice", "oz"])
    parser.add_argument("question")
    parser.add_argument("--nodes", type=int, default=33)
    parser.add_argument("--method", choices=["softmax", "ddim", "grid"], default="ddim")
    parser.add_argument(
        "--passages",
        type=int,
        default=0,
        help="Return this many candidate passages via the coded response index",
    )
    parser.add_argument("--channel", choices=["latent", "lexical", "exact"], default="latent")
    parser.add_argument("--save", help="New .npy file for the token-by-384 matrix")
    args = parser.parse_args()
    torch.set_num_threads(4)
    memory = Response(args.book)
    words, y = memory.text(args.question, args.nodes, args.method)
    if args.save:
        with open(args.save, "xb") as f:
            np.save(f, y)
    print(
        json.dumps(
            dict(
                passages=memory.search(y, args.channel, args.passages) if args.passages else [],
                words=words,
                shape=y.shape,
                first_eight=list(y[0, :8]),
                rms=float(np.mean(y * y) ** 0.5),
                note="Approximate responses of the virtual global final-layer heads. No prose decoder is applied.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

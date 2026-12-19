"""Hold a single decoder fixed while changing its numerical field resolution."""

import numpy as np
import torch

from src.reader import latent_at, predict
from src.tokenflow import cases, table

from .common import BOOKS, OUT, TMP, token, write


def main():
    torch.set_num_threads(3)
    w = np.load(OUT / "probe.npy")
    vocab = np.load(OUT / "dictionary.npy")
    rows = []
    detail = []
    for b in BOOKS:
        truth = token(b, "ids")
        ix = np.sort(np.random.default_rng(433).choice(len(truth), 2048, replace=False))
        ref = np.load(TMP / f"{b}-estimated.npy")
        for r in [2, 3, 5, 9, 17, 33, 65, 257, 4097, 65537, 0]:
            x = latent_at(b, ix, max(r, 2), method="learned" if r else "exact")
            pred = predict(x @ w[:-1] + w[-1], vocab)
            if r == 33:
                assert np.array_equal(pred, ref[ix])
            rows.append(
                dict(
                    book=b,
                    nodes=r,
                    positions=len(ix),
                    matches=int((pred == truth[ix]).sum()),
                    same33=int((pred == ref[ix]).sum()),
                )
            )
        lines = (OUT / "tokenizer.json").read_text()
        from tokenizers import Tokenizer

        tok = Tokenizer.from_str(lines)
        ids = np.asarray(truth)
        groups = {
            "all": np.ones_like(ids, bool),
            "punctuation": np.isin(
                ids, [tok.token_to_id(t) for t in [",", ".", "!", "?", "“", "”", "’", "‘"]]
            ),
            "negative": np.isin(
                ids,
                [
                    tok.token_to_id(t)
                    for t in ["no", "never", "not", "nothing", "nobody", "neither", "none"]
                ],
            ),
            "number": np.isin(
                ids,
                [
                    tok.token_to_id(t)
                    for t in [
                        "one",
                        "two",
                        "three",
                        "four",
                        "five",
                        "six",
                        "seven",
                        "eight",
                        "nine",
                        "ten",
                    ]
                ],
            ),
            "names": np.isin(
                ids,
                [
                    tok.token_to_id(t)
                    for t in [
                        "alice",
                        "dorothy",
                        "toto",
                        "queen",
                        "oz",
                        "lion",
                        "rabbit",
                        "cat",
                        "witch",
                    ]
                ],
            ),
        }
        for name, mask in groups.items():
            detail.append(
                dict(
                    book=b,
                    group=name,
                    positions=int(mask.sum()),
                    matched=int((ids[mask] == ref[mask]).sum()),
                )
            )
    write("word_grids", rows)
    write("word_errors", detail)
    for n in (1, 3):
        e = abs(table(n, 33) - table(n, 33, "exact"))
        print(
            n,
            len(e),
            e.mean(),
            e.max(),
            (np.sign(table(n, 33)) == np.sign(cases(n)[:, 0])).sum(),
            abs(table(n, 33)).min(),
        )


if __name__ == "__main__":
    main()

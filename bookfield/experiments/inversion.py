"""Standalone positional probes. Fit on two other novels. Freeze before testing."""

import numpy as np
import torch

from src.encoder import TRAIN
from src.memory import unit
from src.tokenflow import lexical_read, pack, token_read, unpack
from src.values import fingerprints, valuepath

from .common import BOOKS, OUT, TMP, token, write


def fit(x, y):
    # Shared linear probe trained on different books, with an intercept.
    x = np.column_stack((x, np.ones(len(x), dtype="f")))
    gram = x.T @ x
    gram.flat[:: len(gram) + 1] += 1e-4 * np.trace(gram) / len(gram) + 0.001
    return np.linalg.solve(gram, x.T @ y).astype("f")


def apply(x, w):
    return x @ w[:-1] + w[-1]


def predict(values, vocab):
    # Compare against every vocabulary item, never a list of words in the book.
    y = torch.from_numpy(vocab.T.copy())
    x = torch.from_numpy(values)
    return torch.cat([(a @ y).argmax(1) for a in x.split(256)]).numpy()


def quantize(x, mu, sd, n):
    if n == 1:
        return (x > mu).astype("u1")
    return np.rint(np.clip((x - mu) / sd / 2.5, -1, 1) * 3.5 + 3.5).astype("u1")


def measure(y, pred, train, book, source, n, mode, columns):
    unseen = ~np.isin(y, train)
    return dict(
        book=book,
        source=source,
        bits=n,
        method=mode,
        N=len(y),
        features=columns,
        correct=int((pred == y).sum()),
        accuracy=float((pred == y).mean()),
        unseen=int(unseen.sum()),
        unseen_correct=int(((pred == y) & unseen).sum()),
        exact=int(np.array_equal(y, pred)),
    )


def main():
    torch.set_num_threads(5)
    raw_vocab = np.load(TMP / "vocab.npy")
    vocab = unit(raw_vocab)
    train = np.concatenate([token(b, "ids") for b in TRAIN])
    target = vocab[train]
    probes = []
    lex = []
    modes = []
    dictionary = fingerprints(raw_vocab)
    np.save(OUT / "lexicon.npy", dictionary)
    for book in BOOKS:
        truth = np.asarray(token(book, "ids"))
        for bits in (8, 12, 16, 20, 24, 28, 32, 40, 48, 64):
            ids, _ = lexical_read(book, bits)
            lex.append(
                dict(
                    book=book,
                    hash_bits=bits,
                    positions=len(ids),
                    matched=int((ids == truth).sum()),
                    accuracy=float((ids == truth).mean()),
                    dictionary_unique=len(np.unique(dictionary & np.uint64((1 << bits) - 1))),
                )
            )
    write("lexical", lex)
    for source in ("hidden", "input", "q", "k", "v", "context", "attn"):
        base = [np.asarray(token(b, source), "f") for b in TRAIN]
        x = np.concatenate(base)
        mu = x.mean(0)
        sd = np.maximum(x.std(0), 0.00001)
        test = {b: np.asarray(token(b, source), "f") for b in BOOKS}
        # Fixed independent positions used for representation ablations.
        samples = {
            b: np.sort(np.random.default_rng(433).choice(len(test[b]), 2048, replace=False))
            for b in BOOKS
        }
        w = fit((x - mu) / sd, target)
        for book in BOOKS:
            ix = samples[book]
            y = token(book, "ids")[ix]
            pred = predict(apply((test[book][ix] - mu) / sd, w), vocab)
            probes.append(measure(y, pred, train, book, source, 16, "linear", len(mu)))
        print(source, "dense", [d["accuracy"] for d in probes[-2:]], flush=True)
        for n in (1, 3) if source == "hidden" else (3,):
            train_codes = [quantize(a, mu, sd, n) for a in base]
            test_codes = {b: quantize(a, mu, sd, n) for b, a in test.items()}
            for method in ("learned", "identity"):
                z = np.concatenate([token_read(a, n, method=method) for a in train_codes])
                w = fit(z, target)
                is_full = source == "hidden" and n == 3
                if is_full and method == "learned":
                    np.save(OUT / "probe.npy", w)
                    np.save(OUT / "dictionary.npy", vocab.astype("f"))
                for book in BOOKS:
                    c = test_codes[book]
                    compressed = pack(c, n)
                    inp = unpack(compressed, n, c.shape[1])
                    assert np.array_equal(inp, c)
                    obs = token_read(inp, n, method=method)
                    ix = samples[book]
                    if is_full:
                        pred = predict(apply(obs, w), vocab)
                        y = token(book, "ids")
                        modes.append(measure(y, pred, train, book, source, n, method, len(mu)))
                        if method == "learned":
                            with np.load(valuepath(book, "exact")) as vf:
                                np.savez(
                                    OUT / f"{book}-latent.npz",
                                    packed=compressed,
                                    offsets=vf["offsets"],
                                )
                            np.save(TMP / f"{book}-estimated.npy", pred.astype("<u2"))
                        pred = pred[ix]
                    else:
                        pred = predict(apply(obs[ix], w), vocab)
                    y = token(book, "ids")[ix]
                    probes.append(measure(y, pred, train, book, source, n, method, len(mu)))
                print(source, n, method, [d["accuracy"] for d in probes[-2:]], flush=True)
            write("inversion", probes)
            write("full_inversion", modes) if modes else None
    print(modes, flush=True)


if __name__ == "__main__":
    main()

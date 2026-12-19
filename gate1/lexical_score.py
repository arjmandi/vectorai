"""Evaluate natural-text trajectories at every wordpiece. All test identities stay here."""

import argparse
import json

import modulated
import numpy as np
from accuracy import compare, high_accuracy
from common import BOOK, MINILM, OUTPUT, save_csv, verify
from fit import NETWORKS, log_path, record_path
from lexical_data import HELD, UNEMBED, infer, labels, states
from lexical_isolate import run
from lexical_static import METHODS, shared_path
from lexical_train import path
from static import rrse
from tokenizers import Tokenizer

CANDIDATES = ("flow", "dynamic")
ARMS = NETWORKS + modulated.KINDS + METHODS
BASES = tuple(k for k in ARMS if k not in CANDIDATES)
NEG = ("no", "never", "not", "nothing", "nobody", "neither", "none")
DRAWS = 10000
SEED = 54092


def truth(book):
    tok = Tokenizer.from_file(str(MINILM / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    doc = json.loads((BOOK / f"{book}-passages.json").read_text())
    texts = [p["text"] for p in doc]
    parts = tok.encode_batch(texts, add_special_tokens=False)
    units = np.array([len(t.ids) for t in parts])
    ids = labels(book)
    np.testing.assert_array_equal(ids, np.concatenate([t.ids for t in parts]))
    neg = np.array([tok.token_to_id(w) for w in NEG])
    if len(set(neg)) != len(neg) or None in neg:
        raise ValueError("Missing or repeated negative")
    chapter = np.repeat([p["ch"] for p in doc], units)
    _, group = np.unique(chapter, return_inverse=True)
    return ids, neg, group, np.r_[0, np.cumsum(units)]


def record(book, method, cap):
    key = f"word-{book}"
    log = json.loads(log_path(key, cap, method).read_text())
    wire = verify(record_path(key, cap, method), log["sha256"]).read_bytes()
    if log["cap"] != cap or len(wire) != cap or any(wire[log["used"] :]):
        raise ValueError("Budget or padding mismatch")
    prior = None
    if method in modulated.KINDS:
        info = json.loads((OUTPUT / f"lexical-{method}.json").read_text())
        prior = verify(path(method, "reader"), info["reader"]["sha256"])
    elif method == "radix":
        prior = shared_path(log["centers"])
    elif method == "prefix":
        prior = shared_path("prefix")
    return wire, prior, log


def chapter_data(target, pred, ids, guess, groups):
    return np.stack(
        [
            np.bincount(groups),
            np.bincount(groups, weights=np.sum(target**2, axis=1)),
            np.bincount(groups, weights=np.sum((target - pred) ** 2, axis=1)),
            np.bincount(groups, weights=(ids == guess).astype(float)),
        ],
        axis=1,
    )


def grade(book, method, target, z, ids, guess, negative, supported, borders):
    hit = ids == guess
    negative_truth = np.isin(ids, negative)
    negative_guess = np.isin(guess, negative)
    return {
        "book": book,
        "method": method,
        "positions": len(ids),
        "rrse_pct": 100 * rrse(target, z),
        "matches": int(hit.sum()),
        "top1_pct": 100 * float(hit.mean()),
        "supported": int(supported.sum()),
        "unseen": int((~supported).sum()),
        "types": len(np.unique(ids)),
        "unseen_types": len(np.unique(ids[~supported])),
        "distinct_outputs": len(np.unique(guess)),
        "passages": len(borders) - 1,
        "exact_passages": sum(
            int(hit[a:b].all()) for a, b in zip(borders[:-1], borders[1:], strict=True)
        ),
        "negatives": int(negative_truth.sum()),
        "negative_correct": int((negative_truth & hit).sum()),
        "negative_missed": int((negative_truth & ~negative_guess).sum()),
        "negative_substituted": int((negative_truth & negative_guess & ~hit).sum()),
        "negative_added": int((~negative_truth & negative_guess).sum()),
    }


def bootstrap(data, candidate, metric, controls, weights):
    def measure(a):
        if metric == "rrse":
            return -100 * np.sqrt(a[..., 2] / a[..., 1])
        if metric == "top1":
            return 100 * a[..., 3] / a[..., 0]
        raise ValueError("Unknown metric")

    table = np.stack([data[m] for m in (candidate, *controls)])
    value = measure(table.sum(axis=1))
    other = value[1:].argmax()
    samples = measure(weights @ table)
    gains = samples[0] - samples[1:].max(axis=0)
    lo, hi = np.quantile(gains, [0.025, 0.975])
    sign = -1 if metric == "rrse" else 1
    return {
        "method": candidate,
        "metric": metric,
        "competitor": controls[other],
        "candidate_pct": sign * value[0],
        "best_pct": sign * value[1 + other],
        "gain_pp": value[0] - value[1 + other],
        "lower": lo,
        "upper": hi,
    }


def contrast(stats):
    rng = np.random.default_rng(SEED)
    parts = {}
    out = []
    for book in HELD:
        n = len(stats[book][CANDIDATES[0]])
        parts[book] = rng.multinomial(n, np.full(n, 1 / n), DRAWS).astype(float)
    for book in (*HELD, "pooled"):
        names = HELD if book == "pooled" else [book]
        stack = {m: np.concatenate([stats[b][m] for b in names]) for m in ARMS}
        weights = np.concatenate([parts[b] for b in names], axis=1)
        for k, rival in zip(CANDIDATES, (("sine", "tanh"), ("static",)), strict=True):
            for metric in ("rrse", "top1"):
                for group, arms in (("all", BASES), ("matched", rival)):
                    out.append(
                        {
                            "book": book,
                            "controls": group,
                            **bootstrap(stack, k, metric, arms, weights),
                        }
                    )
    return out


def evaluate(check):
    scores, records, counts, stats = [], [], [], {}
    audits = []
    info = json.loads((OUTPUT / "lexical-shared.json").read_text())
    decoder = verify(UNEMBED, info[UNEMBED.name]["sha256"])
    model = np.load(decoder)
    for book in HELD:
        cap = info[book]["cap"]
        target = states(book)
        stats[book] = {}
        ids, negative, groups, borders = truth(book)
        supported = model[-1, ids] > -1e7
        freq = np.sort(np.bincount(ids))[::-1]
        for k in (1, 4, 32):
            counts.append(
                {
                    "book": book,
                    "positions": len(ids),
                    "max_types": k,
                    "limit": int(freq[:k].sum()),
                    "limit_pct": 100 * float(freq[:k].sum()) / len(ids),
                }
            )
        for method in ("raw", "zero", *ARMS):
            if method in ("raw", "zero"):
                z = target if method == "raw" else np.zeros_like(target)
                guess = infer(z, model)
            else:
                wire, prior, log = record(book, method, cap)
                z, guess, inputs = run(wire, decoder, prior)
                if z.shape != target.shape or guess.shape != ids.shape:
                    raise ValueError("Wrong number of positions")
                np.testing.assert_allclose(rrse(target, z), log["writer_rrse"], atol=2e-10)
                np.testing.assert_array_equal(infer(z, model), guess)
                records.append(
                    {
                        "book": book,
                        "method": method,
                        "cap": cap,
                        "used": log["used"],
                        "source_utf8": info[book]["utf8"],
                        "decoder_bytes": decoder.stat().st_size,
                        "prior_bytes": prior.stat().st_size if prior else 0,
                        "sha256": log["sha256"],
                        "inputs": " ".join(inputs),
                    }
                )
            scores.append(grade(book, method, target, z, ids, guess, negative, supported, borders))
            stats[book][method] = chapter_data(target, z, ids, guess, groups)
            if check and method in CANDIDATES:
                if method == "flow":
                    ref = high_accuracy(wire)
                else:
                    with np.load(prior) as weights:
                        ref = modulated.solve(wire, reference=True, **dict(weights))[0]
                g = infer(ref, model)
                audits.append(
                    {
                        "book": book,
                        "method": method,
                        **compare(z, ref),
                        "changed": int((guess != g).sum()),
                        "reference_matches": int((g == ids).sum()),
                        "reference_rrse_pct": 100 * rrse(target, ref),
                    }
                )
            print("restored", book, method, flush=True)
    comparisons = contrast(stats)
    for name, rows in [
        ("scores", scores),
        ("records", records),
        ("bounds", counts),
        ("comparisons", comparisons),
    ]:
        save_csv(OUTPUT / f"lexical-{name}.csv", rows)
    if check:
        save_csv(OUTPUT / "lexical-audit.csv", audits)
    for r in comparisons:
        if r["book"] == "pooled" and r["controls"] == "all":
            print(r, flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--audit", action="store_true")
    evaluate(q.parse_args().audit)

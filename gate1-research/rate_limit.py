"""Exact sphere-count bound for the full independent grammar, unrelated to PRNG seed size."""

import math

from factor_lab import ROOT
from scene_codec import BASES, STYLE, width

from common import save_json


def volume(alphabets, total, rate):
    # Polynomial product, truncated once the volume inequality ceases to help.
    counts = [1]
    for k in alphabets:
        old = counts
        counts = old.copy()
        counts.append(0)
        for i, v in enumerate(old):
            counts[i + 1] += (k - 1) * v
        # The omitted terms can only increase in later products.
        while len(counts) > 1 and (counts[-2] << rate) >= total:
            counts.pop()
    acc = 0
    tail = 0
    for errors, shell in enumerate(counts):
        acc += shell
        numer = acc << rate
        if numer >= total:
            return dict(
                first_nonbinding=errors,
                mean_errors_lower=tail / total,
                max_mean_clause_pct=100 * (1 - (tail / total) / 3780),
            )
        tail += total - numer
    raise ArithmeticError("insufficient coefficient range")


def entropy_bound(n, rate):
    # Maximize the sum of conditional entropies for a fixed number of expected mistakes.
    deficit = n * math.log2(math.prod(BASES + STYLE)) - rate
    lo, hi = 1.0, 1.0e5
    for _ in range(90):
        a = (lo + hi) / 2
        p = [(k - 1) / (a + k - 1) for k in STYLE]
        value = n * sum(
            -v * math.log2(v / (k - 1)) - (1 - v) * math.log2(1 - v)
            for k, v in zip(STYLE, p, strict=True)
        )
        if value > deficit:
            lo = a
        else:
            hi = a
    return dict(multiplier=math.log2(a), p=p, errors=n * sum(p), deficit=deficit)


def main():
    n = 420
    total = math.prod(BASES + STYLE) ** n
    table = {}
    for bits in (16384, 16128, 16128 - 8 * width(n, BASES)):
        count = total if bits >= 16128 else math.prod(STYLE) ** n
        record = dict(style=volume(STYLE * n, count, bits))
        if bits >= 16128:
            record.update(
                unrestricted=volume((324,) * (n * 9), total, bits), entropy=entropy_bound(n, bits)
            )
        table[bits] = record
        print(bits, record, flush=True)
    save_json(
        ROOT / "limits.json",
        dict(
            semantic=math.prod(BASES),
            style=math.prod(STYLE),
            bits_per_scene=math.log2(math.prod(BASES + STYLE)),
            bounds=table,
        ),
    )


if __name__ == "__main__":
    main()

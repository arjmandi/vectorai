"""Exact integer count of dense work, using only the already released length inventory."""

import csv
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from src.folio_data import FOLDER, ROOT


def tri(i):
    return i * (i + 1) // 2


def extremes(m, s, b):
    """Min and max causal suffix interactions given count, total length and exact maximum."""
    if min(m, s, b) < 1 or not b + m - 1 <= s <= b * m:
        raise ValueError("Infeasible group of lengths")
    if m == 1 or b == 1:
        return m * tri(b), m * tri(b)
    small, large = divmod(s - b, m - 1)
    lo = tri(b) + (m - 1 - large) * tri(small) + large * tri(small + 1)
    saturated, rest = divmod(s - m, b - 1)
    hi = saturated * tri(b) + (m - saturated) + tri(rest + 1) - 1
    return lo, hi


def configuration():
    names = json.loads((ROOT.parent / "bookfield/data/llm.json").read_text())["files"]
    raw = (FOLDER / "config.json").read_bytes()
    if sha256(raw).hexdigest() != names["config.json"]:
        raise ValueError("Changed model")
    c = json.loads(raw)
    arch = tuple(
        c[x]
        for x in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "num_hidden_layers",
            "vocab_size",
        )
    )
    if arch != (2560, 9728, 32, 8, 128, 36, 151936):
        raise ValueError("Check architecture")
    return arch


def costs(rows, config, kept):
    d, m, h, g, width, n_layers, vocab = config
    dense = 2 * d * (h + g) * width + 3 * d * m
    cross = 2 * h * width
    if not rows or kept < 0 or min(int(r["prefix"]) for r in rows) <= kept:
        raise ValueError("Need longer prefixes")
    a = sum(int(r["n"]) for r in rows)
    s = sum(int(r["ask"]) for r in rows)
    weight = sum(int(r["prefix"]) * int(r["ask"]) for r in rows)
    pairs = [extremes(int(r["n"]), int(r["ask"]), int(r["longest"])) for r in rows]
    low, high = map(sum, zip(*pairs, strict=True))
    read = a * d * vocab

    def charge(depth, links, bill):
        return depth * (s * dense + cross * (links + bill)) + read

    def ratio(links):
        return Fraction(charge(n_layers, links, weight), charge(n_layers, links, kept * s))

    def allow(links):
        target = charge(n_layers, links, weight)
        return (target - 2 * read) // (2 * (s * dense + cross * (links + kept * s)))

    return dict(
        books=len(rows),
        requests=a,
        suffix=s,
        dense=dense,
        pair=cross,
        prefix=weight,
        weighted_mean=weight / s,
        max_prefix=max(int(r["prefix"]) for r in rows),
        kept=kept,
        min_links=low,
        max_links=high,
        min_full=charge(n_layers, low, weight),
        max_full=charge(n_layers, high, weight),
        min_compact=charge(n_layers, low, s * kept),
        max_compact=charge(n_layers, high, s * kept),
        floor=float(ratio(high)),
        ceiling=float(ratio(low)),
        simple_bound=(s * dense + cross * weight) / (s * (dense + cross * kept)),
        minimum_mean_for_two=dense / cross + 2 * kept,
        depth_lo=allow(high),
        depth_hi=allow(low),
    )


def main():
    before, name = (ROOT / "FOLIO-INPUTS.sha256").read_text().split()
    if (
        Path(name) != Path("results/folio_inputs.csv")
        or sha256((ROOT / name).read_bytes()).hexdigest() != before
    ):
        raise ValueError("Check inventory")
    arch = configuration()
    with (ROOT / name).open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for split in ("train", "dev"):
        selected = [r for r in rows if r["split"] == split]
        for k in (0, 120, 216, 408, 1024, 2048):
            out.append(dict(split=split, **costs(selected, arch, k)))
    with (ROOT / "results/folio_limit.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    main()

"""Replay prefill bills for the actual four-view token IDs. Never open a new question set."""

import csv
import hashlib
from collections import Counter, defaultdict

from src.stable import Price, charge, fixed, free, optimal
from src.triangle import exposed

from .triangle_cases import ROOT, waves
from .turn_generate import FOLDER, encode

TASKS = ("test1", "test2", "test3", "book4", "book5", "book6")
ROLES = ("progress", "brief", "original")
CAPS = (128, 256, 512)
FEES = (0, 16, 64, 256, 1024)
WIDTHS = (16, 32, 64, 128, 256, 512)
PRICES = tuple(
    Price(c, h, f * (1024 if pair else 1), 1, pair)
    for pair in (0, 1)
    for c in CAPS
    for h in (1, 16)
    for f in FEES
)
PRIMARY = Price(512, 16, 64)


def verify(*seals):
    for name in seals:
        for record in (ROOT / f"{name}.sha256").read_text().splitlines():
            sha, path = record.split()
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != sha:
                raise ArithmeticError("Unexpected change at " + path)


def save(name, rows):
    with (ROOT / f"results/stable_{name}.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def tokens(tok, chain):
    template = (FOLDER / "chat_template.jinja").read_text()
    seqs = tuple(tuple(encode(tok, template, text)) for text in chain.texts)
    low = free(seqs, PRIMARY)
    actual = tuple(zip(map(len, seqs), low.retained, strict=True))
    if actual != chain.sizes or len(actual) != 4:
        raise ArithmeticError("Changed tokenizer or cached prompt lengths")
    return seqs


def cases(tok):
    for task in TASKS:
        for chain in waves(task):
            if chain.role in ROLES:
                yield chain, tokens(tok, chain)


def risk(path):
    return sum(exposed(a, b - a) for a, b in zip((0, *path[:-1]), path, strict=True))


def compare(seqs, price, grids):
    z = optimal(seqs, price)
    eligible = [grids[t] for t in WIDTHS if t <= price.cap]
    cheapest = min(eligible, key=lambda v: price.cost(v.tokens, v.pairs, v.calls))
    rows = sum(map(risk, z.paths))
    if price.grid == 16 and rows:
        raise ArithmeticError("Aligned plan exposes a future position")
    contrast = {
        "minimum": free(seqs, price),
        "cold": charge(seqs, z.paths, price, cold=True),
        "fixed": grids[price.cap],
        "grid_best": cheapest,
        "planned": z,
    }
    out = Counter()
    for tag, v in contrast.items():
        charge_abs = price.cost(v.tokens, v.pairs, v.calls)
        out[tag + "_cost"] = charge_abs
        out[tag + "_tokens"] = v.tokens
        out[tag + "_calls"] = v.calls
        out[tag + "_pairs"] = v.pairs
        if tag in ("grid_best", "fixed"):
            out[tag + "_wins"] = int(charge_abs > z.cost)
    if not (
        out["minimum_cost"] <= z.cost <= out["grid_best_cost"] <= out["fixed_cost"]
        and z.cost <= out["cold_cost"]
    ):
        raise ArithmeticError("Invalid optimum")
    out.update(
        dict(
            sessions=1,
            requests=len(seqs),
            unsafe_implicit=rows,
            efficient=int(out["minimum_cost"] == z.cost),
        )
    )
    return out


def evaluate(panels):
    costs = defaultdict(Counter)
    grids = defaultdict(Counter)
    for j, (chain, seqs) in enumerate(panels):
        uniform = {w: fixed(seqs, Price(w, 16, 0)) for w in WIDTHS}
        for price in PRICES:
            count = compare(seqs, price, uniform)
            costs[chain.role, price].update(count)
            for w in WIDTHS:
                if w <= price.cap and price.grid == 16:
                    v = uniform[w]
                    grids[chain.role, price, w].update(
                        dict(
                            sessions=1,
                            tokens=v.tokens,
                            calls=v.calls,
                            pairs=v.pairs,
                            cost=price.cost(v.tokens, v.pairs, v.calls),
                        )
                    )
        if (j + 1) % 76 == 0:
            print("planned", j + 1, flush=True)
    records = []
    controls = []
    for role in ROLES:
        for price in PRICES:
            base = dict(role=role, **vars(price))
            total = costs[role, price]
            if total["sessions"] != 228 or total["requests"] != 912:
                raise ValueError("Incomplete panel")
            candidates = [
                (grids[role, Price(price.cap, 16, price.fee, 1, price.pair), w], w)
                for w in WIDTHS
                if w <= price.cap
            ]
            best, width = min(candidates, key=lambda u: u[0]["cost"])
            if not total["grid_best_cost"] <= best["cost"] <= total["fixed_cost"]:
                raise ArithmeticError("Inconsistent uniform grid")
            if price.grid == 16:
                for v, w in candidates:
                    controls.append(dict(**base, width=w, **v))
            records.append(dict(**base, **total, uniform_width=width, uniform_cost=best["cost"]))
    return records, controls


def main():
    from transformers import AutoTokenizer

    verify("STABLE-PLAN", "STABLE-CODE", "TRIANGLE-REPLAY-CODE")
    tok = AutoTokenizer.from_pretrained(str(FOLDER), local_files_only=True)
    a, b = evaluate(cases(tok))
    save("costs", a)
    save("uniform", b)


if __name__ == "__main__":
    main()

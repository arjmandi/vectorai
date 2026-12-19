"""Check public training receipts without model weights, original words or answer keys."""

import csv
import hashlib
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("raw", "sage", "rise", "symmetric", "peak2", "peak4", "peak16", "area")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name):
    file = f"results/heather_train_{name}.csv"
    seal = ROOT / f"HEATHER-TRAIN-{name.upper()}.sha256"
    tag, expected = seal.read_text().split()
    path = ROOT / file
    require(expected == file and hashlib.sha256(path.read_bytes()).hexdigest() == tag, file)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def analyze(pack, read, repeat):
    require(len(read) == len({x["book"] for x in read}) == 24, "fitting books")
    for p, r, v in zip(pack, read, repeat, strict=True):
        require(r["part"] == "train" and r["depth"] == "5", "fitting only")
        require(r["n"] == p["queries"] == "30" and r["pairs"] == "150", "coverage")
        for key in ("part", "book", "input", "depth", "prefix", "unique", "seed"):
            require(r[key] == p[key], key)
        require(r["received"] == p["sha"], "input hash")
        require(v["exact"] == "1", "suffix reversal")
        for key, col in (
            ("book", "book"),
            ("chosen_q", "q"),
            ("chosen_rank", "rank"),
            ("chosen_address", "source"),
            ("raw", "raw"),
        ):
            require(r[key] == v[col], col)
        require(int(r["values"]) == (int(r["words"]) + int(r["pairs"])) * 64, "four bands")
        tokens = sum(int(r[k]) for k in ("prefix", "fixed", "questions", "ending"))
        require(int(r["all_tokens"]) == tokens, "all tokens")
        for channel in CHANNELS:
            a = int(r[f"certain_{channel}"])
            b = int(r[f"change_{channel}"])
            require(min(a, b) >= 0 and a + b <= int(r["n"]), "certified and changed")
        times = sum(
            float(r[k + "_s"]) for k in ("prefill", "fixed", "request", "field", "cast", "close")
        )
        require(0 < times <= float(r["elapsed_s"]) + 1e-6, "timing ledger")

    def total(k):
        return math.fsum(float(row[k]) for row in read)

    for k in (
        "n",
        "pairs",
        "unique",
        "words",
        "all_tokens",
        "values",
        "zeros",
        "underflow",
        "bytes",
    ):
        print(k, int(total(k)))
    print("unique location words", sum(int(p["words"]) for p in pack))
    print("reverse probe entries", sum(int(v["values"]) for v in repeat))
    print("relative L2", math.sqrt(total("change2") / total("original2")))
    print("mean absolute", total("absolute") / total("values"))
    for name in ("largest", "mass", "peak"):
        print("max", name, max(float(r[name]) for r in read))
    for k in ("top_actual", "top_fixed", "top_rise", "top_peak", "top_area"):
        print("within passage", k, int(total(k)))
    ends = []
    for c in CHANNELS:
        item = int(total("certain_" + c)), int(total("change_" + c))
        ends.append(item)
        print(c, *item)
    print("all", len(CHANNELS) * int(total("n")), *map(sum, zip(*ends, strict=True)))
    for k in ("prefill", "fixed", "request", "field", "cast", "close", "elapsed"):
        print(k, total(k + "_s"))
    print("zero field cost ceiling", total("elapsed_s") / (total("elapsed_s") - total("field_s")))


if __name__ == "__main__":
    analyze(table("pack"), table("read"), table("repeat"))

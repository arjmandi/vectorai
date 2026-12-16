"""Propose four small mixtures and four price vectors for independent verification."""

import json
from time import perf_counter

from src.data import OUT
from src.sweep import MODES, read
from src.sweep_search import generate
from src.velocity_store import check_seals

from .common import write

PATH = OUT / "sweep-policies.json"


def main():
    check_seals("SWEEP-PLAN", "SWEEP-INPUT-CODE", "SWEEP-INPUT", "SWEEP-SEARCH-CODE")
    data, d = read(OUT / "sweep-ranks.npz")
    logs = []
    answers = []
    for mode in MODES:
        t = perf_counter()
        proof, rows = generate(data, d, mode)
        logs.extend(rows)
        answers.append(proof)
        print(
            mode,
            len(rows),
            rows[-1],
            len(proof["actions"]),
            round(perf_counter() - t, 3),
            flush=True,
        )
    write("sweep_prices", logs)
    PATH.write_text(json.dumps(answers, sort_keys=True, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

"""Assess duplicate keys in the fits. Runs without any evaluation question."""

import csv
import sys
from collections import defaultdict

import numpy as np

from src.data import RESULTS
from src.matching_release import check
from src.rays_data import HEADS, VOLUMES
from src.velocity_store import check_seals

from .matching_fit import ready
from .matching_parity import save
from .matching_storage import stored


def repeats(k):
    check(k.ndim == 2 and len(k) and np.isfinite(k).all())
    _, counts = np.unique(k, axis=0, return_counts=True)
    return int(len(k) - len(counts)), int(np.sum(counts > 1)), int(counts.max())


def run(mode):
    check(mode in ("export", "verify"))
    check_seals("MATCHING-PLAN", "MATCHING-CORE", "MATCHING-BF", "MATCHING-RANK", "MATCHING-READY")
    with (RESULTS / "matching_fit.csv").open() as f:
        scores = {
            (
                int(r["book"]),
                int(r["head"]),
                r["method"],
                int(r["width"]),
                r["schedule"],
                r["variant"],
            ): r
            for r in csv.DictReader(f)
        }
    output = []
    for b in VOLUMES:
        for h in range(HEADS):
            meta, candidates = ready(b, h)
            _, bf = stored(b, h, meta["stamp"])
            groups = defaultdict(list)
            for record, label in meta["selected"].items():
                selector, size, schedule, _ = label.split("_", 3)
                groups[(selector, int(size), schedule)].append(record)
            check(len(groups) == 8)
            for (method, width, schedule), labels in sorted(groups.items()):
                k = candidates[labels[0]].k
                check(all(np.array_equal(k, candidates[name].k) for name in labels))
                # All source keys came from FP16. Both widths preserve them exactly.
                check(len(k) == width and np.array_equal(k, k.astype("e")))
                duplicates, groups_with_copies, largest = repeats(k)
                key = (b, h, method, width, schedule)
                published = scores[(*key, "published")]
                stable = scores[(*key, "raw_r1e-06")]
                bf_copies = ""
                if width == 256:
                    packed = [
                        m.k
                        for label, m in bf.items()
                        if label.startswith(f"{method}_bf_{schedule}_")
                    ]
                    check(packed and all(np.array_equal(packed[0], x) for x in packed))
                    bf_copies = repeats(packed[0])[0]
                    check(bf_copies >= duplicates)
                output.append(
                    dict(
                        book=b,
                        head=h,
                        method=method,
                        width=width,
                        schedule=schedule,
                        copies=duplicates,
                        repeated_groups=groups_with_copies,
                        largest_group=largest,
                        packed_copies=bf_copies,
                        source_record=labels[0],
                        valid=published["valid"],
                        max_value=published["max_value"],
                        ordinary_rel2=published["rel2"],
                        double_rel2=published["strong2"],
                        ridge_peak=stable["max_value"],
                        ridge_ordinary_rel2=stable["rel2"],
                        ridge_double_rel2=stable["strong2"],
                    )
                )
    check(len(output) == 384)
    save("rank", output, mode)
    for t in (128, 256):
        block = [r for r in output if r["width"] == t]
        table = np.zeros((2, 2), dtype=int)
        for r in block:
            table[int(r["copies"] > 0), int(float(r["max_value"]) > 65504)] += 1
        print(t, table.tolist(), max(float(r["ridge_peak"]) for r in block))


if __name__ == "__main__":
    run(sys.argv[1])

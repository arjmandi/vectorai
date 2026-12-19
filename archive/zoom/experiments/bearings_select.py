"""Pick only from the two previously studied titles. Keep the four-volume panel closed."""

from collections import Counter

import numpy as np

from src.bearings import DIRECT, choose, families
from src.bearings_bank import FOLDER
from src.tangent_data import BOOKS, labels

from .common import write


def hits(orders, wanted):
    if len(orders) != len(wanted):
        raise ValueError("Mismatched question lists")
    return np.array(
        [
            next((i + 1 for i, t in enumerate(row) if t in gold), 999)
            for row, gold in zip(orders, wanted, strict=True)
        ]
    )


def main():
    first, third = Counter(), Counter()
    marks, methods = [], None
    for book in BOOKS:
        wanted = labels(book)
        with np.load(FOLDER / f"{book}-orders.npz") as f:
            if methods is None:
                methods = set(f.files)
            if methods != set(f.files):
                raise ValueError("Mismatched comparison arms")
            for tag in sorted(f.files):
                ranks = hits(f[tag], wanted)
                third[tag] += int((ranks <= 3).sum())
                first[tag] += int((ranks == 1).sum())
                marks.append(
                    dict(
                        book=book,
                        method=tag,
                        n=len(ranks),
                        first=int((ranks == 1).sum()),
                        third=int((ranks <= 3).sum()),
                        eighth=int((ranks <= 8).sum()),
                        found=int((ranks <= 32).sum()),
                        eligible=" ".join(families(tag)),
                    )
                )
    if len(methods) != 306 or DIRECT not in methods:
        raise ValueError("Missing address rules")
    selected = choose({k: (third[k], first[k]) for k in methods})
    rows = [
        dict(family=name, method=k, first=first[k], third=third[k]) for name, k in selected.items()
    ]
    write("bearings_dev", marks)
    write("bearings_pick", rows)
    for row in rows:
        print(row)
    for k in (DIRECT, "pooled", "bm25"):
        print(k, first[k], third[k])


if __name__ == "__main__":
    main()

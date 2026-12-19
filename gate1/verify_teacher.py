"""Independent streaming calculation against the dense full-book writer."""

import numpy as np
from common import BOOKS, OUTPUT, save_csv
from novels import calibration, evaluation, original, targets
from scipy.special import logsumexp


def stream(q, k, v, block=4093):
    """Split over *positions*, compute local log partition functions and merge."""
    logz = np.full((len(q), 1), -np.inf)
    mean = np.zeros_like(q)
    for start in range(0, len(k), block):
        ends = slice(start, start + block)
        a = (k[ends].astype(np.float64) @ (q.T / np.sqrt(k.shape[1]))).T
        local = logsumexp(a, axis=1, keepdims=True)
        total = np.logaddexp(logz, local)
        mean *= np.exp(logz - total)
        mean += np.exp(a - total) @ v[ends].astype(np.float64)
        logz = total
    return mean


def verify_teacher():
    directions = {s: calibration(s) for s in ("train", "val")}
    directions["test"] = evaluation()[0]
    seen = set(row.tobytes() for s in ("train", "val") for row in directions[s])
    matches = sum(row.tobytes() in seen for row in directions["test"])
    print("Exact whole-query-row matches", matches)
    result = []
    rng = np.random.default_rng(8644)
    for book in BOOKS:
        k, v = original(book)
        for split, coords in directions.items():
            selected = rng.choice(len(coords), 16, replace=False)
            query = coords[selected]
            reference = targets(book, split)[selected]
            out = np.stack([stream(query[:, j], k[:, j], v[:, j]) for j in range(12)], axis=1)
            maximum = float(np.max(np.abs(out - reference)))
            if maximum > 1e-10:
                raise ArithmeticError(f"Mismatch on {book} {split}")
            result.append(
                {
                    "book": book,
                    "split": split,
                    "checked_rows": len(query),
                    "checked_heads": out.shape[1],
                    "max_abs": maximum,
                    "test_rows_in_calibration": matches,
                }
            )
        print(book, max(r["max_abs"] for r in result))
    save_csv(OUTPUT / "teacher-audit.csv", result)


if __name__ == "__main__":
    verify_teacher()

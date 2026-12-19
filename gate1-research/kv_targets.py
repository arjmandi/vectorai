"""Restore missing teacher arrays under the new temporary root only."""

import json

import numpy as np
from factor_lab import ROOT, clock

from common import BOOKS, digest, save_json
from evaluate import SCORES, grouped_ssq
from novels import attend, evaluation, original

WORK = ROOT / "tmp" / "attention"


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    q, starts, _ = evaluation()
    with np.load(SCORES / "novel-32768-target.npz") as f:
        energy = f["energy"]
    report = {}
    for i, b in enumerate(BOOKS):
        t = clock()
        k, v = original(b)
        path = WORK / f"{b}.npy"
        meta = json.loads(open(f"results/teacher-{b}-test.json").read())
        assert len(k) == meta["positions"]
        if not path.exists():
            y = np.empty_like(q)
            for h in range(12):
                y[:, h] = attend(np.ascontiguousarray(q[:, h]), k[:, h], v[:, h])
                print(b, h + 1, round(clock() - t, 1), flush=True)
            np.save(path, y)
        y = np.load(path)
        np.testing.assert_allclose(grouped_ssq(y, starts), energy[i], rtol=2e-12, atol=1e-10)
        report[b] = dict(
            sites=len(k),
            payload_floor=len(k) * 192,
            hash=digest(path),
            matches=digest(path) == meta["sha256"],
            seconds=clock() - t,
        )
        save_json(ROOT / "kv-targets.json", report)


if __name__ == "__main__":
    main()

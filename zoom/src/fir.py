"""Independent host-side jobs for the original distance computation."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .gather import SIZE
from .native import extension

MODES = ("serial", "parallel", "overlap1", "overlap3", "overlap5")
WRITERS = ("serial", "overlap")
GROUP = 96


@dataclass
class Work:
    jobs: list
    n: int

    @classmethod
    def issue(cls, workers, tokens, y, ids, checked=True):
        if checked:
            tokens.checked(y, ids)
        q, g, d = tokens.q, tokens.g, tokens.d
        qp, dp = tokens.qp, tokens.dp
        h = np.repeat(np.diff(qp), 8)
        m = np.diff(dp)[ids.ravel()]
        order = np.argsort(m + 12 * h, kind="stable")
        shape = np.column_stack((h, m, y["head"][:, :, :2].reshape(-1, 2))).astype("i")
        routine = extension("fir").field

        def piece(ix):
            i, doc = ix // 8, ids.ravel()[ix]
            qi = qp[i, None] + np.minimum(np.arange(h[ix].max()), h[ix, None] - 1)
            di = dp[doc, None] + np.minimum(np.arange(m[ix].max()), m[ix, None] - 1)
            score = q[qi] @ d[di].transpose(0, 2, 1)
            return routine(score, g[qi], shape[ix])

        jobs = []
        for j in range(0, len(order), GROUP):
            ix = order[j : j + GROUP]
            jobs.append((ix, workers.submit(piece, ix)))
        return cls(jobs, len(ids))

    def receive(self):
        out = np.full((8 * self.n, SIZE), np.nan, dtype="f")
        for ix, job in self.jobs:
            out[ix] = job.result()
        require(np.isfinite(out).all(), "Missing or invalid neighborhood")
        return out.reshape(self.n, 8, SIZE)


def select(records, names, key):
    """Choose only among repetitions with every value reproduced."""
    parts = []
    require(set(r[key] for r in records) == set(names), "Missing schedule")
    for mode in names:
        block = [r for r in records if r[key] == mode]
        secs = [float(r["seconds"]) for r in block]
        require(
            len(block) == 3
            and sorted(int(x["run"]) for x in block) == [1, 2, 3]
            and np.isfinite(secs).all()
            and min(secs) > 0,
            "Incomplete repetitions",
        )
        parts.append(
            dict(
                stage=key,
                method=mode,
                runs=len(block),
                eligible=int(all(int(r["equal"]) == 1 for r in block)),
                seconds=float(np.median(secs)),
                min=min(secs),
                max=max(secs),
            )
        )
    require(parts[0]["method"] == "serial" and parts[0]["eligible"], "Reference failed to repeat")
    chosen = min((r for r in parts if r["eligible"]), key=lambda x: x["seconds"])
    for row in parts:
        row["factor"] = parts[0]["seconds"] / row["seconds"]
        row["chosen"] = int(row is chosen)
    return parts

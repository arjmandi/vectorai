"""Give fixed readers all the learned rankings at every depth, including zero."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, QUALITY
from .channel import unpack_policy
from .menu_bound import SCALE, Problem, check
from .rescue_fixed import BEFORE, EXTRA, FIXED, PROFILES
from .scout_bench import Extended
from .verdict_policy import COLLECTIONS
from .yardstick import DEPTH
from .yardstick_grade import columns, exact_score, intact


@dataclass
class Voting(Extended):
    earlier: Extended

    @classmethod
    def from_store(cls, earlier, data):
        base = earlier.base
        parts = COLLECTIONS[base.name]
        counts, t = (
            np.concatenate([data[p + "_" + k] for p in parts]) for k in ("counts", "table")
        )
        require(t.shape == (len(counts), len(EXTRA), 7), "Wrong voting totals")
        # A vote can alter the eight-read winner. All zero-bonus full readers
        # agree within each of the two voting groups, even with different orders.
        for mode in (0, 1):
            ids = [j for j, (_, vote, _, _) in enumerate(PROFILES) if vote == mode]
            selected = ids + [ids[0]] * (len(PROFILES) - len(ids))
            intact(counts, t.reshape(len(t), len(PROFILES), 45, 7)[:, selected].reshape(t.shape))
        rows = base.controls["retrieval_8"]
        require(
            np.array_equal(
                counts, np.asarray([[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in rows])
            )
            and counts.sum(0).tolist() == base.counts
            and np.array_equal(base.table[:, [0, 8]], t[:, [0, 8]])
            and np.all(t[:, ::9] == t[:, :1]),
            "Different questions or full reader",
        )
        return cls(base, t, earlier)

    def extend(self, task):
        (old,) = task.blocks
        require(len(old) == len(BEFORE), "Missing earlier controls")
        items = columns(self.new, self.base.counts)
        return Problem([list(old) + items], task.budget)

    def audit(self, original, proof, task, record):
        b = self.base
        _, earlier = unpack_policy(proof)
        require(proof["panel"] == record["panel"] == b.name, "Mismatched collection")
        w, prices = unpack_policy(record)
        cert = check(task, w, prices)
        before = check(original, unpack_policy(proof)[0], earlier)
        require(cert.exact and before.exact and cert.high <= before.high, "Invalid minimum")
        (mix,) = w
        unit = b.counts[0] * SCALE
        limit = dict(
            panel=b.name,
            candidates=len(FIXED),
            active=len(mix),
            earlier=float(before.high / unit),
            reads=float(cert.high / unit),
            reduction=float((before.high - cert.high) / unit),
            **{
                k: float(-q / (n * SCALE))
                for k, q, n in zip(QUALITY, cert.losses, b.counts, strict=True)
            },
        )
        shares = [
            dict(panel=b.name, method=FIXED[i], share=float(v)) for i, v in sorted(mix.items())
        ]
        return limit, shares

    def scores(self, replicates=DRAWS):
        b = self.base
        (w, labels, prior, _), stats = self.earlier.scores(replicates)
        n = w @ np.array([r["n"] for r in b.controls["retrieval_8"]])
        groups = exact_score(self.new)
        diagnostics = []
        best = prior.copy()
        for k, r in enumerate(stats):
            ids = np.flatnonzero(DEPTH == k)
            scores = (w @ groups[:, ids]) / n[:, None]
            best[:, k] = np.maximum(prior[:, k], scores.max(1))
            old = labels[k]
            if best[0, k] > prior[0, k]:
                labels[k] = EXTRA[ids[scores[0].argmax()]]
            diagnostics.append(
                dict(
                    panel=b.name,
                    depth=k,
                    before=r["after"],
                    after=r["after"] + len(ids),
                    method=labels[k],
                    former=old,
                    previous=prior[0, k],
                    f1=best[0, k],
                    improved=int((best[1:, k] > prior[1:, k] + 1e-12).sum()),
                    draws=replicates,
                )
            )
        return (w, labels, best, prior), diagnostics

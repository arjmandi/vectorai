"""Give fixed readers all the learned rankings at every depth, including zero."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_stats import DRAWS, QUALITY, envelope, interval, transforms
from .channel import unpack_policy
from .menu_bound import SCALE, Problem, check
from .scout import EXTRA, FIXED
from .verdict_policy import COLLECTIONS
from .yardstick import DEPTH, NAMES
from .yardstick_grade import Panel, columns, exact_score, intact


@dataclass
class Extended:
    base: Panel
    new: np.ndarray

    @classmethod
    def from_store(cls, base, data):
        panels = COLLECTIONS[base.name]
        counts, t = intact(
            *(np.concatenate([data[p + "_" + k] for p in panels]) for k in ("counts", "table"))
        )
        rows = base.controls["retrieval_8"]
        require(
            np.array_equal(
                counts, np.asarray([[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in rows])
            )
            and counts.sum(0).tolist() == base.counts
            and np.array_equal(base.table[:, [0, 8]], t[:, [0, 8]]),
            "Different questions or full reader",
        )
        return cls(base, t)

    def extend(self, task):
        (old,) = task.blocks
        require(len(old) == len(NAMES), "Missing earlier controls")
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
        w, labels, prior, stats = b.scores(replicates)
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

    def compare(self, inputs, forecasts):
        w, winners, values, prior = inputs
        for key, local in forecasts.items():
            ref = self.base.controls["retrieval_8"]
            require(
                [[t[k] for k in ("panel", "article", "n", "n_late", "n_hard")] for t in local]
                == [[t[k] for k in ("panel", "article", "n", "n_late", "n_hard")] for t in ref],
                "Unpaired reader",
            )
            row = transforms(local, w, ("f1", "reads"))
            optimum, a, b, share = envelope(values, row["reads"])
            i = a[0] if share[0] < 1 else b[0]
            j = b[0] if share[0] > 0 else a[0]
            old = envelope(prior[:1], row["reads"][:1])[0][0]
            require(optimum[0] >= old - 1e-12, "Incorrect fixed upper frontier")
            yield dict(
                panel=self.base.name,
                method=key,
                reads=row["reads"][0],
                left=winners[i],
                right=winners[j],
                share=share[0] if i != j else 0.0,
                old=old,
                alternative=optimum[0],
                **interval(row["f1"] - optimum),
            )

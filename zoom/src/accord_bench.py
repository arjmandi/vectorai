"""Add the terminal scoring rules to both competitive benchmarks and charge for proposals."""

from dataclasses import dataclass

import numpy as np

from .accord import CONTROL, FIXED, NAMES, PRIMARY
from .accord_fixed import DEPTH, columns
from .beacon import require
from .beacon_stats import QUALITY, interval, transforms
from .channel import unpack_policy
from .dividend_bench import FIXED as EARLY
from .menu_bound import SCALE, Problem, check
from .pledge import PRIMARY as SURPLUS
from .pledge_bench import EARLIER
from .verdict_policy import COLLECTIONS
from .yardstick_grade import exact_score

ALL = EARLY + tuple(FIXED)
RIVALS = (CONTROL, SURPLUS, "probability_50", EARLIER)


@dataclass
class Added:
    panel: object
    controls: list
    totals: np.ndarray

    @classmethod
    def from_store(cls, panel, archive):
        parts = COLLECTIONS[panel.name]
        counts, t = (
            np.concatenate([archive[p + "_" + k] for p in parts]) for k in ("counts", "table")
        )
        expected = np.asarray(
            [[r[k] for k in ("n", "n", "n_late", "n_hard")] for r in panel.controls["retrieval_8"]]
        )
        require(
            np.array_equal(counts, expected)
            and counts.sum(0).tolist() == panel.counts
            and np.array_equal(panel.table[:, [0, 8]], t[:, :2]),
            "Reference or article changed",
        )
        return cls(panel, columns(counts, t), t[:, 2:])

    def extend(self, task):
        (old,) = task.blocks
        require(len(old) == len(EARLY) and len(ALL) == len(set(ALL)) == 5961, "Missing controls")
        return Problem([list(old) + self.controls], task.budget)

    def verify(self, earlier, proof, task, record):
        tag = self.panel.name
        require(tag == proof["panel"] == record["panel"], "Mispaired fixed certificate")
        before = check(earlier, *unpack_policy(proof))
        w, mu = unpack_policy(record)
        cert = check(task, w, mu)
        require(cert.exact and before.exact and cert.high <= before.high, "Uncertified optimum")
        (mix,) = w
        n = self.panel.counts
        unit = n[0] * SCALE
        limit = dict(
            panel=tag,
            candidates=len(ALL),
            active=len(mix),
            earlier=float(before.high / unit),
            reads=float(cert.high / unit),
            reduction=float((before.high - cert.high) / unit),
            **{
                name: float(-loss / (k * SCALE))
                for name, loss, k in zip(QUALITY, cert.losses, n, strict=True)
            },
        )
        shares = [dict(panel=tag, method=ALL[k], share=float(t)) for k, t in sorted(mix.items())]
        return limit, shares

    def scores(self, previous):
        w, old, scores, _ = previous
        names, new = list(old), scores.copy()
        n = w @ np.asarray([r["n"] for r in self.panel.controls["retrieval_8"]])
        totals = exact_score(self.totals)
        info = []
        for k in range(1, 9):
            ids = np.flatnonzero(DEPTH == k)
            f1 = (w @ totals[:, ids]) / n[:, None]
            new[:, k] = np.maximum(scores[:, k], f1.max(1))
            if new[0, k] > scores[0, k]:
                names[k] = tuple(FIXED)[ids[f1[0].argmax()]]
            info.append(
                dict(
                    panel=self.panel.name,
                    depth=k,
                    old=old[k],
                    method=names[k],
                    previous=scores[0, k],
                    f1=new[0, k],
                    improved=int(np.count_nonzero(new[1:, k] > scores[1:, k] + 1e-12)),
                    draws=len(w) - 1,
                )
            )
        require(
            np.all(new >= scores) and np.array_equal(new[:, 0], scores[:, 0]),
            "Altered free or weaker control",
        )
        return (w, names, new, scores), info


def cost(section, data, w, summary):
    current = {r["method"]: r for r in summary if r["panel"] == section}
    inputs = {}
    for key in (*NAMES, *RIVALS[1:]):
        if key == EARLIER:
            r = transforms(data[key], w, ("reads",))["reads"]
            inputs[key] = r, np.zeros_like(r)
            continue
        z = transforms(data[key], w, ("reads", "proposals"))
        r, q = z["reads"], z["proposals"]
        require(
            all(0 <= t["proposals"] <= t["n"] <= t["proposals"] + t["reads"] for t in data[key]),
            "Bad proposal charge",
        )
        if key in current:
            info = current[key]
            require(
                abs(r[0] - info["reads"]) < 1e-10 and abs(q[0] * info["n"] - info["calls"]) < 1e-8,
                "Unbalanced cost",
            )
        inputs[key] = r, q
    values = []
    for key in NAMES:
        r, q = inputs[key]
        for rival in RIVALS:
            before, calls = inputs[rival]
            saving = before - r
            extra = q - calls
            # A positive net number always favors the new rule.
            net = saving - 0.05 * extra
            different = abs(extra[0]) > 1e-12
            values.append(
                dict(
                    panel=section,
                    method=key,
                    reference=rival,
                    reads=r[0],
                    calls=q[0],
                    cost=r[0] + 0.05 * q[0],
                    earlier=before[0] + 0.05 * calls[0],
                    saving=saving[0],
                    extra=extra[0],
                    break_even=saving[0] / extra[0] if different else "",
                    cheaper="below"
                    if extra[0] > 1e-12
                    else "above"
                    if extra[0] < -1e-12
                    else "independent",
                    **interval(net),
                )
            )
    require(values[0]["method"] == PRIMARY, "Primary changed")
    return values

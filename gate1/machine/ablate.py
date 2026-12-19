"""Purpose switches, record reuse and fixed-budget comparisons of four design choices."""

import numpy as np
from common import OUTPUT, save_csv

from . import held, selection, summary, writer
from .profiles import NAMES


def interval(z, w):
    return np.quantile(w @ z, [0.025, 0.975])


def switching(values, choice, w):
    rows, fees = [], []
    for family in writer.FAMILIES:
        idx = choice[family][:, :, -1]
        a = values[family]
        seq = np.arange(len(idx))
        for j, key in enumerate(NAMES):
            own = a["loss"][seq, idx[:, j], j]
            for k, actual in enumerate(NAMES):
                alt = a["loss"][seq, idx[:, k], j]
                gain = 100 * (alt - own)
                low, high = interval(gain, w)
                rows.append(
                    dict(
                        family=family,
                        requested=key,
                        written_for=actual,
                        different=int((idx[:, j] != idx[:, k]).sum()),
                        own_pct=100 * own.mean(),
                        alternate_pct=100 * alt.mean(),
                        gain_pp=gain.mean(),
                        lower=low,
                        upper=high,
                    )
                )
        bytes_all = int(a["bytes"][seq[:, None], idx].sum())
        bytes_payload = sum(
            int(a["bytes"][j, np.unique(choices)].sum()) for j, choices in enumerate(idx)
        )
        unique = np.array([len(set(row)) for row in idx])
        combined = int(a["bytes"][seq, choice[family][:, 0, 2]].sum())
        fees.append(
            dict(
                family=family,
                collections=len(idx),
                one_record_bytes=combined,
                separate_bytes=bytes_all,
                distinct_record_bytes=bytes_payload,
                mean_distinct=float(unique.mean()),
                inputs_with_one=int((unique == 1).sum()),
                inputs_with_choice=int((unique > 1).sum()),
            )
        )
    save_csv(OUTPUT / "machine-switches.csv", rows)
    save_csv(OUTPUT / "machine-reuse.csv", fees)


def levers(values, w):
    rows = []
    for f in ("ode", "direct"):
        c = writer.library(f)
        a = values[f]
        # All are improvements. Positive means lower error, higher accuracy or lower loss.
        metrics = {
            "state": -np.sqrt(a["sse"] / a["energy"]),
            "strict": a["full_strict"] / a["questions"],
            "early_strict": a["early_strict"] / a["questions"],
            "prefix_strict": a["prefix_strict"] / a["questions"],
            "facts": a["facts_correct"] / a["n"],
            "wording": a["clauses"] / a["n"],
            **{p: -a["loss"][:, :, i] for i, p in enumerate(NAMES)},
        }
        for bit, lever in enumerate(("memory", "global", "heads", "multiscale")):
            before = [i for i, d in enumerate(c) if d.rate == 4 and not d.flags & (1 << bit)]
            after = [i + (1 << bit) for i in before]
            assert len(before) == 8
            np.testing.assert_array_equal(a["bytes"][:, before], a["bytes"][:, after])
            for metric, y in metrics.items():
                pairs = 100 * (y[:, after] - y[:, before])
                gain = pairs.mean(axis=1)
                low, high = interval(gain, w)
                rows.append(
                    dict(
                        family=f,
                        lever=lever,
                        metric=metric,
                        gain_pp=gain.mean(),
                        lower=low,
                        upper=high,
                        positive_pairs=int((pairs.mean(axis=0) > 0).sum()),
                        pairs=8,
                    )
                )
    save_csv(OUTPUT / "machine-levers.csv", rows)


if __name__ == "__main__":
    held.sealed()
    arrays, groups = summary.data()
    weights = summary.weights(groups)
    switching(arrays, selection.selected(), weights)
    levers(arrays, weights)

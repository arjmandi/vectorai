"""Transfer summary, matched comparisons and cost frontiers from public article counts."""

import math
import sys
from collections import Counter

import numpy as np

from src.elm import REFERENCE, board, reached
from src.elm_store import records, save_table, selection
from src.vantage_data import require
from src.vantage_vote import GROUP
from src.velocity_store import check_seals

from .vantage_report import bands, fastest, paired, ratio

DRAWS = 10000
SEED = 201259
TIMES = ("writer", "reader", "total")
VARIABLES = (
    "n",
    "difficult",
    "correct",
    "hard",
    "calls",
    "length",
    "tokens",
    "blocks",
    "extra_kv",
    "pairs",
    "probes",
    "head",
    "macs",
    "storage",
    *TIMES,
)


def pairs(names, chosen):
    full, same = board(chosen)
    require(names == full)
    return dict(
        vote=names.index(REFERENCE),
        full=names.index("tile"),
        primary=names.index(chosen[0]),
        cross=names.index(same[4]),
    )


def unpack(rows, names, chosen):
    ref = pairs(names, chosen)
    blocks = {}
    for r in rows:
        k = r["method"]
        line = blocks.setdefault(int(r["article"]), {})
        require(k in names and k not in line)
        line[k] = r
    require(sorted(blocks) == list(range(1, 1 + len(blocks))))
    grid = []
    sources = []
    for i in sorted(blocks):
        v = blocks[i]
        require(set(v) == set(names) and len({r["source"] for r in v.values()}) == 1)
        sources.append(v[names[0]]["source"])
        grid.append([v[name] for name in names])
    out = {}
    tags = tuple(
        f"{tag}_{k}"
        for tag in ref
        for k in ("same", "fixed", "lost", "same_hard", "hard_fixed", "hard_lost")
    )
    for k in (*VARIABLES, *tags):
        typ = float if k in TIMES else int
        z = np.array([[typ(r[k]) for r in row] for row in grid])
        require(z.ndim == 2 and np.isfinite(z).all() and (z >= 0).all(), k)
        out[k] = z
    for k in ("n", "difficult", "length", "tokens", "calls"):
        require((out[k] == out[k][:, :1]).all())
    n, d = out["n"], out["difficult"]
    require(
        (n > 0).all()
        and (d <= n).all()
        and (out["length"] > 0).all()
        and (out["tokens"] >= n).all()
    )
    require(
        (out["hard"] <= d).all()
        and (out["correct"] >= out["hard"]).all()
        and (out["correct"] - out["hard"] <= n - d).all()
    )
    require(
        (out["reader"] > 0).all()
        and (out["writer"] > 0).all()
        and (out["total"] == out["reader"] + out["writer"]).all()
    )
    require((out["macs"] > 0).all() and (out["calls"] == (n + GROUP - 1) // GROUP).all())
    for i, k in enumerate(names):
        same = [j for j, t in enumerate(names) if reached(k) == reached(t)]
        require((out["writer"][:, same] == out["writer"][:, i : i + 1]).all())
        require((out["storage"][:, i] == 4096 * reached(k) * out["length"][:, i]).all())
    for tag, i in ref.items():
        for k, size, ident, prefix in (
            ("correct", n, "same", ""),
            ("hard", d, "same_hard", "hard_"),
        ):
            fixed = out[f"{tag}_{prefix}fixed"]
            lost = out[f"{tag}_{prefix}lost"]
            same = out[f"{tag}_{ident}"]
            require((out[k] == out[k][:, i : i + 1] + fixed - lost).all())
            require((same + fixed + lost <= size).all() and (same[:, i] == size[:, i]).all())
        require((out[f"{tag}_same"] >= out[f"{tag}_same_hard"]).all())
    return out, np.array(sources)


def passes(a, ref):
    def against(j):
        return (
            ((a["correct"] - a["correct"][:, j : j + 1]) * 100 >= -a["n"])
            & ((a["hard"] - a["hard"][:, j : j + 1]) * 100 >= -a["difficult"])
            & (a["difficult"] > 0)
        )

    full = against(ref["full"])
    vote = against(ref["vote"])
    return dict(sample_full=full, sample_vote=vote, sample_joint=full & vote)


def summary(x, sources, names, chosen):
    ref = pairs(names, chosen)
    _, matched = board(chosen)
    for source in ["all", *sorted(set(sources))]:
        idx = sources == source if source != "all" else np.full(len(sources), True)
        a = {k: z[idx].sum(0, keepdims=True) for k, z in x.items()}
        ok = passes(a, ref)
        for j, k in enumerate(names):
            r = {f: z[0, j].item() for f, z in a.items()}
            h = r["difficult"]
            yield dict(
                source=source,
                method=k,
                selected=int(k in chosen),
                matched=int(k in matched),
                articles=int(idx.sum()),
                **r,
                accuracy=r["correct"] / r["n"],
                hard_acc=r["hard"] / h if h else None,
                vote_ratio=a["reader"][0, ref["vote"]] / r["reader"],
                full_ratio=a["reader"][0, ref["full"]] / r["reader"],
                vote_total=a["total"][0, ref["vote"]] / r["total"],
                vote_macs=a["macs"][0, ref["vote"]] / r["macs"],
                **{f: int(z[0, j]) for f, z in ok.items()},
            )


def differences(a, j, r):
    out = {}
    for k, n in (("correct", "n"), ("hard", "difficult")):
        out.update(bands(k, ratio(a[k][:, j] - a[k][:, r], a[n][:, r])))
    for k in ("reader", "total", "macs", "storage"):
        out.update(bands(k, a[k][:, r] / a[k][:, j]))
    return out


def evaluate(x, names, chosen, draws=DRAWS):
    ref = pairs(names, chosen)
    n = len(x["n"])
    indices = np.random.default_rng(SEED).integers(0, n, (draws, n))
    a = paired(
        {
            k: x[k]
            for k in ("n", "difficult", "correct", "hard", "reader", "total", "macs", "storage")
        },
        np.vstack([np.arange(n), indices]),
    )
    flags = passes(a, ref)
    for j, k in enumerate(names):
        info = dict(method=k, primary=int(k == chosen[0]), seed=SEED, draws=draws)
        lower = {}
        for tag, i in ref.items():
            v = differences(a, j, i)
            lower[tag] = all(
                v["valid_" + m] == draws and v["lo_" + m] >= -0.01 for m in ("correct", "hard")
            )
            yield (
                "effects",
                dict(**info, reference=tag, control=names[i], lower_quality=int(lower[tag]), **v),
            )
        for goal, good in flags.items():
            safe = (
                lower["full"]
                if goal == "sample_full"
                else lower["vote"]
                if goal == "sample_vote"
                else lower["full"] and lower["vote"]
            )
            for price in ("reader", "total", "macs"):
                scope = np.ones(len(names), bool)
                pick, rate = fastest(a, good, j, scope, price)
                estimate = bands("ratio", rate)
                point = bool(good[0, j] and rate[0] >= 2.0)
                enough = (
                    point
                    and safe
                    and estimate["valid_ratio"] == draws
                    and estimate["lo_ratio"] >= 2
                )
                t = dict(**info, goal=goal, price=price)
                yield (
                    "challenge",
                    dict(
                        **t,
                        pass_quality=int(good[0, j]),
                        pass_draws=int(good[1:, j].sum()),
                        lower_quality=int(safe),
                        other=names[pick[0]] if pick[0] >= 0 else None,
                        **estimate,
                        twice=int(point),
                        supported=int(enough),
                    ),
                )
                c = Counter(pick[1:].tolist())
                for i in sorted(c):
                    yield "winners", dict(**t, winner=names[i] if i >= 0 else None, count=c[i])


def interval(debt, gain):
    """Integer t >= 1 admitting t * gain >= debt."""
    if gain > 0:
        return "from", max(1, math.ceil(debt / gain))
    if gain == 0:
        return ("from", 1) if debt <= 0 else ("never", None)
    stop = math.floor(debt / gain)
    return ("through", stop) if stop >= 1 else ("never", None)


def crossover(x, names, chosen):
    w = x["writer"].sum(0)
    r = x["reader"].sum(0)
    j = names.index(chosen[0])
    for i, k in enumerate(names):
        if i == j:
            continue
        for factor in (1, 2):
            debt = factor * w[j] - w[i]
            gain = r[i] - factor * r[j]
            region, cut = interval(debt, gain)
            yield dict(
                method=names[j],
                control=k,
                factor=factor,
                region=region,
                sets=cut,
                preparation=debt,
                per_repeat=gain,
                once=(w[i] + r[i]) / (w[j] + r[j]),
                ten=(w[i] + 10 * r[i]) / (w[j] + 10 * r[j]),
                limit=r[i] / r[j],
            )


def run(verify):
    check_seals(
        "ELM-PLAN",
        "ELM-CORE",
        "ELM-SCREEN-CHOICES",
        "ELM-CONFIRM-CHOICES",
        "ELM-TRANSFER",
        "ELM-TRANSFER-GRADES",
        "ELM-REPORT-CODE",
        "VANTAGE-REPORT-CODE",
    )
    chosen = selection("confirm")
    names, _ = board(chosen)
    x, sources = unpack(records("transfer_books"), names, chosen)
    require(len(sources) == 31 and x["n"][:, 0].sum() == 509)
    receipts = records("transfer_receipts")
    require(len(receipts) == 31)
    for i, r in enumerate(receipts):
        require(int(r["n"]) == x["n"][i, 0] and int(r["calls"]) == x["calls"][i].sum())
        require(int(r["isolation"]) == len(names) and int(r["ask"]) == x["tokens"][i, 0])
        require(int(r["common"]) == x["length"][i, 0] * 2048 * (20 + 24 + 28))
        require(float(r["wall"]) >= sum(x["reader"][i]))
    for phase in ("screen", "confirm"):
        rows = records(phase + "_all")
        require(
            [r["method"] for r in rows if int(r["selected"])]
            and {r["method"] for r in rows if int(r["selected"])} == set(selection(phase))
        )
    out = dict(
        summary=list(summary(x, sources, names, chosen)),
        crossover=list(crossover(x, names, chosen)),
    )
    for k, r in evaluate(x, names, chosen):
        out.setdefault(k, []).append(r)
    for k, rows in out.items():
        save_table(k, rows, verify)
        print(k, len(rows))


if __name__ == "__main__":
    require(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")

"""Minimum mean paid work of a question-independent mixture. Certify the sample means."""

from .beacon import require
from .beacon_stats import QUALITY
from .channel import pack_policy, unpack_policy
from .crossing import DEPTH
from .menu_bound import SCALE, Problem, check
from .verdict_policy import COLLECTIONS, DYNAMIC, NEW, ORDER, PANELS

SETS = {"original": DEPTH, "extended": (*DEPTH, *NEW), "adaptive_count": (*DEPTH, *NEW, *DYNAMIC)}


def problem(record):
    keys = SETS[record["set"]]
    require(tuple(record["names"]) == keys and record["scale"] == SCALE, "Wrong fixed competitors")
    d = record["denominators"]
    count = sum(PANELS[k] for k in COLLECTIONS[record["panel"]])
    require(
        len(d) == 4 and d[0] == d[1] == count and all(type(x) is int and 0 < x <= count for x in d),
        "Bad denominators",
    )
    rows = record["columns"]
    require(len(rows) == len(keys), "Partial menu")
    for name, v in zip(keys, rows, strict=True):
        k = int(name[-1])
        require(
            len(v) == 5
            and all(type(x) is int for x in v)
            and v[0] == k * count * SCALE
            and all(abs(x) <= SCALE * z for x, z in zip(v[1:], d, strict=True)),
            "Wrong work or quality",
        )
        if k in (0, 8):
            ref = ("utility_" if (name in DYNAMIC or name in NEW) else "") + f"retrieval_{k}"
            require(rows[keys.index(ref)] == v, "Inconsistent common endpoint")
    require(not any(rows[keys.index("retrieval_8")][1:]), "Incorrect full reference")
    return Problem([rows], tuple(x * SCALE // 100 for x in d))


def proof(panel, tag, denom, columns):
    from .channel_polish import optimize
    from .menu_search import solve

    names = SETS[tag]
    d = [sum(denom[k][i] for k in COLLECTIONS[panel]) for i in range(4)]
    values = [
        [sum(columns[k][name][i] for k in COLLECTIONS[panel]) for i in range(5)] for name in names
    ]
    record = dict(
        panel=panel, set=tag, scale=SCALE, denominators=d, names=list(names), columns=values
    )
    p = problem(record)
    result, weights, prices = solve(p, names.index("retrieval_8"))
    if not result.exact:
        result, weights, prices, _ = optimize(p, weights)
    record.update(pack_policy(weights, prices))
    return record


def audit(record, articles):
    p = problem(record)
    actions, prices = unpack_policy(record)
    witness = check(p, actions, prices)
    require(witness.exact, "Nonzero gap in minimum mixture")
    d = record["denominators"]
    panel = record["panel"]
    names = record["names"]
    for name, c in zip(names, record["columns"], strict=True):
        a = [r for r in articles[name] if r["panel"] in COLLECTIONS[panel]]
        require(
            name in ORDER
            and sum(t["n"] for t in a) == d[0]
            and sum(t["n_late"] for t in a) == d[2]
            and sum(t["n_hard"] for t in a) == d[3]
            and int(sum(t["reads"] for t in a)) * SCALE == c[0],
            "Wrong control data",
        )
        for key, x in zip(QUALITY, c[1:], strict=True):
            require(abs(x / SCALE + sum(t[key] for t in a)) < 1e-8, "Article totals disagree")
    (mix,) = actions
    result = dict(
        panel=panel,
        set=record["set"],
        choices=len(names),
        active=len(mix),
        reads=float(witness.high / (d[0] * SCALE)),
        **{k: float(-x / (SCALE * z)) for k, x, z in zip(QUALITY, witness.losses, d, strict=True)},
    )
    return result, [
        dict(panel=panel, set=record["set"], name=names[i], share=float(v))
        for i, v in sorted(mix.items())
    ]


def validate(proofs, articles):
    require(
        [(r["panel"], r["set"]) for r in proofs] == [(p, s) for p in COLLECTIONS for s in SETS],
        "Incomplete bound table",
    )
    limits = []
    shares = []
    for record in proofs:
        row, active = audit(record, articles)
        if row["set"] != "original":
            require(row["reads"] <= limits[-1]["reads"], "Richer menu raised minimum")
        limits.append(row)
        shares.extend(active)
    return dict(limits=limits, shares=shares)

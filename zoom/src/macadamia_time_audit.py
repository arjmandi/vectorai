"""Independent accounting and verification after the 31 services finish."""

import numpy as np

from .cashew import bill
from .cashew_audit import inspect
from .guten import check
from .macadamia_audit import validate as fixed
from .macadamia_time import PROGRAMS, archive, order, report
from .queue_receipts import CLOCKS, readset, verify
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

COSTS = (
    "outer",
    "inner",
    "outer_setup",
    "outer_service",
    "setup",
    "internal",
    "calls",
    "active",
    "padded",
    "proposals",
    "index_bytes",
    "context_bytes",
)
FIELDS = dict(
    legacy=CLOCKS,
    fixed=("search", "proposal", "full", "closing"),
    adaptive=("search", "proposal", "paid", "queue", "formatting"),
)


def close(x, y):
    check(abs(x - y) <= 1e-8 * max(1.0, abs(y)))


def clocks(r, t, n, docs):
    check((r["policy"], r["family"], r["mode"], r["index"]) == (t.key, t.family, t.mode, t.index))
    check((int(r["n"]), int(r["docs"])) == (n, docs))
    x = {k: float(r[k]) for k in (*COSTS, "reopen", "build", "tokens")}
    check(all(np.isfinite(v) and v >= 0 for v in x.values()))
    close(x["outer"], x["outer_setup"] + x["outer_service"])
    close(x["inner"], x["setup"] + x["internal"])
    close(x["setup"], x["build"] + x["reopen"])
    check(0 < x["internal"] <= x["outer_service"] and 0 < x["setup"] <= x["outer_setup"])
    check(x["outer"] >= x["inner"] and 0 <= x["calls"] <= 8 * n)
    check(x["calls"] <= x["active"] <= x["padded"] <= 384 * x["calls"])
    check(0 <= x["proposals"] <= n and 0 <= x["context_bytes"] < x["index_bytes"])
    if t.index == "eager":
        check(1 <= x["context_bytes"] - bill(int(x["tokens"]), docs) <= 1024)
    else:
        check(x["context_bytes"] == 0)
    return x


def legacy(z, t, m):
    v = z.copy()
    if "paid" in z:
        mask = readset(z["trace"])
        score = z["paid"].copy()
        check((score[~mask] == 0).all() and (score[:, :, 6][mask] > 0).all())
        score[~mask] = np.nan
        v["paid"] = score
    verify(t.name, v, m)


def tags(z):
    return z.get("tags", z.get("response"))


def visible(z, docs, n):
    ids = z["ids"]
    check(ids.shape == (n, 8) and ids.min() >= 0 and ids.max() < len(docs))
    check((np.diff(np.sort(ids, axis=1), axis=1) > 0).all())
    q = tags(z)
    check(q.shape == (n, 6) and q.dtype.kind in "iu")
    check(
        (q[:, 5] >= 0).all()
        and (q[:, 5] < 8).all()
        and np.array_equal(q[:, 0], ids[np.arange(n), q[:, 5]])
    )
    words = []
    for j, a, b, r, c, _ in q:
        check(0 <= a < b <= len(docs[j]) and 0 <= r <= 8 and r <= c <= r * 384)
        text = docs[j][a:b]
        check(text and text.strip() == text)
        words.append(text)
    return words


def receipt(z, t, docs, asks, tokenize, m):
    check(all(np.isfinite(v).all() for v in z.values()))
    words = visible(z, docs, len(asks))
    a = report(t, z, m)
    check(a["n"] == len(asks))
    close(sum(float(m[k]) for k in FIELDS[t.family]), a["internal"])
    if t.family == "fixed":
        full, compact = fixed(z, t.name, docs)
        check((a["calls"], a["proposals"]) == (full, compact))
    if t.family == "adaptive":
        v = inspect(z, docs, asks, tokenize, t.limit(len(asks)))
        check(v["reads"] == a["calls"] and v["paid_pieces"] == a["active"])
        check(
            v["rounds"] == m["rounds"]
            and m["budget"] == t.limit(len(asks))
            and a["proposals"] == len(asks)
        )
    if t.family == "legacy":
        legacy(z, t, m)
    return a, words


def difference(t, row, other, u, v, x, y):
    a = tags(u)
    b = tags(v)
    check(a.shape == b.shape and set(u) == set(v) and len(x) == len(y) == len(a))

    def drift(k):
        return int(np.any(k, axis=1).sum())

    return dict(
        policy=t.key,
        n=len(a),
        ids=drift(u["ids"] != v["ids"]),
        source=int((a[:, 0] != b[:, 0]).sum()),
        address=drift(a[:, :3] != b[:, :3]),
        text=sum(one != two for one, two in zip(x, y, strict=True)),
        calls=int((a[:, 3] != b[:, 3]).sum()),
        active=int((a[:, 4] != b[:, 4]).sum()),
        rank=int((a[:, 5] != b[:, 5]).sum()),
        arrays=sum(not np.array_equal(u[k], v[k]) for k in u),
        delta_padded=int(other["padded"]) - int(row["padded"]),
        delta_index=int(other["index_bytes"]) - int(row["index_bytes"]),
        first=float(row["outer"]),
        second=float(other["outer"]),
    )


def number(s):
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def inventory(stage, docs, asks, pilot):
    check(stage in ("pilot", "check"))
    check_seals(
        "MACADAMIA-TIME-PLAN",
        "MACADAMIA-TIME-CORE",
        "MACADAMIA-TIME-CODE",
        "MACADAMIA-TIME-" + stage.upper(),
    )
    root = f"macadamia_{stage}_time_"
    (setup,) = table(root + "setup")
    check(all(float(setup[k]) > 0 for k in ("assets", "legacy", "warm", "measurement", "peak")))
    warm = table(root + "warm")
    runs = table(root + "runs")
    check(len(warm) == len(PROGRAMS) == 31 and len(runs) == 62)
    for j, (r, t) in enumerate(zip(warm, order(0), strict=True), 1):
        check((int(r["rep"]), int(r["slot"])) == (0, j))
        clocks(r, t, len(pilot[1]), len(pilot[0]))
    check(float(setup["warm"]) >= sum(float(r["outer"]) for r in warm))
    check(float(setup["measurement"]) >= sum(float(r["outer"]) for r in runs))
    lookup = {}
    sizes = {}
    for i, r in enumerate(runs):
        rep = i // 31 + 1
        slot = i % 31 + 1
        t = order(rep)[slot - 1]
        check((int(r["rep"]), int(r["slot"])) == (rep, slot))
        clocks(r, t, len(asks), len(docs))
        sizes.setdefault(t.index, set()).add(
            tuple(int(r[k]) for k in ("tokens", "index_bytes", "context_bytes"))
        )
        lookup[rep, t] = r, {}
    check(set(sizes) == {"eager", "plain", "direct", "single"})
    check(all(len(x) == 1 for x in sizes.values()))
    check(len(set(next(iter(x))[0] for x in sizes.values())) == 1)
    for d in table(root + "details"):
        rep = int(d["rep"])
        t = order(rep)[int(d["slot"]) - 1]
        r, m = lookup[rep, t]
        check(r["policy"] == d["policy"] and d["metric"] not in m)
        m[d["metric"]] = number(d["value"])
    return lookup


def read(stage, t, rep, r):
    f = archive(stage, rep, t)
    check(digest(f) == r["sha"] and f.stat().st_size == int(r["bytes"]))
    with np.load(f) as a:
        return dict(a)


def review(stage, data, tokenize, pilot):
    docs, asks = data
    rows = inventory(stage, docs, asks, pilot)
    audit = []
    repeats = []
    points = []
    for t in PROGRAMS:
        v = []
        replies = []
        for rep in (1, 2):
            r, m = rows[rep, t]
            z = read(stage, t, rep, r)
            info, w = receipt(z, t, docs, asks, tokenize, m)
            for k, value in info.items():
                close(float(r[k]), float(value))
            audit.append(
                dict(
                    rep=rep,
                    slot=int(r["slot"]),
                    policy=t.key,
                    verified=len(w),
                    characters=sum(map(len, w)),
                    **info,
                )
            )
            v.append(z)
            replies.append(w)
        repeats.append(difference(t, rows[1, t][0], rows[2, t][0], *v, *replies))
        points.append(np.stack([tags(z) for z in v]))
    return rows, np.stack(points), audit, repeats

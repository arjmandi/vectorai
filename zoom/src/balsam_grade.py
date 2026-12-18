"""Separate changes in the first fit from later changes in the observations."""

import numpy as np

from .balsam import LEVELS, MODES, SCENARIOS, families
from .clover_compare import weights
from .edelweiss import integer, response
from .edelweiss_counts import RESPONSE, TALLY, certify, markers
from .guten import check
from .hibiscus_fit import menu
from .lilac import structure
from .lilac_grade import DRAWS, SEED, normalized
from .myrtle import labels

METRICS = ("available", "individual", "quartets", "scope", "required")
CONTROL = ("omit", "recent", "refit", "direct")
STATUS = (
    "correct",
    "no_flip_positive",
    "no_flip_negative",
    "no_flip_tie",
    "no_flip_unsupported",
    "wrong_flip",
    "positive",
    "negative",
    "tie",
    "unsupported",
)
CHOICES = ("yes", "no", "unknown", "outside")
TRANSITIONS = tuple(a + "_to_" + b for a in CHOICES for b in CHOICES)
CROSSES = ("neither", "history_only", "comparison_only", "both")


def tally(raw, test, picks):
    q = structure(raw)
    owner = {k: i for i, k in enumerate(dict.fromkeys(t[0] for t in q))}
    truth = labels(raw)
    h = test[:, 1:] == truth[:, None, None, None]
    ix = [int(r["index"]) for r in picks]
    n = len(owner)
    result = np.zeros((n, len(METRICS), len(MODES), 87, 3), "i")
    total = np.zeros((n, len(METRICS)), "i")
    x = np.zeros((len(METRICS), len(ix), len(CONTROL), 3, 4), "i")

    def add(pid, key, mask):
        g = owner[pid]
        j = METRICS.index(key)
        total[g, j] += 1
        result[g, j] += mask.transpose(1, 2, 0)
        a = mask[:, 0, ix].T[:, None, :]
        b = np.concatenate(
            [
                mask[:, 1:, ix].transpose(2, 1, 0),
                np.broadcast_to(mask[:, 3, ix[1]], (len(ix), 1, 3)),
            ],
            axis=1,
        )
        x[j] += np.eye(4, dtype="i")[a + 2 * b]

    for (pid, _), g in q.items():
        members = list(g.values())
        whole = h[members].all(0)
        add(pid, "available", whole)
        for i in members:
            add(pid, "individual", h[i])
        if len(g) == 4:
            add(pid, "quartets", whole)
        if 0 in g and 2 in g:
            a, b = g[0], g[2]
            pair = h[a] & h[b]
            add(pid, "scope", pair)
            if normalized(raw[a]["label"]) != normalized(raw[b]["label"]):
                add(pid, "required", pair)
    check((result <= total[:, :, None, None, None]).all() and total.max() < 32768)
    check(np.array_equal(result[:, :, 0, :, 0], result[:, :, 1, :, 0]))
    check(np.array_equal(result[:, :, 0, :, :2], result[:, :, 2, :, :2]))
    check((x.sum(-1) == total.sum(0)[:, None, None, None]).all())
    return dict(count=total.astype("u2"), hits=result.astype("u2"), cross=x)


def transitions(raw, z):
    y = labels(raw)
    out = np.zeros((len(TRANSITIONS), len(STATUS)), "i")
    word, _ = integer(z[:, 3])
    guess = z[:, 3].argmax(1)
    for g in structure(raw).values():
        if 0 not in g or 2 not in g:
            continue
        i, j = g[0], g[2]
        if normalized(raw[i]["label"]) == normalized(raw[j]["label"]):
            continue
        a, b = map(int, [y[i], y[j]])
        k = TRANSITIONS.index(CHOICES[a] + "_to_" + CHOICES[b])
        if min(a, b) < 0:
            s = 3
        else:
            t = response(word[i], word[j], a, b)
            s = 0 if t > 0 else 1 if t < 0 else 2
        ok = guess[i] == a and guess[j] == b
        flip = guess[i] != guess[j]
        check(not ok or (flip and s == 0))
        out[k, 0 if ok else 5 if flip else 1 + s] += 1
        out[k, 6 + s] += 1
    check((out[:, :6].sum(1) == out[:, 6:].sum(1)).all())
    return out


def capture(raw, data, picks):
    d = tally(raw, data["votes"], picks)
    all_scores = [data["z"][:, :, j] for j in range(len(MODES))]
    markers0 = [markers(raw, v) for v in all_scores]
    d["blocks"], d["edits"] = [np.stack(a, axis=1) for a in zip(*markers0, strict=True)]
    d["transitions"] = np.stack([transitions(raw, v) for v in all_scores])
    return d


def verify(d, prior, picks):
    n = d["count"]
    r = d["hits"]
    check(n.sum(0).tolist() == [2057, 7240, 1402, 1568, 1107])
    h = prior["values"][:, 1:]
    v, t, _ = families()
    for step, ids in ((0, v), (3, t)):
        for i, j in enumerate((2, 0, 3, 5)):
            check(np.array_equal(r[:, i, step], h[:, :, ids, j].transpose(0, 2, 1)))
    b, x = d["blocks"], d["edits"]
    certify(b, x)
    q = int(picks[0]["index"])
    check(np.array_equal(r[:, 0, :, q], b[:, :, 0, 1:4, 1]))
    check(np.array_equal(r[:, 4, :, q], x[:, :, 1, 1, 1:, 1]))
    for k, j in enumerate(
        (
            "correct",
            "miss_positive",
            "miss_reversed",
            "miss_tied",
            "miss_unsupported",
            None,
            "positive",
            "reversed",
            "tied",
            "unsupported",
        )
    ):
        if j is not None:
            check(
                np.array_equal(
                    d["transitions"][:, :, k].sum(1), x[:, :, 1, 1, 3, RESPONSE.index(j)].sum(0)
                )
            )
    check((d["transitions"][:, :, :6].sum((1, 2)) == 1107).all())


def results(d, picks, draws=DRAWS):
    n = d["count"]
    hits = d["hits"]
    w = weights(len(n), draws)
    ii = [int(r["index"]) for r in picks]
    v, t, direct = families()
    items = menu()
    out = []
    full = []
    tables = []
    for h, key in enumerate(METRICS):
        count = n[:, h]
        den = (w @ count.astype("f")).astype("d")
        check(count.max() * len(count) < 2**24 and den.min() > 0)
        r = hits[:, h]
        sum0 = r.sum(0).astype("i")
        for a, b in enumerate(v):
            for j, k in enumerate(LEVELS):
                full.append(
                    dict(
                        metric=key,
                        width=k,
                        history=items[b].tag,
                        current=items[t[a]].tag,
                        direct=int(a in direct),
                        n=int(count.sum()),
                        **dict(zip(MODES, map(int, sum0[:, a, j]), strict=True)),
                    )
                )
        z = (w @ r.reshape(len(n), -1).astype("f")).reshape(len(w), *r.shape[1:]).astype("d")
        z *= 100 / den[:, None, None, None]

        def emit(scenario, control, a, b, key=key, count=count):
            g = a - b
            for j, k in enumerate([*LEVELS, "mean"]):
                delta = g[:, j] if j < 3 else g.mean(1)
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                out.append(
                    dict(
                        metric=key,
                        target=scenario,
                        against=control,
                        width=k,
                        n=int(count.sum()),
                        passages=len(n),
                        history=a[0, j] if j < 3 else a[0].mean(),
                        control=b[0, j] if j < 3 else b[0].mean(),
                        delta=delta[0],
                        low=lo,
                        high=hi,
                        draws=draws,
                        seed=SEED,
                    )
                )

        for a, (scenario, i) in enumerate(zip(SCENARIOS, ii, strict=True)):
            left = z[:, 0, i]
            for j, c in enumerate(CONTROL):
                step, b = (3, ii[1]) if c == "direct" else (j + 1, i)
                emit(scenario, c, left, z[:, step, b])
                for s, k in enumerate(LEVELS):
                    total = d["cross"][h, a, j, s]
                    check(total.sum() == count.sum())
                    check(
                        total[1] + total[3] == sum0[0, i, s]
                        and total[2] + total[3] == sum0[step, b, s]
                    )
                    tables.append(
                        dict(
                            metric=key,
                            target=scenario,
                            against=c,
                            width=k,
                            n=int(total.sum()),
                            **dict(zip(CROSSES, map(int, total), strict=True)),
                        )
                    )
        emit("envelope", "direct", z[:, 0, direct].max(1), z[:, 3, direct].max(1))
    return out, full, tables


def effects(d, draws=DRAWS):
    rows = []
    w = weights(len(d["count"]), draws)
    for key, v, fields, metric in (
        ("all", d["blocks"][:, :, 0], TALLY, "can"),
        ("required", d["edits"][:, :, 1, 1], RESPONSE, "positive"),
    ):
        n = v[:, 0, 0, 0]
        den = w @ n.astype("f")
        widths = (*LEVELS, "shared") if key == "all" else LEVELS
        for kind in ("correct", metric):
            a = v[:, :, 1:, fields.index(kind)]
            y = (w @ a.reshape(len(a), -1).astype("f")).reshape(len(w), 4, len(widths)).astype("d")
            y *= 100 / den[:, None, None]
            for i, control in enumerate(MODES[1:], 1):
                for j, k in enumerate(widths):
                    b = y[:, 0, j] - y[:, i, j]
                    lo, hi = np.quantile(b[1:], [0.025, 0.975])
                    rows.append(
                        dict(
                            group=key,
                            outcome=kind,
                            width=k,
                            against=control,
                            n=int(n.sum()),
                            history=int(a[:, 0, j].sum()),
                            comparison=int(a[:, i, j].sum()),
                            delta=b[0],
                            low=lo,
                            high=hi,
                            draws=draws,
                            seed=SEED,
                        )
                    )
    return rows

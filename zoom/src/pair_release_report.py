"""Distinguish the paper, its published indices, the transferred reader and live clocks."""

import numpy as np

from .pair_release import COMPARE, PRIMARY, RELEASE, REPS, check_pair, read, require

ORACLE = ("any_local", "any_local_or_shortlist")
LEVELS = ("exact", "set_f1")


def paired(x, groups, seed, reps=REPS):
    """Resample cluster labels and include all rows of a selected cluster."""
    require(x.ndim == 2 and len(x) == len(groups) > 0 and np.isfinite(x).all())
    _, idx, count = np.unique(groups, return_counts=True, return_inverse=True)
    data = np.zeros((len(count), x.shape[1]))
    np.add.at(data, idx, x)
    result = np.empty((reps + 1, x.shape[1]))
    result[0] = x.mean(0)
    rng = np.random.default_rng(seed)
    n = len(count)
    # Exact pairs reduce to a small set of repeated score patterns. Sampling
    # their multiplicities is identical in law to sampling group indices.
    patterns, frequency = np.unique(np.column_stack((count, data)), axis=0, return_counts=True)
    for i in range(0, reps, 250):
        amount = min(250, reps - i)
        votes = rng.multinomial(n, frequency / n, size=amount)
        means = votes @ patterns
        result[i + 1 : i + 1 + amount] = means[:, 1:] / means[:, :1]
    require(np.isfinite(result).all())
    return result


def limits(x):
    require(len(x) == REPS + 1)
    lo, hi = np.quantile(x[1:], [0.025, 0.975])
    return x[0], lo, hi


def fetch(a, name):
    source = "test" if name == "live" else name
    select = a["test_live_seq"].astype(int) if name == "live" else slice(None)
    y = a[source + "_correct"][:, select]
    base = a[source + "_initial"][select]
    entry = a[source + "_which"][select]
    group = a[source + "_cluster"][select]
    e = a[source + "_choice"][:, select]
    options = list(a["methods"]) + [RELEASE]
    require(y.shape == (82, len(base)) and y.shape == e.shape and len(set(options)) == 82)
    require(((0 <= y) & (y <= 2)).all() and (base <= 2).all() and (entry <= 3).all())
    require(len(group) == len(base) and len(group) == dict(test=7405, musique=1252, live=768)[name])
    data = {w: y[i] for i, w in enumerate(options)}
    codes = {w: e[i] for i, w in enumerate(options)}
    data["any_local"] = y[:-1].max(0)
    data["any_local_or_shortlist"] = np.maximum(data["any_local"], base)
    for k in options:
        equal = codes[k] == codes[PRIMARY]
        require(np.array_equal(data[k][equal], data[PRIMARY][equal]))
    require((data["any_local"] >= data[PRIMARY]).all())
    return data, codes, base, entry, group


def title_scores(a):
    rows = a["musique_whole"].astype(int)
    require(rows.shape == (2417, 6))
    size, hits, gold, pred, common, dup = rows.T
    require(np.all((hits <= size) & (common <= pred) & (common <= gold)))
    require(np.array_equal(hits[size == 2], a["musique_correct"][-1]))
    for k in (0, 2, 3, 4):
        sel = size == k if k else np.ones(len(rows), bool)
        require(sel.sum() == {0: 2417, 2: 1252, 3: 760, 4: 405}[k])
        exact = hits[sel] == size[sel]
        other = (common[sel] == gold[sel]) & (common[sel] == pred[sel])
        yield dict(
            panel="musique",
            hops=k if k else "all",
            n=sel.sum(),
            correct=exact.sum(),
            em=100 * exact.mean(),
            f1=100 * (hits[sel] / size[sel]).mean(),
            duplicate_titles=dup[sel].sum(),
            repeated_reference=(gold[sel] < size[sel]).sum(),
            title_correct=other.sum(),
            title_f1=200 * (common[sel] / (gold[sel] + pred[sel])).mean(),
            changed=(exact != other).sum(),
        )
    y = a["test_correct"][-1]
    yield dict(
        panel="hotpot",
        hops=2,
        n=len(y),
        correct=(y == 2).sum(),
        em=100 * (y == 2).mean(),
        f1=50 * y.mean(),
        duplicate_titles=0,
        repeated_reference=0,
        title_correct=(y == 2).sum(),
        title_f1=50 * y.mean(),
        changed=0,
    )


def figures():
    for paper, em, f1 in (
        ("Beam_1", 9729, 9855),
        ("Beam_2", 9752, 9868),
        ("GenDec_SPR", 9753, 9878),
        ("GenDec_Beam", 9802, 9917),
    ):
        yield dict(source=paper, **check_pair(7405, em, f1))


def rosters(a):
    for name in ("test", "musique", "live"):
        d, c, b, e, g = fetch(a, name)
        n = a["test_candidates"][a["test_live_seq"]] if name == "live" else a[name + "_candidates"]
        keep = c["beam2"] == c[RELEASE]
        yield dict(
            panel=name,
            n=len(b),
            distinct=len(set(g)),
            min_candidates=n.min(),
            max_candidates=n.max(),
            outside=(b != 2).sum(),
            early=np.isin(e, (1, 2)).sum(),
            author_local_same=keep.sum(),
            author_primary_same=(c[PRIMARY] == c[RELEASE]).sum(),
            shared_train_hash=a["test_train_shared"].sum() if name == "test" else "",
            author_local_both=(keep & (d[RELEASE] == 2)).sum(),
        )


def accuracy(a):
    for name in ("test", "musique", "live"):
        data, code, b, stage, _ = fetch(a, name)
        for k, r in data.items():
            same = code[k] == code[RELEASE] if k in code else None
            yield dict(
                panel=name,
                method=k,
                n=len(b),
                correct=(r == 2).sum(),
                exact=100 * (r == 2).mean(),
                one=(r == 1).sum(),
                zero=(r == 0).sum(),
                set_f1=50 * r.mean(),
                same=same.sum() if same is not None else "",
                inside_correct=((r == 2) & (b == 2)).sum(),
                outside_correct=((r == 2) & (b < 2)).sum(),
            )


def views(a, name, b):
    yield "all", np.ones(len(b), bool)
    yield "inside", b == 2
    yield "outside", b < 2
    if name == "test":
        yield "bridge", a["test_category"] == 0
        yield "comparison", a["test_category"] == 1


def panels(a):
    for h, name in enumerate(("test", "musique", "live")):
        d, codes, b, stage, g = fetch(a, name)
        subjects = (
            [(PRIMARY, k) for k in COMPARE]
            + [(k, RELEASE) for k in ("beam2", "both_strict", "gap_10", *ORACLE)]
            + [("both_strict", "beam2")]
        )
        order = list(dict.fromkeys(k for row in subjects for k in row))
        data = np.stack([d[k] for k in order], 1)
        rates = np.stack((100.0 * (data == 2), 50.0 * data), axis=-1)
        for u, (group, q) in enumerate(views(a, name, b)):
            if not q.any():
                continue
            n = int(q.sum())
            for mode in ("questions", "duplicates"):
                cluster = g[q] if mode == "duplicates" else np.arange(n)
                draw = paired(rates[q].reshape(n, -1), cluster, 47762 + 100 * h + u)
                score = draw.reshape(len(draw), len(order), 2)
                for x, y in subjects:
                    i, j = order.index(x), order.index(y)
                    net = score[:, i] - score[:, j]
                    z = net[1:] - net[0]
                    radius = np.quantile(abs(z).max(1), 0.95)
                    moved = int((codes[x][q] != codes[y][q]).sum()) if x in codes else ""
                    for t, metric in enumerate(LEVELS):
                        delta, lo, hi = limits(net[:, t])
                        changed = rates[q, i, t] - rates[q, j, t]
                        yield dict(
                            panel=name,
                            group=group,
                            cluster=mode,
                            n=n,
                            units=len(set(cluster)),
                            draws=REPS,
                            first=x,
                            second=y,
                            metric=metric,
                            first_pct=score[0, i, t],
                            second_pct=score[0, j, t],
                            delta=delta,
                            lo=lo,
                            hi=hi,
                            family_lo=delta - radius,
                            family_hi=delta + radius,
                            changed=moved,
                            wins=(changed > 0).sum(),
                            losses=(changed < 0).sum(),
                            ties=(changed == 0).sum(),
                        )


def stages(a):
    for name in ("test", "musique", "live"):
        d, c, b, s, _ = fetch(a, name)
        for label, idx in (
            ("all", s >= 0),
            ("forced", s == 0),
            ("lexical", s == 1),
            ("small", s == 2),
            ("early", np.isin(s, (1, 2))),
            ("later", s == 3),
        ):
            x = d[PRIMARY][idx] == 2
            for other in (RELEASE, "beam2", "both_strict", "gap_10", "gate_10_direct"):
                y = d[other][idx] == 2
                yield dict(
                    panel=name,
                    stage=label,
                    other=other,
                    n=idx.sum(),
                    correct=x.sum(),
                    rival=y.sum(),
                    net=int(x.sum()) - int(y.sum()),
                    both=(x & y).sum(),
                    neither=(~x & ~y).sum(),
                    wins=(x & ~y).sum(),
                    losses=(~x & y).sum(),
                    changed=(c[PRIMARY][idx] != c[other][idx]).sum(),
                    outside=(b[idx] < 2).sum(),
                )


def frontiers(a):
    for name in ("test", "musique", "live"):
        d, c, b, s, _ = fetch(a, name)
        reference = d[RELEASE] == 2
        for label, idx in views(a, name, b):
            seen = d["any_local"] == 2
            more = d["any_local_or_shortlist"] == 2
            yield dict(
                panel=name,
                group=label,
                n=idx.sum(),
                authors=reference[idx].sum(),
                local=(d[PRIMARY][idx] == 2).sum(),
                raw_four=(b[idx] == 2).sum(),
                any_policy=seen[idx].sum(),
                any_with_proposals=more[idx].sum(),
                author_only=(reference & ~more & idx).sum(),
                local_only=(more & ~reference & idx).sum(),
                both=(reference & more & idx).sum(),
                neither=(~reference & ~more & idx).sum(),
                saved_plus_extra=((seen & idx) & (b < 2)).sum(),
            )


def twowiki():
    rows = read("twowiki_beam_pairs")
    require(len(rows) == 12576 and [int(r["id"]) for r in rows] == list(range(len(rows))))
    a = np.asarray(
        [
            [int(r[s]) for s in ("local_title", "beam_title", "local_index", "beam_index", "same")]
            for r in rows
        ]
    )
    out = []
    for j, k in enumerate(("title", "index")):
        y = a[:, [2 * j, 2 * j + 1]]
        x = y[:, 0] - y[:, 1]
        draw = paired(100.0 * y, np.arange(len(y)), 44391)
        delta, lo, hi = limits(draw[:, 0] - draw[:, 1])
        out.append(
            dict(
                panel="twowiki",
                group="all",
                cluster="questions",
                n=len(x),
                units=len(x),
                draws=REPS,
                first="local_2wiki",
                second=RELEASE,
                metric=k + "_exact",
                first_pct=draw[0, 0],
                second_pct=draw[0, 1],
                delta=delta,
                lo=lo,
                hi=hi,
                family_lo="",
                family_hi="",
                changed=(a[:, 4] == 0).sum() if k == "title" else "",
                wins=(x > 0).sum(),
                losses=(x < 0).sum(),
                ties=(x == 0).sum(),
            )
        )
    return out


def timing(a):
    d = fetch(a, "live")[0]
    names = list(a["test_live_methods"])
    log = read("ticket_live_blocks")
    setup = {r["part"]: float(r["seconds"]) for r in read("ticket_live_setup")}
    saved = {r["method"]: r for r in read("ticket_live")}
    n = 24
    require(len(log) == n * len(names) and set(names) == set(saved))
    for block in range(n):
        part = [r for r in log if int(r["block"]) == block * 32]
        require(set(int(r["slot"]) for r in part) == set(range(len(names))))
        require(set(r["method"] for r in part) == set(names))
    # Resample measured block times and the corresponding quality *together*.
    choices = np.random.default_rng(74471).integers(n, size=(REPS, n))
    weights = np.bincount((choices + np.arange(REPS)[:, None] * n).ravel(), minlength=REPS * n)
    weights = np.vstack([np.ones(n), weights.reshape(REPS, n)])
    out = {}
    for k in names:
        arm = sorted((r for r in log if r["method"] == k), key=lambda r: int(r["block"]))
        require(all(int(r["n"]) == 32 for r in arm))
        cost = np.asarray([float(r["seconds"]) for r in arm])
        require((cost > 0).all())
        fee = setup["beam"]
        if k != "beam2":
            fee += setup["lex"] + setup["small"]
        if k.startswith("gate"):
            fee += setup["ticket"]
        val = d[k].reshape(n, 32)
        y = np.stack(
            [weights @ cost + fee, weights @ (val == 2).sum(1) / 768, weights @ val.sum(1) / 1536],
            axis=1,
        )
        require(abs(fee - float(saved[k]["load"])) < 1e-10)
        require(abs(y[0, 0] - float(saved[k]["total"])) < 1e-8)
        require(int(np.sum(val == 2)) == int(saved[k]["correct"]))
        out[k] = y
    return out


def clocks(profiles):
    x = profiles[PRIMARY]
    for k, y in profiles.items():
        r, lo, hi = limits(y[:, 0] / x[:, 0])
        u, lower, upper = limits(100 * (x[:, 1] - y[:, 1]))
        v, a, b = limits(100 * (x[:, 2] - y[:, 2]))
        yield dict(
            method=k,
            n=768,
            blocks=24,
            draws=REPS,
            seconds=y[0, 0],
            correct=round(768 * y[0, 1]),
            em=100 * y[0, 1],
            set_f1=100 * y[0, 2],
            ratio_to_primary=r,
            lo=lo,
            hi=hi,
            primary_gain_em=u,
            em_lo=lower,
            em_hi=upper,
            primary_gain_f1=v,
            f1_lo=a,
            f1_hi=b,
        )


def select(profiles, tol):
    ref = profiles["beam2"]
    trial = profiles[PRIMARY]
    eligible = {k: (v[:, 1:] + tol + 1e-13 >= ref[:, 1:]).all(1) for k, v in profiles.items()}
    menu = [k for k in profiles if k != PRIMARY]
    bill = np.column_stack([np.where(eligible[k], profiles[k][:, 0], np.inf) for k in menu])
    pick = np.argmin(bill, axis=1)
    seconds = bill.min(1)
    require(np.isfinite(seconds).all())
    qualifies = eligible[PRIMARY]
    return np.asarray(menu)[pick], seconds / trial[:, 0], qualifies, eligible


def envelope(profiles):
    summary, counts = [], []
    for level in (0, 1):
        chosen, r, ok, eligible = select(profiles, level / 100)
        rr, lo, hi = limits(r)
        summary.append(
            dict(
                allowance_pp=level,
                n=768,
                blocks=24,
                draws=REPS,
                primary_qualifies=int(ok[0]),
                competitor=chosen[0],
                competitor_s=profiles[chosen[0]][0, 0],
                speed=rr,
                lo=lo,
                hi=hi,
                qualifying_draws=int(ok[1:].sum()),
                twice=int((r[1:] >= 2).sum()),
                joint=int((ok[1:] & (r[1:] >= 2)).sum()),
                any_lead=int((ok[1:] & (r[1:] > 1)).sum()),
            )
        )
        for k, v in eligible.items():
            counts.append(
                dict(
                    allowance_pp=level,
                    method=k,
                    eligible=int(v[0]),
                    rival=int(k != PRIMARY),
                    qualified=int(v[1:].sum()),
                    cheapest_other=int((chosen[1:] == k).sum()),
                )
            )
        require(sum(t["cheapest_other"] for t in counts if t["allowance_pp"] == level) == REPS)
    return summary, counts

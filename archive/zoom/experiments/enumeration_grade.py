"""Independent list scoring, official agreement, overlap and source-cluster intervals."""

import importlib.util
import sys
from collections import Counter
from functools import cache

import numpy as np

from src.data import RESULTS
from src.enumeration import TAGS, canonical, fingerprint, intervals, records, strings
from src.enumeration_addresses import Surface, load
from src.enumeration_metrics import NAMES, REF, measure, paired, stats, transitions
from src.enumeration_price import MINIMUM
from src.membership import endpoints, solve, vocabulary

from .common import write
from .enumeration_fetch import verify
from .enumeration_fit import hash_order
from .enumeration_replies import REPLIES, grid
from .enumeration_select import frozen, read_scores

OTHER = RESULTS / "diagonal_replies.npz"


@cache
def official():
    path = verify("eval_script.py")
    spec = importlib.util.spec_from_file_location("published_multispanqa", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gold_for(r):
    spans = intervals(r.tags)
    words = strings(r.x, spans)
    direct = official().get_entities([TAGS[k] for k in r.tags], list(r.x.words))
    expected = [(s, a, b - 1) for (a, b), s in zip(spans, words, strict=True)]
    names = canonical(r.x, spans)
    if expected != direct or set(map(official().normalize_answer, words)) != names:
        raise ArithmeticError("Incompatible gold decoder")
    return words, names


def check_grade(data, refs, texts, row):
    p = {}
    g = {}
    for r, ref, out in zip(data, refs, texts, strict=True):
        p[r.key] = out
        g[r.key] = ref
    external = official().multi_span_evaluate(p, g)
    if set(external) != set(REF):
        raise KeyError("Unexpected public scores")
    diff = {k: abs(row[k] * 100 - external[k]) for k in REF}
    if not max(diff.values()) <= 1e-9:
        raise ArithmeticError(f"Different public scores {diff}")
    return max(diff.values())


def pilot():
    # A training-only test with duplicates, omissions, empty spans and mutated returns.
    verify("MultiSpanQA_expand_data.zip")
    data = [r for r in records("train") if r.x.held]
    truth = [gold_for(r) for r in data]
    inputs = [Surface.from_request(r.x) for r in data]
    vals = []
    rng = np.random.default_rng(8143)
    for r, x in zip(data, inputs, strict=True):
        count = int(rng.integers(0, 7))
        reply = []
        for i in range(count):
            if i % 2:
                reply.extend(x.convert(intervals(r.tags)[:2]))
            else:
                start = int(rng.integers(len(x.text)))
                reply.append((start, min(len(x.text), start + int(rng.integers(0, 18)))))
        vals.append(tuple(reply))
    table = np.array([measure(x, g, v) for x, (_, g), v in zip(inputs, truth, vals, strict=True)])
    check = stats(table)
    drift = check_grade(
        data, [w for w, g in truth], [x.decode(v) for x, v in zip(inputs, vals, strict=True)], check
    )
    print("verified", len(data), drift, flush=True)
    write("enumeration_pilot", [dict(questions=len(data), max_points=drift, **check)])


def privileged(raw, x, p, k, reply):
    """Diagnostic only. Reveal the target count or just whether it is zero."""
    if k == 0:
        return (), (), 0
    scores = endpoints(raw, p.temperature, p.fee)
    atoms = vocabulary(x.words)
    for step, floor in enumerate((MINIMUM, 1e-3, 1e-5, 1e-8, 1e-14, 0.0)):
        panel = solve(scores, atoms, floor, p.null)
        probs, _ = panel.probabilities(p.method, p.null)
        order = np.argsort(-probs, kind="stable")[:k]
        # All omitted candidates are below floor. Resolve even the last tie.
        if len(order) == k and (probs[order[-1]] >= floor or floor == 0.0):
            address = Surface.from_request(x)
            predicted = address.convert(panel.spans[order])
            binary = reply or predicted[:1]
            return tuple(sorted(predicted)), binary, step
    raise ArithmeticError("The reference contains an impossible number of names")


def reference_panels():
    for name in ("MultiSpanQA_expand_data.zip", "MultiSpanQA_data.zip"):
        verify(name)
    data = list(records("valid"))
    smaller = {r.key: r for r in records("valid", expanded=False)}
    names = {r.key for r in data}
    if not smaller.keys() <= names:
        raise ValueError("Unmatched multi-only keys")
    sources = {
        fingerprint(r.x.words): 1 if r.x.held else 2 for r in records("train", labeled=False)
    }
    source = np.asarray([fingerprint(r.x.words) for r in data])
    overlap = np.asarray([sources.get(k, 0) for k in source])
    subgroup = np.asarray([r.key in smaller for r in data])
    truth = [gold_for(r) for r in data]
    raw = [v for v, _ in truth]
    norm = [g for _, g in truth]
    checks = Counter()
    pack = []
    for r, g in zip(data, norm, strict=True):
        if r.key in smaller:
            match = smaller[r.key]
            checks["same_input"] += int(r.x == match.x)
            checks["same_tags"] += int(r.tags == match.tags)
            checks["same_set"] += int(g == gold_for(match)[1])
    if not (
        len(data) == 1959
        and len(set(source)) == 1941
        and len(smaller) == 653
        and checks["same_input"] == 653
        and tuple(np.bincount(overlap)) == (1691, 30, 238)
    ):
        raise ArithmeticError("Wrong validation panel")
    lengths = np.array(list(map(len, norm)))
    panels = {
        "expanded": np.ones(len(data), bool),
        "multi": subgroup,
        "unseen": overlap == 0,
        "multi_unseen": subgroup & (overlap == 0),
        "reserve": overlap == 1,
        "fit": overlap == 2,
        "multiple": lengths >= 2,
        **{f"size_{k}": lengths == k for k in sorted(set(lengths))},
    }
    for key, keep in panels.items():
        ids = np.flatnonzero(keep)
        pack.append(
            dict(
                panel=key,
                n=len(ids),
                sources=len(set(source[ids])),
                multi=int(subgroup[ids].sum()),
                empty=int((lengths[ids] == 0).sum()),
                marked=sum(len(intervals(data[i].tags)) for i in ids),
                names=int(lengths[ids].sum()),
                distinct_blank=sum("" in norm[i] for i in ids),
                longest=max(lengths[ids]),
                **dict(checks),
            )
        )
    write("enumeration_panels", pack)
    print("panels", pack[:2], flush=True)
    secondary = [gold_for(smaller[r.key]) if r.key in smaller else None for r in data]
    return data, source, raw, norm, panels, secondary


def contrasts(direct, best):
    return [
        ("path", "ends_path", "expanded"),
        *((m, "same_" + m, "expanded") for m in ("span", "core", "count", "independent")),
        ("bio", direct["bio"], "expanded"),
        ("chain", direct["chain"], "expanded"),
        ("reserve_winner", best, "expanded"),
        ("public_all", "paper", "expanded"),
        ("public_multi", "paper", "multi"),
    ]


def progression(papers, out):
    rows = []
    for k in sorted(grid()):
        early, mid, late = out[k + "_strict"], out[k], out[k + "_wide"]
        for before, after, key in [(early, mid, "to_center"), (mid, late, "to_wide")]:
            tally = Counter()
            for x, a, b in zip(papers, before, after, strict=True):
                tally.update(transitions(x, a, b))
            rows.append(dict(method=k, step=key, n=len(mid), **dict(tally)))
    write("enumeration_nesting", rows)


def grade():
    policies, direct, best = frozen()
    data, groups, refs, truth, panels, secondary = reference_panels()
    articles = [Surface.from_request(r.x) for r in data]
    inventory = hash_order(data)
    local = load(REPLIES, inventory, len(data))
    external = load(OTHER, inventory, len(data))
    if not {"paper", "card"} <= set(external) or set(external) & set(local):
        raise ValueError("Incomplete external comparison")
    out = {**local, **external}
    progression(articles, out)
    primary = policies["ends_any"]
    scores = read_scores("valid", "ends", primary.epoch, data)
    oracle = [
        privileged(raw, r.x, primary.param, len(g), reply)
        for raw, r, g, reply in zip(scores, data, truth, out["ends_any"], strict=True)
    ]
    out["oracle_count"] = [q[0] for q in oracle]
    out["oracle_has_answer"] = [q[1] for q in oracle]
    print("oracle expansions", Counter(q[-1] for q in oracle), flush=True)
    rows, rest = [], []
    primary_nodes = {}
    heads = []
    match = panels["multi"]
    sub_ids = np.flatnonzero(match)
    sub_data = [data[i] for i in sub_ids]
    secondary_refs = [secondary[i][0] for i in sub_ids]
    secondary_norm = [secondary[i][1] for i in sub_ids]
    for k, sequence in out.items():
        table = np.array(
            [measure(x, g, a) for x, g, a in zip(articles, truth, sequence, strict=True)]
        )
        texts = [x.decode(a) for x, a in zip(articles, sequence, strict=True)]
        official_error = check_grade(data, refs, texts, stats(table))
        sub = np.array(
            [
                measure(articles[i], g, sequence[i])
                for i, g in zip(sub_ids, secondary_norm, strict=True)
            ]
        )
        sub_error = check_grade(sub_data, secondary_refs, [texts[i] for i in sub_ids], stats(sub))
        if not np.allclose(table[match], sub, atol=1e-12, rtol=0):
            # Use that release's own labels if the two editions differ.
            print("different reference on multi-only release", k, flush=True)
        for key, mask in panels.items():
            items = sub if key == "multi" else table[mask]
            row = dict(method=k, panel=key, **stats(items))
            if key.startswith("size_"):
                rest.append(row)
            else:
                rows.append(row)
        heads.append(dict(method=k, max_points=official_error, multi_points=sub_error))
        primary_nodes[k] = (table, sub)
        if k in {"ends_any", "ends_path", best, "card", "paper", "oracle_count"}:
            print(k, stats(table), stats(sub)["em_f1"], flush=True)
    write("enumeration_scores", rows)
    write("enumeration_sizes", rest)
    write("enumeration_parity", heads)
    comparisons = []
    definitions = contrasts(direct, best)
    if len(definitions) != 10:
        raise ArithmeticError("Unexpected contrast family")
    for test, k, key in definitions:
        i = int(key == "multi")
        main, alt = primary_nodes["ends_any"][i], primary_nodes[k][i]
        ci = paired(main, alt, groups[panels[key]], family=len(definitions))
        reply_changed = sum(
            a != b for a, b, use in zip(out["ends_any"], out[k], panels[key], strict=True) if use
        )
        names_changed = sum(
            set(x.names(a)) != set(x.names(b))
            for x, a, b, use in zip(articles, out["ends_any"], out[k], panels[key], strict=True)
            if use
        )
        comparisons.append(
            dict(
                contrast=test,
                reference=k,
                panel=key,
                main=stats(main)["em_f1"],
                other=stats(alt)["em_f1"],
                addresses=reply_changed,
                names=names_changed,
                better_sets=int((main[:, 5] > alt[:, 5]).sum()),
                worse_sets=int((main[:, 5] < alt[:, 5]).sum()),
                **ci,
            )
        )
    write("enumeration_effects", comparisons)
    np.savez_compressed(
        RESULTS / "enumeration_counts.npz",
        fields=NAMES,
        methods=list(out),
        expanded=np.stack([z[0] for z in primary_nodes.values()]),
        multi=np.stack([z[1] for z in primary_nodes.values()]),
        groups=np.unique(groups, return_inverse=True)[1],
        subgroup=match,
        unseen=panels["unseen"],
        oracle_depth=[v[-1] for v in oracle],
    )
    for row in comparisons:
        print(*(row[k] for k in ("contrast", "other", "difference", "low", "high")), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["pilot"]:
        pilot()
    elif sys.argv[1:] == ["grade"]:
        grade()
    else:
        raise ValueError("Expected pilot or grade")

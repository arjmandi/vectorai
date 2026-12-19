"""Development test. Exact diagnostics from independently serialized selective records."""

from time import perf_counter as clock

import numpy as np
from pier_story import document
from qa_flow import probability
from qa_rate import combine
from selective_wire import LAYOUTS, read, subgraph, uncertainty, write
from surface_field import Field
from surface_fit import ROOT, objects
from surface_grade import decoded
from surface_observe import observe
from surface_public import context, embeddings
from surface_regions import load
from surface_wire import pack, relations, unpack

from common import save_json


def review(doc, tok, ids, reference):
    truth = doc.ids
    right = ids == truth
    gain = right & (reference != truth)
    hurt = ~right & (reference == truth)
    return dict(
        correct=int(right.sum()),
        fixed=np.flatnonzero(gain).tolist(),
        hurt=int(hurt.sum()),
        errors=[
            dict(
                i=int(i), target=decoded(tok, truth[i : i + 1]), output=decoded(tok, ids[i : i + 1])
            )
            for i in np.flatnonzero(~right)[:6]
        ],
    )


def diagnose(doc, tok, p, packet, x):
    f = Field(p, packet)
    y = f.base
    g = packet["g"]
    initial = f.selected(y)
    truth = doc.ids
    rows = np.flatnonzero(initial != truth)
    rank = uncertainty(p, g, packet["signs"], packet["profile"]).argsort(kind="stable").argsort()
    s = p["expected"][g]
    out = []
    for i in rows:
        mask = p["groups"][g[i]]
        u = np.flatnonzero(mask == truth[i])
        j = np.flatnonzero(mask == initial[i])
        hit = np.flatnonzero(f.ids[i] == truth[i])
        trial = probability(y[i])
        row = dict(
            i=int(i),
            target=decoded(tok, truth[i : i + 1]),
            predicted=decoded(tok, initial[i : i + 1]),
            uncertainty_rank=1 + int(rank[i]),
            flags=int((packet["signs"][i] != 0).sum()),
            top_probability=float(trial[0]),
            truth_rank=1 + int(hit[0]) if len(hit) else None,
        )
        if len(u):
            a = s[i, u[0]] >= 0
            b = s[i, j[0]] >= 0
            t = x[i] >= 0
            active = packet["signs"][i] != 0
            row.update(
                different=int((a != b).sum()),
                available=int(((a != b) & ~active).sum()),
                seen_truth_mismatch=int(((a != t) & active).sum()),
                seen_rival_mismatch=int(((b != t) & active).sum()),
                unused_truth_only=int(((a == t) & (b != t) & ~active).sum()),
                unused_rival_only=int(((b == t) & (a != t) & ~active).sum()),
            )
        out.append(row)
    return initial, out


def trial(doc, tok, p, g, x, cap, layout, reference):
    start = clock()
    w, cost = write(g, x, p, cap, layout)
    cost["fit_s"] = clock() - start
    base, idx, edges = read(w, p)
    assert np.array_equal(edges > 0, relations(x[idx], layout[1]) >= 0)
    assert np.array_equal(g, base["g"])
    f = Field(p, base)
    initial = f.selected(f.base)
    part = Field(p, subgraph(base, idx, edges))
    truth = doc.ids
    wrong = reference != truth
    assert np.array_equal(f.ids[idx], part.ids)
    assignment = p["groups"][g] == truth[:, None]
    pure = p["expected"][g, assignment.argmax(1)]
    assert assignment.any(1).all()
    signals = relations(pure[idx], layout[1]) >= 0
    mixed_mismatch = int((signals != (edges > 0)).sum())
    counts = {}
    for i in np.flatnonzero(wrong):
        if i not in idx:
            continue
        r = pure[idx].copy()
        a = np.flatnonzero(idx == i)[0]
        j = int(np.argmax(p["groups"][g[i]] == reference[i]))
        r[a] = p["expected"][g[i], j]
        other = relations(r, layout[1]) >= 0
        counts[str(i)] = dict(
            changed=int((signals != other).sum()),
            favored=int(((signals != other) & (signals == (edges > 0))).sum()),
        )
    result = dict(
        rate=cost,
        covered=np.intersect1d(idx, np.flatnonzero(wrong)).tolist(),
        listed=int((f.ids == truth[:, None]).any(1).sum()),
        mixed_mismatch=mixed_mismatch,
        center_substitution=counts,
        initial=int((initial == truth).sum()),
        methods={},
    )
    predictions = {}
    for name in ("once", "bp", "field"):
        t = clock()
        y = initial.copy()
        y[idx] = part.selected(part.endpoint(name))
        elapsed = clock() - t
        predictions[name] = y
        result["methods"][name] = dict(**review(doc, tok, y, reference), solve_s=elapsed)
    result["different"] = int((predictions["bp"] != predictions["field"]).sum())
    return result


def main():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    cap = 1280
    report = {}
    for i, v in enumerate(("before", "after")):
        doc = document(tok, i)
        h = context(m, embeddings(m)[doc.ids])
        g, x = observe(h, m, p, d, temperature=4.0)
        wire, cost = pack(g, x, p, cap)
        y, errors = diagnose(doc, tok, p, unpack(wire, p), x)
        row = report[v] = dict(
            n=len(h),
            cap=cap,
            correct=int((doc.ids == y).sum()),
            rate=cost,
            errors=errors,
            layouts={},
        )
        print(
            v,
            row["correct"],
            [(e["i"], e["uncertainty_rank"], e.get("truth_rank")) for e in errors],
            flush=True,
        )
        for layout in LAYOUTS:
            result = row["layouts"]["-".join(map(str, layout))] = trial(
                doc, tok, p, g, x, cap, layout, y
            )
            print(
                layout,
                result["initial"],
                *[z["correct"] for z in result["methods"].values()],
                result["covered"],
                result["different"],
                flush=True,
            )
    save_json(ROOT / "selective-pilot.json", report)


if __name__ == "__main__":
    main()

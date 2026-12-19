"""Audit only already measured development cases. Repairs use gold and are ineligible."""

import itertools
import json
from time import perf_counter as clock

import numpy as np
from drop_data import align, split
from drop_grade import grade
from repeat_law import Repeat
from surface_fit import ROOT
from surface_grade import decoded
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from turn_trial import DEV, names
from turn_wire import initial, read
from turn_write import shared

from common import save_json, verify


def witness(f):
    m = f.initial.copy()
    # Find consecutive, non-backtracking directed messages and one live coordinate.
    base = f.drift(m)
    y = f.incoming(m)
    best = None
    for j in np.flatnonzero([len(a) >= 3 for a in f.cliques]):
        sites = f.cliques[j]
        for src, dst in zip(sites, sites[1:] + sites[:1], strict=True):
            inc = next(k for k in sites if k not in (src, dst))
            i = np.flatnonzero((f.src == inc) & (f.dst == src))[0]
            o = np.flatnonzero((f.src == src) & (f.dst == dst))[0]
            denom = f.likelihood[src] @ (f.base[src] + y[src] - m[f.rev[o]])
            exact = f.likelihood[src] * (1 - (base[o] + m[o])) / denom
            a = np.argmax(exact)
            if best is None or exact[a] > best[0]:
                best = exact[a], i, o, a, inc, src, dst
    if best is None:
        return None
    d, i, o, a, inc, src, dst = best

    def perturb(k):
        x = m.copy()
        x[k, a] += 1.0e-7
        return (f.drift(x) - base) * 1.0e7

    return dict(
        sites=list(map(int, (inc, src, dst))),
        coordinate=int(a),
        analytic=float(d),
        forward=float(perturb(i)[o, a]),
        reverse=float(perturb(o)[i, a]),
    )


def solve(p, w):
    packet = read(w, p)
    f = Repeat(packet["g"], p, packet["log_likelihood"], packet["alpha"])
    start = clock()
    ordinary = f.predict("field")
    fast = clock()
    ref = f.predict("field", 96)
    safe = clock()
    gap = float(np.max(abs(ref - ordinary)))
    by_size = {k: [] for k in ("solo", "pair", "triple_or_more")}
    for clique in f.cliques:
        key = "solo" if len(clique) == 1 else "pair" if len(clique) == 2 else "triple_or_more"
        by_size[key].extend(clique)
    simple = by_size["solo"] + by_size["pair"]
    once = f.predict("once")
    exact = f.predict("exact")
    np.testing.assert_allclose(once[simple], ordinary[simple], atol=1.0e-12)
    np.testing.assert_allclose(exact[simple], ordinary[simple], atol=1.0e-12)
    audit = dict(
        sizes={k: len(v) for k, v in by_size.items()},
        edges=len(f.src),
        calls=48,
        reference_calls=384,
        max_error=gap,
        relative=float(np.linalg.norm(ref - ordinary) / np.linalg.norm(ref)),
        winners_changed=int((ref.argmax(1) != ordinary.argmax(1)).sum()),
        beyond_once=int((once.argmax(1) != ordinary.argmax(1)).sum()),
        elapsed_s=fast - start,
        ref_s=safe - fast,
        jacobian=witness(f),
    )
    return packet, ordinary, ref, audit


def explain(i, doc, tok, y, answers, qids):
    details = []
    for j in qids:
        row = answers["trace"][j]
        a, b = row["range"]
        details.append(
            dict(
                qid=row["qid"],
                range=row["range"],
                verified=row["verified"],
                answer=decoded(tok, y[a:b])[:45],
            )
        )
    return dict(i=i, changed=details)


def intervene(doc, tok, ids, model, teacher, outcomes):
    shifts = [
        j
        for j, q in enumerate(teacher["trace"])
        if len({q["verified"], *(v["trace"][j]["verified"] for v in outcomes.values())}) > 1
    ]
    result = []
    for j in shifts:
        q = doc.question_rows[j]
        result.append(
            dict(qid=q["qid"], question=q["question"][:128], required=q["answers"][0][:45])
        )
    out = dict(
        questions=result, teacher=explain("full", doc, tok, doc.ids, teacher, shifts), variants={}
    )
    for k, y in ids.items():
        wrong = np.flatnonzero(y != doc.ids)
        assert len(wrong) <= 7
        trials = []
        for r in range(len(wrong) + 1):
            for mask in itertools.combinations(wrong, r):
                x = y.copy()
                x[list(mask)] = doc.ids[list(mask)]
                if not shifts:
                    continue
                prompts = [doc.question_rows[j] for j in shifts]
                coords = spans(model, tok, x, [v["question"] for v in prompts])
                ref = type(doc)(doc.text, doc.ids, prompts, doc.uid, doc.group)
                answered = grade(ref, tok, x, coords)
                trials.append(
                    explain(list(map(int, mask)), ref, tok, x, answered, range(len(shifts)))
                )
        out["variants"][k] = dict(
            wrong=[
                dict(
                    i=int(a),
                    got=decoded(tok, y[a : a + 1]),
                    target=decoded(tok, doc.ids[a : a + 1]),
                )
                for a in wrong
            ],
            trials=trials,
        )
    return out


def main():
    m, tok, p, d, _, _ = shared()
    dev = split(tok)[0]["dev"]
    log = []
    for i, b in DEV:
        doc = align(tok, dev[i])
        path, folder = names("dev", i, b)
        evidence = json.loads(path.read_text())
        record = evidence["outcomes"]["field"]
        w = verify(folder / "field", record["sha256"]).read_bytes()
        pkt, q, r, audit = solve(p, w)
        queries = [a["question"] for a in doc.question_rows]
        results = []
        h = []
        ids = {}
        for name, prob in (("field", q), ("reference", r)):
            x, _ = initial(pkt["g"], p, prob, embeddings(m), pkt["soft"])
            state = context(m, x)
            h.append(state)
            u, _, _ = project(state, m, p, d)
            y = nearest(u, d)
            ids[name] = y
            z = grade(doc, tok, y, spans(m, tok, y, queries))
            results.append(z)
        assert record["trace"] == results[0]["trace"]
        audit.update(
            i=i,
            rate=b,
            cap=len(w),
            state_gap=float(np.linalg.norm(h[0] - h[1]) / np.linalg.norm(h[1])),
            label_changes=int((ids["field"] != ids["reference"]).sum()),
            query_changes=sum(v != z for v, z in zip(*[r["trace"] for r in results], strict=True)),
        )
        print(i, b, audit, flush=True)
        if i == 1:
            from turn_reader import restore

            rk = verify(folder / "row", evidence["outcomes"]["row"]["sha256"]).read_bytes()
            row = restore(rk, m, p, None, None)[0]
            y = nearest(project(row, m, p, d)[0], d)
            outcomes = {k: evidence["outcomes"][k] for k in ("row", "field")}
            audit["oracle"] = intervene(
                doc, tok, dict(row=y, field=ids["field"]), m, evidence["teacher"], outcomes
            )
        log.append(audit)
    save_json(ROOT / "turn-audit.json", log)


if __name__ == "__main__":
    main()

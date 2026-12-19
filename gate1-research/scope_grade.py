"""Only after a read, check the exact response span, whole support and nested raw windows."""

import hashlib
from time import perf_counter as clock

import numpy as np
from drop_grade import boundaries, zoom_ranges
from qa_metrics import WIDTHS
from scope_stage import evidence
from surface_grade import decoded
from turn_write import sq


def trace(tok, doc, ids, coords):
    z = decoded(tok, ids)
    items = []
    for q, r in zip(doc.question_rows, coords, strict=True):
        a, b = map(int, r)
        required = q["spans"][0]
        u, v = q["support"]
        valid = 0 <= a < b <= len(ids)
        if not valid and (a, b) != (-1, -1):
            raise ValueError("Invalid response position")
        ready = int(valid)
        location = int((a, b) == required)
        got = decoded(tok, ids[a:b]).strip() if valid else ""
        truth = q["answers"][0]
        exact = int(got == truth)
        retained = int(np.array_equal(ids[u:v], doc.ids[u:v]))
        verified = exact * location * retained
        levels = [0] * 3
        if verified:
            left = zoom_ranges(doc.text, *boundaries(tok, doc.ids, a, b))
            right = zoom_ranges(z, *boundaries(tok, ids, a, b))
            hits = [
                int(x is not None and y is not None and doc.text[slice(*x)] == z[slice(*y)])
                for x, y in zip(left, right, strict=True)
            ]
            levels = np.minimum.accumulate(hits).tolist()
        items.append(
            dict(
                qid=q["qid"],
                range=[a, b],
                expected=list(required),
                site=int(q["site"]),
                present=ready,
                required=truth[:32],
                read=got[:32],
                located=location,
                exact=exact,
                retained=retained,
                verified=verified,
                levels=levels,
            )
        )
    return items


def evaluate(doc, tok, h, pred, info, neg):
    y, ids = pred["y"], pred["ids"]
    if h.shape != y.shape or ids.shape != doc.ids.shape or not np.isfinite(y).all():
        raise ValueError("Wrong reconstruction shape or invalid state")
    score = evidence(doc.ids, ids, info, neg)
    first = pred["first"]
    if len(first):
        initial = evidence(doc.ids, first, info, neg)
        score.update(first_correct=initial["correct"], first_support=initial["support"])
    wrong = np.flatnonzero(ids != doc.ids)
    scores = {}
    for label, key in (("binding", "positions"), ("neural", "model")):
        rows = trace(tok, doc, ids, pred[key])
        scores[label] = rows
        scores[label + "_both"] = int(all(r["verified"] for r in rows))
        scores[label + "_verified"] = sum(r["verified"] for r in rows)
        for k, w in enumerate(WIDTHS):
            scores[f"{label}_{w}"] = sum(r["levels"][k] for r in rows)
    failure = None
    if len(wrong):
        inside = [j for j in wrong if any(a <= j < b for a, b in info["supports"])]
        j = int(inside[0] if inside else wrong[0])
        failure = dict(
            j=j,
            inside=bool(inside),
            required=decoded(tok, doc.ids[j : j + 1])[:32],
            read=decoded(tok, ids[j : j + 1])[:32],
        )
    return dict(
        **score,
        **scores,
        sse=sq(y - h),
        literal=int(decoded(tok, ids) == doc.text),
        failure=failure,
        lexical_digest=hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest(),
    )


def measure(doc, tok, h, info, neg, client, packet):
    prompts = [r["question"] for r in doc.question_rows]
    t = clock()
    out = client.ask(packet, prompts)
    elapsed = clock() - t
    score = evaluate(doc, tok, h, out, info, neg)
    for k in ("read_s", "solve_s", "lex_s", "bind_s", "qa_s"):
        score[k] = float(out[k])
    for k in ("peak", "peak_mlx", "calls", "unused"):
        score[k] = int(out[k])
    score["wall_s"] = elapsed
    return score

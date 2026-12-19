"""Limited development-only readout audit and calibration of local rank limits."""

import resource
from time import perf_counter as clock

import numpy as np
from drop_data import align, split
from drop_grade import grade
from drop_pilot import capacity
from pool_features import prepare
from qa_flow import probability
from qa_rate import combine
from surface_field import local
from surface_fit import CACHE, ROOT, objects
from surface_grade import decoded
from surface_map import project
from surface_public import context, embeddings, nearest, spans
from surface_regions import load
from surface_wire import pack, unpack

from common import digest, save_json

DEV = CACHE / "drop_dev"


def analysis(g, x, doc, p, tok, cap):
    w, cost = pack(g, x, p, cap)
    u = unpack(w, p)
    truth = doc.ids
    reference = p["groups"][g]
    q = local(p, g, u["signs"], 6.0)
    order = np.argsort(-q, axis=1, kind="stable")
    ids = np.take_along_axis(reference, order, axis=1)
    target = ids == truth[:, None]
    right = target.any(1)
    rank = np.where(right, 1 + target.argmax(1), ids.shape[1] + 1)
    c = np.take_along_axis(q, order, axis=1)
    signs = p["expected"][g] >= 0.0
    positions = np.arange(len(g))
    positive = u["signs"] > 0
    known = u["signs"] != 0
    matches = ((signs == positive[:, None, :]) | ~known[:, None, :]).all(2) & p["valid"][g]
    ref_idx = (reference == truth[:, None]).argmax(1)
    collisions = matches.sum(1)
    ambiguities = matches[positions, ref_idx] & (collisions > 1)
    examples = []
    for i in np.flatnonzero(rank > 2)[:3]:
        examples.append(
            dict(
                i=int(i),
                rank=int(rank[i]),
                target=decoded(tok, truth[i : i + 1]),
                top=decoded(tok, ids[i, :1]),
                second=decoded(tok, ids[i, 1:2]),
                disagree=int(((signs[i, ref_idx[i]] != positive[i]) & known[i]).sum()),
                count=int(known[i].sum()),
                sign_matches=int(collisions[i]),
            )
        )
    losses = {}
    for scale in (0.25, 0.5, 1.0):
        prob = probability(scale * c)
        losses[str(scale)] = float(-np.log2(np.maximum(1.0e-25, (prob * target).sum(1))).sum())
    return dict(
        cap=cap,
        cost=cost,
        ranks=np.bincount(rank, minlength=52).tolist(),
        loss=losses,
        seen=int(known.sum()),
        wrong_sign=int(((signs[positions, ref_idx] != positive) & known).sum()),
        indistinct=int(ambiguities.sum()),
        exact_centers=int(matches[positions, ref_idx].sum()),
        examples=examples,
    )


def main():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    sources, _ = split(tok)
    DEV.mkdir(exist_ok=True, parents=True)
    records = []
    for i, r in enumerate(sources["dev"]):
        doc = align(tok, r)
        start = clock()
        h = context(m, embeddings(m)[doc.ids])
        v, a, e = project(h, m, p, d)
        y = nearest(v, d)
        t = clock()
        positions = spans(m, tok, y, [q["question"] for q in doc.question_rows])
        elapsed = clock() - t
        row = dict(
            i=i,
            uid=doc.uid,
            n=len(y),
            group=doc.group,
            teacher=grade(doc, tok, y, positions),
            unannotated=sum(not q["spans"] for q in doc.question_rows),
            qa_s=elapsed,
        )
        g, x, u = prepare(h, m, p, d)
        path = DEV / f"{i:02}.npz"
        np.savez(path, g=g, x=x, u=u, h=h)
        row["dev_cache"] = digest(path)
        row["ranks"] = {
            str(b): analysis(g, x, doc, p, tok, capacity(len(y), b)) for b in (13, 16, 2048)
        }
        row["elapsed_s"] = clock() - start
        row["peak"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(
            i,
            len(y),
            row["teacher"]["top1"],
            row["teacher"]["verified"],
            row["teacher"]["nq"],
            round(row["elapsed_s"], 3),
            flush=True,
        )
        records.append(row)
    save_json(ROOT / "drop-ceiling.json", records)


if __name__ == "__main__":
    main()

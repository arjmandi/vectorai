"""Trace a distinction through the frozen writer, equations and final reader.

Original demonstration only. Giving true neighbors is a diagnostic upper reference.
No teacher labels or traces go into any deployable reader.
"""

import json

import numpy as np
from pier_story import HERE, document
from qa_conditional import conditional, observed
from qa_encode import encode
from qa_head import inverse
from qa_law import Calibrated, features, scores
from qa_pilot import objects
from qa_rate import combine
from qa_run import names
from qa_train import learned
from qa_wire import measure, observe

from common import save_json, verify


def audit(i, m, reader, p, tok, laws):
    doc = document(tok, i)
    path, folder = names("pier", i, 2048)
    report = json.loads(path.read_text())
    h = encode(m, doc.ids)
    u = observe(h, p)
    teacher = reader.labels(inverse(h, p))
    n = len(h)

    def word(t):
        return tok.id_to_token(int(t))

    output = dict(rows=n, teacher_correct=int((teacher == doc.ids).sum()), methods={})
    for key in ("local", "once", "field"):
        w = verify(folder / key, report["outcomes"][key]["sha256"]).read_bytes()
        f = Calibrated(w, p, m, laws)
        end = f.result()
        candidate = f.ids[np.arange(n), end.argmax(1)]
        hard = f.hard_lift(end)
        state = hard if f.method.endswith("_hard") else f.lift(end)
        result = reader.labels(inverse(state, p))
        ideal = conditional(m.bert, reader.vec[doc.ids], f.bank)
        oracle = observed(ideal, f.g, p)
        full = scores(features(f, oracle), laws["field" if key == "field" else "once"])
        signs = measure(u, f.g, p)
        assert np.all((f.b == 0) | ((f.b > 0) == (signs >= 0)))
        positions = []
        groups = p["groups"][f.g]
        in_group = ((groups == doc.ids[:, None]) & p["valid"][f.g]).any(1)
        available = (f.ids == doc.ids[:, None]).any(1)
        missing = result != doc.ids
        output["methods"][key] = dict(
            correct=int((~missing).sum()),
            group_hits=int(in_group.sum()),
            shortlist_hits=int(available.sum()),
            before_inverse=int((candidate == doc.ids).sum()),
            hard_sse=float(((hard - h).astype(float) ** 2).sum()),
            condition_correct=int((f.ids[np.arange(n), full.argmax(1)] == doc.ids).sum()),
            positions=positions,
        )
        for j in np.flatnonzero(
            missing | (candidate != doc.ids) | (teacher != doc.ids) | (np.arange(n) == 458)
        ):
            s = u[j] @ reader.dict.T
            best = s.argsort()[::-1][:5]
            idx = np.flatnonzero(f.b[j])
            alt = (oracle[j][:, idx] * f.b[j, idx] < 0).sum(1)
            positions.append(
                dict(
                    position=int(j),
                    required=word(doc.ids[j]),
                    teacher=word(teacher[j]),
                    candidate=word(candidate[j]),
                    prediction=word(result[j]),
                    true_rank=1 + int((s > s[doc.ids[j]]).sum()),
                    teacher_top={word(t): float(s[t]) for t in best},
                    in_group=bool(in_group[j]),
                    in_shortlist=bool(available[j]),
                    trials=[word(t) for t in f.ids[j]],
                    signs=len(idx),
                    disagreements_true_neighbors=alt.tolist(),
                    local=f.x0[j].tolist(),
                    endpoint=end[j].tolist(),
                    true_neighbor_ranking=full[j].tolist(),
                    hard_row_sse=float(((hard[j] - h[j]).astype(float) ** 2).sum()),
                    conditional_row_sse=((ideal[j] - h[j]).astype(float) ** 2).sum(1).tolist(),
                )
            )
        print(
            i,
            key,
            output["teacher_correct"],
            in_group.sum(),
            available.sum(),
            (candidate == doc.ids).sum(),
            (~missing).sum(),
            output["methods"][key]["hard_sse"],
            flush=True,
        )
        for z in positions:
            if z["position"] in (215, 458):
                print(
                    z["position"],
                    *(
                        z[k]
                        for k in (
                            "required",
                            "teacher",
                            "true_rank",
                            "candidate",
                            "prediction",
                            "trials",
                            "disagreements_true_neighbors",
                            "hard_row_sse",
                        )
                    ),
                    flush=True,
                )
    return output


def main():
    m, reader, p, tok = objects()
    p = combine(p)
    laws = learned()
    out = {v: audit(i, m, reader, p, tok, laws) for i, v in enumerate(("before", "after"))}
    save_json(HERE / "pier-diagnosis.json", out)


if __name__ == "__main__":
    main()

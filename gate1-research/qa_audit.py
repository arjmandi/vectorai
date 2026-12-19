"""Dev numerical convergence, conditional reproducibility and off-row Jacobian checks."""

from copy import deepcopy
from time import perf_counter as clock

import numpy as np
from qa_data import ROOT, cohorts
from qa_encode import encode
from qa_flow import probability
from qa_head import inverse
from qa_law import Calibrated
from qa_pilot import objects
from qa_rate import combine, write
from qa_train import learned

from common import save_json


def audit(f):
    x = f.x0.astype(float)
    p = probability(x)
    i = int(np.argmin(p.max(1)))
    order = np.argsort(p[i])[-2:]
    v = np.zeros_like(x)
    v[i, order] = [2**-0.5, -(2**-0.5)]
    checks = []
    for h in (1.0e-2, 1.0e-3):

        def deriv(v, h=h):
            y = (f.f(x + h * v) - f.f(x - h * v)) / (2 * h)
            return y - y.mean(1, keepdims=True)

        a = deriv(v)
        a[i] = 0
        norm = np.linalg.norm(a)
        u = a / max(norm, 1.0e-12)
        b = deriv(u)
        outside = np.r_[0 : len(a)] // 128 != i // 128
        checks.append(
            dict(
                step=h,
                chosen=i,
                contrast=order.tolist(),
                offrow=float(norm),
                reverse=float((b * v).sum()),
                outside=float(np.linalg.norm(a[outside])),
                difference=float((a * u).sum() - (b * v).sum()),
            )
        )
    return checks


def main():
    t0 = clock()
    m, reader, p, tok = objects()
    p = combine(p)
    high = deepcopy(m).double()
    laws = learned()
    data = cohorts(tok)["dev"]
    summary = []
    for i, cap in [(0, 2048), (14, 1536), (5, 1280)]:
        doc = data[i]
        h = encode(m, doc.ids)
        w, c = write(h, p, cap=cap)
        f = Calibrated(w, p, m, laws)
        ref = Calibrated(w, p, high, laws)
        ref.x0 = ref.x0.astype("f8")
        chk = audit(ref)
        print(i, cap, chk, flush=True)
        r = ref.result("ode", steps=16)
        z = ref.lift(r)
        top = reader.labels(inverse(z, p))
        row = dict(
            i=i,
            cap=cap,
            uid=doc.uid,
            cost=c,
            jacobian=chk,
            ref_rrse=float(np.linalg.norm(z - h) / np.linalg.norm(h)),
            eval=[],
        )
        for name, steps in [
            ("double", 8),
            ("single", 1),
            ("single", 2),
            ("single", 3),
            ("single", 4),
            ("single", 8),
        ]:
            obj = ref if name == "double" else f
            v = obj.result("ode", steps=steps)
            a = obj.lift(v)
            ids = reader.labels(inverse(a, p))
            error = float(np.linalg.norm(a - z) / np.linalg.norm(z))
            facts = int(np.sum(v.argmax(1) != r.argmax(1)))
            d = dict(
                precision=name,
                steps=steps,
                rrse=float(np.linalg.norm(a - h) / np.linalg.norm(h)),
                error=error,
                changes=int((top != ids).sum()),
                candidate_changes=facts,
            )
            print(
                i,
                cap,
                name,
                steps,
                round(error, 9),
                d["changes"],
                facts,
                round(clock() - t0, 1),
                flush=True,
            )
            row["eval"].append(d)
        summary.append(row)
        save_json(ROOT / "qa-audit.json", summary)


if __name__ == "__main__":
    main()

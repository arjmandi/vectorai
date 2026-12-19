"""Dry run the full reader for one seen textbook passage and every endpoint family."""

from time import perf_counter as clock

import numpy as np
import qa_direct
import qa_rate
from qa_data import ROOT, cohorts
from qa_direct_fit import assets
from qa_encode import encode
from qa_isolate import worker
from qa_law import Calibrated
from qa_metrics import metrics
from qa_pilot import objects
from qa_train import learned

from common import save_json


def main():
    m, reader, p, tok = objects()
    p = qa_rate.combine(p)
    stat = assets()
    laws = learned()
    doc = cohorts(tok, True)["dev"][0]
    h = encode(m, doc.ids)
    qs = [q["question"] for q in doc.question_rows]
    start = clock()
    out = {}
    base, rate = qa_rate.write(h, p)
    with worker() as client:
        for mode in (
            "local",
            "once",
            "ode",
            "one",
            "fixed",
            "stack",
            "deep",
            "tied",
            "depth",
            *qa_direct.MODES,
        ):
            if mode in qa_direct.MODES:
                w, c = qa_direct.fit(h, stat, mode, 2048)
                z = qa_direct.solve(w, stat)
            else:
                w, c = qa_rate.relabel(base, mode), rate
                z = Calibrated(w, p, m, laws).solve()
            r = client.ask(w, qs)
            row, trace = metrics(doc, tok, r["ids"], r["positions"], True)
            err = np.linalg.norm(r["y"] - h) / np.linalg.norm(h)
            discrepancy = np.max(np.abs(r["y"] - z))
            print(
                mode,
                round(float(err), 6),
                row["top1"],
                row["verified"],
                float(discrepancy),
                round(float(r["read_s"]), 3),
                round(clock() - start, 1),
                flush=True,
            )
            out[mode] = dict(
                cost=c,
                **row,
                trace=trace,
                rrse=float(err),
                worst=float(discrepancy),
                peak=int(r["peak"]),
                **{k: float(r[k]) for k in ("read_s", "solve_s", "lex_s", "qa_s")},
            )
            assert discrepancy < 1.0e-4
            save_json(ROOT / "qa-smoke.json", out)


if __name__ == "__main__":
    main()

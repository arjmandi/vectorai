"""One diagnosed false recurrence. Replace the return path everywhere, including correct sites."""

from time import perf_counter as clock

import numpy as np
import torch
from cavity_law import infer
from schedule_sender import seen
from surface_fit import ROOT

from common import save_json


def main():
    torch.set_num_threads(1)
    start = clock()
    tok, p, public, raw, pkt, j = seen()
    group = p["groups"][pkt["g"]]
    k = 212
    alt = tok.encode(" plenty", add_special_tokens=False).ids[0]

    def choice(i, q):
        loc = int(q[i].argmax())
        label = group[i, loc]
        return dict(
            i=i,
            output=tok.decode([int(label)]),
            correct=bool(label == raw[i]),
            right_mass=float(q[i, group[i] == raw[i]].sum()),
            wrong_mass=float(q[i, group[i] == alt].sum()),
        )

    rows = []
    for profile in ("full", "flat", "rise", "fall"):
        for policy in ("ordinary", "hold", "omit", "external"):
            results = []
            for kind, n, dtype in (
                ("field", 8, torch.float32),
                ("field", 32, torch.float64),
                ("single", 1, torch.float32),
                ("time", 16, torch.float32),
                ("phase", 8, torch.float32),
                ("stack", 4, torch.float32),
            ):
                t = clock()
                q, info = infer(pkt, p, public, profile, kind, n, dtype=dtype, policy=policy)
                y = group[np.arange(len(raw)), q.argmax(1)]
                rec = dict(
                    mode=kind,
                    n=n,
                    recipient=choice(j, q),
                    sender=choice(k, q),
                    correct=int((y == raw).sum()),
                    elapsed_s=clock() - t,
                    **info,
                )
                if kind == "field" and n == 8:
                    comp = q
                if kind == "field" and n == 32:
                    rec.update(
                        relative=float(np.linalg.norm(comp - q) / np.linalg.norm(q)),
                        decisions=int((comp.argmax(1) != q.argmax(1)).sum()),
                    )
                    print(
                        profile,
                        policy,
                        rec["recipient"]["output"],
                        rec["sender"]["output"],
                        rec["correct"],
                        rec["decisions"],
                        flush=True,
                    )
                results.append(rec)
            rows.append(dict(profile=profile, policy=policy, results=results))
    save_json(
        ROOT / "cavity-probe.json",
        dict(i=1, version="markers", cap=448, n=len(raw), rows=rows, elapsed_s=clock() - start),
    )


if __name__ == "__main__":
    main()

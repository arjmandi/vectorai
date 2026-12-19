"""One fixed development record. Are neighboring observations informative about the lost text?"""

import json
from time import perf_counter as clock

import numpy as np
import torch
from drop_planes import inputs
from qa_rate import combine
from relation_blocks import collection
from relation_fit import loaded
from relation_law import NEW, model, posterior
from relation_wire import read
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from turn_public import assets

from common import save_json, verify


def example():
    tok, p, d = inputs()
    p = combine({**p, **assets()})
    doc = collection(tok)[0]["dev"][0]
    pilot = json.loads((ROOT / "relation-pilot.json").read_text())
    assert doc.uid == pilot["uid"]
    w = verify(
        CACHE / "relation-pilot" / "repeat", pilot["outcomes"]["repeat"]["sha256"]
    ).read_bytes()
    pkt = read(w, p)
    net = model(d, loaded())
    return pkt, p, net, tok, doc


def main():
    torch.set_num_threads(2)
    pkt, p, net, tok, doc = example()
    y = doc.ids
    g = pkt["g"]
    ref = p["groups"][g]
    truth = ref == y[:, None]
    baseline = posterior(pkt, p, net, "repeat")[0]
    old = ref[np.arange(len(y)), baseline.argmax(1)] == y
    log = []
    experiments = [(k, {}) for k in ("row", "once", "repeat", "fast", *NEW)]
    experiments.extend(("field", dict(weight=k)) for k in (0.25, 1.0, 1.5))
    experiments.extend(("field", dict(temper=k)) for k in (0.0, 0.4, 1.0))
    for mode, opt in experiments:
        t = clock()
        q, calls = posterior(pkt, p, net, mode, **opt)
        dt = clock() - t
        chosen = ref[np.arange(len(y)), q.argmax(1)]
        correct = chosen == y
        mass = np.sum(q * truth, 1)
        pctl = np.percentile(mass, [1, 5, 50])
        rank = 1 + (q > mass[:, None]).sum(1)
        item = dict(
            method=mode,
            config=opt,
            calls=calls,
            elapsed_s=dt,
            n=len(y),
            correct=int(correct.sum()),
            repaired=int((correct & ~old).sum()),
            spoiled=int((~correct & old).sum()),
            nll=float(-np.log(np.maximum(mass, 1.0e-30)).mean()),
            quantiles=pctl.tolist(),
            rank66=int(rank[66]),
            mass66=float(mass[66]),
            restored=decoded(tok, chosen[62:68]),
            errors=np.flatnonzero(~correct).tolist(),
        )
        log.append(item)
        print(
            mode,
            opt,
            round(dt, 3),
            item["correct"],
            item["repaired"],
            item["spoiled"],
            round(item["nll"], 4),
            item["rank66"],
            item["restored"],
            flush=True,
        )
    save_json(ROOT / "relation-probe.json", log)


if __name__ == "__main__":
    main()

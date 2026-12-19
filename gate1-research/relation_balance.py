"""One source. Which ambiguous signs and poorly measured contrasts survive changing priors?"""

import numpy as np
from confidence_blend import signal
from relation_blocks import collection
from relation_fit import loaded
from relation_law import model, posterior
from relation_order import shortest
from relation_order_fit import loaded as order_model
from relation_wire import PROFILES, read, write
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_wire import values
from turn_write import shared

from common import save_json


def tally(settings, p, doc, pkt, c, public):
    g = pkt["g"]
    ref = p["groups"][g]
    truth = ref == doc.ids[:, None]
    signs = pkt["signs"]
    expected = values(p, g, pkt["level"], pkt["gain"])["expected"]
    matches = (((expected >= 0) == (signs[:, None] > 0)) | (signs[:, None] == 0)).all(2) & p[
        "valid"
    ][g]
    compatible = (matches & truth).any(1)
    count = matches.sum(1)
    item = dict(
        **settings,
        bytes=c["regions"],
        signs=c["signs"],
        minimum=c["minimum"],
        maximum=c["maximum"],
        compatible=int(compatible.sum()),
        ambiguous=int((compatible & (count > 1)).sum()),
        sole=int((compatible & (count == 1)).sum()),
        n=len(g),
        outcomes={},
    )
    for method in ("row", "single", "stack", "field"):
        q, _ = posterior(pkt, p, public, method)
        y = ref[np.arange(len(g)), q.argmax(1)]
        errors = y != doc.ids
        item["outcomes"][method] = dict(
            errors=int(errors.sum()),
            tied=int((errors & compatible & (count > 1)).sum()),
            incompatible=int((errors & ~compatible).sum()),
            unique=int((errors & compatible & (count == 1)).sum()),
            nll=float(-np.log(np.maximum(1.0e-30, (q * truth).sum(1))).mean()),
            publisher=bool(np.all(~errors[62:68])),
            sites=np.flatnonzero(errors).tolist(),
        )
    print(
        *settings.values(),
        item["ambiguous"],
        len(g) - item["compatible"],
        *[r["errors"] for r in item["outcomes"].values()],
        flush=True,
    )
    return item


def main():
    m, tok, p, d, _, _ = shared()
    p.update(order_model())
    doc = collection(tok)[0]["dev"][0]
    h = context(m, embeddings(m)[doc.ids])
    public = model(d, loaded())
    log = []
    for mix in (0.7, 0.9):
        g, x, _ = signal(h, m, p, d, mix)
        region = shortest(g, p)
        for cap in (2048, 1792):
            for level, gain, slope in [(1, 6, 12.0), (1, 12, 12.0), (1, 12, 24.0), (2, 12, 24.0)]:
                for profile in PROFILES:
                    settings = dict(
                        mix=mix, cap=cap, level=level, gain=gain, slope=slope, profile=profile
                    )
                    w, c = write(
                        p,
                        g,
                        x,
                        cap,
                        level=level,
                        gain=gain,
                        slope=slope,
                        region=region,
                        profile=profile,
                    )
                    pkt = read(w, p)
                    assert pkt["profile"] == profile and np.array_equal(g, pkt["g"])
                    log.append(tally(settings, p, doc, pkt, c, public))
    save_json(ROOT / "relation-balance.json", log)


if __name__ == "__main__":
    main()

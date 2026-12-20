"""Form and test both development sketches before constructing any prompts."""

import hashlib
import resource
from time import perf_counter as clock

import numpy as np
from front_write import RATES, STYLES, encode, observe
from modifier_wire import dictionary, read
from relation_order_fit import loaded
from scope_sources import VERSIONS, prepare
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_write import shared, sq

from common import digest, save_json

DEST = CACHE / "front-dev"


def checked(path, frame, raw, tok, p, bank):
    g, _, est, pre = frame
    pkt, _ = read(path.read_bytes(), p, bank)
    if not np.array_equal(g, pkt["g"]):
        raise ValueError("Region decoding failed")
    outside = np.flatnonzero((p["groups"][pkt["g"]] != raw[:, None]).all(1))
    first = None
    if len(outside):
        j = int(outside[0])
        first = dict(
            j=j, required=decoded(tok, raw[j : j + 1])[:40], read=decoded(tok, est[j : j + 1])[:40]
        )
    return dict(
        sha256=digest(path),
        pre_s=pre,
        label_errors=int((est != raw).sum()),
        excluded=len(outside),
        example=first,
    )


def main():
    start = clock()
    m, tok, p, d, *_ = shared()
    m.requires_grad_(False)
    p.update(loaded())
    seen, metadata = prepare(tok)
    bank = dictionary(tok)
    rows = []
    for i, doc in enumerate(seen["dev"]):
        for v in VERSIONS:
            raw = doc[v]
            t = clock()
            h = context(m, embeddings(m)[raw])
            dt = clock() - t
            signals, history = observe(h, m, p, d)
            item = dict(
                i=i,
                version=v,
                uid=metadata["dev"][i]["uids"][v],
                n=len(raw),
                encoder_s=dt,
                target=hashlib.sha256(h.tobytes()).hexdigest(),
                center=sq(h - h.mean(0, dtype="f8")),
                history=history,
            )
            for cap in RATES:
                folder = DEST / f"{i}-{v}-{cap}"
                folder.mkdir(parents=True, exist_ok=True)
                arms = {}
                for kind in STYLES:
                    frame = signals[kind]
                    w, rate, seconds = encode(*frame[:2], p, bank, cap)
                    path = folder / kind
                    path.write_bytes(w)
                    stats = checked(path, frame, raw, tok, p, bank)
                    arms[kind] = dict(rate=rate, encode_s=seconds, **stats)
                rows.append(dict(**item, cap=cap, arms=arms))
            print(
                i,
                v,
                history["changed"],
                arms["base"]["excluded"],
                arms["checked"]["excluded"],
                arms["checked"]["label_errors"],
                round(clock() - start, 1),
                flush=True,
            )
    save_json(
        ROOT / "front-records.json",
        dict(
            rows=rows,
            time_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

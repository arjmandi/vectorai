"""An ordinary 2,048-byte write of every paragraph of the first development item."""

import hashlib
import json
import resource
from time import perf_counter as clock

from front_write import encode, observe
from hop_split import SPLIT, take
from modifier_wire import dictionary
from relation_assets import shared
from relation_static import STATIC, fit
from string_wire import KEYS, tag
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_trial import bytecheck
from turn_write import sq

from common import digest, save_json

CAP = 2048
FOLDER = CACHE / "hop-pilot"
SPEC = ROOT / "hop-write.json"
ARMS = ("field", "single", *(k for k in KEYS if k not in ("field", "single")), *STATIC)


def write(h, assets, cap, arms=ARMS):
    m, _, p, d, static, nets, _, bank = assets
    signals, trace = observe(h, m, p, d)
    g, x, _, prior = signals["checked"]
    raw, rate, encoding = encode(g, x, p, bank, cap)
    out = {}
    for arm in arms:
        t = clock()
        if arm in STATIC:
            w, stat = fit(h, static, nets, arm, cap)
            pre = 0.0
        else:
            w = tag(raw, arm, "valid")
            pre = prior + encoding
            stat = rate
        extra = clock() - t
        if len(w) != cap:
            raise ValueError("Invalid budget")
        item = dict(rate=stat, pre_s=pre, fit_s=extra, write_s=pre + extra)
        bytecheck(item, cap)
        out[arm] = w, item
    return out, trace


def main():
    start = clock()
    assets = shared()
    m, tok, *_ = assets
    m.requires_grad_(False)
    assets = (*assets, dictionary(tok))
    info, _, raw = next(take(tok, json.loads(SPLIT.read_text()), "dev"))
    t = clock()
    h = context(m, embeddings(m)[raw])
    dt = clock() - t
    print(info["i"], info["n"], round(dt, 2), flush=True)
    records, trace = write(h, assets, CAP)
    FOLDER.mkdir(exist_ok=True, parents=True)
    checked = {}
    for arm, (w, item) in records.items():
        path = FOLDER / arm
        path.write_bytes(w)
        checked[arm] = dict(sha256=digest(path), **item)
    save_json(
        SPEC,
        dict(
            source=info,
            elapsed_s=clock() - start,
            encoder_s=dt,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            target=hashlib.sha256(h.tobytes()).hexdigest(),
            energy=sq(h),
            center=sq(h - h.mean(0, dtype="f8")),
            history=trace,
            packets=checked,
            cap=CAP,
        ),
    )
    print(
        len(records),
        trace["initial_sse"],
        trace["final_sse"],
        round(clock() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    main()

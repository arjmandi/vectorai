"""First source only. Write from hidden states, compare only after restoring the packet."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from contrast_wire import encode, restore
from front_read import SHEET
from relation_assets import shared
from scope_sources import prepare
from sketch_wire import prefix
from string_screen import source
from surface_fit import CACHE, ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_write import sq

from common import digest, save_json, verify

GUIDES = ("single", "field", "prior", "stack", "phase", "time", "long", "frozen")
WIDTH = 64
DEST = CACHE / "contrast-pilot"


def inspect_case(raw, info, h, assets, base, guide, depth):
    m, tok = assets[:2]
    t = clock()
    w, rate = encode(base, assets, guide, depth, WIDTH, h)
    dt = clock() - t
    if len(w) != 448:
        raise ValueError("Wrong packet")
    path = DEST / (guide + "-" + str(depth))
    path.write_bytes(w)
    checksum = digest(path)
    t = clock()
    guess, frame, axes = restore(verify(path, checksum).read_bytes(), assets)
    decode = clock() - t
    t = clock()
    y = context(m, embeddings(m)[guess])
    lift = clock() - t
    good = guess == raw
    active = np.arange(frame.labels.shape[1])[None, :] < (1 << frame.order[:, None])
    hit = ((frame.labels == raw[:, None]) & active).any(1)
    if np.any(good & ~hit):
        raise ValueError("Exceeded shortlist")
    wrong = np.flatnonzero(~good)
    examples = []
    for j in wrong[:3]:
        examples.append(
            dict(
                site=int(j),
                measured=int(frame.order[j]),
                hit=bool(hit[j]),
                required=decoded(tok, raw[j : j + 1]),
                read=decoded(tok, guess[j : j + 1]),
            )
        )

    less = 0
    for j in np.flatnonzero(hit & (frame.order > 0)):
        ix = int(np.flatnonzero(frame.labels[j] == raw[j])[0])
        delta = np.linalg.norm(h[j].astype(float) - frame.features[j, ix])
        gap = min(r[-1] for r in axes if r[0] == j)
        if delta < gap:
            if not good[j]:
                raise ValueError("Broken margin certificate")
            less += 1
    return dict(
        guide=guide,
        depth=depth,
        rate=rate,
        sha256=checksum,
        write_s=dt,
        decode_s=decode,
        lift_s=lift,
        correct=int(good.sum()),
        covered=int(hit.sum()),
        guaranteed=less,
        active=len(frame.site),
        support=int(all(good[a:b].all() for a, b in info["supports"])),
        marker=[decoded(tok, guess[a:b]) for a, b in info["spans"]["adv"]],
        sse=sq(h - y),
        examples=examples,
    )


def main():
    start = clock()
    assets = shared()
    m, tok = assets[:2]
    m.requires_grad_(False)
    docs, meta = prepare(tok)
    row = json.loads(SHEET.read_text())["rows"][0]
    if (row["i"], row["version"], row["cap"]) != (0, "original", 448):
        raise ValueError("Wrong pilot")
    raw = docs["dev"][0]["original"]
    h = context(m, embeddings(m)[raw])
    if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
        raise ValueError("Target changed")
    base = prefix(source(row), WIDTH)
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for depth in (2, 1, 3):
        for guide in GUIDES:
            r = inspect_case(raw, meta["dev"][0], h, assets, base, guide, depth)
            rows.append(r)
            print(
                depth,
                guide,
                r["covered"],
                r["correct"],
                r["support"],
                round(clock() - start, 1),
                flush=True,
            )
    candidate = row["arms"]["checked"]
    save_json(
        ROOT / "contrast-pilot.json",
        dict(
            rows=rows,
            center=row["center"],
            source=row["uid"],
            target=row["target"],
            prefix_s=candidate["pre_s"] + candidate["encode_s"],
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            elapsed=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()

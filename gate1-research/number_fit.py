"""State-only application loss over the unchanged, paid date-reading menu."""

import argparse
import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from counter_check import packet, selected
from counter_data import MANIFEST, split
from counter_reader import DIRECT, METHODS, probability, tag
from counter_trial import SIDES, names
from counter_write import ARMS, MENU, prepare
from relation_assets import shared
from relation_static import STATIC, fit, solve
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_trial import bytecheck
from turn_wire import initial
from turn_write import sq

from common import digest, save_json, verify

RATES = (768, 704)
AIMS = ("base", "digits")


def flags(tok):
    def numeric(j):
        return any(letter.isdecimal() for letter in tok.decode([j], skip_special_tokens=False))

    return np.array([numeric(j) for j in range(tok.get_vocab_size())], bool)


def costs(z, h, energy, ids, labels, mask):
    changed = ids != labels
    mismatch = int(changed.sum())
    miss = int((changed & (mask[labels] | mask[ids])).sum())
    sse = sq(z - h)
    return dict(
        sse=sse, mismatch=mismatch, digit_mismatch=miss, loss=sse / energy + mismatch / len(h)
    )


def key(item, aim):
    if aim not in AIMS:
        raise ValueError("Invalid purpose")
    return (item["digit_mismatch"] if aim == "digits" else 0, item["loss"])


def select(choices, aim):
    return min(range(len(choices)), key=lambda j: key(choices[j], aim))


def write(h, assets, cap, flags):
    m, _, p, d, static, nets, public = assets
    labels, energy, candidates, pre = prepare(h, m, p, d, cap)
    heads = {a: {} for a in AIMS}
    for mode in METHODS:
        start = clock()
        fits = []
        for _, _, pkt in candidates:
            q, calls = probability(pkt, p, public, mode)
            for soft in (False, True):
                x, ids = initial(pkt["g"], p, q, embeddings(m), soft)
                loss = costs(context(m, x), h, energy, ids, labels, flags)
                fits.append(
                    dict(**loss, calls=calls, soft=soft, profile=pkt["profile"], shift=pkt["shift"])
                )
        fit_s = clock() - start
        for aim in AIMS:
            t = clock()
            j = select(fits, aim)
            w, rate, _ = candidates[j // 2]
            buf = tag(w, mode, fits[j]["soft"])
            total = fit_s + clock() - t
            record = dict(
                index=j,
                rate=rate,
                **fits[j],
                choices=fits,
                fit_s=total,
                pre_s=pre,
                write_s=pre + total,
            )
            heads[aim][mode] = (buf, record)
    for mode in STATIC:
        start = clock()
        buf, rate = fit(h, static, nets, mode, cap)
        y = solve(buf, static, nets)
        elapsed = clock() - start
        for aim in AIMS:
            heads[aim][mode] = (
                buf,
                dict(rate=rate, sse=sq(y - h), pre_s=0.0, fit_s=elapsed, write_s=elapsed),
            )
    return heads, dict(
        digits=int(flags[labels].sum()),
        estimated=hashlib.sha256(labels.astype("<i4").tobytes()).hexdigest(),
    )


def location(i, cap, side):
    label = f"{i:02}-{cap}-{side}"
    return ROOT / "number-dev-writes" / f"{label}.json", CACHE / "numbers" / label


def checked(row, meta, i, side, cap, folder):
    uid = meta["uid" if side == "before" else "alternate"]
    if (row["i"], row["uid"], row["cap"], row["side"], row["n"]) != (i, uid, cap, side, meta["n"]):
        raise ValueError("Wrong source")
    if set(row["modes"]) != set(AIMS):
        raise ValueError("Missing aim")
    for aim, policy in row["modes"].items():
        if set(policy["outcomes"]) != set(ARMS):
            raise ValueError("Incomplete fits")
        for mode, trial in policy["outcomes"].items():
            c = trial["write"]
            bytecheck(c, cap)
            if folder is not None:
                data = verify(folder / aim / mode, trial["sha256"]).read_bytes()
                packet(data, mode, c, row["n"], cap)
            if mode in METHODS:
                fits = c["choices"]
                if (
                    len(fits) != len(MENU) * 2
                    or fits != row["modes"]["base"]["outcomes"][mode]["write"]["choices"]
                ):
                    raise ValueError("Fit menu differs")
                if aim == "base":
                    selected(mode, c, row["n"], row["center"])
                j = select(fits, aim)
                if c["index"] != j or any(c[k] != v for k, v in fits[j].items()):
                    raise ValueError("Incorrect application choice")
                if not all(0 <= x["digit_mismatch"] <= x["mismatch"] <= row["n"] for x in fits):
                    raise ValueError("Invalid error counts")
            elif trial != row["modes"]["base"]["outcomes"][mode]:
                raise ValueError("State controls changed")
        winner = min(DIRECT, key=lambda k: key(policy["outcomes"][k]["write"], aim))
        if policy["selected"] != winner:
            raise ValueError("Selection mismatch")
    if i == 0 and cap == 768:
        reference = json.loads(names("dev", 0, 768)[0].read_text())["sides"][side]
        if row["target"] != reference["target"]:
            raise ValueError("Frozen states changed")
        for k, r in reference["outcomes"].items():
            if row["modes"]["base"]["outcomes"][k]["sha256"] != r["sha256"]:
                raise ValueError(f"Original pilot differs at {k}")


def encode(i, side, doc, assets, cap, marker, folder):
    start = clock()
    h = context(assets[0], embeddings(assets[0])[doc.ids])
    encoded = clock() - start
    aims, info = write(h, assets, cap, marker)
    modes = {}
    for aim, records in aims.items():
        dest = folder / aim
        dest.mkdir(exist_ok=True, parents=True)
        items = {}
        for name, (w, trial) in records.items():
            (dest / name).write_bytes(w)
            items[name] = dict(sha256=digest(dest / name), write=trial)
        winner = min(DIRECT, key=lambda k: key(items[k]["write"], aim))
        modes[aim] = dict(outcomes=items, selected=winner)
    return dict(
        i=i,
        side=side,
        uid=doc.uid,
        n=len(h),
        cap=cap,
        source_bytes=len(doc.text.encode()),
        encoded_s=encoded,
        target=hashlib.sha256(h.tobytes()).hexdigest(),
        energy=sq(h),
        center=sq(h - h.mean(0, dtype="f8")),
        modes=modes,
        **info,
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    assets = shared()
    tok = assets[1]
    docs, spec = split(tok)
    t = clock()
    marker = flags(tok)
    setup = clock() - t
    count = 1 if args.pilot else len(docs["dev"])
    packets = []
    for i, pair in enumerate(docs["dev"][:count]):
        meta = spec["dev"]["rows"][i]
        for cap in RATES:
            for side, doc in zip(SIDES, pair, strict=True):
                path, folder = location(i, cap, side)
                if path.exists():
                    row = json.loads(path.read_text())
                    checked(row, meta, i, side, cap, folder)
                else:
                    row = encode(i, side, doc, assets, cap, marker, folder)
                    checked(row, meta, i, side, cap, folder)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".json.part")
                    save_json(tmp, row)
                    tmp.replace(path)
                packets.append(dict(path=path.name, sha256=digest(path)))
                print(i + 1, count, cap, side, len(packets), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / ("number-fit-pilot.json" if args.pilot else "number-fit.json"),
        dict(
            manifest=digest(MANIFEST),
            source=digest(ROOT / "number_fit.py"),
            labels=int(marker.sum()),
            flag_bytes=marker.nbytes,
            flag_seconds=setup,
            flag_hash=hashlib.sha256(marker.tobytes()).hexdigest(),
            receipts=packets,
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()

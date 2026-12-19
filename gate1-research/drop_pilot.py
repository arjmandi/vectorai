"""Only the 16 development units. Diagnostics before lifting the winners to contextual states."""

from time import perf_counter as clock

import numpy as np
from drop_data import split
from pool_features import prepare
from pool_field import Field, identify
from pool_wire import basis, features, pack_observations, read
from qa_rate import combine
from surface_fit import ROOT, objects
from surface_grade import decoded
from surface_map import project
from surface_public import context, embeddings
from surface_regions import load
from surface_wire import pack, unpack

from common import save_json

RATES = (13, 16, 2048)
DIV = (16, 8, 4, 2)


def capacity(n, rate):
    return 2048 if rate == 2048 else 32 + (rate * n + 7) // 8


def amount(n, div):
    return max(8, 8 * ((n + 4 * div) // (8 * div)))


def summary(g, x, u, truth, cap, p, d, slope=6.0):
    y, c = pack(g, x, p, cap, slope=slope)
    prefix = unpack(y, p)
    ids, z = basis(p, prefix)
    right = ids[:, 0] == truth
    ranks = ids == truth[:, None]
    result = dict(
        cap=cap,
        rate=c,
        row=int(right.sum()),
        two=int(ranks[:, :2].any(1).sum()),
        ten=int(ranks.any(1).sum()),
        profiles={},
    )
    for div in DIV:
        b = amount(len(g), div)
        data = features(g, x, u, d, p, cap, b, slope=slope)
        aligned = data["ids"][:, :2] == truth[:, None]
        raw = data["z"] < 0.0
        mode = data["ids"][np.arange(len(g)), raw.astype(int)]
        card = result["profiles"][str(div)] = dict(
            bits=b,
            unary=data["rate"]["unary"],
            initial=int(aligned[:, 0].sum()),
            top2=int(aligned.any(1).sum()),
            oracle_contrast=int((mode == truth).sum()),
            events=int(raw.sum()),
            gain={},
        )
        for kind, names in (
            ("minimum", ("once", "field", "bp", "damped", "cover", "forced")),
            ("separate", ("individual",)),
        ):
            wire = pack_observations(data, p, kind, names[0])
            rec = read(wire, p)
            f = Field(rec)
            if kind == "minimum":
                possible, forced, ok = identify(f.pairs, f.observation)
                assert ok
                card.update(possible=int(possible.sum()), forced=int(forced.sum()))
            for name in names:
                mask = f.predict(name)
                pred = f.output(mask)
                card["gain"][name] = dict(
                    correct=int((pred == truth).sum()),
                    missed=int((raw & ~mask).sum()),
                    extra=int((~raw & mask).sum()),
                    changes=int(mask.sum()),
                )
    return result


def main():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    sources, _ = split(tok)
    records = []
    for i, doc in enumerate(sources["dev"]):
        start = clock()
        h = context(m, embeddings(m)[doc.ids])
        g, x, u = prepare(h, m, p, d)
        _, a, e = project(h, m, p, d)
        truth = doc.ids
        hit = (p["groups"][g] == truth[:, None]).any(1)
        row = dict(
            i=i,
            group=doc.group,
            n=len(truth),
            uid=doc.uid,
            bytes=len(doc.text.encode()),
            group_hits=int(hit.sum()),
            five=int((a == truth[:, None]).any(1).sum()),
            nearest=int((a[np.arange(len(a)), e.argmin(1)] == truth).sum()),
            missing=[
                dict(pos=int(j), target=decoded(tok, truth[j : j + 1]))
                for j in np.flatnonzero(~hit)[:4]
            ],
            rates={},
        )
        print(i, len(g), row["five"], row["nearest"], row["group_hits"], flush=True)
        for rate in RATES:
            cap = capacity(len(g), rate)
            z = row["rates"][str(rate)] = summary(g, x, u, truth, cap, p, d)
            print(
                rate,
                z["row"],
                *[v["gain"]["field"]["correct"] for v in z["profiles"].values()],
                flush=True,
            )
        row.update(elapsed_s=clock() - start)
        records.append(row)
    save_json(ROOT / "drop-pilot.json", records)


if __name__ == "__main__":
    main()

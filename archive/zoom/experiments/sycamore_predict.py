"""Unmarked predictors only. All candidates use original book coordinates."""

import sys
from time import perf_counter as clock

import numpy as np

from src.guten import check
from src.guten_bank import assemble
from src.guten_clauses import inputs as geometry
from src.guten_estimate import TARGETS, choice, join_outputs
from src.sumac_data import table
from src.sycamore_display import create, registered
from src.sycamore_fit import BASE, HOME, METHODS
from src.sycamore_probe import KINDS, intervals, regions
from src.tulip import digest, save
from src.tulip_forecast import indices
from src.velocity_store import check_seals

from .common import write
from .sycamore_fit import Models, local, look, observed, stage
from .tulip_fit import Model
from .tulip_predict import fetch


def get(models, mode, k, x):
    if mode == "prior":
        return models[mode].predict(BASE, "extent" if k == "base" else k, x)
    return models[mode].predict(k, x)


def heads(mode):
    return METHODS if mode != "prior" else ("base",)


def validate(out, ptr):
    for mode in (*KINDS, "prior"):
        ids = out[mode + "_ids"]
        z = out[mode + "_location"]
        check(ids.shape == z.shape == (30, 8) and np.isfinite(z).all())
        check(
            (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
            and (ids >= 0).all()
            and (ids < 32).all()
        )
        for k in heads(mode):
            key = mode + "_" + k
            a, b = np.moveaxis(out[key + "_span"], -1, 0)
            p = out[key + "_mass"]
            check(
                a.shape == p.shape == (30, 8, 32)
                and (a < b).all()
                and (a >= 0).all()
                and (b <= ptr[-1]).all()
            )
            check(np.array_equal(ptr.searchsorted(a, "right"), ptr.searchsorted(b - 1, "right")))
            check((p >= 0).all() and np.allclose(p.sum(2), 1.0, atol=1.0e-10, rtol=0.0))
    return out


def predict(data, s, q, z, models, audit):
    _, _, _, _, slot, _, shelf, *_ = data
    shared, profile = observed(data, s)
    geo = geometry(shelf)
    probes = {k: look(q, z, k) for k in KINDS}
    top = {}
    output = {}
    info = {}
    for mode in models:
        x = shared if mode == "prior" else regions(shared, data, probes[mode])
        pred = join_outputs({k: get(models, mode, k, x) for k in TARGETS})["mix"]
        top[mode] = choice(pred, keep=8)[0]
        output[mode + "_ids"] = top[mode]
        output[mode + "_location"] = np.take_along_axis(pred, top[mode], axis=1)
    rows, cols, at = indices(slot.shape, top)
    base = local(data, profile, geo, rows, cols)
    info.update(blocks=len(rows), intervals=len(base.x))
    for mode in models:
        ix = at[np.arange(30)[:, None], top[mode]]
        check((ix >= 0).all())
        x = base if mode == "prior" else intervals(base, data, probes[mode], rows, cols)
        if audit:
            a, b, _ = indices(slot.shape, {mode: top[mode]})
            single = local(data, profile, geo, a, b)
            if mode != "prior":
                single = intervals(single, data, probes[mode], a, b)
            check(x.names == single.names and np.array_equal(base.sizes[at[a, b]], single.sizes))
        for k in heads(mode):
            key = mode + "_" + k
            scores = get(models, mode, k, x)
            raw = assemble((len(rows),), x, scores)
            if audit:
                alt = assemble((len(a),), single, get(models, mode, k, single))
                check(all(np.array_equal(raw[i][at[a, b]], alt[i]) for i in raw))
            output[key + "_span"] = raw["extent"][ix]
            output[key + "_mass"] = raw["mass"][ix]
            info[key + "_retained"] = float(raw["kept"][ix].mean())
    # Count decisions before treating any residual as fallback.
    raw_cuts = sum(len(w["cuts"]) for w in z)
    stops = sum(int(r.measured.sum()) for p in probes["copy"] for r in p.trace)
    from src.hazel import END

    check(stops == sum(int((w["cuts"][:, 3] != END).sum()) for w in z))
    info.update(
        cuts=raw_cuts,
        observed=stops,
        censored=raw_cuts - stops,
        tail=np.mean([r.residual for p in probes["copy"] for r in p.trace]),
    )
    return validate(output, shelf.ptr), probes["copy"], info


def name(split, kind, book):
    return HOME / (f"{split}-{kind}-{book}.npz")


def selection(split):
    if split != "test":
        return None
    check_seals("SYCAMORE-SELECTED")
    return table("sycamore_choice")[0]["policy"]


def open_views(split, m, row):
    f = name(split, "views", m["book"])
    check(m["book"] == row["book"] and m["input"] == row["input"] and digest(f) == row["views_sha"])
    with np.load(f) as z:
        result = dict(z)
    check(result["names"].tolist() == list(registered(selection(split))))
    return result


def decide(split, action):
    check(split in ("pilot", "val", "test") and action in ("export", "verify"))
    base = (
        "SYCAMORE-DECISION-PLAN",
        "SYCAMORE-FORECAST-CODE",
        "SYCAMORE-DISPLAY",
        "SYCAMORE-FIT-CODE",
        "SYCAMORE-MODEL",
        "SYCAMORE-INPUT",
        "TULIP-FITTED",
        "AZALEA-DISPLAY-CODE",
    )
    pilot = split == "pilot"
    kind = "PILOT" if pilot else "TRAIN"
    check_seals(*base, *["SYCAMORE-" + kind + "-" + m.upper() for m in KINDS])
    if not pilot:
        check_seals("TULIP-" + split.upper() + "-SPANS", "SYCAMORE-PILOT-VIEWS")
    if action == "verify":
        check_seals("SYCAMORE-" + split.upper() + "-VIEWS")
    models = {k: Models(k, pilot) for k in KINDS}
    models["prior"] = Model()
    chosen = selection(split)
    key = "sycamore_" + split + "_views"
    records = []
    for i, (data, s, q, z, sha) in enumerate(stage(split)):
        start = clock()
        m = data[0]
        book = m["book"]
        prior = name(split, "forecast", book)
        result = name(split, "views", book)
        guard = data[7]
        shelf = data[6]
        if action == "export" or i == 0:
            out, obs, info = predict(data, s, q, z, models, i == 0)
            if not pilot:
                old = fetch(m, table("tulip_" + split + "_spans")[i])
                for k, v in out.items():
                    if k.startswith("prior_"):
                        tag = k.removeprefix("prior_").removeprefix("base_")
                        check(
                            np.array_equal(v, old[BASE + "_" + tag]),
                            "Previous forecast differs " + k,
                        )
            scores = save(prior, out)
            timed = clock()
            views = create(guard, shelf.ptr, out, obs, chosen)
            end = clock()
            h = save(result, views)
            record = dict(
                book=book,
                input=m["input"],
                raw=sha,
                forecast=scores,
                views_sha=h,
                methods=len(views["names"]),
                screens=views["pieces"].size,
                runs=len(views["coords"]),
                forecast_bytes=prior.stat().st_size,
                view_bytes=result.stat().st_size,
                **info,
                prepare=timed - start,
                display=end - timed,
            )
            check(set(open_views(split, m, record)) == set(views))
            if action == "export":
                records.append(record)
            else:
                r = table(key)[i]
                check(
                    all(
                        str(v) == r[k] for k, v in record.items() if k not in ("prepare", "display")
                    )
                )
        else:
            r = table(key)[i]
            check(digest(prior) == r["forecast"] and r["raw"] == sha)
            with np.load(prior) as a:
                out = validate(dict(a), shelf.ptr)
            views = open_views(split, m, r)
            # Recompute one entire question from its immutable predictions.
            probe = look(q, z, "copy")
            again = create(guard, shelf.ptr, out, probe, chosen, 1)
            for k, v in again.items():
                reference = views[k]
                if k != "names":
                    reference = reference[: len(v)]
                check(np.array_equal(reference, v))
        print(
            action, split, i + 1, book, views["pieces"].size, round(clock() - start, 2), flush=True
        )
    if action == "export":
        write(key, records)
        check(table(key) == [{k: str(v) for k, v in r.items()} for r in records])
    check(len(table(key)) == dict(pilot=4, val=16, test=60)[split])
    print("verified", split, action, len(table(key)), flush=True)


if __name__ == "__main__":
    decide(*sys.argv[1:])

"""Paired validation comparisons, source changes and the raw forecast of number of quotations."""

import numpy as np

from src.data import RESULTS
from src.enumeration import intervals, records
from src.enumeration_addresses import Surface, load
from src.enumeration_metrics import measure, paired, stats
from src.tally_choice import LEVELS
from src.tally_data import STAGES
from src.tally_grade import CONTRASTS, count_metrics, expansion, forecasts, levels
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source
from .enumeration_grade import check_grade, gold_for
from .referral_grade import truth
from .tally_display import replies
from .tally_select import checks, data_for, frozen, read


def earlier(data, method):
    name, prefix, seal = {
        "paper": ("diagonal", "paper", "DIAGONAL-REPLIES"),
        "mini": ("enumeration", "ends_any", "ENUMERATION-ANSWERS"),
    }[method]
    verify(seal + ".sha256")
    raw = load(RESULTS / (name + "_replies.npz"), identity(data), len(data))
    return {
        k: raw[prefix + suffix] for k, suffix in zip(LEVELS, ("_strict", "", "_wide"), strict=True)
    }


def calibration(data, masks, labels, choices):
    epoch = choices["count12"].epoch
    observations = read(data, "valid", epoch)
    out = []
    for idx, depth in enumerate(STAGES):
        dec = choices["count" + str(depth)]
        if dec.epoch != epoch:
            raise ValueError("Not a common snapshot")
        partitions = []
        heads = []
        priors = []
        for r, y in zip(data, observations, strict=True):
            f, w = dec.menu(r.x, y)
            partitions.append(f.logz)
            heads.append(y[1][idx])
            priors.append(w)
        variants = forecasts(dec, np.asarray(partitions), np.asarray(heads, dtype=float))
        if not np.allclose(np.exp(variants["mixture"]), priors, atol=1e-10, rtol=0.0):
            raise ArithmeticError("Mismatched count calibration")
        for kind, logp in variants.items():
            for scope, ids in masks.items():
                out.append(
                    dict(
                        depth=depth, kind=kind, scope=scope, **count_metrics(logp[ids], labels[ids])
                    )
                )
    write("tally_calibration", out)


def main():
    checks()
    for tag in ("GRADE-CODE", "OBSERVED", "DISPLAY"):
        verify("TALLY-" + tag + ".sha256")
    check_source("MultiSpanQA_data.zip")
    data = data_for("valid")
    settings = frozen()
    saved = replies(data)
    assignments = {k: levels(k, saved) for k in settings}
    assignments.update({k: earlier(data, k) for k in ("mini", "paper")})
    surfaces = [Surface.from_request(r.x) for r in data]
    gold, groups, masks = truth(data)
    actual = list(records("valid"))
    refs = [gold_for(r) for r in actual]
    if [q for _, q in refs] != gold:
        raise ArithmeticError("Incorrect official gold")
    table = []
    changes = []
    scored = {}
    public = []
    for name, p in assignments.items():
        for level, pred in p.items():
            z = np.array([measure(x, g, r) for x, g, r in zip(surfaces, gold, pred, strict=True)])
            for scope, ids in masks.items():
                table.append(dict(method=name, level=level, scope=scope, **stats(z[ids])))
            if level == "center":
                scored[name] = z
                if name in ("count12", "mini", "paper"):
                    err = check_grade(
                        actual,
                        [k for k, _ in refs],
                        [x.decode(r) for x, r in zip(surfaces, pred, strict=True)],
                        stats(z),
                    )
                    public.append(dict(method=name, n=len(z), points=err))
                print(
                    name, len(z), stats(z)["em_f1"], stats(z[masks["multi"]])["em_f1"], flush=True
                )
        for before, after in (("strict", "center"), ("center", "wide"), ("strict", "wide")):
            diff = expansion(surfaces, gold, p[before], p[after])
            if name in settings and not settings[name].path and diff["unstable"]:
                raise ArithmeticError("Changed quotation")
            changes.append(dict(method=name, before=before, after=after, **diff))
    effects = []
    for scope, name in CONTRASTS:
        ids = masks[scope]
        item = paired(
            scored["count12"][ids],
            scored[name][ids],
            groups[ids],
            seed=58137,
            reps=10000,
            family=len(CONTRASTS),
        )
        effects.append(dict(scope=scope, method="count12", other=name, **item))
    write("tally_scores", table)
    write("tally_zoom", changes)
    write("tally_effects", effects)
    write("tally_public", public)
    labels = np.array([min(3, len(intervals(x.tags))) for x in actual], int)
    calibration(data, masks, labels, settings)


if __name__ == "__main__":
    main()

"""Grade the frozen predictions and the predeclared family of ten comparisons."""

import numpy as np

from src.enumeration import records
from src.enumeration_addresses import Surface
from src.enumeration_metrics import measure, paired, stats
from src.graft import work
from src.pupil_data import queries
from src.pupil_law import MODES
from src.tally_grade import expansion, levels
from src.vertex_study import verify

from .common import write
from .enumeration_grade import check_grade, gold_for
from .pupil_display import displays, label
from .pupil_select import DEPTH, frozen
from .referral_grade import truth
from .tally_display import replies
from .tally_grade import earlier

SEED = 647282
FAMILY = 10
DISTANCE = (
    ("worst", 0, "posterior"),
    ("weighted", 1, "posterior"),
    ("worst", 0, "hard"),
    ("forced", 2, "posterior"),
)
REAL = (
    ("guard", "posterior"),
    ("guard", "hard"),
    ("guard", "mini"),
    ("guard", "teacher"),
    ("posterior", "hard"),
    ("guard", "paper"),
)


def contrasts(values, groups, reps=10000):
    """Mean differences with all requests from one passage always traveling together."""
    inv = np.unique(groups, return_inverse=True)[1]
    n = len(inv)
    m = int(inv.max()) + 1
    v = np.column_stack(
        [np.ones(n), *(values["guard"][:, j] - values[b][:, j] for _, j, b in DISTANCE)]
    )
    sums = np.zeros((m, v.shape[1]))
    np.add.at(sums, inv, v)
    rng = np.random.default_rng(SEED)
    boot = []
    for start in range(0, reps, 256):
        count = min(256, reps - start)
        ids = rng.integers(m, size=(count, m)) + m * np.arange(count)[:, None]
        draws = np.bincount(ids.ravel(), minlength=count * m).reshape(count, m)
        total = draws @ sums
        boot.append(total[:, 1:] / total[:, :1])
    q = 0.025 / FAMILY
    ci = np.quantile(np.vstack(boot), [0.025, 0.975, q, 1 - q], axis=0)
    return [
        dict(
            metric=key,
            scope="expanded",
            a="guard",
            b=b,
            n=n,
            passages=m,
            reps=reps,
            family=FAMILY,
            difference=d,
            low95=low,
            high95=high,
            low=lo,
            high=hi,
        )
        for (key, _, b), d, (low, high, lo, hi) in zip(
            DISTANCE, v[:, 1:].mean(0), ci.T, strict=True
        )
    ]


def fidelity(values, masks):
    out = []
    for mode, s in values.items():
        for scope, m in masks.items():
            f = s[m]
            avg = f.mean(0)
            out.append(
                dict(
                    kind=mode,
                    scope=scope,
                    n=len(f),
                    worst=avg[0],
                    median=np.median(f[:, 0]),
                    p90=np.quantile(f[:, 0], 0.90),
                    max_kl=f[:, 0].max(),
                    weighted=avg[1],
                    agree=avg[2],
                    address=avg[3],
                    one=avg[4],
                    two=avg[5],
                    three=avg[6],
                )
            )
    return out


def main():
    verify("PUPIL-GRADE-CODE.sha256")
    data = queries("valid")
    saved, values = displays(data)
    assignments = {}
    depths = {}
    for mode in MODES:
        for name, setting in frozen(mode).items():
            k = label(mode, name)
            assignments[k] = levels(k, saved)
            depths[k] = DEPTH[setting.depth]
    assignments["teacher"] = levels("count12", replies(data))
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
    bill = np.asarray([work(r.x) for r in data])
    charged = []
    main_keys = {label(mode, "count12"): mode for mode in MODES}
    for name, p in assignments.items():
        for level, pred in p.items():
            z = np.array([measure(x, g, r) for x, g, r in zip(surfaces, gold, pred, strict=True)])
            for scope, ids in masks.items():
                table.append(dict(method=name, level=level, scope=scope, **stats(z[ids])))
            if level == "center":
                scored[main_keys.get(name, name)] = z
                if name in main_keys:
                    err = check_grade(
                        actual,
                        [k for k, _ in refs],
                        [x.decode(r) for x, r in zip(surfaces, pred, strict=True)],
                        stats(z),
                    )
                    public.append(dict(method=name, n=len(z), points=err))
                if name in main_keys or name in ("teacher", "paper", "mini"):
                    print("grade", name, stats(z)["em_f1"], flush=True)
                if name != "paper":
                    d = depths.get(name, 12)
                    ops = int(bill[:, 1 if name == "teacher" else 0].sum()) * d // 12
                    charged.append(
                        dict(
                            method=name,
                            depth=d,
                            operations=ops,
                            work=ops / bill[:, 1].sum(),
                            em_f1=stats(z)["em_f1"],
                            whole=stats(z)["whole"],
                        )
                    )
        for before, after in (("strict", "center"), ("center", "wide")):
            diff = expansion(surfaces, gold, p[before], p[after])
            if name in depths and "path" not in name and diff["unstable"]:
                raise ArithmeticError("Changed quotation")
            changes.append(dict(method=name, before=before, after=after, **diff))
    effects = contrasts(values, groups)
    for a, b in REAL:
        scope = "multi" if b == "paper" else "expanded"
        m = masks[scope]
        effects.append(
            dict(
                metric="em_f1",
                scope=scope,
                a=a,
                b=b,
                **paired(scored[a][m], scored[b][m], groups[m], seed=SEED, family=FAMILY),
            )
        )
    if len(effects) != FAMILY:
        raise ArithmeticError("Incorrect contrast family")
    write("pupil_scores", table)
    write("pupil_zoom", changes)
    write("pupil_public", public)
    write("pupil_effects", effects)
    write("pupil_cost", charged)
    write("pupil_fidelity", fidelity(values, masks))


if __name__ == "__main__":
    main()

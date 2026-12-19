"""Public numerical replay of tests, sources, limits, scores and inference charges."""

import sys

import numpy as np

from src.orchid import STAGES, ensure, signature
from src.orchid_compare import SEED, contrasts, distribution, references
from src.velocity_store import check_seals

from .common import write
from .hickory_grade import GRADE, KEYS, METRICS
from .hickory_select import PLANS
from .orchid_grade import CAUTIONS, PANELS, SAVE
from .orchid_select import choices, elected
from .rooted_data import tab


def recover():
    check_seals(
        "ORCHID-GRADES",
        "ORCHID-REPORT-CODE",
        "HICKORY-GRADES",
        "HICKORY-PLANS",
        *["ORCHID-PLANS-" + k.upper() for k in PANELS],
    )
    policies = elected()
    with np.load(SAVE) as z, np.load(GRADE) as old:
        ensure(z["old"].item() == signature(GRADE) and old["plans"].item() == signature(PLANS))
        ensure(z["methods"].tolist() == list(policies) and z["cues"].tolist() == list(CAUTIONS))
        ensure(z["metrics"].tolist() == old["metrics"].tolist() == list(METRICS))
        ensure(z["digests"].tolist() == [signature(choices(k)) for k in PANELS])
        ensure(np.array_equal(z["id"], old["id"]) and np.array_equal(z["part"], old["part"]))
        n = len(set(z["id"]))
        paths = z["paths"]
        checks = z["checks"]
        data = z["values"]
        first = 0
        for stage in PANELS:
            end = first + STAGES[stage]
            with np.load(choices(stage)) as src:
                ensure(src["methods"].tolist() == list(policies))
                for k in ("paths", "part", "id"):
                    ensure(np.array_equal(src[k], z[k][first:end]))
            first = end
        ensure(first == n == 2139 and data.shape == (n, len(policies), len(METRICS)))
        ensure(
            checks.shape == (n, len(policies), 3, len(CAUTIONS))
            and (checks >= 0).all()
            and not checks[:, :, :, 1].any()
        )
        require = np.array([not t.free for t in policies.values()])
        ensure(not data[:, require, 3].any() and np.all(data[:, :, 4:7] <= [48, 112, 224]))
        ensure(old["methods"].tolist()[-2:] == list(KEYS))
        earlier = ["archive_" + k for k in old["methods"].tolist()[:-2]]
        all_values = np.concatenate((data, old["values"]), axis=1)
        full = np.concatenate((paths, old["paths"]), axis=1)
    ensure(np.isfinite(all_values).all() and (all_values >= 0).all())
    ensure((all_values[:, :, :3].mean(2) <= all_values[:, [-1], :3].mean(2) + 1e-12).all())
    ensure(
        (
            all_values[
                :, list(require) + [not k.endswith("_free") for k in earlier] + [True, False], :3
            ].mean(2)
            <= all_values[:, [-2], :3].mean(2) + 1e-12
        ).all()
    )
    return policies, earlier, all_values, full, checks


def numeric(name, rows, verify):
    n = "orchid_" + name
    if not verify:
        write(n, rows)
    other = tab(n)
    ensure(len(other) == len(rows))
    for a, b in zip(rows, other, strict=True):
        ensure(list(a) == list(b))
        for k, v in a.items():
            if isinstance(v, (np.floating, float)):
                ensure(abs(float(b[k]) - v) < 1e-9)
            else:
                ensure(str(v) == b[k])


def main(verify):
    policies, archive, v, p, c = recover()
    methods = [*policies, *archive, *KEYS]
    tests = references(policies, archive)
    out = []
    all_terms = []
    guards = []
    first = 0
    for i, stage in enumerate(PANELS):
        size = STAGES[stage]
        sl = slice(first, first + size)
        first += size
        x = v[sl]
        y = p[sl]
        z = c[sl]
        for j, k in enumerate(methods):
            a = x[:, j]
            t = a[:, :3].mean(1) * 100
            same = y[:, j] == y[:, 0]
            vals = dict(zip(METRICS, a.mean(0), strict=True))
            for nm in METRICS[:3]:
                vals[nm] *= 100
            out.append(
                dict(
                    stage=stage,
                    n=size,
                    method=k,
                    kind=policies[k].kind if k in policies else "earlier",
                    mean=t.mean(),
                    **vals,
                    lost=(a[:, 3] > 0).sum(),
                    identical=same.all(1).sum(),
                    at48=same[:, 0].sum(),
                    at112=same[:, 1].sum(),
                    at224=same[:, 2].sum(),
                    better=(t > x[:, 0, :3].mean(1) * 100).sum(),
                )
            )
            if j < len(policies):
                for h, width in enumerate((48, 112, 224)):
                    guards.append(
                        dict(
                            stage=stage,
                            n=size,
                            method=k,
                            width=width,
                            **dict(zip(CAUTIONS, z[:, j, h].sum(0), strict=True)),
                        )
                    )
        samples = distribution(x[:, :, :3], seed=SEED + i)
        all_terms += contrasts(stage, size, samples, methods, tests, SEED + i)
        print(stage, len(out), len(guards), len(all_terms), flush=True)
    charge = []
    for stage, n in STAGES.items():
        check_seals("ORCHID-OBS-" + stage.upper())
        group = tab("orchid_capture_" + stage)
        ensure(len(group) == n and all(r["stage"] == stage for r in group))
        cols = (
            "prefix",
            "new_tokens",
            "views",
            "sentences",
            "selected",
            "bytes",
            "prefix_seconds",
            "questions",
            "adjoint",
            "features",
            "elapsed",
        )
        total = {k: sum(float(r[k]) for r in group) for k in cols}
        worst = {k: max(float(r[k]) for r in group) for k in ("norm", "gauge", "forbidden", "peak")}
        charge.append(dict(stage=stage, n=n, **total, **worst))
    numeric("outcomes", out, verify)
    numeric("cautions", guards, verify)
    numeric("paired", all_terms, verify)
    numeric("charges", charge, verify)
    print("verified", len(methods), first)


if __name__ == "__main__":
    main("--verify" in sys.argv)

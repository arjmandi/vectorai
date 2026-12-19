"""Public numerical replay from saved sufficient statistics and the earlier fixed baselines."""

import sys

import numpy as np

from src.data import RESULTS
from src.matching_read import PROBES
from src.matching_release import check
from src.pursuit_score import contrasts, merge
from src.rays_score import decision, metrics
from src.velocity_store import check_seals

from .matching_grade import emit, envelope, rows, setup


def book_panel():
    check_seals(
        "RAYS-RESULTS",
        "MATCHING-READY",
        "MATCHING-READ",
        "MATCHING-ANALYSIS",
        "MATCHING-RESULTS",
        "PURSUIT-SCORED",
        "PURSUIT-GRADE",
    )
    old, groups, controls = setup()
    table = rows("matching_omp_inventory")
    policies = sorted({x["record"].split("_")[1] for x in table})
    check(policies in (["fast"], ["fast", "full"]) and len(table) == 7 * len(policies))
    with np.load(RESULTS / "matching_omp_panels.npz", allow_pickle=False) as more:
        panel, groups = merge(old, groups, more, table)
    return panel, groups, controls, policies


def measurements(panel, groups):
    results, origins = [], []
    for j, t in enumerate(PROBES):
        full = panel.mass[j, -1].argmax(axis=1)
        for i in groups["omp"]:
            record = panel.methods[i]
            item = metrics(panel.totals[j, i].sum(axis=0))
            results.append(
                dict(
                    record=record,
                    strength=t,
                    group=record.split("_")[1],
                    strict_bytes=1,
                    fixed_external=int(i in groups["published"]),
                    **item,
                )
            )
            origins.append(
                dict(record=record, strength=t, **decision(panel.mass[j, i], panel.owner, full))
            )
    return results, origins


def audit(policies):
    report = []
    for p in policies:
        prefix = "matching_omp_" + p + "_"
        check_seals(*["PURSUIT-" + p.upper() + "-" + k for k in ("PARITY", "FIT", "READY")])
        exact = rows(prefix + "parity")
        records = rows(prefix + "fit")
        checks = rows(prefix + "refit_export")
        doubled = rows(prefix + "refit_verify")
        fits = rows(prefix + "candidates")
        check(len(exact) == 16 and len(records) == 96 and len(fits) == 48 * 44)
        check(all(int(r["changed"]) == 0 and float(r["held_drift"]) < 1e-5 for r in exact))
        check(len(checks) == len(doubled) == 48)
        for r, q in zip(checks, doubled, strict=True):
            check((r["book"], r["head"], r["policy"]) == (q["book"], q["head"], q["policy"]))
        for source in ("balanced", "ordinary", "all"):
            chosen = [r for r in records if r["schedule"] == source or source == "all"]
            fit = [r for r in fits if (r["schedule"] == source or source == "all")]
            fixed = [r for r in fit if r["fit"] == "paper"]
            adjusted = [r for r in fit if r["fit"] not in ("paper", "shift")]
            check(len(chosen) == len(fixed) == (96 if source == "all" else 48))
            check(len(adjusted) == 20 * len(chosen))
            check(all(int(r["size"]) == 256 and int(r["rows"]) == 4096 for r in chosen))
            counts = [int(r["under"]) for r in chosen]
            report.append(
                dict(
                    policy=p,
                    schedule=source,
                    heads=len(chosen),
                    scans=sum(int(r["scans"]) for r in chosen),
                    dropped=sum(int(r["drops"]) for r in chosen),
                    refills3=sum(int(r["refills"]) == 3 for r in chosen),
                    below=sum(counts),
                    hits=sum(v > 0 for v in counts),
                    min_below=min(counts),
                    max_below=max(counts),
                    slots=len(chosen) * 256,
                    fixed_failed=sum(int(r["valid"]) == 0 for r in fixed),
                    adjusted=len(adjusted),
                    adjusted_failed=sum(int(r["valid"]) == 0 for r in adjusted),
                    prepare_s=sum(float(r["prepare_s"]) for r in chosen),
                    select_s=sum(float(r["select_s"]) for r in chosen),
                    refits_s=sum(float(r["seconds"]) for r in checks) if source == "all" else "",
                    replay_refits_s=sum(float(r["seconds"]) for r in doubled)
                    if source == "all"
                    else "",
                )
            )
    return report


def run(act):
    check(act in ("export", "verify", "replay"))
    if act != "export":
        check_seals("PURSUIT-RESULTS")
    panel, groups, _, policies = book_panel()
    scores, origins = measurements(panel, groups)
    for k, data in (
        ("scores", scores),
        ("origins", origins),
        ("selection", audit(policies)),
        ("frontier", envelope(panel, groups)),
        ("effects", list(contrasts(panel, groups))),
    ):
        emit("omp_" + k, data, act)
        print(act, k, len(data), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])

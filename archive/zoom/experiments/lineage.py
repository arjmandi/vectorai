"""Independent decision audit from portable, already aggregated measurements."""

import csv
import hashlib
import io
import sys
from pathlib import Path

import numpy as np

from src.guten import check
from src.lineage import (
    PANELS,
    adaptive_panel,
    direction_panel,
    nested_panel,
    opportunities,
    service_panel,
    timing,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PILOT = ROOT.parent / "bookfield" / "results"
inputs = {}


def read(path):
    inputs[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == ".csv":
        with path.open(newline="") as f:
            return list(csv.DictReader(f))
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def rows(key):
    return read(OUT / (key + ".csv"))


def arrays(key):
    return read(OUT / (key + ".npz"))


def match(a, b):
    check(abs(float(a) - float(b)) < 1e-8, f"Archived result differs {a} versus {b}")


def solver():
    mem = {r["book"]: r for r in read(PILOT / "all_results.csv") if r["group"] == "novel"}
    t = {(r["book"], int(r["batch"]), r["model"]): r for r in read(PILOT / "end_to_end.csv")}
    out = []
    for (book, n, k), row in t.items():
        if k != "ddim":
            continue
        direct = t[book, n, "sdpa"]
        ms = float(row["ms"])
        alt = float(direct["ms"])
        orig = float(t[book, n, "reference"]["ms"])
        m = mem[book]
        check(int(m["original_bytes"]) == 2 * 384 * 2 * int(m["N"]))
        match(row["build_s"], direct["build_s"])
        match(orig / ms, row["speedup"])
        match(orig / alt, direct["speedup"])
        match(int(m["original_bytes"]) / int(m["bytes"]), m["ratio"])
        out.append(
            dict(
                book=book,
                rows=n,
                positions=m["N"],
                raw_bytes=m["original_bytes"],
                fitted_bytes=m["bytes"],
                kv_ratio=m["ratio"],
                shared_write_s=row["build_s"],
                raw_ms=orig,
                learned_ms=ms,
                direct_ms=alt,
                numpy_direct_ms=float(t[book, n, "numpy"]["ms"]),
                raw_over_learned=orig / ms,
                raw_over_direct=orig / alt,
                direct_over_learned=alt / ms,
                batch_learned_error=100 * float(row["relative"]),
                batch_direct_error=100 * float(direct["relative"]),
                novel_learned_error=100 * float(m["field"]),
                novel_direct_error=100 * float(m["fitted"]),
            )
        )
    check(len(out) == 6 and {r["rows"] for r in out} == {1, 16, 256})
    return out


def directions():
    output = direction_panel(arrays("rays_panels"))
    archive = {(r["metric"], float(r["strength"])): r for r in rows("rays_effects")}
    for r in output:
        if r["family"] == "selected" and r["doubled"] in (0, 1):
            ref = archive[
                {"response": "relative", "contrast": "paired"}[r["metric"]], 1 + r["doubled"]
            ]
            for key, before in (("difference", "delta"), ("lo", "lo"), ("hi", "hi")):
                match(r[key], 100 * float(ref[before]))
    return output


def screens():
    data = arrays("acacia_test_books")
    bound = arrays("ironwood_test_book")
    check(
        np.array_equal(data["books"], bound["books"]) and list(bound["scope"]) == ["plain", "guard"]
    )
    plain, cue = np.moveaxis(bound["limit"], 2, 0)
    # A wider source than 224 words would invalidate this shortcut.
    raw = rows("guten_test_availability")
    check([int(r["words"]) for r in raw] == [48, 112, 224] and int(raw[-1]["too_long"]) == 0)
    present = np.repeat(plain[:, :, -1:], 3, axis=2)
    j = data["methods"].tolist().index("certified_1024__coupled")
    table = opportunities(data["hit"][:, :, j], data["possible"], cue, plain, present)
    for r, a in zip(table, raw, strict=True):
        check(all(int(a[k]) == r[k] for k in ("absent", "too_long")))
        check(
            sum(r[k] for k in ("delivered", "skipped", "outside_menu", "cue_cost"))
            == int(a["fits"])
        )
    return nested_panel(data), table


def queues():
    cost = {
        p: timing(rows(f"queue_timed_{p}_services"), rows(f"queue_timed_{p}_indices"))
        for p in PANELS
    }
    info = {(r["panel"], r["method"]): r for r in rows("queue_timed_summary")}
    res = service_panel(rows("queue_timed_articles"), cost, info)
    prior = {(r["panel"], r["criterion"]): r for r in rows("queue_timed_choice")}
    for r in res:
        if r["measures"] == 4:
            old = prior[r["panel"], "strict" if not r["tolerance"] else "passed"]
            check(
                r["alternative"] == old["competitor"]
                and r["trial_qualifies"] == int(old["qualified"])
            )
            match(old["other_seconds"], r["other_seconds"])
    return res


def adaptive_costs():
    data = [
        x for x in rows("caper_races") if x["pool"] in ("all", "fixed") and x["clock"] == "outer"
    ]
    before = {
        (float(x["tolerance"]), x["pool"]): x
        for x in rows("macadamia_time_races")
        if x["clock"] == "outer" and x["trial"] == "mean" and x["reference"] == "live"
    }
    check(len(data) == 8)
    out = []
    for r in data:
        t = float(r["tolerance"])
        ratio = float(r["best_s"]) / float(r["subject_s"])
        match(ratio, r["speed"])
        if r["measures"] == "4":
            prior = before[t, r["pool"]]
            check(prior["winner"] == r["winner"])
            for k in ("subject_s", "best_s", "passes"):
                match(prior[k], r[k])
        out.append(
            dict(
                measures=r["measures"],
                tolerance=t,
                pool=r["pool"],
                trial_qualifies=r["passes"],
                seconds=r["subject_s"],
                winner=r["winner"],
                rival_s=r["best_s"],
                speed_if_qualified=ratio if int(r["passes"]) else "",
                trial_twice=int(int(r["passes"]) and ratio >= 2),
            )
        )
    return out


def score_pair(row, other, diff):
    """The original paired Bernoulli bootstrap can be reconstructed from discordances."""
    n = int(row["n"])
    wins, losses = int(diff["wins"]), int(diff["losses"])
    check(n == int(other["n"]) and 0 <= wins + losses <= n)
    check(int(row["correct"]) - int(other["correct"]) == wins - losses)
    counts = np.array([losses, n - wins - losses, wins])
    d = np.random.default_rng(63786).multinomial(n, counts / n, size=4000)
    lo, hi = np.quantile((d[:, 2] - d[:, 0]) / n, [0.025, 0.975])
    match(diff["delta"], (wins - losses) / n)
    match(diff["lo"], lo)
    match(diff["hi"], hi)
    return dict(
        n=n,
        correct=row["correct"],
        other_correct=other["correct"],
        gain=100 * (wins - losses) / n,
        lo=100 * lo,
        hi=100 * hi,
        wins=wins,
        losses=losses,
    )


def evidence_pairs():
    clock = rows("ticket_live_blocks")
    t = {}
    setup = {r["part"]: float(r["seconds"]) for r in rows("ticket_live_setup")}
    sample = np.random.default_rng(11289).integers(24, size=(5000, 24))
    for k in {r["method"] for r in clock}:
        part = sorted((r for r in clock if r["method"] == k), key=lambda r: int(r["block"]))
        check(
            [int(r["block"]) for r in part] == list(range(0, 768, 32))
            and all(int(r["n"]) == 32 for r in part)
        )
        elapsed = np.array([float(r["seconds"]) for r in part])
        fee = setup["beam"]
        if k != "beam2":
            fee += setup["lex"] + setup["small"]
        if k.startswith("gate"):
            fee += setup["ticket"]
        t[k] = np.r_[elapsed.sum(), elapsed[sample].sum(1)] + fee
    out = []
    for group in ("test", "musique", "live"):
        run = {r["method"]: r for r in rows("ticket_" + group)}
        diff = {
            (r["method"], r["baseline"]): r
            for r in rows("ticket_" + group + "_diff")
            if r.get("phase", "with_load") == "with_load"
        }
        comparisons = [("gate_10", "beam2"), ("gate_10", "gap_10"), ("both_strict", "beam2")]
        if group == "live":
            comparisons = [("gate_10", k) for k in sorted(run) if k != "gate_10"]
        for k, alt in comparisons:
            a = diff[k, alt]
            metrics = score_pair(run[k], run[alt], a)
            sec = other = speed = low = high = ""
            if group == "live":
                sec, other = t[k][0], t[alt][0]
                match(sec, run[k]["total"])
                match(other, run[alt]["total"])
                x = t[alt] / t[k]
                speed = x[0]
                low, high = np.quantile(x[1:], [0.025, 0.975])
                for i, j in ((speed, "ratio"), (low, "time_lo"), (high, "time_hi")):
                    match(i, a[j])
            out.append(
                dict(
                    panel=group,
                    policy=k,
                    alternative=alt,
                    **metrics,
                    seconds=sec,
                    rival_s=other,
                    speed=speed,
                    speed_lo=low,
                    speed_hi=high,
                )
            )
    return out


def render(lines):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
    w.writeheader()
    for r in lines:
        w.writerow(
            {
                k: format(v, ".9f") if isinstance(v, (float, np.floating)) else v
                for k, v in r.items()
            }
        )
    return f.getvalue().encode()


def run(mode):
    check(mode in ("export", "verify"))
    nested, miss = screens()
    joint = {float(r["tolerance"]): r for r in rows("cashew_joint") if r["allowance"] == "1535"}
    tables = dict(
        solver=solver(),
        strength=directions(),
        nesting=nested,
        missed=miss,
        service=queues(),
        adaptive=adaptive_panel(arrays("cashew_draws"), joint),
        adaptive_time=adaptive_costs(),
        external=evidence_pairs(),
    )
    hashes = [
        dict(file=str(k.relative_to(ROOT.parent)), sha256=h) for k, h in sorted(inputs.items())
    ]
    for key, data in dict(**tables, sources=hashes).items():
        f = OUT / ("lineage_" + key + ".csv")
        b = render(data)
        if mode == "verify" or f.exists():
            check(f.read_bytes() == b, f"Numeric audit differs in {key}")
        else:
            with f.open("xb") as file:
                file.write(b)
        print(mode, key, len(data))


if __name__ == "__main__":
    run(sys.argv[1])

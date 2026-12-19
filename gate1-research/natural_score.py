"""Frame-matched, paid variable precision experiments, held books previously seen."""

import json
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from factor_lab import BASE, ROOT, clock
from natural_code import HEADER, METHODS, encode, solve
from natural_fit import HOME, path, write_ids

from common import digest, save_csv, save_json, verify
from frame_isolate import run
from frame_score import STATIC, record
from grade import weights
from lexical_data import HELD, hidden
from lexical_read import classify
from lexical_score import SEED, chapter_data, grade, truth
from particles_data import HEAD, LIFT, asset, cap_for_book, compress, frame
from particles_mlx import solve as old_solve


def isolated(file, model):
    with tempfile.TemporaryDirectory(prefix="va-nat-") as tmp:
        cwd = Path(tmp)
        for name in ("lexical_read", "modulated", "partition", "record", "word_prefix"):
            shutil.copyfile(BASE / (name + ".py"), cwd / (name + ".py"))
        for name in ("natural_reader", "natural_code", "context_code"):
            shutil.copyfile(ROOT / (name + ".py"), cwd / (name + ".py"))
        for source, name in [
            (file, "packet"),
            (model, "model.npz"),
            (asset(LIFT), "frame.npz"),
            (asset(HEAD), "head.npy"),
        ]:
            shutil.copyfile(source, cwd / name)
        env = {
            t: "1"
            for t in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        }
        t0 = clock()
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                'import sys;sys.path.insert(0,".");import natural_reader;natural_reader.run()',
            ],
            cwd=tmp,
            env=env,
            check=True,
        )
        with np.load(cwd / "output.npz") as f:
            return dict(f), clock() - t0


def prior(profile, m):
    info = json.loads((ROOT / f"natural-train-{profile}.json").read_text())["models"][m]
    file = verify(path(profile, m), info["sha256"])
    with np.load(file) as data:
        return file, dict(data)


def evaluate(b):
    h = hidden(b)
    cap = cap_for_book(b)
    frm = frame()
    head = np.load(asset(HEAD))
    labels, negative, groups, borders = truth(b)
    supported = head[-1, labels] > -1e7
    metrics = {}
    chapters = {}
    audit = {}
    effects = []

    def score(key, x, ids):
        row = grade(b, key, h, x, labels, ids, negative, supported, borders)
        neg = np.isin(labels, negative)
        row.update(
            used="",
            cap=cap,
            fit_s="",
            read_s="",
            solve_s="",
            wall_s="",
            reader_peak="",
            writer_peak="",
            prior_bytes="",
            wire_sha="",
        )
        row["warning_example"] = ""
        err = np.flatnonzero(neg & (labels != ids))
        if len(err):
            from tokenizers import Tokenizer

            from common import MINILM

            tok = Tokenizer.from_file(str(MINILM / "tokenizer.json"))
            i = int(err[0])
            row["warning_example"] = (
                f"{i} " + tok.id_to_token(int(labels[i])) + " -> " + tok.id_to_token(int(ids[i]))
            )
        chapters[key] = np.column_stack(
            (
                chapter_data(h, x, labels, ids, groups),
                np.bincount(groups, weights=neg),
                np.bincount(groups, weights=neg & (ids == labels)),
            )
        )
        metrics[key] = row
        print(
            b,
            key,
            round(row["rrse_pct"], 4),
            round(row["top1_pct"], 4),
            row["negative_correct"],
            row["negative_added"],
            flush=True,
        )

    for name in (*STATIC, "particle_direct"):
        wire, extra, detail = record(b, name)
        _, x, guess, _ = run(wire, extra)
        score(name, x, guess)
        metrics[name]["used"] = detail["used"]
        old = json.loads(
            (ROOT / "tmp" / "books" / "tmp" / "scores" / "full" / f"{b}-{name}.json").read_text()
        )
        np.testing.assert_allclose(chapters[name][:, :4], old["chapter"], rtol=1e-8, atol=1e-8)
        del x
    z = old_solve(record(b, "particle_evolving")[0])[0]
    target = compress(h, frm)
    norm = np.linalg.norm(target)
    for amplitude in (0, 1, 2, 4, 8, 16):
        prediction = classify(amplitude * z, head)
        effects.append(
            dict(
                book=b,
                amplitude=amplitude,
                distinct=len(np.unique(prediction)),
                positions=len(labels),
                correct=int(np.sum(labels == prediction)),
                markers=int(np.sum(np.isin(labels, negative) & (labels == prediction))),
                relative_energy=float(np.sum(z * z) / np.sum(target * target)),
                position_variance_ratio=float(np.sum(np.var(z, 0)) / np.sum(np.var(target, 0))),
                projected_rrse=float(np.linalg.norm(target - amplitude * z) / norm),
                best_scalar=float(np.sum(z * target) / np.sum(z * z)),
            )
        )
    for profile in (0, 1):
        _, identity = prior(profile, "identity")
        tick = clock()
        codes = write_ids(h, identity["centers"], identity["frequency"], profile, frm, head, cap)
        choose = clock() - tick
        for method in METHODS:
            key = f"{profile}_{method}"
            source, model = prior(profile, method)
            assert all(np.array_equal(identity[k], model[k]) for k in ("frequency", "centers"))
            t = clock()
            wire = encode(codes, model["frequency"], profile, method, cap)
            packet = HOME / f"{b}-{key}.bin"
            packet.write_bytes(wire)
            fit_s = choose + clock() - t
            if method == "identity":
                body = wire[32:]
            else:
                assert wire[32:] == body
            r, wall = isolated(packet, source)
            assert r["x"].shape == h.shape and np.isfinite(r["x"]).all()
            score(key, r["x"], r["ids"])
            metrics[key].update(
                used=32 + HEADER.unpack_from(wire)[7],
                fit_s=fit_s,
                read_s=float(r["read"]),
                solve_s=float(r["solve"]),
                wall_s=wall,
                reader_peak=int(r["peak"]),
                writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                prior_bytes=source.stat().st_size,
                wire_sha=digest(packet),
            )
            if method == "ode":
                check = {}
                for variant in ("reference", "global", "local", "both"):
                    alt = solve(
                        wire,
                        model,
                        frm,
                        steps=16 if variant == "reference" else 4,
                        disable="" if variant == "reference" else variant,
                    )
                    pred = classify(compress(alt, frm), head)
                    check[variant] = dict(
                        rel=float(np.linalg.norm(alt - r["x"]) / np.linalg.norm(r["x"])),
                        changed=int(np.sum(pred != r["ids"])),
                        matches=int(np.sum(pred == labels)),
                        rrse=float(np.linalg.norm(alt - h) / np.linalg.norm(h)),
                        markers=int(np.sum((labels == pred) & np.isin(labels, negative))),
                    )
                    del alt
                audit[key] = check
            del r
    save_json(
        ROOT / f"natural-{b}.json",
        dict(chapters={k: v.tolist() for k, v in chapters.items()}, effects=effects, audit=audit),
    )
    save_csv(ROOT / f"natural-{b}.csv", list(metrics.values()))


def report():
    data = {b: json.loads((ROOT / f"natural-{b}.json").read_text())["chapters"] for b in HELD}
    parts = {b: weights(np.zeros(len(data[b]["mean"])), SEED + j) for j, b in enumerate(HELD)}
    # Match the original continuous RNG stream stratified by book.
    rng = np.random.default_rng(SEED)
    for b in HELD:
        n = len(data[b]["mean"])
        parts[b] = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), 10000)])
    rows = []
    summary = []
    for scope in ("pooled", *HELD):
        books = HELD if scope == "pooled" else (scope,)
        values = {}
        for m in data["alice"]:
            total = sum(parts[b] @ data[b][m] for b in books)
            v = values[m] = dict(
                rrse=100 * np.sqrt(total[:, 2] / total[:, 1]),
                top1=100 * total[:, 3] / total[:, 0],
                marker=100 * total[:, 5] / total[:, 4],
            )
            summary.append(
                dict(
                    scope=scope,
                    method=m,
                    positions=int(total[0, 0]),
                    matches=int(total[0, 3]),
                    markers=int(total[0, 4]),
                    markers_correct=int(total[0, 5]),
                    **{k: x[0] for k, x in v.items()},
                )
            )
        for p in (0, 1):
            cand = f"{p}_ode"
            for group, rivals in [
                ("all", [m for m in values if not m.endswith("_ode")]),
                ("same", [f"{p}_{m}" for m in METHODS[:-1]]),
                ("initial", [f"{p}_identity"]),
                ("prior", [*STATIC, "particle_direct"]),
            ]:
                for met, a in values[cand].items():
                    sign = -1 if met == "rrse" else 1
                    st = np.stack([values[m][met] for m in rivals])
                    index = (sign * st).argmax(0)
                    best = st[index, np.arange(len(index))]
                    gain = sign * (a - best)
                    lo, hi, low, high = np.quantile(
                        gain[1:], [0.025, 0.975, 0.025 / 6, 1 - 0.025 / 6]
                    )
                    rows.append(
                        dict(
                            scope=scope,
                            group=group,
                            method=cand,
                            metric=met,
                            rival=rivals[index[0]],
                            candidate=a[0],
                            best=best[0],
                            gain=gain[0],
                            lo=lo,
                            hi=hi,
                            adjusted_lo=low,
                            adjusted_hi=high,
                        )
                    )
    save_csv(ROOT / "natural-comparisons.csv", rows)
    save_csv(ROOT / "natural-summary.csv", summary)


if __name__ == "__main__":
    for b in HELD:
        evaluate(b)
    report()

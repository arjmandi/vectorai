"""Whole-book, 384-channel geometry, wordpiece accuracy and paired chapter comparisons."""

import argparse
import json

import numpy as np
from common import OUTPUT, save_csv, save_json
from evaluate import SCORES
from frame_fit import STATIC
from frame_fit import asset as prior_path
from frame_isolate import run
from lexical_data import HELD, TRAIN, hidden, labels
from lexical_read import classify
from lexical_score import DRAWS, SEED, chapter_data, grade, truth
from modulation_score import checked
from particles import read
from particles_audit import audit
from particles_data import HEAD, LIFT, asset, cap_for_book, compress, frame, lift
from particles_fit import METHODS
from particles_mlx import solve
from particles_score import CANDIDATE, INTERVENTIONS, REFERENCE, contrast, groups
from static import rrse

BASES = ("training_mean", "popular", "projection", "raw")
OTHERS = (*STATIC, *METHODS)
ALL = (*BASES, *OTHERS, *INTERVENTIONS, REFERENCE)
ROOT = SCORES / "full"
PAPERS = OUTPUT / "full-comparisons.csv"


def record(book, method):
    cap = cap_for_book(book)
    wire, detail = checked(f"whole-{book}", cap, method)
    if any(wire[detail["used"] :]):
        raise ValueError("Nonzero padding")
    if method in METHODS:
        spec, _ = read(wire)
        if "particle_" + spec.kind != method or spec.used != detail["used"]:
            raise ValueError("Wrong particle metadata")
    table = None
    if method == "radix":
        table = prior_path(detail["centers"])
    if method in ("prefix", "prefix_full"):
        table = prior_path(method)
    return wire, table, detail


def path(book, method):
    return ROOT / f"{book}-{method}.json"


def done(book, method):
    file = path(book, method)
    if not file.exists():
        return False
    data = json.loads(file.read_text())
    if method in OTHERS:
        _, _, info = record(book, method)
        if data["score"]["sha256"] != info["sha256"]:
            raise ArithmeticError("Record changed")
    return True


def evaluate(book, methods, audit_full=False):
    selected = [m for m in methods if not done(book, m)]
    if not selected and not audit_full:
        return
    h = hidden(book)
    model = frame()
    head = np.load(asset(HEAD))
    target = compress(h, model)
    floor = np.sum((h - lift(target, model)) ** 2, axis=1)
    centered = float(np.sum((h - model["origin"]) ** 2))
    ids, negative, groups_id, borders = truth(book)
    supported = head[-1, ids] > -1e7
    popular = int(np.bincount(np.concatenate([labels(b) for b in TRAIN])).argmax())

    def score(method, z, *, full=None, pred=None, files=(), extra=0, detail=None):
        guess = classify(z, head) if pred is None else pred
        if full is None:
            full = lift(z, model)
        if not (z.shape == target.shape and full.shape == h.shape and guess.shape == ids.shape):
            raise ValueError("Inconsistent output shapes")
        if method != "popular":
            np.testing.assert_array_equal(guess, classify(z, head))
        if method not in ("raw", "prefix_full"):
            np.testing.assert_allclose(
                np.sum((h - full) ** 2, axis=1),
                floor + model["scale"] ** 2 * np.sum((target - z) ** 2, axis=1),
                rtol=2e-10,
                atol=2e-10,
            )
            np.testing.assert_allclose(full, lift(z, model), rtol=1e-10, atol=1e-10)
        else:
            np.testing.assert_allclose(z, compress(full, model), rtol=1e-10, atol=1e-10)
        row = grade(book, method, h, full, ids, guess, negative, supported, borders)
        details = detail or {}
        row.update(
            projected_rrse_pct=100 * rrse(target, z),
            centered_rrse_pct=100 * np.sqrt(np.sum((h - full) ** 2) / centered),
            error_floor_sq=float(floor.sum()),
            centered_sq=centered,
            projected_error_sq=float(model["scale"] ** 2 * np.sum((target - z) ** 2)),
            full_error_sq=float(np.sum((h - full) ** 2)),
            full_energy_sq=float(np.sum(h * h)),
            cap=details.get("cap", 0),
            used=details.get("used", 0),
            sha256=details.get("sha256", ""),
            decoder_bytes=asset(HEAD).stat().st_size,
            projection_bytes=asset(LIFT).stat().st_size,
            extra_bytes=extra,
            inputs=" ".join(files),
        )
        if detail is not None and method in OTHERS:
            relative = row["rrse_pct" if method == "prefix_full" else "projected_rrse_pct"] / 100
            np.testing.assert_allclose(relative, details["writer_rrse"], atol=2e-6)
        chapter = chapter_data(h, full, ids, guess, groups_id)
        save_json(path(book, method), {"score": row, "chapter": chapter.tolist()})
        print(book, method, round(row["rrse_pct"], 3), round(row["top1_pct"], 3), flush=True)
        return guess

    for m in selected:
        if m in ("training_mean", "popular"):
            guess = np.full_like(ids, popular) if m == "popular" else None
            score(m, np.zeros_like(target), pred=guess)
        elif m == "raw":
            score(m, target, full=h)
        elif m == "projection":
            score(m, target)
        else:
            wire, prior, info = record(book, m)
            z, full, pred, files = run(wire, prior)
            score(
                m,
                z,
                full=full,
                pred=pred,
                files=files,
                extra=prior.stat().st_size if prior else 0,
                detail=info,
            )
            del full
    if CANDIDATE in methods:
        wire, _, info = record(book, CANDIDATE)
        for intervention in INTERVENTIONS:
            if not done(book, intervention):
                score(intervention, solve(wire, mode=intervention.split("_", 1)[1])[0], detail=info)
        if audit_full and not done(book, REFERENCE):
            end = solve(wire)[0]
            print(book, "starting numerical verification", flush=True)
            result, summary = audit(wire, end)
            new = classify(result, head)
            summary["changed_wordpieces"] = int((classify(end, head) != new).sum())
            summary["book"] = book
            save_json(ROOT / f"check-{book}.json", summary)
            score(REFERENCE, result, pred=new, detail=info)


def comparisons(data):
    rng = np.random.default_rng(SEED)
    parts = {}
    out = []
    for b in HELD:
        n = len(data[b][CANDIDATE])
        draws = rng.multinomial(n, np.full(n, 1 / n), DRAWS).astype(float)
        parts[b] = np.vstack([np.ones(n), draws])
    for scope in (*HELD, "pooled"):
        books = HELD if scope == "pooled" else [scope]
        weights = np.concatenate([parts[b] for b in books], axis=1)
        totals = {m: weights @ np.concatenate([data[b][m] for b in books]) for m in ALL}
        cap = sum(cap_for_book(b) for b in books)
        for metric in ("rrse", "top1"):
            higher = metric == "top1"
            values = {
                m: (t[:, 3] / t[:, 0] if higher else np.sqrt(t[:, 2] / t[:, 1]))
                for m, t in totals.items()
            }
            other = (*STATIC, "training_mean") + (("popular",) if higher else ())
            out.extend(
                contrast(
                    scope,
                    cap,
                    metric,
                    values,
                    groups(other),
                    higher=higher,
                    principal=scope == "pooled",
                )
            )
    return out


def report():
    rows, checks = [], []
    chapters = {}
    for book in HELD:
        chapters[book] = {}
        for method in ALL:
            assert done(book, method)
            data = json.loads(path(book, method).read_text())
            rows.append(data["score"])
            chapters[book][method] = np.asarray(data["chapter"])
        checks.append(json.loads((ROOT / f"check-{book}.json").read_text()))
    table = comparisons(chapters)
    assert sum(r["principal"] for r in table) == 4
    save_csv(OUTPUT / "full-scores.csv", rows)
    save_csv(OUTPUT / "full-checks.csv", checks)
    save_csv(PAPERS, table)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--books", nargs="*", choices=HELD, default=HELD)
    q.add_argument("--methods", nargs="*", choices=(*BASES, *OTHERS), default=(*BASES, *OTHERS))
    q.add_argument("--audit", action="store_true")
    q.add_argument("--report", action="store_true")
    args = q.parse_args()
    for b in args.books:
        evaluate(b, args.methods, args.audit or args.report)
    if args.report:
        report()

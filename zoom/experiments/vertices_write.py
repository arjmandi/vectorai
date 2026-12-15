"""Write each book from its original vectors and training directions alone."""

import argparse
import json
import shutil
import time
from dataclasses import asdict

import numpy as np

from src.edge_data import digest
from src.vertex_atlas import ids
from src.vertex_controls import full_packet
from src.vertex_data import FOLDER, check, load, ptr, titles
from src.vertex_packet import correction, design, linear
from src.vertex_study import (
    BUDGET,
    SHAPES,
    agreed,
    folder,
    identity,
    probes,
    read_book,
    save,
    shared,
    verify,
)
from src.vertex_support import Support, combine, direct

from .common import write


def stack(a, b):
    if a.value.shape != b.value.shape:
        raise ValueError("Different calibration sizes")
    return Support(np.vstack((a.value, b.value)), None, a.opened + b.opened, a.probes + b.probes)


def write_book(b, recipes, atlas, other, tree, q):
    out = folder(b)
    out.mkdir(exist_ok=True, parents=True)
    file = out / "sealed.json"
    if file.exists():
        return read_book(b, recipes)
    if shutil.disk_usage(FOLDER).free < 3 * 2**30:
        raise OSError("Insufficient scratch space")
    start = time.perf_counter()
    events = []

    def record(label, t):
        elapsed = time.perf_counter() - t
        events.append(dict(book=b, event=label, seconds=elapsed))
        return elapsed

    meta = check(b, "docs")
    origin = bytes.fromhex(meta["record"])
    x = load(b, verify=False)
    p = ptr(b)
    n = len(x)
    g = len(p) - 1
    code = ids(b)
    record("load", start)
    t = time.perf_counter()
    data = combine(x, p, code)
    record("word_groups", t)
    t = time.perf_counter()
    vq, distortion = tree.convert(x, p)
    record("geometry_groups", t)
    t = time.perf_counter()
    first = direct(q[:BUDGET], x, p, True)
    record("teacher_gradients", t)
    t = time.perf_counter()
    second = direct(q[BUDGET:], x, p, False)
    record("second_scores", t)
    table = {BUDGET: first, 2 * BUDGET: stack(first, second)}
    del second
    packs = {}
    for group in dict.fromkeys(r.group for r in recipes):
        choices = [r for r in recipes if r.group == group]
        rate, ctx = SHAPES[group]
        desc = other if group in ("vq", "residual") else atlas
        src = vq if group == "vq" else data
        layout = None
        reduced = {}
        info = dict(
            types=0,
            pairs=0,
            incidence=0,
            slopes=0,
            marker=0,
            context=0,
            levels=0,
            zeros=0,
            b0=0,
            b1=0,
            b2=0,
            b3=0,
            b4=0,
            b5=0,
            b6=0,
            b7=0,
            b8=0,
        )
        if group not in ("residual", "scalar"):
            t = time.perf_counter()
            layout = design(src, n, desc, origin, rate, ctx)
            record("design_" + group, t)
            t = time.perf_counter()
            reduced[BUDGET] = layout.index.apply(q[:BUDGET], True)
            record("support_" + group, t)
            if any(recipe.probes == 2 * BUDGET for recipe in choices):
                t = time.perf_counter()
                more = layout.index.apply(q[BUDGET:], False)
                reduced[2 * BUDGET] = stack(reduced[BUDGET], more)
                del more
                record("second_" + group, t)
            counts = np.bincount(layout.sizes, minlength=9)
            info.update(
                types=len(layout.sizes),
                pairs=len(src.groups),
                incidence=len(layout.edges),
                slopes=layout.plan.slopes,
                marker=layout.plan.marker,
                context=layout.plan.context,
                levels=layout.plan.levels,
                zeros=int(counts[0]),
                **{f"b{i}": int(v) for i, v in enumerate(counts)},
            )
        for recipe in choices:
            now = time.perf_counter()
            if group == "scalar":
                raw = linear(n, desc, origin, rate, q[:BUDGET], first, recipe.ridge)
            elif group == "residual":
                raw = full_packet(x, p, desc, tree, origin)
            else:
                m = recipe.probes or BUDGET
                raw = correction(
                    layout, desc, src, q[:m], table[m], reduced[m], recipe.fit, recipe.ridge
                )
            seconds = record("write_" + recipe.key, now)
            begin = time.perf_counter()
            h = save(b, raw)
            record("verify_" + recipe.key, begin)
            packs[recipe.key] = dict(
                book=b,
                **asdict(recipe),
                budget=rate,
                bytes=len(raw),
                positions=n,
                paragraphs=g,
                sha256=h,
                shared=desc.key.hex(),
                **info,
                seconds=seconds,
            )
            del raw
        del layout, reduced
        print("writing", b, group, len(choices), round(time.perf_counter() - start, 3), flush=True)
    entries = [packs[c.key] for c in recipes]
    report = dict(
        book=b,
        contract=identity(recipes),
        source=origin.hex(),
        positions=n,
        groups=g,
        assign_mse=distortion,
        events=events,
        records=entries,
    )
    tmp = file.with_suffix(".stage")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)
    return read_book(b, recipes)


def main(split, verify_only):
    verify("VERTICES-MENU.sha256", ("VERTICES-MENU.md", "experiments/vertices_write.py"))
    for name in ("ATLAS-FIT", "CENTROIDS-FIT", split.upper() + "_DOCS", split.upper() + "_CODES"):
        verify(f"VERTICES-{name}.sha256")
    recipes = agreed(split)
    atlas, alt, tree = shared()
    q = probes()
    events = []
    rows = []
    locks = []
    for b in titles(split):
        summary = (
            read_book(b, recipes) if verify_only else write_book(b, recipes, atlas, alt, tree, q)
        )
        if summary["source"] != check(b, "docs")["record"]:
            raise ValueError("Different source")
        rows.extend(summary["records"])
        events.extend(summary["events"])
        locks.append(
            dict(
                book=b,
                source=summary["source"],
                positions=summary["positions"],
                groups=summary["groups"],
                records=len(summary["records"]),
                contract=summary["contract"],
                assignment_mse=summary["assign_mse"],
                seal=digest(folder(b) / "sealed.json"),
            )
        )
        print("verified", b, len(summary["records"]), flush=True)
    if not verify_only:
        for name, table in (("records", rows), ("costs", events), ("seals", locks)):
            write("vertices_" + split + "_" + name, table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    main(args.split, args.verify_only)

"""Pay for independent selected records. Isolate reads and verify first-choice bounds."""

import argparse
import json
import resource
from time import perf_counter as clock

from counter_data import MANIFEST, split
from counter_head import bundle
from counter_trial import MODULES, SIDES
from counter_write import ARMS
from number_fit import AIMS, RATES, flags
from number_report import summarize
from number_run import question, validate
from public_worker import worker
from relation_assets import shared
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from zone_audit import agreement, audit
from zone_fit import digest as signature
from zone_fit import policies, writer
from zone_planes import PLANS

from common import digest, save_json, verify

MODULES_EXTRA = (*MODULES, "zone_planes", "zone_wire", "zone_reader")


def path_for(i, cap, side):
    name = f"{i:02}-{cap}-{side}"
    return ROOT / "zone-writes" / f"{name}.json", CACHE / "zones" / name


def target(i, cap, side):
    return ROOT / "zone-reads" / path_for(i, cap, side)[0].name


def prefix(pilot):
    return "zone-selected-pilot" if pilot else "zone-selected"


def grid(pilot):
    path = ROOT / ("zone-pilot-plans.json" if pilot else "zone-dev-plans.json")
    data = json.loads(path.read_text())
    spec = json.loads(MANIFEST.read_text())["dev"]["rows"]
    n = 1 if pilot else len(spec)
    keys = {(i, cap, s) for i in range(n) for cap in RATES for s in SIDES}
    cases = {(r["i"], r["cap"], r["side"]): r for r in data["cases"]}
    if (
        len(data["cases"]) != len(keys)
        or set(cases) != keys
        or data["pairs"] != n
        or tuple(map(tuple, data["plans"])) != PLANS
    ):
        raise ValueError("Wrong bound table")
    return spec[:n], cases, digest(path)


def write_case(i, cap, side, doc, assets, mask, folder):
    start = clock()
    h = context(assets[0], embeddings(assets[0])[doc.ids])
    encoded = clock() - start
    arms, src = writer(h, assets, cap, mask)
    modes = policies(arms)
    for aim, methods in arms.items():
        dest = folder / aim
        dest.mkdir(exist_ok=True, parents=True)
        for name, (w, _) in methods.items():
            f = dest / name
            f.write_bytes(w)
            verify(f, modes[aim]["outcomes"][name]["sha256"])
    return dict(
        i=i,
        side=side,
        n=len(h),
        cap=cap,
        uid=doc.uid,
        modes=modes,
        **src,
        encoded_s=encoded,
        source_bytes=len(doc.text.encode()),
        writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def publish(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".json.part")
    save_json(part, row)
    part.replace(path)


def fit(pilot):
    t = clock()
    spec, plans, sha = grid(pilot)
    assets = shared()
    tok = assets[1]
    docs, _ = split(tok)
    start = clock()
    mask = flags(tok)
    setup = clock() - start
    index = []
    for (i, cap, side), screen in plans.items():
        f, folder = path_for(i, cap, side)
        if f.exists():
            row = json.loads(f.read_text())
        else:
            doc = docs["dev"][i][SIDES.index(side)]
            row = write_case(i, cap, side, doc, assets, mask, folder)
        audit(row, spec[i], i, cap, side, folder, screen)
        if not f.exists():
            publish(f, row)
        index.append(dict(name=f.name, sha256=digest(f)))
        print("fits", len(index), len(plans), i, cap, side, round(clock() - t, 1), flush=True)
    publish(
        ROOT / f"{prefix(pilot)}-fit.json",
        dict(
            files=index,
            labels=int(mask.sum()),
            flag_bytes=mask.nbytes,
            flag_seconds=setup,
            flag_hash=signature(mask.tobytes()),
            elapsed=clock() - t,
            grid=sha,
            split=digest(MANIFEST),
            writer=digest(ROOT / "zone_fit.py"),
        ),
    )


def writes(pilot, archived=False):
    spec, plans, sha = grid(pilot)
    run = json.loads((ROOT / f"{prefix(pilot)}-fit.json").read_text())
    verify(MANIFEST, run["split"])
    verify(ROOT / "zone_fit.py", run["writer"])
    if run["grid"] != sha:
        raise ValueError("Grid changed")
    rows = {}
    for ((i, cap, side), screen), entry in zip(plans.items(), run["files"], strict=True):
        f, folder = path_for(i, cap, side)
        if entry["name"] != f.name:
            raise ValueError("Wrong write order")
        row = json.loads(verify(f, entry["sha256"]).read_text())
        audit(row, spec[i], i, cap, side, None if archived else folder, screen)
        rows[i, cap, side] = row
    return spec, plans, run, rows


def read(pilot):
    t = clock()
    spec, plans, run, src = writes(pilot)
    assets = bundle(shared())
    docs, _ = split(assets[1])
    mask = flags(assets[1])
    if signature(mask.tobytes()) != run["flag_hash"]:
        raise ValueError("Different flags")
    proofs = []
    with worker(MODULES_EXTRA, "zone_reader") as client:
        for (i, cap, side), row in src.items():
            f = target(i, cap, side)
            if f.exists():
                r = json.loads(f.read_text())
            else:
                doc = docs["dev"][i][SIDES.index(side)]
                r = question(doc, row, spec[i], mask, assets, client, path_for=path_for)
            validate(r, row, spec[i], path_for=path_for)
            agreement(r, row, plans[i, cap, side])
            if not f.exists():
                publish(f, r)
            proofs.append(dict(name=f.name, sha256=digest(f)))
            print("reads", len(proofs), len(src), i, cap, side, round(clock() - t, 1), flush=True)
    publish(
        ROOT / f"{prefix(pilot)}-read.json",
        dict(rows=proofs, elapsed_s=clock() - t, packets=len(proofs) * len(ARMS) * len(AIMS)),
    )


def results(pilot, archived=False):
    spec, plans, run, src = writes(pilot, archived)
    path = ROOT / f"{prefix(pilot)}-read.json"
    files = json.loads(path.read_text())
    output = {}
    for ((i, cap, side), row), e in zip(src.items(), files["rows"], strict=True):
        f = target(i, cap, side)
        if f.name != e["name"]:
            raise ValueError("Invalid read order")
        r = json.loads(verify(f, e["sha256"]).read_text())
        validate(r, row, spec[i], path_for=path_for)
        agreement(r, row, plans[i, cap, side])
        output[i, cap, side] = r
    if files["packets"] != len(spec) * 2 * 2 * 20 * 2:
        raise ValueError("Incorrect number of records")
    price = dict(
        source=digest(path),
        flags=run["labels"],
        flag_seconds=run["flag_seconds"],
        flag_bytes=run["flag_bytes"],
        packets=files["packets"],
        encoded_s=sum(row["encoded_s"] for row in src.values()),
        writer_peak=max(row["writer_peak"] for row in src.values()),
        grader_peak=max(r["grader_peak"] for r in output.values()),
        grader_peak_mlx=max(r["grader_peak_mlx"] for r in output.values()),
    )
    return spec, src, output, price


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("fit", "read", "report"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    if args.archived and args.step != "report":
        parser.error("Archives for post-checks only")
    if args.step == "fit":
        fit(args.pilot)
    elif args.step == "read":
        read(args.pilot)
    else:
        summarize(args.pilot, results(args.pilot, args.archived), prefix="zone-selected")


if __name__ == "__main__":
    main()

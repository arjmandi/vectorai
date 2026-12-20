"""Independently verify measurements and the state lift from variable-length packets."""

import argparse
import json
import resource
from time import perf_counter as clock

from compact_run import PANEL
from feed_price import SPEC, folder, read_spec
from feed_wire import PROGRAMS
from public_worker import worker
from surface_fit import ROOT

from common import digest, save_json, verify

MODULES = (
    *PANEL.modules,
    "prior_equation",
    "feed_prior",
    "dyadic_price",
    "feed_wire",
    "feed_reader",
)
DEST = ROOT / "feed-reads"


def check(item, row):
    for k in ("i", "version", "expanded", "target"):
        if item[k] != row[k]:
            raise ValueError("Changed source")
    if set(row["outcomes"]) != set(PROGRAMS):
        raise ValueError("Method set changed")
    for g, r in row["outcomes"].items():
        w = item["records"][g]
        if (
            r["sha256"] != w["sha256"]
            or r["expanded"] != row["expanded"]
            or r["exact"] != int(r["state"] == item["target"])
            or any(r["info"][k] != w["rate"][k] for k in ("extra", "calls", "prefix", "interval"))
            or abs(r["info"]["spare"] - w["rate"]["spare"]) > 1e-8
        ):
            raise ValueError("Restored path does not match")


def grade(item, client):
    row = {k: item[k] for k in ("i", "version", "expanded", "target")}
    row["outcomes"] = {}
    for name in PROGRAMS:
        w = item["records"][name]
        data = verify(folder(item) / name, w["sha256"]).read_bytes()
        t = clock()
        x = client.ask(data, [])
        elapsed = clock() - t
        row["outcomes"][name] = dict(
            sha256=w["sha256"],
            expanded=str(x["expanded"]),
            state=str(x["state"]),
            words=str(x["words"]),
            exact=int(str(x["state"]) == item["target"]),
            info=json.loads(str(x["stats"])),
            decode_s=float(x["decode_s"]),
            lift_s=float(x["lift_s"]),
            peak=int(x["peak"]),
            wall_s=elapsed,
        )
    check(item, row)
    return row


def path(item):
    return DEST / (folder(item).name + ".json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    start = clock()
    spec = ROOT / "feed-price-pilot.json" if args.pilot else SPEC
    items = json.loads(spec.read_text())["rows"] if args.pilot else read_spec()["rows"]
    DEST.mkdir(exist_ok=True)
    records = []
    with worker(MODULES, "feed_reader") as c:
        for j, item in enumerate(items, 1):
            p = path(item)
            if p.exists():
                row = json.loads(p.read_text())
                check(item, row)
            else:
                row = grade(item, c)
                tmp = p.with_suffix(".json.part")
                save_json(tmp, row)
                tmp.replace(p)
            records.append(dict(path=p.name, sha256=digest(p)))
            print(j, len(items), len(PROGRAMS), round(clock() - start, 1), flush=True)
    save_json(
        ROOT / ("feed-dry.json" if args.pilot else "feed-verified.json"),
        dict(
            source=digest(spec),
            rows=records,
            elapsed_s=clock() - start,
            worker_parent_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

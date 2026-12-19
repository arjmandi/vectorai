"""Restore frozen assets into a new workspace and check the first two independent fits."""

import argparse
import contextlib
import io
import json
import shutil
from pathlib import Path

import relation_restore
from counter_data import MANIFEST
from counter_inventory import SHA256, SOURCE
from counter_run import PIN, lock
from counter_screen import RATES
from counter_trial import checked, names
from relation_inputs import needed
from surface_fit import ROOT
from surface_inputs import DATA_URL

from common import save_json, verify
from prepare import fetch


def inputs(download=False):
    for path, sha, url in (*needed(), (SOURCE, SHA256, DATA_URL + SOURCE.name)):
        if download:
            fetch(url, path, sha)
        verify(path, sha)
        print(path.name, path.stat().st_size, "verified")


def materialize():
    lock()
    (ROOT / "tmp").mkdir(exist_ok=True)
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        relation_restore.materialize()
    dest = Path(capture.getvalue().strip())
    assert dest.is_dir() and dest.parent == ROOT / "tmp"
    for name, value in json.loads(PIN.read_text())["files"].items():
        src = verify(ROOT / name, value)
        if not (dest / name).exists():
            shutil.copyfile(src, dest / name)
        verify(dest / name, value)
    shutil.copyfile(PIN, dest / PIN.name)
    print(dest, flush=True)


def audit(target):
    source = json.loads(MANIFEST.read_text())["dev"]["rows"][0]
    cases = []
    for cap in RATES:
        path, folder = names("dev", 0, cap)
        new = checked(
            target / path.relative_to(ROOT),
            source,
            "dev",
            0,
            cap,
            "development",
            target / folder.relative_to(ROOT),
        )
        old = checked(path, source, "dev", 0, cap, "development", None)
        for side in new["sides"]:
            a, b = [r["sides"][side] for r in (old, new)]
            for k, orig in a["outcomes"].items():
                item = b["outcomes"][k]
                cases.append(
                    dict(
                        cap=cap,
                        side=side,
                        method=k,
                        same_packet=orig["sha256"] == item["sha256"],
                        same_trace=orig["trace"] == item["trace"],
                        same_edits=orig["edits"] == item["edits"],
                        same_state_error=orig["sse"] == item["sse"],
                        same_teacher=a["teacher"]["trace"] == b["teacher"]["trace"],
                        same_selection=a["selected"] == b["selected"],
                        same_target=a["target"] == b["target"],
                    )
                )
    totals = {k: sum(r[k] for r in cases) for k in cases[0] if k.startswith("same_")}
    save_json(ROOT / "counter-restored.json", dict(**totals, packets=len(cases), cases=cases))
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument("--fetch", action="store_true")
    group.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.verify or args.fetch:
        inputs(args.fetch)
    elif args.audit:
        audit(args.audit)
    else:
        materialize()

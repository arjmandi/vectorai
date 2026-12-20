"""Restore shared fits, exact frozen files and no saved document packets."""

import argparse
import contextlib
import io
import json
import shutil
from pathlib import Path

import scope_restore
from hop_choice import ARMS, RATES
from hop_inventory import DATA, SHA
from hop_run import PIN, lock
from hop_split import SPLIT
from hop_trial import paths, verify_item
from surface_fit import MODEL, ROOT, WEIGHTS

from common import save_json, verify


def inputs():
    for path, sha in [*((MODEL / k, h) for k, h in WEIGHTS.items()), (DATA, SHA)]:
        verify(path, sha)
        print(path.name, path.stat().st_size, "verified")


def workspace():
    lock()
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        scope_restore.workspace()
    dest = Path(capture.getvalue().strip())
    if not dest.is_dir() or dest.parent != ROOT / "tmp":
        raise ValueError("No fresh workspace")
    for k, h in json.loads(PIN.read_text())["files"].items():
        src = verify(ROOT / k, h)
        if not (dest / k).exists():
            shutil.copyfile(src, dest / k)
        verify(dest / k, h)
    shutil.copyfile(PIN, dest / PIN.name)
    print(dest, flush=True)


def audit(target):
    source = json.loads(SPLIT.read_text())["dev"][0]
    detail = []
    if target.resolve() == ROOT.resolve():
        raise ValueError("Use an independent replay")
    for rate in RATES:
        path, folder = paths("dev", rate, source["i"])
        runs = []
        for base in (ROOT, target):
            item = json.loads((base / path.relative_to(ROOT)).read_text())
            verify_item(item, source, "dev", rate, "development", base / folder.relative_to(ROOT))
            runs.append(item)
        a, b = runs
        for key in ARMS:
            left, right = [r["outcomes"][key] for r in runs]
            detail.append(
                dict(
                    method=key,
                    rate=rate,
                    same_target=a["target"] == b["target"],
                    same_selection=a["selected"] == b["selected"],
                    same_packet=left["sha256"] == right["sha256"],
                    same_score=left["sse"] == right["sse"],
                    same_options=left["write"]["options"] == right["write"]["options"],
                    same_pieces=left["correct"] == right["correct"],
                    same_answers=left["trace"] == right["trace"],
                    same_teacher=a["teacher"]["trace"] == b["teacher"]["trace"],
                    same_wording=a["wording"]["trace"] == b["wording"]["trace"],
                )
            )
    summary = {k: sum(x[k] for x in detail) for k in detail[0] if k.startswith("same_")}
    save_json(
        ROOT / "hop-restored.json", dict(summary=summary, packets=len(detail), details=detail)
    )
    print(summary, flush=True)
    if set(summary.values()) != {len(detail)}:
        raise ValueError("Changed development results")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.verify:
        inputs()
    elif args.audit:
        audit(args.audit)
    else:
        workspace()


if __name__ == "__main__":
    main()

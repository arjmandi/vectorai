"""Restore all public fit files in a fresh directory, or audit a replay of both pilot trials."""

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import turn_restore
from relation_run import PIN, lock
from relation_trial import checked
from surface_fit import CACHE, ROOT

from common import digest, save_json, verify

BUNDLE = ROOT / "relation-shared.zip"
INDEX = ROOT / "relation-shared.json"
CALIBRATIONS = ("relation-order", "relation-static", "relation-attention")


def manifest():
    return {
        f"{name}.npz": json.loads((ROOT / f"{name}.json").read_text())["sha256"]
        for name in CALIBRATIONS
    }


def pack():
    tmp = BUNDLE.with_suffix(".zip.part")
    records = manifest()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, value in records.items():
            data = verify(CACHE / name, value).read_bytes()
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(BUNDLE)
    save_json(
        INDEX,
        dict(
            sha256=digest(BUNDLE),
            bytes=BUNDLE.stat().st_size,
            assets=records,
            previous=digest(turn_restore.INDEX),
        ),
    )


def materialize():
    index = json.loads(INDEX.read_text())
    assert index["assets"] == manifest() and index["previous"] == digest(turn_restore.INDEX)
    with contextlib.redirect_stdout(io.StringIO()):
        dest = turn_restore.materialize()
    folder = dest / "tmp" / "surface"
    with zipfile.ZipFile(verify(BUNDLE, index["sha256"])) as z:
        for name, value in index["assets"].items():
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == value
            (folder / name).write_bytes(data)
    if PIN.exists():
        lock()
        files = json.loads(PIN.read_text())["files"]
        for name, sha in files.items():
            verify(ROOT / name, sha)
            if not name.endswith(".py"):
                shutil.copyfile(ROOT / name, dest / name)
        shutil.copyfile(PIN, dest / PIN.name)
    else:
        for name in ("relation-split", "relation-blocks", "relation-news", *CALIBRATIONS):
            shutil.copyfile(ROOT / f"{name}.json", dest / f"{name}.json")
    print(dest, flush=True)


def audit(target):
    spec = json.loads((ROOT / "relation-blocks.json").read_text())
    cases = []
    for i, cap in [(0, 2048), (1, 1792)]:
        label = f"{i:02}-{cap}"
        rel = Path("relation-dev") / f"{label}.json"
        folder = target / "tmp" / "surface" / "relation-packets" / "dev" / label
        report = checked(target / rel, spec["dev"]["rows"][i], "dev", i, cap, "development", folder)
        original = json.loads((ROOT / rel).read_text())
        for name, old in original["outcomes"].items():
            new = report["outcomes"][name]
            cases.append(
                dict(
                    i=i,
                    cap=cap,
                    method=name,
                    same_packet=old["sha256"] == new["sha256"],
                    same_state_error=old["sse"] == new["sse"],
                    same_answers=old["trace"] == new["trace"],
                    same_teacher=report["teacher"]["trace"] == original["teacher"]["trace"],
                    same_target=report["target"] == original["target"],
                    max_count_change=abs(old["top1"] - new["top1"]),
                )
            )
    totals = {k: sum(r[k] for r in cases) for k in cases[0] if k.startswith("same_")}
    out = dict(**totals, packets=len(cases), cases=cases)
    save_json(ROOT / "relation-replay-restored.json", out)
    print(totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    if args.pack:
        pack()
    elif args.audit:
        audit(args.audit)
    else:
        materialize()

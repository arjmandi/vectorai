"""Restore the complete scope study under a new cache. Public data are independently verified."""

import argparse
import contextlib
import io
import json
import shutil
from pathlib import Path

import counter_restore
from scope_inventory import SHA, SOURCE
from scope_run import PIN, lock
from scope_sources import SPEC, VERSIONS
from scope_trial import checked, names
from surface_fit import MODEL, ROOT, WEIGHTS
from surface_inputs import DATA_URL, URL

from common import save_json, verify
from prepare import fetch


def inputs(download):
    files = [(MODEL / k, sha, URL + k) for k, sha in WEIGHTS.items()]
    for path, sha, url in [*files, (SOURCE, SHA, DATA_URL + SOURCE.name)]:
        if download:
            fetch(url, path, sha)
        verify(path, sha)
        print(path.name, path.stat().st_size, "verified")


def workspace():
    lock()
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        counter_restore.materialize()
    dest = Path(text.getvalue().strip())
    if not dest.is_dir() or dest.parent != ROOT / "tmp":
        raise RuntimeError("Fresh directory missing")
    for name, value in json.loads(PIN.read_text())["files"].items():
        src = verify(ROOT / name, value)
        if not (dest / name).exists():
            shutil.copyfile(src, dest / name)
        verify(dest / name, value)
    shutil.copyfile(PIN, dest / PIN.name)
    print(dest, flush=True)


def audit(target, cap):
    source = json.loads(SPEC.read_text())["dev"][0]
    path, folder = names("dev", 0, cap)
    seq = []
    for base in (ROOT, target):
        seq.append(
            checked(
                base / path.relative_to(ROOT),
                source,
                "dev",
                0,
                cap,
                "development",
                base / folder.relative_to(ROOT),
            )
        )
    tests = []
    for v in VERSIONS:
        a, b = [r["sides"][v] for r in seq]
        for k, r in a["outcomes"].items():
            t = b["outcomes"][k]
            tests.append(
                dict(
                    version=v,
                    method=k,
                    same_target=a["target"] == b["target"],
                    same_selection=a["selected"] == b["selected"],
                    same_packet=r["sha256"] == t["sha256"],
                    same_state_error=r["sse"] == t["sse"],
                    same_lexical=r["lexical_digest"] == t["lexical_digest"],
                    same_binding=r["binding"] == t["binding"],
                    same_neural=r["neural"] == t["neural"],
                )
            )
    summary = {k: sum(r[k] for r in tests) for k in tests[0] if k.startswith("same_")}
    save_json(
        ROOT / f"scope-restored-{cap}.json",
        dict(cap=cap, packets=len(tests), summary=summary, details=tests),
    )
    print(summary, flush=True)
    if any(v != len(tests) for v in summary.values()):
        raise ValueError("Nonidentical restored evaluation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--cap", type=int, choices=(448, 512), default=448)
    args = parser.parse_args()
    if args.verify or args.fetch:
        inputs(args.fetch)
    elif args.audit:
        audit(args.audit, args.cap)
    else:
        workspace()


if __name__ == "__main__":
    main()

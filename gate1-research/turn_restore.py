"""Reproduce the exact fitted reader and writer assets in a new scratch directory."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from surface_fit import CACHE, ROOT

from common import digest, save_json, verify

BUNDLE = ROOT / "turn-shared.zip"
INDEX = ROOT / "turn-shared.json"
RECEIPT = ROOT / "turn-lock.json"


def metadata(name):
    return json.loads((ROOT / name).read_text())


def manifest():
    rows = {}
    for path, spec in [
        ("inverse.npz", "surface-fit.json"),
        ("regions.npz", "surface-regions.json"),
        ("turn-static.npz", "turn-static.json"),
    ]:
        rows[path] = metadata(spec)["sha256"]
    for k in ("turn-basis.npz", "turn-centers.npz"):
        rows[k] = metadata("turn-public.json")[k]["sha256"]
    for b, item in metadata("turn-neural.json")["rates"].items():
        rows[f"turn-net-{b}.npz"] = item["sha256"]
    return rows


def pack():
    tmp = BUNDLE.with_suffix(".zip.part")
    records = manifest()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, sha in records.items():
            if name in ("inverse.npz", "regions.npz"):
                continue
            data = verify(CACHE / name, sha).read_bytes()
            info = zipfile.ZipInfo(name)
            out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    tmp.replace(BUNDLE)
    save_json(
        INDEX,
        dict(
            sha256=digest(BUNDLE),
            bytes=BUNDLE.stat().st_size,
            receipt=digest(RECEIPT),
            assets=records,
        ),
    )


def materialize():
    index = metadata(INDEX.name)
    files = manifest()
    assert index["receipt"] == digest(RECEIPT) and files == index["assets"]
    dest = Path(tempfile.mkdtemp(prefix="frozen-turn.", dir=ROOT / "tmp"))
    folder = dest / "tmp" / "surface"
    folder.mkdir(parents=True)
    for path in ROOT.glob("*.py"):
        shutil.copyfile(path, dest / path.name)
    for name, value in metadata(RECEIPT.name)["files"].items():
        src = verify(ROOT / name, value)
        if src.suffix != ".py":
            shutil.copyfile(src, dest / name)
    shutil.copyfile(RECEIPT, dest / RECEIPT.name)
    with (
        zipfile.ZipFile(verify(BUNDLE, index["sha256"])) as z,
        zipfile.ZipFile(ROOT / "surface-kit.zip") as original,
    ):
        for name, value in files.items():
            data = (
                original.read("public/" + name)
                if name in ("inverse.npz", "regions.npz")
                else z.read(name)
            )
            assert hashlib.sha256(data).hexdigest() == value
            (folder / name).write_bytes(data)
    print(dest, flush=True)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    (ROOT / "tmp").mkdir(exist_ok=True)
    if args.pack:
        pack()
    else:
        materialize()


if __name__ == "__main__":
    main()

"""Build a deterministic NumPy-only kit, excluding corpora and all document arrays."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from common import OUTPUT
from machine import assets, selection, writer

ROOT = "Vectorai-Writer"
SOURCES = (
    "common.py",
    "interpreter.py",
    "lab.py",
    *(
        f"machine/{s}.py"
        for s in (
            "__init__",
            "attributes",
            "criteria",
            "packet",
            "tree",
            "profiles",
            "equation",
            "words",
            "writer",
            "reader",
            "isolate",
            "assets",
            "selection",
            "cli",
            "inspect_input",
        )
    ),
    "machine/profiles.json",
    "machine/EQUATIONS.md",
)
MAIN = '''"""Resolve packaged public assets independently of the caller's working directory."""
from pathlib import Path
import common

common.CACHE = Path(__file__).resolve().parent / "weights"
common.OUTPUT = Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    from lab import main
    main()
'''


def collect():
    files = {"run.py": MAIN.encode(), "README.md": Path("KIT.md").read_bytes()}
    for name in SOURCES:
        files[name] = Path(name).read_bytes()

    def include(path):
        dest = str(path)
        if dest.startswith("tmp/"):
            dest = "weights/" + dest[4:]
        if not dest.startswith(("weights/", "results/")):
            raise ValueError(f"Unrecognized public asset {path.name}")
        files[dest] = path.read_bytes()

    include(assets.head())
    include(assets.word_head())

    # Keep only the entries the public loader needs.
    def subset(path, names):
        data = json.loads(path.read_text())
        files[str(path)] = (json.dumps({k: data[k] for k in names}, sort_keys=True) + "\n").encode()

    subset(OUTPUT / "shared.json", ("reader.npy",))
    subset(OUTPUT / "machine-words.json", ("sha256",))
    subset(selection.SPECS, ("policies",))
    for family in writer.FAMILIES:
        selection.policy(family)
        include(selection.policy_path(family))
    for code in selection.codes():
        parts = ("reader",) if code.startswith("tree") else ("reader", "writer")
        for part in parts:
            include(assets.path(code, part))
        subset(OUTPUT / f"machine-fit-{code}.json", parts)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def package(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as out:
        for name, data in sorted(files.items()):
            if (
                not name
                or name.startswith("/")
                or "\\" in name
                or any(p in {"", ".", ".."} for p in name.split("/"))
            ):
                raise ValueError("Invalid archive entry")
            entry = ZipInfo(f"{ROOT}/{name}", date_time=(2026, 12, 19, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            out.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("out", type=Path, nargs="?", default=Path("tmp/exports") / (ROOT + ".zip"))
    dest = q.parse_args().out
    collection = collect()
    package(dest, collection)
    print(dest, len(collection), dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())

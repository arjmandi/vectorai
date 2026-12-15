"""Record omitted, regenerable experiment products without weakening source checks.

By default, write a public inventory from the reviewed local inclusion and
omission lists. No log, local absolute path or dataset row enters this file.
"""

import argparse
import csv
import hashlib
import re
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
NAME = "LOCAL_ARTIFACTS.tsv"
FIELDS = ["path", "reason", "size", "sha256"]
REASONS = {
    "Supplementary experiment table",
    "Trained model checkpoint",
    "Derived arrays or fitted parameters",
    "Large experiment table",
    "Per-item evaluation records",
    "Item identifiers or responses",
    "Source identifiers",
    "Fitted model coefficients",
    "Detailed experiment records",
    "Requires separate review",
}


def entry(row):
    p = PurePosixPath(row["path"])
    if (
        len(p.parts) < 2
        or p.parts[0] not in ("results", "output")
        or ".." in p.parts
        or str(p) != row["path"]
        or "\\" in str(p)
        or any(ord(c) < 32 for c in str(p))
    ):
        raise ValueError(f"Only relative result files are eligible: {p}")
    if not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
        raise ValueError(f"Invalid digest of {p}")
    if row["reason"] not in REASONS or not row["size"].isdecimal():
        raise ValueError(f"Invalid description of {p}")
    return str(p)


def read(path):
    if not path.is_file():
        return {}
    rows = {}
    with path.open(encoding="utf-8", newline="") as fp:
        data = csv.DictReader(fp, delimiter="\t")
        if data.fieldnames != FIELDS:
            raise ValueError("Invalid omission inventory")
        for r in data:
            if None in r or None in r.values():
                raise ValueError("Invalid omission record")
            key = entry(r)
            if key in rows:
                raise ValueError(f"Repeated path {key}")
            rows[key] = r
    return rows


def build(root, inclusion, omission, target):
    keep = set(inclusion.read_text().splitlines())
    if not omission.is_file() or not keep:
        raise ValueError("The reviewed lists are missing")
    omit = read(omission)
    if keep & omit.keys():
        raise ValueError("A path is both included and excluded")
    inventory = {}
    for rel in sorted(keep):
        if "/" in rel or not rel.endswith(".sha256"):
            continue
        for line in (root / rel).read_text().splitlines():
            if not re.fullmatch("[0-9a-f]{64} [ *].+", line):
                raise ValueError(f"Invalid manifest {rel}")
            k = line[66:]
            if not k.startswith(("output/", "results/")) or k in keep:
                continue
            if k not in omit:
                raise ValueError(f"No decision on {k} in {rel}")
            record = omit[k]
            if record["sha256"] != line[:64]:
                raise ValueError(f"Manifest disagrees with local list for {k}")
            if k in inventory:
                continue
            path = root / k
            if path.resolve() != path or path.stat().st_size != int(record["size"]):
                raise ValueError(f"Unexpected product {k}")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Changed artifact {k}")
            inventory[k] = record
    tmp = target.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, delimiter="\t", fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(inventory[k] for k in sorted(inventory))
    if read(tmp) != inventory:
        raise ArithmeticError("Inventory did not round trip")
    tmp.replace(target)
    return len(inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", type=Path, default=ROOT / "tmp/git_inclusions.txt")
    parser.add_argument("--omit", type=Path, default=ROOT / "tmp/git_omissions.tsv")
    opts = parser.parse_args()
    count = build(ROOT, opts.include, opts.omit, ROOT / NAME)
    print(f"{count:,} checked local artifacts recorded in {NAME}")


if __name__ == "__main__":
    main()

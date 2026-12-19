"""Collect the frozen public release. Emit structural counts only."""

import json
import subprocess
import sys

from src.data import CACHE
from src.guten import check
from src.lilac import PIN, SPLITS, inspect_rows, signature, visible
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write
from .rooted_data import tab

HOME = CACHE / "lilac"
URL = "https://huggingface.co/datasets/lasha-nlp/CONDAQA/resolve/" + PIN + "/"


def dataset(part, fetch=False):
    n, sha = SPLITS[part]
    dest = HOME / "data" / (part + ".json")
    if fetch and not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        p = dest.with_suffix(".partial")
        subprocess.run(
            ["curl", "-LfsS", "--retry", "3", "--max-time", "300", "-o", str(p), URL + dest.name],
            check=True,
        )
        check(digest(p) == sha)
        p.replace(dest)
    check(digest(dest) == sha)
    with dest.open() as f:
        rows = [json.loads(line) for line in f]
    check(len(rows) == n)
    return rows


def requests(part):
    check_seals("LILAC-INPUTS", "LILAC-INPUT-CODE", "LILAC-PLAN")
    (sealed,) = [r for r in tab("lilac_inputs") if r["part"] == part]
    rows = list(map(visible, dataset(part)))
    check(signature(rows) == sealed["signature"] and len(rows) == int(sealed["n"]))
    return rows


def main(fetch):
    check_seals("LILAC-PLAN", "LILAC-INPUT-CODE", "HYACINTH-CODE")
    rows = []
    for part, (_, sha) in SPLITS.items():
        raw = dataset(part, fetch)
        r = dict(part=part, sha=sha, **inspect_rows(raw))
        print(part, r["n"], r["groups"], r["size4"], r["eligible"])
        rows.append(r)
    write("lilac_inputs", rows)


if __name__ == "__main__":
    main("--fetch" in sys.argv)

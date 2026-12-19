"""Fetch the two source editions, the authors' grader and the pinned model."""

import argparse
import subprocess
from pathlib import Path

from src.data import ROOT
from src.edge_data import DIR, digest

ORIGINAL = (
    "https://raw.githubusercontent.com/tonytan48/Re-DocRED/ccfb54f5ddf5836027c87badda10f6dfc56efaac"
)
EXPANDED = "https://raw.githubusercontent.com/klassessg/re2-docred/006412ef599a3fd6039b3746cc2d1e22fc600d62/dataset"
MODEL = "https://huggingface.co/raphaelmansuy/atlop-roberta-base-redocred/resolve/5a0d3c476779865aa87beff337068e2f8e607789"
RUNTIME = "https://huggingface.co/raphaelmansuy/atlop-roberta-base-onnx/resolve/d3c24311d59a089f60ed6525abf7397d23246707"


def url(filename):
    if filename.endswith("_revised.json"):
        return ORIGINAL + "/data/" + filename
    if filename.startswith("re2docred_"):
        return EXPANDED + "/" + filename
    if filename == "evaluation.py":
        return ORIGINAL + "/" + filename
    if filename == "best.pt":
        return MODEL + "/" + filename
    if filename.startswith("atlop-"):
        suffix = filename[6:]
        base = RUNTIME if suffix in ("config.json", "tokenizer.json", "rel_info.json") else MODEL
        return base + "/" + suffix
    raise ValueError("Check file list")


def fetch(check):
    DIR.mkdir(exist_ok=True, parents=True)
    for record in (ROOT / "EDGES-INPUT.sha256").read_text().splitlines():
        key, f = record.split(None, 1)
        path = ROOT / Path(f)
        if path.parent != DIR:
            raise ValueError("Wrong cache directory")
        src = url(path.name)
        if not path.exists() and not check:
            dest = path.with_suffix(path.suffix + ".part")
            subprocess.run(["curl", "-fsSL", "--retry", "3", src, "-o", str(dest)], check=True)
            if digest(dest) != key:
                raise ValueError(f"Different content at {src}")
            dest.replace(path)
        if not path.exists() or digest(path) != key:
            raise ValueError(f"Check local source {path.name}")
        print(path.name, src, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="Read the cache only")
    fetch(cli.parse_args().check)

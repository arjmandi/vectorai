"""Verify the frozen public release, calibration pool and natural relation data."""

import argparse

from relation_data import SHA
from surface_inputs import DATA_URL, files

from common import ZOOM, verify
from prepare import fetch


def needed():
    yield from files()
    name = "RelationExtraction.jsonl.gz"
    yield ZOOM / "tmp" / name, SHA, DATA_URL + name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for path, sha, url in needed():
        if args.fetch:
            fetch(url, path, sha)
        verify(path, sha)
        print(path.name, path.stat().st_size, "verified")


if __name__ == "__main__":
    main()

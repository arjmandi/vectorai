"""Verify the frozen public cased assets and two MRQA inputs."""

import argparse

from surface_fit import DATA, MODEL, REV, WEIGHTS

from common import ZOOM, verify
from prepare import fetch

URL = f"https://huggingface.co/deepset/roberta-base-squad2/resolve/{REV}/"
DATA_URL = "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/"


def files():
    for name, value in WEIGHTS.items():
        yield MODEL / name, value, URL + name
    for name, value in DATA.items():
        filename = name + ".jsonl.gz"
        yield ZOOM / "tmp" / filename, value, DATA_URL + filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for path, sha, url in files():
        if args.fetch:
            fetch(url, path, sha)
        verify(path, sha)
        print(path.name, path.stat().st_size, "verified")


if __name__ == "__main__":
    main()

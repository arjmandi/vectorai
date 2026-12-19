"""Verify the seven open-QA inputs. Only the explicit --fetch option downloads missing files."""

import argparse

from qa_data import MODEL, READER, SOURCES, checked_model

from common import MINILM, ZOOM, verify
from prepare import fetch

QA_BASE = "https://huggingface.co/deepset/minilm-uncased-squad2/resolve/934656cdda79824eabf503ed56e15c01ddbdbe3f/"
TOKEN_BASE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
DATA_BASE = "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/"
TOKEN = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"


def files():
    for name, digest in MODEL.items():
        yield READER / name, digest, QA_BASE + name
    yield MINILM / "tokenizer.json", TOKEN, TOKEN_BASE + "tokenizer.json"
    for name, digest in SOURCES.items():
        filename = name + ".jsonl.gz"
        yield ZOOM / "tmp" / filename, digest, DATA_BASE + filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    total = 0
    for target, sha, url in files():
        if args.fetch:
            fetch(url, target, sha)
        verify(target, sha)
        print(target, target.stat().st_size, "verified")
        total += target.stat().st_size
    checked_model()
    print("Combined size", total)


if __name__ == "__main__":
    main()

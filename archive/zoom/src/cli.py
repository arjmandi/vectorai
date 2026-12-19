"""Read and write local evidence indexes. Exact wording is retained. No service is called."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .library import Reader, serialize
from .net import Net


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("write")
    b.add_argument("paragraphs", type=Path, help="UTF-8 JSON array of paragraphs")
    b.add_argument("index", type=Path)
    r = sub.add_parser("read")
    r.add_argument("index", type=Path)
    r.add_argument("questions", nargs="+")
    r.add_argument("--policy", default="balanced")
    r.add_argument(
        "--minimum-score",
        type=float,
        help="Abstain below this score. 8.75 was calibrated for two-1.7 on a SQuAD v2 subsample.",
    )
    if (args := parser.parse_args()).mode == "write":
        if args.index.exists():
            parser.error("Index path already exists")
        docs = json.loads(args.paragraphs.read_text())
        if not isinstance(docs, list):
            parser.error("Input should be an array of paragraphs")
        serialize(docs, Net("bge"), args.index)
    else:
        results = Reader(args.index).read(
            args.questions, args.policy, minimum_score=args.minimum_score
        )
        print(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

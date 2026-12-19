"""Reconstruct a literal window from a single cased example packet and a question."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def public(fetch):
    root = HERE / "public"
    for name, item in json.loads((HERE / "model.json").read_text()).items():
        target = root / name
        if not target.is_file() and fetch:
            partial = target.with_suffix(target.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "3",
                    "--output",
                    str(partial),
                    item["url"],
                ],
                check=True,
            )
            if digest(partial) != item["sha256"]:
                raise ValueError(f"Incorrect downloaded asset {name}")
            partial.replace(target)
        if not target.is_file():
            raise FileNotFoundError(f"Run python read_surface.py --prepare for {name}")
        if digest(target) != item["sha256"]:
            raise ValueError(f"Incorrect file {name}")
    return root


def request(wire, q, shared, detail):
    from surface_grade import decoded, windows
    from surface_reader import predict
    from surface_wire import unpack

    if not q.strip():
        raise ValueError("A fresh question is required")
    _, tok, p, _ = shared
    packet = unpack(wire, p)
    res = predict(wire, [q], shared)
    i, j = map(int, res["positions"][0])
    ids = res["ids"]
    result = dict(
        bytes=len(wire),
        method=packet["method"],
        question=q,
        prediction=decoded(tok, ids[i:j]).strip(),
        range=[i, j],
        pieces=len(ids),
        shape=list(res["y"].shape),
        evaluations=res["calls"],
    )
    if detail:
        result["window"] = windows(tok, ids, i)[(48, 112, 224).index(detail)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--words", type=int, choices=(48, 112, 224))
    parser.add_argument("packet", type=Path, nargs="?")
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    if args.prepare:
        public(True)
        print("Public model files verified.")
        return
    if not args.packet or not args.question:
        parser.error("Provide a packet and a question or use --prepare")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from surface_reader import setup

    shared = setup(public(False))
    print(
        json.dumps(
            request(args.packet.read_bytes(), args.question, shared, args.words),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

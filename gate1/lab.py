"""Explore ten writing configurations locally, given continuous state vectors."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from machine import assets, cli, selection, writer
from machine.inspect_input import inventory


def example():
    # Build an artificial, ungraded vector signal from public centers, with no source text.
    rng = np.random.default_rng(9521772)
    centers = assets.parameters("tree-00", "reader")["table"][256:].astype(float)
    pick = rng.integers(len(centers), size=(3, 32))
    ids = np.vstack((np.tile(pick[0], (4, 1)), pick, rng.integers(len(centers), size=(5, 32))))
    return centers[ids.ravel()] + rng.normal(0, 0.001, size=(ids.size, 24))


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("profiles", "write", "read"):
        if "--statements" in sys.argv and not Path(__file__).with_name("hidden.py").exists():
            raise SystemExit(
                "Use --embeddings in the portable kit. Text encoding needs the full project."
            )
        cli.main()
        return
    q = argparse.ArgumentParser(
        description=__doc__, epilog="Use a command with --help for options."
    )
    commands = q.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("profiles", "Read the ten application requirements and preferences"),
        ("write", "Generate a progressive record using one selected design"),
        ("read", "Reconstruct from the first packet or complete record"),
    ]:
        commands.add_parser(name, help=help_text)
    ex = commands.add_parser(
        "sample", help="Make an artificial embedding array from public centers"
    )
    ex.add_argument("out", type=Path)
    inspect = commands.add_parser("inspect", help="Predict choices without fitting or decoding")
    inspect.add_argument("embeddings", type=Path)
    inspect.add_argument("--family", choices=writer.FAMILIES, default="ode")
    inspect.add_argument("--cap", type=int, required=True)
    inspect.add_argument("--json", action="store_true")
    args = q.parse_args()
    if args.action == "sample":
        h = example()
        with args.out.open("xb") as f:
            np.save(f, h, allow_pickle=False)
        print(f"Wrote {len(h)} artificial states to {args.out}. No statements or test grades.")
        return
    h = np.load(args.embeddings, allow_pickle=False)
    readout = np.load(assets.head(), allow_pickle=False)
    rows = inventory(h, args.cap, readout, args.family, selection.policy(args.family))
    msg = (
        "Gains are predictions against one fixed design in the same family. "
        "Only controlled story embeddings have been studied."
    )
    if args.json:
        print(json.dumps(dict(note=msg, choices=rows), indent=2, allow_nan=False))
        return
    print(msg)
    print(f"{'Use':26} {'Chosen':13} {'Fixed':13} {'First':>6} {'Bytes':>6} {'Est. pts':>9}")
    for r in rows:
        print(
            f"{r['use']:26} {r['joint']:13} {r['fixed']:13} {r['prefix_bytes']:6} "
            f"{r['full_bytes']:6} {r['predicted_gain_points']:9.3f}"
        )


if __name__ == "__main__":
    main()

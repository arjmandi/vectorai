"""Small local CLI for the Vectorai pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from .archive import DEFAULT, MODELS, decode, encode, read


def main():
    parser = argparse.ArgumentParser(prog="python -m vectorai")
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser(
        "encode", help="signed little-endian 16-bit integers to a VAI1 archive"
    )
    pack.add_argument("source", type=Path)
    pack.add_argument("target", type=Path)
    pack.add_argument("--model", choices=MODELS, default="tide")
    pack.add_argument(
        "--levels", type=int, nargs="+", default=DEFAULT, help="decreasing tolerances ending in 0"
    )
    unpack = actions.add_parser("decode", help="read the shortest sufficient prefix")
    unpack.add_argument("source", type=Path)
    unpack.add_argument("target", type=Path)
    unpack.add_argument("--tolerance", type=int, default=0)
    solve = actions.add_parser("solve", help="enclose the candidate solution of the pictured IVP")
    solve.add_argument("x", help="decimal or rational coordinate in [-4,4]")
    solve.add_argument("--digits", type=int, default=30)
    solve.add_argument(
        "--ivp", type=Path, help="read a VAF1 affine model instead of the default pictured IVP"
    )
    geometry = actions.add_parser("measure", help="measure the supplied direction-field plot")
    geometry.add_argument("source", type=Path, nargs="?", default=Path("data/field.png"))
    geometry.add_argument(
        "--save", type=Path, help="write an accepted affine hypothesis to a VAF1 file"
    )
    plot = actions.add_parser("render", help="draw a scalable field from a VAF1 model")
    plot.add_argument("source", type=Path)
    plot.add_argument("target", type=Path)
    plot.add_argument("--width", type=int, default=1360)
    plot.add_argument("--columns", type=int, default=25)
    plot.add_argument(
        "--error", type=float, default=0.1, help="target curve chord error in output pixels"
    )
    args = parser.parse_args()
    try:
        if args.action == "encode":
            x = np.frombuffer(args.source.read_bytes(), dtype="<i2")
            blob = encode(x, model=args.model, levels=args.levels)
            if decode(blob).samples.tobytes() != x.tobytes():
                raise ValueError("round trip failed")
            with args.target.open("xb") as f:
                f.write(blob)
            info = dict(
                samples=len(x),
                bytes=len(blob),
                prefixes={str(e): decode(blob, e).consumed for e in args.levels},
            )
        elif args.action == "decode":
            with args.source.open("rb") as f:
                y = read(f, args.tolerance)
            with args.target.open("xb") as f:
                f.write(y.samples.tobytes())
            info = dict(
                samples=len(y.samples),
                bytes_read=y.consumed,
                model=y.model,
                bound=y.bound,
                layers=y.layers,
            )
        elif args.action == "render":
            from .affine import Affine
            from .render import render

            m = Affine.load(args.source.read_bytes())
            svg = render(m, args.width, args.columns, args.error)
            with args.target.open("x", encoding="utf-8") as f:
                f.write(svg)
            info = dict(model=vars(m), bytes=len(svg.encode()), target_error_px=args.error)
        elif args.action == "measure":
            from .field import hypothesis, measure

            info = measure(args.source)
            if args.save:
                model_bytes = hypothesis(info)
                with args.save.open("xb") as f:
                    f.write(model_bytes)
        else:
            from .affine import PICTURED, Affine, decimal_bounds

            if args.digits < 0:
                raise ValueError("digits must be nonnegative")
            model = Affine.load(args.ivp.read_bytes()) if args.ivp else PICTURED
            lo, hi = decimal_bounds(args.x, args.digits, model)
            info = dict(model=vars(model), x=args.x, lower=lo, upper=hi)
    except (ValueError, ZeroDivisionError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

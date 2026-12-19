"""Portable progressive extracts. The source is reversible. The predictions are lossy."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np

from .clock_field import convex_events, moment_events, rate, reference, tiers, uniform
from .data import OUT
from .joint import Joint
from .overview import BUDGETS
from .segmentation import sentences

MAGIC = b"VZ1\x00"


def compile_text(text, title, model=None, writer="joint"):
    """Compile the selected path. Keeps coordinates relative to the unchanged input."""
    if writer == "outline":
        from .paragraphs import blocks

        units = list(blocks(text))
        if len(units) < 12 and len(sentences(text)) >= 12:
            units = sentences(text)
    else:
        units = sentences(text)
    if not units:
        raise ValueError("No eligible source sentences of 5 to 65 words.")
    records = [t for t, _ in units]
    if writer == "potential":
        from .planner import Planner

        net = model if model is not None else Planner()
    elif writer == "outline":
        from .story import Story

        net = model if model is not None else Story()
    elif writer == "joint":
        net = model if model is not None else Joint()
        policy = json.loads((OUT / "joint.json").read_text())["joint"]
    else:
        raise ValueError("Unknown writer")

    def route(index):
        s = [records[i] for i in index]
        if writer in {"potential", "outline"}:
            choice = net.plan(s, title)
        else:
            f = net.prepare(s, title)
            choice = net.plan(f, **policy)
        return [[index[k] for k in v] for v in choice]

    ids = list(range(len(records)))
    passes = 0
    # Avoid a quadratic similarity matrix over a full book. The published paper
    # evaluation uses a single pass and is a separate workload.
    while len(ids) > 512:
        nxt = []
        for i in range(0, len(ids), 320):
            chunk = ids[i : i + 320]
            nxt.extend(route(chunk)[-1] if len(chunk) > 64 else chunk)
        if len(nxt) >= len(ids):
            raise RuntimeError("No reduction of candidates")
        ids = nxt
        passes += 1
    extra = {}
    if writer == "outline":
        sequence, folded = net.plan([records[i] for i in ids], title, both=True)
        choices = [[ids[j] for j in v] for v in sequence]
        extra["active"] = [[ids[j] for j in v] for v in folded]
    else:
        choices = route(ids)
    levels = tiers(choices, len(units))
    source = text.encode("utf-8")
    return dict(
        title=title,
        writer=writer,
        text=text,
        digest=hashlib.sha256(source).hexdigest(),
        starts=[a for _, a in units],
        ends=[a + len(t) for t, a in units],
        levels=levels.tolist(),
        rounds=passes + 1,
        **extra,
    )


def pack(record):
    return MAGIC + zlib.compress(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(), level=9
    )


def unpack(blob):
    if not blob.startswith(MAGIC):
        raise ValueError("Unexpected progressive file format")
    obj = json.loads(zlib.decompress(blob[len(MAGIC) :]))
    text = obj["text"]
    if hashlib.sha256(text.encode()).hexdigest() != obj["digest"]:
        raise ValueError("Source integrity failed")
    end = 0
    for a, b, j in zip(obj["starts"], obj["ends"], obj["levels"], strict=True):
        if not end <= a < b <= len(text) or j not in {0, 1, 2, 3}:
            raise ValueError("Invalid source intervals")
        end = b
    if "active" in obj:
        from .story import validate

        validate(obj)
    return obj


def read(record, level=0, mode="certified", mesh=9, at=None):
    if level not in (0, 1, 2, 3):
        raise ValueError(level)
    if mesh < 2:
        raise ValueError("Use at least two field samples")
    if at is not None and (not np.isfinite(at) or at < 0):
        raise ValueError("Invalid time")
    if level == 3 and at is None:
        return dict(
            text=record["text"],
            digest=record["digest"],
            words=len(record["text"].split()),
            mode="reversible",
            spans=[[0, len(record["text"])]],
        )
    if mode in {"history", "fold"}:
        if at is not None:
            raise ValueError("Folding requires a preset level.")
        from .story import show

        return show(record, level, mode)
    body = record["text"]
    pieces = [body[a:b] for a, b in zip(record["starts"], record["ends"], strict=True)]
    shape = np.array([min(1.0, len(t.split()) / 65) for t in pieces])
    levels = np.asarray(record["levels"])
    ticks = rate(levels) * (8.0**level if at is None else at)
    uncertain = 0
    if mode == "direct":
        if at is not None:
            raise ValueError("The tier lookup supports only preset levels.")
        hit = levels <= level
    elif mode == "certified":
        status, work = moment_events(shape, ticks, np.load(OUT / "moments.npy"))
        mask = status == 0
        if mask.any():
            status[mask] = convex_events(shape[mask], ticks[mask])[0]
        if (status == 0).any():
            raise ArithmeticError(
                "Unresolved boundary. Use the reference integral or choose a nearby time."
            )
        hit = status == 1
    elif mode == "reference":
        hit = ticks >= reference(shape)
    elif mode in ["samples", "learned"]:
        params = None
        if mode == "learned":
            with np.load(OUT / "speed.npz") as weights:
                params = dict(weights)
        hit = ticks >= uniform(shape, mesh - 1, params)
        # Expose any ambiguous bins under the global analytical range.
        uncertain = int(np.sum((ticks >= np.log(2) / 2) & (ticks < np.log(2))))
    else:
        raise ValueError(mode)
    ids = np.flatnonzero(hit)
    text = " ".join(pieces[i] for i in ids)
    if at is None and len(text.split()) > BUDGETS[level]:
        raise ValueError("Word cap violation")
    return dict(
        text=text,
        words=len(text.split()),
        digest=record["digest"],
        mode=mode,
        tier=level if at is None else None,
        ambiguous_by_range=uncertain,
        spans=[[record["starts"][i], record["ends"][i]] for i in ids],
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    save = sub.add_parser("write")
    save.add_argument("text", type=Path)
    save.add_argument("output", type=Path)
    save.add_argument("--title", default="")
    save.add_argument("--writer", choices=["joint", "potential", "outline"], default="joint")
    show = sub.add_parser("read")
    show.add_argument("path", type=Path)
    show.add_argument("--level", choices=[0, 1, 2, 3], default=0, type=int)
    show.add_argument("--at", type=float)
    show.add_argument("--mesh", default=9, type=int)
    show.add_argument(
        "--mode",
        choices=["direct", "certified", "reference", "samples", "learned", "fold", "history"],
        default="certified",
    )
    show.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.command == "write":
        data = compile_text(args.text.read_bytes().decode("utf-8"), args.title, writer=args.writer)
        with args.output.open("xb") as f:
            f.write(pack(data))
    else:
        ans = read(unpack(args.path.read_bytes()), args.level, args.mode, args.mesh, args.at)
        if args.json:
            print(json.dumps(ans, indent=2, ensure_ascii=False))
        else:
            import sys

            sys.stdout.buffer.write(ans["text"].encode("utf-8"))


if __name__ == "__main__":
    main()

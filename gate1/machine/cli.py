"""Inspect a use, generate one record from aligned states, and read it independently."""

import argparse
import json
from pathlib import Path

import numpy as np
from common import OUTPUT, verify
from interpreter import answer

from . import assets, attributes, packet, profiles, selection, tree, words, writer
from .reader import restore_packet


def describe(wire):
    if wire[:4] == packet.MAGIC:
        d, use, n, _ = packet.read(wire)
        detail = dict(
            memory=d.memory,
            global_attention=d.global_graph,
            heads=d.heads,
            multiscale=d.hierarchy,
            code=d.code,
        )
    elif wire[:4] == tree.MAGIC:
        _, _, flags, _, use, n, *_ = packet.BASE.unpack_from(wire)
        detail = dict(code=f"tree-{flags:02d}")
    else:
        raise ValueError("Invalid record")
    spec = packet.BASE.unpack_from(wire)
    return dict(
        **detail,
        application=profiles.NAMES[use],
        positions=n,
        bytes=len(wire),
        first_bytes=packet.BASE.size + spec[7],
        full_bytes=packet.HEADER.size + spec[6],
    )


def states(lines):
    from hidden import PROJECTION, contextual

    if not lines or any(len(s.split()) < 2 or not s.endswith(".") for s in lines):
        raise ValueError("Expected complete controlled statements ending in periods")
    info = json.loads((OUTPUT / "shared.json").read_text())
    with np.load(verify(PROJECTION, info[PROJECTION.name]["sha256"])) as frame:
        return (contextual(lines) - frame["center"]) @ frame["basis"]


def exclusive(path, data):
    if path:
        with path.open("xb") as f:
            f.write(data)


def encode(opts):
    if opts.statements:
        lines = opts.statements.read_text().splitlines()
        h = states(lines)
    else:
        h = np.load(opts.embeddings, allow_pickle=False)
    readout = np.load(assets.head())
    model = selection.policy(opts.family)
    candidate, wire = writer.dispatch(h, opts.cap, opts.use, opts.family, model, readout, opts.rule)
    info = describe(wire)
    assert info["code"] == candidate.code
    if opts.out == opts.first:
        raise ValueError("Use separate destinations")
    if opts.first and opts.first.exists():
        raise FileExistsError(opts.first)
    exclusive(opts.out, wire)
    exclusive(opts.first, wire[: info["first_bytes"]])
    return dict(**info, design=candidate.key, limit=opts.cap)


def decode(wire, stage="final", question=None, stop=None):
    info = describe(wire)
    bank = assets.parameters(info["code"], "reader")
    early, final = restore_packet(wire, bank)
    if stage not in ("early", "final"):
        raise ValueError("Invalid read stage")
    z = early if stage == "early" else final
    facts = attributes.typed(attributes.infer(z, np.load(assets.head()))[0])
    with np.load(assets.word_head()) as data:
        vocabulary = dict(data)
    wording = words.decode(words.predict(z, vocabulary), vocabulary)
    result = dict(
        **info,
        stage=stage,
        warning="Lossy predictions in a controlled story vocabulary. Verify all content against the source before quoting.",
    )
    if question:
        q = answer(facts, question, len(facts) if stop is None else stop)
        result["response"] = dict(
            answer=q.answer or None,
            predicted_support_indices=list(q.evidence),
            predicted_facts=[facts[i]._asdict() for i in q.evidence],
        )
    return result, z, wording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    spec = commands.add_parser("profiles")
    spec.add_argument("use", choices=profiles.NAMES, nargs="?")
    build = commands.add_parser("write")
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--embeddings", type=Path, help="A NumPy array in the public 24-channel basis"
    )
    source.add_argument(
        "--statements", type=Path, help="One compatible controlled statement per line"
    )
    build.add_argument("--use", choices=profiles.NAMES, required=True)
    build.add_argument("--family", choices=writer.FAMILIES, default="ode")
    build.add_argument("--rule", choices=writer.RULES, default="joint")
    build.add_argument("--cap", type=int, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--first", type=Path, help="Also emit a stand-alone first packet")
    read = commands.add_parser("read")
    read.add_argument("record", type=Path)
    read.add_argument("--stage", choices=("early", "final"), default="final")
    read.add_argument("--sentence-count", type=int)
    read.add_argument("--question", help="A controlled-language question")
    read.add_argument("--predictions", type=Path)
    read.add_argument("--states", type=Path)
    opts = parser.parse_args()
    if opts.command == "profiles":
        result = [
            p for p in json.loads(profiles.FILE.read_text()) if not opts.use or opts.use == p["key"]
        ]
    elif opts.command == "write":
        result = encode(opts)
    else:
        result, z, lines = decode(
            opts.record.read_bytes(), opts.stage, opts.question, opts.sentence_count
        )
        if opts.states:
            with opts.states.open("xb") as f:
                np.save(f, z, allow_pickle=False)
        if opts.predictions:
            exclusive(opts.predictions, ("\n".join(lines) + "\n").encode())
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

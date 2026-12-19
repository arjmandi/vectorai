"""Decode one public-example packet and a fresh question without a passage or answer file."""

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


def prepare(fetch):
    source = json.loads((HERE / "model.json").read_text())
    root = HERE / "public"
    for name, obj in source.items():
        dest = root / name
        if not dest.is_file() and fetch:
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", "--output", str(part), obj["url"]],
                check=True,
            )
            if digest(part) != obj["sha256"]:
                raise ValueError(f"Incorrect downloaded asset {name}")
            part.replace(dest)
        if not dest.is_file():
            raise FileNotFoundError(f"Run python read_pier.py --prepare for {name}")
        if digest(dest) != obj["sha256"]:
            raise ValueError(f"Incorrect public asset {name}")
    return root


def setup(folder):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    from qa_head import Reader, norm
    from qa_rate import combine
    from tokenizers import Tokenizer
    from transformers import AutoModelForQuestionAnswering

    torch.set_num_threads(3)
    model = AutoModelForQuestionAnswering.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()

    def load(filename):
        with np.load(folder / filename, allow_pickle=False) as dat:
            return dict(dat)

    f = load("inverse.npz")
    p = {**f, **load("regions.npz")}
    head = Reader(model, f, tok)
    p.update(vectors=norm(head.vec - p["center"])[p["groups"]], inputs=head.vec[p["groups"]])
    return head, combine(p), load("calibration.npz")


def answer(wire, question, shared, detail):
    import numpy as np
    from qa_head import inverse
    from qa_law import Calibrated
    from qa_metrics import interval, word_flags

    head, p, laws = shared
    if len(wire) != 2048 or not question.strip():
        raise ValueError("This example accepts one 2,048-byte packet and one nonempty question")
    field = Calibrated(wire, p, head.model, laws)
    z = field.solve()
    ids = head.labels(inverse(z, p))
    a, b = map(int, head.coordinates(head.vec[ids], [question])[0])

    def text(start, end):
        return head.tok.decode(ids[start:end].tolist(), skip_special_tokens=False)

    info = dict(
        packet_bytes=len(wire),
        method=field.method,
        shape=list(z.shape),
        question=question,
        predicted_answer=text(a, b),
        predicted_range=[a, b],
    )
    if detail:
        boundaries = np.flatnonzero(word_flags(head.tok)[ids])
        span = interval(boundaries, len(ids), a, detail)
        if span is not None:
            info.update(view=text(*span), view_range=list(span))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Fetch and verify only frozen public weights and tokenizer",
    )
    parser.add_argument("--words", type=int, choices=(48, 112, 224))
    parser.add_argument("packet", type=Path, nargs="?")
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    if args.prepare:
        prepare(True)
        print("Verified the public model and tokenizer.")
        return
    if args.packet is None or args.question is None:
        parser.error("Provide one packet and one question, or use --prepare")
    shared = setup(prepare(False))
    print(
        json.dumps(
            answer(args.packet.read_bytes(), args.question, shared, args.words),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

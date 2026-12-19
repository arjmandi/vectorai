"""Only packet and fresh question text cross the worker boundary. No corpus paths."""

import io
import json
import os
import resource
import struct
import sys
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import qa_direct
import qa_rate
from qa_head import Reader, inverse, norm
from qa_law import Calibrated

SIZE = struct.Struct("<I")


def arrays(path):
    with np.load(path, allow_pickle=False) as dat:
        return dict(dat)


def setup(root):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForQuestionAnswering

    torch.set_num_threads(3)
    model = AutoModelForQuestionAnswering.from_pretrained(
        root, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    bank = arrays(root / "inverse.npz")
    reader = Reader(model, bank, tok)
    p = {**bank, **arrays(root / "regions.npz")}
    v = reader.vec
    p.update(vectors=norm(v - p["center"])[p["groups"]], inputs=v[p["groups"]])
    p = qa_rate.combine(p)
    return reader, p, arrays(root / "calibration.npz"), arrays(root / "direct.npz")


def predict(wire, questions, shared):
    reader, p, laws, static = shared
    t = clock()
    if wire[:4] == qa_rate.MAGIC:
        f = Calibrated(wire, p, reader.model, laws)
        y = f.solve()
        calls = f.rhs_calls
    elif wire[:4] == qa_direct.MAGIC:
        y = qa_direct.solve(wire, static)
        calls = 0
    else:
        raise ValueError("Unknown format")
    assert np.isfinite(y).all()
    mid = clock()
    labels = reader.labels(inverse(y, p))
    head = clock()
    coordinates = reader.coordinates(reader.vec[labels], questions)
    end = clock()
    return dict(
        y=y,
        ids=labels,
        positions=coordinates,
        calls=calls,
        solve_s=mid - t,
        lex_s=head - mid,
        qa_s=end - head,
        read_s=end - t,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    root = Path.cwd()
    local = setup(root)
    np.savez(io.BytesIO(), dummy=1)

    def audit(event, args):
        if event == "open" and isinstance(args[0], (bytes, str, os.PathLike)):
            if Path(os.fsdecode(args[0])).resolve().parent != root:
                raise RuntimeError("Attempted undeclared file access")
        if event in ("os.system", "subprocess.Popen", "socket.connect"):
            raise RuntimeError("No subprocesses or network in decoder")

    sys.addaudithook(audit)
    stream = sys.stdin.buffer
    while True:
        head = stream.read(4)
        if not head:
            break
        data = stream.read(SIZE.unpack(head)[0])
        n = SIZE.unpack_from(data)[0]
        wire = data[4 : n + 4]
        questions = json.loads(data[4 + n :])
        if not isinstance(questions, list) or not all(isinstance(q, str) for q in questions):
            raise ValueError("Expected plain questions")
        result = predict(wire, questions, local)
        b = io.BytesIO()
        np.savez(b, **result)
        raw = b.getvalue()
        sys.stdout.buffer.write(SIZE.pack(len(raw)))
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        del data, wire, questions, result, raw, b

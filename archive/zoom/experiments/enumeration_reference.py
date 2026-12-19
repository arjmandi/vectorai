"""Verify the public DeBERTa checkpoint and discard optimizer slots in a local inference copy."""

import sys

import torch
from safetensors.torch import load_file, save_file

from src.edge_data import digest
from src.enumeration import DIR, intervals, records, strings

from .common import write
from .enumeration_fetch import PINS, verify

FOLDER = DIR / "spanqualifier"
FILE = FOLDER / "inference.safetensors"


def tokenizer():
    from transformers import DebertaV2TokenizerFast

    for leaf in ("config.json", "spm.model", "tokenizer_config.json"):
        verify(f"spanqualifier/{leaf}")
    return DebertaV2TokenizerFast.from_pretrained(str(FOLDER), local_files_only=True)


def gap(tok):
    verify("MultiSpanQA_data.zip")
    n = 0
    count = 0
    for r in records("train", False):
        for text in strings(r.x, intervals(r.tags)):
            n = max(n, len(tok.tokenize(text)))
            count += 1
    return n + 5, count


def convert():
    name = "spanqualifier/pytorch_model.bin"
    p = verify(name)
    torch.set_num_threads(1)
    # This legacy file predates the zip format and cannot be memory mapped.
    payload = torch.load(p, map_location="cpu", weights_only=True)
    state = payload.pop("model_state_dict")
    params = payload["optimizer_state_dict"]
    slots = len(params["state"])
    groups = [len(q["params"]) for q in params["param_groups"]]
    print("counts", len(state), slots, groups, flush=True)
    named = list(state)
    for k in named:
        if "mapping.weight" in k or "pos_embedding" in k or ".conv.weight" in k:
            a = state[k]
            print(
                k,
                list(a.shape),
                round(float(a.std()), 8),
                round(float(a.abs().max()), 8),
                flush=True,
            )
    del payload, params
    if not all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in state.values()):
        raise ArithmeticError("Unexpected precision or non-finite checkpoint")
    temp = FILE.with_suffix(".stage")
    save_file(dict(state), temp, metadata={"source": PINS[name][1]})
    copy = load_file(temp)
    if set(copy) != set(state) or not all(torch.equal(copy[k], v) for k, v in state.items()):
        raise ArithmeticError("Inference copy mismatch")
    temp.replace(FILE)
    summary = dict(
        tensors=len(state),
        elements=sum(x.numel() for x in state.values()),
        groups=len(groups),
        slots=slots,
        parameters=sum(groups),
        source=PINS[name][1],
        output=digest(FILE),
        bytes=FILE.stat().st_size,
    )
    print(summary, flush=True)
    write("enumeration_public_copy", [summary])


def measure():
    tok = tokenizer()
    length, n = gap(tok)
    print("gap", length, n, flush=True)
    write("enumeration_public_window", [dict(length=length, n=n)])


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"convert": convert, "measure": measure}[job]()

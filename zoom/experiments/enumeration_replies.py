"""Emit blind validation replies under each of the frozen price and training rules."""

import sys
from time import perf_counter

import torch

from src.data import RESULTS
from src.edge_data import digest
from src.enumeration import encode, records, strings
from src.enumeration_addresses import Surface, load, save
from src.enumeration_model import MODELS
from src.enumeration_price import DELTA, METHODS, MINIMUM, NULLS
from src.membership import endpoints, solve, vocabulary

from .common import write
from .enumeration_fetch import verify
from .enumeration_fit import hash_order, observe, predictions, restore
from .enumeration_select import CHOICES, frozen, read_scores

REPLIES = RESULTS / "enumeration_replies.npz"


def selected(arm):
    policies = frozen()[0]
    epochs = {z.epoch for z in policies.values() if z.arm == arm}
    if not epochs:
        raise ValueError("No frozen selection")
    return sorted(epochs)


def blind():
    verify("MultiSpanQA_expand_data.zip")
    data = list(records("valid", labeled=False))
    if len(data) != 1959 or any(r.tags for r in data):
        raise ValueError("No validation references here")
    return data


def apply(arm):
    torch.set_num_threads(1)
    epochs = selected(arm)
    data = blind()
    encoded = [encode(r.x, verify=True) for r in data]
    rows = []
    print(arm, epochs, len(data), digest(CHOICES), hash_order(data), flush=True)
    for epoch in epochs:
        path = predictions("valid", arm, epoch)
        if path.exists():
            read_scores("valid", arm, epoch, data)
            print("replaying an existing frozen file", path.name, flush=True)
            continue
        model = restore(arm, epoch)
        row = dict(arm=arm, epoch=epoch, **observe(model, encoded, data, "valid", epoch))
        del model
        read_scores("valid", arm, epoch, data)
        print(row, flush=True)
        rows.append(row)
        write(f"enumeration_{arm}_valid_{epoch}", [row])


def grid():
    return {f"{arm}_{method}" for arm in MODELS for method in (*METHODS, "path")}


def profile(x, raw, opt):
    s = endpoints(raw, opt.temperature, opt.fee)
    panel = solve(s, vocabulary(x.words), MINIMUM, min(NULLS))
    plan = panel.plan("any", opt.null)
    returned = plan.choose(opt.price)
    p, zero = panel.probabilities("any", opt.null)
    width = len(x.words)
    t = panel.table
    row = dict(
        words=width,
        legal=width * (width + 1) // 2,
        **panel.work,
        stored=len(p),
        empty=zero,
        selected=len(returned),
        repeated=int((t[returned, 5] > 1).sum()),
        by_alias=int((t[returned, 6] > 1).sum()),
        count_error=max(abs(p - panel.probabilities("count", opt.null)[0]), default=0.0),
        single_error=max(abs(p - panel.probabilities("span", opt.null)[0]), default=0.0),
    )
    return row


def compile_replies():
    policies = frozen()[0]
    data = blind()
    profiles = []
    papers = [Surface.from_request(r.x) for r in data]
    out = {}
    start = perf_counter()
    for arm, epoch in sorted({(z.arm, z.epoch) for z in policies.values()}):
        scores = read_scores("valid", arm, epoch, data)
        same = {k: z.param for k, z in policies.items() if z.arm == arm and z.epoch == epoch}
        if "ends_any" in same:
            profiles = [
                profile(r.x, raw, same["ends_any"]) for r, raw in zip(data, scores, strict=True)
            ]
        for label, param in same.items():
            levels = tuple(DELTA) if label in grid() else ("center",)
            keys = {k: label + ("" if k == "center" else "_" + k) for k in levels}
            for k in keys.values():
                out[k] = []
            for r, x, raw in zip(data, papers, scores, strict=True):
                choices = param.decide(r.x, raw, levels)
                if len(levels) > 1 and param.method != "path":
                    if not set(choices["strict"]) <= set(choices["center"]) <= set(choices["wide"]):
                        raise ArithmeticError("A location was removed")
                for k, word_spans in choices.items():
                    char = x.convert(word_spans)
                    if x.decode(char) != strings(r.x, word_spans) or len(x.names(char)) != len(
                        char
                    ):
                        raise ArithmeticError("Irreversible address or duplicate")
                    out[keys[k]].append(char)
        print(arm, epoch, len(same), len(out), round(perf_counter() - start, 2), flush=True)
    if len(profiles) != len(data):
        raise ValueError("Missing price diagnostics")
    save(REPLIES, out, hash_order(data))
    if load(REPLIES, hash_order(data), len(data)) != out:
        raise ArithmeticError("Corrupt answer file")
    write("enumeration_work", profiles)
    print("answers", len(out), len(data), REPLIES.stat().st_size, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["replies"]:
        compile_replies()
    else:
        apply(sys.argv[1])

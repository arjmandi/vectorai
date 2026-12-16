"""Verify the source map and compare the two MiniLM implementations before any new fit."""

import argparse

import numpy as np

from src.edge_data import digest
from src.enumeration import DIR, encode
from src.pupil_data import HOME, package, queries, training, words
from src.tally_data import encode as larger
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source

PATH = HOME / "base.npz"
OLD = DIR / "ends-4.safetensors"


def inputs():
    rows = []
    for group, data in (("train", training(False)), ("reserve", queries("reserve"))):
        items = words(data)
        matches = 0
        for r, v in zip(data, items, strict=True):
            z = larger(r.x)
            if len(z.owner) != len(v.owner) or len(z.owner) != len(r.x.words) or r.tags:
                raise ArithmeticError("Broken word alignment")
            matches += int(np.array_equal(z.owner, v.owner))
        rows.append(
            dict(
                group=group,
                requests=len(items),
                windows=sum(len(x.pieces) for x in items),
                longest=max(len(x.owner) for x in items),
                words=sum(len(x.owner) for x in items),
                pieces=sum(sum(map(len, x.pieces)) for x in items),
                same_owner=matches,
                inventory=identity(data),
            )
        )
        print("inputs", rows[-1], flush=True)
    write("pupil_inputs", rows)


def cases():
    from src.enumeration import records

    items = []
    for r in records("train", labeled=False):
        if not r.x.held and len(r.x.words) <= 120:
            x = encode(r.x, verify=True)
            if x.work()[0] <= 128:
                items.append(x)
            if len(items) == 12:
                return items
    raise ArithmeticError("Missing pilot cases")


def reference(items):
    import torch

    from src.enumeration_model import Network, emit

    from .enumeration_fit import restore

    torch.set_num_threads(1)
    first, second = Network("ends").initial().eval(), restore("ends", 4)
    output = package(items)

    def score(net):
        scores, _ = emit(net, items)
        return np.concatenate(scores)

    np.savez(
        PATH,
        ids=output[0],
        valid=output[6],
        base=score(first),
        old=score(second),
        sha256=digest(OLD),
    )


def device(items, name):
    import mlx.core as mx

    mx.set_default_device(mx.cpu if name == "cpu" else mx.gpu)
    from src.pupil_model import base, forward, legacy

    if name != "cpu":
        mx.set_cache_limit(192 * 1024**2)
    w, frozen = base()
    prev = legacy(mx.load(str(OLD)))
    rows = package(items)
    x = tuple(map(mx.array, rows))
    stats = []
    with np.load(PATH) as ref:
        if (
            str(ref["sha256"]) != digest(OLD)
            or not np.array_equal(ref["ids"], rows[0])
            or not np.array_equal(ref["valid"], rows[6])
        ):
            raise ValueError("Check reference cases")
        for model, parameters, only in (("base", w, False), ("old", prev, True)):
            target = ref[model]
            for label, dtype, limit in (("fp32", mx.float32, 0.005), ("fp16", mx.float16, 0.7)):
                if name == "cpu" and label == "fp16":
                    continue
                out = forward(parameters, frozen, x, dtype=dtype, endpoints_only=only)
                mx.eval(out)
                reply = np.asarray(out[-1][0])[rows[6]]
                diff = abs(reply - target)
                if not diff.max() <= limit:
                    raise ArithmeticError("Check score parity " + str(diff.max()))
                count = 0
                offset = 0
                for item in items:
                    pos = slice(offset, offset + len(item.owner))
                    count += int(np.sum(reply[pos].argmax(0) == target[pos].argmax(0)))
                    offset = pos.stop
                checks = 0
                if not only:
                    for idx, exit_layer in enumerate((6, 9)):
                        short = forward(parameters, frozen, x, dtype=dtype, stop=exit_layer)
                        for a, b in zip(short[-1], out[idx], strict=True):
                            if not np.array_equal(np.asarray(a), np.asarray(b)):
                                raise ArithmeticError("Exit sees a later layer")
                            checks += 1
                row = dict(
                    device=name,
                    model=model,
                    precision=label,
                    questions=len(items),
                    values=target.size,
                    absmax=diff.max(),
                    mean=diff.mean(),
                    matches=count,
                    maxima=len(items) * 2,
                    checks=checks,
                    reference=digest(PATH),
                )
                stats.append(row)
                print("parity", row, flush=True)
    write(f"pupil_{name}_base", stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", choices=("inputs", "reference", "cpu", "gpu"))
    name = parser.parse_args().work
    verify("PUPIL-PLAN.sha256")
    verify("PUPIL-LAW.sha256")
    check_source("MultiSpanQA_expand_data.zip")
    HOME.mkdir(exist_ok=True, parents=True)
    if name == "inputs":
        inputs()
    elif name == "reference":
        reference(cases())
    else:
        device(cases(), name)


if __name__ == "__main__":
    main()

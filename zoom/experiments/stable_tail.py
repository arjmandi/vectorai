"""Locate the earliest numerical discrepancy and isolate the short prefill operators."""

from time import perf_counter

import mlx.core as mx

from src.stable_read import Request, compare, counts, first_change, serve
from src.stable_switch import AXES, SIZES, SUBSETS, dispatch, scan
from src.stable_tail import Threshold

from .stable_case import designs, device, problem
from .stable_charge import save, verify


def positions(x, y, until):
    if not 0 <= until <= x[0][0].shape[2]:
        raise ValueError("Check prefix size")
    return [
        (counts(k[:, :, :until], u[:, :, :until]), counts(v[:, :, :until], w[:, :, :until]))
        for (k, v), (u, w) in zip(x, y, strict=True)
    ]


def compare_branches(name, reference, baseline, other, width, activated):
    diff = compare(baseline, other)
    scores = first_change(baseline, other)
    summary = dict(
        test=name,
        reference=reference,
        size=width,
        generated=len(other.ids),
        **diff,
        **scores,
        **{f"calls_{k}": activated.get(k, 0) for k in AXES},
    )
    counts_by_layer = []
    n = other.kv[0][0].shape[2]
    all_positions = positions(baseline.kv, other.kv, n)
    prefix = positions(baseline.kv, other.kv, n - 6)
    if (
        sum(t[0] for t in all_positions) != diff["key"]
        or sum(t[1] for t in all_positions) != diff["value"]
    ):
        raise ArithmeticError("Disagreement inventory mismatch")
    for i, ((k, v), (kp, vp)) in enumerate(zip(all_positions, prefix, strict=True)):
        counts_by_layer.append(
            dict(
                test=name,
                reference=reference,
                layer=i,
                key=k,
                value=v,
                key_before_six=kp,
                value_before_six=vp,
            )
        )
    return summary, counts_by_layer


def build_reference(net, tok, archive, seqs, plans):
    third = seqs[2]
    fresh, cached = plans["cold"][2], plans["boundaries_auto"][0]
    _, first = serve(net, tok, None, third, fresh, detail=True)
    _, second = serve(net, tok, None, third, cached, detail=True)
    diff = compare(first, second)
    if (diff["key"], diff["value"], diff["logits"], first_change(first, second)["common"]) != (
        194531,
        206304,
        143974,
        7,
    ):
        raise ArithmeticError("The original observation did not reproduce")
    for tag, x in (("cold", first), ("progress", second)):
        expected = archive[tag].answers[2]
        if x.text != expected["text"] or len(x.ids) != expected["generated"]:
            raise ArithmeticError("Archived answer did not reproduce")
    return {"fresh": first, "forced": second}


def trial(net, tok, archive, seqs):
    start = perf_counter()
    plans = {tag: p for tag, p, _, _, _ in designs(seqs)}
    full = seqs[2]
    n = len(full)
    base = n - 64
    ref = build_reference(net, tok, archive, seqs, plans)
    rows, levels = [], []

    def record(label, out, width, activated=None):
        for name, reference in ref.items():
            row, layer = compare_branches(label, name, reference, out, width, activated or {})
            rows.append(row)
            levels.extend(layer)
        print(
            label,
            rows[-2]["discrepancy"],
            rows[-1]["discrepancy"],
            rows[-2]["common"],
            round(perf_counter() - start, 3),
            flush=True,
        )

    record("original", ref["fresh"], 6)
    record("rearranged", ref["forced"], 250)

    request = Request(0, (428, 780, 1292, 1536, 1542), "auto")
    _, answer = serve(net, tok, None, full, request, detail=True)
    record("return_six", answer, 6)
    history = None
    for p, r in zip(seqs[:2], plans["cached"][:2], strict=True):
        history, _ = serve(net, tok, history, p, r, generate=False, capture=False)
    plan = Threshold().next(seqs[1], full)
    if plan.keep != 780 or plan.ends != (1292, 1536, 1542):
        raise ValueError("Wrong length calculation")
    _, answer = serve(net, tok, history, full, Request(plan.keep, plan.ends, "auto"), detail=True)
    record("reuse_six", answer, 6)
    del history

    cache, common = serve(
        net, tok, None, full[:base], Request(0, (512, 1024, base), "explicit"), generate=False
    )
    reusable = all(
        not any(k + v for k, v in positions(common.kv, r.kv, base)) for r in ref.values()
    )
    del common
    print("first", base, "positions agree", reusable, flush=True)

    def step(width):
        ends = (() if width == 64 else (n - width,)) + (n,)
        blocks = (
            Request(base, ends, "explicit")
            if reusable
            else Request(0, (512, 1024, base, *ends), "explicit")
        )
        _, z = serve(
            net, tok, cache if reusable else None, full, blocks, copy=reusable, detail=True
        )
        return z

    for size in SIZES:
        out = step(size)
        record("size_" + str(size), out, size)
        if size == 6:
            original = out
    for group in SUBSETS:
        with dispatch(net, group) as changed:
            out = step(6)
        if not group and compare(out, original)["discrepancy"]:
            raise ArithmeticError("An unmodified dispatch changed the answer")
        record("swap_" + ("_".join(group) or "none"), out, 6, changed)

    if len(rows) != 2 * (4 + len(SIZES) + len(SUBSETS)) or len(levels) != 36 * len(rows):
        raise ArithmeticError("Incomplete panel")
    for entry in rows:
        entry.update(shared=int(reusable))
    layers = list(scan(net, full))
    save("tail", rows)
    save("tail_layers", levels)
    save("tail_projection", layers)


def main():
    verify("STABLE-CASE", "STABLE-TAIL-PLAN", "STABLE-TAIL-CODE")
    net, tok = device()
    if mx.metal.device_info()["architecture"] != "applegpu_g13s":
        raise RuntimeError("Dispatch predictions require the original hardware")
    archive, seqs = problem(tok)
    trial(net, tok, archive, seqs)


if __name__ == "__main__":
    main()

"""Train-split interface check followed by a small, label-free timing pilot."""

import argparse

from src.folio_build import Recipe
from src.folio_fit import Fit
from src.folio_handles import references
from src.folio_run import compare_short, device, inventory, persist, read_receipts, run, table

ORDER = (
    "PLAN",
    "INPUT-CODE",
    "INPUTS",
    "LAW",
    "PILOT-PLAN",
    "FIT-CODE",
    "READ-CODE",
    "SERVICE-CODE",
    "GPU",
    "READ-GPU",
    "TRIAL-PLAN",
    "TRIAL-CODE",
)


def recipes(size, full):
    out = [Recipe(s, s, size) for s in ("trail", "stride", "keydiff", "peak")]
    for rule in ("response", "mass", "value", "slope", "pair"):
        out.append(Recipe(rule, "peak", size, Fit(rule)))
    if full:
        for n in (size // 2, size * 2):
            out.append(Recipe("peak" + str(n), "peak", n))
            for rule in ("response", "slope"):
                out.append(Recipe(rule + str(n), "peak", n, Fit(rule)))
    return out


def smoke(net, ref):
    item = run(net, ref, 96, recipes(64, False), 332100, short=True, chunk=256, tile=96, show=False)
    return item, compare_short(net, ref, item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("interface", "pilot"))
    args = parser.parse_args()
    read_receipts(ORDER)
    cohort = references("train")
    net, opening = device()
    print("startup", opening, flush=True)
    item, checks = smoke(net, cohort[0])
    if args.step == "interface":
        table("interface", checks)
        table(
            "interface_run",
            [dict(opening=opening, **inventory(item, persist("interface", 0, item)))],
        )
        table("interface_cost", list(item["writer"]["methods"].values()))
        print("checked", checks, flush=True)
        return
    read_receipts(["INTERFACE"])
    for ref in cohort[:4]:
        ob = run(net, ref, 384, recipes(192, True), 332200 + ref.article)
        record = inventory(ob, persist("pilot", ref.article, ob))
        table(f"pilot_{ref.article}", [dict(opening=opening, **record)])
        print("saved", ref.article, record["seconds"], record["sha256"], flush=True)


if __name__ == "__main__":
    main()

"""Choose the direct block size and sign lookup size using development questions only."""

import time

import numpy as np

from src.edge_data import digest
from src.last_live import Coarse, Fine, Full, best, query
from src.vertex_atlas import BANK, Atlas
from src.vertex_data import load, ptr, titles
from src.vertex_packet import restore
from src.vertex_study import folder, pack, read_csv, verify
from src.vertex_support import direct

from .common import write


def atlas():
    if digest(BANK) != read_csv("atlas")[0]["sha256"]:
        raise ValueError("Wrong dictionary")
    return Atlas.read(BANK.read_bytes())


def identity(b, split, label):
    if b not in titles(split) or split not in ("val", "test"):
        raise ValueError("Check book assignment")
    receipt = next(r for r in read_csv(split + "_seals") if int(r["book"]) == b)
    if digest(folder(b) / "sealed.json") != receipt["seal"]:
        raise ValueError("Changed book")
    key = label if split == "test" or label == "rate12" else label + "_gradient_1"
    r = next(r for r in read_csv(split + "_records") if int(r["book"]) == b and r["key"] == key)
    if (
        r["group"] != label
        or r["fit"] != "gradient"
        or float(r["ridge"]) != 1.5
        or int(r["probes"]) != 256
    ):
        raise ValueError("Wrong book recipe")
    path = pack(b, r["sha256"])
    return path, r["sha256"], bytes.fromhex(receipt["source"])


def read_record(b, split, label, shared):
    path, h, origin = identity(b, split, label)
    if digest(path) != h:
        raise ValueError("Record changed")
    return restore(path.read_bytes(), shared, origin)


KERNELS = {"direct": (32, 64, 128, 256, 512, 1024, 65535), "compact": (4, 8)}
WARM = 1
PANEL = 12


def pick(rows):
    out = []
    for group, options in KERNELS.items():
        scores = {}
        for k in options:
            subset = [r for r in rows if r["group"] == group and r["setting"] == k]
            ids = {(r["book"], r["index"]) for r in subset}
            if len(ids) != len(titles("val")) * PANEL or len(subset) != 2 * len(ids):
                raise ValueError("Incomplete paired kernel pilot")
            if max(r["error"] for r in subset) > 2e-6:
                raise ValueError("Score discrepancy")
            scores[k] = sum(r["seconds"] for r in subset)
        z = min(options, key=lambda k: (scores[k], k))
        out.append(dict(group=group, setting=z, seconds=scores[z], n=len(subset)))
    return out


def evaluate(b, shared):
    word = read_record(b, "val", "word", shared)
    fine = read_record(b, "val", "rate12", shared)
    co = Coarse(word)
    x = load(b)
    p = ptr(b)
    full = Full(x, p)
    tables = {k: Fine(fine, k) for k in KERNELS["compact"]}
    take = np.linspace(0, len(load(b, "ask")) - 1, PANEL + WARM, dtype=int)
    questions = load(b, "ask")[take]
    slow = fine.evaluate(questions).value
    base = word.evaluate(questions).value
    check = direct(questions, x, p, False).value
    rng = np.random.default_rng(88592 + b)
    rows = []
    for j, u in enumerate(questions):
        q = query(u)
        h = co.full(q)
        np.testing.assert_allclose(h, base[j], atol=2e-7, rtol=0)
        short = best(h, 32)
        for group, options in KERNELS.items():
            first = rng.permutation(options)
            for batch, settings in enumerate((first, first[::-1])):
                for order, opt in enumerate(settings):
                    k = int(opt)
                    now = time.perf_counter_ns()
                    if group == "direct":
                        out = full.full(q, k)
                    else:
                        prepared = tables[k].prepare(q)
                        out = prepared.read(short)
                    call = (time.perf_counter_ns() - now) * 1e-9
                    if group == "direct":
                        target = check[j]
                        matches = out
                        error = np.abs(out - target).max()
                    else:
                        target = slow[j]
                        matches = prepared.read(tables[k].all)
                        error = np.abs(matches - target).max()
                        np.testing.assert_array_equal(out, matches[short])
                    if j >= WARM:
                        rows.append(
                            dict(
                                book=b,
                                index=int(take[j]),
                                trial=batch,
                                order=order,
                                group=group,
                                setting=k,
                                seconds=call,
                                error=float(error),
                                changed=int(not np.array_equal(best(matches, 8), best(target, 8))),
                            )
                        )
    return rows


def main():
    for path in ("VERTICES-CHOICES", "VERTICES-VAL-READY", "LAST-LIVE", "LAST-KERNEL"):
        verify(path + ".sha256")
    shared = atlas()
    out = []
    now = time.perf_counter()
    for b in titles("val"):
        out.extend(evaluate(b, shared))
        print(b, len(out), round(time.perf_counter() - now, 2), flush=True)
    choice = pick(out)
    write("last_kernel", out)
    write("last_pick", choice)
    print(choice, flush=True)


if __name__ == "__main__":
    main()

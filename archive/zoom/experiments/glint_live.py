"""One request at a time, paying for the provisional reader and every complete restart."""

import json
import sys
from time import perf_counter as clock

import numpy as np

from src.glide import decode
from src.glide_fast import Fast
from src.glide_live import reference
from src.glint import MENU, apply
from src.glint_live import Service
from src.native import extension
from src.portrait import ensure
from src.velocity_store import check_seals

from .common import write
from .glide_routes import CHOICE as ORIGINAL
from .glimpse_build import collection, reopen
from .glimpse_fit import FILE, sample
from .glimpse_live import ROUNDS, repeat
from .glint_routes import CHOICE, inputs, name

CONTROLS = {
    "full": ("order", "full"),
    "adaptive": ("order", "free"),
    "prior": ("history", "full"),
    "first": ("simple", "full"),
    "first_free": ("simple", "free"),
}
LABELS = tuple([name(*key) for key in MENU] + list(CONTROLS))


def audit(bid, prompts, idx, answers, expected):
    for tag, values in answers.items():
        d = expected[tag]
        raw = list(map(np.asarray, zip(*values, strict=True)))
        addr, gap, slot, end, cheap, checks = raw[:6]
        late = raw[6] if tag not in CONTROLS else np.zeros(len(idx), int)
        words = np.array([len(q[:b].split()) for q, b in zip(prompts, end, strict=True)])
        ensure(len(raw) == (6 if tag in CONTROLS else 7))
        ensure(
            all(
                0 < b <= len(t) and (b == len(t) or t[b - 1].isspace())
                for t, b in zip(prompts, end, strict=True)
            )
        )
        ensure(
            np.array_equal(
                slot == 4, np.array([b == len(t) for t, b in zip(prompts, end, strict=True)])
            )
        )
        got = dict(winner=addr, model=slot, words=words, cheap=cheap, checks=checks, late=late)
        diff = {k + "_error": int((a != d[k][idx]).sum()) for k, a in got.items()}
        margin = np.max(abs(gap - d["gap"][idx]))
        ensure(not any(diff.values()) and margin < 1.0e-8)
        yield dict(
            book=bid,
            method=tag,
            queries=len(idx),
            words=words.sum(),
            early=int((slot != 4).sum()),
            cheap=cheap.sum(),
            late=late.sum(),
            checks=checks.sum(),
            **diff,
            margin=margin,
        )


def targets(p, old, first, n, cfg, earlier):
    cases = {
        name(f, v): apply(
            first[name(f, v)], first["order_all"], f, n, decode(cfg["rules"][name(f, v)])
        )
        for f, v in MENU
    }
    for tag, (f, k) in CONTROLS.items():
        d = reference(p, f, old, earlier, k)
        cases[tag] = dict(**d, checks=d["purchases"], cheap=d["postings"], late=np.zeros(p.q, int))
    return cases


def run(trial):
    check_seals(
        "GLINT-PLAN",
        "GLINT-SERVICE",
        "GLINT-TEST",
        "GLINT-CHOICE",
        "GLINT-ANALYSIS",
        "GLIDE-FAST-SERVICE",
        "GLIDE-TEST",
        "GLINT-DRIVER",
        "GLIMPSE-MODELS",
    )
    p, old, first, n = inputs("test")
    cfg = json.loads(CHOICE.read_bytes())
    earlier = json.loads(ORIGINAL.read_bytes())
    expected = targets(p, old, first, n, cfg, earlier)
    with np.load(FILE) as f:
        params = {v: f[v] for v in old["models"].values()}
    extension("glide_fast")
    extension("glint")
    logs = {k: [] for k in ("answers", "costs", "setup")}
    total = 0
    start = clock()
    for j, item in enumerate(collection("test")):
        bid = item["book"]
        book = reopen(item)
        qs, y = sample("test", bid, book.n)
        idx = np.array([i for i, (b, _, _) in enumerate(p.items) if b == bid])
        ensure(np.array_equal(p.labels[idx], y + 1))
        calls = {}
        for f, v in MENU:
            tag = name(f, v)
            a = clock()
            s = Service(
                book,
                f,
                v,
                params[old["models"]["order"]],
                params.get(old["models"].get(f)),
                cfg["rules"][tag],
            )
            elapsed = clock() - a
            logs["setup"].append(
                dict(book=bid, method=tag, seconds=elapsed, arrays=s.handle.source_bytes())
            )
            calls[tag] = lambda s=s, qs=qs: [s.serve(q) for q in qs]
        for tag, (f, k) in CONTROLS.items():
            a = clock()
            t = Fast(book, f, params.get(old["models"].get(f)), earlier[f])
            elapsed = clock() - a
            logs["setup"].append(dict(book=bid, method=tag, seconds=elapsed, arrays=-1))
            calls[tag] = lambda t=t, qs=qs, k=k: [t.serve(q, k) for q in qs]
        z, times = repeat(calls, 1 if trial else ROUNDS, bid, "service")
        logs["answers"] += list(audit(bid, qs, idx, z, expected))
        logs["costs"] += times
        total += len(y)
        print(j + 1, bid, total, len(z), round(clock() - start, 3), flush=True)
        if trial:
            return
    ensure(total == 949)
    for k, data in logs.items():
        write("glint_live_" + k, data)
    print("verified", total, {k: len(v) for k, v in logs.items()}, flush=True)


if __name__ == "__main__":
    ensure(sys.argv[1:] in ([], ["trial"]))
    run(bool(sys.argv[1:]))

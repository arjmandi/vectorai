"""Separate answer-test cohort, evidence audit and actual text sent to the generator."""

import sys
from itertools import chain

import numpy as np
import orjson
import pandas as pd
import pyarrow.parquet as pq

from src.data import CACHE, RESULTS, key
from src.prefix_order import Reveals, prefix
from src.turns import COSTS, SINGLE, formatted, passage, prompt, sequence, unfold

from .common import write
from .hop_data import FILES, HOME, chapter, titles
from .hop_eval import Evidence, records
from .turn_cache import code, prior, saved, tokenizer

ROOT = CACHE / "turns"
REPEATS = ("progress", "cold", "source")


def answers():
    reader = {}
    for f in sorted(FILES):
        if not f.endswith(".parquet"):
            continue
        for row in pq.read_table(HOME / f, columns=["question", "answer"]).to_pylist():
            x, y = row["question"], row["answer"]
            if x in reader:
                raise ValueError("Nonunique question")
            reader[x] = y
    assert len(reader) == 4345
    return reader


def draw():
    good = {q for q, s in answers().items() if s and s.strip()}
    rows = []
    for j in [16, *titles("test")]:
        if j == 37:
            continue
        x, y = records(j, "volume")
        e = Evidence(x, y)
        for hop in range(1, 5):
            ix = [
                i
                for i, q in enumerate(x["questions"])
                if e.hops[i] == hop and e.aligned[i] and q in good
            ]
            ix.sort(key=lambda i: key("vectorai-turn-1\n" + x["questions"][i]))
            if len(ix) < 3:
                raise ValueError("Insufficient independent examples")
            for n, i in enumerate(ix[:3]):
                rows.append(
                    dict(
                        book=j,
                        index=i,
                        item=j * 100000 + i,
                        wave=n + 1,
                        hop=hop,
                        eligible=len(ix),
                        question=key(x["questions"][i]),
                    )
                )
    d = pd.DataFrame(rows).sort_values(["wave", "book", "hop"]).reset_index(drop=True)
    assert len(d) == 240 and d.item.nunique() == 240
    write("turn_panel", d.to_dict("records"))
    print(d[(d.book != 16) & (d.wave == 1)].groupby("hop").eligible.sum())


def evidence(sites, targets):
    hits = sum(bool(set(s) & set(sites)) for s in targets)
    return int(hits == len(targets)), hits / len(targets)


def prompts(x, y, original, ids, masks, i, extra=False):
    q = x["questions"][i]
    assert original["questions"][i] == q
    fields = [(min(y["aligned"][k]), original["docs"][k]) for k in y["target"][i]]
    yield "memory", [([], [])]
    fields.sort()
    yield "gold", [([k for k, _ in fields], [s for _, s in fields])]
    for role in SINGLE:
        a = sorted(map(int, ids[i, masks[role, "single"][i, 0]]))
        yield role, [(a, [x["docs"][k] for k in a])]
    additions = unfold(ids[i : i + 1], masks["cap4", "nested"][i : i + 1])[0]
    plan = Reveals((additions,), dict.fromkeys(chain.from_iterable(additions), 1))
    steps = sequence(plan.natural()[0], additions)
    for role in REPEATS if extra else REPEATS[:1]:
        views = []
        for step in steps:
            a = sorted(step) if role == "source" else list(step)
            views.append((a, [x["docs"][k] for k in a]))
        yield role, views


def assemble(part):
    example = part in ("check", "pilot")
    panel = pd.read_csv(RESULTS / "turn_panel.csv")
    panel = panel[(panel.book == 16) & (panel.wave == 1)] if example else panel[panel.book != 16]
    names = pd.read_csv(RESULTS / "hop_inventory.csv").set_index("book").title
    t = tokenizer()
    rng = np.random.default_rng(35851)
    trials = {}
    prices = []
    for j, group in panel.groupby("book"):
        x, y = records(j, "volume")
        original = chapter(j)
        if part == "check":
            ids, m = prior(j)
            masks = {(r, b): m["prior", b] for b in ("nested", "single") for r in SINGLE}
        else:
            ids, masks = saved(j)
        for z in group.itertuples(index=False):
            i = z.index
            q = x["questions"][i]
            assert key(q) == z.question
            title = names.loc[j]
            target = [y["aligned"][k] for k in y["target"][i]]
            waves = []
            for role, steps in prompts(x, y, original, ids, masks, i, z.wave == 1):
                texts = []
                lengths = []
                ids_before = ()
                for level, (a, body) in enumerate(steps):
                    total = sum(len(s.split()) for s in body)
                    full, partial = evidence(a, target)
                    if role == "gold":
                        assert full
                    if role not in ("gold", "memory"):
                        assert total <= (COSTS[level] if role in REPEATS else 1024)
                    chunks = [passage(k, s) for k, s in zip(a, body, strict=True)]
                    user = prompt(f"Book is {title}. {q}", chunks, memory=role == "memory")
                    ids_now = code(t, formatted(user))
                    if len(ids_now) > 16384:
                        raise ValueError("Over context limit")
                    kept = (
                        0 if role == "cold" else min(len(ids_now) - 1, prefix(ids_before, ids_now))
                    )
                    ids_before = ids_now
                    charge = dict(
                        item=z.item,
                        book=j,
                        index=i,
                        hop=z.hop,
                        wave=z.wave,
                        role=role,
                        level=level,
                        names=len(a),
                        words=total,
                        complete=full,
                        fraction=partial,
                        tokens=len(ids_now),
                        kept=kept,
                        prefill=len(ids_now) - kept,
                        fingerprint=key(formatted(user)),
                    )
                    prices.append(charge)
                    texts.append(user)
                    lengths.append([len(ids_now), kept])
                waves.append(dict(role=role, users=texts, lengths=lengths))
            trials[z.item] = dict(
                item=z.item, turns=[waves[j] for j in rng.permutation(len(waves))]
            )
    work = pd.DataFrame(prices)
    print(
        work.groupby(["wave", "role"])
        .agg(
            n=("item", "size"),
            all_tokens=("tokens", "sum"),
            prefill=("prefill", "sum"),
            longest=("tokens", "max"),
        )
        .to_string(),
        flush=True,
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    for wave, subset in panel.groupby("wave"):
        cases = [trials[k] for k in rng.permutation(subset.item).tolist()]
        tag = part + str(wave)
        (ROOT / (tag + "-inputs.json")).write_bytes(orjson.dumps(cases))
        work1 = work[work.wave == wave]
        write("turn_" + tag + "_inputs", work1.to_dict("records"))
        assert work1.item.nunique() == (4 if example else 76)
        print(tag, len(cases), work1.prefill.sum(), flush=True)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "draw":
        draw()
    elif task in ("check", "pilot", "test"):
        assemble(task)
    else:
        raise ValueError("Choose draw, check, pilot or test")

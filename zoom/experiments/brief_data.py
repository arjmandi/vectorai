"""Fresh question draws with paired original, compact and length-control prompts."""

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS, key
from src.prefix_order import prefix
from src.turn_brief import SHORT, alternate
from src.turns import COSTS, INSTRUCTION, formatted, passage

from .common import write
from .hop_data import chapter, titles
from .hop_eval import Evidence, records
from .turn_cache import code, saved, tokenizer
from .turn_inputs import ROOT, answers, evidence, prompts

TAGS = ("bookpilot", "book4", "book5", "book6")
ORDERS = ("original", "brief", "sham", "anchor")


def select(j, x, y, eligible, prior):
    e = Evidence(x, y)
    for h in range(1, 5):
        usable = [
            i
            for i, q in enumerate(x["questions"])
            if e.hops[i] == h and e.aligned[i] and q in eligible
        ]
        usable.sort(key=lambda i: key("vectorai-turn-1\n" + x["questions"][i]))
        before = prior[(prior.book == j) & (prior.hop == h)].sort_values("wave")
        if before["index"].tolist() != usable[:3]:
            raise ValueError("Earlier sampling frame changed")
        expected = 4 if j == 16 else 6
        if len(usable) < expected:
            raise ValueError("Incomplete new draws")
        for r in range(3, expected):
            i = usable[r]
            yield dict(
                book=j,
                index=i,
                item=j * 100000 + i,
                wave=0 if j == 16 else r + 1,
                hop=h,
                question=key(x["questions"][i]),
                available=len(usable),
            )


def stage(j, name, x, y, old, ids, masks, fees, digests, row):
    i = row["index"]
    q = x["questions"][i]
    truth = [y["aligned"][k] for k in y["target"][i]]
    seq = dict(prompts(x, y, old, ids, masks, i, False))
    steps = [a for a, _ in seq["progress"]]
    exclude = set(steps[-1]) | {k for v in truth for k in v}
    shadows = {digests[k] for k in exclude}
    pool = [k for k in range(len(fees)) if fees[k] and digests[k] not in shadows]
    sham, notes = alternate(steps, fees, pool, row["item"] + 4051)
    assert len(sham) == len(steps) == 4
    views = {
        "original": seq["progress"],
        "brief": seq["progress"],
        "anchor": seq["gold"],
        "sham": [(sham[-1], [x["docs"][k] for k in sham[-1]])],
    }
    for a, _ in views["sham"]:
        assert evidence(a, truth) == evidence(steps[0], truth)
    info = []
    for role, rows in views.items():
        for level, (a, text) in enumerate(rows):
            amount = sum(len(v.split()) for v in text)
            full, hit = evidence(a, truth)
            if role == "anchor":
                assert full
            if role != "anchor":
                assert amount <= COSTS[-1 if role == "sham" else level]
            blocks = [passage(k, t) for k, t in zip(a, text, strict=True)]
            header = INSTRUCTION if role == "original" else SHORT
            request = header + "".join(blocks) + f"Question. Book is {name}. {q}".rstrip()
            info.append(
                (
                    dict(
                        **row,
                        role=role,
                        level=level,
                        paragraphs=len(a),
                        words=amount,
                        complete=int(full),
                        fraction=hit,
                    ),
                    request,
                    text,
                )
            )
    return info, [dict(item=row["item"], book=j, wave=row["wave"], **item) for item in notes]


def iterate():
    prior = pd.read_csv(RESULTS / "turn_panel.csv")
    eligible = {q for q, s in answers().items() if s and s.strip()}
    names = pd.read_csv(RESULTS / "hop_inventory.csv").set_index("book").title
    old_ids = set(prior["item"])
    old_q = set(prior.question)
    for j in [16, *titles("test")]:
        if j == 37:
            continue
        x, y = records(j, "volume")
        original = chapter(j)
        slots, masks = saved(j)
        costs = [len(t.split()) for t in x["docs"]]
        signatures = [key(" ".join(t.split())) for t in x["docs"]]
        for row in select(j, x, y, eligible, prior):
            if row["item"] in old_ids or row["question"] in old_q:
                raise ValueError("Repeated issue")
            old_ids.add(row["item"])
            old_q.add(row["question"])
            data, notes = stage(
                j, names.loc[j], x, y, original, slots, masks, costs, signatures, row
            )
            yield row, data, notes


def tag(wave):
    return "bookpilot" if not wave else "book" + str(wave)


def assemble():
    t = tokenizer()
    rng = np.random.default_rng(5507)
    panels = []
    meta = []
    swaps = []
    prepared = {name: [] for name in TAGS}
    for idx, (row, data, notes) in enumerate(iterate()):
        panels.append(row)
        swaps.extend(notes)
        grouped = {k: dict(role=k, users=[], lengths=[]) for k in ORDERS}
        earlier = {}
        for z, request, _ in data:
            role = z["role"]
            tokens = code(t, formatted(request))
            if not 0 < len(tokens) <= 16384:
                raise ValueError("Invalid input length")
            cached = min(prefix(earlier.get(role, ()), tokens), len(tokens) - 1)
            earlier[role] = tokens
            assert len(grouped[role]["users"]) == z["level"]
            grouped[role]["users"].append(request)
            grouped[role]["lengths"].append([len(tokens), cached])
            meta.append(
                dict(
                    **z,
                    tokens=len(tokens),
                    kept=cached,
                    prefill=len(tokens) - cached,
                    fingerprint=key(formatted(request)),
                )
            )
        rotation = (idx // 4 + idx) % 4
        roles = ORDERS[rotation:] + ORDERS[:rotation]
        if (idx // 4) % 2:
            roles = roles[::-1]
        prepared[tag(row["wave"])].append(dict(item=row["item"], turns=[grouped[r] for r in roles]))
    assert len(panels) == 232 and len(meta) == 2320 and len(swaps) == 696
    ROOT.mkdir(exist_ok=True, parents=True)
    for name in TAGS:
        work = prepared[name]
        assert len(work) == (4 if name == "bookpilot" else 76)
        issued = [work[j] for j in rng.permutation(len(work))]
        path = ROOT / f"{name}-inputs.json"
        raw = orjson.dumps(issued)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("Prompt set changed")
        path.write_bytes(raw)
    write("brief_panel", panels)
    write("brief_inputs", meta)
    write("brief_replacement", swaps)
    r = pd.DataFrame(swaps)
    print(
        len(panels),
        len(meta),
        len(swaps),
        int((r.asked != r.found).sum()),
        int((r.target != r.issued).sum()),
        int((r.target - r.issued).sum()),
        flush=True,
    )


if __name__ == "__main__":
    assemble()

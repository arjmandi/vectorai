"""Rescore the original panels with the two paired continuations on each flagged request."""

import argparse
import csv
import gc
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import orjson

from src.data import key
from src.triangle_effect import Triple, compare, effects, paired
from src.turns import COSTS

from .triangle_cases import CACHE, OUT, TURNS, all_cases, read, write

VIEWS = ("archive", "control", "revised")
RAW = ("f1", "em", "joint", "abstain", "length", "limited")
SEM = ("cosine", "agree", "support", "sufficient", "contradiction")
PAPER = ("r1", "r2", "rl", "uncut")
ACCOUNT = (
    "r1",
    "r2",
    "rougeL",
    "stem1",
    "stem2",
    "stemL",
    "numbers",
    "number_out",
    "number_ref",
    "year",
    "year_out",
    "year_ref",
)
PANELS = {
    "accounts": ("original",),
    "ladder": ("original",),
    "turn": ("progress", "cold", "source"),
    "turn-pilot": ("progress", "cold", "source"),
    "book": ("original", "brief", "sham", "anchor"),
}


@dataclass
class Entry:
    item: str
    group: int
    trial: Triple
    values: list[dict]
    ref: str = ""
    complete: bool = False
    wave: int = 0


def table(stem):
    with (OUT / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def unique(rows, f):
    out = {f(r): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Nonunique key")
    return out


def close(values, archive, tol=1e-8):
    for k, v in values.items():
        if not abs(float(v) - float(archive[k])) < tol:
            raise ValueError("Archived score disagrees for " + k)


@lru_cache(maxsize=12)
def item_ids(task):
    data = (
        read(CACHE / f"gen_{task}_outputs.json")
        if task in ("accounts", "ladder")
        else read(TURNS / f"{task}-outputs.json")["records"]
    )
    return [str(r["item"]) for r in data]


def selected(phase):
    seen = set()
    calls = chains = 0
    replayed = 0
    for c in all_cases():
        if c.role not in PANELS.get(c.study, ()):
            continue
        affected = sum(t.affected for t in c.events)
        do = bool(affected) and (phase == "all" or (phase == "pilot" and c.study not in seen))
        if affected:
            calls += affected
            chains += 1
        if do:
            seen.add(c.study)
            replayed += affected
        pair = read(CACHE / "triangle" / (c.name + ".json")) if do else None
        item = item_ids(c.task)[c.row]
        for j, t in enumerate(compare(c, pair)):
            yield c.study, c.task, item, c.role, j, t
    if (calls, chains, replayed) != (253, 151, {"all": 253, "pilot": 10, "archive": 0}[phase]):
        raise ValueError("Incomplete exposure inventory")


def papers(rows):
    from src.overview import BUDGETS, overlap, tokens

    from .ladder_data import MAIN, ROOT

    old = unique(
        table("ladder_generator_outputs"), lambda r: (r["id"], r["method"], int(r["level"]))
    )
    ids = set(item_ids("ladder"))
    gold = {}
    for part in MAIN:
        for x in orjson.loads((ROOT / f"text-{part}.json").read_bytes()):
            if x["id"] in ids:
                if x["id"] in gold:
                    raise ValueError("Nonunique title")
                gold[x["id"]] = x["targets"]
    if len(gold) != 96:
        raise ArithmeticError("Missing paper")
    ix = {v: i for i, v in enumerate(sorted(ids))}
    for study, _, item, _, j, t in rows:
        mode = ("qwen_original", "qwen_length")[j // 3]
        level = j % 3
        target = tokens(gold[item][level])
        scores = []
        for text in t.text:
            v = tokens(" ".join(text.split()[: BUDGETS[level]]))
            s = (*overlap(v, target), overlap(tokens(text), target)[2])
            scores.append(dict(zip(PAPER, s, strict=True)))
        close(scores[0], old.pop((item, mode, level)))
        yield (study, mode, level), Entry(item, ix[item], t, scores)
    if old:
        raise ValueError("Orphan paper score")


def accounts(rows):
    from .accounts_data import CAPS, HOME, refs
    from .accounts_metrics import calc

    ids = read(HOME / "cohort.json")
    if item_ids("accounts") != list(map(str, ids)) or len(ids) != 96:
        raise ArithmeticError("Missing account")
    gold = refs("test")
    for study, _, item, _, j, t in rows:
        ref = gold[int(item)][j]
        for mode in ("qwen", "clipped"):
            scores = []
            for text in t.text:
                pred = text if mode == "qwen" else " ".join(text.split()[: CAPS[j]])
                scores.append(dict(zip(ACCOUNT, calc(pred, ref), strict=True)))
            yield (study, mode, j), Entry(item, int(item), t, scores)


def ratios(entries, group):
    out = []
    base = next(
        r
        for r in table("accounts_generation")
        if r["method"] == group["role"] and r["level"] == ("tiny", "short")[group["level"]]
    )
    for name in ACCOUNT:
        close({name: np.mean([e.values[0][name] for e in entries])}, base)
    for num, stem in (("numbers", "number"), ("year", "year")):
        for den, label in (("ref", "recall"), ("out", "precision")):
            metric = stem + "_" + label
            rec = dict(**group, metric=metric, n=len(entries))
            for j, k in enumerate(VIEWS):
                p = sum(e.values[j][num] for e in entries)
                q = sum(e.values[j][stem + "_" + den] for e in entries)
                rec.update({k: p / q, k + "_hit": p, k + "_total": q})
            close({metric: rec["archive"]}, base)
            rec["change"] = rec["revised"] - rec["control"]
            out.append(rec)
    return out


def verbal(text, ref, length, complete):
    from .common import score
    from .turn_score import unknown

    silent = unknown(text)
    em, f1 = (0, 0.0) if silent else score(text, [ref])
    return dict(
        f1=f1,
        em=em,
        joint=f1 * complete,
        abstain=int(silent),
        length=len(text.split()),
        limited=int(length >= 80),
    )


def novels(rows):
    from .hop_data import chapter
    from .turn_inputs import answers

    scores = unique(table("turn_meaning_test_items"), lambda r: (r["item"], r["method"]))
    old = {}
    for task in sorted(set(r[1] for r in rows)):
        src = table(
            "brief_" + task + "_items" if task.startswith("book") else "turn_" + task + "_issued"
        )
        old[task] = unique(src, lambda r: (r["item"], r["role"], int(r["level"])))
    gold = answers()
    qs = {}
    for study, task, item, role, j, t in rows:
        archive = old[task].pop((item, role, j))
        book = int(archive["book"])
        if book not in qs:
            qs[book] = chapter(book)["questions"]
        q = qs[book][int(archive["index"])]
        ref = gold[q].strip()
        complete = bool(int(archive["complete"]))
        if int(item) != book * 100000 + int(archive["index"]) or archive["answer"] != key(
            t.text[0]
        ):
            raise ValueError("Changed book or item")
        if "question" in archive and archive["question"] != key(q):
            raise ValueError("Changed question")
        values = [verbal(x, ref, n, complete) for x, n in zip(t.text, t.tokens, strict=True)]
        close(values[0], archive)
        if study == "book" or (study == "turn" and role == "progress"):
            prev = archive if study == "book" else scores[item, "step" + str(COSTS[j])]
            if prev["answer"] != archive["answer"]:
                raise ValueError("Different text for semantic score")
            for v in values:
                v.update({k: float(prev[k]) for k in SEM})
        yield (study, role, j), Entry(item, book, t, values, ref, complete, int(archive["wave"]))


def rescore(entries):
    """For changed items independently re-evaluate both sides, preserving the original values."""
    changed = [e for e in entries if any(e.trial.changes) and "cosine" in e.values[0]]
    if not changed:
        return 0
    import torch

    from .turn_meaning import AXES, cosine, implication

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pairs = [(e.ref, text) for e in changed for text in e.trial.text[1:]]
    sims, _ = cosine(pairs)
    gc.collect()
    nli, _ = implication(pairs)
    if ("cosine", *AXES) != SEM:
        raise ArithmeticError("Different semantics")
    for i, vector in enumerate(np.column_stack([sims, nli])):
        info = changed[i // 2].values[1 + i % 2]
        info.update(
            {k: 0.0 if info["abstain"] else float(y) for k, y in zip(SEM, vector, strict=True)}
        )
    return len(changed)


def load(phase):
    raw = defaultdict(list)
    for obs in selected(phase):
        raw[obs[0] if obs[0] in ("ladder", "accounts") else "novels"].append(obs)
    groups = defaultdict(list)
    for taskset, fn in (("ladder", papers), ("accounts", accounts), ("novels", novels)):
        for name, e in fn(raw[taskset]):
            groups[name].append(e)
        print("Original scores checked for", taskset, len(raw[taskset]), flush=True)
        gc.collect()
    count = rescore([entry for group in groups.values() for entry in group])
    print("Paired semantic checks", count, flush=True)
    return groups


def estimate(groups):
    all_effects = []
    fraction = []
    for (study, role, level), entries in sorted(groups.items()):
        group = dict(study=study, role=role, level=level)
        labels = list(entries[0].values[0])
        values = [[[u[k] for u in e.values] for e in entries] for k in labels]
        cases = [(e.item, e.trial) for e in entries]
        outputs = effects(group, cases, [e.group for e in entries], values)
        all_effects.extend(dict(metric=k, **row) for k, row in zip(labels, outputs, strict=True))
        if study == "accounts":
            fraction.extend(ratios(entries, group))
    return all_effects, fraction


def index(groups, study, view):
    from .turn_vote import choices

    by_name = defaultdict(dict)
    for (s, r, j), entries in groups.items():
        if s != study:
            continue
        label = r + str(COSTS[j]) if r in ("progress", "original", "brief", "source", "cold") else r
        for e in entries:
            if e.item in by_name[label]:
                raise ValueError("Nonunique book score")
            by_name[label][e.item] = e
    if study == "turn":
        for i in by_name["progress256"]:
            panel = [by_name["progress" + str(p)][i] for p in COSTS]
            predicted = choices([e.trial.text[view] for e in panel])
            predicted["best"] = max(range(len(panel)), key=lambda j: panel[j].values[view]["f1"])
            for name, j in predicted.items():
                by_name[name][i] = panel[j]
    return by_name


def contrasts(groups):
    """Repeat pivotal downstream comparisons with the same cluster scheme as before."""
    from .brief_report import EXTRA, FIRST
    from .turn_vote import BUYERS

    results = []
    for study in ("book", "turn"):
        brief = study == "book"
        tests = (
            (*FIRST, *EXTRA, ("brief_gain", "original_gain"))
            if brief
            else (
                ("progress1536", "progress256"),
                ("progress1024", "progress256"),
                *((name, "progress1536") for name in (*BUYERS, "best")),
            )
        )
        for j, path in enumerate(VIEWS):
            rows = index(groups, study, j)
            early = rows["brief256" if brief else "progress256"]
            late = rows["brief1536" if brief else "progress1536"]
            pop = [v.group for v in early.values()]
            if len(early) != 228 or len(set(pop)) != 19 or late.keys() != early.keys():
                raise ArithmeticError("Unmatched novel questions")
            for left, right in tests:
                interaction = left == "brief_gain"
                p, q = (late, early) if interaction else (rows[left], rows[right])
                if p.keys() != q.keys() or p.keys() != early.keys():
                    raise ArithmeticError("Unpaired comparison")
                arms = dict(all=list(early))
                if not interaction:
                    arms["both"] = [
                        i
                        for i in early
                        if not p[i].values[j]["abstain"] and not q[i].values[j]["abstain"]
                    ]
                if (left, right) in (("brief1536", "brief256"), ("progress1536", "progress256")):
                    arms.update(
                        gained=[i for i in early if late[i].complete > early[i].complete],
                        always=[i for i in early if early[i].complete],
                        never=[i for i in early if not late[i].complete],
                    )
                if left == "brief1536" and right in ("brief256", "sham", "original1536"):
                    for w in (4, 5, 6):
                        arms["wave" + str(w)] = [i for i in early if early[i].wave == w]
                keys = (*RAW, *SEM)
                for subset, ids in arms.items():
                    x = np.array([[p[i].values[j][k] for k in keys] for i in ids])
                    y = np.array([[q[i].values[j][k] for k in keys] for i in ids])
                    if interaction:
                        x = x - y
                        y = np.array(
                            [
                                [
                                    rows["original1536"][i].values[j][k]
                                    - rows["original256"][i].values[j][k]
                                    for k in keys
                                ]
                                for i in ids
                            ]
                        )
                    z = x - y
                    clusters = [p[i].group for i in ids]
                    limits = paired(
                        clusters,
                        z,
                        population=pop,
                        seed=5531 if brief else 4617,
                        reps=10000 if brief else 5000,
                    )
                    for k, u in enumerate(keys):
                        lo, hi, adjlo, adjhi = limits[k]
                        results.append(
                            dict(
                                study=study,
                                path=path,
                                role=left,
                                base=right,
                                group=subset,
                                n=len(ids),
                                titles=len(set(clusters)),
                                metric=u,
                                score=x[:, k].mean(),
                                reference=y[:, k].mean(),
                                change=z[:, k].mean(),
                                lo=lo,
                                hi=hi,
                                adjusted_lo=adjlo,
                                adjusted_hi=adjhi,
                                higher=int((z[:, k] > 1e-8).sum()),
                                lower=int((z[:, k] < -1e-8).sum()),
                            )
                        )
    # Check the three published all-item grade intervals before reporting anything new.
    original = [
        r
        for r in results
        if r["study"] == "book"
        and r["path"] == "archive"
        and (r["role"], r["base"]) in FIRST
        and r["metric"] == "f1"
        and r["group"] == "all"
    ]
    baseline = [r for r in table("brief_all_diff") if r["primary"] == "True"]
    if len(original) != 3 or len(baseline) != 3:
        raise ValueError("Incomplete primary tests")
    for a in original:
        b = next(r for r in baseline if (r["method"], r["base"]) == (a["role"], a["base"]))
        close(dict(diff=a["change"], adjusted_lo=a["adjusted_lo"], adjusted_hi=a["adjusted_hi"]), b)
    return results


def cache_pairs(groups):
    rows = []
    for study in ("turn", "turn-pilot"):
        for level in range(4):
            hot = unique(groups[study, "progress", level], lambda e: e.item)
            cold = unique(groups[study, "cold", level], lambda e: e.item)
            for view, path in enumerate(VIEWS):
                a = [(hot[i], c) for i, c in cold.items()]
                if len(a) != (76 if study == "turn" else 4):
                    raise ArithmeticError("Mismatched cache comparisons")
                diff = np.array([p.trial.text[view] != q.trial.text[view] for p, q in a])
                flagged = np.array([p.trial.affected for p, q in a])
                rows.append(
                    dict(
                        study=study,
                        level=level,
                        path=path,
                        n=len(a),
                        flagged=int(flagged.sum()),
                        changed=int(diff.sum()),
                        changed_flagged=int((diff & flagged).sum()),
                        changed_other=int((diff & ~flagged).sum()),
                        change_f1=np.mean(
                            [p.values[view]["f1"] - q.values[view]["f1"] for p, q in a]
                        ),
                    )
                )
    return rows


def paper_checks(groups):
    import pandas as pd

    from .ladder_data import MAIN
    from .ladder_generator_report import MODES, READERS
    from .ladder_report import load as reference
    from .ladder_report import paired as rerun
    from .ladder_views import LEVELS

    full = reference(parts=MAIN)
    control = full[full.id.isin(item_ids("ladder")) & full.method.isin(READERS)]
    tests = [(a, b) for a in READERS for b in MODES] + [(MODES[1], MODES[0])]
    old = unique(table("ladder_generator_diff"), lambda r: (r["method"], r["control"]))
    result = []
    for j, path in enumerate(VIEWS):
        machine = []
        for mode in MODES:
            levels = [unique(groups["ladder", mode, level], lambda e: e.item) for level in range(3)]
            for i in item_ids("ladder"):
                rl = [level[i].values[j]["rl"] for level in levels]
                machine.append(
                    dict(id=i, method=mode, macro=np.mean(rl), **dict(zip(LEVELS, rl, strict=True)))
                )
        frame = pd.DataFrame(machine)
        both = pd.concat([frame, control[frame.columns]], ignore_index=True)
        for out in rerun(both, "primary96", tests):
            if j == 0:
                close(
                    {k: v for k, v in out.items() if isinstance(v, (int, float))},
                    old[out["method"], out["control"]],
                )
            result.append(dict(path=path, **out))
    return result


def verify_totals(groups):
    replay = unique(table("triangle_replay_all"), lambda r: (r["study"], int(r["affected"])))
    for study in PANELS:
        for active in (0, 1):
            trials = [
                e.trial
                for (s, r, level), v in groups.items()
                if s == study and r != "clipped"
                for e in v
                if e.trial.rerun and e.trial.affected == active
            ]
            changes = [t.changes for t in trials]
            close(
                dict(
                    n=len(trials),
                    archive=sum(c[0] for c in changes),
                    changed=sum(c[1] for c in changes),
                    net=sum(c[2] for c in changes),
                    emitted_old=sum(t.tokens[1] for t in trials),
                    emitted_new=sum(t.tokens[2] for t in trials),
                ),
                replay[study, active],
            )


def run(phase):
    d = load(phase)
    if phase == "all":
        verify_totals(d)
    grades, ratios = estimate(d)
    results = dict(
        effects=grades,
        ratios=ratios,
        contrasts=contrasts(d),
        cache=cache_pairs(d),
        papers=paper_checks(d),
    )
    for k, out in results.items():
        print(k, len(out), flush=True)
        if phase == "all":
            write(k, out)
    if phase == "archive" and any(r["change"] != 0 for r in grades + ratios):
        raise ValueError("Non-zero difference in archive-only mode")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("archive", "pilot", "all"))
    run(p.parse_args().phase)

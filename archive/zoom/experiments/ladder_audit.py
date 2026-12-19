"""Verify the frozen selectors, then join the five previously isolated reference panels."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import orjson
import zstandard as zstd

from src.article_record import Record
from src.data import RESULTS, key
from src.ladder import evaluate, ladder, plan
from src.overview import overlap, tokens
from src.quotations import protect
from src.reading_card import Card, pack
from src.refraction import Writer

from .article_eval import SETTINGS as OLD
from .article_eval import plans, records
from .common import write
from .edit_build import available
from .edit_fit import EDGES
from .edit_scores import predictions
from .edit_select import BASIS, SETTINGS, Proposal
from .ladder_data import NEW, ROOT
from .ladder_grid import ARMS, parse
from .ladder_select import CHOICE
from .ladder_views import forecasts, sheets

CROSS = (
    "old_local",
    "old_local_free",
    "old_strict",
    "old_free",
    "old_fold",
    "word_strict",
    "word_guard",
    "word_same_free",
    "word_free",
    "word_cheap",
    "quote_base_ascend",
    "edit_selected",
    "edit_direct",
    "edit_projection",
    "edit_state",
    "edit_same_free",
    "edit_selected_free",
    "edit_field",
    "edit_matched_average",
    "edit_compact",
)
CARDS = (
    "old_local",
    "word_strict",
    "word_guard",
    "edit_selected",
    "edit_direct",
    "edit_projection",
)
ORDER = (
    "word_strict",
    "word_guard",
    "edit_selected",
    "edit_direct",
    "edit_projection",
    "old_local",
)
KEEP = (
    *CROSS,
    "old_old",
    "old_old_free",
    "old_greedy",
    "old_step",
    "old_direct",
    "old_shuffled",
    "old_capped",
    "old_matched",
    "quote_base_plan",
    "quote_base_free",
    "edit_raw",
    "edit_best",
    "edit_oracle",
    "edit_oracle_free",
)


def verify():
    for item in (
        "LADDER_SELECTION",
        "LADDER_READOUT",
        "LADDER_WEIGHTS",
        "EDIT_SELECTION",
        "EDIT_MODELS",
        "EDIT_BUILD",
        "EDIT_DECISION",
        "EDIT_EVALUATION",
    ):
        for line in Path(item + ".sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Incorrect frozen setting in {name}")


def triples(doc, path):
    return tuple(tuple((s, a, b) for s, a, b, _ in doc.quotes(p)) for p in path)


def compact(path):
    return tuple(tuple((a, b) for _, a, b in view) for view in path)


def word_paths(doc, bank, cfg):
    paths = {}
    group = doc.group
    checks = []
    for arm, pred in bank.items():
        for kind in ("common", "tuned"):
            lens = parse(cfg["settings"]["common" if kind == "common" else arm])
            goals = lens.goals(group, pred)
            start = time.perf_counter()
            result, details = plan(goals)
            seconds = time.perf_counter() - start
            label = f"{arm}-{kind}-"
            paths[label + "plan"] = result
            for name in ("ascend", "center", "descend", "free"):
                paths[label + name] = details[name]
            bound = details["bound"]
            checks.append(
                dict(
                    model=arm,
                    setting=kind,
                    solves=details["solves"],
                    vertices=details["vertices"],
                    seconds=seconds,
                    upper=bound.sum(),
                    value=evaluate(goals, result).sum(),
                    ascend=evaluate(goals, details["ascend"]).sum(),
                )
            )
    result = {"word_" + name: paths[k] for name, k in cfg["choices"].items()}
    arm, kind, mode = cfg["choices"]["strict"].split("-")
    result["word_same_free"] = paths[f"{arm}-{kind}-free"]
    lens = parse(cfg["settings"]["common" if kind == "common" else arm])
    guarded = protect(doc.words)
    goals = lens.goals(guarded, bank[arm])
    result["word_guard"] = plan(goals)[0] if mode == "plan" else ladder(goals, mode)
    paths = {f"each_{k}": v for k, v in paths.items()}
    paths.update(result)
    return paths, checks


def energy(case, actual):
    rows = []
    for j, z in enumerate(case.record.states):
        for obs in EDGES:
            d = case.forecasts[obs][j]
            for factor in (0.0, 6.0):
                g = z.graph(factor)
                x = g.solve(d, "reduced" if factor else "uniform")
                gap = np.max(np.abs(g.solve(d, "direct") - x))
                if gap > 1.0e-9:
                    raise ArithmeticError("Disagreement on graph solution")
                initial = g.energy(d, actual[j])
                lost = g.energy(d, x)
                left = g.energy(g.changes(x), actual[j])
                residual = abs(initial - left - lost)
                if residual > 1.0e-8 * max(1.0, initial):
                    raise ArithmeticError("Projection identity failed")
                rows.append(
                    dict(
                        level=j,
                        model=obs,
                        factor=factor,
                        vertices=g.n,
                        edges=g.m,
                        mass=g.w.sum(),
                        noise=initial,
                        cyclic=lost,
                        remaining=left,
                        residual=residual,
                        drift=gap,
                    )
                )
    return rows


def edit_choices(doc, case, settings, limits):
    r = case.record
    out = {"quote_" + name: tuple(v) for name, v in r.baseline.items()}
    for name, spec in settings.items():
        out["edit_" + name] = case.choose(spec)
    for name in ("best", "compact"):
        out["edit_" + name] = case.limit(limits[name])
    # Labels enter only these two unattainable controls and the projection diagnostic.
    actual = [np.array([doc.quick(j, v) for v in group]) for j, group in enumerate(r.views)]
    out["edit_oracle"] = r.paths.best(actual)
    out["edit_oracle_free"] = r.paths.best(actual, True)
    return {k: r.unpack(p) for k, p in out.items()}, energy(case, actual)


def source_info(audit, doc, out):
    info = audit.guard(doc.choice)
    for j in range(3):
        for name, ids in (("all", range(len(audit.row["sentences"]))), ("chosen", doc.choice)):
            bound, recalled = audit.ceiling(ids, j)
            info[f"{name}_upper{j}"] = bound
            info[f"{name}_recall{j}"] = recalled
        info[f"title_{j}"] = overlap(tokens(audit.row["title"]), audit.target[j])[2]
    for k in ORDER:
        score = audit.opening_order(out[k])
        info["append_" + k] = np.mean(score)
    return info


def old_paths(writer, row, emb, old):
    # The earlier function normally computes two extra oracle controls.
    # Give it empty labels. Their outputs are discarded.
    cfg = dict(row, targets=["", "", ""])
    out, stats, _ = plans(writer, cfg, emb, old)
    return {k: v for k, v in out.items() if not k.startswith("oracle")}, stats


def save_plan(item, addresses, body):
    plans = {}
    for name in CARDS:
        p = compact(addresses[name])
        code = pack(body, p)
        loaded = Card.open(body, code)
        assert loaded.layers == p
        for j in range(3):
            assert loaded.view(j) == tuple(body[a:b] for a, b in p[j])
        plans[name] = code.hex()
    return dict(id=item, cards=plans)


def collect(part, writer):
    cfg = json.loads(CHOICE.read_text())
    settings = json.loads(SETTINGS.read_text())
    limits = json.loads(BASIS.read_text())
    old = json.loads(OLD.read_text())
    bank = {arm: forecasts(part, arm) for arm in ARMS}
    records_, individual, harmonic, source, addresses, texts, cards = [], [], [], [], [], [], []
    truth = orjson.loads((ROOT / f"held-{part}.json").read_bytes())
    joined = zip(
        sheets(part),
        available([part], True),
        predictions(part),
        records([part]),
        truth,
        strict=True,
    )
    t0 = time.perf_counter()
    for doc, r, (ident, raw), (_, row, emb), test in joined:
        ident = str(ident)
        assert (doc.identifier == ident == row["id"] == r.identifier == test["id"]) and row[
            "bodyhash"
        ] == key(test["body"])
        assert "targets" not in row and doc.target is None
        meta = dict(part=part, index=doc.i, id=doc.identifier, source=test["source"])
        audit = Record(row, test["body"], test["targets"])
        case = Proposal.from_scores(r, raw)
        # Predictions are made from the frozen source representations.
        base, clock = old_paths(writer, row, emb, old)
        words, stats = word_paths(doc, {k: v[doc.i] for k, v in bank.items()}, cfg)
        individual.extend(dict(**meta, **z) for z in stats)
        # Bind references for the two oracle controls and the subsequent metrics.
        doc.target = audit.target
        extra, check = edit_choices(doc, case, settings, limits)
        harmonic.extend(dict(**meta, **z) for z in check)
        converted = {}
        out = {"old_" + name: audit.sentence(path) for name, path in base.items()}
        for name, path in {**words, **extra}.items():
            if path not in converted:
                converted[path] = triples(doc, path)
            out[name] = converted[path]
        for name, path in out.items():
            value = audit.metrics(path)
            if name.startswith(("quote_", "edit_", "word_guard")) and value["broken"]:
                raise ArithmeticError("A protected sentence was cut")
            if name.startswith(("word_", "each_", "edit_", "quote_")) and value["omitted"]:
                raise ArithmeticError("A protected cue is missing")
            if name.startswith(("word_", "each_", "edit_", "quote_")) and not name.endswith("free"):
                if value["lost_words"] or value["unique"] != value["words_2"]:
                    raise ArithmeticError("Address retention failed")
            records_.append(dict(**meta, method=name, **value))
        source.append(
            dict(
                **meta,
                words=row["words"],
                sentences=len(row["sentences"]),
                shortlist=len(doc.choice),
                selected_words=len(doc.group.positions),
                previous_setup=clock["prepare_s"],
                previous_local=clock["local_s"],
                **source_info(audit, doc, out),
            )
        )
        addresses.append(dict(id=ident, plans={k: out[k] for k in KEEP}))
        texts.append(
            dict(
                id=ident,
                targets=test["targets"],
                texts={k: [audit.view(j, q).text for j, q in enumerate(out[k])] for k in CROSS},
            )
        )
        cards.append(save_plan(doc.identifier, out, test["body"]))
        if doc.i % 24 == 0:
            print(
                part,
                doc.i,
                len(out),
                len(audit.cache),
                round(time.perf_counter() - t0, 1),
                flush=True,
            )
    name = "ladder_audit_" + part.removeprefix("ladder_")
    write(name, records_)
    write(name + "_plan", individual)
    write(name + "_source", source)
    write(name + "_field", harmonic)
    (RESULTS / f"{name}_ranges.json.zst").write_bytes(
        zstd.ZstdCompressor(level=7).compress(orjson.dumps(addresses))
    )
    (RESULTS / f"{name}_cards.json").write_bytes(orjson.dumps(cards))
    (ROOT / f"text-{part}.json").write_bytes(orjson.dumps(texts))
    print(part, len(truth), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts", choices=NEW, nargs="+")
    a = p.parse_args()
    verify()
    writer = Writer()
    for which in a.parts:
        collect(which, writer)

"""Hold the decisions fixed, join the manuscripts and audit the interval representation."""

import argparse
from time import perf_counter as clock

import numpy as np
import orjson
import zstandard as zstd

from src.alignment import integrate, truth
from src.article_record import Record
from src.data import RESULTS, key
from src.edit_features import measure
from src.ladder import plan
from src.native import extension
from src.overview import tokens
from src.quotations import build
from src.refraction import Writer

from .alignment_data import parts
from .alignment_graph import LEVELS, SOURCES, packed, read_case
from .alignment_select import PICK, design, utility
from .article_eval import SETTINGS as OLD
from .article_eval import records
from .common import write
from .edit_build import Record as Editor
from .edit_build import checked
from .edit_fit import ALL
from .edit_scores import Predictor
from .edit_select import SETTINGS, Proposal
from .ladder_audit import old_paths, triples
from .ladder_data import ROOT, VALID
from .ladder_grid import parse
from .ladder_select import CHOICE

# Full dictionary of pointers released for these comparisons, no source documents.
CROSS = (
    "selected",
    "direct",
    "cal_direct",
    "cal_standard",
    "main_direct",
    "main_field",
    "maps",
    "state",
    "scalar",
    "area_1",
    "area_8",
    "area_32",
    "area_fix_estimated",
    "area_reversed",
    "area_permuted",
    "prior_32",
    "selected_free",
    "main_direct_free",
    "main_field_free",
    "edit_selected",
    "edit_direct",
    "edit_same_free",
    "word_strict",
    "old_local",
    "old_strict",
    "old_free",
    "oracle",
    "oracle_free",
)
COSINE = (
    "selected",
    "direct",
    "cal_direct",
    "main_direct",
    "main_field",
    "maps",
    "state",
    "area_1",
    "area_8",
    "area_32",
    "area_fix_estimated",
    "area_reversed",
    "area_permuted",
    "prior_32",
    "selected_free",
    "edit_selected",
    "edit_direct",
    "edit_same_free",
    "word_strict",
    "old_local",
    "old_strict",
    "old_free",
)
PURE = (
    *(f"{name}_{k}" for name in SOURCES for k in LEVELS),
    "scalar_sum",
    "scalar_max",
    "scalar_euclidean",
    "scalar_root",
    "all_states",
    "whole_centered",
    "whole_point",
    "quotes",
    "old_ensemble",
    *(
        f"{s}_{t}"
        for s in ("change", "area")
        for t in (
            "fix_estimated",
            "fix_length",
            "fix_unit",
            "reversed",
            "permuted",
            "temp_0.35",
            "temp_0.65",
            "temp_2",
        )
    ),
)


def official(doc, obs, estimator, settings, word, prior):
    """Previous source selectors see document forecasts only."""
    t0 = clock()
    g = build(doc.words, obs.predictions, obs.sentence[:, 7:10].astype("f"))
    checked(doc, g)
    z = [measure(g, obs, j) for j in range(3)]
    r = Editor(doc.part, doc.i, doc.identifier, g.baseline, g.paths, z, g.vertices)
    v = {k: [estimator.chunk(k, j, [r])[0] for j in range(3)] for k in ALL}
    result = Proposal.from_scores(r, v)
    show = {
        "edit_" + k: triples(doc, r.unpack(result.choose(settings[k])))
        for k in ("selected", "direct", "state", "same_free", "selected_free")
    }
    t1 = clock()
    lens = parse(word["settings"]["attention"])
    if word["choices"]["strict"] != "attention-tuned-plan":
        raise ValueError("Check saved word reader")
    a, b = plan(lens.goals(doc.group, obs.predictions["attention"]))
    show["word_strict"] = triples(doc, a)
    show["word_same_free"] = triples(doc, b["free"])
    t2 = clock()
    writer, row, emb, old = prior
    base, _ = old_paths(writer, row, emb, old)
    clocking = dict(edit_panel=t1 - t0, word_plan=t2 - t1, sentence_panel=clock() - t2)
    return (
        show,
        {
            k: base[k]
            for k in ("local", "local_free", "strict", "free", "direct", "no_flow", "greedy")
        },
        clocking,
    )


def proposals(g, values, specs):
    for k in PURE:
        yield k, g.paths.best(values[k])
    for k, c in specs.items():
        scores = design(values, c)
        yield k, g.paths.best(scores, k.endswith("_free"))
        if k in ("selected", "direct", "cal_direct", "cal_standard"):
            yield k + "_free", g.paths.best(scores, True)


def oracle_grid(g, seq, n, ref, y, predicted, chosen):
    """Use known target words only to bound intrinsic finite-grid loss."""
    length = np.array(list(map(len, ref)))
    h = np.stack([truth(seq, t) for t in ref])
    data = integrate(h)
    denom = [np.maximum(1, v) for v in g.lengths(n, length)]
    p = chosen["selected"]
    opt = g.paths.best(y)

    def actual(v, q):
        return np.array([a[t] for a, t in zip(v, q, strict=True)])

    old = [np.zeros_like(x) for x in y]
    for k in LEVELS:
        # Even 32 intervals can hide true cuts between two reference tokens.
        # Overlap that final bin to bound the integer reference, too.
        low = g.match(data, k)
        high = [
            extension("alignment").scores(t, *packed, 32 // k, True)
            for t, packed in zip(data, g.items, strict=True)
        ]
        for a, b, o, v, d, mask, m in zip(low, high, old, y, denom, g.masks, length, strict=True):
            hit = np.rint(v * d / 2).astype(int)
            limit = np.maximum(0, mask.sum(1) - 1) * max(0, (int(m) + k - 1) // k - 1)
            if np.any((a > hit) | (hit > b) | (o > a) | (hit - a > limit)):
                raise ArithmeticError("Inconsistent exact or restricted cuts")
        old = low
        lower = [2 * a / d for a, d in zip(low, denom, strict=True)]
        upper = [np.minimum(1, 2 * a / d) for a, d in zip(high, denom, strict=True)]
        guide = g.paths.best(lower)
        q = chosen[f"area_{k}"]
        v = predicted[f"area_{k}"]
        for j, (truth_, restricted, u, m) in enumerate(zip(y, lower, upper, v, strict=True)):
            yield dict(
                k=k,
                level=j,
                views=len(restricted),
                matches=int((np.abs(truth_ - restricted) < 1.0e-12).sum()),
                all_gap=np.mean(truth_ - restricted),
                worst_gap=np.max(truth_ - restricted),
                interval=np.mean(u - restricted),
                all_error=np.abs(m - truth_).mean(),
                model_vs_grid=np.abs(m - restricted).mean(),
                chosen_gap=truth_[p[j]] - restricted[p[j]],
                model_score=m[q[j]],
                real_score=truth_[q[j]],
                real_best=truth_[opt[j]],
                grid_decision=truth_[guide[j]],
                grid_value=restricted[guide[j]],
                grid_gap=actual(y, opt).mean() - actual(y, guide).mean(),
                error_32=np.abs(predicted["area_32"][j] - truth_).mean(),
            )


def mock(row):
    """Only for running a pilot on development. No original body is required."""
    out = []
    end = 0
    for s, i in zip(row["sentences"], row["offsets"], strict=True):
        if i < end:
            raise ValueError("Check development addresses")
        out.extend((" " * (i - end), s))
        end = i + len(s)
    return dict(id=row["id"], body="".join(out), targets=row["targets"], source=row["source"])


def audit(part, models, pilot=False):
    begin = clock()
    specs, estimator, config, word, writer, old = models
    held = None if pilot else orjson.loads((ROOT / f"held-{part}.json").read_bytes())
    totals, examples, detail, clocks, grid = [], [], [], [], []
    for (doc, obs, _), (_, row, emb) in zip(packed(part), records([part]), strict=True):
        i = doc.i
        if pilot and i >= 8:
            break
        assert doc.identifier == row["id"] and (
            pilot or (doc.target is None and "targets" not in row)
        )
        g, n, values = read_case(part, i, doc.identifier)
        seq = [tokens(s) for s in doc.sentences]
        np.testing.assert_array_equal(n, list(map(len, seq)))
        chosen = dict(proposals(g, values, specs))
        prev, legacy, times = official(doc, obs, estimator, config, word, (writer, row, emb, old))
        test = mock(row) if pilot else held[i]
        if test["id"] != doc.identifier or (not pilot and key(test["body"]) != row["bodyhash"]):
            raise ValueError("Wrong body")
        r = Record(row, test["body"], test["targets"])
        ref = r.target
        y = utility(g.levels, seq, ref)
        chosen["oracle"] = g.paths.best(y)
        chosen["oracle_free"] = g.paths.best(y, True)
        meta = dict(part=part, index=i, id=test["id"], source=test["source"])
        grid.extend(dict(**meta, **x) for x in oracle_grid(g, seq, n, ref, y, values, chosen))
        stats = {}
        for j in range(3):
            for name, ids in (("chosen", doc.choice), ("all", range(len(row["sentences"])))):
                bound, recall = r.ceiling(ids, j)
                stats[f"{name}_upper{j}"] = bound
                stats[f"{name}_recall{j}"] = recall
        clocks.append(dict(**meta, **times, **stats, paths=g.paths.count, units=len(n)))
        display = {**prev, **{"old_" + k: r.sentence(v) for k, v in legacy.items()}}
        for name, path in chosen.items():
            text = [
                tuple(int(doc.choice[t]) for t in group[p])
                for group, p in zip(g.levels, path, strict=True)
            ]
            display[name] = r.sentence(text)
        for name, view in display.items():
            m = r.metrics(view)
            if name in chosen:
                if m["partial"] or m["broken"] or m["omitted"] or m["extended_missing"]:
                    raise ArithmeticError("Lost a token inside a whole unit")
                check = [d[t] for d, t in zip(y, chosen[name], strict=True)]
                if (
                    max(
                        abs(m[k] - q)
                        for k, q in zip(("short", "medium", "long"), check, strict=True)
                    )
                    > 1.0e-10
                ):
                    raise ArithmeticError("Reference score mismatch")
            if not name.endswith("_free") and m["lost_words"]:
                raise ArithmeticError(f"Unannounced retraction by {name}")
            totals.append(dict(**meta, method=name, **m))
        detail.append(dict(id=doc.identifier, plans={k: display[k] for k in CROSS}))
        examples.append(
            dict(
                id=doc.identifier,
                targets=test["targets"],
                texts={k: [r.view(j, u).text for j, u in enumerate(display[k])] for k in COSINE},
            )
        )
        if i % 24 == 0:
            print(part, i, len(display), len(r.cache), round(clock() - begin, 3), flush=True)
    name = "alignment_" + ("pilot" if pilot else part.removeprefix("ladder_"))
    write(name, totals)
    write(name + "_grid", grid)
    write(name + "_cases", clocks)
    if not pilot:
        assert len(detail) == len(held)
        (RESULTS / f"{name}_ranges.json.zst").write_bytes(
            zstd.ZstdCompressor(level=7).compress(orjson.dumps(detail))
        )
        (ROOT / f"text-{part}.json").write_bytes(orjson.dumps(examples))
    print(part, len(detail), round(clock() - begin, 3), flush=True)


def run(phase):
    models = (
        orjson.loads(PICK.read_bytes()),
        Predictor(),
        orjson.loads(SETTINGS.read_bytes()),
        orjson.loads(CHOICE.read_bytes()),
        Writer(),
        orjson.loads(OLD.read_bytes()),
    )
    for p in VALID[:1] if phase == "pilot" else parts():
        audit(p, models, phase == "pilot")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["pilot", "test"])
    run(p.parse_args().phase)

"""Freeze independent and nested progressive displays from complete and additive forecasts."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .oregano import ARMS, K
from .oregano_place import ORDERS, Page, audit, included, pack, pin
from .oregano_rewards import FORMS, PRIORS, Crops, Rewards, priors

GUARDS = ("wide", "wide", "cue", "wide")
CONDITIONS = ("pinned", "unpinned", "cue", "one")
LIMITS = (3, 3, 3, 1)
MAPS = tuple(
    f"{k}_{j}{post}"
    for k in PRIORS
    for j in FORMS
    for post in (("", "_mixed") if j != "parent" else ("",))
) + ("earlier",)
PATHS = tuple(f"{m}_{o}" for m in MAPS for o in ORDERS)
SCORING = ("whole", "single", "upper")
BASIS = ("parent", "rank", "limited")
SELECT = tuple((a, b, c) for a in SCORING for b in BASIS for c in ("nested", "free"))
PICKS = tuple("select_" + "_".join(q) for q in SELECT)
MENU = (*PATHS, *PICKS)
NAMES = tuple(f"{m}_{k}_{name}" for m in ARMS for k in CONDITIONS for name in MENU)
PRIMARY = NAMES.index("structured_pinned_select_whole_parent_nested")
CONTROL = NAMES.index("direct_pinned_select_whole_parent_nested")
UNIFORM = np.array([not x.endswith("_free") for x in MENU])
ONLY_RANK = np.array([x.startswith("rank_") or "_limited_" in x for x in MENU])
FIELDS = ("present", "pinned", "failed", "atoms", "distinct", "candidates")


def eligibility():
    direct = []
    nested = []
    limited = []
    for arm in ARMS:
        for i in range(len(CONDITIONS)):
            for j, name in enumerate(MENU):
                direct.append(
                    arm == "direct" or not name.startswith("select_whole_") or not UNIFORM[j]
                )
                nested.append(UNIFORM[j] and GUARDS[i] == "wide")
                limited.append(bool(ONLY_RANK[j]))
    return np.array(direct), np.array(nested), np.array(limited)


def winner(z, mask):
    """First maximize the total, then the short, then the middle, finally the earliest path."""
    check(z.shape == (len(mask), 3) and np.isfinite(z).all())
    ids = np.flatnonzero(mask)
    a = z[ids]
    return int(ids[np.lexsort((ids, -a[:, 1], -a[:, 0], -a.sum(1)))[0]])


def select(values):
    check(values.shape == (3, 2, len(PATHS), 3))
    out = []
    for name, prior, order in SELECT:
        z = values[SCORING.index(name), int(prior == "parent")]
        ok = UNIFORM[: len(PATHS)] == (order == "nested")
        if prior == "limited":
            ok &= ONLY_RANK[: len(PATHS)]
        out.append(winner(z, ok))
    return np.asarray(out, "u1")


def assemble(runs, chosen):
    check(runs.shape == (len(PATHS), 3, 3, 2) and chosen.shape == (len(SELECT),))
    check((chosen >= 0).all() and (chosen < len(PATHS)).all())
    check((UNIFORM[chosen] == UNIFORM[len(PATHS) :]).all())
    check(ONLY_RANK[chosen[ONLY_RANK[len(PATHS) :]]].all())
    return np.concatenate([runs, runs[chosen]], axis=0)


@dataclass
class Layout:
    runs: np.ndarray
    chosen: np.ndarray
    bounds: np.ndarray
    summary: np.ndarray
    score: np.ndarray
    pointer: np.ndarray

    def presentations(self):
        return assemble(self.runs, self.chosen)


def options(pages, ids, forecast):
    """Each display is frozen before access to marks or thresholded answers."""
    check(tuple(forecast.maps) == MAPS)
    paths = []
    ceilings = []
    locks = []
    seen = {}
    guards = {}
    for i, guard in enumerate(GUARDS):
        page = pages[guard]
        limit = LIMITS[i]
        lock = pin(page.scope, forecast.unit, limit) if i != 1 else []
        locks.append(lock)
        key = guard, limit, tuple(lock)
        if key not in seen:
            seq = []
            bounds = []
            for tag, w in forecast.maps.items():
                solution, top = page.solve(page.compress(w), lock, limit)
                seq.extend(solution)
                if tag in ("rank_complete", "parent_complete"):
                    h = PRIORS.index(tag.split("_")[0])
                    bounds.append(np.asarray(top) * forecast.gradient[h].sum())
            seen[key] = pack(seq), np.stack(bounds)
        path, bound = seen[key]
        paths.append(path)
        ceilings.append(bound)
        guards[i] = page.scope
    # Compute each probability once even for shared paths and repeated displays.
    scores = forecast.evaluate(np.concatenate(paths))
    scores = scores.reshape(3, 2, len(paths), len(PATHS), 3)
    result = []
    unit = np.full((K, 2), -1, "i")
    if forecast.unit:
        unit[: len(forecast.unit)] = forecast.unit
    for i, runs in enumerate(paths):
        score = scores[:, :, i]
        choice = select(score)
        all_paths = assemble(runs, choice)
        lock = locks[i]
        check((score[2] <= ceilings[i][:, None, :] + 1e-9).all())
        if GUARDS[i] == "wide":
            check((ceilings[i] <= ceilings[1] + 1e-9).all())
        for h, name in enumerate(PRIORS):
            j = PATHS.index(name + "_complete_free")
            check(np.allclose(score[2, h, j], ceilings[i][h], rtol=0.0, atol=1e-9))
        required = [(lock, np.arange(len(all_paths)))] if lock else []
        _, pieces, _ = audit(all_paths, ids, guards[i], UNIFORM, required)
        check((pieces <= LIMITS[i]).all())
        if lock:
            check(included(all_paths, forecast.unit).all())
        present = bool(forecast.unit)
        summary = np.array(
            [
                present,
                bool(lock),
                present and not lock and i != 1,
                len(pages[GUARDS[i]].cuts) - 1,
                len(np.unique(runs.reshape(-1, 6), axis=0)),
                len(paths[i]),
            ],
            "i",
        )
        # Six probabilities of interest on the exact same chosen nested displays.
        report = np.concatenate(
            [score[:, :, choice], score[:, :, [PATHS.index("parent_complete_free")]]], axis=2
        )
        result.append(Layout(runs, choice, ceilings[i], summary, report, unit.copy()))
    return result


def display(pair, entries):
    a, b = pair
    check((a.shard, a.j, a.s["question"]) == (b.shard, b.j, b.s["question"]))
    for tag in ("ids", "bits", "chosen", "a", "b"):
        check(np.array_equal(getattr(a, tag), getattr(b, tag)))
    for tag in ("ptr", "data", "sizes"):
        check(np.array_equal(a.info[tag], b.info[tag]))
    source = Crops.from_reader(a)
    initial = priors(a, entries)
    pages = {k: Page(a.bits, k) for k in dict.fromkeys(GUARDS)}
    return [options(pages, p.ids, Rewards.load(source, p, initial)) for p in pair]

"""Use identical observation, mass, optimization and ranking rules after changing legal cuts."""

import numpy as np

from .guten import check
from .native import extension
from .nutmeg import BASE, PRIMARY, RULES
from .oregano import ARMS, K
from .oregano_display import CONDITIONS, MAPS, MENU, PATHS, UNIFORM, assemble, select
from .oregano_place import Page, audit, pack, pin
from .oregano_rewards import PRIORS, Crops, Rewards, priors

NAMES = tuple(f"nutmeg_{a}_{k}_{m}" for a in ARMS for k in RULES for m in MENU)
SELECTOR = "select_whole_parent_nested"
CHOICE = MENU.index(SELECTOR)
FOCUS = NAMES.index(f"nutmeg_structured_{RULES[PRIMARY]}_{SELECTOR}")
OLD = np.asarray([CONDITIONS.index("cue"), CONDITIONS.index("pinned")])
DIRECT = np.asarray(
    [
        a == "direct" or not m.startswith("select_whole_") or not u
        for a in ARMS
        for _ in RULES
        for m, u in zip(MENU, UNIFORM, strict=True)
    ]
)
NESTED = np.tile(UNIFORM, len(ARMS) * len(RULES))
INDEX = np.arange(len(NAMES)).reshape(len(ARMS), len(RULES), len(MENU))
LABELS = ("rank_full", "parent_full", "rank_single", "parent_single", "rank_upper", "parent_upper")


class Physical(Page):
    def __init__(self, scope):
        self.scope = scope
        self.n = len(scope.valid) - 1
        self.cuts = np.flatnonzero(scope.valid).astype("i")
        self.room = [(0, self.n)] if self.n else []
        self.solver = extension("oregano_place").Planner(self.cuts.tolist())
        self.filler = extension("fennel").Page(self.cuts.tolist())


def pages(guards):
    pool = {}
    ids = []
    for g in guards:
        b = g.valid.tobytes()
        if b not in pool:
            pool[b] = Physical(g)
        ids.append(pool[b])
    return ids


def layouts(worlds, forecast, ids):
    check(tuple(forecast.maps) == MAPS)
    sets = []
    unique = {}
    locks = []
    for page in worlds:
        lock = pin(page.scope, forecast.unit)
        locks.append(lock)
        if page not in unique:
            outcomes = []
            for w in forecast.maps.values():
                paths, _ = page.solve(page.compress(w), lock, 3)
                outcomes.extend(paths)
            unique[page] = pack(outcomes)
        sets.append(unique[page])
    z = forecast.evaluate(np.concatenate(sets)).reshape(3, 2, len(sets), len(PATHS), 3)
    records = []
    for i, base in enumerate(sets):
        e = z[:, :, i]
        chosen = select(e)
        x = assemble(base, chosen)
        audit(x, ids, worlds[i].scope, UNIFORM, [(locks[i], np.arange(len(MENU)))])
        e = np.concatenate([e, e[:, :, chosen]], axis=2)
        check(e.shape == (3, len(PRIORS), len(MENU), 3))
        records.append((x, chosen, e[:, :, CHOICE].reshape(len(LABELS), 3), bool(locks[i])))
    return tuple(np.stack(a) for a in zip(*records, strict=True))


def apply(pair, entries, structure, old, targets):
    p, q = pair
    check((p.shard, p.j, p.s["question"]) == (q.shard, q.j, q.s["question"]))
    for tag in ("ids", "bits", "chosen", "a", "b"):
        check(np.array_equal(getattr(p, tag), getattr(q, tag)))
    for tag in ("ptr", "data", "sizes"):
        check(np.array_equal(p.info[tag], q.info[tag]))
    source = Crops.from_reader(p)
    initial = priors(p, entries)
    world = pages(structure.guards)
    v = old[0].reshape(len(ARMS), len(CONDITIONS), len(MENU), 3, 3, 2)
    result = []
    for j, item in enumerate(pair):
        forecast = Rewards.load(source, item, initial)
        pointer = np.full((K, 2), -1, "i")
        if forecast.unit:
            pointer[: len(forecast.unit)] = forecast.unit
        check(np.array_equal(pointer, targets[j]))
        runs, choices, scores, locked = layouts(world, forecast, p.ids)
        check(np.array_equal(runs[:2], v[j, OLD]), "Prior screens disagree")
        check(np.array_equal(choices[:2], old[2][j, OLD]), "Prior path indices disagree")
        check(np.array_equal(locked[:2], old[1][j, OLD, 1]))
        result.append((runs, choices, scores, locked))
    return {
        k: np.stack(y)
        for k, y in zip(
            ("runs", "choices", "scores", "locked"), zip(*result, strict=True), strict=True
        )
    }


def verify(v, n):
    shape = (n, len(ARMS), len(RULES))
    check(set(v) == {"runs", "choices", "scores", "locked"})
    check(v["runs"].shape == (*shape, len(MENU), 3, 3, 2) and v["runs"].dtype.kind == "i")
    check(v["choices"].shape == (*shape, len(MENU) - len(PATHS)))
    check((v["choices"] >= 0).all() and (v["choices"] < len(PATHS)).all())
    check(v["scores"].shape == (*shape, len(LABELS), 3) and np.isfinite(v["scores"]).all())
    check(v["locked"].shape == shape and v["locked"].dtype == bool)
    check((v["locked"][:, :, BASE, None] <= v["locked"]).all())
    check((v["scores"] >= -1e-10).all() and (v["scores"] <= 1 + 1e-10).all())
    check((v["scores"][..., :2, :] <= v["scores"][..., 4:, :] + 1e-10).all())
    return v

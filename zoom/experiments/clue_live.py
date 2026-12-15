"""Independent book requests with shared prepared assets, no per-question cache."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np

from src.clue_reader import ROLES, SUITES, Question, bank, local, predict, signal
from src.clue_text import Sections, query
from src.coincident_reader import CONTEXT
from src.data import RESULTS
from src.library_direct import Scalar, leaf_bound, retrieve
from src.library_route import posterior

from .clue_data import WIDTHS, path, table
from .clue_fit import file, read
from .clue_scores import POLICY
from .coincidence_live import MATCH as EARLIER
from .coincidence_live import WARM, Local, respond, stage
from .common import write
from .library_report import extract
from .volume_data import titles

OLD = (
    "count_original",
    "dual_original",
    "static_fast",
    "raw_copy_fast",
    "combined_direct_512_fast",
    "combined_pairs_512_fast",
    "together_direct_512_fast",
    "together_distance_512_fast",
    "together_subsets_128_fast",
    "together_subsets_512_fast",
)


def suite(plan):
    quick = {u for v in plan.values() for u in v.values()}
    for key in ("static_field", "static_joint", "context_field", "static"):
        group = plan[key]["full"].split("_")[0]
        quick.update(group + "_" + r + "_512" for r in ROLES)
    slow = {plan[k]["full"] for k in ("static", "static_joint", "context")}
    return (*OLD, *(k + "_fast" for k in sorted(quick)), *(k + "_same" for k in sorted(slow)))


class Trial(Local):
    def __init__(self, part, methods):
        super().__init__(part, {k.rsplit("_", 2)[0] for k in OLD if k not in EARLIER})
        a = clock()
        self.token = table()
        self.save("table", -1, "bekko", a, self.token.weights.nbytes)
        self.wide = []
        self.cell = []
        for j in titles(part):
            u = {}
            for width in WIDTHS:
                a = clock()
                with np.load(path(j, width)) as f:
                    u[width] = f["x"]
                self.save("projection" + str(width), j, "bekko", a, u[width].nbytes)
            a = clock()
            v = bank(Sections.read(path(j, "local")))
            self.save("atoms", j, "bekko", a, path(j, "local").stat().st_size)
            self.wide.append(u)
            self.cell.append(v)
        for key in sorted({k.rsplit("_", 2)[0] for k in methods if k not in OLD}):
            a = clock()
            self.models[key] = read(key)
            self.bounds_local[key] = leaf_bound(self.models[key])
            self.save("alternative", -1, key, a, file(key).stat().st_size)

    def serve_all(self, tag, questions):
        if tag in OLD:
            return self.priced(tag, questions)
        suite, role, limit, mode = tag.split("_")
        key = suite + "_" + role
        family, width = SUITES[suite]
        depth = int(limit)
        t0 = clock()
        p = posterior((self.dictionary.fields(questions) @ self.router.coef) * self.router.rate)
        t1 = clock()
        q = {
            "sse": self.sse.encode(questions, True),
            "gloss": self.expansion.encode(questions, True),
        }
        raw = tokens = 0
        if family in CONTEXT:
            q["raw"], length = self.net.embed(questions, 256)
            raw = len(questions)
            tokens = int(length.sum())
        q["table" + str(width)], parts = query(self.token, questions, width, local(role))
        if width == 256 and local(role) and mode == "same":
            # Match the order of normalizations in the 1024-wide training and archived replay.
            parts = query(self.token, questions, 1024, True)[1]
        t2 = clock()
        costs = 0.0
        calls = 0
        atoms = 0

        def lookup(book, rows):
            nonlocal costs, calls, atoms
            a = clock()
            calls += 1
            text = [questions[i] for i in rows]
            x = self.positions[book].request(
                text, {k: v[rows] for k, v in q.items()}, mode == "fast"
            )
            panel = Question(x, self.wide[book]).panel(suite, depth, role != "global")
            peak = None
            if local(role):
                peak = signal(self.cell[book], parts[rows], panel.ids, role)
                atoms += int(peak[0].sum())
            out = predict(panel, role, self.models[key], peak, self.origin[book])
            costs += clock() - a
            return out

        z = retrieve(p, lookup, Scalar(1.0, 0.0), self.bounds_local[key], mass=0.9)
        views = {k: z.ids[:, :k] for k in (8, 32)}
        t3 = clock()
        text = respond(views, extract(views[32], self.words), self.texts)
        t4 = clock()
        return views, dict(
            method=tag,
            n=len(questions),
            total=t4 - t0,
            gate=t1 - t0,
            queries=t2 - t1,
            search=t3 - t2,
            local=costs,
            output=t4 - t3,
            opened=int(z.opened.sum()),
            touched=int((z.touched @ self.sizes).sum()),
            calls=calls,
            bytes=len(text),
            raw=raw,
            prefix=0,
            tokens=tokens,
            digest=hashlib.sha256(text).hexdigest(),
            atoms=atoms,
        )


def execute(phase):
    config = json.loads(POLICY.read_bytes())
    methods = suite(config)
    host = Trial(stage(phase), methods)
    name = "clue_live_" + phase
    write(name + "_setup", [host.setup])
    write(name + "_loads", host.storage)
    questions = host.queries if phase == "test" else host.queries[: 128 if phase == "pilot" else 9]
    for k in (
        "static_fast",
        "count_original",
        "raw_copy_fast",
        "combined_pairs_512_fast",
        "together_direct_512_fast",
        config["static_joint"]["full"] + "_fast",
        config["context"]["full"] + "_fast",
    ):
        host.serve_all(k, list(WARM))
    rng = np.random.default_rng(2164880)
    outputs = {}
    charges = []
    for lo in range(0, len(questions), 128):
        ask = questions[lo : lo + 128]
        for ordinal, k in enumerate(rng.permutation(methods).tolist()):
            views, c = host.serve_all(k, ask)
            c.setdefault("atoms", 0)
            charges.append(dict(offset=lo, position=ordinal, **c))
            for level in views:
                outputs.setdefault(k + "_" + str(level), []).append(views[level])
            print(lo, k, round(c["total"], 3), c["tokens"], flush=True)
        write(name + "_blocks", charges)
    np.savez_compressed(
        RESULTS / (name + "_predictions.npz"), **{k: np.vstack(a) for k, a in outputs.items()}
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("smoke", "pilot", "test")
        execute(job)

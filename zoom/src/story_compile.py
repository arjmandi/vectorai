"""Encode a volume once. Inference has no access to book summaries or reference labels."""

import json
from time import perf_counter

import numpy as np
from catboost import CatBoostRegressor

from .atlas import Atlas, digest
from .data import OUT, ROOT
from .story_field import compile_story, credit
from .story_order import schedule
from .story_signals import signals
from .story_text import Edition

MIX = [(0.3, 0.5, 0.2), (0.6, 0.15, 0.25), (0.1, 0.15, 0.75)]


def alice():
    entries = json.loads((ROOT.parent / "bookfield/data/alice.json").read_bytes())
    pieces = []
    pos = 0
    chapters = []
    for c in entries:
        s = "\n\n".join(c["paragraphs"])
        end = pos + len(s.split())
        pieces.append(s)
        chapters.append((pos, end, c["title"]))
        pos = end
    return "\n\n".join(pieces), chapters, "Alice’s Adventures in Wonderland"


class Compiler:
    def __init__(self, mode="order", promise=False, supplied_only=False):
        self.supplied_only = supplied_only
        self.promise = promise
        if mode not in ("order", "combined", "direct", "source"):
            raise ValueError("Check story policy")
        self.mode = mode
        if mode == "source":
            self.bytes = 0
            return
        self.cfg = json.loads((OUT / "story.json").read_bytes())[mode]["cfg"]
        assert self.cfg["arm"] == "flow"
        self.model = []
        self.bytes = (OUT / "story.json").stat().st_size
        for axis in ("book", "chapter"):
            file = OUT / f"story_flow_{axis}.cbm"
            scale = file.with_suffix(".npy")
            self.bytes += file.stat().st_size + scale.stat().st_size
            self.model.append((CatBoostRegressor().load_model(str(file)), np.load(scale)))

    def encode(self, text, chapters=(), title="", audit=None):
        t = perf_counter()
        if not all(len(c) in (2, 3) for c in chapters):
            raise ValueError("Expected chapters with an optional label")
        ed = Edition.parse(text, [pair[:2] for pair in chapters])
        sections = []
        j = 0
        for i, (_, end, known) in enumerate(ed.ranges):
            if known:
                row = chapters[j]
                j += 1
                name = row[2] if len(row) == 3 else f"Chapter {j}"
            else:
                name = f"Section {i + 1}" if chapters else title or "Complete text"
            sections.append([name, end, known])
        t1 = perf_counter()
        if self.mode == "source":
            from .source_book import rates

            pred, adj, residual, steps = rates(ed)
            t2 = t3 = perf_counter()
            tree = compile_story(ed.costs, ed.section, adj, pred)
            if audit is not None:
                audit.update(iterations=steps)
        else:
            raw = signals(ed)
            t2 = perf_counter()
            z = np.column_stack([raw["local"], raw["extra"]])
            pred = np.column_stack([m.predict(z, thread_count=1) * s for m, s in self.model])
            t3 = perf_counter()
            cfg = self.cfg
            residual = raw["residual"]
            score = credit(pred, topic=cfg["topic"], weight=MIX[cfg["blend"]])
            tree = compile_story(
                ed.costs,
                ed.section,
                raw["adj"],
                score,
                **{k: cfg[k] for k in ("breadth", "spread", "cohere", "tau", "size", "penalty")},
            )
        t4 = perf_counter()
        if self.promise:
            from .story_promise import blueprint

            order, _ = blueprint(
                tree, ed.section, guard=[v[2] for v in sections] if self.supplied_only else None
            )
        else:
            order = schedule(ed.costs, tree.rate, ed.section)
        t5 = perf_counter()
        item = Atlas(
            text,
            title,
            digest(text.encode()),
            sections,
            ed.costs.tolist(),
            order.ranks().tolist(),
            tree.rate.tolist(),
            "story-1/"
            + self.mode
            + ("/promise" if self.promise else "")
            + ("/supplied" if self.supplied_only else ""),
        )
        if audit is not None:
            audit.update(
                parse=t1 - t,
                features=t2 - t1,
                model=t3 - t2,
                field=t4 - t3,
                merge=t5 - t4,
                validate=perf_counter() - t5,
                last_bound=residual,
                forecast=pred,
            )
        return item

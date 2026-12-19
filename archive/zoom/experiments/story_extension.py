"""Measure how much coherent packing gains and costs relative to the price curve."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.story_field import Path, credit
from src.story_order import schedule
from src.story_upper import Utility

from .common import write
from .story_data import HOME, ids
from .story_eval import QUALITY, configs, measurements, summary
from .story_select import BLEND, LIMITS, Story

PRIMARY = ["arranged", "arranged_both", "arranged_special"]


def choices():
    control = configs()
    return {
        tag: dict(
            cfg=control[origin]["cfg"],
            how=("separate" if tag == "arranged_special" else "arranged"),
        )
        for tag, origin in [
            ("arranged", "order"),
            ("arranged_both", "combined"),
            ("arranged_direct", "direct"),
            ("arranged_local", "local"),
            ("arranged_special", "special"),
            ("arranged_no_bonus", "removed_bonus"),
            ("arranged_no_flow", "replaced_features"),
        ]
    }


class Reading(Story):
    def paths(self, cfg, how, audit=False):
        root = self.field(cfg)
        parent_cost = root.costs
        extra = None
        if how == "separate":
            extra = credit(self.pred[cfg["arm"]], topic=1.0, weight=BLEND[cfg["blend"]])
            extra = np.maximum(0.00001, extra - cfg["penalty"] / self.cost)
        order = schedule(
            parent_cost,
            root.rate,
            self.ed.section,
            book=LIMITS["book"],
            local=LIMITS["chapter"],
            local_rate=extra,
        )
        self.ranks = ranks = order.ranks()
        answer = []
        self.gaps = []
        at = Utility(root)
        for k, (a, b) in enumerate(self.ranges):
            axis = "chapter" if k else "book"
            ref = root.path(a, b)
            q = Path.from_rate(self.cost, -ranks, a, b)
            request = []
            for j, cap in enumerate(LIMITS[axis]):
                ids = np.sort(q.cut(cap)[1])
                assert self.cost[ids].sum() <= cap
                value = at(ids)
                base, upper = ref.bounds(cap)
                if value > upper + 1e-7:
                    raise ArithmeticError("Capacity certificate failed")
                self.gaps.append(
                    dict(
                        book=self.bid,
                        axis=axis,
                        branch=k,
                        slot=j,
                        price_value=base,
                        earned=value,
                        bound=upper,
                        gap=(upper - value) / upper if upper else 0.0,
                        original_gap=(upper - base) / upper if upper else 0.0,
                    )
                )
                if audit and k:
                    inherited = [v for v in answer[0][j] if a <= v < b]
                    assert sorted(q.order[: len(inherited)]) == inherited
                    assert set(ids) <= set(inherited) or set(inherited) <= set(ids)
                request.append(ids.tolist())
            answer.append(request)
        self.latest = answer
        return answer


def compute(split):
    rows = []
    times = []
    checks = []
    t = time.perf_counter()
    for k, bid in enumerate(ids(split)):
        story = Reading(split, bid)
        cache = {}
        file = HOME / f"{split}-{bid}-views.json"
        pages = json.loads(file.read_bytes())
        for method, opt in choices().items():
            records, timing = measurements(story, opt, cache, pages, split, method)
            if method in PRIMARY or method in ["arranged_direct", "arranged_no_flow"]:
                pages[method] = [
                    [cache[i, tuple(v)][-1] for v in path] for i, path in enumerate(story.latest)
                ]
            rows.extend(records)
            times.append(timing)
            checks.extend(dict(method=method, **v) for v in story.gaps)
        file.write_text(json.dumps(pages, ensure_ascii=False))
        print(split, k, bid, len(story.ranges), round(time.perf_counter() - t, 1), flush=True)
    prefix = "story_" + split
    root = prefix + "_extra"
    write(root + "_time", times)
    x = pd.DataFrame.from_records(rows)
    x["book"] = x["book"].astype(int)
    x.to_csv(RESULTS / (root + "_views.csv"), index=False)
    y = pd.concat([pd.read_csv(RESULTS / (prefix + "_views.csv")), x], ignore_index=True)
    summary(y, QUALITY, PRIMARY, root)
    summary(
        y[y.axis == "chapter"],
        ["inherited", "conflict", "extra", "overflow"],
        PRIMARY,
        root + "_chapter",
    )
    checks = pd.DataFrame.from_records(checks)
    summary(
        checks, ["gap", "original_gap", "price_value", "earned", "bound"], PRIMARY, root + "_bounds"
    )
    m = pd.read_csv(RESULTS / (root + ".csv"))
    focus = [
        "lead",
        "direct",
        "special",
        "order",
        "free",
        "mmr",
        "central",
        "field_fill",
        *choices(),
    ]
    print(
        m[(m.slot == -1) & m.method.isin(focus)]
        .pivot(index="method", columns="axis", values=["rougeL", "words", "content"])
        .round(6),
        flush=True,
    )


if __name__ == "__main__":
    for panel in sys.argv[1:]:
        compute(panel)

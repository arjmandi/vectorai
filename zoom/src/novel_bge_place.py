"""Assign equal WordPiece budgets and fixed word schedules before opening any labels."""

from dataclasses import dataclass

import numpy as np

from .novel_control_data import CHUNK, TOP, check, stamp
from .novel_control_place import ARCHIVE, EXTERNAL, Display, archived, build, flat_blocks

STAGES = (*ARCHIVE, *EXTERNAL)


@dataclass(frozen=True)
class Placement:
    stage: str
    record: Display
    price: np.ndarray
    chosen: np.ndarray
    boundary: int

    @property
    def signature(self):
        return stamp(
            dict(
                stage=self.stage,
                placements=self.record.digest(),
                price=self.price,
                chosen=self.chosen,
                ties=self.boundary,
            )
        )


def placements(doc, signals, scores):
    n = len(doc.queries) // 2
    for stage in ARCHIVE:
        g = archived(signals, doc.words, stage, scores["paragraphs"])
        yield Placement(stage, g, doc.words, np.empty((n, 0), dtype="i"), 0)
    price = np.diff(doc.positions)
    for stage in EXTERNAL:
        ids, limits, ties = flat_blocks(scores["blocks"][stage], doc.blocks)
        check(np.array_equal(limits[:, 0], np.diff(doc.blocks)[ids].sum(1)))
        g = build(signals, price, limits, scores["paragraphs"])
        yield Placement(stage, g, price, ids.astype("i"), ties)


def layout(doc, v):
    word = v.stage in ARCHIVE
    record = v.record
    n, levels = record.limits.shape
    check(n * 2 == len(doc.queries) and len(record.labels) == 208)
    check(word or (levels == 1 and v.chosen.shape == (n, TOP)))
    return dict(
        book=doc.book,
        schedule=v.stage,
        questions=n,
        levels=levels,
        paragraph_policies=len(record.labels),
        paragraph_displays=n * levels * len(record.labels),
        block_displays=0 if word else n,
        total_allowance=int(record.limits.sum()),
        min_cap=int(record.limits.min()),
        max_cap=int(record.limits.max()),
        final_block=0 if word else int((v.chosen[:, -1] == len(doc.blocks) - 2).sum()),
        smaller=0 if word else int((record.limits < TOP * CHUNK).sum()),
        boundary=v.boundary,
        signature=v.signature,
    )

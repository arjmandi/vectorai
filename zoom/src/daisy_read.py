"""Read the same scored input addresses through the ordinary and conditional policies."""

import csv
from dataclasses import dataclass

import numpy as np

from .clover import Observations
from .daisy import file, source
from .petal import check
from .petal_store import commit, response, signature
from .tulip import ROOT
from .velocity_store import check_seals

CAP = 768
EXPANSION = 2048
CHUNK = 256


def table(tag):
    with (ROOT / "results" / ("daisy_" + tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def stamp():
    return signature(
        [
            "PETAL-CORE",
            "PETAL-CHECKS",
            "PETAL-LAYOUT-CODE",
            "PETAL-STORE",
            "DAISY-PLAN",
            "DAISY-PILOT-PLAN",
            "DAISY-PILOT-CODE",
            "DAISY-PILOT",
            "DAISY-DEVICE-PLAN",
            "DAISY-INPUT-CODE",
            "DAISY-INPUTS",
            "DAISY-READ-CODE",
        ]
    )


@dataclass(frozen=True)
class Block:
    part: str
    start: int
    stop: int
    sha: str
    setup: str

    @property
    def output(self):
        return file(self.part, "scores", self.start)

    @property
    def shape(self):
        return (self.stop - self.start, 36, 3)

    def inputs(self, runtime):
        return dict(
            stamp=self.setup,
            source=self.sha,
            part=self.part,
            start=self.start,
            stop=self.stop,
            runtime=runtime,
        )

    def verify(self, r):
        check(
            r["part"] == self.part and int(r["start"]) == self.start and int(r["stop"]) == self.stop
        )
        check(r["context"] == commit(self.inputs(r["runtime"])))
        check(int(r["prompts"]) == self.shape[0] and int(r["checks"]) > 0)
        check(int(r["changed"]) == 0 and float(r["max_all"]) == 0.0, "Diagnose arithmetic change")
        check(0 < int(r["physical"]) <= int(r["logical"]) <= int(r["attention"]))
        return response(self.output, r, self.shape)


def segments(r, setup):
    m = int(r["prompts"])
    check(m > 0)
    return [Block(r["part"], j, min(j + CHUNK, m), r["sha"], setup) for j in range(0, m, CHUNK)]


def inventory(part):
    identifier = stamp()
    (r,) = [s for s in table("inputs") if s["part"] == part]
    return source(part, r), segments(r, identifier)


def restore(data, chunks, report):
    arrays = []
    for block, r in zip(chunks, report, strict=True):
        check(int(data["ptr"][block.stop] - data["ptr"][block.start]) == int(r["logical"]))
        arrays.append(block.verify(r))
    return Observations("daisy", data["lookup"], data["words"], np.concatenate(arrays)).verify()


def observations(part):
    check_seals("DAISY-" + part.upper() + "-READ")
    return restore(*inventory(part), table(part + "_read"))

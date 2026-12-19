import copy
from dataclasses import dataclass

import numpy as np
import pytest

from experiments.elm_grade import cases, charges_for, totals
from src.elm import BASES
from src.elm_store import audit, load, methods, paths, records, save, save_table, sequence
from src.folio_data import digest, pack


@dataclass
class Tiny:
    number = 3
    name = "train-003"

    def prefix(self):
        return list(range(119))

    def tails(self):
        return [list(range(60 + i)) for i in range(13)]

    @property
    def doc(self):
        return digest(pack(self.prefix()))

    @property
    def questions(self):
        return digest(pack(self.tails()))


def sample(live=True):
    a = Tiny()
    names = [*BASES, "tail_12_12_freeze"] if live else ["vote28", "tail_12_12_freeze"]
    phase = "transfer" if live else "confirm"
    n = len(a.tails())
    depths, plan = sequence(phase, a.number, n, names)
    build = [dict(seconds=2 * d, bytes=4096 * 119 * d, layers=d) for d in depths]
    calls = []
    for i, j, slot, k in plan:
        pos = None if k in BASES else [list(range(len(t) - 12, len(t))) for t in a.tails()[i:j]]
        calls.append(
            dict(
                start=i,
                end=j,
                slot=slot,
                method=k,
                seconds=1.5 if live else None,
                positions=pos,
                answer=[e % 4 for e in range(i, j)],
            )
        )
    x = dict(
        article=a.name,
        phase=phase,
        document=a.doc,
        questions=a.questions,
        build=build,
        header=digest(pack(build)),
        common=119 * 2048 * (sum(depths) - max(depths)),
        peak=1,
        readout=0.0,
        launch=1.0,
        work=2.0,
        extra=1.0 if live else 0.0,
        verify=1.0,
        siblings=names if live else [],
        calls=calls,
    )
    return phase, a, names, x


@pytest.mark.parametrize("live", [False, True])
def test_evidence(tmp_path, live):
    phase, a, names, x = sample(live)
    streams, c = audit(phase, a, names, x)
    assert c["choices"] == len(names) * 13
    assert c["calls"] == 2 * len(names) and c["active"] == 13 * 12
    assert len(methods("screen")) == 121
    assert sequence(phase, a.number, 1, names)[0] == sequence(phase, a.number, 13, names)[0]
    save(phase, a, x, tmp_path)
    assert load(phase, a, tmp_path)[0] == x
    with pytest.raises(ValueError):
        save(phase, a, x, tmp_path)
    data, _ = paths(phase, a, tmp_path)
    data.write_bytes(data.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        load(phase, a, tmp_path)
    for field in ("document", "header", "common", "peak", "questions", "extra", "phase"):
        with pytest.raises((ValueError, TypeError)):
            audit(phase, a, names, {**x, field: -2})
    for key, value in (
        ("slot", 555),
        ("answer", [5] * 8),
        ("seconds", -1),
        ("end", 3),
        ("method", "other"),
    ):
        bad = copy.deepcopy(x)
        bad["calls"][0][key] = value
        with pytest.raises(ValueError):
            audit(phase, a, names, bad)
    bad = copy.deepcopy(x)
    next(v for v in bad["calls"] if v["positions"])["positions"][0][0] = 0
    with pytest.raises(ValueError):
        audit(phase, a, names, bad)
    save_table("test", [c], folder=tmp_path)
    save_table("test", [c], True, folder=tmp_path)
    assert int(records("test", tmp_path)[0]["active"]) == 13 * 12
    with pytest.raises(ValueError):
        save_table("test", [{**c, "active": 0}], folder=tmp_path)


@pytest.mark.parametrize("live", [False, True])
def test_grading_views(live):
    from test_vantage import voter

    phase, a, names, x = sample(live)
    streams, c = audit(phase, a, names, x)
    y = np.arange(c["n"]) % 4
    hard = y == 1
    streams[names[-1]][1] = 0
    cost = charges_for(names, voter().gates)
    rows = list(cases(phase, a, x, streams, y, hard, "tiny", cost, dict(vote="vote28")))
    summary = totals(rows, names)
    assert summary[-1]["hard"] == 2 and summary[-1]["correct"] == 12
    assert summary[-1]["vote_lost"] == summary[-1]["vote_hard_lost"] == 1
    assert summary[-1]["vote_same"] == 12
    assert summary[-1]["reader"] == (3.0 if live else 0)
    assert summary[-1]["writer"] == (56.0 if live else 0)

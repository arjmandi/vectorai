"""A cheaper per-source program must be charged for evaluating every competitor."""

import copy

import pytest
from feed_report import COMPETITIONS, METRICS, calculate
from feed_verify import check
from feed_wire import DIRECT, FIELDS, PROGRAMS


def fixture():
    docs = []
    reads = []
    for i in range(20):
        d = dict(i=i // 4, version=i % 4, records={}, expanded="digest", target="target")
        y = dict(i=i // 4, version=i % 4, outcomes={}, expanded="digest", target="target")
        for g in PROGRAMS:
            n = 405 if g in FIELDS else 400 if g == DIRECT[i % 2] else 416
            if g == FIELDS[i % 2]:
                n = 402
            rate = dict(
                header=12,
                regions=250,
                interval=8 * (n - 262),
                extra=1840,
                signs=1840,
                exact_bits=8 * (n - 262) - 2,
                spare=0.5,
                calls=8,
                prefix=0,
            )
            d["records"][g] = dict(rate=rate, bytes=n, seconds=1.0, sha256="record")
            y["outcomes"][g] = dict(
                info=dict(rate),
                exact=1,
                sha256="record",
                expanded="digest",
                state="target",
                decode_s=1.0,
                lift_s=0.1,
                wall_s=1.5,
                peak=32,
            )
        check(d, y)
        docs.append(d)
        reads.append(y)
    return docs, reads


def test_select():
    docs, reads = fixture()
    rows, summary, tests = calculate(docs, reads)
    assert len(tests) == len(COMPETITIONS) * len(METRICS)
    direct = next(x for x in summary if x["method"] == "direct_choice")
    assert direct["cap"] == 400 and direct["write_s"] == 20 * len(DIRECT)
    assert direct["states"] == 20
    assert len(rows) == len(summary) * 20
    trial = next(x for x in tests if x["metric"] == "cap" and x["menu"] == "both_select")
    assert trial["gain"] == trial["lo"] == trial["hi"] == -2.0
    with pytest.raises(ValueError):
        calculate(docs[:-1], reads)
    for k in ("expanded", "state", "sha256"):
        bad = copy.deepcopy(reads[0])
        bad["outcomes"]["single"][k] = "changed"
        with pytest.raises(ValueError):
            check(docs[0], bad)
    bad = copy.deepcopy(reads[0])
    bad["outcomes"]["prior"]["info"]["calls"] += 1
    with pytest.raises(ValueError):
        check(docs[0], bad)

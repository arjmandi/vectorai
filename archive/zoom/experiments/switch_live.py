"""Fresh service and, only later, coverage checks. Never open a reference answer."""

import sys
import tempfile
from pathlib import Path

import numpy as np

from src import cashew_queue, pecan_complete
from src.cashew import load
from src.cashew_audit import inspect, serial
from src.cherry import bid
from src.guten import check
from src.switch import BUDGET, HOME, archive, key, order, packet, parameters, publish
from src.velocity_store import check_seals

from .common import tokens


def deliver(m, s, docs, asks):
    import mlx.core as mx

    from src.cashew_record import Assets, create
    from src.queue_live import now

    from .cashew_pilot import SEALS
    from .maple_check import model
    from .sumac_pairs import reader

    check_seals(*SEALS, "SUMAC-" + m.upper() + "-TRAINED")
    mx.set_cache_limit(160 * 1024**2)
    a = now()
    assets = Assets.load(model, reader, m)
    assets.calibration = parameters(m)
    check(assets.sumac.mode == m)
    warm = now() - a
    with tempfile.TemporaryDirectory(dir=HOME) as root:
        start = now()
        record, setup = create(Path(root) / "index", assets.nets, docs)
        built = now()
        result = cashew_queue.service(record, assets, asks, tokens, BUDGET, s)
        end = now()
        # The answer strings and exact address checks are complete before the audit starts.
        z = result.trace()
        details = inspect(z, docs, asks, tokens, BUDGET)
        check(serial(result) == details["reads"] == BUDGET)
        check(np.array_equal(z["offers"], bid(z["score"])[cashew_queue.permutation(len(asks), s)]))
        clock = dict(
            assets=warm,
            **setup,
            **result.metrics,
            outer_setup=built - start,
            outer_service=end - built,
            outer=end - start,
            peak=mx.get_peak_memory(),
        )
        check(clock["outer"] >= clock["setup"] + clock["service"])
        return z, details, clock


def complete(m, s, docs, asks):
    from .pecan_live import complete as fill

    check_seals("SWITCH-SERVED", "PECAN-GROUPS", "PECAN-LIVE-CORE", "PECAN-LIVE-CODE")
    z = packet(m, s)
    inspect(z, docs, asks, tokens, BUDGET)
    draws = pecan_complete.panel(pecan_complete.groups(asks), BUDGET)
    # This reconstructs the common searcher. It resumes the already sealed bids
    # and makes only full purchases, with no second compact model calls.
    e, clock = fill(z, draws, docs, asks)
    details = pecan_complete.certify(z, e, draws)
    check(details["extra"] == clock["calls"] and details["extra_tokens"] == clock["pieces"])
    for i, j in zip(e["asked"], e["ranked"], strict=True):
        page = docs[z["ids"][i, j]]
        a, c = e["raw"][i, j, :2].astype(int)
        check(0 <= a < c <= len(page) and page[a:c] == page[a:c].strip())
        check(bool(tokens(page[a:c])) == e["nonempty"][i, j])
    return e, details, clock


def run(stage, rep, k):
    check_seals("SWITCH-PLAN", "SWITCH-LIVE", "SWITCH-FIT", "SWITCH-CALIBRATION")
    check(stage in ("audit", "service") and 0 <= k < 6)
    m, s = order(rep)[k]
    docs, asks = load("check")
    f = deliver if stage == "service" else complete
    data, details, clock = f(m, s, docs, asks)
    stem = stage + "_" + key(m, s)
    h = archive(stem, data, rep == 1)
    publish(stem, [dict(mode=m, shuffle=s, **details, sha=h)], rep == 1)
    row = dict(mode=m, shuffle=s, stage=stage, rep=rep, slot=k, **clock, sha=h)
    publish(stem + "_clock" + str(rep), [row], True)
    print(stem, rep, k, details, clock["outer"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

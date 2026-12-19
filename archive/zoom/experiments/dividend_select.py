"""Choose opening prices on the design set only. Compare every selected trace to a lazy replay."""

import json
from time import perf_counter as clock

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.beacon_stats import QUALITY
from src.data import OUT, squad
from src.dividend import RULES, address, loss, risk, separate
from src.dividend_grade import calibration, replace_quote
from src.dividend_policy import FAMILIES, OPENINGS, PRIMARY, label, plan
from src.overtake import BONUS, FEES, PREMIUMS, PRICES
from src.overtake_grid import Paths
from src.rescue_policy import TAGS
from src.tilt import weights
from src.tilt_grid import grades
from src.velocity_store import check_seals
from src.verdict_grade import Answers

from .common import write
from .dividend_data import inputs
from .dividend_estimate import models, setup
from .nearby_data import subset
from .overtake_select import law
from .rescue_select import options, prefer

PATH = OUT / "dividend-settings.json"


def choose(family, rows):
    winners = {}
    for tag in TAGS:
        group = [r for r in rows if r["tag"] == tag]
        require(len(group) == len(PREMIUMS) * len(BONUS), "Incomplete design")
        winners[tag] = min(group, key=prefer)
    default = next(t for t in TAGS if winners[t]["met"])
    out = []
    for tag in TAGS:
        selected = tag if winners[tag]["met"] else default
        r = winners[selected].copy()
        r.update(
            name=label(*family, tag),
            selected=selected,
            tag=tag,
            fallback=int(tag != selected),
            opening=FEES[r["start"]],
            price=PRICES[r["step"]],
            bonus=BONUS[r["tilt"]],
        )
        out.append(r)
    return out


def design(reader, raw, archive, book):
    paths = Paths(reader, raw)
    grids = {(u, v, t): paths.get("trade", u, v, t) for u, v in PREMIUMS for t in range(len(BONUS))}
    candidates = {f: [] for f in FAMILIES}
    scans, checks = [], []
    setup_values = {}
    i = np.arange(book.n)
    data = squad("check")
    for q, site in OPENINGS:
        rank = address(reader.p, reader.x.leader, site)
        quote = archive.quotes.access(q)(i, rank)
        features = reader.context.inputs(i, rank, quote)
        predictions = reader.forecasts[q].predict(features)
        scored = replace_quote(book, rank, archive.label(data, rank, quote), raw)
        if q == "main":
            require(
                np.array_equal(scored.quality, book.quality)
                and np.array_equal(scored.same, book.same),
                "Old labels have moved",
            )
        keep = book.quality[i, 2 * rank]
        value = scored.quality[i, 2 * rank]
        for row in calibration(scored, rank, predictions):
            checks.append(dict(quote=q, site=site, old=keep.mean(), now=value.mean(), **row))
        outcomes = grades(scored)
        setup_values[q, site] = rank, scored, predictions, quote
        for u, v in PREMIUMS:
            w = weights(reader.locator, u, v)
            risks = {r: risk(reader.p, w, rank, loss(predictions, r)) for r in RULES}
            for t in range(len(BONUS)):
                grid = grids[u, v, t]
                events = grid.events(scored, rank, outcomes)
                for obj, estimate in risks.items():
                    setting = dict(quote=q, site=site, objective=obj, u=u, v=v, tilt=t)
                    counts, rows = options(events.metrics(estimate))
                    scans.append(dict(**setting, **counts))
                    candidates[q, site, obj].extend({**r, **setting} for r in rows)
        print("prices", q, site, round(value.mean(), 6), flush=True)
    elected = [r for f in FAMILIES for r in choose(f, candidates[f])]
    selected = plan(elected)
    checks2 = []
    for name, schedule in selected.items():
        rank, scored, predictions, forecast = setup_values[schedule.quote, schedule.site]
        policy = schedule.policy
        w = weights(reader.locator, policy.u, policy.v)
        p0 = FEES[policy.start]
        p1 = PRICES[policy.step]
        estimate = risk(reader.p, w, rank, loss(predictions, schedule.objective))
        expected = grids[policy.u, policy.v, policy.tilt].simulate(rank, estimate, p0, p1)
        endpoint = archive.quotes.access(schedule.quote)
        actual = reader.replay_selected(schedule, raw, endpoint)
        used = endpoint.rank >= 0
        below = separate(reader.p, w, rank)[0] <= p0
        require(
            np.array_equal(used, below)
            and np.array_equal(endpoint.packet[used], forecast[used])
            and np.array_equal(expected[0], actual.act.mask)
            and np.array_equal(expected[1], actual.code)
            and np.array_equal(expected[2], actual.act.trace),
            "Changed acquisition",
        )
        result = scored.table(actual.act.mask[None], actual.code[None])
        metrics = {k: float(result[k][0]) for k in ("reads", "tokens", *QUALITY)}
        checks2.append(
            dict(
                name=name,
                n=len(rank),
                called=int(used.sum()),
                free=int((actual.act.mask == 0).sum()),
                **metrics,
            )
        )
    for r, a in zip(elected, checks2[: len(elected)], strict=True):
        require(
            r["name"] == a["name"]
            and all(abs(r[k] - a[k]) < 1e-10 for k in ("reads", "tokens", *QUALITY)),
            "Selected scores did not reproduce",
        )
    require(checks2[0]["name"] == PRIMARY, "Primary changed")
    print(checks2[0], flush=True)
    return elected, scans, checks, checks2


def main():
    check_seals(
        "DIVIDEND-PLAN",
        "DIVIDEND-DESIGN",
        "DIVIDEND-FIT-PLAN",
        "DIVIDEND-FIT",
        "FEATHER-QUOTE",
        "RESCUE-SELECT",
        "RESCUE-FIT",
    )
    start = clock()
    y, raw, quality, truth, article = development("check")
    words = subset("check", y)
    archive = inputs("check", y, words)
    book = Answers.make(y, raw, quality, truth, article)
    reader = setup("check", words, y, law(), models())
    entries, scans, losses, decisions = design(reader, raw, archive, book)
    require(not PATH.exists(), "Existing price policy")
    PATH.write_text(json.dumps(entries, sort_keys=True, indent=2) + "\n")
    plan(json.loads(PATH.read_text()))
    write("dividend_selection", entries)
    write("dividend_sweep", scans)
    write("dividend_calibration", losses)
    write("dividend_design", decisions)
    print("verified", len(decisions), round(clock() - start, 3), flush=True)


if __name__ == "__main__":
    main()

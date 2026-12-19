"""Price the selective reader against the unchanged and earlier adaptive readers."""

from .beacon import require
from .beacon_stats import METRICS, interval, transforms
from .dividend_policy import PRIMARY as PREVIOUS
from .pledge import ALWAYS, CONTROL, CUTS, NAMES, PRIMARY

EARLIER = "lift_trade_3_4_0_buffer"


def agreement(local):
    for k in ("bound", CONTROL, "surplus_0"):
        for x, y in zip(local[k], local[PREVIOUS], strict=True):
            require(
                all(x[h] == y[h] for h in ("article", "panel", "n", "n_late", "n_hard", *METRICS)),
                "Exact and lazy decisions differ",
            )
    for key in NAMES:
        for x, y, z in zip(local[key], local[CONTROL], local[ALWAYS], strict=True):
            require(
                0 <= x["proposals"] <= y["proposals"] <= y["n"]
                and y["reads"] <= x["reads"] <= z["reads"] <= 8 * z["n"]
                and x["reads"] + x["proposals"] >= x["n"],
                "Impossible observation cost",
            )


def costs(section, local, totals, weight, gates):
    agreement(local)
    detail = {r["method"]: r for r in totals if r["panel"] == section}
    safe = {r["method"]: r["strong_quality"] for r in gates}
    ref = transforms(local[EARLIER], weight, ("reads",))["reads"]
    stats = {k: transforms(local[k], weight, ("reads", "proposals")) for k in NAMES}
    orig = stats[CONTROL]
    fees, effects = [], []
    for name in NAMES:
        info = detail[name]
        r = stats[name]["reads"]
        q = stats[name]["proposals"]
        a = info["n"]
        require(
            abs(r[0] - info["reads"]) < 1e-10
            and abs(q[0] * a - info["calls"]) < 1e-9
            and info["buy0"] <= detail[CONTROL]["buy0"]
            and info["calls"] == info["extra"],
            "Unbalanced charges",
        )
        saved = detail[CONTROL]["calls"] - info["calls"]
        added = int(round(a * (r[0] - orig["reads"][0])))
        full = int(round(a * (ref[0] - r[0])))
        missed = detail[CONTROL]["buy0"] - info["buy0"]
        require(0 <= missed <= added <= 8 * missed and saved >= missed, "Impossible change in work")
        entry = dict(
            panel=section,
            method=name,
            added=added,
            saved=saved,
            missed=missed,
            remaining=full,
            low=added / saved if saved else "",
            high=full / info["calls"] if info["calls"] else "",
        )
        for j in CUTS:
            price = j / 1000
            cost = r + price * q
            same = orig["reads"] + price * orig["proposals"]
            # At any proposal price at most one full read, spend on exactly the stops.
            floor = orig["reads"][0] + price * detail[CONTROL]["buy0"] / a
            require(cost[0] + 1e-10 >= floor, "Below feasible hindsight")
            fees.append(
                dict(
                    panel=section,
                    method=name,
                    price=price,
                    floor=floor,
                    cost=cost[0],
                    unchanged=same[0],
                    earlier=ref[0],
                    headroom=min(same[0], ref[0]) - cost[0],
                    quality=int(safe[name]),
                    met=int(safe[name] and min(same[0], ref[0]) > cost[0] + 1e-10),
                )
            )
            if j == 50:
                d, e = interval(same - cost), interval(ref - cost)
                effects.append(
                    dict(
                        **entry,
                        **{"original_" + k: v for k, v in d.items()},
                        **{"adaptive_" + k: v for k, v in e.items()},
                    )
                )
    require(effects[0]["method"] == PRIMARY, "Different primary")
    return fees, effects

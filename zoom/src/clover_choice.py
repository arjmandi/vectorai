"""Development winners and predeclared comparison families, kept fixed on test."""

from dataclasses import dataclass, replace

from .clover_grade import rates
from .guten import check


def choose(policies, report):
    scores = rates(report)[1:]
    check(len(policies) == scores.shape[1] and len(set(p.model for p in policies)) == 1)
    out = []

    def select(group, predicate):
        use = [j for j, t in enumerate(policies) if predicate(t)]

        def criterion(j):
            return scores[:, j, 2].mean(), scores[:, j, 2].min(), scores[:, j, 0].mean(), -j

        j = max(use, key=criterion)
        a, b, c, _ = criterion(j)
        p = policies[j]
        out.append(
            dict(
                model=p.model,
                group=group,
                n=len(use),
                index=j,
                name=p.name,
                paid=p.paid,
                available=a,
                worst=b,
                accuracy=c,
                short=scores[0, j, 2],
                medium=scores[1, j, 2],
                long=scores[2, j, 2],
            )
        )

    select("graph", lambda p: p.graph > 0)
    select("ordinary", lambda p: not p.graph)
    select("ridge", lambda p: p.kind == "ridge" and not p.graph)
    select("uncalibrated", lambda p: p.kind == "raw")
    select("overall", lambda p: True)
    if policies[0].model == "bluebell":
        select("orders", lambda p: p.family in ("neutral", "orders"))
        select("orders4", lambda p: p.family == "orders" and p.paid == 4 and not p.prior)
        select("assign4", lambda p: p.family == "assign" and p.paid == 4 and not p.prior)
        select("complement", lambda p: p.family in ("assign", "all"))
        select("directions", lambda p: p.signal in ("gate64", "gate128"))
        select("forward", lambda p: p.signal not in ("gate64", "gate128"))
        select("graph_forward", lambda p: p.signal not in ("gate64", "gate128") and p.graph > 0)
        select("ordinary_forward", lambda p: p.signal not in ("gate64", "gate128") and not p.graph)
        select(
            "order_forward",
            lambda p: p.signal not in ("gate64", "gate128") and p.family in ("orders", "neutral"),
        )
    else:
        select("directions", lambda p: p.signal in ("change", "margin"))
        select("forward", lambda p: p.signal not in ("change", "margin"))
        select("graph_forward", lambda p: p.signal not in ("change", "margin") and p.graph > 0)
        select("ordinary_forward", lambda p: p.signal not in ("change", "margin") and not p.graph)
        select("single", lambda p: p.paid == 1)
        select("paired", lambda p: p.paid == 2)
    return out


@dataclass(frozen=True)
class Trial:
    target: int
    label: str
    rivals: tuple[int, ...]


def trials(policies, choice):
    names = [p.name for p in policies]
    who = {r["group"]: int(r["index"]) for r in choice}
    check(all(names[who[r["group"]]] == r["name"] for r in choice))
    small = policies[0].model == "bluebell"
    direct = ("gate64", "gate128") if small else ("margin", "change")
    out = []

    def trial(j, label, q):
        i = who[j] if isinstance(j, str) else j
        if isinstance(q, str):
            idx = (who[q],)
        elif isinstance(q, int):
            idx = (q,)
        else:
            idx = tuple(k for k, p in enumerate(policies) if q(p) and k != i)
        check(idx and i not in idx and len(set(idx)) == len(idx))
        out.append(Trial(i, label, idx))

    for section in ("", "_forward"):
        group = "graph" + section
        selected = policies[who[group]]
        control = replace(
            selected, graph=0, name=selected.name.rsplit("_", 2)[0] + "_0_" + str(selected.setting)
        )
        trial(group, "ordinary_selected" + section, "ordinary" + section)
        trial(group, "ordinary_matched" + section, policies.index(control))
        trial(
            group,
            "ordinary_best" + section,
            lambda p, s=section: not p.graph and (not s or p.signal not in direct),
        )
        trial(
            group,
            "ordinary_price" + section,
            lambda p, s=section, b=selected.paid: (
                not p.graph and p.paid <= b and (not s or p.signal not in direct)
            ),
        )
    trial("directions", "selected_forward", "forward")
    trial("directions", "best_forward", lambda p: p.signal not in direct)
    budget = policies[who["directions"]].paid
    trial("directions", "price_forward", lambda p: p.signal not in direct and p.paid <= budget)
    trial("overall", "raw_best", lambda p: p.kind == "raw")
    trial("overall", "all_other", lambda p: True)
    if small:
        j = names.index("full_flow1")
        trial(j, "raw_neutral", names.index("full_base"))
        trial(j, "raw_best_orders", lambda p: p.kind == "raw" and p.family in ("neutral", "orders"))
        trial(
            j, "raw_four_orders", lambda p: p.kind == "raw" and p.family == "orders" and p.paid == 4
        )
        trial("assign4", "dev_orders4", "orders4")
        trial(
            "assign4", "best_orders4", lambda p: p.family in ("neutral", "orders") and p.paid <= 4
        )
        trial(
            "assign4",
            "best_four_ordinary",
            lambda p: p.family == "orders" and p.paid == 4 and not p.prior,
        )
        trial("complement", "dev_orders", "orders")
        trial("complement", "all_orders", lambda p: p.family in ("neutral", "orders"))
        budget = policies[who["complement"]].paid
        trial(
            "complement",
            "orders_price",
            lambda p: p.family in ("neutral", "orders") and p.paid <= budget,
        )
        if who["overall"] != names.index("full_base"):
            trial("overall", "raw_neutral_base", names.index("full_base"))
    else:
        j = names.index("flow1")
        trial(j, "raw_letter", names.index("letter"))
        trial(j, "raw_single", lambda p: p.kind == "raw" and p.paid == 1)
        trial(j, "raw_alternate", lambda p: p.kind == "raw")
        trial("paired", "best_single", lambda p: p.paid == 1)
        trial("paired", "dev_single", "single")
        if who["overall"] != names.index("letter"):
            trial("overall", "raw_letter_base", names.index("letter"))
    check(len({r.label for r in out}) == len(out))
    return out

"""Replay one answer at its quoted price. The other actual calls are evaluation expenses."""

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.finish import NAMES, purchase
from src.finish_contract import INTACT, PRIMARY

from .brief_grade import context

EXCERPTS = {"field", "first", "optimal", "match", "linear"}
COMPRESSOR = {"lean", "rank"}
FEES = (
    "retrieval",
    "build",
    "catalog",
    "preparation",
    "pricing",
    "controller",
    "compression",
    "option_build",
    "option_query",
    "startup",
    "warm",
    "cold",
    "shared",
    "single",
)


def csv(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def exact(stage):
    return csv(f"finish_proof_{stage}_items").query("cap == 256").set_index("item").seconds


def fees(stage, keys):
    """Report both amortized and full arrival-workload billing. No charge for gold or grading."""
    t = context(stage)
    bank = csv("fragment_write").set_index("book")
    full = csv("volume_bge").set_index("book")
    pilot = stage == "pilot"
    if pilot:
        cost = csv("finish_val_meter").set_index("book").loc[[16], ["n", "count", "field", "extra"]]
        setup = 0.0
    else:
        z = csv("finish_live_blocks")
        cost = z[z.book != 16].groupby("book")[["n", "count", "field", "extra"]].sum()
        # A conservative separate charge for the entire extra scoring stack, loaded once.
        setup = csv("finish_live_audit").setup.iloc[0]
    lean = csv("finish_lean_" + stage)
    total = csv("finish_" + stage + "_opening")
    issued = total[total.role == "field"].set_index("book")
    shared_init = csv("race_live_" + stage + "_setup").seconds.sum()
    # Charge all weights listed by the earlier service even though some are competitors.
    common = shared_init + csv("volume_reread_front_" + stage + "_setup").seconds.sum()
    result = []
    for j in sorted(keys.book.unique()):
        ret = t.loc[j]
        g = issued.loc[j]
        e = cost.loc[j]
        cpu = bank.loc[j]
        n = len(keys[keys.book == j])
        rows = lean[lean.book == j]
        if (
            e.n != ret.n
            or cpu.questions != ret.n
            or full.loc[j, "n"] != ret.n
            or g.n != n
            or rows.n.sum() != n
        ):
            raise ValueError(f"Different workload used for title {j}")
        result.append(
            dict(
                book=j,
                n=n,
                arrivals=int(ret.n),
                base_setup=common,
                extra_setup=setup,
                lean_setup=lean.setup.iloc[0],
                source_write=ret.build,
                ready=ret.warm,
                separate_write=cpu.write,
                separate_query=cpu.query + full.loc[j, "query"],
                extra_bytes=cpu.store,
                lean_seconds=rows.seconds.sum(),
                lean_calls=rows.calls.sum(),
                lean_truncated=rows.cut.sum(),
                count_price=e["count"],
                forecast_price=e["field"],
                book_load=g.load,
                field_law=g.law,
                linear_law=total[(total.role == "linear") & (total.book == j)].law.iloc[0],
            )
        )
    return pd.DataFrame(result).set_index("book")


class Ledger:
    def __init__(self, stage, answers, gen_setup):
        self.stage = stage
        self.readers = tuple(answers.role.unique())
        x = answers[answers.role == "short"].set_index("item")
        panel = csv("finish_panel")
        issued = panel[panel.book.isin(x.book)].sort_values(["book", "order"])
        self.keys = x.loc[issued.item]
        idx = self.keys.index
        self.obs = answers.set_index(["item", "role"]).sort_index()
        self.render = answers.pivot(index="item", columns="role", values="render").loc[idx]
        self.quote = answers.pivot(index="item", columns="role", values="quote").loc[idx]
        self.tokens = answers.pivot(index="item", columns="role", values="tokens").loc[idx]
        self.plans = csv(f"finish_{stage}_plans").set_index("item").loc[idx]
        self.meter = fees(stage, self.keys)
        self.rate = self.meter.loc[self.keys.book].set_axis(idx)
        self.gen_setup = gen_setup
        self.full = exact(stage).loc[idx]
        if not self.obs.index.is_unique or idx.has_duplicates or self.tokens.isna().any().any():
            raise ValueError("A reader has a missing or repeated question")

    def replay(self, name, bank, choices=None, fee=None, adaptive=False):
        if not bank or len(set(bank)) != len(bank):
            raise ValueError("Missing or repeated choice")
        idx = self.keys.index
        if adaptive:
            chosen = choices.loc[idx]
            if not set(chosen.chosen).issubset(bank) or len(chosen) != len(idx):
                raise ValueError("Selected view outside paid menu")
            roles = chosen.chosen
        else:
            if len(bank) != 1 or name != bank[0]:
                raise ValueError("Static selection requires one method")
            roles = np.repeat(name, len(idx))
        z = self.obs.loc[pd.MultiIndex.from_arrays([idx, roles])].reset_index("role").copy()
        if not z.index.equals(idx):
            raise ValueError("Misaligned billing records")
        z["method"] = name
        t, p = self.rate, self.plans
        n = len(idx)
        z["retrieval"] = t.ready / t.arrivals
        z["build"] = t.source_write / t.arrivals
        z["startup"] = (self.gen_setup + t.base_setup) / n
        z["catalog"] = 0.0
        z["preparation"] = self.render[list(bank)].sum(1)
        z["pricing"] = 0.0
        z["compression"] = 0.0
        z["controller"] = 0.0
        z["option_build"] = 0.0
        z["option_query"] = 0.0
        if adaptive:
            if not np.array_equal(z.tokens, chosen.tokens):
                raise ValueError("Selected a prompt at a different price")
            check = z.groupby(["book", "batch"]).tokens.sum()
            by = chosen.groupby(["book", "batch"])[["used", "cap"]].first()
            if not np.array_equal(check, by.used) or (check > by.cap).any():
                raise ValueError("Wrong block bill")
            z["controller"] = chosen.overhead
            # All offered strings must be priced before the answer is purchased.
            z["pricing"] = self.quote[list(bank)].sum(1)
        extra = set(bank) & EXCERPTS
        if extra or adaptive:
            z["catalog"] = t.count_price / t.arrivals
            z["startup"] += t.extra_setup / n
        if extra:
            z["preparation"] += t.book_load / t.n + p.page
            z["option_build"] = t.separate_write / t.arrivals
            z["option_query"] = t.separate_query / t.arrivals
            if extra - {"linear"}:
                z["preparation"] += t.field_law / t.n + p.menu
                # Charge the full proposed search also to the one-proposal control.
                z["preparation"] += p.match if name == "match" else p.solve
            if "linear" in extra:
                z["preparation"] += t.linear_law / t.n + p.direct_menu + p.direct_solve
            if "optimal" in extra:
                z["preparation"] += self.full + p.proof_lookup
        if set(bank) & COMPRESSOR:
            z["startup"] += t.lean_setup / n
            z["compression"] += t.lean_seconds / t.n + p.released
        if adaptive:
            if fee is None:
                z["catalog"] += t.forecast_price / t.arrivals
            else:
                z["catalog"] += p["price_" + fee]
        z["shared"] = z.seconds + z[
            ["retrieval", "catalog", "preparation", "pricing", "controller", "compression"]
        ].sum(1)
        z["warm"] = z.shared + z.option_query
        z["cold"] = z.warm + z.build + z.startup + z.option_build
        # Sensitivity: pay the entire historical retrieval workload on the retained questions.
        earlier = z.catalog if fee is None else z.catalog - p["price_" + fee]
        z["single"] = z.cold + (t.arrivals / t.n - 1) * (
            z.retrieval + z.build + earlier + z.option_build + z.option_query
        )
        if not np.isfinite(z[list(FEES)]).all().all() or z[list(FEES)].min().min() < 0:
            raise ValueError("Invalid service charges")
        return z

    def portfolios(self):
        for method in self.readers:
            yield self.replay(method, (method,))
        primary = "gpu" if self.stage == "test" else "cpu"
        prices = csv(f"finish_{self.stage}_purchase")
        for (device, policy), subset in prices.groupby(["device", "policy"]):
            if policy not in NAMES:
                raise ValueError("Unknown budget rule")
            name = policy if device == primary else device + "_" + policy
            yield self.replay(name, INTACT, subset.set_index("item"), adaptive=True)
        other = csv(f"finish_{self.stage}_decisions")
        for (bank, policy, cost), g in other.groupby(["bank", "policy", "price"]):
            name = "_".join([bank, policy, cost])
            yield self.replay(
                name,
                PRIMARY if bank == "all" else PRIMARY[:-1],
                g.set_index("item"),
                bank,
                adaptive=True,
            )

    def oracles(self):
        idx = self.keys.index
        for arms in (INTACT, PRIMARY):
            costs = self.tokens[list(arms)].to_numpy().astype("i")
            for metric in ("complete", "f1", "joint"):
                scores = self.obs[metric].unstack().loc[idx, list(arms)].to_numpy()
                take = np.zeros(len(idx), "i")
                for group in self.keys.groupby(["book", "batch"]).indices.values():
                    take[group] = purchase(scores[group], costs[group])
                names = np.array(arms)[take]
                z = self.obs.loc[pd.MultiIndex.from_arrays([idx, names])].reset_index("role").copy()
                z["method"] = f"oracle{len(arms)}_{metric}"
                if not z.index.equals(idx) or z.tokens.sum() > costs[:, 1].sum():
                    raise ValueError("Invalid oracle")
                yield z

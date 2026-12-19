"""Matched prices, complete purchase decisions and independent trajectory reads."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import invoice
from src.brush import PROBE
from src.conserve import ScalarGrid
from src.flip_price import crossing
from src.harmonic import Curves, Prices
from src.harmonic_bound import binomial, envelope
from src.harmonic_check import Adaptive, Decision
from src.native import extension
from src.rank_receipt import Work, allocate

from .access_eval import load as access
from .common import write
from .conserve_data import load, readers
from .conserve_path import direct
from .forum_cases import Grade
from .forum_index import TEST
from .harmonic_eval import STEPS
from .harmonic_select import CARD, single
from .rank_select import CARD as OLD_CARD
from .rank_select import masks, record


def builder(a, b, key):
    return Adaptive(32, a, b, **key)


def fresh(a, b, key):
    binomial.cache_clear()
    envelope.cache_clear()
    return builder(a, b, key)


class Setting:
    def __init__(self):
        setup = []

        def start(k, fun):
            before = clock()
            obj = fun()
            setup.append(dict(part=k, seconds=clock() - before))
            return obj

        self.access, roles = start("prior", access)
        self.policy = roles["gradient"]
        self.a, self.b = a, b = load()
        self.network, _, self.rate = start("neural_models", readers)
        for key in ("harmonic", "harmonic_check", "rank_receipt", "flip_price", "conserve"):
            start(key, lambda key=key: extension(key))
        self.legacy = json.loads(OLD_CARD.read_text())["options"]
        self.plan = json.loads(CARD.read_text())
        self.base = self.plan["all"]
        self.start = self.base["start"]
        self.first = start("selected", lambda: fresh(a, b, self.base))
        self.methods = {
            k: start(k, lambda v=v: fresh(a, b, v)) for k, v in self.plan.items() if k != "all"
        }
        self.methods["skip"] = builder(a, b, dict(self.base, middle=0))
        self.price = {i: start(f"rule{i}", lambda i=i: Prices(32, a, b, i)) for i in STEPS}
        self.curve = start("curve", lambda: Curves(32, a, b))
        self.bounds = start("conserve", lambda: ScalarGrid(32, a, b))
        self.setup = setup

    def jobs(self, p, fee):
        a, b = self.a, self.b
        exact = self.price[16]
        warm = self.network.draw(p)
        corrected = self.bounds.constraints(p).complete(warm)
        full = self.curve(p)

        def adjusted():
            return self.bounds.constraints(p).solve(self.network.draw(p).integral())

        def neural_curve():
            return self.bounds.constraints(p).complete(self.network.draw(p)).rates

        def call(plan):
            return plan.buy(p, fee, invoice(fee, 0.5))

        def old():
            return allocate(p, a, b, fee, invoice(fee, 0.5), **self.legacy)

        def current():
            return call(self.first)

        def new():
            return call(fresh(a, b, self.base))

        def f(k):
            return lambda: self.price[k](p)

        plain = {
            "crossing": lambda: crossing(p, a, b),
            "field": lambda: self.network.draw(p).integral(),
            "conserve": adjusted,
            "prior": lambda: p[:, :-1] * self.rate,
            "construct": lambda: Prices(32, a, b)(p),
            **{f"fixed{i}": f(i) for i in STEPS},
        }
        receipt = {
            **{k: (lambda fun=v: masks(fun(), fee)) for k, v in plain.items() if k != "construct"},
            "previous": old,
            "adaptive": current,
            "cold": new,
            **{k: (lambda v=v: call(v)) for k, v in self.methods.items() if k != self.base["mode"]},
        }
        paths = {
            "full": lambda: self.curve(p).g,
            "full_read": lambda: full.read(PROBE),
            "integral_read": lambda: full.read([1])[1],
            "field": lambda: self.network.draw(p).rates,
            "field_read": lambda: direct(warm, PROBE),
            "conserve": neural_curve,
            "conserve_read": lambda: direct(corrected, PROBE),
            "build_exact": lambda: exact(p),
        }
        return {
            (name, k): v
            for name, data in (("price", plain), ("receipt", receipt), ("curve", paths))
            for k, v in data.items()
        }


def evaluate(name, x, p, reference, setting, answer, method):
    net = setting.access
    stage = net.stage(x.ids, x.positions, x.bcost)
    np.testing.assert_allclose(stage.p, p, rtol=0, atol=1e-13)

    def grade(mask):
        response = np.full(mask.shape, np.nan)
        response[mask] = x.full[mask]
        return stage.order(response, mask, setting.policy.law, setting.policy.readout)

    adaptive = isinstance(answer, Decision)
    flow = isinstance(answer, Work)
    paid = answer.paid if adaptive or flow else answer
    first = answer.first if adaptive or flow else paid
    target = grade(reference)
    order = grade(paid)
    grades = Grade.read(x, release_test=True)
    quality = grades.evaluate(order[:, None, :])[:, 0, 0]
    return dict(
        task=name,
        method=method,
        n=len(p),
        ndcg10=quality.mean(),
        changed=(paid != reference).any(1).sum(),
        diff=(paid != reference).sum(),
        first_changed=(first != reference).any(1).sum(),
        winners=(order[:, 0] != target[:, 0]).sum(),
        orders=(order != target).any(1).sum(),
        paid=paid.sum(),
        tokens=(paid * x.bcost).sum(),
        refined=(answer.level > 0).sum() if adaptive else 0,
        exact=answer.exact.sum() if adaptive or flow else 0,
        nodes=answer.examined.sum() if adaptive else 0,
        max_nodes=answer.examined.max() if adaptive else 0,
        max_rounds=answer.rounds.max() if adaptive or flow else 0,
    )


def summary(timings, ranks):
    df = pd.DataFrame(timings)
    receipts = pd.DataFrame(ranks)
    out = []
    ratios = []
    grouped = df.groupby(["panel", "method", "task"]).seconds.median()
    gen = np.random.default_rng(415113)
    for panel, block in grouped.groupby(level=0):
        times = block.droplevel(0).unstack(level=0)
        ref = {
            "price": ("fixed16", "crossing"),
            "curve": ("full", "full_read"),
            "receipt": ("previous", "fixed16", "adaptive"),
        }[panel]
        ix = gen.integers(len(times), size=(5000, len(times)))
        for k in times.columns:
            x = times[k].to_numpy()
            n = df[(df.panel == panel) & (df.method == k) & (df.rep == 0)].n.sum()
            out.append(dict(panel=panel, method=k, n=n, seconds=x.sum(), us=x.sum() / n * 1e6))
            for base in ref:
                y = times[base].to_numpy()
                sample = y[ix].sum(1) / x[ix].sum(1)
                lo, hi = np.quantile(sample, [0.025, 0.975])
                ratios.append(
                    dict(
                        panel=panel,
                        method=k,
                        versus=base,
                        factor=y.sum() / x.sum(),
                        low=lo,
                        high=hi,
                    )
                )
    totals = []
    for k, b in receipts.groupby("method"):
        row = dict(method=k)
        for col in receipts.columns:
            if col == "ndcg10":
                row[col] = b[col].mean()
            elif col.startswith("max_"):
                row[col] = b[col].max()
            elif col not in ("task", "method"):
                row[col] = b[col].sum()
        totals.append(row)
    return out, ratios, totals


def run(pilot):
    single()
    gen = np.random.default_rng(435113)
    setting = Setting()
    timed = []
    ranks = []
    guarded = {
        "previous",
        "fixed16",
        "adaptive",
        "cold",
        "skip",
        "basis",
        "count",
        "rank",
        "crossing",
    }
    for task in ("android",) if pilot else TEST:
        x, p, y, ref = record(task)
        jobs = setting.jobs(p, x.bcost)
        for job in jobs.values():
            job()
        answers = {}
        for rep in range(1 if pilot else 5):
            for place, idx in enumerate(gen.permutation(len(jobs))):
                panel, k = list(jobs)[idx]
                job = jobs[panel, k]
                begin = clock()
                result = job()
                elapsed = clock() - begin
                if panel == "receipt":
                    if hasattr(result, "paid"):
                        mask = result.paid
                    else:
                        mask = result
                    checksum = int((mask * x.bcost).sum())
                    delta = (mask != ref).any(1).sum()
                    if rep == 0:
                        answers[k] = result
                else:
                    checksum = (
                        float(sum(a.sum() for a in result))
                        if isinstance(result, tuple)
                        else float(result.sum())
                    )
                    delta = np.max(abs(result - y)) if panel == "price" else 0.0
                timed.append(
                    dict(
                        task=task,
                        n=len(p),
                        panel=panel,
                        method=k,
                        rep=rep,
                        place=place,
                        seconds=elapsed,
                        checksum=checksum,
                        difference=delta,
                    )
                )
                del result
            print(task, rep, len(p), flush=True)
        for method, value in answers.items():
            ranks.append(evaluate(task, x, p, ref, setting, value, method))
    stats, ratios, receipts = summary(timed, ranks)
    if not pilot:
        for ext, table in (
            ("setup", setting.setup),
            ("timings", timed),
            ("clock", stats),
            ("ratios", ratios),
            ("receipt", ranks),
            ("purchases", receipts),
        ):
            write("harmonic_" + ext, table)
    print(
        next(
            r
            for r in ratios
            if r["panel"] == "receipt" and r["method"] == "adaptive" and r["versus"] == "fixed16"
        )
    )
    if any(
        row["difference"] for row in timed if row["panel"] == "receipt" and row["method"] in guarded
    ):
        raise ArithmeticError("Inconsistent exact or certified receipt")
    if any(row["orders"] for row in receipts if row["method"] in guarded):
        raise ArithmeticError("Inconsistent final order")


if __name__ == "__main__":
    run({"test": False, "pilot": True}[sys.argv[1]])

"""Freeze a bounded observation law on development, with measured review tokens."""

import json
import time

import numpy as np
import pandas as pd

from src.admission_proof import certificate, run
from src.admission_values import Book, revealed
from src.data import OUT

from .admission_bank import book
from .bid_fit import config
from .common import write
from .hop_data import titles
from .hop_eval import Evidence, records
from .volume_data import BASE
from .word_limits import full_labels

SINGLE = (1024,)
NESTED = (256, 512, 1024, 1536)
CASES = {"single": (SINGLE, True), "nested": (NESTED, True), "independent": (NESTED, False)}
SOURCE = ("bayes", "local", "teachermean", "teacher16", "blend", "plug", "balanced")
RADII = (0, 0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 100)
TEMPERATURES = (0.5, 0.75, 1.0, 1.25, 1.5)
POLICY = OUT / "admission-policy.json"


class Chapter:
    """The paid responses are only available from a restricted oracle or the final audit."""

    def __init__(self, j):
        with np.load(book(j)) as blob:
            self.data = {k: blob[k] for k in blob.files}
        self.ids = self.data.pop("ids")
        with np.load(BASE / f"ettin400-{j}.npz") as f:
            assert np.array_equal(f["ids"], self.ids[:, :32])
            self.fee = f["tokens"].astype("i")
            edges = json.loads(config("full").read_text())["edges"]
            self._bins = np.searchsorted(edges, f["scores"], side="right")
        self.j = j
        self.n = len(self.ids)
        x, y = records(j, "volume")
        self.words = np.array([len(t.split()) for t in x["docs"]], "i")[self.ids]
        self.meta = meta = Evidence(x, y)
        self.hit = full_labels(x, y)["hits"][np.arange(self.n)[:, None], self.ids]
        self.groups = meta.subsets("volume") if j != 37 else {}
        self.groups.update(denominator=np.ones(self.n, bool), corrected=meta.aligned)

    def simulate(self, offer, center, lo, hi, mode, cap, nested, method="minimum", batch=0):
        """For offline replay only. The algorithm gets one restricted callback."""
        actual = np.zeros_like(self._bins, bool)

        def observe(i, j):
            assert not actual[i, j].any()
            actual[i, j] = True
            return offer[i, j, self._bins[i, j]]

        v = run(self.words, self.fee, lo, hi, center, cap, observe, method, batch, nested)
        assert np.array_equal(actual, v.paid)
        return v

    def audit(self, offer, center, lo, hi, cap, nested, fee=None):
        answer = revealed(offer, center, self._bins)
        return certificate(
            self.words, self.fee if fee is None else fee, lo, hi, answer, cap, nested
        )

    def assess(self, show, label):
        meta = self.meta
        use = self.groups[label]
        eligible = meta.aligned[use] * ((self.j != 37) or (label == "corrected"))
        marks = np.bitwise_or.reduce(self.hit[:, None, :] * show, axis=2)
        count = np.bitwise_count(marks)
        full = (count == meta.needed[:, None])[use] * eligible[:, None]
        frac = (count / meta.needed[:, None])[use] * eligible[:, None]
        words = (show * self.words[:, None]).sum(2)[use]
        return dict(
            complete=full.mean(0),
            fraction=frac.mean(0),
            words=words.mean(0),
            shown=show.sum(2)[use].mean(0),
            empty=(words == 0).mean(0),
        )


def config_id(name, rad, temp):
    return f"{name}@{float(rad):g}/{float(temp):g}"


def reading(name, rad, temp):
    return dict(
        model=name, radius=float(rad), temperature=float(temp), method=config_id(name, rad, temp)
    )


def evaluate(j):
    if j not in titles("val"):
        raise ValueError("Development only")
    d = Chapter(j)
    for name in SOURCE:
        b = Book.from_table(d.data, name)
        for temp in TEMPERATURES:
            for rad in RADII:
                offer, x, lo, hi = b.priorities(d.words, rad, temp)
                for mode in ("single", "nested"):
                    cap, nested = CASES[mode]
                    dec = d.simulate(offer, x, lo, hi, mode, cap, nested)
                    ideal = d.audit(offer, x, lo, hi, cap, nested)
                    assert np.array_equal(dec.show, ideal.show)
                    assert np.all((d.fee * dec.paid).sum(1) >= ideal.tokens)
                    out = d.assess(dec.show, "primary")
                    row = {key: v.mean() for key, v in out.items()}
                    yield dict(
                        book=j,
                        n=d.n,
                        mode=mode,
                        **reading(name, rad, temp),
                        **row,
                        reward=row["complete"] + 0.5 * row["fraction"],
                        tokens=d.fee[dec.paid].sum(),
                        count=dec.paid.sum(),
                        rounds=dec.rounds.sum(),
                        minimum=ideal.tokens.sum(),
                        fixed=d.fee.sum(),
                        max_nodes=ideal.nodes.max(),
                    )


def select(table):
    def choose(frame):
        if not len(frame):
            raise ValueError("No compatible settings")
        return frame.sort_values(["reward", "method"], ascending=[False, True]).iloc[0]

    key = ["mode", "model", "radius", "temperature", "method"]
    scores = table.groupby(key, as_index=False).agg(
        {
            **{k: "mean" for k in ["complete", "fraction", "reward", "words", "shown", "empty"]},
            **{k: "sum" for k in ["n", "tokens", "count", "rounds", "minimum", "fixed"]},
            "max_nodes": "max",
        }
    )
    scores["share"] = scores.tokens / scores.fixed
    scores["floor"] = scores.minimum / scores.fixed
    write("admission_choice_val", scores.to_dict("records"))
    policy = {}
    for mode, x in scores.groupby("mode"):
        top = choose(x)
        options = dict(
            best=top, unbounded=choose(x[x.radius == 100]), none=choose(x[x.radius == 0])
        )
        for role, eps in (("primary", 0.005), ("one", 0.01), ("two", 0.02)):
            a = x[
                (x.radius > 0)
                & (x.complete >= top.complete - eps)
                & (x.fraction >= top.fraction - eps)
            ]
            # If no positive radius reaches a target, disclose the miss and use the best positive law.
            if not len(a):
                print("no eligible", mode, role, flush=True)
                options[role] = choose(x[x.radius > 0])
            else:
                options[role] = a.sort_values(
                    ["tokens", "reward", "method"], ascending=[True, False, True]
                ).iloc[0]
        policy[mode] = {k: reading(r.model, r.radius, r.temperature) for k, r in options.items()}
        for k, r in options.items():
            print(
                mode,
                k,
                r.method,
                *[round(r[f], 5) for f in ("complete", "fraction", "share", "floor")],
                flush=True,
            )
    POLICY.write_text(json.dumps(policy, indent=2) + "\n")


def main():
    stats = []
    t = time.perf_counter()
    for j in titles("val"):
        stats.extend(evaluate(j))
        print(j, len(stats), round(time.perf_counter() - t, 2), flush=True)
    write("admission_choice_val_books", stats)
    select(pd.DataFrame(stats))


if __name__ == "__main__":
    main()

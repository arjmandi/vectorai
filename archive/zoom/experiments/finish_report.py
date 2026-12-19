"""Whole-book inference for a single answer at a known prompt price."""

import sys

import numpy as np
import pandas as pd

from src.finish import NAMES, capture
from src.finish_contract import INTACT, PRIMARY, SECONDARY
from src.finish_estimates import Titles, interval, mix, within

from .common import write
from .finish_bills import FEES, Ledger, csv
from .turn_meaning import AXES

FIVE = "native_joint_middle"
PRIMARY_PAIRS = (
    ("long", "short", "f1"),
    ("field", "short", "f1"),
    ("field", "linear", "f1"),
    ("field", "lean", "f1"),
    ("field", "short", "complete"),
    ("field", "linear", "credit"),
    ("last", "intact_mix", "complete"),
    ("last", "intact_mix", "f1"),
    ("last", "share", "complete"),
    ("last", "uncertain", "complete"),
    (FIVE, "all_mix", "f1"),
    (FIVE, "all_mix", "joint"),
)
MIXES = {"intact_mix": INTACT, "all_mix": PRIMARY}
QUALITY = (
    "f1",
    "em",
    "joint",
    "joint_em",
    "first_f1",
    "abstain",
    "limited",
    "length",
    "complete",
    "fraction",
    "portion",
    "any_all",
    "touched",
    "credit",
    "objective",
    "cut",
    "dropped",
    "span_exact",
    "best_span",
    "best_bag",
    "coverage",
    "cosine",
    *AXES,
)
VOLUME = (
    "words",
    "paragraphs",
    "sentences",
    "spans",
    "cuts",
    "tokens",
    "generated",
    "seconds",
    "first",
    "prepare",
)
REPORT = (*QUALITY, *VOLUME, *FEES)


def groups(labels):
    base = labels["short"]
    done = base.complete.to_numpy().astype(bool)
    after = labels["long"].complete.to_numpy().astype(bool)
    if np.any(done & ~after):
        raise ValueError("An intact answer was lost")
    yield "all", np.ones(len(base), bool)
    yield "already", done
    yield "recovered", after & ~done
    yield "incomplete", ~after
    for hop in range(1, 5):
        yield "hop" + str(hop), base.hop.to_numpy() == hop
    yield "difficult", base.hop.to_numpy() >= 3
    yield "terms", base.known.to_numpy().astype(bool)
    yield "no_terms", ~base.known.to_numpy().astype(bool)


def tables(data):
    all_rows = []
    subjects = []
    views = list(groups(data))
    for k, t in data.items():
        by_book = t.groupby("book")[list(REPORT)].mean()
        counts = t.groupby("book").size()
        for book, row in by_book.iterrows():
            subjects.append(dict(book=book, method=k, n=counts[book], **row.to_dict()))
        all_rows.append(
            dict(
                group="equal_titles",
                method=k,
                n=len(t),
                books=len(by_book),
                **by_book.mean().to_dict(),
            )
        )
        for group, ix in views:
            if not ix.any():
                continue
            z = t.loc[ix]
            all_rows.append(
                dict(
                    group=group,
                    method=k,
                    n=len(z),
                    books=z.book.nunique(),
                    **z[list(REPORT)].mean().to_dict(),
                )
            )
    return all_rows, subjects


def conditional(data):
    rows = []
    for model, reference in [
        ("long", "short"),
        ("middle", "short"),
        ("long", "middle"),
        ("field", "short"),
        ("linear", "short"),
        ("field", "linear"),
        ("field", "lean"),
        *(("field", x) for x in SECONDARY),
        ("last", "middle"),
        ("last", "long"),
        ("last", "share"),
        ("last", "uncertain"),
        ("last", "cpu_last"),
        (FIVE, "middle"),
        (FIVE, "last"),
        (FIVE, "long"),
        (FIVE, "lean"),
    ]:
        if model not in data or reference not in data:
            continue
        a, b = data[model], data[reference]
        same = a.display.to_numpy() == b.display.to_numpy()
        checks = [*groups(data), ("same", same), ("changed", ~same)]
        for label, valid in checks:
            if not valid.any():
                continue
            u, v = a[valid], b[valid]
            d = u.f1 - v.f1
            rows.append(
                dict(
                    model=model,
                    reference=reference,
                    group=label,
                    n=len(u),
                    screens=(u.display != v.display).sum(),
                    answers=(u.answer != v.answer).sum(),
                    raised=(d > 1e-12).sum(),
                    lowered=(d < -1e-12).sum(),
                    model_f1=u.f1.mean(),
                    reference_f1=v.f1.mean(),
                    change=d.mean(),
                    gained=((u.complete == 1) & (v.complete == 0)).sum(),
                    lost=((u.complete == 0) & (v.complete == 1)).sum(),
                    exact_gain=((u.em == 1) & (v.em == 0)).sum(),
                    exact_loss=((u.em == 0) & (v.em == 1)).sum(),
                    abstain=(u.abstain - v.abstain).sum(),
                    tokens=(u.tokens - v.tokens).mean(),
                    seconds=(u.seconds - v.seconds).mean(),
                    credit=(u.credit - v.credit).mean(),
                )
            )
    return rows


def diagnostic(ledger, data, trial):
    purchases = csv(f"finish_{ledger.stage}_purchase")
    q = ledger.keys.index
    acquired = (data["long"].complete - data["short"].complete).to_numpy().astype(bool)
    f = (data["long"].f1 - data["short"].f1).to_numpy()
    top = 342 if ledger.stage == "test" else 2
    rows, reliability = [], []
    complete = data["short"].complete.to_numpy()
    old = data["short"].f1.to_numpy()
    scores = {}
    primary = "gpu" if ledger.stage == "test" else "cpu"
    for (device, policy), g in purchases.groupby(["device", "policy"]):
        z = g.set_index("item").loc[q]
        d = z.increase.to_numpy()
        a = capture(d, top)
        auc = trial.auc(d, acquired)
        brier = ((d - acquired) ** 2).mean() if policy == "last" else np.nan
        scores[policy, device] = auc
        name = policy if device == primary else device + "_" + policy
        view = data[name]
        if not np.array_equal(view.role, z.chosen):
            raise ValueError("A policy received the wrong answer")
        rows.append(
            dict(
                method=name,
                n=len(q),
                events=acquired.sum(),
                top=top,
                caught=acquired[a].sum(),
                random=acquired.mean() * top,
                mean_increase=d.mean(),
                frequency=acquired.mean(),
                brier=brier,
                selected_gain=f[a].mean(),
                rest_gain=f[~a].mean(),
                selected_all=(complete + acquired * a).sum(),
                selected_f1=(old + f * a).mean(),
                short=(z.choice == 0).sum(),
                middle=(z.choice == 1).sum(),
                long=(z.choice == 2).sum(),
                recovered=(view.complete.to_numpy() - complete).sum(),
                tokens=z.tokens.sum(),
                cap=data["middle"].tokens.sum(),
                **interval(auc),
            )
        )
        if policy == "last":
            if d.min() < -1e-9 or d.max() > 1 + 1e-9:
                raise ValueError("Invalid probability")
            for j in range(10):
                inside = np.clip(np.floor(d * 10), 0, 9) == j
                if inside.any():
                    reliability.append(
                        dict(
                            method=name,
                            bin=j,
                            n=inside.sum(),
                            hits=acquired[inside].sum(),
                            predicted=d[inside].mean(),
                            observed=acquired[inside].mean(),
                            delta_f1=f[inside].mean(),
                        )
                    )
    compare = []
    for policy in NAMES:
        if policy != "last":
            compare.append(
                dict(
                    model="last",
                    reference=policy,
                    **interval(scores["last", primary] - scores[policy, primary]),
                )
            )
    return rows, reliability, compare


class Estimates:
    def __init__(self, data, trial):
        self.by = data
        self.names = list(data)
        self.trial = trial
        self.cache = {}

    def mean(self, col):
        if col not in self.cache:
            v = np.stack([self.by[name][col].to_numpy() for name in self.names], axis=1)
            self.cache[col] = self.trial.means(v)
        return self.cache[col]

    def value(self, name, col):
        return self.mean(col)[:, self.names.index(name)]

    def contrast(self, i, model, against, col, price="tokens"):
        choice = ""
        other = ""
        weight = 0.0
        q = self.value(model, price)
        a = self.value(model, col)
        if against in MIXES:
            fixed = MIXES[against]
            idx = [self.names.index(k) for k in fixed]
            x = self.mean(price)[:, idx]
            y = self.mean(col)[:, idx]
            b, (left, r, weight) = mix(x, y, q)
            pay = np.nan
            if left >= 0:
                choice, other = fixed[left], fixed[r]
                pay = x[0, left] + weight * (x[0, r] - x[0, left])
        else:
            b = self.value(against, col)
            pay = self.value(against, price)[0]
        return dict(
            number=i,
            model=model,
            reference=against,
            metric=col,
            price=price,
            a=a[0],
            b=b[0],
            budget=q[0],
            spent=pay,
            left=choice,
            right=other,
            weight=weight,
            **interval(a - b, len(PRIMARY_PAIRS) if i else 1),
        )

    def marginal(self):
        for i, key in enumerate(PRIMARY_PAIRS, 1):
            yield self.contrast(i, *key)

    def nominal(self):
        for x, y in [
            ("field", "short"),
            ("field", "linear"),
            ("linear", "short"),
            ("field", "lean"),
            ("lean", "short"),
            ("lean", "long"),
            ("linear", "lean"),
            ("linear", "long"),
            ("long", "short"),
            ("middle", "short"),
            ("long", "middle"),
            ("field", "long"),
            ("last", "middle"),
            ("last", "long"),
            ("last", "share"),
            ("last", "uncertain"),
            ("last", "cpu_last"),
            (FIVE, "middle"),
            (FIVE, "long"),
            (FIVE, "last"),
            (FIVE, "native_fractional_middle"),
            (FIVE, "native_rooted_middle"),
            (FIVE, "all_joint_middle"),
            ("native_joint_short", "short"),
            *(("field", k) for k in SECONDARY),
        ]:
            if x not in self.by or y not in self.by:
                continue
            for v in (
                "f1",
                "joint",
                "em",
                "complete",
                "credit",
                "any_all",
                "portion",
                "abstain",
                "cosine",
                "agree",
                "contradiction",
                "tokens",
                "seconds",
                "warm",
                "cold",
            ):
                yield self.contrast(0, x, y, v)
        for k in self.by:
            if k not in PRIMARY and k not in SECONDARY and not k.startswith("cpu_"):
                for against in MIXES:
                    for col in ("f1", "complete", "joint"):
                        for price in ("tokens", "warm", "cold"):
                            yield self.contrast(0, k, against, col, price)

    def speeds(self):
        for name in self.names:
            for y in ("short", "middle", "long", "linear", "lean"):
                if name == y:
                    continue
                for field in ("tokens", "seconds", "shared", "warm", "cold", "single"):
                    a, b = self.value(name, field), self.value(y, field)
                    yield dict(
                        model=name,
                        reference=y,
                        measure=field,
                        cost=a[0],
                        base=b[0],
                        **interval(b / a),
                    )

    def competition(self):
        candidates = [x for x in self.names if not x.startswith("cpu_") and x not in SECONDARY]
        reference = np.array([self.value("long", k)[0] for k in ("f1", "complete")])
        for method in (PRIMARY, tuple(candidates)):
            q = np.array([[self.value(k, s)[0] for s in ("f1", "complete")] for k in method])
            for price in ("tokens", "warm", "cold"):
                costs = np.array([self.value(k, price)[0] for k in method])
                for loss in (0.0, 0.01):
                    j = within(q, costs, reference - loss)
                    yield dict(
                        pool="six" if method == PRIMARY else "controllers",
                        measure=price,
                        loss=loss,
                        best=method[j],
                        cost=costs[j],
                        fixed=self.value("long", price)[0],
                        saving=self.value("long", price)[0] / costs[j],
                        answer=q[j, 0],
                        complete=q[j, 1],
                        ref_answer=reference[0],
                        ref_complete=reference[1],
                    )


def run(stage, family, practice=False):
    prefix = f"finish_{stage}_{family}"
    if practice:
        if stage != "pilot":
            raise ValueError("Exercise on development only")
        from .finish_score import evaluate

        answers = evaluate(stage, family, True)
        setup = 0.0
    else:
        answers = csv(prefix + "_answers")
        setup = csv(prefix + "_times").setup.iloc[0]
    ledger = Ledger(stage, answers, setup)
    data = {x.method.iloc[0]: x for x in ledger.portfolios()}
    count = len(answers.role.unique()) + (7 if stage == "pilot" else 14) + 12
    if len(data) != count or not all(t.index.equals(ledger.keys.index) for t in data.values()):
        raise ValueError("Incomplete method replay")
    trial = Titles(ledger.keys.book, 20000 if stage == "test" else 256)
    aggregate, subjects = tables(data)
    checks, calibration, auc = diagnostic(ledger, data, trial)
    effects = Estimates(data, trial)
    primary = list(effects.marginal())
    oracles = [
        dict(method=z.method.iloc[0], n=len(z), **z[[*QUALITY, "tokens", "words"]].mean().to_dict())
        for z in ledger.oracles()
    ]
    volumes = []
    for name, z in data.items():
        counts = {k: int((z.role == k).sum()) for k in (*PRIMARY, *SECONDARY)}
        volumes.append(
            dict(
                method=name,
                n=len(z),
                **counts,
                total_tokens=z.tokens.sum(),
                total_seconds=z.seconds.sum(),
                hits=z.complete.sum(),
                partial=z.any_all.sum(),
                correct=z.em.sum(),
                possible=z.known.sum(),
                latency=z["first"].mean(),
            )
        )
    for k, records in (
        ("meters", ledger.meter.reset_index().to_dict("records")),
        ("summary", aggregate),
        ("books", subjects),
        ("choice", volumes),
        ("primary", primary),
        ("extra", list(effects.nominal())),
        ("forecast", checks),
        ("calibration", calibration),
        ("auc", auc),
        ("oracle", oracles),
        ("speed", list(effects.speeds())),
        ("competition", list(effects.competition())),
        ("groups", conditional(data)),
    ):
        if not records:
            raise ValueError("Missing summary table")
        if not practice:
            write(prefix + "_" + k, records)
    if practice:
        print("Fixture only", len(data), len(primary), len(aggregate), len(subjects))
        return
    print(
        pd.DataFrame(primary)[
            ["model", "reference", "metric", "a", "b", "estimate", "adjusted_low", "adjusted_high"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["practice"]:
        run("pilot", "all", True)
    else:
        run(*sys.argv[1:])

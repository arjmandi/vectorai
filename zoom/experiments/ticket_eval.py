"""Calibrate cheap early exits on the untouched-by-fit portion of HotpotQA train."""

import csv
import json
import sys
from dataclasses import asdict

import numpy as np
from catboost import CatBoostClassifier

from src.data import CACHE, OUT, RESULTS
from src.ticket import Screen, calibrate, mistake_scores, proposal, screen, signals

from .beam_policy import paired
from .common import write
from .duet_scores import PRICE, Panel
from .guard_eval import replay, settings

FAMILIES = ("gate", "equal", "first", "second", "gap")
COSTS = (5, 10, 25, 50, 100)
HOME = OUT / "ticket.json"
BASIC = ("beam2", "beam1", "small_high", "both_strict", "lead_high", "verify_high")
PRIMARY = "gate_10"


def load():
    models = [CatBoostClassifier().load_model(str(OUT / f"ticket_{i}.cbm")) for i in [0, 1]]
    rules = {k: Screen(**v) for k, v in json.loads(HOME.read_bytes()).items()}
    return models, rules


def fit():
    with (RESULTS / "hot_hold_ids.csv").open() as source:
        h = [r["qhash"] for r in csv.DictReader(source)]
    for name in ("fit", "tune", "test", "residual"):
        with (RESULTS / f"hot_{name}_ids.csv").open() as source:
            assert not set(h).intersection(r["qhash"] for r in csv.DictReader(source))
    with np.load(CACHE / "joint-pair-hold.npz") as f:
        p = f["prior"].astype(float)
        w = f["lengths"]
        ok = f["hits"] == 2
    t = np.load(CACHE / "pair-model-hold-fit.npy").astype(float)
    unique = np.unique(h, return_index=True)[1]
    # Split the unique records independently of the hash value itself.
    # This still requires the stated exchangeability assumption for a future case.
    unique = np.random.default_rng(81527).permutation(unique)
    train, cal = np.array_split(unique, 2)
    assert len(p) == len(h) and len(set(np.asarray(h)[train]) & set(np.asarray(h)[cal])) == 0
    print(len(h), len(train), len(cal), flush=True)
    stats = []
    nets = []
    for i, small in enumerate((None, t)):
        sel, _, x = signals(p, w, small)
        error = ~ok[np.arange(len(p)), sel]
        model = CatBoostClassifier(
            loss_function="Logloss",
            depth=5,
            learning_rate=0.085,
            iterations=135,
            l2_leaf_reg=4,
            allow_writing_files=False,
            verbose=False,
            thread_count=2,
            random_seed=14513 + i,
        )
        model.fit(x[train], error[train].astype(int))
        model.save_model(str(OUT / f"ticket_{i}.cbm"))
        nets.append(model)
        v = model.predict_proba(x[cal], thread_count=2)[:, 1]
        stats.append(
            dict(
                stage=i + 1,
                total=len(h),
                unique=len(unique),
                train=len(train),
                calibration=len(cal),
                train_err=error[train].mean(),
                cal_err=error[cal].mean(),
                predicted=v.mean(),
                brier=np.mean((error[cal] - v) ** 2),
            )
        )
    write("ticket_train", stats)
    rows = []
    configs = {}
    for family in FAMILIES:
        offers, entry = zip(
            *[proposal(family, nets, p[cal], w[cal], tiny) for tiny in (None, t[cal])], strict=True
        )
        wrong = ~ok[cal[:, None], np.column_stack(offers)]
        activation = mistake_scores(np.column_stack(entry), wrong)
        for bp in COSTS:
            for delta in (None, 0.05):
                rule = calibrate(activation, bp / 10000, delta)
                suffix = "_safe" if delta is not None else ""
                name = f"{family}_{bp}" + suffix
                cut = rule.threshold
                assert np.isfinite(cut)
                configs[name] = asdict(Screen(family, cut))
                if delta is None:
                    configs[name + "_direct"] = asdict(Screen(family, cut, "beam1"))
                rows.append(
                    dict(
                        method=name,
                        budget=bp / 10000,
                        confidence=(1 - delta if delta else 0),
                        **asdict(rule),
                        wrong_union=(activation < cut).sum(),
                        total=len(cal),
                        leave=(np.minimum(*entry) < cut).mean(),
                    )
                )
    write("ticket_calibration", rows)
    HOME.write_text(json.dumps(configs, indent=2, allow_nan=False) + "\n")


def simulate(d, models, config, teacher):
    out = screen(
        d.prior,
        d.width,
        lambda i, j: d.small[i, j],
        lambda i, j, b: d.obs[i, j, b],
        models,
        teacher,
        config,
    )
    chosen = out.chosen
    work = d.combine(chosen, chosen == 4, out.big, out.small.sum(1), out.base)
    reuse = out.big & work.delegated[:, None, None] & d.common
    if out.base == "beam1":
        reuse &= d.ids == d.head[:, None, None]
    tokens = work.tokens - (reuse * d.bytes).sum((1, 2))
    calls = work.inputs - reuse.sum((1, 2))
    tiny = (out.small * d.tiny).sum(1)
    cost = np.column_stack([calls, tokens, work.small, tiny, work.delegated]).astype(int)
    return work.ids, cost, out.stage


def evaluate(split):
    if split == "musique":
        from .musique import Other

        d = Other()
    else:
        d = Panel(split)
    models, config = load()
    params = settings()
    ids, paid, stages = {}, {}, {}
    for k in BASIC:
        ids[k], paid[k], _ = replay(d, k, params)
        stages[k] = np.zeros(len(d.i), int)
    for k, c in config.items():
        ids[k], paid[k], stages[k] = simulate(d, models, c, params[-1])
    good = {k: (d.compare(y) == 2).astype(int) for k, y in ids.items()}
    bills = {k: x[:, 1] + PRICE * x[:, 3] for k, x in paid.items()}
    tail = ~d.limit
    rows, comp = [], []
    for name, hit in good.items():
        c = paid[name]
        r = stages[name]
        early = (r == 1) | (r == 2)
        same = "beam1" if name.endswith("_direct") else "both_strict"
        if name not in BASIC:
            assert (np.sort(ids[name][~early], axis=1) == np.sort(ids[same][~early], axis=1)).all()
        missed = early & (hit == 0)
        rows.append(
            dict(
                method=name,
                n=len(hit),
                correct=hit.sum(),
                em=hit.mean(),
                hits=d.compare(ids[name]).mean() / 2,
                first=(r == 1).mean(),
                second=(r == 2).mean(),
                early=early.mean(),
                mistakes=missed.sum(),
                error=missed.mean(),
                early_loss=(missed & (good[same] == 1)).sum(),
                calls=c[:, 0].mean(),
                tokens=c[:, 1].mean(),
                small=c[:, 2].mean(),
                small_tokens=c[:, 3].mean(),
                search=c[:, 4].mean(),
                large_free=(c[:, 0] == 0).mean(),
                price=bills[name].mean(),
                tail=tail.sum(),
                tail_correct=hit[tail].sum(),
                tail_early=early[tail].sum(),
                **paired(hit - good["beam2"]),
            )
        )
        for k in BASIC + (PRIMARY, "gate_10_direct", "gap_10", "second_10", "gate_25"):
            if k != name:
                comp.append(
                    dict(
                        method=name,
                        baseline=k,
                        ratio=bills[k].mean() / bills[name].mean(),
                        baseline_bill=bills[k].sum(),
                        changed=(np.sort(ids[name], 1) != np.sort(ids[k], 1)).any(1).sum(),
                        **paired(hit - good[k]),
                    )
                )
    root = "ticket_" + split
    write(root, rows)
    write(root + "_diff", comp)
    np.savez_compressed(
        RESULTS / (root + ".npz"),
        method=list(ids),
        ids=list(ids.values()),
        costs=list(paid.values()),
        stage=list(stages.values()),
    )
    for r in rows:
        if r["method"] in (PRIMARY, "gate_10_direct", "gap_10", "gate_25", "both_strict", "beam2"):
            print(
                split,
                r["method"],
                r["correct"],
                r["mistakes"],
                r["tail_correct"],
                round(r["price"], 1),
                flush=True,
            )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "fit":
            fit()
        elif job in {"test", "tune", "musique"}:
            evaluate(job)
        else:
            raise ValueError(job)

"""Independent reranker controls and candidate-local response bounds for held-out books."""

import sys
import time

import numpy as np
from catboost import CatBoostClassifier

from src.novel_hops import rank, standard

from .bridge_topics import root
from .common import write
from .hop_data import titles
from .hop_eval import compare, order
from .topic_rank import design, feature_block, results

NETS = ("ettin", "ettin400")
CONFIGS = (
    "bare",
    "small_local",
    "small_all",
    "small_bound",
    "large_local",
    "large_all",
    "large_bound",
    "both_local",
    "both_all",
    "both_bound",
)


def dirpath(j, task):
    return root(task) / f"rerank-{j}.npz"


def cache(j, task):
    path = dirpath(j, task)
    if not path.exists():
        idx, a, v, y = design(j, "mixed", task, depth=32)
        d = dict(ids=idx, x=np.concatenate([a, v], -1))
        if y is not None:
            d["y"] = y
        tmp = path.with_suffix(".temporary.npz")
        np.savez(tmp, **d)
        tmp.replace(path)


def data(j, task, models=NETS):
    cache(j, task)
    with np.load(dirpath(j, task)) as f:
        d = dict(f)
    for model in models:
        with np.load(root(task) / f"{model}-{j}.npz") as f:
            assert np.array_equal(f["ids"], d["ids"])
            d[model] = f["scores"].astype("f")
            d[model + "_tokens"] = f["tokens"]
    return d


def block(d, name):
    if name == "bare":
        return d["x"]
    base, config = name.split("_")
    parts = [d["x"]]
    models = dict(small=NETS[:1], large=NETS[1:], both=NETS)[base]
    for i, model in enumerate(models):
        if config == "all" or (config == "bound" and i + 1 < len(models)):
            loc = np.broadcast_to(np.arange(d["ids"].shape[1]), d["ids"].shape)
            parts.append(feature_block(d[model], loc))
        else:
            assert config in ("local", "bound")
            parts.append(d[model][..., None])
    return np.concatenate(parts, axis=2)


def path(task, config):
    return str(root(task) / f"review-{config}.cbm")


def fit(task, small=False):
    names = CONFIGS[:4] if small else CONFIGS
    examples = [data(j, task, NETS[:1] if small else NETS) for j in titles("train")]
    rows = []
    for name in names:
        t0 = time.perf_counter()
        train, label = [], []
        for d in examples:
            x = block(d, name)
            ok = d["y"] >= 0
            train.append(x[ok])
            label.append(d["y"][ok])
        a, b = np.concatenate(train), np.concatenate(label)
        del train
        options = {}
        if name.endswith("_bound"):
            options["monotone_constraints"] = {a.shape[1] - 1: 1}
        model = CatBoostClassifier(
            iterations=220,
            depth=6,
            learning_rate=0.075,
            l2_leaf_reg=4,
            thread_count=2,
            verbose=False,
            random_seed=706,
            allow_writing_files=False,
            border_count=96,
            **options,
        ).fit(a, b)
        model.save_model(path(task, name))
        elapsed = time.perf_counter() - t0
        print(name, a.shape, round(elapsed, 2), flush=True)
        rows.append(
            dict(method=name, n=len(b), positive=int(b.sum()), columns=a.shape[1], seconds=elapsed)
        )
    write(f"{task}_review_fit" + ("_small" if small else ""), rows)


def predict(model, x):
    s = model.predict(x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=2)
    return s.reshape(x.shape[:2])


def fixed(task, part, small=False):
    names = CONFIGS[:4] if small else CONFIGS
    nets = NETS[:1] if small else NETS
    models = {k: CatBoostClassifier().load_model(path(task, k)) for k in names}
    rows = []
    for j in titles(part):
        d = data(j, task, nets)
        out = dict(ids=d["ids"])
        for net in nets:
            out[net] = d[net]
            out[net + "_tokens"] = d[net + "_tokens"]
        for name, model in models.items():
            t = time.perf_counter()
            x = block(d, name)
            out[name] = predict(model, x)
            if name.endswith("_bound"):
                for suffix, value in [("_lo", -1e10), ("_hi", 1e10)]:
                    x[:, :, -1] = value
                    out[name + suffix] = predict(model, x)
                assert np.all(out[name] >= out[name + "_lo"] - 1e-10)
                assert np.all(out[name] <= out[name + "_hi"] + 1e-10)
            rows.append(dict(book=j, method=name, n=len(x), elapsed=time.perf_counter() - t))
        np.savez(root(task) / f"review{'1' if small else ''}-{j}.npz", **out)
    write(f"{task}_review_predict_{part}" + ("_small" if small else ""), rows)


def saved(task, j, small=False):
    with np.load(root(task) / f"review{'1' if small else ''}-{j}.npz") as a:
        return dict(a)


def extra(task, j, small=False):
    d = saved(task, j, small)
    out = results(j, task)
    idx = d["ids"]
    for k in CONFIGS[:4] if small else CONFIGS:
        out[k] = order(d[k], idx)
    with np.load(root(task) / f"pred-local-{j}.npz") as f:
        assert np.array_equal(f["ids"], idx)
        local = f["score"]
    small_score = d[NETS[0]]
    out["ettin32"] = order(small_score, idx)
    for k in NETS[:1] if small else NETS:
        title = "e32" if k == "ettin" else "e400"
        q = d[k]
        out[k + "_direct"] = order(q, idx)
        out[title + "_local_ranks"] = order(-rank(local) - rank(q), idx)
        out[title + "_prior_ranks"] = order(-np.arange(q.shape[1]) - rank(q), idx)
        for w in (0.25, 0.5, 1, 2, 4):
            out[f"{title}_local_{w}"] = order(standard(q) + w * standard(local), idx)
    if not small:
        large_score = d[NETS[1]]
        out["combined_ranks"] = order(-rank(small_score) - rank(large_score), idx)
        out["combined_scores"] = order(standard(small_score) + standard(large_score), idx)
    return out


def evaluate(task, part, small=False):
    suffix = "review1" if small else "review"
    best = None
    if part == "test":
        import json

        from src.data import OUT

        best = json.loads((OUT / f"{task}_{suffix}.json").read_text())["best"]
    top = compare(
        task,
        part,
        suffix,
        extra=lambda j: extra(task, j, small),
        verify=(
            tuple(
                dict.fromkeys(
                    [best, "small_bound", "large_bound", "both_bound", "bare", "both_all"]
                )
            )
            if best and not small
            else ("small_bound", "bare")
        ),
    )
    if part == "val":
        import json

        from src.data import OUT

        path = OUT / f"{task}_{suffix}.json"
        path.write_text(json.dumps(dict(best=top.index[0], scores=top.to_dict()), indent=2) + "\n")


if __name__ == "__main__":
    task = sys.argv[1]
    assert task in ("hop", "volume")
    for mode in sys.argv[2:]:
        if mode == "cache":
            for j in titles("all"):
                cache(j, task)
                print(task, j, flush=True)
        elif mode in ("fit", "fit1"):
            fit(task, mode == "fit1")
        elif mode in ("val", "test", "val1", "test1"):
            split = mode.rstrip("1")
            fixed(task, split, mode.endswith("1"))
            evaluate(task, split, mode.endswith("1"))
        else:
            raise ValueError(mode)

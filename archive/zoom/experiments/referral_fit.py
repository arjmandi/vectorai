"""Rank validation requests before the specialist replies are made available."""

from hashlib import sha256
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor

from src.data import OUT
from src.edge_data import digest
from src.enumeration import DIR, canonical, encode, intervals, records
from src.enumeration_addresses import Surface
from src.enumeration_addresses import encode as pack
from src.referral import LEARN, METHODS, SIMPLE, field, language, targets
from src.vertex_study import verify

from .common import write
from .enumeration_fetch import verify as check_source

FOLDER = DIR / "referral"
NETS = OUT / "referral"
FILE = FOLDER / "choices.npz"


def seals():
    for item in (
        "REFERRAL-PLAN",
        "REFERRAL-PRIORITY",
        "ENUMERATION-ENDS",
        "ENUMERATION-ANSWERS",
        "ENUMERATION-FROZEN",
    ):
        verify(item + ".sha256")
    check_source("MultiSpanQA_expand_data.zip")


def inventory(data):
    return sha256("\n".join(x.key for x in data).encode()).hexdigest()


def read(split):
    if split == "reserve":
        data = [v for v in records("train") if v.x.held]
        if len(data) != 1574:
            raise ValueError("Check reserve")
    elif split == "valid":
        data = list(records("valid", labeled=False))
        if len(data) != 1959 or any(r.tags for r in data):
            raise ValueError("Check blinded population")
    else:
        raise ValueError("Invalid group")
    with np.load(DIR / f"{split}-ends-4.npz", allow_pickle=False) as t:
        if str(t["source"]) != digest(DIR / "ends-4.safetensors") or str(
            t["inventory"]
        ) != inventory(data):
            raise ValueError("Check frozen scores")
        ptr, raw = t["ptr"], t["scores"]
    if (
        ptr[0] != 0
        or not np.array_equal(np.diff(ptr), [len(r.x.words) for r in data])
        or raw.shape != (ptr[-1], 2)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Mismatch in word scores")
    return data, [raw[a:b] for a, b in zip(ptr[:-1], ptr[1:], strict=True)]


def examples(split):
    data, scores = read(split)
    rows = []
    y = []
    selected = []
    for item, raw in zip(data, scores, strict=True):
        x = item.x
        base, other, shown, spans = field(x, raw)
        request = language(x)
        num = sum(map(len, encode(x).pieces))
        rows.append((request, other, base, num))
        selected.append(Surface.from_request(x).convert(spans))
        if split == "reserve":
            y.append(targets(canonical(x, intervals(item.tags)), shown))
    text, summary, simple, counts = map(np.asarray, zip(*rows, strict=True))
    joined = np.column_stack([text, summary])
    if not np.isfinite(joined).all():
        raise ValueError("Nonfinite features")
    return dict(
        text=text.astype("f"),
        multiple=joined.astype("f"),
        surplus=joined.astype("f"),
        simple=simple,
        inputs=counts,
        target=np.asarray(y),
        selected=selected,
        index=inventory(data),
    )


def main():
    seals()
    begin = perf_counter()
    x = examples("reserve")
    y = examples("valid")
    elapsed = perf_counter() - begin
    if len(y["target"]) or x["target"].shape != (1574, 2) or x["target"][:, 0].sum() != 545:
        raise ValueError("Wrong supervision")
    NETS.mkdir(exist_ok=True, parents=True)
    FOLDER.mkdir(exist_ok=True)
    priorities = {}
    fits = []
    for name in LEARN:
        start = perf_counter()
        params = dict(
            iterations=140,
            depth=4,
            learning_rate=0.06,
            l2_leaf_reg=3,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
            random_seed=34237,
        )
        multi = name != "surplus"
        if multi:
            model = CatBoostClassifier(**params)
            model.fit(x[name], x["target"][:, 0])
            scores = model.predict_proba(y[name], thread_count=1)[:, 1]
        else:
            model = CatBoostRegressor(**params)
            model.fit(x[name], x["target"][:, 1])
            scores = model.predict(y[name], thread_count=1)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Missing priorities")
        priorities[name] = scores
        path = NETS / f"{name}.cbm"
        model.save_model(str(path))
        fits.append(
            dict(
                model=name,
                n=len(x[name]),
                columns=x[name].shape[1],
                seconds=perf_counter() - start,
                bytes=path.stat().st_size,
                sha256=digest(path),
            )
        )
    for i, k in enumerate(SIMPLE):
        priorities[k] = y["simple"][:, i]
    order = {k: np.argsort(-priorities[k], kind="stable").astype("i") for k in METHODS}
    ptr, addresses = pack(y["selected"])
    stage = FILE.with_suffix(".stage.npz")
    np.savez(stage, **order, tokens=y["inputs"], index=y["index"], ptr=ptr, addresses=addresses)
    stage.replace(FILE)
    write("referral_fits", fits)
    write(
        "referral_choices",
        [
            dict(
                n=len(y["inputs"]),
                reserve=len(x["inputs"]),
                features_seconds=elapsed,
                local_tokens=y["inputs"].sum(),
                positions=len(addresses),
                orders=len(order),
                sha256=digest(FILE),
            )
        ],
    )
    print("sealed", len(order), len(addresses), round(elapsed, 3), flush=True)


if __name__ == "__main__":
    main()

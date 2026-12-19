"""Conditional losses at the correct address from fitting data only."""

import json
from hashlib import sha256

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.data import squad
from src.dividend import LABELS, QUOTES, Context
from src.dividend_model import HOME, Forecast
from src.rescue_model import HOME as MATCHES
from src.velocity_store import check_seals

from .common import write
from .dividend_data import inputs
from .nearby_data import file_digest, training
from .nearby_fit import fit
from .reader_replay import records

# Use the earlier learner's three fixed random seeds with the same seed across readers.
SEEDS = dict(short="shortfall", gain="repair", harm="paid")


def conditional(observations, short, paid, usable, rows):
    yield "short", observations[usable], short[usable]
    take = rows[usable[rows]]
    delta = paid[usable[rows]] - (1 - short[take])
    yield "gain", observations[take], np.maximum(0.0, delta)
    yield "harm", observations[take], np.maximum(0.0, -delta)


def main():
    check_seals(
        "DIVIDEND-FIT-PLAN",
        "DIVIDEND-FIT-CODE",
        "FEATHER-QUOTE",
        "FEATHER-TEST",
        "RESCUE-FIT",
        "GATHER-MODELS",
        "NEARBY-FIT-CODE",
    )
    data = training()
    require({r["sample"] for r in records("rescue_fit")} == {data.digest}, "Training set changed")
    raw = np.load(MATCHES / "tune.npy")
    require(
        sha256(raw.tobytes()).hexdigest() == records("gather_prepare")[0]["record"],
        "Training word matches changed",
    )
    bag = data.streams.features(data.y, "bag")
    context = Context.make(data.y, bag, raw)
    archive = inputs("tune", data.y, data.streams)
    items = squad("tune")
    i = np.arange(len(data.source))
    rows = data.paid_rows
    rank = data.source.argmax(1)
    has = data.source.any(1)
    _, _, quality, source, _ = development("tune")
    require(
        np.array_equal(archive.rows, i)
        and np.array_equal(source, data.source[rows])
        and np.all(data.source.sum(1) <= 1),
        "Mismatched training examples",
    )
    target = quality[np.arange(len(rows)), rank[rows], 1]
    HOME.mkdir(parents=True, exist_ok=True)
    require(not (HOME / "models.json").exists(), "Already fitted")
    summary = []
    stamps = {}
    tests = []
    for name in QUOTES:
        endpoint = archive.quotes.access(name)
        quote = endpoint(i, rank)
        features = context.inputs(i, rank, quote)
        f = archive.label(items, rank, quote).metrics[:, 1].astype("f").astype(float)
        if name == "main":
            old = quality[np.arange(len(rows)), rank[rows], 0]
            require(np.array_equal(f[rows], old), "Different old word scores")
        for label, x, z in conditional(features, 1 - f, target, has, rows):
            key = name + "-" + label
            file = HOME / (key + ".cbm")
            result = fit(x, z, SEEDS[label], file)
            digest = sha256(x.tobytes() + z.tobytes()).hexdigest()
            summary.append(
                dict(
                    quote=name,
                    label=label,
                    n=len(z),
                    features=x.shape[1],
                    mean=z.mean(),
                    records=digest,
                    sample=data.digest,
                    **result,
                )
            )
            stamps[key] = result["sha"]
            print(
                key, len(z), x.shape[1], round(z.mean(), 5), round(result["seconds"], 2), flush=True
            )
        tests.append(features[:10].copy())
    path = HOME / "models.json"
    path.write_text(json.dumps(stamps, sort_keys=True, indent=2) + "\n")
    for name, x in zip(QUOTES, tests, strict=True):
        require(tuple(Forecast(name).predict(x)) == LABELS, "Missing response")
    write("dividend_fit", [dict(**r, inventory=file_digest(path)) for r in summary])


if __name__ == "__main__":
    main()

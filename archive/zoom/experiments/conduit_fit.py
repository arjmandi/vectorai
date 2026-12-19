"""Learn the loss at one address from the registered on-source fitting set."""

import json
from hashlib import sha256

import numpy as np

from src.beacon import require
from src.beacon_panel import development
from src.conduit_model import HOME, Forecast
from src.data import squad
from src.dividend import LABELS, Context
from src.rescue_model import HOME as MATCHES
from src.velocity_store import check_seals

from .common import write
from .conduit_data import observations
from .dividend_data import inputs
from .dividend_fit import SEEDS, conditional
from .nearby_data import file_digest, training
from .nearby_fit import fit
from .reader_replay import records


def fitting():
    data = training()
    prior = records("dividend_fit")
    raw = np.load(MATCHES / "tune.npy")
    require(
        {r["sample"] for r in prior} == {data.digest}
        and sha256(raw.tobytes()).hexdigest() == records("gather_prepare")[0]["record"],
        "Training set changed",
    )
    old = {r["label"]: int(r["n"]) for r in prior if r["quote"] == "equilibrium"}
    view = inputs("tune", data.y, data.streams)
    context = Context.make(data.y, data.streams.features(data.y, "bag"), raw)
    rows = data.paid_rows
    rank = data.source.argmax(1)
    has = data.source.any(1)
    _, _, quality, source, _ = development("tune")
    require(
        np.array_equal(view.rows, np.arange(len(rank)))
        and np.array_equal(source, data.source[rows])
        and np.all(data.source.sum(1) <= 1),
        "Wrong labels",
    )
    record = observations("tune", data.y).restrict(rank)
    call, descriptions = record.observe(context, rank, True)
    metrics = view.label(squad("tune"), rank, call.packet).metrics
    require(np.array_equal(metrics[:, 2], has), "Reference does not point to this paragraph")
    f = metrics[:, 1].astype("f").astype(float)
    paid = quality[np.arange(len(rows)), rank[rows], 1]
    for name, x in descriptions.items():
        for label, obs, z in conditional(x, 1 - f, paid, has, rows):
            require(len(z) == old[label], "Training count changed")
            yield name, label, obs, z, data.digest


def main():
    check_seals(
        "CONDUIT-READ",
        "CONDUIT-READ-CODE",
        "CONDUIT-FIT-PLAN",
        "CONDUIT-FIT-CODE",
        "DIVIDEND-FIT",
        "DIVIDEND-FIT-CODE",
        "NEARBY-FIT-CODE",
        "GATHER-MODELS",
    )
    path = HOME / "models.json"
    require(not path.exists() and not any(HOME.glob("*.cbm")), "Prior forecasts")
    summary, stamps, tests = [], {}, {}
    same = {}
    for name, label, x, z, sample in fitting():
        key = name + "-" + label
        target = sha256(z.tobytes()).hexdigest()
        require(same.setdefault(label, target) == target, "Label mismatch across views")
        result = fit(x, z, SEEDS[label], HOME / (key + ".cbm"))
        stamps[key] = result["sha"]
        summary.append(
            dict(
                view=name,
                label=label,
                n=len(z),
                features=x.shape[1],
                mean=z.mean(),
                target=target,
                records=sha256(x.tobytes() + z.tobytes()).hexdigest(),
                sample=sample,
                **result,
            )
        )
        print(key, len(z), x.shape[1], round(z.mean(), 6), round(result["seconds"], 2), flush=True)
        tests[name] = x[:10].copy()
    path.write_text(json.dumps(stamps, sort_keys=True, indent=2) + "\n")
    for name, x in tests.items():
        require(tuple(Forecast(name).predict(x)) == LABELS, "Incomplete response")
    write("conduit_fit", [dict(**r, inventory=file_digest(path)) for r in summary])


if __name__ == "__main__":
    main()

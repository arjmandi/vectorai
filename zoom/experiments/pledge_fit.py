"""Distill two decisions from the previous proposal forecasts without opening new labels."""

import json
from hashlib import sha256

import numpy as np

from src.beacon import require, visible_only
from src.data import CACHE, OUT
from src.dividend import Context
from src.dividend_policy import PRIMARY as PREVIOUS
from src.dividend_policy import Opening, plan
from src.nearby import Streams
from src.pledge import KINDS, Proposal, opportunity
from src.rescue_model import HOME as MATCHES
from src.velocity_store import check_seals

from .common import write
from .dividend_data import inputs
from .dividend_estimate import models
from .nearby_data import BANK, file_digest
from .nearby_fit import fit
from .overtake_select import law
from .reader_replay import records
from .rescue_estimate import initial, prepare

HOME = CACHE / "pledge"


def schedule():
    old = plan(json.loads((OUT / "dividend-settings.json").read_bytes()))[PREVIOUS]
    require(
        (old.quote, old.site, old.objective) == ("equilibrium", "probability", "hybrid"),
        "This test must keep the original policy",
    )
    return old


def observations():
    """Rebuild the first observations using only local token arrays and initial responses."""
    with np.load(BANK / "tune_main_anchors.npz") as f:
        head, ids = f["raw"], f["ids"]
    with np.load(CACHE / "tune-rank.npz") as f:
        prior = f["b"][:, :8]
        require(np.array_equal(ids, f["prior"][:, :8]), "Changed retrieval")
    with np.load(BANK / "tune_query.npz") as q, np.load(BANK / "tune_doc.npz") as d:
        stream = Streams(q["ids"], q["ptr"], d["ids"], d["ptr"], ids)
        slots = d["slots"]
    first = stream.dp[ids] + head[:, :, 0].astype(int)
    last = stream.dp[ids] + head[:, :, 1].astype(int) - 1
    y = visible_only(
        dict(
            prior=prior,
            head=head,
            question=np.diff(stream.qp),
            lead=stream.question[stream.qp[:-1]],
            initial=stream.document[first],
            last=stream.document[last],
            lengths=np.diff(stream.dp)[ids],
            starts=slots[first, 0],
            ends=slots[last, 1],
        )
    )
    stream.verify(y, slots)
    with np.load(CACHE / "checks" / "tune-input.npz") as f:
        rows = f["rows"]
        require(
            len(rows) == len(set(rows)) == 3072
            and np.array_equal(f["ids"], ids[rows])
            and all(np.array_equal(t[rows], f[k]) for k, t in y.items()),
            "Tuning features disagree",
        )
    maps = np.load(MATCHES / "tune.npy")
    require(
        sha256(maps.tobytes()).hexdigest() == records("gather_prepare")[0]["record"],
        "Training word matches changed",
    )
    x = prepare(initial(y, stream, maps), 0.75, 1.0)
    context = Context.make(y, stream.features(y, "bag"), maps)
    return Opening(x, law(), context, models()), inputs("tune", y, stream)


def main():
    check_seals(
        "PLEDGE-PLAN",
        "PLEDGE-FIT-CODE",
        "DIVIDEND-SELECT",
        "DIVIDEND-FIT-CODE",
        "DIVIDEND-FIT",
        "FEATHER-QUOTE",
        "RESCUE-FIT",
        "GATHER-MODELS",
        "NEARBY-FIT-CODE",
    )
    base, archive = observations()
    offer = Proposal.make(base, schedule())
    endpoint = archive.quotes.access("equilibrium")
    risk = offer.observe(base, endpoint, offer.available)
    targets = (opportunity(risk, offer.threshold), (risk <= offer.threshold).astype(float))
    require(
        len(offer.x) == 9792
        and np.array_equal(archive.rows, np.arange(9792))
        and np.all(targets[0] <= targets[1]),
        "Invalid training obligations",
    )
    HOME.mkdir(parents=True, exist_ok=True)
    require(not list(HOME.glob("*.cbm")), "Existing PLEDGE forecast")
    rows = []
    for name, target in zip(KINDS[:2], targets, strict=True):
        f = HOME / (name + ".cbm")
        info = fit(offer.x, target, "shortfall", f)
        require(info["sha"] == file_digest(f), "Changed model on reload")
        rows.append(
            dict(
                method=name,
                n=len(target),
                columns=offer.x.shape[1],
                eligible=int(offer.available.sum()),
                level=target.mean(),
                input=sha256(offer.x.tobytes()).hexdigest(),
                target=sha256(target.tobytes()).hexdigest(),
                **info,
            )
        )
        print(name, rows[-1]["level"], info["seconds"], flush=True)
    write("pledge_fit", rows)


if __name__ == "__main__":
    main()

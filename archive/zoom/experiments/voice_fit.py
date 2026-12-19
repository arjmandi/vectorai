"""Learn a single query-free distribution per chapter, using only training books."""

import json
import sys
from time import perf_counter as clock

import numpy as np
import torch

from src.portrait import ensure
from src.velocity_store import check_seals
from src.voice_encoder import digest, normalize
from src.voice_fit import EPOCHS, SEED, STEP, Attention, augment, objective, owner

from .common import write
from .reader_replay import records
from .voice_encode import HOME, books, load, load_array, location

FEATURES = 219
FILE = HOME / "direction.npz"
KEYS = ("objective", "cross_entropy", "cosine", "kl", "accuracy")


def extract(part, bid, edition, meta, resources):
    from .distinction_fit import inputs

    terms, ensemble, models = resources
    src = inputs(part, bid, edition, ensemble, terms)
    idx, ptr, u = load_array(location(part, bid, "src"), meta)
    ensure(
        np.array_equal(idx, src.order) and list(zip(ptr[:-1], ptr[1:], strict=True)) == src.ranges
    )
    f = models(src.x)
    x = augment(u, ptr, src, f)
    return src, ptr, u, f, x


def setup():
    from .address_data import Estimate
    from .distinction_fit import Models
    from .story_fit import Forecast

    return Estimate(), Forecast("flow"), Models()


def features_path(bid):
    ensure(bid.isdecimal())
    return HOME / ("train-" + bid + "-features.npz")


def catalog(pilot):
    if pilot:
        paths = [
            location("train", bid, kind)
            for bid, _, _ in books("train")[:2]
            for kind in ("src", "ref")
        ]
        rows = [json.loads(path.with_suffix(".json").read_bytes()) for path in paths]
        ensure(len({v["model"] for v in rows}) == 1)
    else:
        check_seals("VOICE-ARRAYS")
        rows = records("voice_encoding")
    lookup = {(r["book"], r["kind"]): r for r in rows if r["split"] == "train"}
    ensure(len(lookup) == (4 if pilot else 256))
    return lookup


def build(pilot):
    start = clock()
    deck = catalog(pilot)
    resources = setup()
    table = []
    total = np.zeros(FEATURES)
    square = np.zeros(FEATURES)
    count = 0
    for bid, n, _ in books("train")[: 2 if pilot else None]:
        t = clock()
        src, p, u, _, x = extract("train", bid, load("train", bid), deck[bid, "src"], resources)
        _, pr, refs = load_array(location("train", bid, "ref"), deck[bid, "ref"])
        ensure(len(pr) == len(p) == n + 1 and len(x) == len(u))
        total += x.sum(0, dtype="d")
        square += np.einsum("ij,ij->j", x, x, dtype="d")
        count += len(x)
        path = features_path(bid)
        np.savez_compressed(path, x=x, cost=src.cost.astype("f"), ptr=p, labels=pr)
        table.append(
            dict(
                book=bid,
                n=n,
                units=len(x),
                refs=len(refs),
                bytes=path.stat().st_size,
                sha=digest(path),
                seconds=clock() - t,
            )
        )
        if (len(table) - 1) % 8 == 0:
            print("inputs", bid, len(table), count, round(clock() - start, 3), flush=True)
    mu = total / count
    sd = np.sqrt(np.maximum(1e-10, square / count - mu**2))
    if not pilot:
        ensure(len(table) == 128 and count == 602479 and sum(r["refs"] for r in table) == 7623)
        write("voice_features", table)
    return table, mu, sd


def standard(x, mu, sd):
    out = np.clip((x - mu) / sd, -6, 6).astype("f")
    ensure(np.isfinite(out).all())
    return out


def sample(bid, mu, sd):
    with np.load(features_path(bid)) as f:
        x = standard(f["x"], mu, sd)
        cost = torch.from_numpy(f["cost"])
        p = f["ptr"]
        q = f["labels"]
    with np.load(location("train", bid, "src")) as f, np.load(location("train", bid, "ref")) as g:
        ensure(np.array_equal(p, f["ptr"]) and np.array_equal(q, g["ptr"]))
        u = torch.from_numpy(normalize(f["x"]).astype("f"))
        z = torch.from_numpy(normalize(g["x"]).astype("f"))
    return torch.from_numpy(x), (u, cost, owner(p), z, owner(q), len(p) - 1)


def epoch(net, order, mu, sd, opt):
    metrics = []
    start = clock()
    for bid in order:
        x, pack = sample(bid, mu, sd)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(opt is not None):
            loss, trace = objective(*pack, net(x))
        if opt is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        metrics.append(trace.numpy())
    mean = np.asarray(metrics, float).mean(0)
    ensure(np.isfinite(mean).all())
    return dict(**dict(zip(KEYS, mean, strict=True)), seconds=clock() - start)


def restore(path):
    model = Attention()
    with np.load(path) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
        mu, sd = f["mu"], f["sd"]
    ensure(mu.shape == sd.shape == (FEATURES,) and np.isfinite(mu).all() and (sd > 0).all())
    return model.eval(), mu, sd


def fit(pilot):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(SEED)
    start = clock()
    table, mu, sd = build(pilot)
    done = clock()
    names = [r["book"] for r in table]
    net = Attention()
    opt = torch.optim.AdamW(net.parameters(), lr=STEP)
    schedule = [
        ("before", None),
        *((i + 1, opt) for i in range(2 if pilot else EPOCHS)),
        ("after", None),
    ]
    results = []
    for label, optimizer in schedule:
        order = names if optimizer is None else [names[i] for i in rng.permutation(len(names))]
        report = epoch(net, order, mu, sd, optimizer)
        print(label, *(round(float(v), 5) for v in report.values()), flush=True)
        results.append(dict(epoch=label, books=len(names), **report))
    path = HOME / "pilot.npz" if pilot else FILE
    np.savez(path, mu=mu, sd=sd, **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    model, mean, sigma = restore(path)
    ensure(np.array_equal(mean, mu) and np.array_equal(sigma, sd))
    case, _ = sample(names[0], mean, sigma)
    with torch.inference_mode():
        ensure(torch.equal(net(case), model(case)))
    info = dict(
        books=len(names),
        seed=SEED,
        epochs=len(results) - 2,
        parameters=sum(t.numel() for t in net.parameters()),
        prep=done - start,
        fit=clock() - done,
        sha=digest(path),
        bytes=path.stat().st_size,
    )
    if not pilot:
        write("voice_fit", results)
        write("voice_model", [info])
    print("verified", info, flush=True)


def fitted():
    check_seals("VOICE-FIT")
    meta = records("voice_model")
    ensure(len(meta) == 1 and meta[0]["sha"] == digest(FILE))
    torch.set_num_threads(1)
    return restore(FILE)


if __name__ == "__main__":
    ensure(sys.argv[1:] in (["pilot"], ["run"]))
    check_seals(
        "VOICE-PLAN",
        "VOICE-ENCODER",
        "VOICE-FIT-PLAN",
        "VOICE-FIT-CODE",
        "DISTINCTION-SIGNALS",
        "DISTINCTION-FIT",
        "EMPHASIS-LOCAL",
        "PORTRAIT-WRITER",
    )
    fit(sys.argv[1] == "pilot")

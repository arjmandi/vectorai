"""Allow cheaper serving methods to load just the weights that they use."""

import zlib
from time import perf_counter

import orjson

from src.two_linear import Linear
from src.two_memory import Vocabulary
from src.two_reader import Reader
from src.twowiki import HOME

from .two_titles import get


def load(
    release,
    route="learned",
    policy="joint",
    mode="combo",
    history=True,
    weight=0.75,
    gate=2.0,
    complete=False,
):
    if release not in ("apr", "dec"):
        raise ValueError(release)
    start = perf_counter()
    keys = {"count": "count-fit"}
    if route != "literal" or complete:
        keys["title"] = "title-fit"
    if route in ("learned", "quick", "all_edges", "marginal", "separate") or complete:
        keys["link"] = "transition"
    buy = policy != "none"
    early = policy not in ("long", "full")
    if buy or complete:
        keys["sent"] = "sent-fit" if release == "apr" else "sent-dec-fit"
        for k in ("vocab", "lookup", "plain", "combo"):
            if complete or k == mode:
                keys[k] = k + "-" + release
    if complete or policy in ("joint", "risk", "whole", "gain"):
        for k in ("fast", "help", "hurt"):
            keys[k] = f"decision-{k}-{release}"
    models = {k: get(atom) for k, atom in keys.items()}
    files = [atom + ".cbm" for atom in keys.values()]
    linear = None
    if complete or early or (buy and mode in ("plain", "combo")):
        linear = Linear.load(release)
        files.append(f"linear-{release}.npz")
    records = complete or (history and early) or (buy and mode in ("combo", "lookup"))
    if records:
        files.append(f"observed-{release}.zlib")
    if complete or (buy and mode != "base"):
        memory = Vocabulary.load(release, records)
        files.append(f"freq-{release}.npz")
    elif records:
        data = (HOME / f"observed-{release}.zlib").read_bytes()
        memory = Vocabulary(None, orjson.loads(zlib.decompress(data)))
    else:
        memory = Vocabulary(None, {})
    model = Reader(models, linear, memory, weight, gate)
    elapsed = perf_counter() - start
    return model, dict(
        load=elapsed, bytes=sum((HOME / f).stat().st_size for f in files), files=len(files)
    )

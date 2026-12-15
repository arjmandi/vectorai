"""Load only the assets required for one live query contract."""

from time import perf_counter

from src.data import CACHE, RESULTS
from src.fact_answer import Dictionary, date
from src.fact_cache import Library
from src.fact_codec import tokenizer
from src.fact_dispatch import Dispatcher
from src.fact_edges import atom, intro
from src.fact_history import Registry
from src.fact_labels import bare
from src.fact_live import Session
from src.two_edges import bio
from src.two_reader import Reader
from src.two_titles import article, title
from src.twowiki import HOME

from .fact_aliases import TRAIN_NAMES
from .fact_data import WORK
from .fact_encode import trained
from .fact_forms import forms
from .fact_gate import prices
from .fact_history import REGISTRY
from .fact_lists import label
from .fact_stack import lexicon
from .fact_targets import DEEP, RESPONSES, gate
from .two_titles import get

GRAPH = {"title": "title-fit", "count": "count-fit", "link": "transition"}


def reset():
    for table in (date, atom, intro, bare, bio, article, title):
        table.cache_clear()


def checkpoint(method):
    mode, epoch = method.split("-")
    if mode in ("span", "line"):
        return WORK / f"fact_{mode}_6_512_{epoch}.safetensors"
    name = mode.rstrip("0123456789")
    width, depth = (64, 4) if mode.endswith("64") else (128, 6)
    return WORK / f"{name}_{width}_{depth}_1856_{epoch}.safetensors"


def assets(release, config, thread_count=2, loaded=None):
    if loaded is None:
        loaded = {}
    start = perf_counter()
    files = set()

    def use(path, call):
        files.add(path)
        if path not in loaded:
            loaded[path] = call()
        return loaded[path]

    def tree(name):
        return use(HOME / f"{name}.cbm", lambda: get(name))

    def predictor(method):
        import torch

        model = use(checkpoint(method), lambda: trained(method, thread_count, True))
        files.add(CACHE / "msmarco/model.safetensors")

        @torch.inference_mode()
        def infer(ids, flags):
            x = torch.from_numpy(ids.astype("l"))
            y = torch.from_numpy(flags.astype("l"))
            return model(x, y).numpy()

        return infer

    models = {k: tree(name) for k, name in GRAPH.items()}
    mapping = use(WORK / "fit-patterns.json", forms)
    history = use(REGISTRY, lambda: Registry.load(REGISTRY))
    dictionary = use(TRAIN_NAMES, lambda: Dictionary.load(TRAIN_NAMES))
    route = Dispatcher(
        mapping, history, Reader(models, None, None), tree("property-route"), config.route
    )
    writer = teacher = selector = terms = bills = None
    price = 0.0
    if config.method != "memory":
        tok = use(CACHE / "msmarco/tokenizer.json", tokenizer)
        writer = Library(predictor(config.writer), config.mode, tokenizer=tok)
    if config.method in ("joint", "confidence", "risk", "many"):
        terms = use(WORK / "phrases.zst", lexicon)
    if config.method == "many":
        selector = tree(label(release, config.writer))
    if config.method in ("joint", "confidence", "risk", "all"):
        teacher = Library(predictor(DEEP), "pair", tokenizer=tok)
    if config.method in ("joint", "confidence", "risk"):
        bills = [tree(gate(release, k)) for k in RESPONSES]
        price = use(RESULTS / f"fact_{release}_prices.csv", lambda: prices(release))[
            config.method, 5
        ]
    obj = Session(
        config, route, history, dictionary, writer, terms, selector, teacher, bills, price
    )
    stats = dict(
        seconds=perf_counter() - start,
        files=len(files),
        storage=sum(p.stat().st_size for p in files),
    )
    return obj, stats

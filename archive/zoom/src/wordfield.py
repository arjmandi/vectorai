"""Compile the optional native query index and return exact text locations."""

import importlib.util
import os
import subprocess
import sys
import sysconfig
from dataclasses import dataclass

import numpy as np

from .data import CACHE, ROOT
from .index import terms
from .literary import COMMON, QUOTED, quote

SPACED = ("full_dp", "scan_dp", "radius_dp", "lazy_dp", "until_dp", "greedy_dp", "overlap")

MODES = (
    "dense",
    "events_only",
    "radius",
    "adaptive",
    "fallback",
    "lexical",
    "certified",
    "unpruned",
    "first",
    "three",
)


def engine():
    import pybind11

    CACHE.mkdir(exist_ok=True)
    file = CACHE / ("_wordfield" + sysconfig.get_config_var("EXT_SUFFIX"))
    src = ROOT / "native/novel.cpp"
    if not file.exists() or file.stat().st_mtime < max(
        src.stat().st_mtime,
        (src.parent / "waves.cpp").stat().st_mtime,
        (src.parent / "spacing.hpp").stat().st_mtime,
    ):
        args = [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-ffp-contract=off",
            "-fvisibility=hidden",
            "-shared",
            "-fPIC",
        ]
        if sys.platform == "darwin":
            args.extend(["-undefined", "dynamic_lookup"])
        args.extend(
            [
                "-I" + sysconfig.get_path("include"),
                "-I" + pybind11.get_include(),
                str(src),
                "-o",
                str(file),
            ]
        )
        subprocess.run(args, check=True)
    spec = importlib.util.spec_from_file_location("_wordfield", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize(text):
    return " ".join(terms(text))


def prepare(left, right):
    return [
        v
        for text in (left, right)
        for v in [normalize(text), normalize(" ".join(QUOTED.findall(text)))]
    ]


@dataclass(frozen=True)
class Excerpt:
    book: str
    first: int
    stop: int
    anchor: int
    score: float
    quote: str


class Library:
    def __init__(self, source, module=None):
        if not source or not all(len(v) >= 5 and not isinstance(v, str) for v in source.values()):
            raise ValueError("Provide at least five sentences for each source")
        self.table = (module or engine()).Index(COMMON)
        self.names = list(source)
        self.texts = {k: tuple(v) for k, v in source.items()}
        for s in self.texts.values():
            self.table.insert([normalize(s0) for s0 in s])
        self.table.seal()
        self.bounds = np.array(self.table.offsets)
        assert np.array_equal(np.diff(self.bounds), [len(v) for v in self.texts.values()])

    def search(self, inputs, k=8, width=5, mode="adaptive"):
        if not (1 <= width <= 5 and 1 <= k <= min(self.bounds[-1], 64)):
            raise ValueError("Invalid depth or excerpt width")
        queries = [prepare(*v) for v in inputs]
        if mode in SPACED:
            if k != 8 or width != 5:
                raise ValueError("The disjoint kernel uses eight windows of five sentences")
            loc, z, stats = self.table.separated(queries, SPACED.index(mode))
        else:
            loc, z, stats = self.table.select(queries, k, MODES.index(mode))
        books = np.searchsorted(self.bounds[1:], loc, side="right")
        out = []
        for marks, scores, titles in zip(loc, z, books, strict=True):
            view = []
            for a, x, h in zip(marks, scores, titles, strict=True):
                if a < 0:
                    continue
                doc = self.names[h]
                position = int(a - self.bounds[h])
                passage = self.texts[doc]
                li, hi = quote(position, width, len(passage))
                view.append(Excerpt(doc, li, hi, position, float(x), " ".join(passage[li:hi])))
            out.append(view)
        return out, loc, z, stats

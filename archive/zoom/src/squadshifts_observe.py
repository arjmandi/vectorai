"""Separate verified observations from the full-response archive and the annotation source."""

from dataclasses import dataclass

import numpy as np

from .beacon import FIELDS, locate, require, validate_paid, visible_only
from .beacon_record import digest
from .conduit_input import Quote
from .dividend import One, valid
from .gather import Map, Tokens, normalized
from .nearby import Streams
from .squadshifts import HOME, PANELS

LIGHT = ("exchange", "equilibrium", "step")
SECOND = ("equilibrium_locator", "step_locator")
KINDS = (*LIGHT, *SECOND)


def folder(panel):
    require(panel in (*PANELS, "design"), "Different domain")
    return HOME / panel


def load_paid(panel, row, y):
    f = folder(panel) / "paid.npy"
    require(panel == row["panel"] and digest(f) == row["paid_sha"], "Untrusted responses")
    return validate_paid(y, np.load(f))


@dataclass(frozen=True)
class State:
    y: dict
    words: Streams
    spans: np.ndarray
    query: np.ndarray | None = None
    reference: np.ndarray | None = None
    code: np.ndarray | None = None
    terms: np.ndarray | None = None

    @classmethod
    def load(cls, panel, row, expand=False):
        root = folder(panel)
        x = root / "unpaid.npz"
        d = root / "index" / "tokens.npz"
        u = root / "index" / "terms.npy"
        require(
            row["panel"] == panel
            and digest(x) == row["unpaid_sha"]
            and digest(d) == row["token_sha"]
            and digest(u) == row["terms_sha"],
            "Untrusted input",
        )
        with np.load(x) as q, np.load(d) as t:
            require(set(q) == {*FIELDS, "token", "ref", "code", "ids"}, "Extra observation")
            y = visible_only(q)
            ptr = np.r_[0, np.cumsum(y["question"])]
            spans = t["spans"]
            words = Streams(q["token"], ptr, t["token"].astype("i"), t["ptr"], q["ids"]).verify(
                y, spans
            )
            require(
                len(words.addresses) == int(row["n"])
                and len(t["ptr"]) == 1 + int(row["documents"]),
                "Wrong data size",
            )
            if expand:
                return cls(
                    y,
                    words,
                    spans,
                    q["code"],
                    q["ref"],
                    t["code"].astype("f2") * t["scale"],
                    normalized(np.load(u)),
                )
            return cls(y, words, spans)

    def inputs(self):
        w = self.words
        require(
            self.query is not None
            and self.terms is not None
            and self.code is not None
            and self.reference is not None
            and self.query.shape == (len(w.question), 384)
            and self.reference.shape == (len(w.addresses), 384)
            and self.code.shape == (len(w.document), 96)
            and self.terms.shape == (len(w.document), 64),
            "No document code",
        )
        q, g = Map().forward(self.query, True)
        return Tokens(q, g, w.qp, self.terms, w.dp).checked(self.y, w.addresses)


class Replies:
    """On-demand response for one requested source only, including the locator control."""

    def __init__(self, y, record):
        require(set(record) == {*KINDS, "pointer", "extra", "maps"}, "Unexpected observations")
        self.y = y
        self.n = len(y["question"])
        self.proposal = Quote.load(
            dict(pointer=record["pointer"], packet=record["exchange"], extra=record["extra"]),
            y["lengths"],
        )
        self.j = self.proposal.pointer
        self.lead = locate(y)
        self.maps = record["maps"]
        require(
            self.maps.shape == (self.n, 8, 75) and np.isfinite(self.maps).all(),
            "Missing word evidence",
        )
        self._data = {s: record[s] for s in KINDS}
        same = self.j == self.lead
        for k, r in self._data.items():
            pos = self.lead if k in SECOND else self.j
            valid(r, y["lengths"][np.arange(self.n), pos])
            if k in SECOND:
                require(
                    np.array_equal(r[same], self._data[k.removesuffix("_locator")][same]),
                    "Changed response for the same location",
                )

    @property
    def quotes(self):
        return self

    def access(self, name):
        require(name in KINDS, "Unobserved proposal")
        pos = self.lead if name in SECOND else self.j

        def read(i, j):
            require(np.array_equal(j, pos[i]), "Unobserved address")
            return self._data[name][i]

        return One(self.y["lengths"], read)

    def record(self, method):
        if method == "main":
            return self.y["head"][np.arange(self.n), self.j], self.j
        p = self.lead if method in SECOND else self.j
        return self.access(method)(np.arange(self.n), p), p

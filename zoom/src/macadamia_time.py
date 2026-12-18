"""Frozen services, assignments and cost clocks. Inputs are unmarked strings."""

from dataclasses import dataclass

import numpy as np

from .cashew import HOME
from .guten import check
from .macadamia_work import TRIALS
from .queue_budget import ALL

SEED = 173061
OLD_SEED = 871319
BUDGETS = (1535, 1472, 1504, 1775)


@dataclass(frozen=True)
class Trial:
    family: str
    name: str
    mode: str

    @property
    def key(self):
        return f"{self.family}_{self.name}_{self.mode}"

    def limit(self, n):
        check(n in (17, 2048) and self.family == "adaptive")
        return max(1, round(n * int(self.name) / 2048))

    @property
    def index(self):
        if self.family == "legacy":
            if self.name == "eight":
                return "direct"
            if self.name == "earlier":
                return "single"
        return "eager" if self.mode == "eager" else "plain"


PROGRAMS = (
    *(Trial("fixed", name, mode) for name, mode in TRIALS),
    *(Trial("legacy", name, "old") for name in ALL),
    *(Trial("adaptive", str(b), "eager") for b in BUDGETS),
)
MAIN = Trial("adaptive", "1535", "eager")
ALL_EIGHT = Trial("legacy", "eight", "old")


def order(rep):
    check(rep in (0, 1, 2))
    seq = np.random.default_rng(SEED).permutation(len(PROGRAMS))
    if rep == 0:
        return PROGRAMS
    return tuple(PROGRAMS[i] for i in (seq if rep == 1 else seq[::-1]))


def archive(stage, rep, trial):
    check(stage in ("pilot", "check") and trial in PROGRAMS and rep in (1, 2))
    return HOME / f"compare_{stage}_{rep}_{trial.key}.npz"


def report(t, z, m):
    tag = z["response" if t.family == "legacy" else "tags"]
    reads = int(tag[:, 3].sum())
    tokens = int(tag[:, 4].sum())
    if t.family == "legacy":
        a, b, c = m["calls"], m["tokens"], m["padded"]
        d = m["proposals"]
        internal = m["elapsed"]
    elif t.family == "fixed":
        a, b, c = m["reads"], m["full_tokens"], m["full_padded"]
        d = m["compact"]
        internal = m["service"]
    else:
        a, b, c = m["reads"], m["paid_pieces"], m["paid_padded"]
        d = m["compact"]
        internal = m["service"]
        check(reads <= t.limit(len(tag)))
    check(reads == a and tokens == b and c >= tokens and internal > 0)
    check(tag.shape == (m["n"], 6))
    return dict(n=len(tag), calls=reads, active=tokens, padded=c, proposals=d, internal=internal)


def close_receipt(z, t):
    """Reuse the previous receipt format, with unvisited floating entries set to zero."""
    if t.family == "legacy" and "paid" in z:
        a = z["paid"]
        nan = np.isnan(a)
        check(np.array_equal(nan.any(2), nan.all(2)))
        check(np.array_equal((~nan[:, :, 0]).sum(1), z["response"][:, 3]))
        z = dict(z, paid=np.where(nan, 0.0, a))
    check(all(np.isfinite(v).all() for v in z.values()))
    return z


def build(path, t, assets, docs):
    from .cashew_record import Record
    from .macadamia_live import build as record
    from .queue_live import create

    if t.index in ("single", "direct"):
        index, extra, metrics = create(path, assets.base.nets, docs, t.index)
        return Record(index, extra, None), dict(metrics, context_bytes=0)
    return record(path, assets, docs, t.index)


def serve(t, record, assets, legacy, asks, tokenize):
    from . import cashew_run, macadamia_live, queue_live
    from .recovery_device import RecoveryReader

    if t.family == "fixed":
        replies, z, m = macadamia_live.serve(t.name, t.mode, record, assets, asks, tokenize)
        ids = z["ids"]
        tags = z["tags"]
    elif t.family == "legacy":
        models, recipe, old = legacy
        if t.name == "earlier":
            out = queue_live.previous(RecoveryReader(record.index, recipe, old, 32), asks)
        else:
            out = queue_live.timed(t.name, record.index, record.secondary, models, asks, OLD_SEED)
        replies, z, m = out.replies, out.details, out.costs
        ids = z["ids"]
        tags = z["response"]
    else:
        check(t.family == "adaptive")
        out = cashew_run.serve(record, assets.base, asks, tokenize, t.limit(len(asks)))
        ids = out.request.ids
        replies, z, m = out.replies, out, out.metrics
        tags = out.tags
    check(len(replies) == len(asks) == m["n"])
    check(np.array_equal(tags, queue_live.check_text(record.index, replies, ids)))
    return z, m

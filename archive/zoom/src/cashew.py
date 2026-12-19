"""Deployment assets with no reference answers, retrieval positions or stored purchases."""

import json
from dataclasses import dataclass

import numpy as np

from .cherry import Calibration
from .data import CACHE
from .guten import check
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals
from .yew_record import fingerprint

HOME = CACHE / "cashew"
STAGES = ("pilot", "check")
MODEL = HOME / "model.npz"
KEYS = ("center", "scale", "beta", "true", "false")


@dataclass(frozen=True)
class Parameters:
    fit: Calibration
    law: tuple

    @classmethod
    def load(cls):
        check_seals("CASHEW-ASSETS")
        (r,) = table("cashew_parameters")
        check(digest(MODEL) == r["sha"])
        with np.load(MODEL) as z:
            return cls.make(dict(z))

    @classmethod
    def make(cls, z):
        check(set(z) == set(KEYS))
        center, scale, beta, a, b = (z[k] for k in KEYS)
        check(center.shape == scale.shape == (80,) and beta.shape == (81,) and (scale > 0).all())
        check(all(np.isfinite(s).all() and s.dtype == np.float64 for s in z.values()))
        check(a.shape == (2980,) and b.shape == (21596,))
        check((np.diff(a) >= 0).all() and (np.diff(b) >= 0).all())
        return cls(Calibration(center, scale, beta), (a, b))


def path(stage):
    check(stage in STAGES)
    return HOME / (stage + ".json")


def load(stage):
    check_seals("CASHEW-ASSETS")
    (r,) = [t for t in table("cashew_inputs") if t["stage"] == stage]
    check(r["sha"] == digest(path(stage)))
    v = json.loads(path(stage).read_text())
    check(set(v) == {"questions", "documents"})
    docs, asks = v["documents"], v["questions"]
    check(len(docs) == int(r["docs"]) and len(asks) == len(set(asks)) == int(r["n"]))
    check(all(isinstance(t, str) and t.strip() for t in docs + asks))
    check(fingerprint(docs) == r["doc_hash"] and fingerprint(asks) == r["question_hash"])
    return docs, asks


def bill(width, request):
    """Match the live writer's two added f16 arrays, excluding container headers."""
    check(width > 0 and request > 0)
    return 2 * 384 * (int(width) + int(request))

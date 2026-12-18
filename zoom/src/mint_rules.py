"""Final adjudication after a paid prefix. All candidate addresses have already been exposed."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logit

from .data import CACHE
from .guten import check
from .lychee import ARMS, MODES, OPEN
from .lychee_grade import CATALOG, constants
from .mint import TAGS
from .papaya_order import prob
from .quince import NAMES, PREMIUMS
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

NAMESP = ("main_48", "step", "direct", "original")
PATHS = tuple(constants()[name][0] for name in NAMESP)
POST = ("prior",) + tuple(f"{tag}_{k}" for tag in ("rich", "weak", "blend") for k in (1, 2, 4))
PREM = ((0, 0), (2, 2), (2, 8), (2, 32))
CREDIT = ("unit", "peak", "expected", "split", "warm")
SCOPE = ("own", "all")
VALUE = (0.0, 0.5, 2.0)
KEEP = (1.0, 1.1)
RULES = tuple(product(POST, PREM, CREDIT, SCOPE, VALUE, KEEP))
DEFAULT = ("blend_4", (2, 8), "expected", "all", 0.5, 1.0)
MAIN = RULES.index(DEFAULT)
DEPTH = 8
N = len(RULES)
check(N == 2400)


def info(a, i):
    q, (u, v), kind, scope, credit, bonus = RULES[i]
    return dict(
        acquisition=NAMESP[a],
        entry=int(i),
        posterior=q,
        u=u,
        v=v,
        credit=kind,
        scope=scope,
        location=credit,
        bonus=bonus,
    )


def posteriors(p, q, seen):
    check(q.shape == (2, *p.shape) and p.shape == seen.shape)
    check(((0 < p) & (p < 1)).all() and ((0 < q) & (q < 1)).all())
    old = np.log(p)
    rich, weak = logit(np.where(seen[None], q, 0.5))
    out = [p]
    for belief in (rich, weak, 0.75 * rich + 0.25 * weak):
        delta = np.where(seen, belief - logit(p), 0.0)
        for t in (0.25, 0.5, 1.0):
            out.append(np.where(seen, np.exp(old + t * delta), p))
    z = np.stack(out)
    check(np.isfinite(z).all() and (z > 0).all())
    return z


def rank(x, visible, incumbent, bonus):
    # x is [catalogue item, request, possible output].
    check(visible.shape == x.shape[1:] and incumbent.shape == (len(visible),))
    i = np.arange(len(visible))
    check(visible[i, incumbent].all() and np.isfinite(x).all())
    y = np.where(visible[None], x, -np.inf)
    first = y.argmax(2)
    best = np.take_along_axis(y, first[..., None], axis=-1)[..., 0]
    return np.where(y[:, i, incumbent] * bonus >= best, incumbent, first).astype("u1")


@dataclass
class Panel:
    leader: np.ndarray
    paid: np.ndarray
    eligible: np.ndarray
    incumbent: np.ndarray
    source: np.ndarray
    likelihood: np.ndarray
    agreement: np.ndarray
    estimates: np.ndarray
    cheap: np.ndarray
    premium: np.ndarray

    @classmethod
    def load(cls, method, level, q, paths, inputs):
        o, h, *_ = CATALOG[PATHS[method]]
        mode, name, _ = OPEN[o]
        tag = TAGS.index(name)
        m = MODES.index(mode)
        reader = ARMS[h][0]
        leader = inputs["leader"].astype(int)
        n = len(leader)
        check(1 <= level <= 8)
        seen = np.argsort(paths["order"][h], axis=1) < level
        allowed = np.column_stack([seen, np.ones(n, bool)])
        incumbent = paths["win"][h, :, level - 1].astype(int)
        p = prob(q["source"][NAMES.index("blend_75")])
        check(np.array_equal(leader, p.argmax(1)) and allowed[np.arange(n), incumbent].all())
        relation = np.zeros((n, 9, 9))
        relation[:, :8, :8] = inputs["agreement"][reader]
        relation[:, :8, 8] = relation[:, 8, :8] = inputs["affinity"][reader, :, m, tag]
        relation[:, 8, 8] = inputs["nonempty"][:, m, tag]
        w = np.stack([q["premium"][PREMIUMS.index(t)] for t in PREM])
        return cls(
            leader,
            seen,
            allowed,
            incumbent,
            p,
            inputs["posterior"][reader],
            relation,
            inputs["reliability"][reader],
            inputs["qoverlap"][m, tag],
            w,
        )

    def inputs(self, edit):
        likelihood, estimates, agreement = self.likelihood, self.estimates, self.agreement
        if edit:
            likelihood = np.where(self.paid[None], likelihood, 0.125)
            estimates = np.where(self.paid[:, :, None], estimates, 0.333)
            agreement = np.where(
                self.eligible[:, :, None] & self.eligible[:, None, :], agreement, 0.456
            )
        p = posteriors(self.source, likelihood, self.paid)
        m = (p[:, None] * self.premium[None]).reshape(-1, len(self.source), 8)
        i = np.arange(len(self.source))
        address = np.concatenate([m, m[:, i, self.leader, None]], axis=2)
        similarity = np.where(self.eligible[:, :, None] & self.eligible[:, None, :], agreement, 0.0)
        same = np.broadcast_to(np.eye(9, dtype=bool), similarity.shape).copy()
        same[i, 8, self.leader] = same[i, self.leader, 8] = True
        shared = self.paid[i, self.leader]
        quality = []
        for j in (None, 1, 4, 4, 5):
            u = np.where(self.paid, 1.0 if j is None else estimates[:, :, j], 0.0)
            v = np.ones(len(u)) if j is None else self.cheap
            if len(quality) >= 3:
                u[i, self.leader] *= 0.5
                v = np.where(shared, 0.5 * v, v)
            else:
                v = np.where(shared, 0.0, v)
            quality.append(np.column_stack([u, v]))
        return address, similarity, same, quality

    def decide(self, edit=False):
        address, similarity, same, quality = self.inputs(edit)
        n = len(self.source)
        result = np.empty((len(address), len(CREDIT), len(SCOPE), len(VALUE), len(KEEP), n), "u1")
        for t, u in enumerate(quality):
            prior = address * u[None]
            for j, y in enumerate((similarity * same, similarity)):
                word = np.einsum("qij,aqj->aqi", y, prior)
                for k, c in enumerate(VALUE):
                    merit = word + c * address
                    for h, b in enumerate(KEEP):
                        result[:, t, j, k, h] = rank(merit, self.eligible, self.incumbent, b)
        flat = result.reshape(N, n)
        check(self.eligible[np.arange(n), flat].all())
        return flat


def file(stage):
    check(stage in ("pilot", "tune", "check"))
    return CACHE / "mint" / (stage + "-rules.npz")


def reopen(stage):
    check_seals("MINT-" + stage.upper() + "-RULES")
    rows = table("mint_" + stage + "_rules")
    f = file(stage)
    check({r["sha"] for r in rows} == {digest(f)})
    with np.load(f) as z:
        a = z["choices"]
    check(a.shape[:3] == (len(PATHS), 8, N) and a.max() <= 8)
    return a

"""Direct and integral fits with a paired short-menu substitution at fixed weights."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .guten import check
from .lantana_field import STATS
from .lantana_options import BLOCKS, FIT, FORMS, STREAMS, Spec
from .lavender import histories
from .lavender_fit import affine, boosted, normalized, optimum, ordinary
from .palmetto import verify
from .palmetto_options import COLUMNS
from .palmetto_solve import logrecord
from .tamarind import fingerprint

GROUPED = COLUMNS.index("english_grouped")


@dataclass(frozen=True)
class Evidence:
    scores: np.ndarray
    words: np.ndarray
    sizes: np.ndarray
    field: dict

    def audit(self):
        verify(self.scores, self.words)
        n = len(self.scores)
        check(self.sizes.shape == (n, 4) and (self.sizes[:, 0] == 0).all())
        check((np.diff(self.sizes, axis=1) >= 0).all())
        check(np.array_equal(np.diff(self.sizes, axis=1) == 0, np.diff(self.words, axis=1) == 0))
        check(set(self.field) == set(STATS))
        for k, d in STATS.items():
            f = self.field[k]
            check(f.shape == (n, 4, d) and np.isfinite(f).all())
            same = np.diff(self.words, axis=1) == 0
            check(np.array_equal(f[:, 1:][same], f[:, :-1][same]))
        exact = self.sizes <= 3
        check(np.array_equal(self.field["energy"][exact], self.field["shortcut"][exact]))

    def history(self, base):
        check(base in STREAMS)
        s = self.scores if base == "many" else self.scores[:, :, [GROUPED]]
        x = (s[:, :, :, :2] - s[:, :, :, 2, None]).reshape(*s.shape[:2], -1)
        z = np.concatenate((x, self.words[:, :, None] / 224.0), axis=-1)
        return histories(z[:, :, None, :], self.words).reshape(len(x), 4, -1)

    def inputs(self, h, form, ix, training):
        blocks = ()
        if form != "history":
            blocks = ("geometry",)
            if form != "geometry":
                blocks += (
                    BLOCKS
                    if form == "together"
                    else ("shortcut" if form == "substitute" else form,)
                )
        start = 1 if training else 0

        def chunk(a):
            y = a[ix, start:]
            return y.reshape(-1, y.shape[-1])

        return np.concatenate([chunk(h), *(chunk(self.field[k]) for k in blocks)], axis=1)


def estimate(a, z, truth, kind, rho, start):
    result = None
    if kind == "ridge":
        beta = ordinary(a, truth, rho)
    elif kind == "tree":
        trained = boosted(a[:, :-1], truth, int(rho))
        values = trained.predict(z[:, :-1], num_threads=1, raw_score=True)
        return values, sha256(trained.model_to_string().encode()).hexdigest(), None
    else:
        init = start if kind != "logit" else np.zeros(a.shape[1] * 3)
        check(init is not None)
        result = optimum(a, truth, init, kind, 0.0 if kind == "logit" else 2.0, rho)
        beta = result.x.reshape(-1, 3)
    return z @ beta, fingerprint(beta), result


def models(train, inside, truth, query, target):
    for base in STREAMS:
        left = train.history(base)
        right = left if train is query else query.history(base)
        for form in FORMS:
            if form == "substitute":
                continue
            x = train.inputs(left, form, inside, True)
            lo, sd = normalized(x)
            a = affine(x, lo, sd)
            del x
            transform = fingerprint(lo, sd)
            menus = (form, "substitute") if form == "energy" else (form,)
            z = np.empty((len(menus) * 4 * len(target), a.shape[1]))
            for j, f in enumerate(menus):
                for i in range(0, len(target), 256):
                    q = query.inputs(right, f, target[i : i + 256], False)
                    begin = 4 * (j * len(target) + i)
                    z[begin : begin + len(q)] = affine(q, lo, sd)
            start = None
            for kind, rho in FIT:
                values, sha, fit = estimate(a, z, truth, kind, rho, start)
                if kind == "logit":
                    start = fit.x.copy()
                v = values.reshape(len(menus), len(target), 4, 3)
                if len(menus) == 2:
                    exact = query.sizes[target] <= 3
                    check(np.array_equal(v[0][exact].argmax(1), v[1][exact].argmax(1)))
                    check(np.allclose(v[0][exact], v[1][exact], rtol=0, atol=2e-10))
                for j, f in enumerate(menus):
                    spec = Spec(base, f, kind, rho)
                    yield (
                        spec,
                        v[j],
                        dict(
                            **logrecord(spec, transform, sha, fit),
                            dimension=len(lo),
                            substitution=int(f == "substitute"),
                        ),
                    )
            del z

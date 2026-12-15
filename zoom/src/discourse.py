"""A graph of addresses, an elliptic extension, and resolution-specific sentence utility."""

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostRegressor
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .data import OUT
from .views import order


def normalize(x):
    x = np.asarray(x, dtype="f")
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite row vectors")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-8)


def affinities(sim, knn=8):
    n = len(sim)
    if sim.shape != (n, n) or not n or not np.isfinite(sim).all() or knn < 1:
        raise ValueError("Need finite pairwise scores and a neighborhood")
    # Keep ties deterministic. Symmetrize before degree normalization.
    neigh = sim.copy()
    np.fill_diagonal(neigh, -np.inf)
    col = np.argsort(-neigh, axis=1, kind="stable")[:, : min(n - 1, knn)].ravel()
    row = np.repeat(np.arange(n), min(n - 1, knn))
    weight = np.exp(5.0 * (np.clip(sim[row, col], -1, 1) - 0.6))
    direct = sparse.csr_matrix((weight, (row, col)), shape=(n, n))
    w = direct.maximum(direct.T).astype("d")
    local = sparse.diags(np.ones(n), shape=(n, n), format="csr")
    for step, value in [(1, 2.0), (2, 0.75)]:
        if n > step:
            near = sparse.diags(np.full(n - step, value), offsets=step, shape=(n, n))
            local += near + near.T
    return (w + local).tocsr()


@dataclass
class Extension:
    """A positive reversible walk. Vertices are genuine sentence addresses."""

    w: sparse.csr_matrix
    alpha: float = 0.7

    def __post_init__(self):
        a = self.w = sparse.csr_matrix(self.w, dtype="d")
        if not (0 <= self.alpha < 1 and a.shape[0] == a.shape[1] and a.shape[0]):
            raise ValueError("Invalid teleport weight or shape")
        if np.any(a.data < 0) or not np.isfinite(a.data).all() or (a != a.T).nnz:
            raise ValueError("Expected a finite nonnegative symmetric affinity")
        self.deg = np.asarray(a.sum(1)).ravel()
        if (self.deg <= 0).any():
            raise ValueError("Empty row")
        self.walk = (sparse.diags(1.0 / self.deg) @ a).tocsr()

    def solve(self, u, mode="field", steps=20):
        u = np.asarray(u, dtype="d")
        if (
            u.ndim != 2
            or u.shape[0] != len(self.deg)
            or not u.shape[1]
            or not np.isfinite(u).all()
            or steps < 0
        ):
            raise ValueError("Need a finite nonempty forcing on the same addresses")
        if mode == "direct":
            a = sparse.eye(len(u), format="csr") - self.alpha * self.walk
            return np.asarray(spsolve(a, (1 - self.alpha) * u)).reshape(u.shape)
        if mode not in ("field", "step", "shuffled"):
            raise ValueError(mode)
        p = self.walk
        if mode == "shuffled":
            perm = np.random.default_rng(4332).permutation(len(u))
            p = p[perm, :][:, perm]
        z = u.copy()
        for _ in range(1 if mode == "step" else steps):
            z = (1 - self.alpha) * u + self.alpha * (p @ z)
        return z

    def residual(self, u, z):
        return (1 - self.alpha) * u + self.alpha * (self.walk @ z) - z

    def error(self, u, z):
        return float(np.abs(self.residual(u, z)).max() / (1 - self.alpha))

    def energy(self, u, z):
        home = (1 - self.alpha) * np.sum(self.deg[:, None] * (z - u) ** 2)
        neighbor = self.alpha * np.sum(z * (self.deg[:, None] * z - self.w @ z))
        return 0.5 * (home + neighbor)


def geometry(f, embeddings):
    x = normalize(embeddings)
    t, doc = x[0], x[1:]
    n = len(doc)
    if n != len(f["lens"]) or not n:
        raise ValueError("The first row must be the title, then one row per sentence")
    loc = np.arange(n)
    sim = doc @ doc.T
    # Similarity in the document-centered space is informative even with a common style.
    centered = normalize(doc - doc.mean(0))
    c = centered @ centered.T
    groups = [
        loc < 6,
        loc < max(12, n // 5),
        loc >= n - 6,
        loc >= n - max(12, n // 5),
        np.logical_and(loc >= n // 5, loc < 4 * n // 5),
    ]
    if "layout_run" in f:
        lo, hi = f["layout_run"]
        groups.append((loc >= lo) & (loc < hi))
    else:
        groups.append(np.zeros(n, bool))
    extra = [sim.mean(1), sim.std(1), doc @ t, centered @ t]
    for b in (sim, c):
        score = b.copy()
        np.fill_diagonal(score, -1.0)
        knn = -np.sort(-score, axis=1)[:, : min(n, 8)]
        extra.extend((knn[:, 0], knn.mean(1)))
        for d in (-1, 1, -3, 3):
            extra.append(b[loc, (loc + d).clip(0, n - 1)])
    for group in groups:
        if group.any():
            sub = sim[:, group]
            extra.extend((sub.mean(1), sub.max(1)))
        else:
            extra.extend([np.zeros(n)] * 2)
    for col in [f["first_joint"][:, i] for i in range(3)]:
        top = order(col)[: min(8, n)]
        extra.extend((sim[:, top].mean(1), sim[:, top[0]]))
    # Scores relative to the document and local section.
    dense = np.column_stack(extra).astype("f")
    local = np.column_stack([f["sent_x"], f["signals"], dense, dense[:, :4] - dense[:, :4].mean(0)])
    # Keep the forcing compact. Degree and all signals are computed without targets.
    u = np.column_stack(
        [
            f["first_joint"],
            f["markers"],
            f["layout"][:, [0, 2, 10, 11, 12, 13, 15]],
            dense[:, [0, 2, 16, 20, 26]],
            loc / n,
            np.minimum(f["lens"], 60) / 60,
        ]
    )
    return dict(local=local, u=u, sim=sim, dense=dense, flow=Extension(affinities(c)))


def features(geo, mode):
    if mode == "local":
        return geo["local"]
    z = geo["flow"].solve(geo["u"], mode)
    return np.column_stack([geo["local"], z, geo["u"] - z]).astype("f")


class Discourse:
    def __init__(self, kinds=("local", "field")):
        self.models = {
            k: [
                CatBoostRegressor().load_model(str(OUT / f"discourse-{k}-{j}.cbm"))
                for j in range(3)
            ]
            for k in kinds
        }

    def predict(self, geo, mode="field"):
        x = features(geo, mode)
        return np.column_stack(
            [
                m.predict(x, thread_count=1)
                for m in self.models["local" if mode == "local" else "field"]
            ]
        )

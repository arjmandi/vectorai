from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from src.azalea_scope import contains
from src.chervil import endpoint_space
from src.native import extension
from src.tarragon import Law, Space, divergence, intensity


def test_compressed_matches_direct_dense_minimum():
    rng = np.random.default_rng(8149)
    for _ in range(50):
        n = int(rng.integers(1, 20))
        m = int(rng.integers(1, 12))
        mat = rng.random((m, n)) > 0.65
        mat[0, :] = True
        extra = rng.integers(0, n, 6)
        mat = np.column_stack([mat, mat[:, extra]]).astype("u1")
        A, ix = np.unique(mat, return_inverse=True, axis=1)
        ix = ix.ravel()
        prior = rng.uniform(0.005, 0.15, size=mat.shape[1])
        d = rng.uniform(0.05, 1.0, size=m)
        w = rng.uniform(0.25, 2.0, size=m)
        pi = np.bincount(ix, weights=prior)
        sol = Law.solve(A, pi, d, w, 1.0e-10)
        value, dual = sol.audit(A, pi, d, w)
        assert abs(value - dual) < 1.0e-10 and sol.gap < 1.0e-16
        v = prior * (sol.mass / pi)[ix]
        assert np.isclose(
            value, divergence(v, prior) + divergence(w * (mat @ v), w * d), rtol=0, atol=1.0e-10
        )

        # Optimize the full primal in the fine coordinates, with no compression.
        def objective(x, mat=mat, prior=prior, w=w, d=d):
            z = mat @ x
            val = divergence(x, prior) + divergence(w * z, w * d)
            grad = np.log(x / prior) + mat.T @ (w * np.log(np.where(z > 0, z, 1) / d))
            return val, grad

        brute = minimize(
            objective,
            prior,
            jac=True,
            bounds=[(1e-14, None)] * len(v),
            method="L-BFGS-B",
            options=dict(ftol=1e-15, gtol=1e-10, maxiter=3000, maxls=100),
        )
        assert (
            np.isclose(brute.fun, value, atol=1.0e-9, rtol=0)
            and np.max(np.abs(brute.x - v)) < 2.0e-6
        )
        # The first update matches the fine problem with duplicate columns.
        first = prior.copy()
        for row, t, u in zip(mat, d, w, strict=True):
            use = row.astype(bool)
            if use.any():
                first[use] *= (t / first[use].sum()) ** (u / (1 + u))
        assert np.allclose(first, prior * (sol.one / pi)[ix], rtol=1.0e-11, atol=1.0e-14)


def test_native_inventory_matches_reference():
    rng = np.random.default_rng(942)
    for _ in range(30):
        n = 60
        ids = np.cumsum(rng.integers(0, 4, n))
        crops = [(0, 30), (10, 60), (5, 30), (5, 30), (0, 0)]
        ptr = np.cumsum([0, *[b - a for a, b in crops]], dtype="i")
        size = rng.integers(0, 4, ptr[-1])
        score = rng.normal(size=(len(size), 2))
        w = rng.uniform(0.01, 2.0, size=len(crops))
        all_ids = {}
        views = []
        ref = defaultdict(list)
        for jj, (a, _b) in enumerate(crops):
            left = ptr[jj]
            i, k, _ = endpoint_space(ids, a, size[left : ptr[jj + 1]])
            if not len(i):
                views.append([])
                continue
            hits = score[left + i, 0] + score[left + k - 1, 1]
            z = np.exp(np.maximum(-50.0, (hits - hits.max())[:, None] * [1.0, 0.5]))
            prob = z / z.sum(0)
            seq = [((a + u, a + v),) for u, v in zip(i, k, strict=True)]
            items = [seq[t] for t in rng.permutation(len(seq))[:6]]
            if seq[0][0][1] + 1 < seq[-1][0][0]:
                multi = seq[0] + seq[-1]
                items.append(multi)
                ref[multi].append(np.array([0.02, 0.02, 0.02 * w[jj], 0.02 * w[jj]]))
                prob *= 0.98
            for t, p in zip(seq, prob, strict=True):
                ref[t].append(np.r_[p, p * w[jj]])
            views.append([all_ids.setdefault(u, len(all_ids)) for u in items])
        units = list(all_ids)
        where, prior, A, indices = extension("tarragon").make(
            crops, units, views, ids, ptr, size, score, w
        )
        assert len(where) == len(ref)
        reverse = {indices[j]: t for j, t in enumerate(units) if len(t) > 1}
        assert len(set(map(tuple, A.T))) == A.shape[1]
        for j, (a, b, k, count) in enumerate(where):
            t = reverse.get(j, ((a, b),))
            assert t in ref and count == len(ref[t])
            assert np.allclose(prior[j], np.mean(ref[t], axis=0), rtol=1e-12, atol=1e-14)
            want = (
                [x <= a and b <= y for x, y in crops]
                + [t == u for u in units]
                + [contains(u, t) for u in units]
            )
            assert np.array_equal(A[:, k], want)
        assert all(
            (a, b) == (u[0][0], u[-1][1])
            for (a, b, _, _), u in zip(where[indices], units, strict=True)
        )


def test_empty_page_and_repeated_forecast():
    for n in (0, 2):
        page = SimpleNamespace(
            j=1,
            shard="a",
            chosen=np.arange(n),
            ids=np.arange(5),
            info=dict(
                data=np.zeros((n, 6), "i"),
                ptr=np.zeros(n + 1, "i"),
                sizes=np.zeros(0, "i"),
                score=np.zeros((0, 2)),
            ),
        )
        e = SimpleNamespace(
            j=1,
            shard="a",
            src=np.column_stack([page.chosen, np.zeros((n, 4), "i")]),
            pc=np.full((n, 2, 4), 0.15),
            ps=np.zeros((0, 2, 2)),
            father=np.array([], "i"),
            unit=(),
        )
        s = Space.make(e, page)
        law, ref, base = s.fit(audit=True)
        assert not len(s.expand(law.mass, ref, base))
        assert np.isclose(law.constant, intensity(0.15) if n else 0)
        assert all(not len(v) for key, v in s.simple(1.0))

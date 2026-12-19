"""Model the change in supported content when adding a sentence to an existing extract."""

import numpy as np
from rapidfuzz.distance import LCSseq

from .data import OUT
from .overview import BUDGETS, document_features


def state_inputs(f, sel):
    x = f["sent_x"]
    n = len(x)
    lens = f["lens"]
    seq = f["seq"]
    pos = np.arange(n)
    if sel:
        sim = f["sim"][:, sel]
        covered = np.asarray(f["mat"][sel].sum(axis=0)).ravel()
        prior = [t for i in sorted(sel) for t in seq[i]]
        order = np.sort(sel)
        earlier = np.searchsorted(order, pos)
        distance = pos[:, None] - order
        after = np.where(distance < 0, -distance, n).min(1)
        before = np.where(distance > 0, distance, n).min(1)
        seq_match = np.array([LCSseq.similarity(u, prior) for u in seq])
        fixed = np.zeros((n, 7), "f")
        fixed[:, 0] = len(sel)
        fixed[:, 1] = sum(lens[sel])
        fixed[:, 2] = order[0]
        fixed[:, 3] = order[-1]
        fixed[:, 4] = f["title"][sel].max()
        fixed[:, 5] = f["lex"][sel].mean()
        fixed[:, 6] = len(set(prior))
        denom = np.maximum(x[:, 4], 1)
        count = f["mat"]
        extra = np.column_stack(
            [
                fixed,
                sim.max(1),
                sim.mean(1),
                earlier,
                after,
                before,
                seq_match,
                seq_match / denom,
                (count @ (covered > 0)) / denom,
                count @ covered,
                count @ ((covered > 0) * f["word_x"][:, 9]),
                count @ ((covered > 0) * (1 - f["word_x"][:, 8])),
                (count @ ((covered > 0) * (1 - f["word_x"][:, 8]))) / denom,
            ]
        )
    else:
        extra = np.zeros((n, 19))
    return np.column_stack([x, extra]).astype("f")


def lcs_gain(f, sel, ref):
    seq = f["seq"]
    so = sorted(sel)
    pre = []
    for cnt in range(len(so) + 1):
        pre.append(([t for i in so[:cnt] for t in seq[i]], [t for i in so[cnt:] for t in seq[i]]))
    base = LCSseq.similarity(pre[-1][0], ref)
    before = np.searchsorted(so, np.arange(len(seq)))
    return np.array(
        [
            LCSseq.similarity(pre[r][0] + a + pre[r][1], ref) - base
            for r, a in zip(before, seq, strict=True)
        ],
        dtype="f",
    )


def pick_order(f, u, lvl):
    return np.argsort(-u / np.maximum((f["lens"] + 5) ** 0.77, 1))


def examples(f, refs, rng):
    # Roll out privileged selections on fit articles only. Perturb prefixes to train recovery.
    start = state_inputs(f, [])
    for j, ref in enumerate(refs):
        sel = []
        cap = BUDGETS[j]
        for _step in range([1, 5, 9][j]):
            left = cap - sum(f["lens"][sel])
            eligible = f["lens"] <= left
            eligible[sel] = False
            if not np.any(eligible):
                break
            gains = lcs_gain(f, sel, ref)
            x = state_inputs(f, sel) if sel else start
            y = gains / (f["lens"] + 5) ** 0.77
            valid = np.flatnonzero(eligible)
            yield j, x[valid], y[valid]
            choose = y.copy()
            if rng.random() < 0.30:
                choose = f["title"] + f["lex"] * 10 + rng.random(len(choose)) * 0.25
            elif rng.random() < 0.65:
                choose += rng.normal(0, 0.1, size=len(choose))
            ix = int(valid[choose[valid].argmax()])
            sel.append(ix)


class IncrementReader:
    def __init__(self):
        from catboost import CatBoostRegressor

        self.models = [
            CatBoostRegressor().load_model(str(OUT / f"increment-{j}.cbm")) for j in range(3)
        ]

    def prepare(self, sentences, title):
        f = document_features(sentences, title)
        x0 = state_inputs(f, [])
        f["first"] = np.column_stack([m.predict(x0, thread_count=1) for m in self.models])
        return f

    def select(
        self,
        f,
        budgets=BUDGETS,
        power=0.8,
        alpha=0.75,
        mmr=0.0,
        independent=False,
        brief=True,
        limit=None,
        first_power=None,
        lookahead=0.0,
        prior_weight=0.0,
    ):
        """One field per requested level and already committed set. No source labels."""
        sel = []
        length = f["lens"]
        paths = []
        for j, cap in enumerate(budgets):
            if independent:
                sel = []
            if limit is not None:
                cap = min(cap, limit[j])
            while True:
                available = length <= cap - sum(length[sel])
                available[sel] = False
                ix = np.flatnonzero(available)
                if not len(ix):
                    break
                first = f["first"][:, j]
                if not sel or alpha == 0:
                    scores = first
                else:
                    z = state_inputs(f, sel)
                    scores = alpha * self.models[j].predict(z, thread_count=1) + (1 - alpha) * first
                if prior_weight:
                    scores = prior_weight * f["pred"][:, j] + (1 - prior_weight) * scores
                if lookahead and j < 2:
                    scores = (1 - lookahead) * scores + lookahead * f["first"][:, j + 1 :].mean(1)
                budget_exp = first_power if j == 0 and first_power is not None else power
                utility = scores * (length + 5) ** 0.77 / length**budget_exp
                if mmr and sel:
                    utility = utility - utility.max() * mmr * f["sim"][:, sel].max(axis=1)
                sel.append(int(ix[utility[ix].argmax()]))
                if j == 0 and brief:
                    break
            paths.append(sorted(sel))
        return paths

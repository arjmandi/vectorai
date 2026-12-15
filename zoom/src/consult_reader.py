"""A streaming two-stage controller. Real passages and questions only. Optional paid inspection."""

from dataclasses import dataclass

import numpy as np

from . import aperture, stitch
from .consult import ASK, DEPTHS, charges, depth, larger, stage0, stage1, visible, vote
from .lens import Reply, answer, complete
from .selective import take


def winner(b, observations, n, ranking=None):
    """Only take maxima of the observed prefix. Missing observations are never competitive."""
    out = np.full(len(b), -1)
    for k in DEPTHS:
        rows = np.flatnonzero(n == k)
        if len(rows):
            rule = dict(weight=1.5, penalty=0.5) if ranking is None else ranking[str(k)]
            out[rows] = vote(b[rows], observations[rows, :k], **rule)
    assert np.array_equal(n > 0, out >= 0)
    return out


@dataclass
class Panel:
    reader: object
    upper: object
    memory: object
    models: dict
    ranking: dict

    def serve(self, requests, cfg, batch=32, tick=None):
        def step(name):
            if tick is not None:
                tick(name)

        m = len(requests)
        if m < 1:
            raise ValueError("Empty service block")
        seq = np.arange(m)
        reader = self.reader
        q, ids, p = reader.retrieve(requests, True)
        step("retrieve")
        a, _ = aperture.predict(reader.head, q, reader.docs, ids, full=False)
        step("pointer")
        token = np.minimum(384, q.length[:, None] + reader.docs.length[ids] + 3)
        v = visible(p, a, token, q.length)
        places = take(ids, v.order)
        initial = stage0(v, cfg, self.models)
        required = depth(initial)
        small = np.full((m, 8, 6), np.nan, "f")
        active, j = np.where(np.arange(8) < required[:, None])
        padded = 0
        step("decision")
        if len(active):
            if self.memory is None:
                raise ValueError("This decision needs the larger token index")
            result, padded = stitch.infer(
                self.upper, self.memory, q, reader.docs, active, places[active, j], j, batch
            )
            small[active, j] = result
        step("probe")
        ask = seq[initial == ASK]
        final = initial.copy()
        if len(ask):
            final[ask] = stage1(v, ask, small[ask, 0], cfg, self.models)
        full = larger(final)
        charged = charges(v, initial, final)
        assert np.array_equal(required, charged[:, 1]) and np.array_equal(full, charged[:, 0])
        assert padded >= charged[:, 3].sum()
        step("decision")
        deep = np.full_like(small, np.nan)
        i, j = np.where(np.arange(8) < full[:, None])
        if len(i):
            work = [
                complete(q.ids(r), reader.docs.ids(places[r, k]), places[r, k], k)
                for r, k in zip(i, j, strict=True)
            ]
            if sum(len(x[0]) for x in work) != int(charged[:, 2].sum()):
                raise ValueError("A full read was not priced correctly")
            step("packing")
            deep[i, j] = answer(reader.model, work, batch)
        step("reader")
        location = v.chosen.copy()
        pos = a[seq, v.order[seq, location], :2].astype(int)
        response = [(full, deep, None), (np.where(final >= 5, required, 0), small, self.ranking)]
        for sizes, outcomes, rule in response:
            chosen = winner(v.b, outcomes, sizes, rule)
            ids0 = seq[sizes > 0]
            location[ids0] = chosen[ids0]
            pos[ids0] = outcomes[ids0, chosen[ids0], 1:3].astype(int)
        result = []
        for r, k in enumerate(location):
            doc = int(places[r, k])
            left, right = reader.docs.coordinates(doc, *pos[r])
            s = reader.pages[doc]
            while left < right and s[left].isspace():
                left += 1
            while right > left and s[right - 1].isspace():
                right -= 1
            if left >= right:
                raise ValueError("Missing or empty answer text")
            kind = "pointer" if final[r] == 0 else ("reader" if full[r] else "probe")
            result.append(
                Reply(
                    s[left:right],
                    doc,
                    left,
                    right,
                    int(full[r]),
                    int(charged[r, 2]),
                    kind,
                    int(v.order[r, k] + 1),
                )
            )
        info = dict(
            inspect=len(ask),
            short=len(active),
            short_tokens=int(charged[:, 3].sum()),
            small_padded=padded,
            kept=int((final >= 5).sum()),
            switched=int(((initial == ASK) & (full > 0)).sum()),
        )
        step("format")
        return result, info

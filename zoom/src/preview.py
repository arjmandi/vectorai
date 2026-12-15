"""Live retrieval, optional inexpensive preview and strictly requested verification."""

from dataclasses import dataclass

import numpy as np

from . import aperture
from .lens import Reply, answer, complete
from .selective import best, policy, prepare, proposed, take, verify
from .slim_span import pack, summarize


@dataclass
class Panel:
    reader: object
    small: object | None
    gain_model: object | None

    def process(self, requests, spec, batch=32, tick=None):
        def step(name):
            if tick is not None:
                tick(name)

        if not requests:
            return [], np.empty((0, 3), int)
        cfg, decision = spec["main"], spec["decision"]
        k = cfg["k"]
        if not 0 <= k <= 8 or batch < 1:
            raise ValueError("Invalid preview size")
        use = bool(cfg["gain"] or k == 0)
        model = self.reader
        q, ids, p = model.retrieve(requests, use)
        n = len(requests)
        ix = np.arange(n)
        query = q.length
        cost = np.minimum(384, model.docs.length[ids] + query[:, None] + 3)
        step("retrieval")
        head = aperture.predict(model.head, q, model.docs, ids, full=False)[0] if use else None
        order, b = proposed(p, head, cfg["gain"])
        token = take(cost, order)
        regions = take(ids, order)
        step("pointer")
        z = None
        if k:
            if self.small is None or self.small.variant != cfg["model"]:
                raise ValueError("The indicated preview reader must be loaded")
            data = np.empty((n * k, 10))
            ranked = np.argsort(token[:, :k].reshape(-1), kind="stable")
            for lo in range(0, n * k, batch):
                group = ranked[lo : lo + batch]
                i, j = np.divmod(group, k)
                a, ty, at, size = pack(
                    [q.ids(t) for t in i], [model.docs.ids(t) for t in regions[i, j]]
                )
                pred = self.small.predict(a, ty)
                data[group] = summarize(pred, at, size)
            z = data.reshape(n, k, -1)
        step("preview")
        kind = decision["kind"]
        if k and kind == "rule" and decision["rule"] == 0:
            action = np.zeros(n, int)
            preview = best(b, z, cfg["kind"], cfg["weight"])
        else:
            _, _, preview, conf, x = prepare(p, head, cost, query, cfg, z, (order, b))
            if kind == "rule":
                action = np.full(n, decision["rule"], int)
            elif kind == "confidence":
                action = np.where(conf < decision["cut"], decision["rule"], 0)
            else:
                if self.gain_model is None:
                    raise ValueError("Missing decision model")
                estimates = self.gain_model.predict(x, thread_count=1)
                action = policy(estimates, token, decision["price"], kind)
        step("decision")
        seen = np.full((n, 8, 2), -1, dtype=int)

        def probe(rows, j):
            work = [
                complete(q.ids(i), model.docs.ids(regions[i, j]), regions[i, j], j) for i in rows
            ]
            raw = answer(model.model, work, batch)
            seen[rows, j] = raw[:, 1:3].astype(int)
            return raw[:, 3:5]

        winner, opened = verify(b, action, model.direct, probe)
        level = np.where(opened > 0, winner, preview)
        index = order[ix, level]
        bounds = z[ix, preview, :2] if k else head[ix, index, :2]
        bounds = np.where((opened > 0)[:, None], seen[ix, winner], bounds).astype(int)
        spent = (token * (np.arange(8)[None, :] < opened[:, None])).sum(1)
        step("verification")
        output = []
        for i, j in enumerate(index):
            pos = int(ids[i, j])
            a, c = model.docs.coordinates(pos, *bounds[i])
            text = model.pages[pos]
            while a < c and text[a].isspace():
                a += 1
            while c > a and text[c - 1].isspace():
                c -= 1
            if a == c:
                raise ArithmeticError("Empty recovered passage span")
            loc = "reader" if opened[i] else ("preview" if k else "pointer")
            output.append(
                Reply(text[a:c], pos, a, c, int(opened[i]), int(spent[i]), loc, int(j + 1))
            )
        charges = np.column_stack([np.full(n, k), token[:, :k].sum(1), action])
        step("format")
        return output, charges

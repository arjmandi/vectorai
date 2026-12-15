"""A batched evidence reader. Inputs end at the question and its hash-ordered articles."""

from dataclasses import dataclass

import numpy as np

from .two_edges import count, decide, proposal
from .two_fast import resolve
from .two_linear import cues, design
from .two_refine import OBSERVED, proposals, round16
from .two_sentences import content
from .two_titles import Network, collapse
from .two_worth import choose, offers, ticket
from .twowiki import Problem


@dataclass
class Panel:
    row: Problem
    names: tuple
    docs: tuple
    ids: tuple = ()
    net: Network | None = None
    joins: int = 0
    fast: tuple = ()
    rates: tuple = ()
    graph: bool = False
    easy: bool = False
    literal: bool = False

    def nominate(self, ids):
        if len(set(ids)) != len(ids) or not len(ids):
            raise ValueError("Check nominated titles")
        self.ids = tuple(sorted(int(j) for j in ids))

    @property
    def titles(self):
        return tuple(self.names[i] for i in self.ids)

    @property
    def lines(self):
        return tuple(self.docs[i] for i in self.ids)

    def network(self):
        if self.net is None:
            self.net = Network(self.row)
        return self.net

    def run(self, policy, threshold):
        if policy == "full":
            return tuple(range(len(self.ids)))
        if policy == "none":
            return ()
        if policy == "long":
            return tuple(i for i, t in enumerate(self.lines) if len(t) > 1)
        if policy == "margin":
            return tuple(i for i, f in enumerate(self.fast) if f.margin < threshold)
        if policy == "all_low":
            return self.run("full", threshold) if self.run("margin", threshold) else ()
        if policy == "unresolved":
            return tuple(i for i, f in enumerate(self.fast) if f.inputs)
        if policy in ("joint", "risk", "whole", "gain"):
            return choose(self.fast, self.rates, threshold, 0 if self.graph else 6, policy)
        raise ValueError(policy)


def infer(model, parts):
    sizes = [len(v) for v in parts]
    if not sizes:
        return []
    x = np.concatenate(parts)
    z = model.predict(x, prediction_type="RawFormulaVal", thread_count=2)
    return np.split(z, np.cumsum(sizes)[:-1])


def select_positions(scores, threshold):
    if not len(scores):
        raise ValueError("Empty article")
    positions = np.flatnonzero(scores > threshold)
    if not len(positions):
        return (int(scores.argmax()),)
    return tuple(map(int, positions))


def finish(panel, second):
    chosen = set()
    for j, t in enumerate(panel.titles):
        use = second[j] if j in second else panel.fast[j].picked
        chosen.update((t, i) for i in use)
    return frozenset(chosen)


def charge(panel, active):
    reviewed = sum(len(panel.docs[panel.ids[i]]) for i in active)
    purchased = set(active)
    return dict(
        requests=1,
        title_matrix=int(panel.graph),
        edges=panel.joins,
        full_graph=int(panel.graph or active != ()),
        selected=len(panel.ids),
        lines=sum(map(len, panel.lines)),
        linear=sum(a.inputs for a in panel.fast),
        reviewed=reviewed,
        reviewed_items=len(purchased),
        calls=int(bool(purchased)),
        charges=reviewed + 3 * len(purchased) + 6 * (not panel.graph and bool(purchased)),
        full_charges=sum(map(len, panel.lines)) + 3 * len(panel.ids) + 6 * (not panel.graph),
        history=sum(a.seen for a in panel.fast),
    )


@dataclass
class Reader:
    learned: dict
    linear: object
    memory: object
    weight: float = 0.75
    gate: float = 2.0

    def propose(self, rows, route="learned"):
        if route not in (
            "learned",
            "direct",
            "quick",
            "literal",
            "marginal",
            "separate",
            "all_edges",
            "anchored",
            "threshold",
            "base",
        ):
            raise ValueError(route)
        panels = [Panel(q, *collapse(q)) for q in rows]
        todo = []
        for v in panels:
            if route in ("quick", "anchored"):
                selected = resolve(v.row.question, v.names, v.docs)
                if selected:
                    v.nominate(selected)
                    v.easy = True
                    continue
            v.graph = True
            todo.append(v)
        if not todo:
            return panels
        nets = [v.network() for v in todo]
        cuts = infer(self.learned["count"], [np.vstack([v.count_features() for v in nets])])[0]
        if route == "literal":
            for p, net, y in zip(todo, nets, cuts, strict=True):
                p.nominate(net.basic(count(net, y)))
                p.literal = True
            return panels
        raw = infer(self.learned["title"], [v.features() for v in nets])
        pending = []
        for p, net, val, prior in zip(todo, nets, cuts, raw, strict=True):
            k = count(net, val) if route != "base" else (4 if val > 0 else 2)
            ids = np.argsort(-prior, kind="stable")[:k]
            if route == "threshold":
                chosen = np.flatnonzero(prior > 0)
                p.nominate(chosen if len(chosen) else ids[:1])
                continue
            p.nominate(ids)
            if route in ("direct", "anchored", "base"):
                continue
            path = proposal(net, prior, k, np.inf if route == "all_edges" else self.gate)
            if path:
                pending.append((p, net, prior, path))
        if not pending:
            return panels
        edge = infer(self.learned["link"], [path.features(net) for _, net, _, path in pending])
        policy = route if route in ("marginal", "separate") else "matching"
        for (p, _net, prior, path), logits in zip(pending, edge, strict=True):
            p.nominate(decide(path, logits, prior, self.weight, policy))
            p.joins = len(logits)
        return panels

    def screen(self, panels, history=True, learned=True):
        records = self.memory.entries if history else None
        for p in panels:
            p.fast = tuple(offers(p.row.question, p.titles, p.lines, self.linear, records, learned))
        if not learned:
            return
        x = np.array([a.features for p in panels for a in p.fast], "f")
        logits = np.array([infer(self.learned[key], [x])[0] for key in ("fast", "help", "hurt")])
        probs = (1.0 / (1.0 + np.exp(-logits))).T.tolist()
        cursor = 0
        for p in panels:
            stop = cursor + len(p.ids)
            p.rates = tuple(ticket(*triple) for triple in probs[cursor:stop])
            cursor = stop

    def review(self, panels, active, mode="combo", threshold=1.0, record=False):
        if mode not in ("base", "vocab", "lookup", "plain", "combo"):
            raise ValueError(mode)
        augmented = mode in ("plain", "combo")
        source = []
        data = []
        for n, (p, bought) in enumerate(zip(panels, active, strict=True)):
            if not bought:
                continue
            net = p.network()
            spec = cues(p.row.question, p.titles)
            for i in bought:
                f = content(net, p.ids[i], p.ids)
                source.append(round16(f))
                data.append((n, i, spec[i]))
        stage = infer(self.learned["sent"], source)
        out = [{} for _ in panels]
        other = []
        if mode != "base" or record:
            for (n, i, cue), f, odds in zip(data, source, stage, strict=True):
                p = panels[n]
                name, lines = p.names[p.ids[i]], p.docs[p.ids[i]]
                features = proposals(
                    p.row.question,
                    [name],
                    [lines],
                    f,
                    odds,
                    self.memory,
                    observations=mode in ("lookup", "combo") or record,
                    roles=[cue[0]],
                    cardinality=len(p.ids),
                )
                if augmented or record:
                    cached = p.fast[i].logits if p.fast else ()
                    block = design(cached or self.linear.values(lines, cue))
                    if mode == "plain" and not record:
                        features = np.column_stack((features, block))
                    else:
                        features = np.column_stack(
                            (features[:, :-OBSERVED], block, features[:, -OBSERVED:])
                        )
                other.append(features)
        if record:
            return data, source, stage, other
        outputs = stage if mode == "base" else infer(self.learned[mode], other)
        for (n, i, _), v in zip(data, outputs, strict=True):
            out[n][i] = select_positions(v, threshold)
        return out

    def serve(self, rows, route, policy, threshold, margin=1.0, mode="combo", history=True):
        panels = self.propose(rows, route)
        if policy not in ("full", "long"):
            self.screen(panels, history, policy in ("whole", "joint", "risk", "gain"))
        active = [p.run(policy, threshold) for p in panels]
        if policy == "none":
            slow = [{} for _ in panels]
        else:
            slow = self.review(panels, active, mode, margin)
        if policy == "long":
            for p, ans in zip(panels, slow, strict=True):
                ans.update({j: (0,) for j, lines in enumerate(p.lines) if len(lines) == 1})
        return [
            (finish(p, values), charge(p, paid))
            for p, paid, values in zip(panels, active, slow, strict=True)
        ]

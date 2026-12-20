"""Grader-side interventions after two observed development changes.

Capture both inputs to the target at each RK stage of the free run. Replay the
record with the same stages and substitute either free input to cut that path.
No reference trace is a legal input for a scored reader.
"""

import json
import resource
from itertools import product
from time import perf_counter as clock

import numpy as np
import torch
from counter_data import split
from counter_reader import DIRECT, compatible, probability
from protected_map import RULES, Protected, limit
from protected_run import identity, write_all
from relation_assets import shared
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from zone_wire import read

from common import digest, save_json


class Paths(Protected):
    def begin(self, mask, *, tape=None, cut_counts=False, cut_content=False):
        if mask.shape != self.fixed.shape or (mask & ~self.fixed).any():
            raise ValueError("Invalid subset")
        if tape is None and (cut_counts or cut_content):
            raise ValueError("Missing treatment reference")
        self.subset = mask
        self.tape = tape
        self.inputs = []
        self.cut_counts = cut_counts
        self.cut_content = cut_content
        self.calls = 0

    def target(self, q, **unused):
        counts = self.prior(q)
        attention = self.message(q)
        if self.tape is None:
            self.inputs.append((counts, attention))
        else:
            c, m = self.tape[self.calls]
            if self.cut_counts:
                counts = c
            if self.cut_content:
                attention = m
        self.calls += 1
        scores = self.like + counts.clamp_min(1.0e-30).log()
        scores = scores + self.weight * attention
        z = limit(scores, self.top, self.subset, self.gap)
        return z.masked_fill(~self.valid, -torch.inf).softmax(-1)


def masks(flow, pos, suspect):
    idx = torch.arange(len(flow.g))[:, None]
    same = flow.g[:, None] == flow.g[pos]
    near = (idx - pos).abs() <= 12
    fixed = flow.fixed
    if not fixed[suspect] or fixed[pos]:
        raise ValueError("Wrong pilot sites")
    return dict(
        none=fixed & False,
        all=fixed,
        only=fixed & (idx == suspect),
        without=fixed & (idx != suspect),
        near=fixed & near,
        far=fixed & ~near,
        same=fixed & same,
        different=fixed & ~same,
    )


def probe(base, assets, doc, plan, pos, suspect, ref):
    _, tok, p, _, _, _, public = assets
    pkt = read(base, p)
    match = torch.from_numpy(compatible(p, pkt))

    def build(dtype=torch.float32):
        return Paths(pkt, p, public, match, dtype=dtype)

    flow = build()
    rr = flow.rows[pos].numpy()

    def word(t):
        return decoded(tok, np.array([t]))

    truth = int(doc.ids[pos])
    indices = np.flatnonzero(rr == truth)
    if len(indices) != 1:
        raise ValueError("No direction for observed truth")
    row = int(indices[0])

    def at(q):
        scores = q[pos]
        k = int(scores.argmax())
        runner = int(scores.masked_fill(torch.arange(len(scores)) == row, -torch.inf).argmax())
        return dict(
            first=word(rr[k]),
            correct=int(rr[k] == truth),
            target=float(scores[row]),
            other=word(rr[runner]),
            gap=float(scores[row] - scores[runner]),
        )

    direct = {}
    for name in DIRECT:
        z, _ = probability(pkt, p, public, name)
        direct[name] = at(torch.from_numpy(z))
    sets = masks(flow, pos, suspect)
    raw = {}
    for rule in RULES:
        case = {}
        for tag in ("none", "all"):
            flow.begin(sets[tag])
            q = flow.solve(rule)
            case[tag] = at(q)
            decoded_ids = flow.rows.gather(1, q.argmax(1, keepdim=True))[:, 0].numpy()
            v = next(
                x
                for x in ref["arms"]
                if x["rule"] == rule and x["operation"] == ("free" if tag == "none" else "protect")
            )
            if int((decoded_ids == doc.ids).sum()) != v["correct"]:
                raise ValueError("Replay discrepancy")
            if rule != "field" and tag == "none" and case[tag] != direct[rule]:
                raise ValueError("Changed original reader")
        raw[rule] = case

    def intervene(subset, steps=4, field=flow, **opts):
        field.begin(subset, **opts)
        q = field.solve("field", steps)
        if field.calls != 4 * steps:
            raise ValueError("Invalid stage count")
        return at(q)

    spatial = {k: intervene(subset) for k, subset in sets.items()}
    if spatial["none"] == spatial["all"]:
        raise ValueError("No pilot effect")
    path = {}
    for steps in (4, 16):
        empty = intervene(sets["none"], steps)
        tape = flow.inputs
        joint = {}
        for c, m in product((False, True), repeat=2):
            joint[("no_count" if c else "count") + "_" + ("no_attention" if m else "attention")] = (
                intervene(sets["all"], steps, tape=tape, cut_counts=c, cut_content=m)
            )
        if joint["no_count_no_attention"] != empty:
            raise ValueError("Damaged recipient with both paths cut")
        if steps == 4 and joint["count_attention"] != spatial["all"]:
            raise ValueError("Changed treatment")
        path[steps] = joint

    refinement = []
    for dtype in (torch.float32, torch.float64):
        f = build(dtype)
        if not torch.equal(flow.fixed, f.fixed):
            raise ValueError("Changed set")
        for steps in (4, 8, 16, 32):
            result = {tag: intervene(sets[tag], steps, f) for tag in ("none", "all")}
            refinement.append(dict(dtype=str(dtype), steps=steps, **result))
    return dict(
        plan=plan,
        position=pos,
        required=word(truth),
        other_position=suspect,
        packet=identity(base),
        fixed=int(flow.fixed.sum()),
        group_size=int((flow.g == flow.g[pos]).sum()),
        same_group=bool(flow.g[pos] == flow.g[suspect]),
        signs=int(np.count_nonzero(pkt["signs"][pos])),
        matches=int(match[pos].sum()),
        compatible=bool(match[pos, row]),
        methods=raw,
        direct=direct,
        sizes={k: int(m.sum()) for k, m in sets.items()},
        subsets=spatial,
        paths=path,
        numerical=refinement,
    )


@torch.inference_mode()
def main():
    t = clock()
    torch.set_num_threads(1)
    source = ROOT / "protected-pilot" / "00-704-before.json"
    original = json.loads(source.read_text())
    assets = shared()
    m, tok, p, d, _, _, _ = assets
    doc = split(tok)[0]["dev"][0][0]
    h = context(m, embeddings(m)[doc.ids])
    cases = {j: record for j, record, _, _ in write_all(h, m, p, d, 704)}
    rows = []
    for j, pos, suspect in [(0, 84, 184), (7, 474, 473)]:
        ref = next(x for x in original["plans"] if x["j"] == j)
        if doc.uid != original["uid"] or identity(cases[j]) != ref["sha256"]:
            raise ValueError("Different plan")
        rows.append(probe(cases[j], assets, doc, j, pos, suspect, ref))
        print(j, pos, round(clock() - t, 1), flush=True)
    save_json(
        ROOT / "protected-path.json",
        dict(
            source=digest(source),
            cases=rows,
            elapsed=clock() - t,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()

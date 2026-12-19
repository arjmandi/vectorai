"""Choose coarse layer partitions from the existing training path only."""

import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from src.data import CACHE, OUT
from src.focus_path import Focus, pack
from src.shortcut import Path, Student, collapse, error

from .common import write
from .focus_cpu import Reference
from .inside_data import LAYERS, Data, training, validation

DIR = CACHE / "shortcut"
RULES = OUT / "shortcut-paths.json"
DEPTHS = (4, 6, 8)
END = {4: (4, 6, 8, 12), 6: (2, 4, 6, 8, 10, 12), 8: (1, 2, 4, 6, 8, 10, 11, 12)}
FULL = Path(tuple(range(12)), tuple(range(1, 13)))


@dataclass
class Batch:
    ix: np.ndarray
    ids: object
    types: object
    pick: tuple
    mask: object
    label: object
    target: dict
    regions: np.ndarray
    valid: np.ndarray


class Samples:
    def __init__(self, key):
        self.base = d = Data(key)
        t = training() if key == "tune" else validation()
        self.n = len(t)
        if self.n != d.n or not np.array_equal(d.address, [[a, b] for a, b, _, _ in t]):
            raise ValueError("Wrong set of input pairs")
        self.tasks = [v for _, _, v, _ in t]
        self.logs = [np.empty((len(v[0]) + v[2][0][3], 2), "f") for v in self.tasks]
        self.size = np.array([len(v[0]) for v in self.tasks])
        self.hidden = {k: d.layer(k) for k in LAYERS}

    def blocks(self, g=None, batch=32, fold=None, trace=False):
        take = np.arange(self.n) if fold is None else fold
        d = self.base
        sizes = self.size[take]
        if g is not None:
            sizes = sizes * g.uniform(0.92, 1.08, len(take))
        ids = take[np.argsort(sizes, kind="stable")]
        blocks = [ids[i : i + batch] for i in range(0, len(ids), batch)]
        if g is not None:
            g.shuffle(blocks)
        for ix in blocks:
            b = pack([self.tasks[i] for i in ix], [self.logs[i] for i in ix], Focus())
            r = b.regions
            if not np.array_equal(d.orig[ix], r[:, 4]) or not np.array_equal(
                d.size[ix], 1 + r[:, 2] - r[:, 1]
            ):
                raise ArithmeticError("Unaligned quotas")
            pos = np.arange(d.size[ix].max())[None, :]
            ok = pos < d.size[ix, None]
            flat = d.ptr[ix, None] + np.where(ok, pos, 0)
            token = np.where(ok & (pos > 0), r[:, 1, None] + pos - 1, 0)
            pick = (torch.arange(len(ix))[:, None], torch.from_numpy(token))
            target = (
                {k: torch.from_numpy(y[flat]).float() for k, y in self.hidden.items()}
                if trace
                else {}
            )
            yield Batch(
                ix,
                torch.from_numpy(b.ids),
                torch.from_numpy(b.types),
                pick,
                torch.from_numpy(ok[:, 1:]),
                torch.from_numpy(d.label[flat]),
                target,
                r,
                ok,
            )


def paths(depth, edges):
    through = END[depth]
    first = (0, *through[:-1])
    last = tuple(j - 1 for j in through)
    yield "first", Path(first, through)
    yield "last", Path(last, through)
    yield "edges", Path((*first[:-1], 11), through)
    yield "central", Path(tuple((a + b) // 2 for a, b in zip(first, last, strict=True)), through)
    yield "best", collapse(edges, depth)[0]


def legal():
    for i in range(12):
        for j in range(i + 1, min(12, i + 4) + 1):
            if not any(i < v < j for v in (4, 6, 8)):
                for k in range(i, j):
                    yield (i, j, k)


@torch.inference_mode()
def costs(full, batch):
    valid = batch.ids != 0
    x = [full.encode(batch.ids, batch.types)]
    for layer in full.stack:
        x.append(layer(x[-1], valid))
    weights = {}
    for i, end, j in legal():
        y = x[i + 1] if j == i else full.stack[j](x[i], valid)
        z = x[end]
        bad = ((y - z).square().mean(-1) * valid).sum(1)
        scale = (z.square().mean(-1) * valid).sum(1).clamp(min=1e-8)
        weights[(i, end, j)] = float((bad / scale).sum())
    return weights


def reconstruct(batch, logit):
    y = np.zeros((*batch.ids.shape, 2), "f")
    keep = batch.pick
    val = logit.detach().numpy()
    ix = np.nonzero(batch.valid)
    y[ix[0], keep[1].numpy()[ix]] = val[ix]
    return y


def table():
    return json.loads(RULES.read_bytes())


def path_for(size, form="chosen"):
    z = table()[str(size)]
    return Path(**z["candidates"][z["choice"] if form == "chosen" else form])


@torch.inference_mode()
def estimate():
    start = time.perf_counter()
    d = Samples("tune")
    w = Reference().w
    net = Student(w, FULL)
    group = np.random.default_rng(7445601).permutation(d.n)
    first, second = group[:160], group[160:448]
    costs_ = {k: 0.0 for k in legal()}
    parity = []
    for b in d.blocks(fold=first, trace=True):
        t, y = net(b.ids, b.types, b.pick, LAYERS)
        valid = torch.from_numpy(b.valid)
        delta = (t - b.label).abs()
        worst = float(delta[valid].max())
        hidden = max(float((y[k] - b.target[k]).abs()[valid].max()) for k in LAYERS)
        if worst > 2.0e-4 or hidden > 0.08:
            raise ArithmeticError((worst, hidden))
        parity.append(dict(n=len(b.ix), visible=int(valid.sum()), score=worst, half=hidden))
        for k, value in costs(net, b).items():
            costs_[k] += value / len(first)
    write("shortcut_audit", parity)
    write(
        "shortcut_edges",
        [dict(start=i, end=j, layer=k, distortion=v) for (i, j, k), v in costs_.items()],
    )
    out = {}
    scores = []
    for depth in DEPTHS:
        best = np.inf
        plan = out[depth] = {"candidates": {}}
        cache = {}
        for name, rule in paths(depth, costs_):
            plan["candidates"][name] = asdict(rule)
            if rule.layers not in cache:
                s = Student(w, rule)
                terms = np.zeros(4)
                for b in d.blocks(fold=second, trace=True):
                    t, y = s(b.ids, b.types, b.pick, LAYERS)
                    for j, kind in enumerate(("plain", "boundary", "dynamics", "both")):
                        terms[j] += float(error(t, b.label, b.mask, kind, y, b.target)) * len(b.ix)
                cache[rule.layers] = terms / len(second)
            plain, gate, dyn, both = cache[rule.layers]
            criterion = (plain + gate) * 0.5
            if criterion < best:
                best = criterion
                plan["choice"] = name
            scores.append(
                dict(
                    depth=depth,
                    policy=name,
                    criterion=criterion,
                    plain=plain,
                    gate=gate,
                    dyn=dyn,
                    both=both,
                    selected=" ".join(map(str, rule.layers)),
                    ends=" ".join(map(str, rule.ends)),
                )
            )
            print(
                depth,
                name,
                rule.layers,
                round(criterion, 4),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    write("shortcut_init", scores)
    RULES.write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
    DIR.mkdir(exist_ok=True, parents=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    estimate()

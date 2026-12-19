"""Live, single-queue forum searches with fresh reader calls at every purchase."""

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import orjson

from src.data import CACHE
from src.forum_serve import ACCESS, ALL, TITLE, Checks, decide
from src.nano_order import NAMES
from src.review_discount import ranks
from src.review_tokens import Tape

from .common import write
from .forum_cases import Grade, Input, blocks
from .forum_counter import cpu, eligible, rules
from .forum_index import DEV, ORDER, load, path
from .forum_tape import file
from .nano_rank import STATIC
from .race_device import model, physical


def stamp():
    mx.synchronize()
    return time.perf_counter()


class Group:
    """Static retrieval tapes and live model only. No ratings or archived replies."""

    def __init__(self, name):
        b = load(name)
        self.questions = b.questions
        self.tapes = {
            "body": Tape.open(file(name, "full")),
            "title": Tape.open(file(name, "title")),
        }
        with np.load(path(name, "full")) as f:
            self.proposal = f["static"][:, :100]
            self.channels = [f[k] for k in STATIC]

    def run(self, s, net, k, cfg):
        t0 = stamp()
        all_ids = self.proposal[s]
        ids = all_ids[:, :32]
        positions = ranks(ids, [v[s] for v in self.channels]) if k in (*ACCESS, TITLE) else None
        tapes = {
            key: source.ask(net.t, self.questions[s], ids)
            for key, source in self.tapes.items()
            if key == "body" or k == TITLE
        }
        fee = tapes["body"].prices
        lengths = tapes["title"].prices if k == TITLE else None
        t1 = stamp()
        padded = 0
        inference = 0.0
        calls = 0

        def ask(view, mask):
            nonlocal padded, inference, calls
            begin = stamp()
            values, work = physical(net, tapes[view], mask)
            padded += work
            calls += (int(mask.sum()) + 31) // 32
            inference += stamp() - begin
            return values[mask]

        invoice = Checks(fee, lengths, ask)
        order = decide(ids, positions, invoice, k, cfg)
        t2 = stamp()
        result = all_ids.copy()
        result[:, :32] = np.take_along_axis(ids, order, axis=1)
        payload = orjson.dumps(np.ascontiguousarray(result), option=orjson.OPT_SERIALIZE_NUMPY)
        t3 = stamp()
        body = np.isfinite(invoice.scores["body"])
        title = np.isfinite(invoice.scores["title"])
        record = dict(
            n=len(ids),
            pairs=invoice.shown,
            opened=body.sum(),
            titles=title.sum(),
            tokens=invoice.bill,
            padded=padded,
            model_batches=calls,
            rounds=invoice.rounds,
            price_s=t1 - t0,
            review_s=inference,
            allocation_s=t2 - t1 - inference,
            output_s=t3 - t2,
            response=len(payload),
            seconds=t3 - t0,
        )
        return record, order, invoice


def check_net(group, s, net, view):
    tape = group.tapes[view].ask(net.t, group.questions[s], group.proposal[s, :32])
    mask = np.zeros_like(tape.prices, bool)
    place = np.random.default_rng(550).choice(mask.size, min(128, mask.size), replace=False)
    mask.ravel()[place] = True
    return mask, physical(net, tape, mask)[0]


def verify(name, group, net, fixture, phase):
    data = []
    for view, archived in (("body", fixture.full), ("title", fixture.title)):
        s = slice(0, 8)
        m, v = check_net(group, s, net, view)
        diff = abs(v[m] - archived[s][m])
        data.append(
            dict(
                task=name,
                view=view,
                phase=phase,
                checks=len(diff),
                mae=diff.mean(),
                maximum=diff.max(),
            )
        )
        if np.max(diff) > (1e-3 if phase == "cpu" else 0.25):
            raise ArithmeticError(data[-1])
    return data


def audit(x, g, s, k, cfg, order, invoice):
    """Use archived replies only after the actual order and invoice are sealed."""
    ref, base = cpu(x, s, k, cfg)
    err = []
    changes = 0
    check = 0.0
    for view, old, fees in (("body", x.full, x.bcost), ("title", x.title, x.tcost)):
        actual = invoice.scores[view]
        paid = np.isfinite(actual)
        changes += np.count_nonzero(paid != np.isfinite(ref.scores[view]))
        if paid.any():
            if not np.array_equal(fees[s], invoice.fee[view]):
                raise ArithmeticError("Price drift")
            diff = abs(old[s][paid] - actual[paid])
            err.append(diff)
            check += fees[s][paid].sum()
    if check != invoice.bill:
        raise ArithmeticError("Wrong total")
    gaps = np.concatenate(err) if err else np.array([0.0])
    np.testing.assert_array_equal(
        np.sort(order, axis=1), np.broadcast_to(np.arange(32), order.shape)
    )
    scores = g[s].evaluate(np.stack((order, base), 1))
    v = scores[:, 0].sum(0)
    return dict(
        max_diff=gaps.max(),
        sum_abs=gaps.sum(),
        above_001=int((gaps > 0.001).sum()),
        above_01=int((gaps > 0.01).sum()),
        above_limit=int((gaps > 0.25).sum()),
        mask_changes=changes,
        order_changes=(order != base).any(1).sum(),
        winners=(order[:, 0] != base[:, 0]).sum(),
        offline=scores[:, 1, 0].sum(),
        **dict(zip(NAMES, v, strict=True)),
    )


class Subsets:
    def __init__(self, g):
        self.x = g

    def __getitem__(self, s):
        x = self.x
        return Grade(x.y[s], x.count[s], x.recall[s], x.late[s], x.marked[s])


def journal(name, idx, phase):
    return CACHE / "forum" / name / f"actual-{phase}-{idx}.json"


def write_group(dest, rows):
    data = orjson.dumps(rows, option=orjson.OPT_SERIALIZE_NUMPY)
    temp = Path(str(dest) + ".part")
    temp.write_bytes(data)
    temp.replace(dest)


def run(phase):
    if phase not in ("cpu", "pilot", "test"):
        raise ValueError(phase)
    if phase == "cpu":
        mx.set_default_device(mx.cpu)
    else:
        mx.set_default_device(mx.gpu)
    start = stamp()
    net = model("released-0")
    built = stamp()
    cfg = rules()
    ready = stamp()
    setup = [
        dict(
            phase=phase,
            device="cpu" if phase == "cpu" else "gpu",
            reader_s=built - start,
            policy_s=ready - built,
            batch=32,
        )
    ]
    prefix = f"forum_live_{phase}"
    write(prefix + "_setup", setup)
    records = []
    diagnostics = []
    count = 0
    for name in ORDER if phase == "test" else DEV[:1]:
        group = Group(name)
        x = Input.read(name)
        g = Subsets(Grade.read(x, release_test=phase == "test"))
        if phase != "test" or name == ORDER[0]:
            diagnostics.extend(verify(name, group, net, x, phase))
            write(prefix + "_parity", diagnostics)
        order = list(eligible(name) if phase == "test" else ALL)
        for sl in (
            blocks(len(x.ids)) if phase == "test" else (slice(0, 2 if phase == "cpu" else 50),)
        ):
            dest = journal(name, sl.start, phase)
            offset = count % len(order)
            keys = order[offset:] + order[:offset]
            if count % 2:
                keys = keys[::-1]
            count += 1
            if phase == "test" and dest.exists():
                rows = json.loads(dest.read_bytes())
                if [r["method"] for r in rows] != keys:
                    raise ValueError("Check prior timing series")
            else:
                rows = []
                for pos, k in enumerate(keys):
                    info, idx, bill = group.run(sl, net, k, cfg)
                    notes = audit(x, g, sl, k, cfg, idx, bill)
                    rows.append(
                        dict(task=name, offset=sl.start, slot=pos, method=k, **info, **notes)
                    )
                write_group(dest, rows)
            records.extend(rows)
            print(
                phase,
                name,
                sl.start,
                sl.stop,
                len(keys),
                round(sum(v["seconds"] for v in rows), 3),
                round(max(v["max_diff"] for v in rows), 5),
                sum(v["above_limit"] for v in rows),
                flush=True,
            )
        write(prefix + "_groups", records)
    if phase != "test" and any(v["above_limit"] for v in records):
        raise ArithmeticError("Pilot observation beyond device tolerance")


if __name__ == "__main__":
    run(sys.argv[1])

"""Independent, aligned title counts for every fixed reader and later aperture comparison."""

import numpy as np

from . import pepper, tarragon_labels
from .almond_read import MODES, stem
from .caraway_stats import aggregate, group_ids, ordered
from .chervil_field import METHODS
from .data import RESULTS
from .fennel import NAMES, POLICIES
from .guten import check
from .pepper_grade import shape
from .saffron_stats import open_panel
from .tarragon_stats import PANELS, SIZES

READERS = ("chervil", "borage", *map(stem, MODES))
WIDTH = len(METHODS) * 4


def display(reader):
    return "fennel" if reader == "chervil" else reader


def labels(part):
    with np.load(RESULTS / f"saffron_{part}_groups.npz") as f:
        names = (
            *tarragon_labels.NAMES,
            *("menu_" + str(t) for t in f["names"]),
            *("path_" + t for t in pepper.NAMES),
        )
        direct = np.r_[tarragon_labels.DIRECT & tarragon_labels.LIMIT, f["direct"], pepper.DIRECT]
        matched = np.r_[
            tarragon_labels.WIDE & tarragon_labels.KEEP, f["wide"] & f["nested"], pepper.WIDE
        ]
    check(len(set(names)) == len(names) == len(direct) == len(matched))
    return dict(names=np.asarray(names), direct=direct, matched=matched)


def new_labels(readers):
    names = np.array([reader + "_" + k for reader in readers for k in NAMES])
    direct = np.tile(np.asarray([p.control for p in POLICIES]), len(readers))
    matched = np.tile(np.asarray([p.guard == "wide" and p.nested for p in POLICIES]), len(readers))
    return dict(names=names, direct=direct, matched=matched)


def pack(stream, part):
    titles, flags, body = zip(*stream, strict=True)
    titles = np.asarray(titles)
    flags = np.asarray(flags, bool)
    check((len(titles), len(set(titles))) == SIZES[part])
    body = np.stack(body)
    check(((body == 0) | (body == 1)).all() and (body[:, 0] == 1).all())
    out = {}
    for k, keep in zip(PANELS[part], (np.ones(len(titles), bool), flags, ~flags), strict=False):
        q = aggregate(group_ids(titles[keep]), body[keep])
        check(q.max() < 32768 and np.all(q <= q[:, :1]) and int(q[:, 0].sum()) == keep.sum())
        out[k] = ordered(q).astype("i2")
    return out


def unpack(body, nread):
    start = 4 + nread * WIDTH
    answers = body[:, 4:start].reshape(len(body), nread, len(METHODS), 2, 2)
    views = body[:, start:].reshape(len(body), -1, 3)
    check(
        (answers[..., 1] <= answers[..., 0]).all()
        and (answers[..., 1] <= body[:, None, None, 1:3]).all()
    )
    check(
        (views <= body[:, 3, None, None]).all()
        and (body >= 0).all()
        and (body <= body[:, :1]).all()
    )
    return body[:, :4], answers, views


def match(head, tally, expected):
    rows = np.column_stack([head, tally.reshape(len(tally), -1)])
    check(np.array_equal(ordered(rows), ordered(expected)))


def audit_qa(head, tally, reader, part, k):
    with np.load(RESULTS / f"{reader}_{part}_qa.npz") as f:
        raw = f[k + "_selected"].reshape(len(head), len(METHODS), 2, 6)
    d = np.column_stack([raw[:, 0, 0, 0], raw[:, 0, :, 1], raw[..., 2:4].reshape(len(head), -1)])
    match(head[:, :3], tally, d)


def audit_screen(head, tally, reader, part, k):
    with np.load(RESULTS / f"{display(reader)}_{part}_display.npz") as f:
        raw = f[k + "_counts"]
    d = np.column_stack([raw[:, [0, 2, 3, 1]], raw[:, 4 : 4 + 3 * len(NAMES)]])
    match(head, tally, d)


def audit_history(head, views, part, k):
    with np.load(RESULTS / f"saffron_{part}_groups.npz") as f:
        n, _, a, _ = open_panel(dict(f), k)
        data = f[k + "_counts"][:, [0, 2, 3, 1]]
    with np.load(RESULTS / f"pepper_{part}_groups.npz") as f:
        _, b = shape(dict(f), k)
    rows = np.concatenate([a["earlier"], a["text"], b["text"]], axis=1)
    check(rows.shape == views.shape and np.array_equal(n, data[:, 0]))
    match(head, views, np.column_stack([data, rows.reshape(len(head), -1)]))
    for j, key in enumerate(READERS[:2]):
        u = j * tarragon_labels.BLOCK
        audit_screen(head, views[:, u : u + len(NAMES)], key, part, k)


def confirm(data, part, readers):
    info = labels(part) if len(readers) == 2 else new_labels(readers)
    check(all(np.array_equal(v, data[k]) for k, v in info.items()))
    for k in PANELS[part]:
        head, qa, views = unpack(data[k], len(readers))
        check((head[:, 0] > 0).all() and views.shape == (len(head), len(info["names"]), 3))
        if len(readers) == 2:
            audit_history(head, views, part, k)
        for j, key in enumerate(readers):
            audit_qa(head, qa[:, j], key, part, k)
            if len(readers) != 2:
                u = j * len(NAMES)
                audit_screen(head, views[:, u : u + len(NAMES)], key, part, k)

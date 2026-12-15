"""Test a forecast-based late-address bonus while holding the primary span fixed."""

import json
import sys
from itertools import product

import numpy as np

from src.data import CACHE, OUT
from src.suggestions import top
from src.supplement import practical

from .common import Trial, write
from .protect_views import Problem
from .suggestions import BASE
from .supplement import CONFIG

FILE = OUT / "secondary.json"
MODELS = ("none", "main", "dflow", "dlocal", "donce")
EVEN = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
DEPTHS = ("first", "spill")


def evidence(t, tag):
    if tag == "none":
        return np.zeros_like(t.p)
    with np.load(CACHE / "aperture" / f"{t.split}_posterior_{tag}.npz") as f:
        assert np.array_equal(f["ids"][t.rows], t.ids)
        return f["evidence"][t.rows]


def depth(z, mode):
    if mode == "first":
        return z.first
    plan = json.loads(CONFIG.read_bytes())["spill_direct_primary"]
    _, n, _ = practical(z.b, lambda i, k: z.t.o[i, k], BASE, plan)
    return n


def forecast(z, topic, n, setting):
    return priority(
        z.b,
        z.y,
        topic,
        n,
        z.full[:, 0],
        **{k: setting[k] for k in ("gain", "strength", "fallback", "bonus")},
    )


def priority(b, y, topic, n, w, gain, strength, fallback, bonus):
    idx = np.arange(b.shape[1])
    val = b + gain * topic + strength * np.where(idx < n[:, None], y, fallback) + bonus * (idx >= 3)
    return top(val, w)


def select():
    x = Problem(Trial("check", 3072))
    options = {}
    all_rows = []
    for mode in DEPTHS:
        n = depth(x, mode)
        for tag in MODELS:
            feature = evidence(x.t, tag)
            rows = []
            for gain, strength, fallback, bonus in product(
                ([0] if tag == "none" else (0.25, 0.5, 1, 1.5, 2, 3, 5, 8)),
                [0, 0.25, 0.5, 1, 1.5],
                [-1.25, -3, -5],
                EVEN,
            ):
                if not strength and fallback != -1.25:
                    continue
                cfg = dict(
                    tag=tag, mode=mode, gain=gain, strength=strength, fallback=fallback, bonus=bonus
                )
                order = forecast(x, feature, n, cfg)
                delta = x.cover(order) - x.target
                vals = dict(cfg)
                for group, idx in x.groups.items():
                    v = delta[idx].mean(0)
                    vals[group + "3"] = v[2]
                    vals[group + "5"] = v[4]
                vals["excess"] = sum(
                    max(-0.0025 - vals[q], 0) for q in ["all3", "all5", "miss3", "miss5"]
                )
                vals["objective"] = sum(vals[q] for q in ["late3", "late5"]) + 0.1 * (
                    vals["miss3"] + vals["miss5"]
                )
                rows.append(vals)
            for style in ("late", "plain"):
                f = rows if style == "late" else [a for a in rows if a["bonus"] == 0]
                z = min(f, key=lambda r: (r["excess"], -r["objective"], r["bonus"]))
                options[f"{mode}_{tag}_{style}"] = {k: z[k] for k in cfg}
                print(
                    mode,
                    tag,
                    style,
                    z["gain"],
                    z["bonus"],
                    round(z["excess"], 4),
                    round(z["objective"], 4),
                    flush=True,
                )
            all_rows.extend(rows)
    FILE.write_text(json.dumps(options, indent=2) + "\n")
    write("secondary_check", all_rows)


def evaluate(part):
    x = Problem(Trial(part))
    tables = json.loads(FILE.read_bytes())
    rows = []
    heads = {k: evidence(x.t, k) for k in MODELS}
    depths = {m: depth(x, m) for m in DEPTHS}
    for key, cfg in tables.items():
        n = depths[cfg["mode"]]
        feature = heads[cfg["tag"]]
        order = forecast(x, feature, n, cfg)
        assert np.array_equal(order[:, 0], x.full[:, 0])
        hidden = np.where(x.pos < n[:, None], x.y, np.nan)
        replay = priority(
            x.b,
            hidden,
            feature,
            n,
            x.full[:, 0],
            **{k: cfg[k] for k in ("gain", "strength", "fallback", "bonus")},
        )
        assert np.array_equal(replay, order)
        r = x.rows(key, order, n, detail=True)
        a, b, c = r
        print(
            part,
            key,
            *(round(q[k], 5) for q in (a, b, c) for k in ("delta3", "delta5")),
            flush=True,
        )
        rows += r
    write(f"secondary_{part}", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "select":
            select()
        else:
            evaluate(job)

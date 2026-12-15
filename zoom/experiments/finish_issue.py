"""Lock exact excerpts, token prices and all purchases before receiving any new answer."""

import hashlib
import json
import sys
from time import perf_counter as clock

import numpy as np
import orjson
import pandas as pd

from src.data import RESULTS, key
from src.finish import NAMES, purchase
from src.finish_contract import (
    ALL,
    CAP,
    INTACT,
    PRIMARY,
    SECONDARY,
    WAVES,
    assignments,
    build,
    tag,
    work,
)
from src.finish_excerpts import sort_by_score
from src.finish_market import offers
from src.finish_proof import numeric, read
from src.turns import formatted, passage

from .common import write
from .finish_lean_run import address, signature
from .finish_pages import Edition, official
from .finish_proof import filename
from .finish_read import COLUMNS, FOLDER, TEST, path
from .finish_roster import frame, names
from .finish_select import STEPS, TOL, WINNERS, objective

SEED = 90527


def plan(tree, f, c, cap):
    """Bind all input prices, ordering, window costs and exposures to the proof."""
    for k, v in numeric(f, c.menus, cap).items():
        if tree[k] != v:
            raise ValueError(f"Different {k} in saved menu")
    choice = tree["result"]["plan"]
    return [m.flags(pos) for m, pos in zip(c.menus, choice, strict=True)]


def released(lean, b, i, p):
    if lean[f"digest_{i}"].item() != signature(b.x, i, p.keys):
        raise ValueError("Wrong question or source for the sentence filter")
    z = lean[f"values_{i}"]
    if z.shape != (sum(len(u.words) for u in p.docs), 2) or not np.isfinite(z).all():
        raise ValueError("Missing or repeated sentence score")
    return z


def planner(b, i, levels, lean, tree, config):
    """Measure components once. The common page is prepared for the learned arms only."""
    t0 = clock()
    p = b.prepare(i, levels)
    pos = b.positions(i, p.keys)
    t1 = clock()
    out = {k: p.entire(lv) for k, lv in zip(INTACT, COLUMNS, strict=True)}
    for k, lv in zip(INTACT, COLUMNS, strict=True):
        expected = "".join(passage(h, b.x["docs"][h]) for h in levels[lv])
        if p.emit(out[k]) != expected:
            raise ValueError("Changed the delivered whole paragraphs")
    t2 = clock()
    z = released(lean, b, i, p)
    out["lean"] = p.separate(z.argmax(1).astype(bool))
    out["rank"] = sort_by_score(p, z[:, 1] - z[:, 0], 256)
    t3 = clock()
    chosen = config["field"]
    f = objective(b, i, pos, chosen)
    c = p.menu(chosen["kind"], chosen["whole"], budget=256)
    t4 = clock()
    tr = c.optimize(f, 256, STEPS, TOL)
    out["field"] = tr.reading()
    t5 = clock()
    out["first"] = tr.reading(0)
    out["match"] = c.optimize(f.direct(), 256, STEPS, TOL).reading()
    t6 = clock()
    out["optimal"] = plan(tree, f, c, 256)
    t7 = clock()
    chosen = config["linear"]
    g = objective(b, i, pos, chosen)
    v = p.menu(chosen["kind"], chosen["whole"], budget=256)
    t8 = clock()
    out["linear"] = v.optimize(g, 256, STEPS, TOL).reading()
    t9 = clock()
    for name in ALL:
        p.verify(out[name], CAP[name])
        p.verify(out["long"], 1536, out[name])
    return (
        p,
        out,
        dict(
            page=t1 - t0,
            audit=t2 - t1,
            released=t3 - t2,
            menu=t4 - t3,
            solve=t5 - t4,
            match=t6 - t5,
            proof_lookup=t7 - t6,
            direct_menu=t8 - t7,
            direct_solve=t9 - t8,
            steps=len(tr.stats),
            gap=tr.stats[-1, 2] - tr.stats[-1, 1],
        ),
    )


def demand(p, flags, name, question, t):
    users, sizes, result = {}, {}, []
    for arm in ALL:
        take = flags[arm]
        a = clock()
        words = p.verify(take, CAP[arm])
        text, digest = build(name, question, p.emit(take))
        start = clock()
        n = len(t.encode(formatted(text), add_special_tokens=False).ids)
        stop = clock()
        if not 0 < n <= 16384:
            raise ValueError("Generator context exceeded")
        users[arm] = text
        sizes[arm] = n
        result.append(
            dict(
                role=arm,
                cap=CAP[arm],
                tokens=n,
                words=words,
                paragraphs=sum(u.any() for u in take),
                sentences=sum(u.sum() for u in take),
                cuts=sum(u.any() and not u.all() for u in take),
                spans=sum(len(d.intervals(u)) for d, u in zip(p.docs, take, strict=True)),
                fingerprint=digest,
                display=hashlib.sha256(p.layout(take).tobytes()).hexdigest(),
                render=start - a,
                quote=stop - start,
            )
        )
    owner = assignments(users)
    for row in result:
        k = row["role"]
        source = owner[k]
        row.update(issued=source, extra=int(source in SECONDARY), new=int(source == k))
        if not np.array_equal(p.layout(flags[k]), p.layout(flags[source])):
            raise ValueError("Shared prompt with different addresses")
    return users, sizes, owner, result


def decide(b, table, tickets, device):
    all_orders = []
    idx = table["index"].to_numpy()
    fees = np.array([[tickets[item][k] for k in INTACT] for item in table.item], "i")
    slots = np.arange(len(idx))
    if [v for v, _ in b.requests] != idx.tolist():
        raise ValueError("Arrival order mismatch")
    for mode, archive in ([("gpu", official(b.j))] if device else []) + [("cpu", path(b.j))]:
        with np.load(archive) as v:
            if not np.array_equal(b.masks, v["mask"]) or not np.array_equal(b.ids, v["ids"]):
                raise ValueError("Different delivered screens")
            for policy in NAMES:
                a = v[policy][idx][:, COLUMNS]
                if not np.isfinite(a).all() or np.min(np.diff(a, axis=1)) < -1e-8:
                    raise ValueError("Invalid nested forecast")
                for group, rows in table.groupby("batch").indices.items():
                    n = len(rows)
                    x = clock()
                    buy = purchase(a[rows], fees[rows])
                    charge = clock() - x
                    used = fees[slots[rows], buy].sum()
                    cap = fees[rows, 1].sum()
                    if used > cap:
                        raise ValueError("Token limit exceeded")
                    for u, k in zip(rows, buy, strict=True):
                        all_orders.append(
                            dict(
                                book=b.j,
                                item=table.item[u],
                                device=mode,
                                batch=group,
                                n=n,
                                policy=policy,
                                choice=k,
                                chosen=INTACT[k],
                                tokens=fees[u, k],
                                short=a[u, 0],
                                middle=a[u, 1],
                                long=a[u, 2],
                                increase=a[u, 2] - a[u, 0],
                                used=used,
                                cap=cap,
                                overhead=charge / n,
                            )
                        )
    return all_orders


def buy_views(table, tickets, values):
    """Choose one of several presentations, including their different citation costs."""
    for bank, names_ in [("native", PRIMARY[:-1]), ("all", PRIMARY)]:
        fees = np.array([[tickets[item][k] for k in names_] for item in table.item], "i")
        for policy in values[table.item[0]][bank]:
            a = np.stack([values[item][bank][policy] for item in table.item])
            for group, rows in table.groupby("batch").indices.items():
                n = len(rows)
                for price, col in (("short", 0), ("middle", 1)):
                    if price == "short" and policy != "joint":
                        continue
                    cap = int(fees[rows, col].sum())
                    begin = clock()
                    out = purchase(a[rows], fees[rows], cap)
                    extra = clock() - begin
                    used = int(fees[rows, out].sum())
                    if used > cap:
                        raise ValueError("Exceeded the menu allowance")
                    for i, t in zip(rows, out, strict=True):
                        yield dict(
                            book=table.book[i],
                            item=table.item[i],
                            batch=group,
                            n=n,
                            bank=bank,
                            policy=policy,
                            price=price,
                            chosen=names_[t],
                            tokens=fees[i, t],
                            value=a[i, t],
                            cap=cap,
                            used=used,
                            overhead=extra / n,
                        )


def create(stage, data, tickets, owner, shown):
    """Random order between cases. Full rotations of a random permutation within cases."""
    rng = np.random.default_rng(SEED)
    parts = 1 if stage == "pilot" else WAVES
    groups = np.array_split(rng.permutation(list(data)), parts)
    log = []
    placement = {}
    for family, members in (("base", PRIMARY), ("extra", SECONDARY)):
        for wave, items in enumerate(groups, 1):
            task = tag(stage, family, wave)
            inputs = []
            for slot, x in enumerate(items):
                item = int(x)
                if slot % len(members) == 0:
                    rotation = rng.permutation(members).tolist()
                eligible = [r for r in rotation if owner[item][r] == r]
                rotation = rotation[1:] + rotation[:1]
                if not eligible:
                    continue
                inputs.append(work(item, data[item], tickets[item], eligible))
                for rank, method in enumerate(eligible):
                    placement[item, method] = dict(
                        wave=wave,
                        family=family,
                        task=task,
                        serial=len(inputs) - 1,
                        slot=rank,
                    )
            if not inputs:
                continue
            raw = orjson.dumps(inputs)
            path_in = FOLDER / f"{task}-inputs.json"
            if (FOLDER / f"{task}-outputs.json").exists() and (
                not path_in.is_file() or raw != path_in.read_bytes()
            ):
                raise ValueError("Would change a prior answer request")
            path_in.write_bytes(raw)
            log.append(
                dict(
                    task=task,
                    family=family,
                    wave=wave,
                    items=len(inputs),
                    calls=sum(len(r["turns"]) for r in inputs),
                    tokens=sum(z["lengths"][0][0] for r in inputs for z in r["turns"]),
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            )
    for a in shown:
        a.update(placement[a["item"], a["issued"]])
    return log


def main(stage):
    from .turn_cache import tokenizer

    if stage not in ("pilot", "test"):
        raise ValueError("Choose pilot or test")
    device = stage == "test"
    config = json.loads(WINNERS.read_bytes())
    proof = {(v["item"], v["cap"]): v for v in read(filename(stage))}
    count = 1366 if device else 8
    if len(proof) != 2 * count:
        raise ValueError("Require the complete proof panel")
    lex = tokenizer()
    inventory = names()
    shown, plans, records, initial = [], [], [], []
    multi, scores = [], []
    prompts, tickets, share = {}, {}, {}
    for j in TEST if device else [16]:
        b = Edition(j, device=device)
        table = frame(j)
        values = {}
        for k in ("field", "linear"):
            temp = config[k]["temp"]
            a = clock()
            b.probability(temp)
            initial.append(
                dict(
                    book=j,
                    n=len(table),
                    role=k,
                    load=b.initialized,
                    temperature=temp,
                    law=clock() - a,
                )
            )
        with np.load(address(j)) as lean:
            for (i, levels), row in zip(b.requests, table.itertuples(index=False), strict=True):
                item = int(row.item)
                question = b.x["questions"][i]
                if i != row.index or item in prompts or key(question) != row.question:
                    raise ValueError("Repeated or unexpected request")
                p, flags, times = planner(b, i, levels, lean, proof[item, 256], config)
                prompts[item], tickets[item], share[item], meta = demand(
                    p, flags, inventory[j], question, lex
                )
                common = dict(book=j, index=i, item=item, batch=row.batch)
                values[item] = {}
                for bank, roles in [("native", PRIMARY[:-1]), ("all", PRIMARY)]:
                    begin = clock()
                    distribution = b.probability(config["field"]["temp"])
                    values[item][bank] = offers(
                        p,
                        [flags[k] for k in roles],
                        distribution,
                        i,
                        b.positions(i, p.keys),
                        config["field"],
                    )
                    times["price_" + bank] = clock() - begin
                for k, role in enumerate(PRIMARY):
                    scores.append(
                        dict(
                            **common, role=role, **{c: v[k] for c, v in values[item]["all"].items()}
                        )
                    )
                for name_, native in values[item]["native"].items():
                    if not np.allclose(native, values[item]["all"][name_][:-1], rtol=0, atol=1e-12):
                        raise ValueError("Changing an optional reader influenced another view")
                shown.extend(dict(**common, **v) for v in meta)
                plans.append(dict(**common, **times))
        records.extend(decide(b, table, tickets, device))
        multi.extend(buy_views(table, tickets, values))
        print(j, len(prompts), len(shown), len(records), flush=True)
    if len(prompts) != count:
        raise ValueError("Panel is incomplete")
    manifest = create(stage, prompts, tickets, share, shown)
    prefix = "finish_" + stage
    for name, result in (
        ("inputs", shown),
        ("plans", plans),
        ("purchase", records),
        ("decisions", multi),
        ("offers", scores),
        ("opening", initial),
        ("manifest", manifest),
    ):
        write(prefix + "_" + name, result)
    q = pd.DataFrame(shown)
    charges = q.groupby("role").agg(
        n=("item", "size"),
        requests=("new", "sum"),
        words=("words", "mean"),
        prefill=("tokens", "mean"),
        longest=("tokens", "max"),
        cuts=("cuts", "mean"),
    )
    print(charges.round(2).to_string(), flush=True)
    print(pd.DataFrame(manifest).groupby("family")[["items", "calls", "tokens"]].sum(), flush=True)
    if not (RESULTS / f"{prefix}_manifest.csv").is_file():
        raise ValueError("Missing prompt manifest")


if __name__ == "__main__":
    main(*sys.argv[1:])

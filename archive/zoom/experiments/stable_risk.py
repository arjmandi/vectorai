"""Reproduce the full ordered sessions with at least one change in arithmetic."""

import json
import random
from collections import Counter

from src.stable_risk import counts, extra, selected

from .stable_case import SEALS, device
from .stable_charge import ROLES, TASKS, save, tokens, verify
from .stable_live import HOME as ORIGINAL
from .stable_live import digest, pack
from .stable_online import METHODS, check, session, summary
from .triangle_cases import waves

HOME = ORIGINAL.parent / "risk"


def roster():
    rng = random.Random(325619)
    frames = [c for t in TASKS for c in waves(t) if c.role in ROLES]
    selected_cases = []
    for c in frames:
        if selected(c):
            methods = list(METHODS)
            rng.shuffle(methods)
            selected_cases.append((c, methods))
    if (
        len(frames) != 684
        or len({c.name for c in frames}) != 684
        or len(selected_cases) != 39
        or any(selected(c) != 1 for c, _ in selected_cases)
        or Counter(c.role for c, _ in selected_cases) != {k: 13 for k in ROLES}
    ):
        raise ArithmeticError("Panel differs from cost study")
    return selected_cases


def verify_row(home, net, tok, i, c, order):
    seqs = tokens(tok, c)
    key = dict(questions=digest(seqs), role=c.role, name=c.name, order=order, index=i)
    file = home / f"{i:02d}.json"
    if not file.exists():
        rows = session(net, tok, seqs, i, c.role, order)
        check(rows, seqs, i, c.role, order)
        extra(rows, c)
        entry = dict(**key, rows=rows)
        file.with_suffix(".part").write_bytes(pack(dict(item=entry, receipt=digest(entry))))
        file.with_suffix(".part").replace(file)
    meta = json.loads(file.read_bytes())
    entry = meta["item"]
    if digest(entry) != meta["receipt"] or any(entry[k] != v for k, v in key.items()):
        raise ArithmeticError("Changed inputs or receipt")
    check(entry["rows"], seqs, i, c.role, order)
    return dict(session=i, role=c.role, digest=meta["receipt"]), extra(entry["rows"], c)


def main():
    verify(
        *SEALS,
        "STABLE-CASE",
        "STABLE-TAIL",
        "STABLE-TAIL-CODE",
        "STABLE-LIVE",
        "STABLE-LIVE-CODE",
        "STABLE-ONLINE-PLAN",
        "STABLE-ONLINE-COST",
        "STABLE-ONLINE-CODE",
        "STABLE-ONLINE",
        "STABLE-RISK-PLAN",
        "STABLE-RISK-CODE",
    )
    group = roster()
    net, tok = device()
    HOME.mkdir(parents=True, exist_ok=True)
    records, inventory = [], []
    for i, (c, methods) in enumerate(group):
        info, rows = verify_row(HOME, net, tok, i, c, methods)
        inventory.append(info)
        records.extend(rows)
        print("checked", i + 1, c.role, round(sum(r["seconds"] for r in rows), 3), flush=True)
    if len(records) != 39 * 16 or sum(r["example"] * r["risk"] for r in records) != 4:
        raise ArithmeticError("Expected the six-token case among 39 affected requests")
    save("risk_sessions", inventory)
    save("risk_timing", records)
    save("risk_summary", list(summary(records)))
    save("risk_counts", list(counts(records)))


if __name__ == "__main__":
    main()

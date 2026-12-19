"""Replay online schedules before testing the row-equivalence hypothesis on the GPU."""

import csv
from collections import Counter

from src.stable import free
from src.stable_tail import Threshold
from src.triangle import exposed

from .stable_charge import PRIMARY, ROLES, ROOT, cases, save, verify
from .turn_generate import FOLDER

WIDTHS = (1, 6, 9, 10, 12, 16, 32, 64, 128, 256)


def regime(n):
    if n < 1:
        raise ValueError("No computation")
    return 0 if n < 6 else 1 if n < 9 else 2 if n == 9 else 3


def labels(n, cap=512):
    a, b = divmod(n, cap)
    return bytes([regime(cap)]) * (a * cap) + (bytes([regime(b)]) * b if b else b"")


def practical(seqs, retained):
    """Class labels are descriptive. A change does not guarantee any numerical difference."""
    previous = b""
    counts = Counter()
    for seq, k in zip(seqs, retained, strict=True):
        n = len(seq)
        if k > len(previous) or k >= n:
            raise ValueError("Wrong retention")
        reference = labels(n)
        used = previous[:k] + labels(n - k)
        inherited = used[:k] != reference[:k]
        local = used[k:] != reference[k:]
        counts.update(
            terminal=int(reference[-1] != used[-1]),
            earlier=int(inherited),
            active=int(local),
            any_risk=int(inherited or local),
            short_original=int(reference[-1] != 3),
            short_current=int(used[-1] != 3),
        )
        previous = used
    return counts


def simulate(seqs, low, t):
    count = Counter(sessions=1, requests=len(seqs), lower=low.cost)
    previous = ()
    for seq, k in zip(seqs, low.retained, strict=True):
        z = t.next(previous, seq)
        before = t.main(len(previous))
        now = t.main(len(seq))
        k0 = min(before, now, k)
        unprotected = sum(
            exposed(end - size, size) for end, size in zip(z.ends, z.sizes, strict=True)
        )
        count.update(
            tokens=z.tokens,
            pairs=z.pairs,
            calls=len(z.ends),
            cost=PRIMARY.cost(z.tokens, z.pairs, len(z.ends)),
            short=int(z.tail > 0),
            stop_previous=int(before < k),
            stop_current=int(now < k),
            transfer=int(z.keep < k0),
            lost_tail=k - k0,
            lost_block=k0 - z.keep,
            exposed=unprotected,
            corrected=int(unprotected > 0),
        )
        if z.keep > k or k - z.keep > 2 * (t.minimum - 1):
            raise ArithmeticError("Excess recomputation")
        previous = seq
    if not (
        count["cost"] >= low.cost
        and count["calls"] >= low.calls
        and count["tokens"] - low.tokens == count["lost_tail"] + count["lost_block"]
    ):
        raise ArithmeticError("Inconsistent bill")
    count.update(
        unchanged=int(count["tokens"] == low.tokens), minimum=int(count["cost"] == low.cost)
    )
    return count


def total(panels):
    log = {(role, w): Counter() for role in ROLES for w in WIDTHS}
    risk = {role: Counter() for role in ROLES}
    for chain, seqs in panels:
        low = free(seqs, PRIMARY)
        risk[chain.role].update(practical(seqs, low.retained))
        for w in WIDTHS:
            log[chain.role, w].update(simulate(seqs, low, Threshold(512, w)))
    with (ROOT / "results/stable_costs.csv").open() as f:
        costs = {
            r["role"]: r
            for r in csv.DictReader(f)
            if all(int(r[k]) == v for k, v in vars(PRIMARY).items())
        }
    output = []
    for (role, w), stats in log.items():
        comp = costs[role]
        details = {
            f"{tag}_{k}": int(comp[f"{tag}_{k}"])
            for tag in ("fixed", "planned", "minimum")
            for k in ("cost", "tokens", "pairs", "calls")
        }
        if (
            stats["sessions"] != 228
            or stats["requests"] != 912
            or stats["lower"] != details["minimum_cost"]
        ):
            raise ArithmeticError("Incomplete panel or wrong baseline")
        output.append(dict(role=role, minimum_width=w, **stats, **details))
    return output, [dict(role=role, requests=912, **r) for role, r in risk.items()]


def main():
    from transformers import AutoTokenizer

    verify(
        "STABLE-PLAN",
        "STABLE-CODE",
        "STABLE-COST",
        "STABLE-ONLINE-PLAN",
        "STABLE-TAIL-CODE",
        "STABLE-ONLINE-COST-CODE",
    )
    tok = AutoTokenizer.from_pretrained(str(FOLDER), local_files_only=True)
    records, risk = total(cases(tok))
    save("online_cost", records)
    save("online_risk", risk)
    for x in records:
        if x["minimum_width"] == 10:
            print(x["role"], x["tokens"], x["calls"], x["cost"], x["minimum_cost"])


if __name__ == "__main__":
    main()

"""Classify affected requests using prompt lengths and reused positions only."""

from .stable_tail import Threshold


def group(n):
    if n < 1:
        raise ValueError("Empty call")
    return 3 if n >= 10 else 2 if n == 9 else 1 if n >= 6 else 0


def extend(base, k, ends):
    if not 0 <= k <= len(base) or not ends:
        raise ValueError("Invalid inherited prefix")
    z = base[:k]
    for e in ends:
        if not 1 <= e - len(z) <= 512:
            raise ValueError("Incorrect block size")
        z += bytes([group(e - len(z))]) * (e - len(z))
    return z


def schedule(sizes):
    previous = 0
    ordinary = protected = b""
    out = []
    for n, k in sizes:
        if not 0 <= k <= min(previous, n - 1):
            raise ValueError("Invalid ordinary schedule")
        reference = extend(b"", 0, (*range(512, n, 512), n))
        standard = (*range(k + 512, n, 512), n)
        ordinary = extend(ordinary, k, standard)
        policy = Threshold().plan(previous, n, k)
        protected = extend(protected, policy.keep, policy.ends)
        if protected != reference:
            raise ArithmeticError("Online plan changed a call class")
        out.append(
            dict(
                risk=int(reference != ordinary),
                old=int(ordinary[-1]),
                fresh=int(reference[-1]),
                inherited=int(reference[:k] != ordinary[:k]),
                keep=k,
                paid=policy.tokens,
                calls=len(policy.ends),
                modified=int(k != policy.keep or standard != policy.ends),
                short=policy.tail,
            )
        )
        previous = n
    return out


KEYS = ("key", "value", "logits", "changed", "words", "discrepancy")


def counts(rows):
    for role in ("progress", "brief", "original", "all"):
        for method in ("fresh", "existing", "uniform", "online"):
            for kind in ("affected", "other", "example", "new"):
                part = [
                    r
                    for r in rows
                    if r["method"] == method
                    and (role == "all" or r["role"] == role)
                    and (
                        r["risk"]
                        if kind == "affected"
                        else not r["risk"]
                        if kind == "other"
                        else r["example"]
                        if kind == "example"
                        else r["risk"] and not r["example"]
                    )
                ]
                if not part:
                    continue
                total = {
                    k: sum(r[k] for r in part) for k in (*KEYS, "elements", "vocab", "modified")
                }
                cases = {k + "_n": sum(r[k] > 0 for r in part) for k in KEYS}
                rates = {
                    k + "_rate": v / len(part) for k, v in zip(KEYS, cases.values(), strict=True)
                }
                yield dict(
                    role=role, method=method, subset=kind, n=len(part), **total, **cases, **rates
                )


def selected(chain):
    info = schedule(chain.sizes)
    return sum(t["risk"] for t in info)


def extra(rows, chain):
    info = schedule(chain.sizes)
    issued = {}
    known = chain.task == "test1" and chain.row == 45 and chain.role == "progress"
    if len(info) != 4 or not any(p["risk"] for p in info):
        raise ValueError("Unselected session")
    for r in rows:
        key = r["method"], r["level"]
        level = key[1]
        if key in issued or r["role"] != chain.role or not 0 <= level < 4:
            raise ValueError("Repeated request")
        q = info[level]
        n, k = chain.sizes[level]
        if (
            r["positions"] != n
            or key[0] == "existing"
            and r["tokens"] != n - k
            or key[0] == "online"
            and (r["tokens"] != q["paid"] or r["blocks"] != q["calls"])
        ):
            raise ValueError("Bill changed")
        issued[key] = dict(**r, **q, example=int(known and level == 2))
    if set(issued) != {
        (m, i) for m in ("fresh", "existing", "uniform", "online") for i in range(4)
    }:
        raise ValueError("Missing request")
    return list(issued.values())

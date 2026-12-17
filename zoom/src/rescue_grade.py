"""How often was the right source found, selected and quoted correctly?"""

import numpy as np

from .beacon import require
from .beacon_field import POWERS
from .rescue import VIEWS, flow
from .rescue_policy import TIMES


def breakdown(book, items):
    source = book.truth[:, 1::2]
    base = book.quality[np.arange(book.n), book.winner * 2 + 1]
    hard = book.flags[:, 3]
    present = source.any(1)
    i = np.arange(book.n)
    slices = (("present", present), ("late", book.flags[:, 2]), ("hard", hard))
    for k, item in items.items():
        seen = (item.act.mask[:, None] & POWERS) > 0
        paid = (seen & source).any(1)
        chosen = source[i, item.code // 2]
        v = book.quality[i, item.code]
        delta = v - base
        no = ~paid
        lost = paid & ~chosen
        kept = paid & chosen
        for group, mask in slices:
            require((~mask | present).all(), "Unknown source")
            yield dict(
                method=k,
                group=group,
                n=int(mask.sum()),
                opened=int((mask & seen.any(1)).sum()),
                bought=int((mask & paid).sum()),
                retained=int((mask & kept).sum()),
                correct=int((mask & chosen).sum()),
                reference=int((mask & source[i, book.winner]).sum()),
                missing=delta[mask & no].sum(),
                rejected=delta[mask & lost].sum(),
                accepted=delta[mask & kept].sum(),
                reference_sum=base[mask].sum(),
                f1_sum=v[mask].sum(),
            )


def forecast(book, observations):
    source = book.truth[:, 1::2]
    i = np.arange(book.n)
    for v in VIEWS:
        for phase in ("source", "paid"):
            reduced, rich = observations[v, phase]
            for t in TIMES:
                values = flow(reduced, rich, t)
                choose = values.argmax(1)
                top = source[i, choose]
                delta = (values - source) ** 2
                logloss = -np.log(np.where(source, values, 1 - values))
                for group, mask in (
                    ("all", book.flags[:, 0]),
                    ("late", book.flags[:, 2]),
                    ("hard", book.flags[:, 3]),
                ):
                    yield dict(
                        view=v,
                        phase=phase,
                        time=t,
                        group=group,
                        n=int(mask.sum()),
                        top=int(top[mask].sum()),
                        positives=int(source[mask].sum()),
                        squared=delta[mask].sum(),
                        nll=logloss[mask].sum(),
                    )


def group_counts(rows, panel, parts, keys, fields):
    material = {}
    for r in rows:
        if r["panel"] in parts:
            k = tuple(r[t] for t in keys)
            d = material.setdefault(k, {})
            require(r["panel"] not in d, "Repeated row")
            d[r["panel"]] = r
    for k, d in material.items():
        require(tuple(d) == parts, "Unmatched groups")
        out = dict(panel=panel, **dict(zip(keys, k, strict=True)))
        for key in fields:
            out[key] = sum(float(r[key]) for r in d.values())
            if key in (
                "n",
                "opened",
                "bought",
                "retained",
                "correct",
                "reference",
                "positives",
                "top",
            ):
                require(out[key].is_integer(), "Non-integer count")
                out[key] = int(out[key])
        yield out


def stages(rows, panel, parts, summary):
    fields = "n opened bought retained correct reference missing rejected accepted reference_sum f1_sum".split()
    for r in group_counts(rows, panel, parts, ("method", "group"), fields):
        delta = r["f1_sum"] - r["reference_sum"]
        require(
            0 <= r["retained"] <= r["bought"] <= r["opened"] <= r["n"]
            and r["retained"] <= r["correct"] <= r["n"]
            and abs(delta - r["missing"] - r["rejected"] - r["accepted"]) < 1e-8,
            "Unbalanced grades",
        )
        if r["group"] != "present":
            require(
                abs(summary[panel, r["method"]][r["group"] + "_delta"] - delta / r["n"]) < 1e-10,
                "Different loss",
            )
        yield r


def diagnostics(rows, panel, parts):
    fields = "n top positives squared nll".split()
    for r in group_counts(rows, panel, parts, ("view", "phase", "time", "group"), fields):
        require(
            0 <= r["top"] <= r["positives"] <= r["n"]
            and 0 <= r["squared"] <= 8 * r["n"]
            and r["nll"] >= 0,
            "Incorrect probability totals",
        )
        yield dict(
            **r,
            match=r["top"] / r["n"],
            mse=r["squared"] / (8 * r["n"]),
            loss=r["nll"] / (8 * r["n"]),
        )

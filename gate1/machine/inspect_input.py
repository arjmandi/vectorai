"""Show what the writer knows before it generates a record."""


from . import packet, writer
from .attributes import features
from .profiles import METRICS, NAMES, WEIGHTS


def inventory(h, cap, readout, family, policy):
    x = features(h, cap, readout)
    candidates = writer.library(family)
    center = policy["offsets"]
    if center.shape != (len(candidates), len(METRICS)):
        raise ValueError("Unexpected policy shape")
    z = (x - policy["mu"]) / policy["scale"]
    # The regression targets are *differences* from the per-input family mean.
    estimates = center + (z @ policy["slopes"]).reshape(center.shape)
    rows = []
    for name, weights in zip(NAMES, WEIGHTS, strict=True):
        scores = estimates @ weights
        pick = {rule: writer.choose(x, policy, name, rule) for rule in writer.RULES}
        selection = candidates[pick["joint"]]
        limit = selection.budget(cap)
        if family == "tree":
            size = min(limit - packet.HEADER.size, len(h))
            if size < 2:
                raise ValueError("Not enough bytes for two packets")
            design = {"tree": selection.flags}
        else:
            d = packet.Design(family, selection.flags)
            size = packet.available(len(h), limit)
            design = dict(
                memory=d.memory,
                heads=d.heads,
                range="global" if d.global_graph else "tile",
                multiscale=d.hierarchy,
            )
        difference = (estimates[pick["fixed"]] - estimates[pick["joint"]]) * weights
        rows.append(
            dict(
                use=name,
                **{rule: candidates[index].key for rule, index in pick.items()},
                **design,
                prefix_bytes=packet.BASE.size + size // 2,
                full_bytes=packet.HEADER.size + size,
                predicted_gain_points=100 * float(scores[pick["fixed"]] - scores[pick["joint"]]),
                contributions_points={
                    m: float(100 * part)
                    for m, part, w in zip(METRICS, difference, weights, strict=True)
                    if w
                },
            )
        )
    return rows

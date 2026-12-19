"""Recheck the primary comparisons under explicit scope and nesting restrictions."""

import sys

import numpy as np

from src.azalea_compare import compare, weights
from src.guten import check
from src.magnolia_display import policy_names
from src.magnolia_grade import groups
from src.velocity_store import check_seals

from .common import write
from .magnolia_report import archive_for, restored, verified_selection
from .rooted_data import tab


def protected_labels(study, names):
    cue = tab(study + "_test_grades")
    loss = tab(study + "_test_results")
    check(set(names) == {r["method"] for r in cue} == {r["method"] for r in loss})
    check(all(int(t["broken"]) == 0 or t["method"] == "unprotected" for t in cue))
    check(all(int(t["lost"]) == 0 or t["method"].endswith("__independent") for t in loss))
    check(len(cue) == len(names) * 180 and len(loss) == len(names) * 60)
    return [k for k in names if k != "unprotected"]


def audit():
    check_seals("MAGNOLIA-GRADED", "MAGNOLIA-RESULTS", "MAGNOLIA-AUDIT-PLAN", "MAGNOLIA-AUDIT-CODE")
    choice = verified_selection()
    key = choice["policy"]
    names = policy_names(key)
    books, data = restored("test", names)
    prior, past, _ = archive_for(books)
    idx = groups(names)
    a = [t.removeprefix("azalea.") for t in prior if t.startswith("azalea.")]
    keep_old = ["azalea." + t for t in protected_labels("azalea", a)]
    keep_new = protected_labels("magnolia", names)
    check(len(keep_new) == 136 and len(keep_old) == 86)
    earlier = [t for t in prior if t != "azalea.unprotected"]
    check(len(earlier) == 450)
    joint = prior + list(names)
    panel = np.concatenate([past, data], axis=1)
    check(len(joint) == len(set(joint)) == panel.shape[1])
    w = weights(len(books))
    own = panel[:, joint.index(key)]
    out = []

    def add(k, labels):
        check(key not in labels and len(set(labels)) == len(labels))
        out.extend(compare(w, k, key, own, labels, panel[:, [joint.index(t) for t in labels]]))

    for k, mask in (
        ("reduced_pooled", idx["direct"]),
        ("reduced_endpoint", idx["baseline"]),
        ("reduced_strong", idx["baseline"] | idx["additional"]),
    ):
        add(k, earlier + [t for t, v in zip(names, mask, strict=True) if v])
    for name in ("strict", "nested"):
        scope = keep_old + [t for t in keep_new if t != key]
        if name == "nested":
            scope = [t for t in scope if not t.endswith("__independent")]
        direct = [
            t
            for t in scope
            if t.startswith(("azalea.prior__", "azalea.direct_", "raw_", "direct_"))
        ]
        check((len(scope), len(direct)) == ((221, 100) if name == "strict" else (177, 80)))
        add(name + "_direct", direct)
        add(name + "_any", scope)
    return out


def main(mode):
    check(mode in ("export", "verify"))
    rows = audit()
    if mode == "export":
        write("magnolia_audit", rows)
    for t, r in zip(tab("magnolia_audit"), rows, strict=True):
        check(t.keys() == r.keys())
        for k, v in r.items():
            check(
                t[k] == str(v)
                or (
                    isinstance(v, (float, np.floating))
                    and np.isclose(float(t[k]), v, rtol=1e-10, atol=1e-10)
                )
            )
    print(mode, "verified", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])

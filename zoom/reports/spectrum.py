"""Whole-book score normalization, candidate recall and end-to-end service costs."""

from .layout import BOLD, INK, MONO, PALE, SANS, SKY, TEAL, L, R, U, row

TOPIC = "Z   /   Comparing a paragraph to the book      "


def quality(name, subset="all"):
    return row("spectrum_test_quality", name=name, subset=subset)


def normalize(b):
    y = b.section(
        "moments",
        TOPIC + "01",
        "Can one score use the whole book?",
        "If a passage scores 0.6, is that high for this question? A difficult book and an easy book can give very different answers. We compared each candidate with the distribution of scores across the entire novel.",
        1,
    )
    y = b.heading(y, "What survives in the equation")
    y = b.par(
        y,
        "Represent the question in directions specific to the book. Each component decays at its own rate. Multiplying the resulting vector z by any paragraph vector gives its score. We tested the initial view and two later times, 16 and 256.",
    )
    y = b.two(
        y + 10,
        (
            "Mean over all paragraphs",
            "Store the average paragraph vector. Its dot product with z is the exact average score, by linearity.",
        ),
        (
            "Variance over all paragraphs",
            "Store the covariance C. The variance in this question direction is the dot product of z with C times z.",
        ),
    )
    y = b.heading(y + 9, "Two implementations of the same search")
    items = [["What the reader evaluates", "Warm ms", "p95 ms", "Same lists"]]
    for k, label in [
        ("scan", "Score every paragraph for the scale"),
        ("scale", "Use the two stored moments"),
    ]:
        d = quality(k)
        items.append(
            [
                label,
                f"{1000 * float(d['seconds']):.3f}",
                f"{1000 * float(d['p95']):.3f}",
                f"{int(d['matched']):,}",
            ]
        )
    y = b.table(y, [U - 207, 72, 65, 70], items, emph=(2,), height=27, pt=9.4)
    y = b.note(
        y + 14,
        "Both searches scored the same 128 nominees for the final ranking. Across 1,953 requests the selected eight paragraphs and their order always agreed. Measured mean times give each of 19 works equal weight.",
    )
    y = b.callout(
        y + 9,
        "What the 10.38-fold saving covers",
        "The formula avoids a scan for normalization. It includes every paragraph in the reference distribution. It cannot tell us the addresses of the best passages. Those still need a separate search.",
    )
    y = b.heading(y + 22, "What might the search have missed?")
    y = b.par(
        y,
        "Only 95 of 509 four-source questions had every required source among the 128 nominees. The final eight contained all four on just five questions. The earlier learned ranking without this speed requirement still completed 691 questions of all kinds, compared with 646 here.",
    )
    b.stop(y)
    b.foot(
        "SPECTRUM.md   /   spectrum_test_checks.csv   /   spectrum_test_quality.csv   /   spectrum_test_ranking.csv"
    )


def audit(b):
    y = b.section(
        "queue_audit",
        TOPIC + "02",
        "Fewer scores took more time",
        "When all questions are known in advance, a small random audit can calibrate when to stop. We can check agreement with the complete ranking without knowing the right answer to any question.",
        1,
    )
    y = b.heading(y, "Measured inspections and elapsed time")
    x = L + 141
    w = (R - x - 58) / 2
    for j, (s, c) in enumerate([("Paragraphs scored", TEAL), ("Warm milliseconds", SKY)]):
        b.label(x + j * (w + 36), y + 3, s, 9.15, BOLD, c)
    y += 18
    for key, tag in (("scale", "All 128"), ("queue_half", "Adaptive"), ("first_32", "First 32")):
        d = quality(key)
        b.label(L, y + 10, tag, 9.8, SANS, INK)
        for j, (stat, limit, c) in enumerate((("depth", 128, TEAL), ("seconds", 0.0006, SKY))):
            v = float(d[stat])
            left = x + j * (w + 36)
            b.box(left, y, w - 18, 12, PALE)
            b.box(left, y, (w - 18) * v / limit, 12, c)
            b.label(
                left + w + 18,
                y + 10,
                f"{v:.2f}" if not j else f"{1000 * v:.3f}",
                8.9,
                MONO,
                c,
                "right",
            )
        y += 25
    y = b.note(
        y + 4,
        "A question could pay for several smaller batches of scores. The adaptive reader paid for the extra ordering, audits and stopping decisions. Each timed request began with raw text and returned eight passages.",
    )
    y = b.heading(y + 14, "Which results were different?")
    tab = [["Reader", "Same order", "Agreement", "Complete"]]
    for k, s in (
        ("scale", "Full comparison"),
        ("queue_half", "Audit, then adapt"),
        ("first_32", "Fixed short list"),
    ):
        d = quality(k)
        tab.append([s, f"{int(d['matched']):,}", f"{100 * float(d['exact']):.2f}%", d["answers"]])
    y = b.table(y, [U - 246, 81, 87, 78], tab, emph=(2,), height=24, pt=9.4)
    y = b.note(
        y + 14,
        "Counts pool 1,953 questions. Agreement is the average across works. Mixing fixed depths to match 98.45% agreement after observing the rankings required only 38.82 checks on average.",
    )
    y = b.heading(y + 14, "How strong was the guarantee?")
    y = b.par(
        y,
        "We sampled a work, then a question within it, 128 times with replacement. The 123 distinct questions in that draw received all 128 scores. Taking the 126th threshold in ascending order leaves at most a 5% chance of a mismatch rate above 5% for this fixed queue and rule.",
    )
    y = b.callout(
        y + 7,
        "The random draw still matters",
        "Across 2,048 new draws, 63 exceeded the 5% mismatch limit. One reached 9.59%. A match means agreement with the full reranker, including every mistake it makes.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "spectrum_test_audit.csv   /   spectrum_test_repeats.csv   /   spectrum_test_limits.csv   /   Theory 498"
    )


def service(b):
    y = b.section(
        "whole_bill",
        TOPIC + "03",
        "The cost of opening the book",
        "One CPU thread processed 140,616 fresh searches. We timed 36 readers on 1,953 questions in two opposite orders. How much did each search cost with setup?",
        1,
    )
    y = b.heading(y, "How much evidence did the reader find?")
    items = [["Method", "Complete", "Four", "Hit in 3", "Warm ms"]]
    names = [
        ("direct_32", "Earlier direct service"),
        ("pairs_256", "Earlier pair model"),
        ("sparse", "Sparse search"),
        ("sse", "One static score"),
        ("scale", "Three normalized scores"),
        ("queue_half", "Adapt after audit"),
    ]
    for k, tag in names:
        z = quality(k)
        items.append(
            [
                tag,
                z["answers"],
                quality(k, "four")["answers"],
                f"{float(z['hit']) * 100:.2f}%",
                f"{float(z['seconds']) * 1000:.3f}",
            ]
        )
    y = b.table(y, [U - 261, 68, 46, 74, 73], items, height=23, emph=(3, 5), pt=9.15)
    y = b.note(
        y + 13,
        "Complete means all sources in the first eight. Four counts the successes on the 509 four-source questions. Hit is the average chance of one correct paragraph in the first three, giving equal weight to books.",
    )
    y = b.heading(y + 12, "What paid for that performance?")
    items = [["Seconds including setup", "1,953", "10,000", "200,000"]]
    for k, tag in [names[0], names[2], names[4], names[5]]:
        cost = [
            float(row("spectrum_test_volume", name=k, scope=s)["seconds"])
            for s in ("measured", "collection", "edition")
        ]
        items.append([tag, *[f"{u:.2f}" for u in cost]])
    y = b.table(y, [U - 231, 73, 78, 80], items, height=23, emph=(2, 3), pt=9.25)
    y = b.note(
        y + 13,
        "The first column measures one pass. The other columns project 10,000 questions for the collection or 10,000 for each of 20 editions. Training and answer generation are outside this comparison.",
    )
    y = b.two(
        y + 12,
        (
            "14.91 seconds to write",
            "The sparse search needed about 350 MB for the text, index and shared components. It found twelve fewer complete sets on balance.",
        ),
        (
            "25.98 seconds to write",
            "The normalized search used about 665 MB. Writing alone took more than half of the earlier direct estimate for 10,000 requests.",
        ),
    )
    y = b.callout(
        y + 2,
        "A more demanding comparison",
        "Warm speed rose 3.70 times over the earlier service. Sparse search was twice as fast again. The uncertainty still allows a quality loss above one point.",
    )
    b.stop(y)
    b.foot(
        "spectrum_test_inventory.csv   /   spectrum_test_paired.csv   /   spectrum_test_volume.csv"
    )

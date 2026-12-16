"""What a small answer model learned and the measured cost of asking for more."""

from .layout import U, row

TOPIC = "AE   /   Small models in use      "


def pct(z):
    return f"{100 * float(z):.2f}"


def protect(b):
    y = b.section(
        "count_transfer",
        TOPIC + "01",
        "What if there were more witnesses?",
        "We taught a small model to answer a question about evidence it considered unlikely. Agreement with the large model rose. The accuracy of ordinary answers hardly changed.",
        2,
    )
    y = b.heading(y, "One source, three hypothetical readings")
    y = b.par(
        y,
        "Ask both models to assume there was one, two or at least three supporting quotations. Have each show the names it now considers plausible. Several quotations can refer to one person. Requesting the third view does not establish that three witnesses exist.",
    )
    y = b.heading(y + 9, "When do the models show the same names?")
    items = [["Training", "Worst KL", "Mean KL", "Names agree", "Addresses agree"]]
    for k, label in (
        ("hard", "Labels only"),
        ("posterior", "Imitate teacher"),
        ("guard", "Protect unlikely counts"),
    ):
        d = row("pupil_fidelity", kind=k, scope="expanded")
        items.append(
            [
                label,
                f"{float(d['worst']):.3f}",
                f"{float(d['weighted']):.3f}",
                pct(d["agree"]) + "%",
                pct(d["address"]) + "%",
            ]
        )
    y = b.table(y, [U - 330, 67, 65, 91, 107], items, height=25, pt=9.4, emph=(3,))
    y = b.note(
        y + 14,
        "Each of 1,959 questions gets three views at price 0.35. KL measures divergence from the teacher’s distribution in nats. The worst column averages each question’s largest discrepancy across count classes. The mean column weights them by the teacher’s forecast.",
    )
    y = b.two(
        y + 15,
        (
            "What changed",
            "The protected reader agreed on 2,438 sets, up from 2,249. The gain was 3.22 points [1.89, 4.65]. Only 412 agreements met a sufficient mathematical test.",
        ),
        (
            "What stayed difficult",
            "On ordinary requests, the protected reader retained every name as the display widened. Of 301 added names, only 123 matched the references.",
        ),
    )
    y = b.heading(y + 10, "Return to the model’s own count forecast")
    items = [["Reader", "All", "Lists", "New sources", "Work"]]
    for k, label in (
        ("hard_count12", "Labels only"),
        ("posterior_count12", "Imitate teacher"),
        ("guard_count12", "Protect unlikely counts"),
        ("teacher", "Large count model"),
    ):
        items.append(
            [
                label,
                *[
                    pct(row("pupil_scores", method=k, level="center", scope=g)["em_f1"])
                    for g in ("expanded", "multi", "unseen")
                ],
                pct(row("pupil_cost", method=k)["work"]) + "%",
            ]
        )
    y = b.table(y, [U - 298, 61, 61, 104, 72], items, emph=(3,), height=23, pt=9.3)
    y = b.note(
        y + 14,
        "Exact F1 on expanded public validation. Work counts transformer multiply-adds. The protected reader’s gap from the large model was -4.23 points [-6.37, -2.10]. Intervals adjust for ten planned contrasts across 10,000 paired passage resamples.",
    )
    b.stop(y)
    b.foot(
        "PUPIL.md   /   pupil_fidelity.csv   /   pupil_scores.csv   /   MultiSpanQA public validation."
    )


def live(b):
    y = b.section(
        "count_live",
        TOPIC + "02",
        "What did readers actually wait for?",
        "With half the arithmetic, a small model and a second opinion nearly matched the larger one. All three views came back in 20.50 seconds. A qualifying alternative took 25.20 seconds.",
        2,
    )
    y = b.heading(y, "1,959 new requests, each with a supplied passage")
    items = [["Reader", "Work", "Rechecks", "F1", "Decide", "Total"]]
    for k, label in (
        ("small", "Small endpoint model"),
        ("posterior12", "Small, teacher-weighted"),
        ("guard12", "Small, protected"),
        ("discount350", "Discounted gain at 35%"),
        ("discount500", "Discounted gain at 50%"),
        ("signed500", "Signed gain at 50%"),
        ("discount625", "Discounted gain at 62.5%"),
        ("discount750", "Discounted gain at 75%"),
        ("teacher8", "Large, eight layers"),
        ("teacher12", "Large, twelve layers"),
        ("fused", "Both on every request"),
    ):
        d = row("clerk_summary", mode=k)
        items.append(
            [
                label,
                pct(d["work"]) + "%",
                f"{int(float(d['upgrades'])):,}",
                pct(d["em_f1"]),
                f"{float(d['decision']):.2f}",
                f"{float(d['total']):.2f}",
            ]
        )
    y = b.table(y, [U - 306, 64, 69, 53, 62, 58], items, height=21, pt=9.35, emph=(6, 7, 10))
    y = b.note(
        y + 14,
        "Medians of three runs in separate processes, in seconds. Decisions are part of the total. The timer includes model loading, tokenization and returning names and offsets for three displays. It excludes imports, finding the passage and queueing. Accuracy is exact central F1. Work counts transformer operations relative to twelve large layers.",
    )
    y = b.heading(y + 14, "How close was the half-budget reader?")
    y = b.par(
        y,
        "Signed gain lost 0.9986 points, just 0.0014 inside the one-point allowance. The simultaneous interval ranged from a 2.84-point loss to a 0.76-point gain. At 62.5% work the gap was only 0.07 points, but the lower limit still allowed a 1.65-point loss.",
    )
    y = b.callout(
        y + 9,
        "A hidden cost of deciding which names to show",
        "Two students had identical network shapes. One spent 8.61 seconds on decisions, the other only 1.23. Reusing the work across repeated names could help the large reader too. That would make the twofold goal harder.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "CLERK.md   /   clerk_summary.csv   /   clerk_effects.csv   /   All 18 procedures tested."
    )

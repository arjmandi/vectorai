"""The learned gradient, four scales of integration and a reversible address book."""

from statistics import median

from .layout import (
    BOLD,
    INK,
    MID,
    MIST,
    MONO,
    PALE,
    RUST,
    RUSTL,
    SANS,
    TEAL,
    L,
    R,
    U,
    row,
    rows,
    size,
)


def channels(b):
    y = b.section(
        "channels",
        "E   /   Finding a fact      04",
        "One equation, 34 kinds of fact",
        "Suppose the reader will ask about a film, a family or a lifespan. Before seeing the question, a neural network reads each article once in both directions.",
    )
    y = b.heading(y, "What is the field?")
    y = b.par(
        y,
        "At each word fragment the network supplies a target v and a positive rate r for each hidden coordinate. For one unit of reading time, z moves down the gradient of the quadratic energy r(z - v)² / 2. Carry the ending state into the next position. A reverse pass starts at the other end.",
    )
    y += 5
    b.box(L, y, U, 112, PALE)
    x = L + 14
    b.label(x, y + 21, "ONE COORDINATE   /   ONE TOKEN", 8.6, MONO, MID)
    b.label(x, y + 44, "dz / dt = r (v - z)", 12.0, MONO, TEAL)
    b.label(x, y + 65, "next = a z + (1 - a) v", 10.9, MONO, INK)
    b.label(x, y + 88, "a = exp(-r)", 10.9, MONO, INK)
    x = L + 216
    b.line(x - 12, y + 15, x - 12, y + 96)
    b.par(
        y + 25,
        "When the rate is low, most of the old state survives. When it is high, the new value takes over. The learned gate already gives a directly. This particular equation needs no numerical loop.",
        x=x,
        width=U - 231,
        pt=9.55,
        leading=14,
    )
    y = b.heading(y + 138, "From a flow to a phrase")
    y = b.par(
        y,
        "After four layers, the model emits start and end scores per location for 34 relationships. For each requested property, select a start at or before the end that gives the largest sum inside one sentence. A running maximum suffices. Store both original character offsets.",
    )
    y = b.two(
        y + 10,
        (
            "One channel",
            "A film can name an actor, a producer and a director. Choosing the director channel changes the answer while using the same underlying passage encoding.",
        ),
        (
            "Several channels",
            "To compare two lifespans, retrieve both birth and death dates for both people. A date without a role, or just one date per article, can reverse the answer.",
        ),
    )
    y = b.callout(
        y + 10,
        "What must the reader still do?",
        "Interpret a new question, locate the right articles and identify the roles. An answer to a comparison may require computing with the values. The stored phrases alone cannot recover the rest of the text or the writer's uncertainty.",
    )
    b.stop(y)
    b.foot("FLOWS.md   /   src/flow_model.py   /   src/fact_answer.py   /   Theory 322-324")


def implicit(b):
    y = b.section(
        "implicit",
        "E   /   Finding a fact      05",
        "Can accuracy fall with finer steps?",
        "We replaced each exact step of the same network with a numerical approximation. A finer grid recovered the model's scores. It did not consistently improve the facts.",
    )
    y = b.heading(y, "A controlled change in resolution")
    y = b.par(
        y,
        "On 8,335 held-back questions from the 2Wiki training split, hold tokenization, model parameters and question handling fixed. Use April articles. Give the reader no stored answer for the article and role. Change only the number m of implicit steps within a token.",
    )
    y += 4
    b.box(L, y, U, 46, MIST)
    b.label(L + 14, y + 27, "Retention after m steps", 10.2, BOLD, TEAL)
    b.label(R - 15, y + 27, "a(m) = (1 + r / m) ^ (-m)", 11, MONO, INK, "right")
    t = [["Steps", "Score error", "Quotes changed", "Answers changed", "Correct"]]
    for k, label in [
        ("n1", "1"),
        ("n4", "4"),
        ("n16", "16"),
        ("n64", "64"),
        ("n256", "256"),
        ("n4096", "4,096"),
        ("direct", "Direct"),
    ]:
        table = "fact_apr_control_curve_flow64_4"
        v = row(table, method=k, group="all")
        b0 = row(table + "_states", method=k)
        t.append(
            [label, f"{float(b0['rmse']):.5f}"]
            + [
                f"{round(float(v[c]) * int(v['n'])):,}"
                for c in ("quote_changed", "answer_changed", "em")
            ]
        )
    y = b.table(y + 56, [U - 417, 89, 116, 124, 88], t, emph=(3, 7), height=23, pt=9.6)
    y = b.note(
        y + 14,
        "Root mean square error in the endpoint scores. Each change count compares with the direct update. A different quotation may support the same answer. The analytic formula computes any m without executing m updates.",
    )
    y = b.two(
        y + 14,
        (
            "Numerical fidelity",
            "In the limit the approximation retains exp(-r). By 4,096 steps the answer, quotation, support set and relation set matched the direct calculation on this panel.",
        ),
        (
            "Semantic accuracy",
            "At 16 steps the reader gave two more correct answers than the exact update. Approximation can occasionally undo a model error. This gives no reliable way to improve it.",
        ),
    )
    y = b.par(
        y + 13,
        "The direct control got 95.96% of the answer strings right. Requiring the matching source sentences and relationships as well reduced this to 83.77%. These are diagnostic results. Many facts in the training panels recur across questions.",
        pt=10.05,
        leading=14.6,
    )
    b.stop(y)
    b.foot(
        "fact_apr_control_curve_flow64_4.csv   /   *_states.csv   /   Numerical resolution experiment"
    )


def storage(b):
    y = b.section(
        "storage",
        "E   /   Finding a fact      06",
        "A small index for 1,561,960 locations",
        "Keep the exact article, the role vocabulary and the writer's choices. Now the reader can return every winning phrase without the original network.",
    )
    y = b.heading(y, "The cost of saving 34 answers per article")
    y = b.par(
        y,
        "We took all ten candidate articles per request, including distractors. Of the 100,000 inputs, 45,940 had distinct titles and contents in combination. The searchable text alone required 12,280,315 bytes. The table shows the additional space needed for the winning addresses.",
    )
    t = [["Index in a separate file", "Extra bytes", "Over text", "10k reads"]]
    for method, label in [
        ("raw", "64-bit locations"),
        ("axis", "Fixed width per article"),
        ("mixed", "One code for all roles"),
        ("unique", "Reuse identical addresses"),
        ("gamma", "Exploit word boundaries"),
        ("word", "Fit short codes for common events"),
    ]:
        r = row("fact_apr_dev_side", subset="all", method=method)
        times = [
            float(q["time_s"]) for q in rows("fact_apr_dev_side_read") if q["method"] == method
        ]
        t.append(
            [label, f"{int(r['total']):,}", f"{float(r['ratio']):.2%}", f"{median(times):.2f} s"]
        )
    y = b.table(y + 3, [U - 266, 97, 82, 87], t, emph=(4, 6), height=24, pt=9.18)
    y = b.note(
        y + 15,
        "All indexes reconstruct the same phrases. Bytes include addressing, coding tables and integrity data. Median of three passes of random article and property lookups in Python under load. Model fitting, writing and question interpretation are outside these times.",
    )
    y = b.two(
        y + 14,
        (
            "Where space went",
            "A few locations recur across different roles. Reuse earlier locations. Give common word boundaries short codes, and retain an escape for unusual cases. The fitted codebook took 749 bytes.",
        ),
        (
            "Does it transfer?",
            "On the 45,288 articles absent from code fitting, the index added 8.97%. The fastest table occupied more space. A direct writer predicting the same answers could use either encoding.",
        ),
    )
    y = b.callout(
        y + 8,
        "What this number cannot mean",
        "The index contains the winners for one question family. It omits the competing scores. It adds 8.99% to a searchable copy of the source. It cannot replace that source or decide a new type of question.",
    )
    b.stop(y)
    b.foot(
        "evidence/ARCHIVE.md   /   fact_apr_dev_side.csv   /   fact_apr_dev_side_read.csv   /   Theory 325-327"
    )


def missing(b):
    y = b.section(
        "missing",
        "E   /   Finding a fact      07",
        "A perfect address can point to an error",
        "Each example asks who directed a film. The small writer located a name in every case below. Reading the surrounding words changes what that name means.",
        0,
    )
    for _, (heading, prefix, phrase, suffix, extra, ok) in enumerate(
        [
            (
                "1    Repetition",
                "Dune Station was produced by Nira Vale and directed by ",
                "Nira Vale",
                ".",
                "The writer found the second occurrence. The first is a production credit.",
                True,
            ),
            (
                "2    Negation",
                "Arrow Lake was not directed by ",
                "Nira Vale",
                ".",
                "The exact quote is present. The sentence denies the proposed answer.",
                False,
            ),
            (
                "3    Correction",
                "Moon Cable is a documentary film directed by ",
                "Nira Vale",
                ".",
                "The next sentence corrects the credit and names Tomi Ren as the director.",
                False,
            ),
        ]
    ):
        fill, ink = (MIST, TEAL) if ok else (RUSTL, RUST)
        b.box(L, y - 8, U, 88, PALE)
        x = L + 14
        b.label(x, y + 11, heading, 10.4, BOLD, ink)
        x += b.label(x, y + 36, prefix, 10.4, SANS, INK)
        w = size(phrase, BOLD, 10.4)
        b.box(x - 1, y + 23, w + 2, 18, fill)
        x += b.label(x, y + 36, phrase, 10.4, BOLD, ink)
        b.label(x, y + 36, suffix, 10.4, SANS, INK)
        b.note(y + 60, extra, L + 14, U - 28)
        y += 101
    y = b.heading(y + 7, "The writer had to choose")
    y = b.par(
        y,
        "Across the 45,940 real articles the first version returned a quotation for every requested property, including properties a source had no reason to discuss. In a separate set of 16 invented cases, the network gave the expected set of answers in eight. A narrow wording check got 13 right, with or without the model.",
    )
    y = b.callout(
        y + 8,
        "Give silence a score",
        "The next model starts with one path that selects no words. Other paths can open a quotation, close it and start another one. The learner now has to weigh actual assertions against the possibility that the sentence contains no answer.",
    )
    y = b.note(
        y + 16,
        "The illustrative cases and the wording check were written for each other. Their counts show behavior on controlled examples. The next experiment uses published references and negative cases.",
    )
    b.stop(y)
    b.foot(
        "output/credits.vfi   /   src/fact_card.py   /   fact_fixture.csv   /   ABSENCE-FIELD.md"
    )

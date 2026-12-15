"""Summary targets, passage recall and an exact alternative to gridding."""

from .charts import bookchart
from .layout import (
    BOLD,
    DARK,
    MONO,
    RUST,
    TEAL,
    L,
    U,
    row,
    rows,
)


def score(a):
    return f"{100 * float(a):.2f}"


def summaries(b):
    y = b.section(
        "summaries",
        "01   /   What must survive",
        "Should every word survive?",
        "An editor may need to change the wording when explaining a claim. We can measure the price of insisting that a longer account contain the earlier words.",
        0,
    )
    pair = row("accounts_test_oracle", scale="both")
    x = L + 164
    b.stat(
        L,
        y + 7,
        "0 of 312",
        "Human headlines preserved in full in the longer human version",
        w=146,
        color=RUST,
    )
    b.stat(x, y + 7, "45.01%", "Mean share of headline words that survive in order", w=143)
    y = b.stat(
        L + 327,
        y + 7,
        "11.70",
        "Mean extra words needed to contain both human versions in order",
        w=U - 327,
    )
    y = b.par(
        y + 25,
        "Multi-LexSum supplies expert accounts of the same legal cases at several lengths. We used the long account as the source, then held out the tiny and short versions. These checks normalize words and allow other words in between. A paraphrase can fail.",
    )
    y = b.heading(y + 19, "Give an ideal editor both reference answers")
    y = b.par(
        y,
        "Find the best excerpts at 48 and 144 words. First allow any new selection at the larger size. Then require retention of all earlier source positions. Both choices see the references. The difference is the cost of the promise within each family of excerpts.",
    )
    rec = [("Excerpt family", "Free choice", "Retain earlier", "Loss")]
    for label, src in [
        ("Any set of whole sentences", "any"),
        ("One continuous run of words", "span"),
        ("One run of complete sentences", "sentence"),
    ]:
        if src == "any":
            independent, joint = (float(pair[t]) for t in ("independent", "lower"))
            assert pair["lower"] == pair["upper"]
        else:
            independent, joint = (
                float(row("coherent_expert", method=f"{src}_{m}")["score"])
                for m in ("independent", "joint")
            )
        rec.append((label, score(independent), score(joint), score(independent - joint)))
    y = b.table(y + 3, [U - 236, 83, 91, 62], rec, emph=(3,), height=29)
    y = b.note(
        y + 17,
        "Mean ROUGE-L F1 on a 0 to 100 scale, equal weight for each level on the same 312 cases. The score rewards words in matching order. It does not assess factual accuracy. Differences use unrounded scores.",
    )
    y = b.two(
        y + 21,
        (
            "The temptation to cut",
            "The best nested word intervals started inside a sentence on 95.83% of cases at the first level. Maximizing overlap can reward an awkward fragment.",
        ),
        (
            "Which promise to keep",
            "Keep evidence addresses stable. Allow the summary to be edited and keep its history. When exact wording matters, offer the quotation as its own view.",
        ),
    )
    y = b.callout(
        y + 9,
        "How much confidence to place in the loss",
        "For continuous runs of whole sentences the estimated loss was 2.75 points. The paired 95% interval was 2.42 to 3.09. An actual reader must choose without seeing the references.",
    )
    b.stop(y)
    b.foot(
        "Multi-LexSum  /  evidence/SUMMARIES.md §1, THEORY.md §§79-80 and results/coherent_expert.csv."
    )


def edits(b):
    y = b.section(
        "edits",
        "01   /   Models and source words",
        "When to fold a headline",
        "Start with a generated headline. At the next level, let a reader put it away and give those words to the evidence. Does that beat asking a second model to rewrite the account?",
        0,
    )
    y = b.heading(y, "Use the same headline throughout the comparison")
    y = b.par(
        y,
        "PEGASUS writes the headline. BART writes the longer account in the first system. The other systems select quotations from the long source. A reader can reopen a folded headline at any time. All versions respect 48 and 144 words after clipping.",
    )
    rec = [("Second view", "Longer", "Both levels", "Paired cases")]
    for label, method in [
        ("BART, clipped to fit", "released"),
        ("Keep headline visible, add quotes", "pinned"),
        ("Fold half the headlines", "conditional_50"),
        ("Fold headline, expand same quotes", "history"),
        ("Fold headline, choose quotes again", "fresh"),
        ("Independent graph excerpt", "free_graph"),
    ]:
        rec.append(
            (
                label,
                *(
                    score(row("headline_test", method=method, level=scale)["rougeL"])
                    for scale in ("short", "all", "paired")
                ),
            )
        )
    y = b.table(y + 4, [U - 238, 69, 82, 87], rec, emph=(4,))
    y = b.note(
        y + 16,
        "ROUGE-L F1 points. Longer uses 616 cases. Both levels averages the 312 headlines and 616 longer accounts with equal weight per level. Paired cases uses the same 312 for both.",
    )
    y = b.heading(y + 19, "Whose result improved?")
    y = b.par(
        y,
        "Across the 616 longer accounts, moving the title to history gained 1.54 points over clipped BART, with a paired 95% interval of +0.53 to +2.58. On the 312 paired cases the two-level difference was -0.18 points (-0.88 to +0.54). The apparent lead depends on the population.",
    )
    y = b.par(
        y + 6,
        "Retained quotations grew from 113 to 126 words on average, with zero retractions and no omissions from a list of 20 cues within covered sentences. A missing sentence or an incorrect headline can still change the meaning.",
    )
    y = b.callout(
        y + 9,
        "A limit on rearranging words",
        "Even with access to the true reference, choosing where to put the visible headline reached 42.90. In 102 of 616 cases the words could not beat BART even if rearranged freely. Those cases call for different content.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "Multi-LexSum  /  evidence/SUMMARIES.md §§2-6, results/headline_test.csv and results/position_test.csv."
    )


def novels(b):
    y = b.section(
        "novels",
        "01   /   Full novels",
        "One clue can look convincing",
        "Across 19 books, a reader looking at eight paragraphs found at least one marked clue 94.16% of the time. The same reader found all the clues only 38.67% of the time.",
        0,
    )
    data = {
        int(r["k"]): {key: float(r[key]) for key in ("any", "complete", "fraction")}
        for r in rows("volume_connection_test")
        if (r["version"], r["subset"], r["method"]) == ("main", "primary", "mixed_topic")
    }
    assert len(data) == 6
    y = bookchart(b, y, dict(sorted(data.items())))
    y = b.note(
        y + 5,
        "Number of paragraphs shown, log scale. Each point opens more of one fixed order. The three measures count at least one required paragraph, the mean share present and the entire set. Each book gets equal weight.",
    )
    y = b.par(
        y + 13,
        "NovelHopQA supplies generated questions and evidence labels. We searched the full novels for 1,861 questions whose evidence aligned to the edition. The reader combines word matches, neural representations and links among candidates. At eight passages it beat BM25 by 13.41 points on complete recovery, while showing 1,183 words versus 754.",
    )
    y = b.heading(y + 18, "The bottleneck appears before the last model runs")
    p = row("volume_ceiling_test", hops=4, weight="primary_book")
    for j, k in enumerate([32, 64, 512]):
        b.stat(
            L + j * 171,
            y + 8,
            score(p[f"complete{k}"]) + "%",
            f"Ceiling with {k} candidates",
            w=158,
            color=RUST if j == 0 else TEAL,
        )
    y = b.par(
        y + 58,
        "For the 480 questions needing four passages, every required item must first enter the candidate list. Even a perfect final reader restricted to 32 can recover all four in only 6.95% of cases. The actual eight-passage reader reached 2.36%.",
    )
    y = b.callout(
        y + 8,
        "What a larger view buys",
        "Going from eight to 32 visible paragraphs nearly quadruples the word count to 4,584. Complete recovery across all questions rises by 10.85 points. Adding detail helps, but even this longer view misses essential evidence about half the time.",
    )
    b.stop(y)
    b.foot(
        "NovelHopQA  /  evidence/BOOKS.md §§3-4, results/volume_connection_test.csv and volume_ceiling_test.csv."
    )


def price(b):
    y = b.section(
        "price",
        "01   /   Exact reading preferences",
        "An entire slider without a grid",
        "A reader can favor short passages or accept longer ones for stronger evidence. We can find every passage that could enter the first eight at any setting of that preference.",
        0,
    )
    y = b.heading(y, "Give each passage a line")
    y = b.par(
        y,
        "Subtract p times log length from log relevance, using fixed-point coefficients. As p runs from zero to one, these lines cross. Changing preference can reorder passages. Increasing depth at a fixed preference preserves the earlier ones.",
    )
    b.box(L, y + 1, U, 52, DARK)
    b.label(
        L + 14, y + 23, "A(p) = 1 - 3p       B(p) = 0       C(p) = 2 - 6p", 11.6, MONO, "#FFFFFF"
    )
    b.label(
        L + 14,
        y + 41,
        "Break ties in the order A, B, C. Only at exactly one third does A win.",
        9.5,
        BOLD,
        "#B2D6CD",
    )
    y = b.par(
        y + 77,
        "No uniform grid with a power of two intervals hits one third. Even a winner that lasts for an open interval can fall between grid points. The actual books show the cost of sampling.",
    )
    rec = [("Preferences checked", "Miss at 8", "Miss at 32", "Unproved at 8")]
    for g in (1, 16, 64, 256, 0):
        a, b32 = (row("price_test", mode="guide", k=k, grid=g) for k in (8, 32))
        rec.append(
            (
                f"{g + 1} uniform" if g else "Every setting",
                *(f"{int(v):,}" for v in (a["changed"], b32["changed"], a["insufficient"])),
            )
        )
    y = b.table(y + 3, [U - 286, 85, 87, 114], rec, emph=(5,), height=25)
    y = b.note(
        y + 16,
        "Counts out of 1,953 questions. A miss means the sampled method never chose a passage that wins somewhere. An unproved result can be correct even though an unobserved challenger is still possible.",
    )
    y = b.heading(y + 18, "A minimum number of observations")
    y = b.par(
        y,
        "Give unknown scores their highest allowed values. Find all winners for all prices, pay to measure the unknown winners and repeat. Each such value could be needed even against the strongest competition. Once all optimistic winners are known, lowering any other score cannot displace them.",
    )
    y = b.par(
        y + 5,
        "The proof requires independently variable intervals and exact scores as well as addresses. It used 7.47% of the available extra token comparisons for a bounded model. A different ranking or a request for addresses alone can have a different minimum.",
    )
    b.stop(y)
    b.foot(
        "Bounded scoring rule  /  evidence/PRICE.md §§1-4, THEORY.md §§87-88 and results/price_test.csv."
    )

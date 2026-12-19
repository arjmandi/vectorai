"""An opening charge for excerpts, an independent counterexample and price solver scale."""

from .layout import BOLD, GRAY, MID, MIST, MONO, RUST, SLATE, TEAL, L, R, U, row

TOPIC = "AS   /   Several quotations     "


def jump_price(b):
    y = b.section(
        "jump_charge",
        TOPIC + "01",
        "What is a jump worth?",
        "A name may be on one page and the reason for an action on another. Reading both could be cheaper than reading everything in between. A change of address also takes attention.",
        0,
    )
    y = b.heading(
        y,
        "Charge for the words and for each opening",
        "Suppose an excerpt costs four extra word equivalents. Two passages of 20 words each would cost 48. If just two words separate them, including those two words brings the cost down to 46. A small gap is worth filling.",
    )
    y += 12
    a = L + 124
    scale = (U - 202) / 48
    for j, (tag, pieces, cost) in enumerate(
        [("Two addresses", [(0, 20), (22, 42)], 48), ("Fill the gap", [(0, 42)], 46)]
    ):
        h = y + j * 41
        b.label(L, h + 13, tag, 9.7, BOLD, MID)
        b.box(a, h, 42 * scale, 16, GRAY)
        for start, end in pieces:
            b.box(a + start * scale, h, (end - start) * scale, 16, TEAL)
        b.label(R, h + 13, f"Cost {cost}", 9.9, BOLD, TEAL, "right")
    y = b.note(
        y + 81,
        "One word costs one. A maximal run of adjacent words has one opening charge, including the first run. This accounting assumption can be varied.",
    )
    y = b.heading(
        y + 16,
        "A way to solve for every price",
        "Give each original word a requirement on an extended line. We must buy its own position and the next four positions. Buying all the words in a phrase now requires its original interval extended by four on the right.",
    )
    y = b.par(
        y + 10,
        "The requirements of adjacent words overlap. Combining these extensions charges one opening per run and fills any gap no longer than four. On the way back, read only words whose entire requirement was purchased.",
    )
    y = b.two(
        y + 15,
        (
            "Why the answer is exact",
            "Extending a display never uses more than its original charge. Reading back never costs more than the extended length. Every completed phrase retains its value.",
        ),
        (
            "What a charge can mean",
            "A product might pay for a source label or a visible break. Four units here do not represent measured human delay. We also try zero and sixteen.",
        ),
    )
    y = b.callout(
        y + 6,
        "From cost to an equation",
        "On the extended line the cost is additive again. This lets one gradient flow describe how the best display changes as the reader becomes willing to spend more.",
    )
    b.stop(y)
    b.foot(
        "BIND.md   /   THEORY.md section 798   /   Adjacent positions on the source line count as one address run"
    )


def price_field(b):
    y = b.section(
        "jump_field",
        TOPIC + "02",
        "One number per location",
        "For a fixed question, each possible quotation has a predicted weight. A display earns that weight only for a complete quotation. The field stores the price at which each location becomes worth buying.",
        1,
    )
    y = b.heading(
        y,
        "The energy of a display",
        "Between consecutive endpoints every word belongs to the same possible phrases. Treat the block as a cell with length c. Assign it a variable z. For each phrase take the smallest z among the cells it needs, then multiply by the weight of the phrase. Add these values to get a concave function P.",
    )
    y += 6
    b.box(L, y, U, 70, MIST)
    b.label(L + 15, y + 22, "E(z) = ½ sum of c × z² over cells  -  P(z)", 11, MONO, TEAL)
    b.label(L + 15, y + 46, "z(t) = (1 - exp(-t)) × u      starting at zero", 11, MONO, TEAL)
    y = b.par(
        y + 95,
        "The quadratic term gives E a unique minimizer u. Follow negative gradient flow in the cost metric, allowing a set of slopes where two cells tie. A supporting slope of P at u also works on every positive multiple of u and at zero. Substitution gives the stated solution.",
    )
    y = b.par(
        y + 9,
        "A cell belongs to the largest price-optimal display whenever u there reaches the asking price. A source word enters only when its whole extension is included. Every location keeps its relative order as the solution evolves.",
    )
    y = b.heading(
        y + 14,
        "Why a hard budget is different",
        "A pair of words is worth 50 only together. One separate word is worth 24. With two units buy the pair. With one buy the singleton. The two independent optima cannot be nested. A price can also put the whole pair into a single step.",
    )
    y = b.callout(
        y + 10,
        "When the allowance cuts a price level",
        "Buy the affordable higher groups. In the first group that will not fit, choose the best completion within the remaining charge and keep earlier purchases. Use a separate exact hard-limit solver to test how much predicted value this leaves out.",
    )
    y = b.note(
        y + 14,
        "This specializes established work on parametric submodular optimization. The equation gives all prices for one forecast. It cannot infer an omitted fact or replace the words that substantiate it.",
    )
    b.stop(y)
    b.foot(
        "THEORY.md sections 39 to 41 and 798 to 802   /   The cost matrix has diagonal entries c"
    )


def address_cost(b):
    y = b.section(
        "jump_cost",
        TOPIC + "03",
        "One excerpt or several?",
        "With four units charged per opening, several excerpts recovered 74 more complete phrases than one continuous window. A direct strategy that first chose the largest display recovered 17 more still.",
        0,
    )
    y = b.heading(y, "The 60 books again, using exactly the same predictions")
    items = [["Selection rule", "48", "112", "224", "All hits", "Lost words"]]
    for k, name in [
        ("one", "One window"),
        ("price", "Price with completion"),
        ("address", "Ties in address order"),
        ("forward", "Smallest first"),
        ("backward", "Largest first"),
        ("independent", "Independent limits"),
        ("mass", "Sort by weight"),
        ("density", "Weight per word and fee"),
    ]:
        d = [row("bind_summary", fee=4, method=k, width=w) for w in (48, 112, 224, 0)]
        items.append([name, *[f"{int(a['success']):,}" for a in d], f"{int(d[-1]['lost']):,}"])
    y = b.table(y, [U - 305, 55, 55, 59, 61, 75], items, height=21.5, emph=(2, 5))
    y = b.note(
        y + 15,
        "Limits include addresses. Count a hit only inside one returned portion of an original passage. The strongest direct strategy restricts each smaller solution to the words already bought at the next larger budget.",
    )
    y = b.par(
        y + 12,
        "The price rule gained 249 matches and lost 175 against one window. The average improvement was 1.37 points [0.24, 2.48]. Each width alone had an interval crossing zero. Against choosing the largest first the difference was -0.31 points [-0.67, +0.02].",
    )
    y = b.two(
        y + 15,
        (
            "How much space we spent",
            "Across 5,400 displays the price reader used 624,962 words in 11,719 runs. At the smallest width 454 requests used multiple excerpts. At the largest 1,660 did.",
        ),
        (
            "Change the address cost",
            "With zero charge the lead over one window was 1.50 points [0.37, 2.65]. At sixteen it was 0.81 [-0.02, 1.63]. Giving only the single window free opening reduced the lead at four to 0.44 points.",
        ),
    )
    y = b.callout(
        y + 6,
        "What the comparison supports",
        "Multiple locations help when a reader must find a complete phrase. The results leave open which rule should pick them. This is a follow-up on books whose earlier results we knew.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "bind_summary.csv   /   bind_comparisons.csv   /   10,000 paired resamples of the same 60 evaluation books"
    )


def answer_loss(b):
    y = b.section(
        "jump_loss",
        TOPIC + "04",
        "A high score, a missing phrase",
        "The model placed more than twice as much credit on five short excerpts as on one continuous view. Only the continuous view contained the complete evidence.",
        0,
    )
    y = b.heading(
        y,
        "Book 99, question index 4, allowance 224",
        "The book contains 115,815 words. Each line is a separate address range. Exclude the end address when counting words. The five lines on the left cost exactly 204 words plus five openings of four.",
    )
    y += 6
    data = [
        ["First word", "End", "Words", "What the reader paid for"],
        ["35,650", "35,704", "54", "First excerpt"],
        ["35,914", "35,953", "39", "Second excerpt"],
        ["39,423", "39,455", "32", "Third excerpt"],
        ["41,083", "41,130", "47", "Only the end of the relevant range"],
        ["99,973", "100,005", "32", "Fifth excerpt"],
    ]
    y = b.table(y, [94, 82, 70, U - 246], data, emph=(4,), left=(3,), height=23)
    y = b.heading(y + 27, "The continuous alternative")
    a = L + 100
    dx = (U - 104) / 220
    for j, (tag, begin, c) in enumerate(
        [("One window", 40910, TEAL), ("Excerpt four", 41083, RUST)]
    ):
        h = y + 27 * j
        b.label(L, h + 11, tag, 9.5, BOLD, c)
        b.box(a, h, 220 * dx, 13, GRAY)
        b.box(a + (begin - 40910) * dx, h, (41130 - begin) * dx, 13, c)
    for t, pos in [(40910, "left"), (41083, "center"), (41130, "right")]:
        b.label(a + (t - 40910) * dx, y + 63, f"{t:,}", 8.6, MONO, SLATE, pos)
    y = b.par(
        y + 90,
        "The single window uses all 220 words and one opening. It begins 173 words earlier. Its predicted credit was 0.3389. The five-excerpt answer earned 0.7663 from the same model but failed the actual test.",
    )
    y = b.par(
        y + 8,
        "Across all books we found 141 screens where the price rule scored higher and lost the true match. On 234 it both scored higher and recovered the missing evidence. Making the numerical calculation exact does not remove forecast error.",
    )
    y = b.callout(
        y + 6,
        "An independent check",
        "The public arrays store source positions, integer scores and binary marks. This comparison can be reconstructed without the text. Rechecking the mark against the quoted words requires the source release.",
    )
    b.stop(y)
    b.foot(
        "bind-views.npz   /   bind-grades.npz   /   Prices and evidence on zero-based source addresses"
    )


def large_field(b):
    y = b.section(
        "jump_scale",
        TOPIC + "05",
        "Two trillion coordinates",
        "We solved for every change in the best display as the price varied, using one million possible phrases. The source addresses are synthetic. We did not generate or read two trillion words.",
        2,
    )
    y = b.heading(y, "Large coordinates and many overlaps")
    data = [["Pattern", "Intervals", "Final address", "Prices", "Solve", "Audit"]]
    for n, scale in [(6144, 1), (98304, 1), (1000000, 1), (1000000, 1000000)]:
        for mode, tag in [("short", "Short"), ("cross", "Crossing")]:
            d = row("bind_sizes", mode=mode, n=n, unit=scale)
            data.append(
                [
                    tag,
                    f"{n:,}",
                    f"{int(d['end']):,}",
                    f"{int(d['groups']):,}",
                    f"{float(d['record']) * 1000:.2f}",
                    f"{float(d['audit']) * 1000:.2f}",
                ]
            )
    y = b.table(y, [U - 430, 89, 145, 59, 68, 69], data, emph=(7, 8), height=22, pt=9.35)
    y = b.note(
        y + 15,
        "Times in milliseconds. One run at each of the two largest input sizes. Multiplying endpoints and the charge by a million divided each entry price by a million, with no change in ordering.",
    )
    y = b.two(
        y + 16,
        (
            "How to skip starts",
            "When a new phrase closes, every earlier eligible start gets the same additional reward. A start dominated by an earlier one can never recover. Skip it permanently.",
        ),
        (
            "How to bound the number of splits",
            "For each group take total cost times the best profit at its average price. This is an integer. In two levels of subdivision it falls to at most one quarter of its old value.",
        ),
    )
    y = b.par(
        y + 7,
        "The 6,144 crossing case was 90.31× faster than a previous moving-window solver. On short intervals that method was faster, by about twofold at 98,304. It also separated one exact tie in floating point. No ratio is inferred for skipped large comparisons.",
    )
    y = b.callout(
        y + 10,
        "Checking the gradient without solving again",
        "Treat each phrase as work that must be assigned within its interval. Fill each cell with the required load, serving the earliest deadlines first. Verify all donated work went to the lowest-price cells of that phrase. This verifies equilibrium independently.",
    )
    b.stop(y)
    b.foot(
        "bind_sizes.csv   /   THEORY.md sections 799 to 801   /   Original interval weights are integers"
    )

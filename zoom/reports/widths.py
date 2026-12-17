"""How padding, regrouping and exact capacity affect the two-layer boundary."""

from .layout import BOLD, MID, RUST, TEAL, L, U, row

TOPIC = "BN   /   Pay for the positions that remain     "


def sorting(b):
    y = b.section(
        "paid_widths",
        TOPIC + "01",
        "Two widths determine one bill",
        "Put two requests in a batch. One has a long passage and keeps very few words. The other starts short and keeps most of them. The device may pay for the worst of both.",
    )
    y = b.heading(y, "An illustrative group of two")
    for j, (name, n, h, shade) in enumerate(
        (("Request A", 128, 16, TEAL), ("Request B", 64, 56, TEAL), ("Both charged", 128, 56, RUST))
    ):
        yy = y + j * 41
        b.label(L, yy + 15, name, 10.2, BOLD, shade)
        for k, size in enumerate((n, h)):
            left = L + 127 + k * 202
            b.line(left, yy + 11, left + size, yy + 11, shade, 7)
            b.label(left + size + 8, yy + 14, str(size), 9.2, BOLD, MID)
    y = b.note(
        y + 126,
        "The left bars show incoming words. The right bars show surviving positions. With two rectangular inputs the layer pays for 256 incoming rows and 112 outgoing rows. Only 192 and 72 are real.",
    )
    y = b.heading(y + 13, "An opportunity after six layers")
    y = b.par(
        y,
        "In the first layer even the departing words send keys and values. The rest of the block updates only the survivors. Sorting by outgoing width often helps more than sorting by the original length. Do it again for the second half of the reader, when a different order might be cheaper.",
    )
    y = b.par(
        y + 10,
        "The alternative is to concatenate real rows for the dense operations. Gather each query, key and value into the rectangular shape only for attention. Recover the real rows before projecting the result. A full reader deserves the same option.",
    )
    y = b.callout(
        y + 12,
        "What has to move?",
        "At the second cut there were 230,207 real states of 384 components each. That is 176.80 MB at half precision before accounting for any duplicate copies. A change in the arithmetic must be worth the cost of moving them.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "SEQUOIA.md   /   THEORY §910   /   Widths are rounded up to a multiple of eight in the main trial"
    )


def sizes(b):
    y = b.section(
        "paid_sort",
        TOPIC + "02",
        "Regrouping cut most of the extra work",
        "For seven sixteenths of passage work we held every selected word fixed. Changing the schedule alone moved the estimated arithmetic much closer to half.",
    )
    y = b.heading(y, "Second group, 32 inputs at a time")
    a = [
        row("sequoia_summary", stage="check", format=k, rate=0.4375, batch=32, align=8)
        for k in ("rectangle", "flat")
    ]
    data = [["Schedule", "Rectangles", "Compact rows"]]
    for label, key in (
        ("Corresponding full reader", "full"),
        ("Prior order for both stages", "same"),
        ("Sort on incoming widths", "incoming"),
        ("Sort on outgoing widths", "outgoing"),
        ("Exchange neighboring groups", "repair"),
        ("Lower bound from projections", "lower"),
        ("No padding anywhere", "ideal"),
    ):
        data.append([label, *[f"{float(t[key]) / 1.0e12:.4f}" for t in a]])
    y = b.table(y, [U - 236, 110, 126], data, emph=(2, 5), height=22)
    y = b.note(
        y + 12,
        "Trillions of matrix multiply-adds. The unpadded full reader took 8.1408 trillion. Compact dense rows after exchanges use 48.86% of that stricter baseline.",
    )
    y = b.heading(y + 10, "How many requests should run together?")
    table = [["Group size", "Padded full", "Best tried", "Lower bound", "Compact"]]
    for n in (4, 8, 16, 32, 64, 128):
        r, c = [
            row("sequoia_summary", stage="check", format=k, rate=0.4375, batch=n, align=8)
            for k in ("rectangle", "flat")
        ]
        table.append(
            [
                str(n),
                f"{float(r['full']) / 1.0e12:.3f} T",
                f"{100 * float(r['ratio']):.2f}%",
                f"{100 * float(r['lower']) / float(r['full']):.2f}%",
                f"{100 * float(c['ratio']):.2f}%",
            ]
        )
    y = b.table(y, [U - 397, 100, 96, 109, 92], table, emph=(4,), height=20)
    y = b.par(
        y + 14,
        "At 64 and 128 the rectangular lower bound exceeds half. At 32 the answer is still open. Compact rows refer to their own full reader. An actual device can favor larger groups even when they require more arithmetic.",
    )
    b.stop(y)
    b.foot(
        "sequoia_summary.csv   /   sequoia_stages.csv   /   432 settings on two development groups"
    )


def packing(b):
    y = b.section(
        "paid_grid",
        TOPIC + "03",
        "Can any grouping do better?",
        "Consider all allowed pairs of incoming and outgoing widths. Place each request at its point on this grid. Each group can hold 32 requests whose two coordinates fit inside its rectangle.",
    )
    y = b.heading(y, "A simple test that also works for irregular sets")
    data = [["Number of restricted requests", "Group capacity", "Groups needed"]]
    for n in (31, 32, 33, 63, 64, 65):
        data.append([str(n), "32", str((n + 31) // 32)])
    y = b.table(y, [U - 232, 110, 122], data, emph=(3, 6), height=21)
    y = b.note(
        y + 11,
        "If 33 requests can only be served by a particular collection of rectangles, at least two of the groups must belong to that collection. Fractional groups could miss this jump.",
    )
    y = b.heading(y + 11, "Which collections must we check?")
    y = b.par(
        y,
        "Take a set of corners containing every larger corner as well. A request inside can be served only inside. For every subset of requests the union of all their possible corners has this property. By the marriage theorem, these tests suffice for integer counts of the groups.",
    )
    y = b.par(
        y + 9,
        "A boundary across the grid can only move down as the first width increases. A dynamic program tracks its current height and the remainder of cumulative demand modulo 32. That is enough to find a most violated requirement, including the final round up.",
    )
    y = b.callout(
        y + 11,
        "Construct an assignment",
        "Take the widest remaining request first. Use the shortest available rectangle that fits. In any feasible assignment we can exchange those two slots, since all later requests have at most the current width.",
    )
    b.stop(y)
    b.foot("TEAK.md   /   THEORY §§913 to 914   /   The two coordinates may have different maxima")


def proof(b):
    y = b.section(
        "width_proof",
        TOPIC + "04",
        "A narrow crossing of the halfway mark",
        "For groups of 32 we can prove the best possible rectangular schedule lies between 49.9720% and 49.9845% of the padded full reader. The upper endpoint is an actual grouping.",
    )
    y = b.heading(y, "One bound and one feasible answer for every case")
    table = [["Group", "Dense rows", "Lower", "Feasible", "Ideal reference"]]
    for stage, label in (("check", "Second"), ("tune", "First")):
        for fmt, tag in (("rectangle", "Padded"), ("flat", "Compact")):
            r = row("teak_summary", stage=stage, format=fmt)
            table.append(
                [
                    label,
                    tag,
                    *[
                        f"{100 * float(r[k]):.4f}%"
                        for k in ("min_fraction", "max_fraction", "unrounded")
                    ],
                ]
            )
    y = b.table(y, [U - 401, 100, 88, 92, 121], table, height=26, emph=(1, 2), left=(0, 1))
    y = b.note(
        y + 12,
        "The last column compares the actual grouping with an ideal full model with no padding. Its denominator is smaller than the corresponding full reader in the other two columns.",
    )
    y = b.heading(y + 13, "Two checks anyone can perform")
    y = b.par(
        y,
        "For the lower bound, take the published nonnegative weights on the capacity requirements. Give each group the same correction so no rectangle is charged above its price. Summing the rounded requirements at those weights gives a guaranteed minimum. The calculation uses integers.",
    )
    y = b.par(
        y + 10,
        "For the upper bound, check every request appears exactly once at each stage. Read off the largest widths within each group and add the corresponding charges. Both checks can run on public width triples alone. A separate replay regenerated the original selections.",
    )
    y = b.callout(
        y + 13,
        "The margin is too small to spend freely",
        "The winning partition used 4.21462 trillion multiply-adds. Half the matching full read is 4.21593 trillion. Neither comparison has yet paid for the influence forecast or the search for that grouping.",
        warm=True,
    )
    b.stop(y)
    b.foot("teak_summary.csv   /   512 groups and 1,749 multipliers   /   THEORY §915")

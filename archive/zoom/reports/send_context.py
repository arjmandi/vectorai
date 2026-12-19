"""Where reusable keys, true messages and a single-step approximation differ."""

from .layout import L, U, row

TOPIC = "BL   /   What a skipped word can still do     "


def context(b):
    y = b.section(
        "leave_behind",
        TOPIC + "01",
        "What can a skipped word still tell us?",
        "A position can stop receiving updates and still supply a key and a value to the words that stay. Which version of those signals should we supply? We can separate three possibilities.",
    )
    for j, (label, body) in enumerate(
        (
            (
                "Keep the passage's view",
                "Read the passage before seeing a question. Save its key and value at every position in each of twelve layers. During a new request, use those pairs wherever the selected reader would otherwise have removed a word.",
            ),
            (
                "Align the stored positions",
                "A question of a different length moves the positions of all passage words. Give the writer the required offset without giving it any of the question words. This tests the effect of position, at a cost of new states for different offsets.",
            ),
            (
                "Supply the true joint messages",
                "Run the complete model first. At each layer supply the true question-specific key and value of each omitted word. This diagnostic can tell us what accurate messages would buy, even though we have already paid for full reading.",
            ),
        )
    ):
        y = b.heading(y + 6, f"{j + 1}    " + label)
        y = b.par(y, body)
    y = b.heading(y + 9, "What would exact replay preserve?")
    y = b.par(
        y,
        "Suppose every retained row enters a layer in its original state and all missing keys and values are exact. Every surviving query now sees the original weighted average. Its output and update agree. Repeating this argument gives the same final scores on all retained words in exact arithmetic.",
    )
    y = b.callout(
        y + 10,
        "The original answer can still disappear",
        "If an answer must start or finish at a removed word, even a perfect replay on the remaining positions cannot recover it under the original decoding rule.",
        warm=True,
    )
    b.stop(y)
    b.foot("ASPEN.md   /   THEORY §§900 to 901   /   The set of active positions can only shrink")


def trade(b):
    y = b.section(
        "leave_scores",
        TOPIC + "02",
        "A 5.60 GB cache lost to adaptation",
        "Restoring passage context improved the original quarter reader by 2.24 points. A reader trained on shorter inputs beat it by 3.57 points with no such cache.",
    )
    y = b.heading(y, "Answer F1 using the same two candidate passages")
    data = [["Context at the omitted words", "Original", "Adapted", "Agree"]]
    for label, mode in (
        ("None", "omit"),
        ("Passage, first three", "book3"),
        ("Passage, first six", "book6"),
        ("Passage, first nine", "book9"),
        ("Passage, all twelve", "book12"),
        ("Passage at half weight", "half"),
        ("Passage aligned to length", "aligned"),
        ("Joint, first six", "oracle6"),
        ("Joint, final six", "oracle_late"),
        ("Joint, all twelve", "oracle"),
        ("Full model, restricted outputs", "masked"),
        ("Full model, all outputs", "full"),
    ):
        v = [
            row(
                "aspen_summary",
                stage="check",
                reader=s,
                selector="full" if mode == "full" else "heat",
                rate=1.0 if mode == "full" else 0.25,
                mode=mode,
            )
            for s in ("original", "adapted")
        ]
        data.append(
            [
                label,
                *[f"{100 * float(r['f1']):.2f}" for r in v],
                f"{100 * float(v[0]['matches']):.2f}%",
            ]
        )
    y = b.table(y, [U - 227, 78, 78, 71], data, emph=(1, 5, 10), height=20)
    y = b.note(
        y + 13,
        "Agree compares the original model's endpoints with its own full prediction across 2,048 passage pairs. The F1 columns score one returned quotation per question against accepted answers.",
    )
    y = b.par(
        y + 11,
        "Passage keys for all twelve layers beat immediate removal on the original reader by 0.88 to 3.60 points in a paired article interval. Against the adapted reader with removal the interval was -4.95 to -2.28. Aligning the stored positions gained 2.06 points in a secondary comparison.",
    )
    y = b.callout(
        y + 10,
        "Why restoring late messages deserves attention",
        "On the original reader the last six true layers gained 6.77 points over removal. The reusable version restored only 1.74 points in those layers. The missing information depends on the question.",
    )
    b.stop(y)
    b.foot(
        "aspen_summary.csv   /   aspen_paired.csv   /   1,024 development questions and 48 articles"
    )


def expense(b):
    y = b.section(
        "leave_cost",
        TOPIC + "03",
        "What would the stored messages cost?",
        "At a quarter of passage work the reusable version still needed 32.08% of all dense multiplications in the joint reader before padding. Writing and supplying stored keys adds two more bills.",
    )
    y += 18
    for j, (v, t) in enumerate(
        (
            ("18,432", "bytes per stored wordpiece"),
            ("5.60 GB", "to cover the 2,020 passages"),
            ("4.42 GB", "of requested keys and values"),
        )
    ):
        b.stat(L + 173 * j, y, v, t, w=152)
    y = b.heading(y + 76, "Dense multiply-adds, in trillions")
    data = [["Stored layers", "Live work", "With padding", "Writer at least"]]
    for name, mode in (
        ("None", "omit"),
        ("First three", "book3"),
        ("First six", "book6"),
        ("First nine", "book9"),
        ("All twelve", "book12"),
    ):
        a = row(
            "aspen_summary", stage="check", reader="original", rate=0.25, selector="heat", mode=mode
        )
        r = row(
            "aspen_resources",
            stage="check",
            reader="original",
            rate=0.25,
            selector="heat",
            mode=mode,
        )
        data.append(
            [
                name,
                *[
                    f"{float(z) / 1.0e12:.2f}"
                    for z in (a["mac"], a["padded_mac"], r["min_writer_dense"])
                ],
            ]
        )
    y = b.table(y, [U - 326, 91, 117, 118], data, height=23, emph=(5,))
    y = b.note(
        y + 13,
        "The unpadded full read cost 8.14 trillion. The writer lower bound excludes its attention products. The stored quantities were simulated in batches. These are counts of operations and data, independent of how fast the device can execute them.",
    )
    y = b.heading(y + 14, "What survived rounding?")
    y = b.par(
        y,
        "Across two readers and five position layouts, the version with true joint context returned identical retained scores on 17,794 of 20,480 passages. The same endpoint decision survived on 20,473. The comparison here restricts both readers to exactly the same output positions.",
    )
    y = b.callout(
        y + 11,
        "Where the goal stands",
        "None of the reusable options both halved the estimated arithmetic and kept answer F1 and correct source rate within a point of the original full reader.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "aspen_resources.csv   /   aspen_check_reads.csv   /   Half precision with 384 hidden dimensions"
    )


def risk(b):
    y = b.section(
        "leave_risk",
        TOPIC + "04",
        "How much should a stored word count?",
        "Suppose a single attention head gives its stored and live words equal total weight. Any stored word's unnormalized score can change by a factor from one quarter to four. We want the best protection against the largest possible error.",
    )
    y = b.heading(y, "Move the stored values as well as the scores")
    data = [["Value limit", "Best weight", "Error at 50%", "Best worst error"]]
    for e, a, x, v in (
        ("0", "55.56%", "0.39006", "0.36296"),
        ("0.1", "57.71%", "0.45901", "0.41969"),
        ("0.5", "63.65%", "0.74451", "0.66316"),
        ("1", "68.20%", "1.11779", "0.99114"),
        ("2", "73.58%", "1.90000", "1.69447"),
        ("8", "80.00%", "6.70000", "6.40000"),
    ):
        data.append([e, a, x, v])
    y = b.table(y, [U - 351, 106, 108, 137], data, height=24, emph=(1, 6))
    y = b.note(
        y + 13,
        "The possible movement of one stored value and the worst errors are in units of the allowed diameter of the observed values. The weight depends on the original share and the error limits.",
    )
    y = b.heading(y + 13, "Why can more uncertainty increase the weight?")
    y = b.par(
        y,
        "We are trying to approximate what the true joint model would have returned. If the stored group has high true mass, its movement can matter more. Giving it too little weight can amplify the same error. The best worst-case weight increases or stays fixed as the value limit rises.",
    )
    y = b.par(
        y + 4,
        "In 1,200 simulated cases the weight rose above the original share 881 times and fell below it 319 times. The worst error averaged 1.651 versus 1.788 with the original share. These averages reflect the chosen distribution of cases.",
    )
    y = b.callout(
        y + 11,
        "What this proof does not give us",
        "It concerns one attention query at one layer. It requires credible error ranges and access to the original share. The rule has no demonstrated gain in human answers or measured service time.",
    )
    b.stop(y)
    b.foot(
        "CHESTNUT.md   /   THEORY §§902 to 905   /   96 fixed controls and 1,200 simulated cases"
    )

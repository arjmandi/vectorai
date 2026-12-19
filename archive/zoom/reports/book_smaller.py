"""Neural depth and changes from fitting a reader twice."""

from .layout import BOLD, RUST, TEAL, L, U, row

TOPIC = "BB   /   Smaller readers     "


def training(b):
    y = b.section(
        "less_training",
        TOPIC + "01",
        "What should a smaller model imitate?",
        "An eight-layer reader can learn from the final answer or also from how the answer changes as a larger model reads. We held the passages, work and stopping rule fixed to isolate this choice.",
    )
    y = b.heading(y, "9,040 reads, 1,412,973 input tokens per reader")
    table = [["Which model read the text?", "48 words", "112 words", "224 words", "Total"]]
    for label, key in (
        ("8 layers, final answer", "plain8"),
        ("8 layers, also the changes", "dynamics8"),
        ("12 layers, teacher", "teacher"),
    ):
        d = row("birch_summary", mode=key, method="initial_2_8_14")
        table.append([label, *[f"{int(d[k]):,}" for k in ("short", "mid", "long", "hits")]])
    y = b.table(y, [U - 291, 68, 76, 76, 71], table, height=24, emph=(2,))
    y = b.note(
        y + 14,
        "The four columns count complete matching phrases. The 60 evaluation books contained 1,800 questions with three nested views each. Each question received between two and eight reads in a single batch.",
    )
    y = b.heading(y + 18, "Training on the changes helped at eight layers")
    y = b.par(
        y,
        "Replacing the endpoint-only student with the student trained on changes corrected 123 misses and lost 83 successes. This is +0.74 percentage point [0.02, 1.44]. Against the teacher it repaired 171 and lost 255, for a net loss of 1.56 points [0.44, 2.69].",
    )
    y = b.heading(y + 17, "Does the gain hold at other depths?")
    table = [["Net change in hits", "One read", "Three", "Seven", "All 32"]]
    for n in (4, 6, 8):
        out = [f"{n} layers"]
        for k in (1, 3, 7, 32):
            d = row(
                "birch_matched",
                method=f"dynamics{n}.fixed{k}",
                control=f"plain{n}.fixed{k}",
                width="all",
            )
            q = int(d["hits"]) - int(d["other"])
            out.append(f"{q:+d}" if q else "0")
        table.append(out)
    y = b.table(y, [U - 319, 88, 77, 77, 77], table, height=22, emph=(3,))
    y = b.note(
        y + 12,
        "Each cell compares two students at the same depth, trained with and without intermediate changes. The larger differences at six and eight layers have opposite signs.",
    )
    y = b.callout(
        y + 12,
        "Selection matters",
        "None of 4,407 settings reached 700 complete matches on validation. The best student and teacher each reached 695. The lower cost selected the student. On the other 60 books it fell 31 short of the required 2,682. The intervals are unadjusted for the many choices.",
        warm=True,
    )
    b.stop(y)
    b.foot("birch_validation.csv   /   birch_matched.csv   /   10,000 paired whole-book resamples")


def smaller_cost(b):
    y = b.section(
        "less_cost",
        TOPIC + "02",
        "Arithmetic saved versus time saved",
        "The smallest reader needed about one forty-eighth of the teacher’s arithmetic. With the same calls, its preparation and processing time limited the speedup to a factor of seven.",
    )
    y = b.heading(y, "A common workload of 57,600 question and region pairs")
    table = [["Answer model", "Weights", "Compute ratio", "Time", "Speed"]]
    for label, key in (
        ("Teacher", "teacher"),
        ("8-layer student", "dynamics8"),
        ("6-layer student", "dynamics6"),
        ("4-layer student", "dynamics4"),
        ("Narrow ELECTRA", "electra"),
        ("Mini", "mini"),
        ("2-layer MRQA", "mr2"),
    ):
        d = row("birch_timing", mode=key)
        table.append(
            [
                label,
                f"{int(d['memory']) / 1e6:.2f} MB",
                f"{float(d['work']):.2f}×",
                f"{float(d['seconds']):.2f} s",
                f"{float(d['speed']):.2f}×",
            ]
        )
    y = b.table(y, [U - 339, 87, 104, 75, 73], table, height=22, emph=(1, 7))
    y = b.note(
        y + 12,
        "Compute ratio divides the teacher’s dense multiply-accumulates by the model’s at actual input lengths. Time includes preparation, neural calls and decoding the local replies. It excludes search and delivering the quotations.",
    )
    y = b.heading(y + 18, "Where did the two-layer reader spend its time?")
    x = L + 9
    for v, w, tint in ((0, 6.25085, TEAL), (6.25085, 17.06745, RUST)):
        b.box(x + v / 23.3183 * (U - 18), y, w / 23.3183 * (U - 18), 21, tint)
    b.label(x + 10, y + 14, "6.25 s   model", 9.25, BOLD, "#FFFFFF")
    b.label(
        x + (U - 18) * 0.27 + 12,
        y + 14,
        "17.07 s   everything else in the call",
        9.25,
        BOLD,
        "#FFFFFF",
    )
    y = b.par(
        y + 42,
        "This model’s best count was 2,384, only 20 more matches than making no call. Even with hindsight, the strongest setting among the smaller models scored 2,652. No tested smaller network cleared the original floor.",
    )
    y = b.callout(
        y + 14,
        "A stronger alternative already exists",
        "The chosen student spent 21.38 trillion multiply-accumulates. A fixed mixture over 1,418 earlier and current controls could reach 2,682 hits using 15.26 trillion. At 21.38 trillion it would earn an estimated 2,706.38, ahead by 1.03 points [0.38, 2.23].",
        warm=True,
    )
    b.stop(y)
    b.foot("birch_timing.csv   /   birch_prices.csv   /   birch_mixtures.csv   /   Theory 837")


def repeated_fit(b):
    y = b.section(
        "less_cross",
        TOPIC + "03",
        "Why did the same teacher lose eleven hits?",
        "The teacher scored the same regions in two differently shaped batches. Small numerical differences entered two places. We could change the saved replies, the scoring models trained on those replies, or both.",
    )
    y = b.heading(y, "Swap one component at a time")
    table = [["Schedule", "Original", "New replies", "New fit", "Both new"]]
    for label, key, split in (
        ("Validation, each reply", "next_1_8_6", "val"),
        ("Test, each reply", "next_1_8_6", "test"),
        ("Test, two rounds", "second_1_8_5", "test"),
        ("Test, up front", "initial_2_8_14", "test"),
        ("Test, three reads", "fixed3", "test"),
        ("Test, all 32", "fixed32", "test"),
    ):
        table.append(
            [
                label,
                *[
                    f"{int(row('birch_cross_summary', split=split, method=key, case=s)['hits']):,}"
                    for s in ("earlier", "replies", "fit", "both")
                ],
            ]
        )
    y = b.table(y, [U - 318, 72, 93, 72, 81], table, height=22.5, emph=(2, 5))
    y = b.note(
        y + 13,
        "The validation sample has 1,440 excerpts, the test sample 5,400. The two original runs were reproduced at all 33 depths before scoring the two new combinations.",
    )
    y = b.heading(y + 18, "What changed in the displayed evidence?")
    y = b.par(
        y,
        "When the reader could stop after each reply, the later fit changed purchases for 114 questions. It moved 352 excerpts, correcting 20 misses and spoiling 31 successes. The difference in the test result was -0.20 point [-0.59, 0.20].",
    )
    y = b.two(
        y + 15,
        (
            "Change replies only",
            "Individual starts and calls sometimes moved. Across both samples, 36 schedules and both fits, no complete-match label changed.",
        ),
        (
            "Change the scoring models",
            "For three fixed reads the test score moved from 2,683 to 2,679. That crosses the 2,682 floor. A change of four can alter the cost comparison.",
        ),
    )
    y = b.callout(
        y + 11,
        "Keep both comparisons",
        "The refitted teacher is the matched training control for each student. The existing faster service remains a competitor for the same users. These two fits isolate where the change appeared. They cannot establish typical training variability.",
    )
    b.stop(y)
    b.foot(
        "birch_cross_summary.csv   /   birch_cross_changes.csv   /   Programmed after validation"
    )


def delivery(b):
    y = b.section(
        "less_live",
        TOPIC + "04",
        "What happened with live readers?",
        "The smaller network finished 9,040 reads 7.66 seconds sooner. The original model with fewer reads answered sooner still, and found 62 more complete quotations.",
    )
    y = b.heading(y, "60 services, 60 books, 30 questions per book")
    table = [["Model and schedule", "Reads", "Matches", "Seconds"]]
    for label, key in (
        ("8 layers, final answer", "plain8.initial_2_8_14"),
        ("8 layers, changes", "dynamics8.initial_2_8_14"),
        ("12 layers, same reads", "teacher.initial_2_8_14"),
        ("Earlier 12, after each", "earlier.next_1_8_6"),
        ("Earlier 12, two rounds", "earlier.second_1_8_5"),
        ("Refitted 12, fixed three", "teacher.fixed3"),
        ("Refitted 12, fixed four", "teacher.fixed4"),
    ):
        d = row("birch_live_summary", method=key)
        table.append(
            [label, f"{int(d['pairs']):,}", f"{int(d['hits']):,}", f"{float(d['seconds']):.2f}"]
        )
    y = b.table(y, [U - 236, 73, 82, 81], table, height=21.5, emph=(2, 5))
    y = b.note(
        y + 13,
        "The target was 2,682 successes in 5,400 excerpts. The smaller model trained on changes missed by 31. None of the twelve smaller models qualified.",
    )
    y = b.heading(y + 18, "One point of tolerance changes the comparison")
    y = b.par(
        y,
        "Three reads per question missed by three successes with the refitted model. Four reads qualified. Measuring against four gave the two-round policy an apparent 1.37× advantage. In 201 of 10,000 book resamples, no fixed reader qualified.",
    )
    y = b.par(
        y + 10,
        "The original fit with three reads already met the floor in the preceding trial. There, two rounds took 18.70 seconds versus 20.33 with three reads. That is a 1.09× advantage under the same fit.",
    )
    y = b.callout(
        y + 15,
        "Which comparison should guide the design?",
        "Use the 12-layer network on the same passages to measure the effect of replacing it. To measure a benefit to readers, include the faster service that already meets the quality requirement.",
    )
    b.stop(y)
    b.foot("birch_live_summary.csv   /   birch_live_limits.csv   /   3,600 service accounts")

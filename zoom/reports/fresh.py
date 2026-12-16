"""What a new question costs once we start from the user's text."""

from .layout import BOLD, INK, MONO, RUST, SANS, SKY, SLATE, TEAL, L, R, U, row

TOPIC = "U   /   A new question      "


def bottleneck(b):
    y = b.section(
        "raw_clock",
        TOPIC + "01",
        "What if search took no time at all?",
        "The original 128-passage reader took 9.64 ms to return the text of eight passages. Its question encoder alone took 8.76 ms. Even eliminating the entire search would miss the target of 4.82 ms.",
    )
    y = b.heading(y, "Which part of each request can a faster search remove?")
    b.box(L, y - 6, 9, 8, SKY)
    b.label(L + 14, y + 1, "Encode the question", 9.1, SANS, INK)
    b.box(L + 129, y - 6, 9, 8, TEAL)
    b.label(L + 143, y + 1, "All other operations", 9.1, SANS, INK)
    b.label(R, y + 1, "Mean milliseconds", 9.1, BOLD, INK, "right")
    choices = (
        ("original", "Original full scan"),
        ("rate12_live", "Adaptive, compact"),
        ("reference_live", "Adaptive, original"),
        ("lex128", "First 128, original"),
        ("bm", "Term search"),
    )
    left = L + 128
    ratio = (R - left - 52) / 17.2
    for i, (tag, name) in enumerate(choices):
        site = y + 24 + i * 24
        r = row("last_test_service", unit="work", method=tag, subset="all")
        d = float(r["encode"]) * 1000
        total = float(r["seconds"]) * 1000
        b.label(L, site + 3, name, 9.3, SANS, INK)
        b.box(left, site - 5.8, ratio * d, 11, SKY)
        b.box(left + ratio * d, site - 5.8, ratio * (total - d), 11, TEAL)
        b.label(R, site + 3, f"{total:.2f}", 9.8, MONO, INK, "right")
    pos = left + ratio * 4.82
    b.line(pos, y + 12, pos, y + 131, RUST, 1.25)
    b.label(pos, y + 144, "4.82 ms goal", 8.8, BOLD, RUST, "center")
    y = b.note(
        y + 168,
        "78,120 timed requests. Each method received all 1,953 questions twice. Both passes agreed on every ranking and purchase. Question processing starts from the original string and ends with the requested paragraph bytes.",
    )
    y = b.heading(y + 12, "What would we lose by using just term search?")
    table = [["Ranking", "Hit in 3", "All in 8", "Complete", "Four sources"]]
    for k, title in choices:
        u = row("last_test_service", unit="work", method=k, subset="all")
        t = [row("last_test_service", unit="pooled", method=k, subset=s) for s in ("all", "four")]
        table.append(
            [
                title,
                f"{100 * float(u['any3']):.2f}%",
                f"{100 * float(u['complete8']):.2f}%",
                *[str(round(float(v["complete8"]) * int(v["n"]))) for v in t],
            ]
        )
    y = b.table(y, [U - 307, 70, 69, 75, 93], table, height=23, emph=(4,))
    y = b.note(
        y + 16,
        "Rates and mean times weight the 19 works equally. Counts use all 1,953 questions. The last column covers the 509 requests for four pieces of evidence.",
    )
    y = b.callout(
        y + 7,
        "The cost of keeping a shared encoder",
        "The cheapest shortlist within one point of the full reader kept the original question encoder. That fixes a lower limit for this implementation. To test a twofold gain, we changed how the question itself is read.",
    )
    b.stop(y)
    b.foot("evidence/LAST.md   /   last_test_service.csv   /   last_test_intervals.csv")


def partial(b):
    y = b.section(
        "partial_clock",
        TOPIC + "02",
        "Are fewer matches faster?",
        "We kept the same question encoder and opened only some of the word matches inside each passage. Reading all 58 shortlisted passages used almost nine times as many detailed comparisons. It was still faster.",
    )
    y = b.heading(y, "One question, from its words to eight quoted passages")
    table = [["What we open", "Pairs", "Fine ms", "Total ms", "Order", "Complete"]]
    for key, name in (
        ("all", "Whole memory"),
        ("coarse", "Coarse only"),
        ("prefix34", "First 34"),
        ("prefix55", "First 55"),
        ("prefix58", "First 58"),
        ("live", "Inspect matches"),
        ("band", "Cheap band"),
        ("rank", "Fixed ranks"),
    ):
        t = row("neighbor_service", arm=key, subset="all")
        table.append(
            [
                name,
                f"{float(t['pairs']):,.0f}",
                f"{float(t['fine']) * 1e3:.3f}",
                f"{float(t['seconds']) * 1e3:.3f}",
                f"{int(t['exact']):,}",
                t["complete"],
            ]
        )
    y = b.table(y, [U - 348, 78, 67, 70, 60, 73], table, height=23, emph=(5, 6), pt=9.35)
    y = b.note(
        y + 15,
        "Pairs count individual word comparisons. The fine step excludes candidate discovery. Order counts exact agreement with a complete scan of the detailed memory. Complete counts recovery of every marked source. Means here weight individual requests equally.",
    )
    y = b.two(
        y + 16,
        (
            "What did the shortcut save?",
            "For 1,953 questions, opening individual matches preserved all eight addresses in order on 1,943. Only a small fraction of the fine memory had to be consulted.",
        ),
        (
            "What did it add?",
            "We had to find contenders, prepare lookups, order the next purchases and sometimes revisit a candidate. The extra steps outweighed the saved work on this processor.",
        ),
    )
    y = b.callout(
        y + 8,
        "What a perfect copy would preserve",
        "Even a reader reproducing every choice of the exhaustive compact model would miss the full evidence at eight for all 509 four-source questions. At 32 paragraphs it recovered all four in only 24 cases.",
        warm=True,
    )
    b.label(L, y + 22, "How the partial inspection works     >", 9.15, BOLD, TEAL, link="neighbors")
    b.stop(y + 25)
    b.foot("evidence/NEIGHBORS.md   /   neighbor_service.csv   /   neighbor_test_verification.csv")


def service_table(b, y, study, items, emph):
    table = [["Reader", "Hit in 3", "All in 8", "Complete", "Mean ms", "p95 ms"]]
    for key, name in items:
        r = row(study + "_test_quality", name=key, subset="all")
        table.append(
            [
                name,
                f"{100 * float(r['hit']):.2f}%",
                f"{100 * float(r['complete']):.2f}%",
                r["answers"],
                f"{float(r['seconds']) * 1e3:.2f}",
                f"{float(r['p95']) * 1e3:.2f}",
            ]
        )
    return b.table(y, [U - 327, 62, 62, 72, 68, 63], table, height=23, emph=emph, pt=9.1)


def rapid(b):
    y = b.section(
        "small_question",
        TOPIC + "03",
        "A new question in 3.09 milliseconds",
        "A small student model reads both sides. A second model compares how unusual each word match is among the proposed passages. Together they got within half a point of the original shortlist on both quality measures.",
    )
    y = b.heading(y, "A fresh clock, including both reference services")
    y = service_table(
        b,
        y,
        "rapid",
        (
            ("all_original", "Original full scan"),
            ("original_plain_128_fixed_0", "Original shortlist"),
            ("original_relative_128_fixed_0", "Original plus correction"),
            ("faces_plain_128_fixed_0", "Student alone"),
            ("faces_relative_128_fixed_0", "Student plus correction"),
            ("vector_relative_128_fixed_0", "Vector student"),
            ("static_relative_128_fixed_0", "Static word vectors"),
            ("faces_relative_256_positions_8192", "Adaptive student"),
        ),
        (2, 5, 7),
    )
    y = b.note(
        y + 16,
        "175,770 calls including both directions of the timing schedule. Mean times and quality rates weight each work equally. The final column is the 95th percentile across calls. The fixed shortlists use 128 proposals. The adaptive reader varies the depth with the cost of the text.",
    )
    y = b.two(
        y + 14,
        (
            "The encoder changed the result",
            "Encoding fell from 8.93 ms to 0.48. Scoring rose from 0.69 to 2.08 ms. The smaller reader gained 68 complete answers over the original shortlist and lost 63.",
        ),
        (
            "A cheaper competitor remains",
            "A static table of word vectors with the same correction needed only 2.76 ms. The adaptive student cost slightly more and fell behind it on both hit rate and completion.",
        ),
    )
    y = b.callout(
        y + 9,
        "How confident is the comparison?",
        "The speed ratio against the original shortlist was 3.19, with adjusted limits of 2.88 and 3.53. The quality intervals still allow losses of 3.45 points for hits and 1.80 points for completion. Our tolerance was one point.",
    )
    b.stop(y)
    b.foot(
        "evidence/RAPID.md   /   rapid_test_quality.csv   /   rapid_test_paired.csv   /   20,000 paired draws"
    )


def river(b):
    y = b.section(
        "river",
        TOPIC + "04",
        "Which paragraphs merit a closer look?",
        "We scored 512 passages cheaply and used a heat equation to estimate which deeper word matches could move either display boundary. The algorithm bought 5.17 deeper readings on average. For 213 questions it bought none.",
        2,
    )
    y = b.heading(y, "What was the price of changing the ranking?")
    y = service_table(
        b,
        y,
        "river",
        (
            ("original_plain_128_fixed_0", "Original shortlist"),
            ("lead_0", "Static refit"),
            ("lead_32", "First 32 deeper"),
            ("lead_512", "All 512 deeper"),
            ("one_flat_row_0.016", "Adaptive, two cutoffs"),
            ("direct_32", "Direct, no pairs"),
            ("pairs_256", "With positional pairs"),
            ("original_relative", "Original relative scores"),
        ),
        (5, 7),
    )
    y = b.note(
        y + 15,
        "In a separate trial we made 175,770 calls for actual text from these books. Each row serves one ordered list. The first three should include a source. The first eight should contain every source. Rates and mean clocks give each work equal weight.",
    )
    y = b.heading(y + 14, "What the 2.98 ms bought")
    pos = L
    z = row("river_test_quality", name="one_flat_row_0.016", subset="all")
    for k, c in (("encoding", SKY), ("lexical", TEAL), ("scoring", RUST), ("returning", SLATE)):
        w = U * float(z[k]) / float(z["seconds"])
        b.box(pos, y, w, 13, c)
        pos += w
    b.label(L, y + 30, "Query 0.18", 9.1, BOLD, SKY)
    b.label(L + 105, y + 30, "First ranking and purchases 2.17", 9.1, BOLD, TEAL)
    b.label(R, y + 30, "Deeper work 0.63", 9.1, BOLD, RUST, "right")
    y = b.note(
        y + 49,
        "Returning the text took another 0.01 ms. Stages are rounded independently. The whole positional service with 256 proposals finished in less time than the first ranking and purchase decision here.",
    )
    y = b.callout(
        y + 8,
        "Same number of successes, different failures",
        "Against the positional service 19 questions gained a complete set and 19 lost one. On four-source questions the adaptive reader found all four only five times in 509 attempts. The positional service did it seven times.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/RIVER.md   /   river_test_quality.csv   /   river_test_switches.csv   /   THEORY.md §§489 to 492"
    )


def drift(b):
    y = b.section(
        "score_drift",
        TOPIC + "05",
        "When is it safe to stop inspecting?",
        "A ranking can change if a passage below the cutoff turns out stronger, or if a current winner turns out weaker. The immediate value of looking at one more passage also depends on what could be learned later.",
        2,
    )
    y = b.heading(y, "A case where neither first look seems worth buying")
    y = b.par(
        y,
        "Choose one of two passages. Their current values are 1 and 0. Each can move up or down by 0.75 with equal probability. Looking at either alone can never change the answer. Looking at both can.",
    )
    y = b.table(
        y + 8,
        [U - 306, 92, 98, 116],
        [
            ["Outcomes", "First", "Second", "Use second?"],
            ["Both up", "1.75", "0.75", "No"],
            ["First up, second down", "1.75", "-0.75", "No"],
            ["First down, second up", "0.25", "0.75", "Yes, gain 0.50"],
            ["Both down", "0.25", "-0.75", "No"],
        ],
        emph=(3,),
        height=23,
    )
    y = b.par(
        y + 21,
        "The favorable case has probability one quarter. At a price of 1/32 per look the average gain after two fees is 1/16. Stop after the first favorable observation of the leader and the expected gain is even larger.",
    )
    y = b.heading(y + 17, "Do the assumptions hold on real passage scores?")
    y = b.table(
        y,
        [U - 328, 108, 90, 130],
        [
            ["Cutoff", "Expected flips", "Observed", "Net hinge change"],
            ["First three", "2,041", "1,976", "-518.77"],
            ["First eight", "7,118", "6,361", "-890.36"],
        ],
        height=23,
    )
    y = b.note(
        y + 16,
        "Totals from 999,936 possible deeper scores. The last column measures the change in score above each cutoff, including losses of earlier winners. Under the assumed mean-preserving law the expected change would be nonnegative.",
    )
    y = b.callout(
        y + 9,
        "Where the theorem applies",
        "With independent, unbiased measurements a bound on all future gains can justify stopping. The observed drift means we cannot invoke that guarantee here. We have to test the decisions against the actual evidence.",
        warm=True,
    )
    b.stop(y)
    b.foot("RIVER-MENU.md   /   river_test_law.csv   /   THEORY.md §§489 to 492")

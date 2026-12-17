"""Follow the cost of a read from recovered bits to delivered quotations."""

from .layout import BOLD, GRAY, INK, MID, RUST, TEAL, L, R, U, row

TOPIC = "BA   /   The cost of precision     "


def code(b):
    y = b.section(
        "bits_once",
        TOPIC + "01",
        "Can we avoid reading the same bits twice?",
        "Each region contains eight cells. The reader chooses the one whose direction best matches the question. If two cells look almost identical, it may need the very last bit to decide.",
        0,
    )
    y = b.heading(y, "One description, read from left to right")
    y = b.par(
        y,
        "Suppose three cells remain in contention. Each earlier bit still counts when a new bit arrives. Once a cell cannot win, the reader stops fetching its bits.",
    )
    x = L + 83
    w = (U - 144) / 12
    for i, tag in enumerate(("Sign", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "Tail")):
        b.label(x + (i + 0.5) * w, y + 9, tag, 8.35, BOLD, MID, "center")
    for j, (name, at, tint) in enumerate(
        (("Cell A", 4, RUST), ("Cell B", 7, TEAL), ("Cell C", 7, RUST))
    ):
        h = y + 20 + j * 29
        b.label(L, h + 13, name, 9.8, BOLD, INK)
        for i in range(12):
            b.box(x + i * w + 1, h, w - 2, 18, tint if i < at else GRAY)
        b.label(R, h + 13, "keep" if j == 1 else "drop", 9.25, BOLD, tint, "right")
    y = b.note(
        y + 117,
        "Illustration. After four bits the upper limit on A’s score falls below a rival’s lower limit. Three more bits separate B and C. B can be returned without recovering its exact score.",
    )
    y = b.heading(y + 17, "How the bits describe a direction")
    y = b.two(
        y,
        (
            "Learn from the books",
            "Take a histogram of magnitudes in 24 fitting books. Allocate more precision where small changes improve the squared error most. Sign is retained separately.",
        ),
        (
            "Keep the original values",
            "After eleven bits there can be several possible coordinates left. A suffix distinguishes them, including both signed zeros. Count its address and every byte fetched.",
        ),
    )
    y = b.heading(y + 14, "What makes stopping safe?")
    y = b.par(
        y,
        "Multiply the remaining error bound by the question’s length in vector space. This bounds the difference in the dot product. Intersect the interval with the earlier ones. A rival is removed only if its highest possible score is strictly below a known lower limit.",
    )
    y = b.callout(
        y + 9,
        "A numerical guarantee",
        "Each tested encoding restored 289,661,952 half-precision coordinates, covering all 94,291 regions on the 60 books. The guarantee about the winning cell does not certify the text the reader will display.",
    )
    b.stop(y)
    b.foot(
        "willow_test_packs.csv   /   willow.cpp   /   Theory 838 to 841   /   384 coordinates per cell"
    )


def levels(b):
    y = b.section(
        "bits_when",
        TOPIC + "02",
        "When did the winner become certain?",
        "Across 60 books, 30 questions per book and 32 regions per question, the reader made 57,600 choices. Only 718 required the final suffix.",
    )
    y = b.heading(y, "Share of comparisons already decided")
    x = L + 70
    w = U - 231
    for i, k in enumerate(range(4, 12)):
        d = row("willow_levels", method="fitted.cap", stage=k)
        q = int(d["settled"])
        h = y + i * 23
        b.label(L, h + 7, f"{k} bits", 9.5, BOLD, INK)
        b.box(x, h - 2, w, 10, GRAY)
        b.box(x, h - 2, w * q / 57600, 10, TEAL)
        b.label(R - 78, h + 7, f"{q:,}", 9.5, BOLD, INK, "right")
        b.label(R, h + 7, f"{q / 57600:.2%}", 9.4, BOLD, TEAL, "right")
    y = b.note(
        y + 194,
        "The first stage reads four bits per coordinate for every contender. At 11 bits there are just 1,448 cells still in contention, from an initial 460,800. The last suffixes settle all remaining choices.",
    )
    y = b.heading(y + 19, "What did it cost to inspect only those bits?")
    d = row("willow_summary", method="fitted.cap")
    table = [["Logical reads", "Bytes", "Share"]]
    for label, keys in (
        ("Prefix bits", ("head",)),
        ("Error bounds and squared lengths", ("bounds", "norm")),
        ("Tail offsets and suffix bits", ("offsets", "suffix")),
        ("All requested data", ("bytes",)),
    ):
        q = sum(int(d[k]) for k in keys)
        table.append([label, f"{q:,}", f"{q / int(d['bytes']):.2%}"])
    y = b.table(y, [U - 200, 115, 85], table, height=22, emph=(4,))
    y = b.note(
        y + 11,
        "A shared 11,264-byte dictionary is loaded separately. Its expanded lookup occupies 35,840 bytes. Logical reads can differ from traffic on an actual memory bus.",
    )
    y = b.callout(
        y + 11,
        "The extra bound cost more than it saved",
        "Using the projection onto each estimate cut the number of unresolved decisions from 761 to 718. Reading the extra squared lengths raised the total by 821,623 bytes. Counting the size of the proof changes which strategy wins.",
    )
    b.stop(y)
    b.foot(
        "willow_levels.csv   /   willow_summary.csv   /   willow_paired.csv   /   Eight candidates per region"
    )


def latency(b):
    y = b.section(
        "bits_price",
        TOPIC + "03",
        "Much less to fetch, much longer to run",
        "The selective reader inspected 31.3% of the direct scan’s data. A direct scan in memory finished nearly twelve times faster. Both facts matter to a system designer.",
    )
    y = b.heading(y, "Every method returned the same 57,600 winners")
    table = [["Encoding and bound", "All cells", "Read", "Time"]]
    for label, key in (
        ("Direct, scalar", "direct"),
        ("Direct, vectorized", "vector"),
        ("Half bits, norm", "raw.ball"),
        ("Magnitude rank, norm", "rank.ball"),
        ("Fixed remap, norm", "spread.ball"),
        ("Uniform spacing, norm", "uniform.ball"),
        ("Fitted spacing, norm", "fitted.ball"),
        ("Fitted spacing, projection", "fitted.cap"),
    ):
        d = row("willow_summary", method=key)
        table.append(
            [
                label,
                f"{int(d['whole']) / 1e6:.2f} MB",
                f"{int(d['bytes']) / 1e6:.2f} MB",
                f"{float(d['seconds']) * 1000:.1f} ms",
            ]
        )
    y = b.table(y, [U - 278, 96, 96, 86], table, height=22, emph=(2, 8))
    y = b.note(
        y + 12,
        "Index for every region versus data used for the requested choices. Times sum per-book medians over three measured resident C++ scans. They exclude indexing, the neural encoder and finding the 32 regions.",
    )
    y = b.heading(y + 19, "A transfer limit we can check")
    y = b.par(
        y,
        "The primary method saves 243.13 MB after paying for its dictionary. It costs an extra 0.329 seconds of computation. Suppose each byte incurs an additional serial transfer charge, without any overhead for requesting it.",
    )
    y = b.two(
        y + 15,
        (
            "Below 740 MB/s",
            "The saving on transfers outweighs the extra computation. The paired 95% interval for this threshold is 717 to 763 MB/s.",
        ),
        (
            "Below 192 MB/s",
            "The idealized total time would fall by a factor of two. This threshold assumes that every saved logical byte avoids a real transfer.",
        ),
    )
    y = b.callout(
        y + 12,
        "Where the result applies",
        "We measured neither a remote service nor storage traffic. The 3.20× ratio [3.17, 3.22] applies to inspected values. Complete bank storage fell by 8.6%. Earlier evidence did not establish that these extra directions improve the final quotations.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "willow_summary.csv   /   10,000 paired book resamples   /   Decimal MB   /   Theory 841"
    )


def end_to_end(b):
    y = b.section(
        "bits_live",
        TOPIC + "04",
        "How much of the faster search survived?",
        "The two-round reader still delivered exactly the same evidence after we sped up the work around the networks. All 60 books improved. The effect on the whole service was smaller.",
    )
    y = b.heading(y, "From question encoding through text delivery")
    x = L + 85
    w = U - 160
    for j, (name, host, neural) in enumerate(
        (("Previous", 10.4658, 16.0121), ("Optimized", 2.72927, 15.9696))
    ):
        h = y + 7 + j * 34
        b.label(L, h + 13, name, 9.4, BOLD, INK)
        for offset, n, tint in ((0, host, TEAL), (host, neural, RUST)):
            b.box(x + w * offset / 27, h, w * n / 27, 19, tint)
            b.label(
                x + w * (offset + 0.5 * n) / 27, h + 13, f"{n:.2f}", 8.7, BOLD, "#FFFFFF", "center"
            )
        b.label(R, h + 13, f"{host + neural:.2f} s", 10, BOLD, INK, "right")
    y = b.note(
        y + 84,
        "Green is the work around the models. Rust includes preparing and running both networks. Times cover 1,800 questions on 60 prepared books, with three nested excerpts per question.",
    )
    y = b.heading(y + 18, "Keep the observations and the delivered text fixed")
    table = [["Two rounds", "Previous", "New", "Ratio", "95% range"]]
    for label, key in (
        ("Find regions", "search"),
        ("Rank regions", "rank"),
        ("Resolve phrases", "resolve"),
        ("All host work", "host"),
        ("Neural calls", "neural"),
        ("Whole delivery", "seconds"),
    ):
        d = row("spruce_live_matched", method="second_1_8_5", part=key)
        table.append(
            [
                label,
                *[f"{float(d[k]):.2f} s" for k in ("original", "compiled")],
                f"{float(d['ratio']):.2f}×",
                f"{float(d['ratio_low']):.2f} to {float(d['ratio_high']):.2f}",
            ]
        )
    y = b.table(y, [U - 333, 82, 72, 65, 114], table, height=23, emph=(4, 6))
    y = b.note(
        y + 12,
        "Host totals also include choosing the next batch and formatting the excerpts. Loading the prepared books took 8.22 seconds and is common to the services. Device setup and verification are separate.",
    )
    y = b.callout(
        y + 11,
        "What a software change can still save",
        "The network calls alone take 15.97 seconds. The 2× target against the fastest qualifying fixed reader is 10.17 seconds. Even if every operation around the networks were free, that path would miss the target by 5.80 seconds.",
    )
    b.stop(y)
    b.foot(
        "spruce_live_matched.csv   /   Identical purchases, scores, locations and grades   /   Theory 836"
    )


def new_price(b):
    y = b.section(
        "bits_policy",
        TOPIC + "05",
        "What was deciding twice worth?",
        "Apply the software improvement to every contender. The two-round rule bought more tokens than the rule that decides after each reply, but it needed 243 fewer batches.",
        2,
    )
    y = b.heading(y, "Every service sees the same 1,800 question positions")
    table = [["Reading rule", "Hits", "Joint tokens", "Batches", "Seconds"]]
    for key, label in (
        ("fixed0", "No call"),
        ("fixed1", "One read"),
        ("fixed2", "Two reads"),
        ("fixed3", "Three reads"),
        ("fixed4", "Four reads"),
        ("fixed7", "Seven reads"),
        ("next_1_8_6", "After each reply"),
        ("second_1_8_5", "Two rounds"),
    ):
        d = row("spruce_live_summary", method=key)
        table.append(
            [
                label,
                f"{int(d['hits']):,}",
                f"{int(d['tokens']):,}",
                d["batches"],
                f"{float(d['seconds']):.2f}",
            ]
        )
    y = b.table(y, [U - 335, 65, 107, 82, 81], table, height=22, emph=(4, 8))
    y = b.note(
        y + 13,
        "A hit is a complete marked phrase in one excerpt, giving 5,400 opportunities. The original quality requirement was 2,682. A stronger cutoff within 54 of the best observed fixed reader requires 2,692.",
    )
    y = b.heading(y + 17, "The question determines the comparison")
    y = b.par(
        y,
        "The two-round rule repaired 92 misses and lost 63 successes compared with three reads. At that fixed count the time ratio was 1.09× [1.05, 1.12]. Repeating the selection of the cheapest qualifying count inside each resample gave a wider range [0.78, 2.20].",
    )
    y = b.par(
        y + 7,
        "A random mixture of two and three reads could deliver an estimated 2,670.17 successes for the same time. Matching the two-round reader’s 2,713 would require 28.28 seconds. Meeting only the original quality floor would require 20.09 seconds.",
    )
    y = b.callout(
        y + 10,
        "Why the headline depends on the control",
        "The reader was 2.23× as fast as seven reads, the first qualifying count on validation. It was 1.38× as fast as four reads, the first passing the stronger test rule. At the original cutoff it was 1.09× as fast. The wider uncertainty prevents a reliable doubling claim.",
        warm=True,
    )
    b.stop(y)
    b.foot("spruce_live_summary.csv   /   spruce_live_limits.csv   /   spruce_live_mixtures.csv")

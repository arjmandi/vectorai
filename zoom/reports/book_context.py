"""What the contextual slope preserves and what serving a new request costs."""

from .layout import BOLD, GRAY, INK, MID, RUST, SLATE, TEAL, L, R, U, row, rows

TOPIC = "AY   /   One contextual pass     "
WINNER = "bekko_late.next_1_8_6"
TWO = "bekko_late.second_1_8_5"


def primitive(b):
    y = b.section(
        "once_word",
        TOPIC + "01",
        "Can one pass serve two scales?",
        "In “They sat on the bank and watched the river,” a contextual model can use the last word to help explain what “bank” means. A smaller excerpt can keep some of that context even if it ends at “bank.”",
        0,
    )
    y = b.heading(y, "One coordinate of an illustrative field")
    words = ["They", "sat", "on", "the", "bank", "and", "watched", "the", "river"]
    slopes = [0.1, 0.5, -0.2, 0.1, 1.4, -0.1, 0.4, -0.1, 0.9]
    x0 = L + 8
    w = (U - 16) / len(words)
    y0 = y + 101
    b.box(x0 + 3 * w, y - 2, 2 * w, 105, GRAY)
    b.line(x0, y0, R - 8, y0, SLATE, 0.7)
    a = 0
    points = [(x0, y0)]
    for i, (word, s) in enumerate(zip(words, slopes, strict=True)):
        x = x0 + (i + 0.5) * w
        color = TEAL if 3 <= i < 5 else MID
        b.label(x, y0 + 16, word, 9.3, BOLD, color, "center")
        b.label(x, y0 + 31, f"{s:+.1f}", 9.0, BOLD, color, "center")
        a += s
        points.append((x + w / 2, y0 - a * 29))
    b.polyline(points, TEAL, 1.8)
    for i, (x, h) in enumerate(points):
        b.dot(x, h, 3.0 if i in (3, 5) else 1.8, INK if i in (3, 5) else TEAL)
        if i in (3, 5):
            b.label(x, h - 9, "0.4" if i == 3 else "1.9", 9, BOLD, INK, "center")
    y = b.note(
        y0 + 51,
        "The line is an accumulated sum. The numbers below are slopes. The highlighted phrase contributes 1.9 minus 0.4, or 1.5. We use 384 coordinates. These invented numbers explain the calculation.",
    )
    y = b.two(
        y + 17,
        (
            "Writing",
            "For each word add its contextual token vectors. Use that result as a constant slope over the word. With starting value zero the unique continuous integral gives the vector sum between any two endpoints.",
        ),
        (
            "Reading",
            "Save normalized directions for passages and overlapping regions, then discard the token states. Encode each new question. A dot product ranks the stored directions. A later joint model can examine selected regions.",
        ),
    )
    y = b.callout(
        y + 13,
        "An exact limit on zoom",
        "If we stored only the total for “the bank,” a change to the first word could be canceled by the opposite change to the second. More numerical steps cannot reconstruct that missing boundary. We keep the original text to deliver exact words.",
        warm=True,
    )
    y = b.note(
        y + 22,
        "Overlong passages are split. Context stops at the split. Local sums exclude special tokens. The whole passage uses a weighted average of block directions including their boundary tokens.",
    )
    b.stop(y)
    b.foot("THEORY, sections 825 to 827   /   src/pool.py   /   Late chunking, arXiv 2409.04701")


def memories(b):
    y = b.section(
        "once_rank",
        TOPIC + "02",
        "Where should we cut?",
        "Two encoders saw the same 60 books. Each could encode both passage and region separately, encode the passage and integrate its regions, or encode the regions first and combine their directions.",
    )
    y = b.heading(y, "The first result changes with the encoder")
    data = [["Encoder and order", "Input, M", "Time, s", "Top 1", "Top 5", "Top 20"]]
    for net, title in (("micro", "BGE micro"), ("bekko", "Bekko")):
        rec = [r for r in rows("pool_write") if r["split"] == "test" and r["model"] == net]
        for kind, name, parts in (
            ("separate", "separate", ("child", "passage")),
            ("late", "passage first", ("passage",)),
            ("local", "regions first", ("child",)),
        ):
            work = sum(int(r[k + "_pieces"]) for r in rec for k in parts)
            seconds = sum(float(r[kind]) for r in rec)
            hits = [
                int(row("pool_retrieval", split="test", method=net + "_" + kind, k=n)["hits"])
                for n in (1, 5, 20)
            ]
            data.append(
                [
                    title + ", " + name,
                    f"{work / 1e6:.2f}",
                    f"{seconds:.2f}",
                    *[f"{a:,}" for a in hits],
                ]
            )
    y = b.table(y, [U - 298, 66, 64, 55, 55, 58], data, emph=(2, 5), height=24, pt=9.25)
    y = b.note(
        y + 15,
        "Model input in millions of tokens. Preparation times add the required measured components from the same run. Counts are questions with a complete matching phrase in any of the first listed passages. All six searches include the same lexical and position signals.",
    )
    y = b.two(
        y + 20,
        (
            "Bekko",
            "Encoding the passage first took 45% of the two-pass input. It gained 35 first hits and lost 34. The net difference was +0.06 points with a 95% interval of -0.95 to +1.11.",
        ),
        (
            "BGE micro",
            "The same change lost 39 net first hits, or -2.17 points with an interval of -3.56 to -0.83. Here the better one-pass method assembled a passage from smaller directions.",
        ),
    )
    y = b.callout(
        y + 16,
        "What each memory costs",
        "Each version retains 118,687 vectors of 384 half-precision numbers, or 91.15 MB in total. The savings are in preparing those directions. Full text, word positions, a lexical index and shared weights are separate.",
    )
    y = b.note(
        y + 20,
        "On these same questions, the earlier BGE search found 1,125 first hits and simple passage-level BM25 found 1,004. Several additional neural readers reached 1,215. That last result includes work beyond ranking a stored book.",
    )
    b.stop(y)
    b.foot(
        "pool_retrieval.csv   /   pool_differences.csv   /   pool_write.csv   /   1,800 questions"
    )


def paired(b):
    y = b.section(
        "once_position",
        TOPIC + "03",
        "What did the field itself add?",
        "Keep Bekko, both scales and the same questions fixed. Add one signal to the four existing ranks. The signal rewards locations where several informative terms occur nearby.",
    )
    y = b.heading(y, "Questions changed by the position field")
    a = L + 85
    z = a + (U - 195) * 0.355
    b.label(z - 10, y + 6, "Earlier win lost", 8.7, BOLD, RUST, "right")
    b.label(z + 10, y + 6, "Earlier miss recovered", 8.7, BOLD, TEAL)
    b.label(R, y + 6, "Net", 8.7, BOLD, MID, "right")
    y += 18
    step = (U - 196) / 136
    b.line(z, y - 5, z, y + 132, SLATE, 0.7)
    for i, n in enumerate((1, 2, 5, 10, 20)):
        r = row(
            "pool_differences", split="test", method="bekko_late", control="bekko_late.without", k=n
        )
        g, d = int(r["gained"]), int(r["lost"])
        h = y + 27 * i
        b.label(L, h + 11, f"First {n}" if n > 1 else "First result", 9.6, BOLD, INK)
        b.box(z - step * d, h, step * d, 13, RUST)
        b.box(z, h, step * g, 13, TEAL)
        b.label(z - step * d - 6, h + 10, str(d), 9, BOLD, RUST, "right")
        b.label(z + step * g + 6, h + 10, str(g), 9, BOLD, TEAL)
        b.label(R, h + 11, f"{g - d:+d}", 10.2, BOLD, INK, "right")
    y = b.note(
        y + 152,
        "Paired changes out of 1,800 questions at each cutoff. The same question can appear in more than one row. Each row compares two rankings at a fixed reading budget.",
    )
    y = b.heading(
        y + 19,
        "The strongest gain comes before the first read",
        "The first passage contained a full quotation 1,132 times with the field and 1,092 without it. The gain was +2.22 percentage points [1.11, 3.39]. With twenty chances the gain was +0.39 points [0.06, 0.83].",
    )
    y = b.callout(
        y + 13,
        "The search problem changes with scale",
        "Only 1,501 questions had any matching source passage. With twenty proposals we reached 1,467 of these. Yet only 714 first-choice regions contained a possible phrase midpoint. A good passage can still be a poor answer.",
    )
    y = b.par(
        y + 16,
        "The neural model supplies contextual vectors. The extra signal is an analytically evaluated distance field. The experiment isolates the value of term positions, with no graphical rendering.",
    )
    b.stop(y)
    b.foot("pool_differences.csv   /   pool_coverage.csv   /   10,000 paired book resamples")


def adaptive(b):
    y = b.section(
        "once_views",
        TOPIC + "04",
        "A test with 560 fixed alternatives",
        "On validation, seven fixed reads per question and the adaptive rule both reached 700 complete matches. The adaptive rule used 1,152 reads against 3,360. The gap changed on the 60 evaluation books.",
    )
    y = b.heading(y, "One-pass Bekko on 5,400 excerpts")
    table = [["Regions inspected", "48", "112", "224", "All hits", "Input"]]
    for k, t in (
        ("fixed0", "None"),
        ("fixed2", "Two"),
        ("fixed3", "Three"),
        ("fixed4", "Four"),
        ("fixed7", "Seven"),
        ("fixed32", "All 32"),
        ("second_1_8_5", "Two rounds"),
        ("next_1_8_6", "Check each read"),
    ):
        d = row("pool_summary", mode="bekko_late", method=k)
        table.append([t, *[f"{int(d[s]):,}" for s in ("short", "mid", "long", "hits", "tokens")]])
    y = b.table(y, [U - 330, 54, 54, 62, 70, 90], table, emph=(3, 8), height=21.5)
    y = b.note(
        y + 14,
        "Each answer has nested views of 48, 112 and 224 words. Input counts charge readers that see both question and region. Device time, preparation and storage enter later.",
    )
    y = b.heading(y + 19, "The comparison depends on what must be preserved")
    d = row("pool_prices", primary=1)
    items = [["Minimum total", "Best fixed", "Best mixture", "Ratio", "95% interval"]]
    for goal, first, mixed, key in (
        ("2,682", d["lowest"], d["mixed"], "mix_ratio"),
        ("2,699", d["strict_lowest"], d["strict_mixed"], "strict_ratio"),
        ("2,717", 1402005, 1245993, "equal"),
    ):
        items.append(
            [
                goal,
                f"{int(first):,}",
                f"{float(mixed):,.0f}",
                f"{float(d[key]):.2f}×",
                f"{float(d[key + '_low']):.2f} to {float(d[key + '_high']):.2f}",
            ]
        )
    y = b.table(y, [U - 364, 90, 94, 68, 112], items, height=21.5, emph=(1,))
    y = b.note(
        y + 14,
        "Divide the least input of a fixed mixture by 679,227 adaptive tokens. The targets allow a one-point gap from the original reader, a one-point gap from the best fixed score, or require the full adaptive score. The last interval omits 25 draws with no feasible match.",
    )
    y = b.par(
        y + 15,
        "At equal input the adaptive gain was +0.72 points [-0.29, 1.36]. Checking each read also requires more rounds. We timed those rounds next.",
    )
    b.stop(y)
    b.foot(
        "pool_summary.csv   /   pool_prices.csv   /   pool_mixtures.csv   /   Offline comparison"
    )


def charged(b):
    y = b.section(
        "once_live",
        TOPIC + "05",
        "A fourfold gain on new books",
        "Preparing 60 books and delivering the first 30 answers per book took 125.47 seconds with the chosen one-pass method and 501.88 with the previous two-round service. On prepared books those same readers nearly tied.",
    )
    y = b.heading(y, "Total seconds across the 60 books")
    data = [["Service", "Hits", "Build", "Ready", "New"]]
    for k, t in (
        ("dense.fixed32", "Original BGE, all 32"),
        ("dense.second_1_8_5", "Original BGE, two rounds"),
        ("micro_late.second_1_8_5", "Micro, two rounds"),
        ("bekko_late.fixed3", "Bekko, three reads"),
        ("bekko_late.fixed4", "Bekko, four reads"),
        ("bekko_late.fixed7", "Bekko, seven reads"),
        (TWO, "Bekko, two rounds"),
        (WINNER, "Bekko, check after each"),
    ):
        d = row("pool_live_summary", method=k)
        start = row("pool_live_writers", mode=k.split(".")[0])
        data.append(
            [
                t,
                f"{int(d['hits']):,}",
                f"{float(start['setup']):.2f}",
                f"{float(d['seconds']):.2f}",
                f"{float(d['new']):.2f}",
            ]
        )
    y = b.table(y, [U - 260, 53, 69, 69, 69], data, emph=(2, 4, 8), height=22.5)
    y = b.note(
        y + 15,
        "Build includes parsing, word coordinates, lexical search data, punctuation and neural encoding. New includes that cost and delivery. A hit means the whole supporting phrase was present in one of 5,400 excerpts. We used the passage-first versions of both small encoders here.",
    )
    y = b.two(
        y + 19,
        (
            "Compared with the old service",
            "A 4.00× time ratio [3.85, 4.12] came with 165 newly successful excerpts and 176 new misses. The quality gap of -0.20 points [-1.11, 0.69] leaves a loss above one point possible.",
        ),
        (
            "Compared with three reads",
            "Using the same memory, the adaptive reader gained 88 hits and lost 55. The 33 extra hits represent +0.61 points [0.04, 1.19]. The time saved was only 0.60 seconds for all 1,800 questions.",
        ),
    )
    y = b.callout(
        y + 15,
        "The fastest service depends on the quality requirement",
        "Requiring 2,682 hits admitted three fixed reads. Requiring 2,692 to stay close to the best fixed score as well favored four on prepared books. The adaptive speed ratio then rose from 1.02× to 1.21×.",
    )
    b.stop(y)
    b.foot(
        "pool_live_summary.csv   /   pool_live_limits.csv   /   54,000 requests across 30 services"
    )


def reuse(b):
    y = b.section(
        "once_reuse",
        TOPIC + "06",
        "How much does reuse buy?",
        "For each batch of 30 questions per book, add the measured cost of serving one more batch. Hold the book and its quality fixed. This projects later batches from the cost of the first one.",
    )
    y = b.heading(y, "Competitor time divided by time for the one-pass reader")
    x0 = L + 35
    w = U - 50
    y0 = y + 168

    def x(j):
        return x0 + w * j / 8

    for v in (1, 2, 3, 4):
        h = y0 - (v - 0.8) * 47
        b.label(x0 - 10, h + 3, f"{v}×", 9, BOLD, SLATE, "right")
        b.line(x0, h, x0 + w, h, RUST if v == 2 else GRAY, 0.75, dash=[3, 3] if v == 2 else None)
    for group, color in (("prior", TEAL), ("fastest", SLATE)):
        points = []
        for i in range(9):
            count = 2**i
            if count in (32, 128):
                a = row("pool_live_summary", method=WINNER)
                c = row(
                    "pool_live_summary",
                    method="dense.second_1_8_5" if group == "prior" else "bekko_late.fixed3",
                )
                r = (float(c["new"]) + (count - 1) * float(c["seconds"])) / (
                    float(a["new"]) + (count - 1) * float(a["seconds"])
                )
            else:
                r = float(
                    row("pool_live_reuse", method=WINNER, group=group, batches=count)["ratio"]
                )
            points.append((x(i), y0 - (r - 0.8) * 47))
        b.polyline(points, color, 1.9)
        for a, h in points:
            b.dot(a, h, 2.4, color)
    for i in range(9):
        b.label(x(i), y0 + 11, str(2**i), 9.2, BOLD, MID, "center")
    b.label(x0, y + 14, "Earlier two-round service", 9.1, BOLD, TEAL)
    b.label(x(0.35), y0 - 21, "Fastest eligible fixed service", 9.1, BOLD, SLATE)
    y = b.note(
        y0 + 32,
        "Batches per book, doubled at each tick. The benchmark measures one batch. Other points assume constant per-batch time. Ratios above the brown line exceed a doubling.",
    )
    y = b.heading(
        y + 17,
        "The older writer matters most on the first batch",
        "The BGE writer and common setup cost 473.67 seconds. The one-pass alternative needed 97.74. The gain falls from 4.00× at 30 questions per book to 2.02× at 300, then 1.95× at 330. With unlimited reuse it tends to 1.017×.",
    )
    y = b.callout(
        y + 12,
        "Against a competitor with the same writer",
        "For each fixed service, a doubling requires one linear inequality in reciprocal batch count. The intervals have no common point. Even with variable reuse, none of 10,000 resampled book sets gave a qualifying doubling.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "pool_live_reuse.csv   /   THEORY, section 828   /   Cost projection from one observed batch"
    )


def stage(b):
    y = b.section(
        "once_wait",
        TOPIC + "07",
        "Why fewer tokens took longer",
        "A decision after each paid reply can avoid a later call. A decision after the first reply can send every remaining request together. We repeated all neural calculations for each service.",
    )
    y = b.heading(y, "Same Bekko memory, three ways to serve a batch")
    methods = [WINNER, TWO, "bekko_late.fixed3"]
    head = [["For 1,800 questions", "After each", "Two rounds", "Fixed three"]]
    for key, label in (
        ("pairs", "Regions read"),
        ("tokens", "Input tokens"),
        ("padded", "With padding"),
        ("batches", "Neural batches"),
        ("encode", "Question encoding"),
        ("search", "Search"),
        ("issue", "Joint reader calls"),
        ("resolve", "Resolve phrases"),
        ("seconds", "Through delivery"),
    ):
        scale = key in ("pairs", "tokens", "padded", "batches")
        vals = [
            row("pool_live_" + ("summary" if scale else "components"), method=k)[key]
            for k in methods
        ]
        head.append([label, *[f"{int(v):,}" if scale else f"{float(v):.3f} s" for v in vals]])
    y = b.table(y, [U - 301, 97, 102, 102], head, height=22, emph=(2, 4, 9))
    y = b.note(
        y + 14,
        "Time through delivery also includes region scoring, the decision and formatting. The two-round rule made 298 more observations yet saved 243 device batches and 1.04 seconds. It had four fewer hits.",
    )
    y = b.callout(
        y + 13,
        "An assumption that failed in the audit",
        "The selected reader issued one extra call and skipped two earlier calls relative to replay. Two excerpts moved. Their grades stayed the same. We verified every paid position, the order in which it was inspected and its exact input cost.",
        warm=True,
    )
    y = b.par(
        y + 16,
        "Across all services, 26 of 54,000 request counts changed. Fresh batches can alter half-precision answers near a decision boundary. In every adaptive service, expanding all phrase distributions with the same observations reproduced the delivered answer.",
    )
    b.stop(y)
    b.foot(
        "pool_live_origin.csv   /   pool_live_components.csv   /   16,200 adaptive answers verified"
    )

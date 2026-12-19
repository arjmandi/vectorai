"""Library tests of differential retrieval and multi-resolution queries."""

from .charts import track
from .layout import (
    DARK,
    MID,
    MIST,
    MONO,
    SKY,
    SLATE,
    TEAL,
    L,
    U,
    row,
)


def dictionary(b):
    y = b.section(
        "dictionary",
        "G   /   Finding a passage in a library      01",
        "One equation for a whole book",
        "Put a vector for each paragraph in a row of a matrix D. Represent a new question by q. Start each paragraph at its similarity to that question, then let common directions fade.",
        0,
    )
    b.box(L, y, U, 70, MIST)
    b.label(L + 15, y + 20, "INITIAL SCORES", 8.5, MONO, SLATE)
    b.label(L + 15, y + 46, "s(0) = D q", 13.1, MONO, DARK)
    b.label(L + 167, y + 20, "GRADIENT FLOW", 8.5, MONO, SLATE)
    b.label(L + 167, y + 46, "ds/dt = -D Dᵀ s / a", 12.8, MONO, DARK)
    b.label(L + 350, y + 20, "SCALE a", 8.5, MONO, SLATE)
    b.par(y + 39, "Largest eigenvalue of Dᵀ D", L + 350, 131, 9.3, 12.9, color=MID)
    y = b.par(
        y + 94,
        "An exact solution acts on the question through the much smaller matrix Dᵀ D. Each eigenvector decays at its own rate. Multiplying by D returns one score per paragraph. Two sentences that begin with an identical word average still tie at every time.",
    )
    y = b.heading(y + 16, "Does fading repeated topics help?")
    y = b.par(
        y,
        "Give the title. Measure the share finding all marked evidence within the first 8 and 32 positions and within a 1,024-word prefix. The mean gives each task equal weight after averaging over 19 books.",
    )
    items = [["Reader", "First 8", "First 32", "1,024 words", "Mean"]]
    for key, tag in [
        ("raw_bm", "BM25"),
        ("raw_sse", "Static SSE v2"),
        ("raw_heat16", "Same table at time 16"),
        ("raw_heat256", "Same table at time 256"),
        ("direct", "Learned direct projections"),
        ("rich", "Add six field observations"),
        ("prior_guided", "Contextual reader"),
    ]:
        r = row("dictionary_test", method=key)
        items.append([tag] + [f"{100 * float(r[z]):.2f}%" for z in ("p8", "p32", "w1024", "three")])
    y = b.table(y + 2, [U - 302, 70, 72, 93, 67], items, emph=(6,), height=23)
    y = b.callout(
        y + 14,
        "The representation is more important than the observation time",
        "The selected field gained 0.22 points over the matched direct reader, with an interval of -0.24 to +0.67. Both start with the same 512 candidate paragraphs. For 19.50% of questions a complete answer was already out of reach.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/DICTIONARY.md   /   dictionary_test.csv   /   dictionary_test_diff.csv   /   Theory 154-155"
    )


def clock(b):
    y = b.section(
        "clock",
        "G   /   Finding a passage in a library      02",
        "A million observation times",
        "Search all 92,372 paragraphs of 20 books without a title. Change the time in the previous equation from 0 to 256. At each moment return the set of 32 highest scoring addresses.",
        1,
    )
    y = b.heading(y, "Use the places where the set can change")
    y = b.par(
        y,
        "Between two times, a cubic curve matches the endpoint values and slopes. A fourth-derivative bound encloses the score. Discard passages that cannot enter the top set anywhere in the interval. Split where a change is possible. Store just the start of each constant run.",
    )
    items = [["Times per query", "Full product", "Projection", "Line bound", "Cubic bound"]]
    for count in (17, 65, 257, 1025, 4097, 65537, 1048577):
        line = [f"{count:,}"]
        for key in ("full", "projected", "line", "cubic"):
            if key in ("full", "projected") and count > 4097:
                line.append("Untimed")
            else:
                r = row("clock_summary_library", observations=count, kind=key)
                line.append(f"{float(r['seconds']):.3f} s")
        items.append(line)
    y = b.table(y + 3, [U - 377, 95, 90, 94, 98], items, height=23, emph=(5, 7))
    y = b.note(
        y + 14,
        "Times total eight questions with the index ready. At 4,097 points the cubic was 21.18 times faster than direct projection and 1.08 times faster than the line. Including 15.77 seconds of setup reduces these ratios to 1.96 and 1.004.",
    )
    y = b.two(
        y + 15,
        (
            "What we checked",
            "All four procedures agreed at every time through 4,097. On the finest library grid there were no discrepancies in 1,712 direct checks. Above 4,097, direct verification was sampled.",
        ),
        (
            "What we represented",
            "The library has 8.53 billion possible paragraph interactions. A separate synthetic run represented 1,048,576 positions at 1,048,577 times. This defines 1.10 trillion possible observations per direction.",
        ),
    )
    y = b.par(
        y + 6,
        "Four synthetic directions took 1.06 seconds with the index ready. The method skipped most cells. It neither drew a trillion pixels nor stored a trillion numbers.",
        pt=9.6,
        leading=13.8,
        color=MID,
    )
    b.stop(y)
    b.foot(
        "evidence/CLOCK.md   /   clock_summary_library.csv   /   clock_summary_large.csv   /   Theory 162-164"
    )


def large(b):
    y = b.section(
        "large",
        "G   /   Finding a passage in a library      03",
        "What a larger field actually found",
        "There is a direct test of the idea that the right resolution will reveal the answer. Give an ideal selector every marked source in advance and let it choose the best time separately for each question.",
        0,
    )
    y = b.heading(y, "Complete evidence on 1,861 gradeable requests")
    y = track(
        b,
        y + 6,
        [
            ("Initial static score", 17.62, SLATE),
            ("Best of 1,025 times", 21.55, TEAL),
            ("Best of 1,048,577 times", 21.55, TEAL),
            ("BM25 with no answer key", 31.06, SKY),
            ("Learned library reader", 44.49, SKY),
        ],
        50,
        unit="%",
        wide=183,
    )
    y = b.note(
        y + 1,
        "All methods can return 32 passages. The ideal selector found all sources 401 times at both resolutions. BM25 did so 578 times. The trained reader changes the underlying representation.",
    )
    y = b.heading(y + 19, "The change we could compress")
    y = b.par(
        y,
        "Across all 1,953 requests the finest grid had just 58.76 constant runs per question on average. Writing every set of addresses would take 262.13 GB. Writing only the changes took 15.15 MB before file compression. This comparison excludes the book and its search index.",
    )
    y = b.two(
        y + 14,
        (
            "Try every view together",
            "Take the union of passages seen at any time. It contains 75.07 passages per question on average, with complete recovery of 22.14%. BM25 at the same individual lengths reaches 37.67%.",
        ),
        (
            "Keep time fixed and refine",
            "In a separate 160-question test with titles given, increasing Euler steps from 256 to 65,536 eliminated 47 disagreements with the exact reference. Complete recovery stayed at 13.25%.",
        ),
    )
    y = b.callout(
        y + 8,
        "What this rules out",
        "Here the missing facts could not be reached by choosing a finer grid along the same path. A new measurement, a new starting representation or a different equation could change the reachable answers.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "clock_relevance.csv   /   clock_streams.csv   /   clock_euler.csv   /   evidence/LIBRARY.md"
    )


def library(b):
    y = b.section(
        "library",
        "G   /   Finding a passage in a library      04",
        "When the title is unknown",
        "Treat the title as a decision. A reader predicts which books could contain the answer. Open more of them while an unseen book can still displace a selected passage.",
        1,
    )
    y = b.heading(y, "All marked paragraphs found, by number of passages allowed")
    items = [
        ["Reader", "8", "32", "128", "512"],
        ["BM25", "20.85%", "31.06%", "43.96%", "60.51%"],
        ["BM25 and BGE fusion", "25.85%", "38.04%", "51.75%", "67.97%"],
        ["Search top book only", "30.04%", "40.68%", "57.44%", "74.10%"],
        ["Learned adaptive search", "32.51%", "44.49%", "61.69%", "79.64%"],
        ["Correct title supplied", "34.39%", "45.94%", "63.62%", "81.14%"],
    ]
    y = b.table(y, [U - 306, 75, 77, 77, 77], items, emph=(4,), height=24)
    y = b.note(
        y + 15,
        "Over 1,861 questions, the learned reader gained 6.45 points [5.15, 7.93] at 32 relative to rank fusion. Masking likely names cut title accuracy from 90.42% to 28.06% and complete recovery at 32 to 19.45%.",
    )
    y = b.heading(y + 19, "How many times should the model read a question?")
    y = b.par(
        y,
        "The earlier contextual reader encoded each new question with and without a search instruction. We trained a model to predict the second vector. A simpler approach reused the first one unchanged. This table measures a separate live trial of 1,953 requests.",
    )
    items = [
        ["Encoding", "First 8", "First 32", "Ready s", "With setup s"],
        ["Two separate", "32.46%", "44.06%", "32.01", "1,063.37"],
        ["One plus regression", "32.29%", "44.22%", "26.35", "1,057.74"],
        ["One reused", "32.13%", "44.06%", "16.20", "1,047.56"],
    ]
    y = b.table(y + 4, [U - 328, 77, 80, 74, 97], items, emph=(3,), height=23)
    y = b.callout(
        y + 13,
        "Warm and cold costs point to different decisions",
        "Reusing the question almost halved the search bill once the index was ready. It saved under 2% including setup. For a frequently replaced collection, reduce the writing cost first.",
    )
    b.stop(y)
    b.foot(
        "evidence/LIBRARY.md   /   evidence/ADAPTER.md   /   library_test_masked_quality.csv   /   20 books"
    )


def clue(b):
    y = b.section(
        "clue",
        "G   /   Finding a passage in a library      05",
        "Two clues, one scene",
        "Does a question ask about two ideas that must occur together? Give two halves of the question credit for matching distinct regions in the same scene. Average across uncertain scene boundaries.",
        0,
    )
    y = b.two(
        y,
        (
            "Estimate a shared event",
            "For each half, take its strongest match anywhere in a possible scene. The weaker of these two scores measures whether both clues have support. Subtract the best value achievable in a single region.",
        ),
        (
            "Fix a rounding problem",
            "Subtracting nearly equal values sometimes gave a negative answer. A trained split was close to zero. We derived a sum of nonnegative terms by counting thresholds where both clues occur but never together in one region.",
        ),
    )
    y = b.heading(y + 15, "How often did numerical error change the selected set?")
    items = [["Steps per region", "Old scores", "New scores", "Old sets", "New sets"]]
    for count in (2, 16, 256, 4096, 1048576, 2**48):
        rs = [
            row("clue_stable", method="forward", grid=count, model=m)
            for m in ("original", "positive")
        ]
        items.append([f"{count:,}"] + [f"{int(r[k]):,}" for k in ("changed", "sets32") for r in rs])
    y = b.table(y + 1, [U - 352, 91, 97, 82, 82], items, height=23, emph=(5, 6))
    y = b.note(
        y + 15,
        "Changes relative to each formula at exact survival over 1,794,048 proposals and 1,953 questions. We evaluated powers of a repeated integration step in closed form. The last row is a numerical limit test.",
    )
    y = b.par(
        y + 15,
        "Separately, a direct stress test supplied 1,048,576 regions. Sweeping the thresholds took 1.15 seconds for alternating clues and 4.18 seconds for random matches.",
    )
    y = b.callout(
        y + 6,
        "Solving the numerical issue did not fix the retrieval issue",
        "Complete recovery at 32 held at 43.47%. Fixed regional groups reached 44.06%. A simple split down the middle of a question may miss its actual semantic roles.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/CLUES.md   /   clue_stable.csv   /   clue_stable_stress.csv   /   Theory 187-188"
    )


def origin(b):
    y = b.section(
        "origin",
        "G   /   Finding a passage in a library      06",
        "Ask where the first fact leads",
        "Imagine one passage starting a chain of evidence. A later passage could begin its own chain, or supply the missing part of an earlier one. Estimate those possibilities separately.",
        1,
    )
    y = b.heading(y, "When can we skip an expensive conditional prediction?")
    y = b.par(
        y,
        "If a passage could be the first supporting fact, estimate the chance that another belongs with it. Until we calculate each pair, the remaining mass of possible starts bounds how far that second score could move. Compute a pair only when it can affect a view.",
    )
    y = b.par(
        y + 3,
        "On 1,953 book requests with titles given, begin with a fixed set of 512 proposals. Return seven views per request, including locked 256-, 512-, 1,024- and 1,536-word excerpts. Every one of the 13,671 sparse views matched the corresponding complete scoring method.",
    )
    items = [
        ["After initial search", "Pairs evaluated", "Ready s", "With setup s", "At 32"],
        ["Unchanged ranking", "0", "0.26", "4.49", "49.76%"],
        ["Independent predictor", "0", "1.69", "5.92", "50.30%"],
        ["16 starts, full", "15,733,368", "25.10", "29.33", "50.40%"],
        ["16 starts, selective", "2,468,351", "7.23", "11.45", "50.40%"],
        ["512 starts, full", "255,483,648", "357.20", "361.42", "50.40%"],
        ["512 starts, selective", "6,580,626", "13.77", "17.99", "50.40%"],
    ]
    y = b.table(y + 5, [U - 337, 106, 70, 92, 69], items, emph=(4, 6), height=24)
    y = b.note(
        y + 14,
        "The times cover conditional ranking and forming the quotations. Setup is incremental. Neither column charges the earlier search shared by the compared readers. At 32 is complete evidence.",
    )
    y = b.callout(
        y + 8,
        "A large acceleration of a step the simpler reader can omit",
        "With 512 starts the selective rule removed 97.42% of pair predictions and ran 25.94 times faster. The unchanged order was within one percentage point and much cheaper. For this workload it remains an essential competitor.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/PIVOT.md   /   evidence/ORIGIN.md   /   origin_live_test.csv   /   19 aligned titles"
    )

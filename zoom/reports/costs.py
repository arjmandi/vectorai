"""The measured cost of repeated questions, controls and budget allocation."""

from .charts import interval_plot, track
from .layout import RUST, SKY, SLATE, TEAL, U, row


def service(b):
    y = b.section(
        "service",
        "02   /   Repeated inference",
        "When the baseline can stop early",
        "Ten thousand new questions search the same 2,067 paragraphs. Each reply must quote the source and identify it. Charge for the index, retrieval, decisions, checks and decoding.",
    )
    y = b.heading(y, "Time for the full workload")
    entries = (
        ("Eight fixed checks", "fixed8", SLATE),
        ("Prior with bounded exit", "prior_0.0", SKY),
        ("Direct confidence exit", "direct_0.015", SLATE),
        ("Mixed exit", "mixed_0.015", TEAL),
        ("Faster joint exit", "joint_0.015", RUST),
    )
    data = [(tag, row("lens", method=key), c) for tag, key, c in entries]
    y = track(b, y + 5, [(tag, float(r["seconds"]), c) for tag, r, c in data], 285, wide=160)
    y = b.note(
        y + 1,
        "One interleaved trial of 34 policies on an M1 Pro. Model loading is shared. Each method pays for writing and opening its collection. Times measure batched throughput.",
    )
    items = [["Reader", "Checks / query", "Answer F1", "Source hit"]]
    for tag, a, _ in data:
        items.append(
            [
                tag,
                f"{float(a['reads']):.3f}",
                f"{100 * float(a['f1']):.2f}",
                f"{100 * float(a['hit']):.2f}%",
            ]
        )
    y = b.table(y + 7, [U - 265, 105, 78, 82], items, emph=(4,), height=24)
    y = b.two(
        y + 25,
        (
            "Against eight checks",
            "The mixed exit was 4.24× as fast. It gained 0.44 F1 points, with a paired 95% interval of 0.01 to 0.92. The joint exit missed the one-point F1 allowance by 0.00053 points.",
        ),
        (
            "Against the matched exit",
            "Both methods have access to the learned span locations. The time ratio was 1.001, with an interval of 0.985 to 1.017. The simpler exit also scored slightly higher on both measures.",
        ),
        pt=9.9,
        leading=14.1,
    )
    y = b.callout(
        y + 5,
        "The scaling test",
        "For setup W and per-query time t, method A halves B’s total bill only if N(tB - 2tA) ≥ 2WA - WB. When the left coefficient is nonpositive and the right side is positive, more traffic cannot make that happen.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "SQuAD 1.1 development pool   /   evidence/SERVICE.md section 1   /   lens.csv and lens_diff.csv"
    )


def bookcost(b):
    y = b.section(
        "bookcost",
        "02   /   Who pays for the index?",
        "A cheaper lookup can move the cost",
        "A book may be read only a few times. On 20 novels, even a perfect rule for skipping unnecessary checks faces the cost of writing representations for every passage.",
    )
    y = b.heading(y, "A complete price slider, one request at a time")
    items = [
        ["Version of the same search", "Build", "Search", "Total", "Found all"],
        ["All bounded scores", "1,620.74", "111.10", "1,731.84", "38.01%"],
        ["Fewest observations", "1,620.74", "92.33", "1,713.07", "38.01%"],
        ["Certified groups of 64", "1,620.74", "81.99", "1,702.73", "38.01%"],
        ["Fixed 96 plus guides", "1,620.74", "76.33", "1,697.06", "38.26%"],
    ]
    y = b.table(y, [U - 276, 73, 61, 72, 70], items, emph=(3,), height=25)
    y = b.par(
        y + 19,
        "The certified schedule exactly reproduced every winning line and excerpt of the bounded scorer. Grouping checks made search 1.36× faster. The overall speedup was just 1.017×. A fixed shortlist was faster. It matched only 42.14% of ordered lists, yet achieved similar benchmark quality.",
    )
    y = b.heading(y + 11, "What if the index grows only when needed?")
    rows = [
        ["Separate cold-start trial", "Total s", "8 passages", "32 passages", "1,024 words"],
        ["Lexical search", "50.11", "31.35%", "41.36%", "32.27%"],
        ["BGE and ColBERT", "1,564.40", "38.26%", "48.91%", "39.50%"],
        ["ColBERT only", "867.25", "36.46%", "48.38%", "38.44%"],
        ["Build on demand at 256", "686.52", "36.46%", "48.38%", "38.44%"],
    ]
    y = b.table(y, [U - 319, 65, 78, 84, 92], rows, emph=(4,), height=25)
    y = b.note(
        y + 18,
        "Seconds for 1,953 requests. The second experiment weights eligible titles equally. The three right columns are complete evidence recovery at the specified output sizes.",
    )
    y = b.two(
        y + 12,
        (
            "Write less",
            "On-demand compilation covered 45,511 of 92,372 paragraphs. Readers favored longer passages, so 78% of all token vectors still had to be built.",
        ),
        (
            "Compare like workloads",
            "This saved a factor of 1.26 against one encoder. The 2.28× ratio against both encoders cost 1.80 points at eight passages, outside the tolerance.",
        ),
        pt=9.95,
        leading=14.2,
    )
    b.stop(y)
    b.foot(
        "NovelHopQA   /   evidence/PRICE.md sections 7 and 8   /   price_live_test.csv and build_live_test.csv"
    )


def allowance(b):
    y = b.section(
        "allowance",
        "03   /   Adaptive computation",
        "Spend the next check where it helps",
        "Two equally short questions need different amounts of work. One may have a clear location. The other may need several passages before a reader can identify the right source.",
        2,
    )
    y = b.par(
        y,
        "In each batch of up to 128 questions, the reader can accept a location or pay for a window around it. The allocation rule maximizes total predicted gain under a fixed allowance of 96 verifier tokens per question on average. Unused tokens can go to another question.",
    )
    rows = [
        ["Policy", "Tokens", "F1", "Source hit", "Late hit"],
        ["No pooling, two forecasts", "77.66", "80.28", "87.65%", "41.82%"],
        ["Best fixed mixture", "95.99", "80.91", "87.64%", "41.82%"],
        ["Low confidence first", "95.81", "81.26", "87.65%", "42.05%"],
        ["Share with one forecast", "95.99", "82.75", "89.35%", "50.00%"],
        ["Share with two forecasts", "95.99", "83.28", "89.45%", "52.27%"],
        ["Eight full reads", "1,492.61", "83.44", "88.23%", "55.23%"],
    ]
    y = b.table(y + 8, [U - 263, 68, 51, 77, 67], rows, emph=(5,), height=24)
    y = b.note(
        y + 17,
        "All 10,570 questions. Late hit covers the 440 cases whose source started in positions four to eight. This replay charges the purchased input, before padding. It does not time the rest of the system.",
    )
    y = b.heading(y + 14, "Answer F1 advantage of sharing with two forecasts")
    y = interval_plot(
        b,
        y + 9,
        [
            ("Over fixed mixture", 2.37, 1.85, 2.85),
            ("Over low confidence", 2.02, 1.56, 2.44),
            ("Over eight full reads", -0.16, -0.77, 0.50),
        ],
    )
    y = b.par(
        y + 8,
        "The fixed mixture was chosen with hindsight from the tested fixed choices at the same mean work. The intervals resample complete articles. This is a strong control for assigning the budget, even though no policy could know the ideal mix ahead of time.",
    )
    y = b.callout(
        y + 3,
        "8.50× fewer verifications",
        "The adaptive policy averaged 0.941 checks. It skipped checks entirely on 22.33% of questions. Source hit rose 1.22 points relative to eight reads. The average obscures a loss of 2.95 points on late evidence.",
    )
    b.stop(y)
    b.foot(
        "SQuAD 1.1   /   evidence/ADAPTIVE.md   /   Decision replay with a mean cap of 96 and no batch overruns"
    )


def shift(b):
    y = b.section(
        "shift",
        "03   /   Failure under distribution shift",
        "Which questions get missed?",
        "A tempting wrong paragraph can make the reader confident too soon. The same allocation policy needs a larger budget when a distractor resembles the right answer.",
        2,
    )
    rows = [
        ["Mean allowance", "Ordinary F1", "Late hit", "Adversarial F1", "Late hit"],
        ["64", "81.62", "47.95%", "22.14", "15.81%"],
        ["96", "83.28", "52.27%", "23.30", "18.38%"],
        ["128", "84.01", "53.86%", "24.21", "20.94%"],
        ["160", "84.42", "56.59%", "24.95", "23.50%"],
        ["256", "84.57", "60.00%", "26.08", "23.08%"],
        ["Eight full reads", "83.44", "55.23%", "24.98", "22.22%"],
    ]
    y = b.table(y, [U - 333, 88, 70, 102, 73], rows, emph=(2, 4), height=24)
    y = b.note(
        y + 18,
        "Replay on 10,570 ordinary questions and a separate 3,000-question stress test. The late subsets contain 440 and 234 questions. Each pair of columns uses that panel’s own reference answers.",
    )
    y = b.heading(y + 12, "What changed in a live queue?")
    entries = [
        ("Eight full checks", 302.62, SLATE),
        ("Earlier mixed exit", 71.28, SLATE),
        ("Two forecasts at 96", 52.89, SKY),
        ("One forecast at 128", 49.34, TEAL),
        ("One forecast at 96", 42.78, TEAL),
    ]
    y = track(b, y + 4, entries, 305, wide=160)
    y = b.par(
        y,
        "A single forecast at 128 reached 83.71 F1 and 89.76% source hit. At 96 it took 42.78 seconds for 10,000 questions and reached 82.73 F1. The second forecast improved quality but also cost time. All totals include the collection write and reopen.",
    )
    y = b.callout(
        y + 6,
        "Does the extra solve earn its cost?",
        "At the same source weight, the distilled equilibrium trailed one learned interaction by 0.06 F1 points. The paired interval ran from -0.30 to +0.19. The evidence supports using the extra signal. A need for many integration steps remains unproven.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/ADAPTIVE.md and SERVICE.md section 5   /   queue_live.csv and second_test_diff.csv"
    )


def pairs(b):
    y = b.section(
        "pairs",
        "03   /   Collecting two sources",
        "Two documents, one stopping decision",
        "A question can require both a person’s birthplace and the country containing it. A reader that exits after finding the person can miss the second link.",
        2,
    )
    y = b.heading(y, "Time to return both supporting titles")
    items = [
        ("Width-two Beam", 817.31, SLATE),
        ("Small confidence rule", 120.45, SKY),
        ("Strict joint reader", 96.08, SKY),
        ("Score gap at 0.10%", 67.51, SLATE),
        ("Calibrated at 0.10%", 62.78, TEAL),
    ]
    y = track(b, y + 6, items, 820, wide=161)
    y = b.note(
        y + 2,
        "768 HotpotQA requests, supplied candidate passages. The time includes model loads. A percentage on the gate describes its calibration setting. A new question carries no per-question guarantee.",
    )
    y = b.two(
        y + 15,
        (
            "Against a released retriever",
            "The calibrated policy found 752 pairs. Width-two Beam found 748. The time ratio was 13.02×, with a 95% interval from 10.91 to 16.01.",
        ),
        (
            "Against a simple score gap",
            "The gap rule also found 752 pairs. The calibrated policy gained 1.08× [1.02, 1.17]. At a looser setting the simple rule finished first.",
        ),
        pt=10.05,
        leading=14.5,
    )
    y = b.heading(y + 13, "Do the choices transfer to a different dataset?")
    rows = [
        ["Unchanged reader", "Correct pairs", "Accuracy"],
        ["Width-two Beam", "643 / 1,252", "51.36%"],
        ["Strict joint reader", "734 / 1,252", "58.63%"],
        ["Simple gap", "752 / 1,252", "60.06%"],
        ["Calibrated", "752 / 1,252", "60.06%"],
    ]
    y = b.table(y, [U - 204, 115, 89], rows, emph=(4,), height=24)
    y = b.par(
        y + 21,
        "On MuSiQue the calibrated policy gained 8.71 accuracy points over Beam. Against the score gap the paired interval was -0.48 to +0.48 points. This test transfers the decision rule to a new collection. It measures the supporting pair, leaving answer generation untested.",
    )
    b.stop(y)
    b.foot("HotpotQA and MuSiQue   /   evidence/SERVICE.md sections 3 and 4   /   ticket_live.csv")

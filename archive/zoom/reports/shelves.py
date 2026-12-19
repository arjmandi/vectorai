"""What makes a list of passages useful and how much one can shorten it."""

from .layout import (
    BOLD,
    GRAY,
    INK,
    LINE,
    MONO,
    RUST,
    SANS,
    SKY,
    SLATE,
    TEAL,
    WHITE,
    L,
    R,
    U,
    row,
    rows,
)

TOPIC = "X   /   How much of the book to show      "


def pct(v):
    return f"{float(v):.2%}"


def integer(v):
    return f"{int(float(v) + 0.5):,}"


def judgments(b):
    y = b.section(
        "judgments",
        TOPIC + "01",
        "Three good clues can still leave a gap",
        "Start with the three leading paragraphs. Suppose we could learn, without making a mistake, which of those three belong in the answer. Would that be enough to find the other evidence?",
        0,
    )
    y = b.heading(y, "What can a search of 512 places possibly recover?")
    y = b.par(
        y,
        "Among 509 requests for four passages, the initial shortlist lacked at least one source on 230. Another 243 had all four available but lost at least one in the first 32 chosen by the new model.",
    )
    y += 2
    x = L
    for v, label, color in (
        (36, "Found", TEAL),
        (243, "Lost when ranking", SKY),
        (230, "Outside the list", RUST),
    ):
        w = v * U / 509
        b.box(x, y, w, 26, color)
        b.label(x + w / 2, y + 17, str(v), 10.7, BOLD, WHITE, "center")
        b.label(x + w / 2, y + 41, label, 8.35, SANS, INK, "center")
        x += w
    y = b.heading(y + 74, "What did feedback actually change?")
    y = b.par(
        y,
        "The automatic reader predicts how likely each combination of three yes or no answers is. It averages the predicted benefit of including another paragraph over those eight possibilities. The perfect-feedback comparison uses the true combination.",
    )
    table = [["Selection at 32 passages", "All hits", "All four", "Four rate", "Coverage"]]
    for k, name in (
        ("start", "Initial order"),
        ("local", "Individual scores"),
        ("pairs", "Passage pairs"),
        ("blind", "Automatic mixture"),
        ("feedback", "Perfect feedback"),
        ("original", "Original, free to reorder"),
    ):
        a, c = [row("rooted_test_quality", method=k, subset=s, depth=32) for s in ("all", "four")]
        table.append([name, a["count"], c["count"], pct(c["complete"]), pct(c["fraction"])])
    y = b.table(y + 2, [U - 292, 63, 64, 69, 96], table, height=22.5, emph=(4,))
    y = b.note(
        y + 14,
        "Hits require every marked paragraph. Counts include 1,953 requests in 20 editions. The last two columns weight 19 works equally. The final column gives the mean fraction of required sources found.",
    )
    y = b.callout(
        y + 9,
        "What this tells us about semantic zoom",
        "Learning the first three labels added four complete results in this comparison. It cannot admit any new candidate. To change the ceiling, we must let one clue lead us outside the shortlist.",
    )
    b.stop(y)
    b.foot("evidence/ROOTED.md   /   rooted_test_quality.csv   /   rooted_test_capacity.csv")


def trade(b):
    y = b.section(
        "shelfprice",
        TOPIC + "02",
        "What does skipping a review cost?",
        "A second reader gives three binary opinions. If its possible answers lead to two different last paragraphs, one extra place may be enough to show both. Then that review can wait, or even be skipped.",
        2,
    )
    y = b.heading(y, "Guarantee the reader keeps what a full review would show")
    y = b.par(
        y,
        "Give everyone 8, 16 and 32 places, with at most 1, 2 and 4 extras. At each step either show the union of possible choices or ask for one more opinion. The scheduler checks that every future response can fit, however unlikely it seems.",
    )
    y = b.par(
        y + 3,
        "Assume half of readers stop at 8, a quarter at 16 and a quarter at 32. We replayed actual second opinions and charged for each one used. The table gives expected totals for 1,953 requests.",
    )
    y = b.heading(y + 12, "If a token and a displayed word each cost one unit")
    table = [["Review policy", "Tokens", "Extra words", "Avoidable", "Total bill"]]
    for k, name in (
        ("all", "All three immediately"),
        ("unpriced", "Minimize reviews"),
        ("reduction", "Simple adaptive"),
        ("fixed", "Best fixed dates"),
        ("adaptive", "Price both together"),
        ("lower", "Hindsight bound"),
    ):
        a = row("tariff_costs", method=k, quote=1.0)
        table.append([name, *[integer(a[v]) for v in ("review", "extra", "avoidable", "total")]])
    y = b.table(y, [U - 314, 70, 83, 78, 83], table, height=23, emph=(5,), pt=9.15)
    y = b.note(
        y + 14,
        "The total includes the words even the full review would display. Rounded expected components can differ from the rounded total by one. The underlying search and model dispatch are excluded.",
    )
    y = b.two(
        y + 16,
        (
            "If we count only reviews",
            "The best fitted policy used 25.53% of all review tokens and preserved every reference passage. The simpler adaptive rule already used just 26.99%.",
        ),
        (
            "If we count the extra reading",
            "Even without a price for the underlying search, including words shrinks the 3.92× review advantage over full review to 1.09× for that same policy.",
        ),
    )
    cap = float(row("tariff_limit")["ceiling"])
    y = b.callout(
        y + 10,
        "A limit on smarter scheduling",
        f"Even perfect hindsight about the three replies cannot beat the simple rule by more than {cap:.3f}× at any nonnegative word price. We checked all 124,992 schedules for these requests. A different source list can change that bound.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/CARRY.md   /   evidence/TARIFF.md   /   tariff_costs.csv   /   THEORY.md §§503 to 509"
    )


def links(b):
    y = b.section(
        "linkedsearch",
        TOPIC + "03",
        "A paragraph can point beyond the list",
        "A common subject occurred in a median of 263 paragraphs in the training books. Requiring a second linking term narrowed the search to 15. The reader must guess which words connect passages without being told either term.",
        0,
    )
    y = b.heading(y, "Search from eight likely passages in both directions")
    y = b.par(
        y,
        "If we knew a passage mattered, how likely would the other be as a randomly chosen partner? With accurate forecasts, reversing this question tells us the ratio of their chances of being relevant. The field reconciles conflicting estimates. A simpler rule adds incoming support just once.",
    )
    y = b.heading(y + 10, "How often did the list contain all four sources?")
    series = rows("breadth_curves")
    left = L + 34
    right = R - 20
    top = y + 20

    def xy(x, p):
        return left + (right - left) * x / 512, top + 146 * (1 - p / 0.9)

    for i in range(0, 91, 30):
        x, z = xy(0, i / 100)
        b.label(x - 8, z + 3, str(i) + "%", 8.5, MONO, SLATE, "right")
        b.line(x, z, right, z, LINE)
    for i in (0, 128, 256, 384, 512):
        x, z = xy(i, 0)
        b.label(x, z + 14, str(i), 8.6, MONO, SLATE, "center")
    for k, text, color, offset in (
        ("paid", "Previous", SLATE, 0),
        ("refill", "Refill", RUST, 92),
        ("gradient", "Gradient", TEAL, 161),
    ):
        v = [
            xy(int(t["depth"]), float(t["complete"]))
            for t in series
            if t["subset"] == "four" and t["method"] == k
        ]
        if len(v) != 512:
            raise ValueError(k)
        b.polyline(v, color, 1.9)
        b.dot(*v[-1], 3.1, color)
        b.line(left + offset, y - 1, left + offset + 12, y - 1, color, 2)
        b.label(left + offset + 18, y + 2, text, 8.5, BOLD, color)
    b.label(right, y + 2, "Candidates retained", 8.65, SANS, SLATE, "right")
    y = b.note(
        top + 184,
        "The 480 four-source requests have known addresses in 19 works. Rates give each work equal weight. Refill uses the benchmark's length rule, replacing very short proposals with candidates from elsewhere.",
    )
    y = b.heading(y + 11, "What did the field itself add?")
    table = [["Rule", "Hits at 32", "Hits at 512", "Rate at 512", "All at 512"]]
    for k, title in (
        ("paid", "Previous"),
        ("refill", "Fill vacancies"),
        ("gradient", "Gradient"),
        ("incoming", "Add once"),
    ):
        a, c = [row("breadth_curves", subset="four", method=k, depth=d) for d in (32, 512)]
        v = row("breadth_curves", subset="primary", method=k, depth=512)
        table.append([title, a["hits"], c["hits"], pct(c["complete"]), pct(v["complete"])])
    y = b.table(y, [U - 328, 76, 80, 89, 83], table, height=22.5, emph=(3,))
    y = b.note(
        y + 14,
        "The final column includes all 1,861 gradeable requests. Better locations and the filter account for the large gain. Solving for equilibrium did not beat a single sum using those links. Neither method saved computation here.",
    )
    b.stop(y)
    b.foot(
        "evidence/RECIPROCAL.md   /   evidence/BREADTH.md   /   breadth_curves.csv   /   THEORY.md §§535 to 537"
    )


def extent(b):
    y = b.section(
        "extent",
        TOPIC + "04",
        "How far should each search go?",
        "Share one allowance among a group of questions about a novel. Can we send half as many passages to the next reader while preserving the original evidence?",
        2,
    )
    y = b.heading(y, "When the group averages 256 places per question")
    for subset, title, color in (
        ("one", "One source", SLATE),
        ("all", "All arrivals", SKY),
        ("four", "Four sources", TEAL),
    ):
        z = float(row("extent_costs", method="field", subset=subset, depth=256)["mean"])
        b.label(L, y + 7, title, 9.5, BOLD, color)
        left = L + 100
        w = U - 156
        b.box(left, y - 2, w, 10, GRAY)
        b.box(left, y - 2, w * z / 512, 10, color)
        b.label(R, y + 7, f"{z:.1f}", 10, BOLD, color, "right")
        y += 22
    y = b.note(
        y + 7,
        "The reader predicts where the last required passage will appear. It reserves eight places, smooths the estimated benefit over adjacent ranks and spends each group's remaining places where it expects the most benefit.",
    )
    y = b.heading(y + 14, "The first match to four original evidence measures")
    table = [["Reader", "Places", "Complete", "Coverage", "Four full", "Four covered"]]
    for k, title, d in (
        ("paid", "Old list", 512),
        ("incoming", "Uniform", 256),
        ("field", "Shared", 128),
        ("field", "Shared", 247),
        ("count", "Count rule", 240),
    ):
        a = row("extent_curves", method=k, depth=d)
        table.append(
            [title, str(d), *[pct(a[z]) for z in ("complete", "fraction", "four", "coverage")]]
        )
    y = b.table(y, [U - 391, 59, 80, 81, 73, 98], table, height=24, pt=9.3, emph=(4,))
    y = b.note(
        y + 14,
        "Complete requires all sources. Coverage is the mean fraction retrieved. The final columns give those two measures for four-source questions. The old list defines the target. Up to 32 requests share a budget.",
    )
    y = b.two(
        y + 15,
        (
            "How much space did we save?",
            "At 247 places we used less than half the original allowance. The best common mixture of nine fixed rankings needed 265.91. Against that stronger comparison we saved only 7.1%.",
        ),
        (
            "Does diffusion help?",
            "A simpler estimate based on how many passages were needed got there sooner. Removing diffusion took 245. The improvement in the list does not demonstrate a faster service.",
        ),
    )
    y = b.callout(
        y + 11,
        "A narrow margin",
        "The 247-place crossing cleared the coverage target by 0.015 percentage points on these books. Looking across every depth after grading makes that number exploratory. At equal average width harder questions gained at the expense of simpler ones.",
        warm=True,
    )
    b.stop(y)
    b.foot(
        "evidence/EXTENT.md   /   extent_curves.csv   /   extent_limits.csv   /   THEORY.md §§538 to 540"
    )


def record(b):
    y = b.section(
        "pastquestions",
        TOPIC + "05",
        "Do earlier questions help?",
        "In the training books, 771 of 3,186 distinct passages were used more than once. None appeared twice for questions requiring the same number of sources. A memory of earlier requests could help the next search.",
        1,
    )
    y = b.heading(y, "What would the book remember?")
    y = b.par(
        y,
        "For each passage we keep 16 numbers, one for each possible subset of the four source counts seen so far. Predictions assign greater weight to the more plausible combinations of counts and to the passages most likely to matter. It never learns whether a past answer was correct. We tested the recurrence against direct enumeration.",
    )
    y = b.par(
        y + 3,
        "With or without this history, 49 of 480 four-source questions had every marked source in the top 32. A reader allowed to look ahead at the entire batch achieved 50. The history added little.",
    )
    y = b.heading(y + 14, "Protecting the easiest questions")
    y = b.par(
        y,
        "In another test we gave everyone the first 96 places before sharing the rest of the budget. The protected version guarantees both the first 32 new candidates and the old reader's first 64 by that point.",
    )
    table = [["Schedule", "Mean places", "All complete", "One of one", "All four"]]
    for k, title, d in (
        ("paid", "Old reader", 512),
        ("incoming_reuse", "Earlier sharing", 256),
        ("online_reuse", "Change the ranking", 256),
        ("online_floor", "Guarantee 96", 256),
        ("online_protected", "Protect both openings", 256),
        ("single_protected", "Remove history", 256),
    ):
        a = row("flock_shelves", method=k, width=d)
        table.append([title, str(d), pct(a["complete"]), a["hits1"], a["hits4"]])
    y = b.table(y + 2, [U - 325, 85, 91, 80, 69], table, height=23.5, pt=9.3, emph=(5,))
    y = b.note(
        y + 14,
        "The last two columns count successes out of 459 and 480 respectively. Changing the ranking restored five one-source cases in total. The 96-place minimum restored another. Retaining both openings changed neither count at 256.",
    )
    y = b.callout(
        y + 10,
        "What would it cost to match five measures?",
        "Adding the single-source completion rate to the four earlier targets raised the cost. The protected reader reached all five within a point at 229 places, but needed 389 for an exact match or improvement on these data. It also used 64 paid reviews per question.",
    )
    b.stop(y)
    b.foot(
        "evidence/FLOCK.md   /   flock_views.csv   /   flock_shelves.csv   /   THEORY.md §§541 to 543"
    )

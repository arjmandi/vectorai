"""Actual device costs and policy agreement on new questions."""

from .layout import BOLD, MID, PALE, RUST, TEAL, WHITE, L, U

TOPIC = "AN   /   As requests arrive      "


def blocks(b):
    y = b.section(
        "request_blocks",
        TOPIC + "01",
        "What is the right speed comparison?",
        "In each reading session the user asks for four views. We ran 18 whole sessions in randomized order on an M1 Pro. One scheduler could see all four prompts before the first request.",
    )
    y = b.heading(y, "72 complete answers from the same model")
    y = b.table(
        y - 4,
        [171, 83, 66, 94, U - 414],
        [
            ["Method", "Positions", "Calls", "First token", "Complete"],
            ["Fresh", "91,159", "207", "362.17 s", "403.53 s"],
            ["Fresh with planned cuts", "91,159", "288", "362.36 s", "403.69 s"],
            ["Full blocks only", "61,463", "149", "251.55 s", "292.68 s"],
            ["Ordinary reuse", "42,313", "110", "180.51 s", "221.70 s"],
            ["Plan on a grid of 16", "42,759", "162", "177.77 s", "219.05 s"],
            ["Plan at any boundary", "42,313", "162", "181.87 s", "223.05 s"],
        ],
        emph=(5,),
        height=23,
    )
    y = b.note(
        y + 15,
        "Time totals begin after tokenization and model loading. Positions and calls count work on the prompt. All schedules generated the same 1,867 response tokens in total. Equality checks were timed separately from the service.",
    )
    y = b.heading(y + 17, "The same 219.05 seconds can sound very different")
    y += 15
    b.stat(L, y, "1.843×", "Versus fresh planned cuts", 150)
    b.stat(L + 172, y, "1.336×", "Versus fixed blocks", 150)
    b.stat(L + 344, y, "1.012×", "Versus ordinary reuse", 155, RUST)
    y = b.par(
        y + 56,
        "The plan checked ahead to avoid a short final call changing the arithmetic. Every paired run matched its fresh execution on the first scores and all 6.72 billion valid prompt cache entries. Ordinary reuse passed on this sample too.",
    )
    y = b.callout(
        y + 11,
        "What this rules out",
        "Planning the cuts saved substantial time compared with starting over. Its advantage against ordinary reuse was only 2.65 seconds across 72 answers. This single run cannot establish a dependable timing advantage at that scale.",
        warm=True,
    )
    b.stop(y)
    b.foot("STABLE-LIVE.md   /   stable_live_summary.csv   /   Greedy Qwen3 4B, 80-token limit")


def arriving(b):
    y = b.section(
        "request_arrival",
        TOPIC + "02",
        "Keep the last short block intact",
        "Without knowing the next request we can still reuse the shared beginning. The complication is that short model calls can give a slightly different numerical answer even on identical input.",
    )
    y = b.heading(y, "An example with 1,542 input positions")
    for title, chunks in [
        ("Fresh", (512, 512, 512, 6)),
        ("Ordinary", ("780 reused", 512, 250)),
        ("Protected", ("780 reused", 512, 244, 6)),
    ]:
        b.label(L, y + 16, title, 9.4, BOLD, MID)
        x = L + 87
        for value in chunks:
            w = 115 if isinstance(value, str) else 47 if value == 6 else 108
            fill = TEAL if isinstance(value, str) else RUST if value == 6 else PALE
            b.box(x, y, w, 23, fill, r=1)
            b.label(
                x + w / 2, y + 15, str(value), 9.2, BOLD, WHITE if fill != PALE else MID, "center"
            )
            x += w + 5
        y += 28
    y = b.note(
        y + 12,
        "Numbers count tokens. Box widths are illustrative. In the observed counterexample the last six cache positions changed when evaluated in a longer call. The generations first differed at token eight.",
    )
    y = b.heading(
        y + 16,
        "What can be proved",
        "Assume all calls of ten tokens or more agree at the same positions. Preserve short final calls, and reuse positions that were in long calls in both prompts. This gives a schedule that needs at most 18 extra tokens per later prompt compared with unrestricted reuse.",
    )
    y = b.table(
        y + 6,
        [199, 110, 82, U - 391],
        [
            ["684 sessions", "Positions", "Calls", "Charged total"],
            ["Full blocks", "2,313,373", "5,624", "2,673,309"],
            ["Plan all four prompts", "1,612,637", "6,156", "2,006,621"],
            ["Protect the last block", "1,597,400", "4,189", "1,865,496"],
            ["Unrestricted", "1,597,400", "4,150", "1,863,000"],
        ],
        emph=(3,),
        height=22,
    )
    y = b.note(
        y + 15, "The accounting example charges one unit per prompt position and 64 units per call."
    )
    y = b.callout(
        y + 11,
        "Why the first timing test missed the risk",
        "The new rule took 224.28 seconds against 224.15 for ordinary reuse and 406.89 from scratch. None of the 72 prompts in that trial needed protection. The critical test is the 39 requests whose positions changed arithmetic class.",
    )
    b.stop(y)
    b.foot("STABLE-ONLINE.md   /   STABLE-TAIL.md   /   THEORY sections 628 and 629")


def early(b):
    y = b.section(
        "request_early",
        TOPIC + "03",
        "Can the new words skip layers?",
        "A model reads a story once. For each new four-choice question, a smaller predictor looks at an intermediate state and forecasts which letter the full network will choose. We tested whether its recent change adds information.",
        2,
    )
    y = b.heading(y, "Matches with the full model out of 1,006 calibration requests")
    y = b.table(
        y - 5,
        [79, 83, 111, 121, U - 394],
        [
            ["Layer", "Raw", "Score history", "Current state", "With change"],
            ["20", "361", "359", "483", "482"],
            ["24", "400", "418", "800", "798"],
            ["28", "853", "961", "980", "980"],
            ["30", "940", "974", "987", "985"],
            ["32", "924", "978", "987", "989"],
            ["34", "959", "972", "988", "989"],
        ],
        emph=(3,),
        height=22,
    )
    y = b.note(
        y + 15,
        "Of 118 training stories, 48 supplied 804 fitting questions, 11 supplied 190 for selection and 59 supplied these calibration questions. The full model uses 36 layers. No human grades entered this comparison.",
    )
    y = b.heading(
        y + 18,
        "Why an early decision needs a limit",
        "Even at layer 34, the predictor using the recent change made 17 different choices. We can instead require a large enough lead, and charge for the actual number of early replies on a new story. The bound assumes exchangeable stories.",
    )
    y = b.par(
        y + 8,
        "With 59 calibration stories and 1% risk, the total allowance is 60 × 0.01, or 0.60 of a story. On 20 equally weighted requests, at most 12 could leave early even with no mistakes charged for calibration.",
    )
    y = b.callout(
        y + 9,
        "Count layers saved, then check the time",
        "On a training story with 18 questions, the raw forecast accepted ten early but saved just 42 layers. The change predictor accepted seven and saved 58. The latter took 11.55 seconds against 12.78 at full depth. Both exclude 32.50 seconds spent preparing the story.",
    )
    b.stop(y)
    b.foot("VELOCITY.md   /   THEORY sections 589 and 630   /   Calibration and a one-story trial")

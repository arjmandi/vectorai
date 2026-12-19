"""What a compact memory preserves when the next user asks a new question."""

from .layout import BOLD, INK, LINE, MID, MONO, RUST, SKY, TEAL, L, R, U, row

TOPIC = "AG   /   Writing attention memory      "


def pct(z):
    return f"{100 * float(z):.2f}%"


def positions(b):
    y = b.section(
        "prefix_positions",
        TOPIC + "02",
        "Where will the next question land?",
        "We tested a story memory on the first layer of a real language model. Moving the probes to likely question positions more than halved the error. Adding a derivative barely changed it.",
        1,
    )
    y = b.heading(y, "The equation that moves each probe")
    y = b.par(
        y,
        "In a rotary embedding, each pair of numbers turns with position. At every instant its derivative is perpendicular to it, with a known angular speed. The writer took the model’s own queries from 384 places in a story and rotated them to plausible positions just beyond the end. No test question was needed.",
    )
    y = b.heading(y + 10, "Keep 192 selected entries and 24 at the edges")
    items = [["What the writer used", "Output error", "Rate error"]]
    for k, label in (
        ("keydiff", "KeyDiff selection"),
        ("source_response", "Current positions, fitted responses"),
        ("repeat_response", "Second pass repeating the story, fitted responses"),
        ("repeat_future_pair", "Second pass, future positions, two nearby samples"),
        ("source_future_raw", "Future positions, selection alone"),
        ("source_future_response", "Future positions, fitted responses"),
        ("source_future_slope", "Future positions, responses and derivatives"),
        ("source_future_pair", "Future positions, two nearby samples"),
    ):
        d = row("orbit_gpu_pool", method=k)
        items.append([label, pct(d["response"]), pct(d["rate"])])
    y = b.table(y, [U - 175, 92, 83], items, emph=(4, 6), height=22, pt=9.35)
    y = b.note(
        y + 14,
        "First attention block of Qwen3-4B-Instruct-2507 with four-bit model weights. Each row covers 25,344 vectors at real question positions on 66 questions from four QuALITY training stories. Both errors divide the norm of the difference by the norm of the reference. Rate uses the change with position at fixed query content.",
    )
    y = b.heading(y + 14, "Can we also remove the separate weight at each entry?")
    y = b.par(
        y,
        "Adding a coordinate would let the reader carry a stored log weight inside the usual dot product. Keeping the original width requires giving up one direction. We chose the direction by minimizing squared error in centered logits, then changed the query and key together.",
    )
    y = b.callout(
        y + 8,
        "The comparison depends on what stayed fixed",
        "On identical values, shifting keys alone added 2.92% error versus the weighted memory. Changing both sides added 0.27% and won in all 32 story and head groups. Later layers and answer accuracy need a separate test.",
    )
    b.stop(y)
    b.foot(
        "ORBIT.md   /   orbit_gpu_pool.csv   /   THEORY.md §§569 to 572   /   GPU, training stories."
    )


def continuations(b):
    y = b.section(
        "prefix_future",
        TOPIC + "04",
        "A book and a question compete",
        "Even a perfect answer from the book alone can be wrong once the question enters. We can now compute the worst possible error for every split between the two.",
        0,
    )
    y = b.heading(y, "Start with a story that answers 1")
    y = b.par(
        y,
        "Suppose a compact copy gives the story four times its proper weight. The new words can answer anywhere from -1 to 1. The curve shows the greatest absolute error at each share the original model might give those words. All three memories have the same weight.",
    )
    colors = [RUST, TEAL, SKY]
    names = ["Preserve the story alone", "Minimize worst error", "Minimize mean squared error"]
    data = [row("seam_continuation", name=k) for k in ("original", "robust", "uniform")]
    a, d = L + 33, R - 8
    top = y + 29
    b.label(a, top - 8, "Worst absolute error at this share", 9.15, BOLD, INK)
    bottom = top + 142
    for frac in [0, 0.2, 0.4, 0.6]:
        yy = bottom - 142 * frac / 0.7
        b.label(a - 8, yy + 3, f"{frac:.1f}", 8.1, MONO, MID, "right")
        b.line(a, yy, d, yy, LINE, 0.55)
    for i, rec in enumerate(data):
        z = float(rec["vector"])
        points = []
        for j in range(251):
            s = j / 250
            h = 4 * (1 - s) / (4 * (1 - s) + s)
            delta = abs(h * z - (1 - s)) + abs(h - (1 - s))
            points.append((a + (d - a) * s, bottom - 142 * delta / 0.7))
        b.polyline(points, colors[i], 1.9)
    for j in range(5):
        b.label(a + (d - a) * j / 4, bottom + 15, f"{j * 25}%", 8.6, MONO, MID, "center")
    b.label(
        (a + d) / 2,
        bottom + 34,
        "Share of the original attention given to new words",
        9.25,
        BOLD,
        INK,
        "center",
    )
    y = bottom + 56
    items = [["Objective", "Stored", "Worst error", "Mean squared", "No new words"]]
    for label, d in zip(names, data, strict=True):
        items.append(
            [
                label,
                f"{float(d['vector']):.4f}",
                f"{float(d['high']):.4f}",
                f"{float(d['expected']):.4f}",
                f"{float(d['empty']):.4f}",
            ]
        )
    y = b.table(y, [U - 326, 58, 77, 93, 98], items, height=25, pt=9.2)
    for i, color in enumerate(colors):
        b.box(L, y - (3 - i) * 25, 3, 25, color)
    y = b.note(
        y + 14,
        "The last two columns give squared errors. The mean uses a uniform share and equally likely outside values of -1 and 1. Every worst error is bracketed within one millionth by rational polynomial tests. The curves are for the three displayed policies, using the stored values at six decimals.",
    )
    y = b.callout(
        y + 11,
        "Fitting an entire range costs one row per query",
        "Two integrals determine the best target and its regression weight. One fixed-size value fit can represent every possible new share in this model of the loss. Different users may have a very different distribution of shares.",
    )
    b.stop(y)
    b.foot(
        "SEAM.md   /   seam_continuation.csv   /   THEORY.md §§579 to 582   /   Analytic example."
    )


def capacity(b):
    y = b.section(
        "prefix_capacity",
        TOPIC + "06",
        "When the last entry matters",
        "Some fields need almost as many available answers as there are questions. Drawing them at finer resolution cannot restore a missing direction.",
        0,
    )
    y = b.heading(y, "An intentionally difficult example")
    y = b.par(
        y,
        "Start with 128 questions and as many distinct addresses. A question puts 99% of its attention on its own address, and spreads another 1% evenly over all 128. Each answer is a vector giving the share assigned to each address. Try rewriting this memory with fewer entries.",
    )
    y = b.two(
        y + 15,
        (
            "Keep some original keys",
            "Choose any positive rescaling of the saved keys. Minimize the largest error in the fraction of attention going to the book after any continuation.",
        ),
        (
            "Invent any keys and values",
            "Choose arbitrary new entries. Minimize the largest Euclidean error in the answer vector. No limit is placed on the size of the new values.",
        ),
    )
    items = [["Entries", "Minimum worst share error", "Minimum worst response error"]]
    for m in (1, 32, 64, 127, 128):
        d = row("seam_scale", panel="numeric", n=128, kept=m)
        items.append([str(m), f"{float(d['restricted']):.5f}", f"{float(d['unrestricted']):.5f}"])
    y = b.table(y + 6, [79, 192, U - 271], items, emph=(4,), height=24)
    y = b.note(
        y + 14,
        "These columns answer different questions. Nineteen actual small constructions through 128 addresses confirmed the formulas. The second construction can also match every query’s original total mass.",
    )
    y = b.heading(y + 13, "An exact limitation on answers made by mixing values")
    y = b.par(
        y,
        "A mixture of m fixed values lies in an affine space of at most m - 1 dimensions. The 128 requested answers form a regular simplex. Any smaller space misses some directions. We constructed a space that spreads this unavoidable error equally over all probes.",
    )
    y = b.callout(
        y + 9,
        "A million-address calculation",
        "With 1,048,576 addresses of this kind, a worst response error at most 0.01 requires 1,048,470 available entries. This is a formula, with no million-by-million matrix allocated.",
        warm=True,
    )
    y = b.note(
        y + 16,
        "The dimension here grows with the number of questions. Natural language can have far more structure in common. A short program can express this particular rule. The bound only applies to mixtures of stored values.",
    )
    b.stop(y)
    b.foot("SEAM-CHECK.md   /   seam_scale.csv   /   THEORY.md §583   /   Synthetic data.")


def angles(b):
    y = b.section(
        "prefix_angles",
        TOPIC + "03",
        "Can we tell two positions apart?",
        "Two implementations of the same experiment disagreed. On the CPU, the low-precision rotation of a fixed vector gave exactly the same output in 247 of 255 adjacent pairs.",
        1,
    )
    y = b.heading(y, "Repeat a query 256 times starting at position 7,132")
    y = b.par(
        y,
        "Each coordinate pair rotates at a different speed. With 16-bit bfloat numbers the spacing between representable positions here is 32. In our version of the CPU code, the data type affected both the frequencies and the positions. The GPU computed the angles in higher precision.",
    )
    items = [["Device", "Input type", "Real queries", "Real keys", "Repeated", "Same pairs"]]
    for device in ("cpu", "gpu"):
        for precision in ("bfloat16", "float32"):
            rows = [
                row("orbit_angles", source=k, device=device, precision=precision, start=7132)
                for k in ("query", "key", "repeated")
            ]
            items.append(
                [
                    device.upper(),
                    precision,
                    *[f"{100 * float(r['relative']):.4f}%" for r in rows],
                    str(rows[-1]["coincident"]),
                ]
            )
    y = b.table(y + 9, [56, 80, 89, 80, 91, U - 396], items, emph=(1, 3), pt=9.15, height=24)
    y = b.note(
        y + 14,
        "Relative error versus double-precision rotation of identical inputs. The first question had 118 real positions. The last two columns concern the fixed vector alone. These observations apply to MLX 0.27.1 in the measured configurations.",
    )
    y = b.heading(y + 14, "We repeated all 25 methods on the serving GPU")
    items = [["First-layer output error", "CPU, withdrawn", "GPU, current"]]
    for k, label in (
        ("keydiff", "KeyDiff selection"),
        ("source_response", "Story positions, response fit"),
        ("source_future_response", "Future positions, response fit"),
        ("repeat_future_pair", "Repeat, future positions, two samples"),
    ):
        d = row("orbit_devices", method=k)
        items.append([label, pct(d["cpu"]), pct(d["gpu"])])
    y = b.table(y, [U - 221, 119, 102], items, emph=(3,), height=23, pt=9.2)
    y = b.callout(
        y + 15,
        "Why we trust the replacement comparison",
        "The two implementations now agree to within one millionth of a percentage point on the shared control. We also checked agreement separately on all 32 story and head combinations. Device comparisons of the whole layer include other differences in arithmetic.",
    )
    b.stop(y)
    b.foot("ANGLES.md   /   orbit_angles.csv   /   orbit_devices.csv   /   Numerical correction.")


def continuations_real(b):
    y = b.section(
        "prefix_outcomes",
        TOPIC + "05",
        "How much of a question is new?",
        "On average, the model gave 44.62% of its attention to the question and choices. Assuming an average of 50% was fairly close. The distribution of the new values also mattered.",
        1,
    )
    y = b.heading(y, "Keep all 216 keys and weights fixed, change only the values")
    y = b.par(
        y,
        "Two fits covered every possible split between the story and new words. One assumed the new words would have the same mean value as the story. The other assumed a mean of zero. Alternatives used a single split or a handful of samples. All required the same operations at reading time.",
    )
    items = [["Training objective", "Real request", "Story only", "Assumed loss"]]
    for k, label in (
        ("interior", "Original fit, interior only"),
        ("story", "Story, including fixed edges"),
        ("uniform", "All splits, story mean"),
        ("zero", "All splits, zero mean"),
        ("half", "A single fifty-fifty split"),
        ("four", "Four equally spaced midpoints"),
        ("robust", "Project robust probe targets"),
    ):
        d = row("seam_first_pool", method=k)
        items.append(
            [
                label,
                f"{100 * float(d['relative']):.3f}%",
                f"{100 * float(d['alone']):.3f}%",
                f"{1000 * float(d['integrated']):.4f}",
            ]
        )
    y = b.table(y + 11, [U - 283, 97, 82, 104], items, emph=(2, 3), height=24, pt=9.3)
    y = b.note(
        y + 14,
        "Relative vector errors in the first two columns, on the same 25,344 probes. The reference differs when removing the new words. Assumed loss is a mean squared error multiplied by 1,000 for a uniformly distributed share and outside values distributed as story values. Lower is better in every column.",
    )
    y = b.heading(y + 15, "A better mathematical fit can make a worse reader")
    y = b.par(
        y,
        "Compared with fitting the story and its edges, integrating over the whole range with the story mean improved the assumed loss on 24 of 32 head and story pairs. On actual requests, it won on only 12 and lost on every story when we pooled heads.",
    )
    y = b.callout(
        y + 10,
        "The tradeoff for a writer",
        "We can compute an exact integral without a dense grid. We still have to predict what the reader will ask. Every result on this page is from the first layer, before any answer is graded.",
        warm=True,
    )
    b.stop(y)
    b.foot("SEAM-FIRST.md   /   seam_first_pool.csv   /   66 questions on four training stories.")


def reader(b):
    y = b.section(
        "prefix_reader",
        TOPIC + "01",
        "What the story must remember",
        "A new question competes for attention with every word of a story. To replace the memory, we have to predict how this contest will change the answer in each of 36 layers.",
        1,
    )
    y = b.heading(y, "One function for every possible query")
    y = b.par(
        y,
        "At each layer a stored word has a key and a value. A query scores each key with a dot product scaled by the square root of the head width. Exponentiating and adding gives the total mass. A second sum weights each value by its exponential score.",
    )
    y = b.callout(
        y + 11,
        "The field equation at one attention head",
        "Take the logarithm of the sum of exponentials. Its gradient with respect to the query returns the weighted mean of scaled keys. To read values too, add a second input that scores the values. Its gradient at zero is exactly the attention response.",
    )
    y = b.par(
        y + 21,
        "Following a moving query produces a differential equation for that response. Each value receives more or less influence according to how fast its key score changes relative to the average. That rate gives the derivative constraints in our fits. The initial weights still have to come from somewhere.",
    )
    y = b.heading(y + 12, "What each side of the test can see")
    y = b.two(
        y,
        (
            "Before the first question",
            "Read the whole story. Optionally request a repetition to generate internal queries. Choose stored addresses and fit compact weights and values. Charge any extra passes.",
        ),
        (
            "When a question arrives",
            "Combine the compact story with the visible portion of the new words. Pass the answer to the next model layer. Reuse the same story memory when a different person asks.",
        ),
    )
    y = b.heading(y + 10, "What would count as success?")
    y = b.par(
        y,
        "We use QuALITY stories with two sets of questions per story and grade the next choice among four letters. The full reader can keep its own cache. We also compare a low-precision cache and alternative ways to choose and fit the same number of entries.",
    )
    y = b.note(
        y + 10,
        "Answer accuracy concerns the specific questions and choices. Exact words still need a reversible source. General summaries, recovery of the original text from gradients and performance on unseen types of question remain separate claims.",
    )
    b.stop(y)
    b.foot("FOLIO.md   /   ORBIT.md   /   MATCH.md   /   QuALITY v1.0.1, Gutenberg subset.")


def arithmetic(b):
    y = b.section(
        "prefix_arithmetic",
        TOPIC + "07",
        "What if the story cost nothing?",
        "Even a free replacement for every interaction with the stored text would improve dense arithmetic by at most 1.5311 times here. Much of the work takes place on the new words.",
        1,
    )
    y = b.heading(y, "A new word is still expensive after the story is cached")
    y = b.par(
        y,
        "The dense projections and feed-forward network at one layer cost as many multiply-adds as attention to another 12,320 stored positions. Weighting each story by the amount of fresh text gives a prefix length of just 6,575. The longest prefix has 8,421 tokens.",
    )
    items = [["Kept per head", "Trillion operations", "Speed limit", "Depth for 2x"]]
    for k in (0, 120, 216, 408, 1024, 2048):
        d = row("folio_limit", split="dev", kept=k)
        items.append(
            [
                f"{k:,}",
                f"{float(d['min_compact']) / 1e12:.2f} to {float(d['max_compact']) / 1e12:.2f}",
                f"{float(d['floor']):.4f} to {float(d['ceiling']):.4f}",
                f"{d['depth_hi']} of 36",
            ]
        )
    y = b.table(y + 13, [105, 142, 146, U - 393], items, emph=(3,), height=24, pt=9.35)
    y = b.note(
        y + 14,
        "One multiply-add counts once. Speed limit divides full by compact arithmetic. Ranges cover every compatible distribution of lengths given published totals and maxima. The last column assumes one common early exit, free routing and one output head. No quality requirement enters these calculations.",
    )
    y = b.heading(y + 15, "Where could a larger saving come from?")
    y = b.two(
        y,
        (
            "New words",
            "Spend fewer layers on questions that are already clear. The reader needs to know when further work is worth buying. A wrong early exit can cost the answer.",
        ),
        (
            "Longer documents",
            "With a longer story the attention terms take a larger share. Reducing memory traffic can also help. Both effects require measurement on the real device.",
        ),
    )
    y = b.callout(
        y + 10,
        "A constraint, even before paying to write",
        "The full cache costs 740.59 to 741.39 trillion multiply-adds for 132,483 question tokens across 86 stories. The table leaves out construction and data movement on both sides. Elapsed time can change by a different factor.",
        warm=True,
    )
    b.stop(y)
    b.foot("PREFIX.md   /   folio_limit.csv   /   THEORY.md §573   /   1,552 questions.")


def groups(b):
    y = b.section(
        "prefix_groups",
        TOPIC + "08",
        "The cost of one long head",
        "A published allocation keeps between 26 and 1,740 interior entries per head. Put all eight heads into the same rectangular array and each one must pay for the longest.",
        1,
    )
    y = b.heading(y, "Group similar lengths before running the reader")
    y = b.par(
        y,
        "Sort the heads by size. A group can be packed into one rectangle. The last head determines its length. Cutting the ordered list into more groups reduces unused space but requires more calls to the attention routine. We can compute the best cuts exactly at any price per call.",
    )
    items = [["Price in slots", "Calls", "Positions stored", "Payload", "Extra space"]]
    for k in (0, 128, 512, 2048, 8192):
        d = row("match_groups", interior=192, fee=k)
        items.append(
            [
                f"{k:,}",
                d["calls"],
                f"{int(d['slots']):,}",
                f"{float(d['payload']) / 1e6:.2f} MB",
                pct(d["overhead"]),
            ]
        )
    y = b.table(y + 15, [97, 60, 117, 108, U - 382], items, emph=(2, 5), height=26, pt=9.4)
    y = b.note(
        y + 15,
        "Every row stores the same 62,208 useful positions across 288 heads. Each one carries a key, a value and a log weight. The decimal megabytes exclude the common model, temporary arrays and small head permutations. A single attention call can launch several hardware kernels.",
    )
    y = b.heading(y + 16, "Why are consecutive groups enough?")
    y = b.par(
        y,
        "Once group maxima are fixed, give each head to the smallest maximum that will hold it. No head needs more padding than before. This leaves consecutive groups. A short dynamic program can now choose where the last group starts and reuse the answer for the earlier heads.",
    )
    y = b.callout(
        y + 13,
        "An implementation choice with a large effect",
        "At 120 calls, the reader stores only 3.28% extra. One call per layer requires over three times the useful space. Time depends on how quickly the device can execute many smaller calls.",
    )
    y = b.note(
        y + 14,
        "Small examples were checked against every set partition. Separate tests compared the grouped computation with one unpadded calculation per head. These are construction and equivalence checks.",
    )
    b.stop(y)
    b.foot("GROUPS.md   /   match_groups.csv   /   THEORY.md §577   /   Qwen3-4B allocation.")

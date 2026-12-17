"""From a sufficient probability to a cheaper proof of a winning quotation."""

from .layout import BOLD, GRAY, INK, MID, RUST, SANS, TEAL, L, U

TOPIC = "BK   /   Knowing when to stop scoring     "


def peak(b):
    y = b.section(
        "return_peak",
        TOPIC + "01",
        "Can 55% settle the answer?",
        "Suppose the reader assigns 55% to a one-word answer. Is any longer phrase better in expected word F1? Knowing the lengths of the alternatives can settle this question without seeing their words.",
    )
    y = b.heading(y, "The smallest probability threshold we can guarantee")
    x = L + 197
    w = U - 197
    tick = x + 0.55 * w
    for j, (s, p) in enumerate(
        (
            ("No length information", 0.8),
            ("At most 30 words", 0.7919),
            ("Proposal is one word", 2 / 3),
            ("All rivals have 30 words", 31 / 61),
        )
    ):
        top = y + 13 + j * 40
        b.label(L, top + 9, s, 9.25, BOLD if j == 3 else SANS, INK)
        b.box(x, top - 5, w, 19, GRAY)
        b.box(x, top - 5, w * p, 19, TEAL if p < 0.55 else MID)
        b.label(x + w - 4, top + 8, f"{100 * p:.2f}%", 9.15, BOLD, INK, "right")
    b.line(tick, y + 1, tick, y + 158, RUST, 1.3)
    b.label(tick, y + 173, "55%", 9.8, BOLD, RUST, "center")
    y = b.note(
        y + 198,
        "Each row adds information to the preceding rows. Strictly above the threshold, the proposed collection of words uniquely wins. At equality the proposed answer is among the best.",
    )
    y = b.heading(y + 12, "What would a challenger need to do?")
    y = b.par(
        y,
        "It loses something when the proposed word is correct. Its possible gain when some other answer is correct depends on how many words can match and on the lengths of both answers. The same challenger must compensate for the loss across all of those possibilities.",
    )
    y = b.callout(
        y + 12,
        "Why this can avoid computation",
        "With all other possible answers 30 words long, the threshold is 31/61. The proposal's 55% clears it. We may stop evaluating word combinations. Whether the reader's probabilities reflect the evidence is a separate question.",
    )
    b.stop(y)
    b.foot("OLIVE.md   /   THEORY §§891 to 892   /   Conditional on a nonempty normalized answer")


def rival(b):
    y = b.section(
        "return_rival",
        TOPIC + "02",
        "A phrase with zero probability can win",
        "Now red and apple are each possible one-word answers with probability one half. The source also permits red apple. The model puts no probability on that exact pair.",
    )
    y = b.heading(y, "Expected word F1 for three possible replies")
    y = b.table(
        y,
        [U - 292, 97, 111, 84],
        [
            ["Reply", "If red", "If apple", "Mean"],
            ["red", "1", "0", "1/2"],
            ["apple", "0", "1", "1/2"],
            ["red apple", "2/3", "2/3", "2/3"],
        ],
        emph=(3,),
        height=24,
    )
    y = b.par(
        y + 20,
        "Knowing that each possible reference shares one word with red apple proves its own score. It does not settle whether a rival does better. For example, the same count is compatible with red being correct every time.",
    )
    y = b.heading(y + 9, "How many unique winners can we prove?")
    data = [
        ["Information available", "13,063 small", "1,024 larger"],
        ["Universal 80% test", "155", "6"],
        ["Proposed mass and remaining lengths", "575", "385"],
        ["Mean overlap by length", "497", "538"],
        ["Full overlap counts by length", "575", "618"],
        ["Add identities of shared occurrences", "599", "624"],
        ["All individual occurrence probabilities", "638", "718"],
    ]
    y = b.table(y, [U - 194, 98, 96], data, emph=(4,), height=21)
    y = b.note(
        y + 13,
        "The controls use different information. The last three rows form a nested sequence. All checks concern unrestricted word bags. The actual source may exclude a hypothetical rival.",
    )
    y = b.callout(
        y + 10,
        "Why the decoder still needs the original addresses",
        "In 63 of the small cases the proposal had no probability but uniquely won under the full law. A fallback that checks only phrases assigned positive probability can silently miss an answer.",
        warm=True,
    )
    b.stop(y)
    b.foot("LIME.md   /   THEORY §§895 to 897   /   1,603,356 distinct-rival checks")


def records(b):
    y = b.section(
        "return_blocks",
        TOPIC + "03",
        "Store the word breaks once",
        "To evaluate overlap, we need the words of a quoted interval, including cuts inside individual words. The previous index prepared all phrases. Most of them were never needed.",
    )
    y = b.heading(y, "One interval that crosses several blocks")
    x = L + 16
    for j, (s, w) in enumerate(
        (("un", 43), ("seen", 60), ("blue", 74), ("river", 95), ("ban", 65), ("ks", 38))
    ):
        chosen = 1 <= j <= 4
        b.box(x, y + 6, w - 2, 33, TEAL if chosen else GRAY, r=2)
        b.label(x + (w - 2) / 2, y + 27, s, 12, BOLD, "#FFFFFF" if chosen else MID, "center")
        x += w + (23 if j in (1, 2, 3) else 0)
    y = b.note(
        y + 59,
        "Illustrative wordpiece cuts. The selected text uses the suffix of unseen, both whole words in the middle and a prefix of banks. The larger gaps are spaces in the source.",
    )
    y = b.par(
        y + 10,
        "A safe space makes normalization on the two sides independent for this scorer. Store each block, its prefixes and suffixes, and intervals with both endpoints in the same block. When a quotation crosses a boundary, join its parts before counting repeated words.",
    )
    data = [
        ["Index for 2,020 paragraphs", "Count"],
        ["Possible intervals", "8,233,356"],
        ["Blocks", "231,830"],
        ["Slices inside one block", "420,370"],
        ["Records after sharing equal strings", "292,809"],
        ["Array bytes including reserved capacity", "12,353,468"],
    ]
    y = b.table(y + 7, [U - 158, 158], data, height=22, emph=(3,))
    y = b.par(
        y + 20,
        "All 85,317,156 normalized word occurrences agreed with independent extraction from source characters. With 384 separated pieces the toy check needed 384 internal slices. Removing every space raised that count to all 11,085 intervals.",
    )
    y = b.callout(
        y + 10,
        "What the size excludes",
        "The source text, model, construction workspace and allocator are additional. A different tokenizer, language or scoring rule needs its own proof that the cuts preserve words.",
    )
    b.stop(y)
    b.foot("BEECH.md   /   THEORY §§898 to 899   /   beech_scale.csv   /   A cap of 30 wordpieces")


def time(b):
    y = b.section(
        "return_times",
        TOPIC + "04",
        "A proof that saves 25 million scores",
        "On five sets of scores for 2,048 questions, the test using overlap counts avoided a full search on 9,904 of 10,240 decisions. A compact index made it possible to use the proof before expanding the phrases.",
    )
    y = b.heading(y, "Time from existing scores to source addresses")
    data = [
        ["Method", "Stops", "Final scores", "Median ms"],
        ["Simple endpoint maximum", "n/a", "n/a", "27.68"],
        ["All expected word scores", "0", "26,303,624", "770.29"],
        ["Check original peak", "8,145", "5,397,262", "252.13"],
        ["Add remaining lengths", "9,096", "3,066,243", "199.92"],
        ["Add overlap counts", "9,904", "968,752", "150.54"],
        ["Add shared word identities", "9,936", "881,195", "147.56"],
        ["All occurrence probabilities", "9,982", "731,468", "144.65"],
    ]
    y = b.table(y, [U - 262, 68, 99, 95], data, height=23, emph=(1, 5))
    y = b.note(
        y + 13,
        "Timing covers all 10,240 decisions across five readers, with five shuffled orders. Every early test matched full expected word scoring at each of the three probability resolutions. The endpoint rule has a different objective.",
    )
    y = b.heading(y + 14, "Which speedups survive the comparison?")
    y = b.par(
        y,
        "Checking overlap counts cut the compiled time by a factor of 5.12 against scoring every phrase and 1.33 against testing lengths. Preparation fell from 41.81 to 0.51 seconds compared with the earlier index. The earlier implementation also had a different batch interface.",
    )
    y = b.callout(
        y + 11,
        "What to run in the current service",
        "The simple compiled endpoint maximum was still 5.44 times as fast. Without a reliable answer improvement from expected word overlap, the simpler choice remains the better default. The proof helps when that exact objective is required.",
        warm=True,
    )
    b.stop(y)
    b.foot("beech_summary.csv   /   beech_check_weights.csv   /   Neural reading excluded")

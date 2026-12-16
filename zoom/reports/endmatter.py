"""References for navigating the live research programme."""

from math import ceil

from .layout import BOLD, INK, LINE, MID, MONO, SANS, TEAL, L, R, U


def concise(b):
    y = b.section(
        "concise",
        "R   /   The reader's answer      01",
        "Was a shorter answer more accurate?",
        "For another 228 questions on the same 19 books we asked the same model for a short phrase. Keep qualifications, details and negations. The wording cost ten extra input tokens. It saved far more when generating the answer.",
        0,
    )
    y = b.heading(y, "One long view, three comparisons")
    y = b.table(
        y,
        [U - 260, 57, 58, 60, 85],
        [
            ["Answer at 1,536 words vs", "Other", "Short", "Gain", "Interval"],
            ["Original format, same sources", "20.45", "30.19", "+9.74", "6.36 to 13.77"],
            ["Short, initial 256 words", "27.00", "30.19", "+3.19", "-0.27 to 6.87"],
            ["Short, matched replacements", "26.16", "30.19", "+4.03", "0.31 to 7.42"],
        ],
        height=25,
        emph=(1, 3),
        pt=9.15,
    )
    y = b.note(
        y + 15,
        "Answer F1 with adjusted paired intervals on 19 titles. The replacement excluded all marked sources and the selected additions. Paragraph counts matched in 684 of 684 cases. Word counts matched in 681.",
    )
    y = b.heading(y + 17, "Who benefited from a longer view?")
    y = b.table(
        y,
        [U - 253, 88, 84, 81],
        [
            ["Evidence on the last view", "Questions", "F1 change", "Improved"],
            ["Newly complete", "38", "+10.11", "18"],
            ["Complete at both ends", "64", "-1.89", "11"],
            ["Still incomplete", "126", "+3.68", "49"],
        ],
        height=23,
        emph=(1,),
    )
    y = b.par(
        y + 21,
        "Across all questions, moving from 256 to 1,536 words improved 78 answers and hurt 58. The rest were unchanged. We know which questions were newly complete only because we can inspect the marked evidence after the fact.",
    )
    y = b.callout(
        y + 10,
        "What did the shorter response save?",
        "Across four levels the average generated length fell from 173.59 to 45.57 tokens per question. Generation took 10.43 seconds per question instead of 13.31. Including the allocated cost of finding the passages gave 12.09 seconds versus 14.97.",
    )
    b.label(L, y + 22, "Original 228 questions     >", 9.05, BOLD, TEAL, link="turn")
    b.label(
        L + 216,
        y + 22,
        "NovelHopQA paper     >",
        9.05,
        BOLD,
        TEAL,
        link="https://aclanthology.org/2025.emnlp-main.1328/",
    )
    b.stop(y + 23)
    b.foot(
        "evidence/TURN.md   /   brief_all_diff.csv   /   brief_all_titles.csv   /   brief_replacement.csv"
    )


def topics(b):
    y = b.section(
        "topics",
        "Study 03   /   Additional evidence",
        "Where to find a particular test",
        "Each topic opens an experiment. The page lists that follow also include the short decision brief and every other result in this edition.",
        3,
    )
    groups = [
        (
            "Questions about a book",
            [
                ("Can I prepare a new book without downloading a model?", "portable"),
                ("What did the rate of change teach us about the book?", "response"),
                ("Can a small memory reproduce a chosen set of answers?", "pins"),
                ("When does numerical refinement run out of useful work?", "meshLimit"),
                ("Can the equation tell us where to look for evidence?", "bearings"),
                ("When do fewer bits keep more useful information?", "recordWidths"),
                ("Can I search a book after discarding its original vectors?", "shelves"),
                ("Can I skip most of the word comparisons?", "neighbors"),
                ("What changed when we asked for a short answer?", "concise"),
                ("Can finding the last paragraph improve an answer?", "expansion"),
            ],
        ),
        (
            "Preserving claims",
            [
                ("What if we vary the word limit for individual statements?", "elastic"),
                ("Can one passage help us find its partner?", "partners"),
                ("How can we verify an address after the text changes?", "edition"),
                ("What if we remove one sentence at a time?", "occlusion"),
                ("Does the most influential sentence support the claim?", "citations"),
                ("Why can the right subject still give the wrong passages?", "subject_oracle"),
            ],
        ),
        (
            "The cost of a new request",
            [
                ("How much work paid for the best 10,000-request result?", "survey_time"),
                ("Did a more precise estimate change the actual purchases?", "harmonic"),
                ("What happens when the user asks for an unfamiliar fact?", "unfamiliar"),
                ("Can a changed question reuse an earlier quotation?", "intent"),
                ("What does a local model offer without an internet connection?", "quotationLab"),
                ("Which questions should receive a longer view?", "last_source"),
                (
                    "When do saved answers to different questions pay for themselves?",
                    "density_clock",
                ),
                ("How large a field of possible quotations did we test?", "fee_scale"),
                ("When do more than a million sites need finer resolution?", "million_edge"),
            ],
        ),
    ]
    for title, items in groups:
        b.label(L, y, title, 12.15, BOLD, INK)
        y += 21
        for tag, key in items:
            b.label(L + 6, y, tag, 9.7, SANS, MID, limit=U - 64)
            b.label(R - 5, y, f"{b.idx[key]:03}  >", 9.2, MONO, TEAL, "right")
            b.link(L, y - 12, U, 17, key)
            b.line(L, y + 6, R, y + 6, LINE, 0.5)
            y += 18.5
        y += 13
    b.label(L, y + 1, "More topics     >", 9.7, BOLD, TEAL, link="further")
    b.label(L + 173, y + 1, "Page index     >", 9.7, BOLD, TEAL, link="catalog0")
    b.label(R, y + 1, "First experiment guide     >", 9.7, BOLD, TEAL, "right", link="guide")
    b.stop(y + 2)
    b.foot("Linked topics   /   To return, use Contents or Experiment guide in any footer.")


def further(b):
    y = b.section(
        "further",
        "Study 03   /   Additional evidence",
        "From a new question to a finer answer",
        "Start with the sixteen calls on one question for a concrete example of what a field represents. Follow the links below to see how we measured each part of the cost.",
        3,
    )
    sections = [
        (
            "The information in a field",
            (
                ("What does a derivative tell us about the next paragraph?", "surface"),
                ("Can we miss an interaction at every resolution?", "blind_direction"),
                ("Which missing bits can still change a purchase?", "bit_guard"),
            ),
        ),
        (
            "A new question",
            (
                ("What if we could search for free?", "raw_clock"),
                ("Do fewer word comparisons mean a faster service?", "partial_clock"),
                ("What happens when we replace both encoders?", "small_question"),
                ("Can a deeper reading of five passages compete with 512?", "river"),
                ("When does the equation justify stopping?", "score_drift"),
            ),
        ),
        (
            "A change of view",
            (
                ("When can 99 depths serve a million sites?", "depths"),
                ("Why might a paragraph disappear as the score rises?", "disappearing"),
                ("Can we show new names while leaving earlier quotations in place?", "additions"),
                ("What does the next display cost?", "charges"),
            ),
        ),
    ]
    for label, marks in sections:
        b.label(L, y, label, 12.15, BOLD, INK)
        y += 24
        for tag, key in marks:
            b.label(L + 6, y, tag, 9.95, SANS, MID, limit=U - 64)
            b.label(R - 5, y, f"{b.idx[key]:03}  >", 9.4, MONO, TEAL, "right")
            b.link(L, y - 13, U, 20, key)
            b.line(L, y + 7, R, y + 7, LINE, 0.5)
            y += 23
        y += 14
    y = b.callout(
        y - 11,
        "What to compare",
        "If the question is new, include all the work of processing it. If only the view changes, compare methods allowed to reuse the same scores. Numerical accuracy, true answers and source coverage are three separate outcomes.",
    )
    b.label(L, y + 25, "More topics     >", 9.7, BOLD, TEAL, link="evidence_index")
    b.label(R, y + 25, "Previous topics     >", 9.7, BOLD, TEAL, "right", link="topics")
    b.stop(y + 28)
    b.foot("Linked topics   /   For individual tables, see the source files named on each page.")


def evidence(b):
    y = b.section(
        "evidence_index",
        "Study 03   /   Additional evidence",
        "Choosing the next piece of evidence",
        "Choose a question to see how we tested it. The price of a new source depends on what the reader already knows and which computations it can reuse.",
        3,
    )
    sections = [
        (
            "The value of a fourth passage",
            (
                ("When did a correct new source make the answer worse?", "reversals"),
                ("Could an equation pick the best of sixteen views?", "edge_policy"),
                ("Would better sampling help more than a finer grid?", "probe_gains"),
                ("Does a good ranking produce a sufficient set of clues?", "judgments"),
                ("Which reviews could we skip even with an answer key?", "shelfprice"),
                ("When is it safe to change an answer?", "answer_bound"),
                ("Can a model recognize a better reply?", "choose_reply"),
            ),
        ),
        (
            "Where to look in the rest of the book",
            (
                ("Can one passage suggest a partner outside the initial list?", "linkedsearch"),
                ("Should we spend the same effort on every question?", "extent"),
                ("Do earlier questions help find missing evidence?", "pastquestions"),
                ("Can two statistics put a few scores in the context of a novel?", "moments"),
                ("Did checking fewer paragraphs reduce time?", "queue_audit"),
                ("What happens when we include the cost of preparation?", "whole_bill"),
            ),
        ),
        (
            "More than one answer",
            (
                ("Which lists could benefit from a second reader?", "whoagain"),
                ("How many intervals must we examine on a million-token line?", "selectspan"),
                ("Can we avoid a quadratic search with a fixed forecast?", "switches"),
                ("Can we estimate how many answers the question needs?", "count_names"),
                ("Can we afford to stop after the first four layers?", "depth_cost"),
            ),
        ),
    ]
    for label, marks in sections:
        b.label(L, y, label, 12.15, BOLD, INK)
        y += 24
        for tag, key in marks:
            b.label(L + 6, y, tag, 9.95, SANS, MID, limit=U - 64)
            b.label(R - 5, y, f"{b.idx[key]:03}  >", 9.4, MONO, TEAL, "right")
            b.link(L, y - 13, U, 20, key)
            b.line(L, y + 7, R, y + 7, LINE, 0.5)
            y += 21
        y += 14
    b.label(L, y + 8, "Browse every page     >", 9.7, BOLD, TEAL, link="catalog0")
    b.label(R, y + 8, "Previous topics     >", 9.7, BOLD, TEAL, "right", link="further")
    b.stop(y + 11)
    b.foot("Linked topics   /   To return, use Contents or Experiment guide in any footer.")


def catalog(b):
    pages = b.pages[:]
    count = ceil(len(pages) / 30)
    width = ceil(len(pages) / count)
    for i in range(count):
        selection = pages[i * width : (i + 1) * width]
        b.new(f"catalog{i}", f"Pages {selection[0]['number']} to {selection[-1]['number']}", 3)
        b.label(L, 77, "PAGE INDEX     /     SELECT A TITLE", 9.25, MONO, TEAL)
        b.label(R, 77, f"{i + 1} OF {count}", 9.25, MONO, TEAL, "right")
        y = 110
        for s in selection:
            name = " ".join(s["title"].split())
            b.label(L + 2, y, f"{s['number']:03}", 9.4, MONO, TEAL)
            b.label(L + 39, y, name, 9.85, SANS, INK, limit=U - 61)
            b.label(R - 3, y, ">", 9.25, MONO, TEAL, "right")
            b.link(L, y - 12, U, 18, s["key"])
            b.line(L, y + 6, R, y + 6, LINE, 0.5)
            y += 21.25
        if i:
            b.label(L, 757, "<  Previous page", 9.3, BOLD, TEAL, link=f"catalog{i - 1}")
        b.label((L + R) / 2, 757, "Topic index", 9.3, BOLD, TEAL, "center", link="topics")
        if i < count - 1:
            b.label(R, 757, "Next page  >", 9.3, BOLD, TEAL, "right", link=f"catalog{i + 1}")
        else:
            b.label(R, 757, "Return to the findings  >", 9.3, BOLD, TEAL, "right", link="index")
        b.stop(max(y, 758))
        b.foot(
            "Vectorai   /   Study 03   /   See the local research archive for data, code and proofs."
        )

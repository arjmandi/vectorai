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
            ["Original format, same sources", "20.79", "30.52", "+9.73", "6.43 to 13.59"],
            ["Short, initial 256 words", "27.00", "30.52", "+3.52", "0.03 to 7.14"],
            ["Short, matched replacements", "26.16", "30.52", "+4.36", "0.46 to 7.76"],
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
            ["Newly complete", "38", "+12.71", "19"],
            ["Complete at both ends", "64", "-2.13", "11"],
            ["Still incomplete", "126", "+3.61", "49"],
        ],
        height=23,
        emph=(1,),
    )
    y = b.par(
        y + 21,
        "Across all questions, moving from 256 to 1,536 words improved 79 answers and hurt 59. The rest were unchanged. We know which questions were newly complete only because we can inspect the marked evidence after the fact.",
    )
    y = b.callout(
        y + 10,
        "What did the shorter response save?",
        "After correcting the cache, final answers averaged 7.23 words against 38.29. The original timing across four levels was 10.43 seconds instead of 13.31. The correction reused work. It does not supply a new service time.",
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
    b.label(
        R, y + 22, "Check the interval     >", 9.05, BOLD, TEAL, "right", link="attention_interval"
    )
    b.stop(y + 23)
    b.foot("TURN-REVISED.md   /   triangle_contrasts.csv   /   brief_replacement.csv")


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
    b.label(L, y + 8, "More topics     >", 9.7, BOLD, TEAL, link="service_index")
    b.label(R, y + 8, "Previous topics     >", 9.7, BOLD, TEAL, "right", link="further")
    b.stop(y + 11)
    b.foot("Linked topics   /   To return, use Contents or Experiment guide in any footer.")


def services(b):
    y = b.section(
        "service_index",
        "Study 03   /   Additional evidence",
        "The cost of a new answer",
        "Which observations change the decision? Compare the arithmetic, the measured time and the cost of protecting difficult questions.",
        3,
    )
    sections = [
        (
            "The case for another answer",
            (
                (
                    "Should a smaller model finish before it decides to ask for help?",
                    "finish_first",
                ),
                ("How many answers are worth generating?", "buy_replies"),
                ("What value do we assign to an extra second?", "answer_price"),
            ),
        ),
        (
            "Reading outside a quotation",
            (
                ("What can an equation carry through an edge?", "edge_context"),
                ("When do short replies make success impossible?", "crop_ceiling"),
                ("Is it worth waiting for a competing passage?", "who_to_recheck"),
                ("How do we know that no fixed mix can meet the target?", "rule_mixture"),
            ),
        ),
        (
            "The cost of a second opinion",
            (
                ("Can a small student imitate an unlikely forecast?", "count_transfer"),
                ("How long did it take to answer all 1,959 requests?", "count_live"),
                ("Did a cheap first read help on 30,000 questions?", "opening_times"),
                ("How much accuracy did the short reader lose?", "opening_test"),
                ("Can a faster shared kernel ever double the lead?", "common_gain"),
                ("How much should we spend on verification?", "arrival_rule"),
                ("Can we protect the questions where the winner arrives late?", "hidden_group"),
                ("What do we have to pay when the last candidate could win?", "last_unseen"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "evidence_index",
        "prefix_index",
        "Writing a story memory",
        "A guide to the units",
        "Time in replay sums costs recorded on earlier calls. A live service also pays for building its index, ranking passages and arranging batches. A count of tokens or transformer operations cannot give that time on its own.",
    )


def prefixes(b):
    y = b.section(
        "prefix_index",
        "Study 03   /   Additional evidence",
        "Writing a story memory",
        "How much can we learn about the next question before anyone asks it? These tests separate the mathematical response, the words that follow and the cost of computing each answer.",
        3,
    )
    sections = [
        (
            "Preparing for an unknown question",
            (
                ("What function corresponds to attention at a single head?", "prefix_reader"),
                ("Should we move the probes beyond the end of the story?", "prefix_positions"),
                ("Why did the first experiment need a correction?", "prefix_angles"),
            ),
        ),
        (
            "Where the new words enter the answer",
            (
                ("How do we account for a whole range of future mixtures?", "prefix_future"),
                ("What happened on the first layer of the real model?", "prefix_outcomes"),
                ("What is impossible to represent with fewer entries?", "prefix_capacity"),
            ),
        ),
        (
            "The cost of an answer",
            (
                ("Could compressing the story alone halve the work?", "prefix_arithmetic"),
                ("Can we avoid paying for the longest head everywhere?", "prefix_groups"),
                ("What did the first four training stories teach us?", "attention_pilot"),
            ),
        ),
        (
            "When the calculation changes the answer",
            (
                ("Which future words could a cached token see?", "attention_mask"),
                ("How many answers changed on replay?", "attention_replay"),
                ("How close was the gain from a longer view?", "attention_interval"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "service_index",
        "preserve_index",
        "Next topics in numerical precision",
        "What the early trials can tell us",
        "An error on one layer measures how well we reproduced intermediate vectors. Changing that layer changes the inputs to all the others. We need final answers to measure comprehension.",
    )


def preservation(b):
    y = b.section(
        "preserve_index",
        "Study 03   /   Additional evidence",
        "What a smaller calculation can preserve",
        "A model may preserve the words it returns, the numbers it uses or a relationship among those numbers. Each test below checks a different promise.",
        3,
    )
    sections = [
        (
            "Repeated quotations and requests",
            (
                ("How do we count a name that appears twice?", "retain_shared"),
                ("Who benefits when everyone gets a faster decision?", "retain_price"),
                ("Which pieces of four requests should be shared?", "retain_schedule"),
                ("What changed one answer at the eighth choice?", "retain_case"),
                ("Why did the answer move after adding padding?", "retain_order"),
            ),
        ),
        (
            "An equation for what is missing",
            (
                ("Which two quantities must a retained word carry?", "retain_moment"),
                ("Can more accurate integration lose a useful total?", "retain_resolution"),
                ("Can we keep that total at every resolution?", "retain_totals"),
            ),
        ),
        (
            "Answering after just one reading",
            (
                ("How much did a single pass through the story save?", "retain_result"),
                ("What happens if we update only the last few words?", "retain_depth"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "prefix_index",
        "deciding_index",
        "Paying for evidence",
        "Why compare the same information twice?",
        "A calculation can gain by changing which evidence is available or by using the same evidence more effectively. Holding the words and positions fixed isolates the second effect.",
    )


def deciding(b):
    y = b.section(
        "deciding_index",
        "Study 03   /   Additional evidence",
        "Who should receive another read?",
        "Follow the cost of each observation. A useful answer can save a later purchase even when that first answer never reaches the user.",
        3,
    )
    sections = [
        (
            "What is worth knowing?",
            (
                ("How much information would a perfect messenger need?", "paid_signal"),
                ("Can the first passage tell us whether to continue?", "paid_first"),
                ("Should we predict the source or the winning answer?", "paid_source"),
                ("What can a finer decision grid tell us?", "paid_resolution"),
            ),
        ),
        (
            "What can a mathematical model guarantee?",
            (
                ("How much did the exact continuous solution save?", "paid_clock"),
                ("How many stopping decisions can we prove?", "paid_proof"),
                ("Should we improve opening or stopping first?", "paid_open"),
                ("What changed when the comparison got stronger?", "paid_menu"),
            ),
        ),
        (
            "Where can we afford to look?",
            (
                ("Do two competing quotations mean the same thing?", "phrase_words"),
                ("How many coordinates settle a quotation?", "phrase_exact"),
                ("How much do we lose by showing a shorter excerpt?", "phrase_width"),
                ("Can a second reader help by ignoring the first?", "phrase_blind"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "preserve_index",
        "quoting_index",
        "A field over the words",
        "The most informative comparison",
        "Give the rival the same ranking, training observations and access to the first proposal. Then compare what it costs to protect difficult requests, as well as which reader gives the best answers at equal cost.",
    )


def quoting(b):
    y = b.section(
        "quoting_index",
        "Study 03   /   Additional evidence",
        "A field over the words",
        "The learned field, the numerical solver and the reading queue each play a different role. A gain in one can disappear when we pay for all three.",
        3,
    )
    sections = [
        (
            "From an equation to a quotation",
            (
                ("What does a second model actually draw?", "phrase_ode"),
                ("How did we solve a field with 68.7 billion positions?", "phrase_extent"),
                ("What is the smallest set of anchors a solver must see?", "phrase_need"),
                ("Can attention link distant words through a question?", "phrase_links"),
            ),
        ),
        (
            "From a quotation to a decision",
            (
                ("What is the break-even price of a small proposal?", "phrase_bill"),
                ("Can a batch of questions share a fixed budget?", "phrase_capacity"),
                (
                    "Did a reader using one full pass per question meet the goals?",
                    "phrase_uncertainty",
                ),
                ("How many times must a queue wait for replies?", "phrase_release"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "deciding_index",
        "expanding_index",
        "Reading at several levels",
        "Where to start with the original hypothesis",
        "The first four topics separate the contribution of the learned links from that of solving more accurately. They also show a case where increasing the numerical resolution requires observing new information.",
    )


def expanding(b):
    y = b.section(
        "expanding_index",
        "Study 03   /   Additional evidence",
        "Reading at several levels",
        "An author prepares the chapter views before seeing the questions. A reader can later ask for another view. What should the author preserve, and which work can the reader reuse?",
        3,
    )
    sections = [
        (
            "Building the views",
            (
                (
                    "Is a chapter easy to find for the same reasons it is easy to describe?",
                    "chapter_purpose",
                ),
                ("Does keeping every word preserve its effect?", "chapter_retain"),
                ("How do we measure what each passage adds?", "chapter_context"),
                ("Why did the gain reverse on test books?", "chapter_rivals"),
                ("Which writer preserved the shorter account?", "chapter_voice"),
                ("What can we still query after discarding the vectors?", "chapter_curve"),
                ("How can two matching ends hide a different winner?", "chapter_switches"),
                ("How much of a request does the faster calculation save?", "chapter_cost"),
                ("How much does a proof cost after one matrix product?", "chapter_certify"),
            ),
        ),
        (
            "Responding as each request arrives",
            (
                ("How much time did we save against ordinary reuse?", "request_blocks"),
                ("Can we avoid changing arithmetic at the last block?", "request_arrival"),
                ("What do the first layers reveal about the final answer?", "request_early"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "quoting_index",
        "finding_index",
        "Evidence in context",
        "How to read these tests",
        "Identifying a chapter, matching a person's account, agreeing with the full model and answering a question correctly are different outcomes. Every experiment makes its own comparison at its own budget.",
    )


def finding(b):
    y = b.section(
        "finding_index",
        "Study 03   /   Additional evidence",
        "Finding the evidence",
        "Where do the clues point, and how much of a story does a reader need to see? Follow one displayed word back to a numerical score or check an entire reading strategy on unseen requests.",
        3,
    )
    sections = [
        (
            "Word positions and phrases",
            (
                ("What do the arrows mean between two matching words?", "local_clues"),
                ("Can we check 3% of the grid and find every peak?", "local_count"),
                ("What should we show now if the user may ask for more?", "local_windows"),
            ),
        ),
        (
            "Sections that belong together",
            (
                ("Can identical attention scores hide different evidence?", "story_promise"),
                ("How much of a story does a reader need to see?", "story_marks"),
                ("Does the gradient improve the choices or the speed?", "story_price"),
            ),
        ),
        (
            "The first 24 words",
            (
                ("Which words come first?", "clue_order"),
                ("When do word locations tell us the chapter?", "clue_position"),
                ("Should a complete description be scored differently?", "clue_arrival"),
                ("Did reading fewer words save the expected time?", "clue_bill"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "expanding_index",
        "long_index",
        "Ask a story a new question",
        "How to read these tests",
        "A numerical check uses the complete equation as a reference. A reading test uses the location or answer supplied with the story. Agreement with the equation is compatible with a wrong answer.",
    )


def story_guide(b):
    y = b.section(
        "long_index",
        "Study 03   /   Additional evidence",
        "Ask a story a new question",
        "This test brings the three goals together on 86 complete stories. See what survived a smaller memory, what the service cost and what the reader learned about stopping.",
        3,
    )
    sections = [
        (
            "Build a field before seeing the questions",
            (
                ("How do the keys and values of a story become a gradient?", "novel_question"),
                ("Does greater detail give better answers?", "novel_keys"),
                ("Can a derivative tell us which memory is better?", "novel_derivative"),
                ("How many questions pay back the preparation?", "novel_cost"),
            ),
        ),
        (
            "Decide how long to read",
            (
                ("Where did the reader stop on 1,552 questions?", "novel_exit"),
                ("Could perfect foresight double the speed in arithmetic?", "novel_ceiling"),
                ("How much work can one extra disagreement save?", "novel_proof"),
                ("Can a trained system pick the right early answer?", "novel_vote"),
                ("Do we want the model's answer or the human answer?", "novel_verdict"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "finding_index",
        "fast_index",
        "Time and accuracy together",
        "Where the evidence changes",
        "The first five pages report the planned device experiment. The ideal bounds and learned votes use those recorded observations again. A new comparison on other stories is the next test of the fixed reader.",
    )


def fast_guide(b):
    y = b.section(
        "fast_index",
        "Study 03   /   Additional evidence",
        "Time and accuracy together",
        "Check the cost of recognizing a description, continuing a conversation and choosing a phrase. Compare the same decision rule across four different collections.",
        3,
    )
    sections = [
        (
            "Change what is read and reused",
            (
                ("When can common words wait until later?", "provisional"),
                ("Which comparison shows a twofold speedup?", "faster_open"),
                ("Does reusing a prefix ever change the generated answer?", "short_tail"),
            ),
        ),
        (
            "Propose a quotation before buying a full read",
            (
                (
                    "How can we measure uncertainty without listing every phrase?",
                    "moving_statistics",
                ),
                ("How fast is a parallel solution on a passage?", "halve_path"),
            ),
        ),
        (
            "Test the same policy on different writing",
            (
                ("What happened on 36,419 new questions?", "foreign_articles"),
                ("Why did the hardest requests lose so much?", "foreign_fail"),
            ),
        ),
        (
            "Measure the cost of 30,000 real answers",
            (
                ("What do we charge for an answer?", "service_queue"),
                ("Did the shared queue beat the fastest reader?", "service_clock"),
                ("Which expense must fall to reach the target?", "service_limit"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "long_index",
        "seek_index",
        "Finding a quotation",
        "How to read these numbers",
        "A change in the cost of one stage can leave total time almost untouched. Compare the system with other readers that meet the same quality requirements, then check whether the advantage travels.",
    )


def seek_guide(b):
    y = b.section(
        "seek_index",
        "Study 03   /   Additional evidence",
        "Finding a quotation",
        "Compare a moving view with a fixed focus. Distinguish the resolution of the score from the amount of visible text and from the cost of obtaining new information.",
        3,
    )
    sections = [
        (
            "Rank the book",
            (
                ("How can two clues contribute at a single word?", "seek_words"),
                ("How often did the original passage contain the evidence?", "seek_rank"),
            ),
        ),
        (
            "Make the view grow",
            (
                ("When does a phrase enter or leave?", "seek_windows"),
                ("Does a moving focus improve actual recovery?", "seek_outcome"),
                ("What changes at four words or one?", "seek_grid"),
                ("Is a million-fold search necessary?", "seek_clock"),
            ),
        ),
        (
            "Pay only for what might matter",
            (
                ("Can we tell when the display is settled?", "seek_possible"),
                ("What can perfect foreknowledge save?", "seek_bound"),
                ("Does it help to adapt at equal input?", "seek_budget"),
                ("How long did ten actual readers take?", "seek_live"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "fast_index",
        "jump_index",
        "Several quotations",
        "Two choices that matter",
        "If the reader must keep the original words, the score and the positions must remain separate. If the reader needs only a good excerpt, proving the exact score can cost more than necessary.",
    )


def jump_guide(b):
    y = b.section(
        "jump_index",
        "Study 03   /   Additional evidence",
        "Several quotations",
        "Would it help to jump between excerpts? Check how much the answer depends on the price of an address and the kind of supporting phrase the reader expects to find.",
        3,
    )
    sections = [
        (
            "From a jump to the gradient",
            (
                ("Why might adding words save money?", "jump_charge"),
                ("What can one number per location tell us?", "jump_field"),
            ),
        ),
        (
            "Evidence at three prices",
            (
                ("Did multiple excerpts improve recovery?", "jump_cost"),
                ("Where did a higher score lose the evidence?", "jump_loss"),
                ("What happened at one million possible phrases?", "jump_scale"),
            ),
        ),
        (
            "Related calculations",
            (
                ("What was the original comparison on 60 books?", "seek_outcome"),
                ("Which part actually got faster?", "seek_clock"),
                ("How cheap can the decision become?", "seek_bound"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "seek_index",
        "vote_index",
        "Shorter memories and forecasts",
        "Scale and prediction",
        "The largest test measures what happens when predictions are already in memory. Long books require the reader to produce good predictions economically for a question it has never seen.",
    )


def vote_guide(b):
    y = b.section(
        "vote_index",
        "Study 03   /   Additional evidence",
        "Choosing which work to skip",
        "A model can stop at an earlier layer, avoid a costly observation or delay the construction of a forecast. These tests distinguish the price of an exact answer from the price of a useful one.",
        3,
    )
    sections = [
        (
            "Transfer to new articles",
            (
                ("Can an earlier vote be more accurate?", "vote_transfer"),
                ("Which reader needs the full article cache?", "vote_clock"),
                ("Can we answer eight requests together?", "vote_queue"),
            ),
        ),
        (
            "An exact answer with less information",
            (
                ("When can a score stay unknown?", "settled"),
                ("How much work could perfect knowledge avoid?", "settled_cost"),
                ("Can an almost perfect score miss the evidence?", "settled_fraction"),
            ),
        ),
        (
            "Paying for a different estimate",
            (
                ("Which locations deserve a detailed forecast?", "paid_amount"),
                ("Can adaptive reading halve the input?", "paid_frontier"),
                ("What happens at equal evidence and equal cost?", "paid_mix"),
                ("How long did all fifteen live services take?", "paid_live"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "jump_index",
        "cost_index",
        "Preparing the book",
        "Measure what reaches the reader",
        "A smaller memory can answer better without winning on time. An exact computation can return the wrong evidence. Each claim needs both a meaningful output and a relevant competitor.",
    )


def cost_guide(b):
    y = b.section(
        "cost_index",
        "Study 03   /   Additional evidence",
        "What must we store?",
        "Lookup tables, word addresses and contextual vectors keep different information. The tests below measure what we can leave out and what a new question will cost to answer.",
        3,
    )
    sections = [
        (
            "Before paying for a neural book model",
            (
                ("Do more interacting words help?", "close_together"),
                ("Can we locate the optimum without a full scan?", "skip_scan"),
                ("What evidence survives without book vectors?", "position_only"),
            ),
        ),
        (
            "Make the existing service cheaper",
            (
                ("How quickly can we prepare the contextual vectors?", "faster_writer"),
                ("What changed in live delivery?", "fresh_books"),
                ("Can two bits per word replace every candidate pair?", "two_bits"),
            ),
        ),
        (
            "The equation of a local word field",
            (
                ("What is the fair comparison for a smooth field?", "static_shape"),
                ("Why do projections commute with an integral?", "project_first"),
                ("Which representation retrieves the most evidence?", "static_clues"),
                ("Can more reading compensate for missing context?", "static_evidence"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "vote_index",
        "context_index",
        "More on field resolution",
        "Separate the data from the question",
        "We can reproduce possible locations exactly from the pattern of punctuation in a book. What a new reader will ask and which detail will settle that question are harder to predict.",
    )


def context_guide(b):
    y = b.section(
        "context_index",
        "Study 03   /   Additional evidence",
        "What did the extra detail buy?",
        "Read one passage and keep many views of it. Follow the effect of this change from the first retrieval to the price and quality of each new answer.",
        3,
    )
    sections = [
        (
            "One pass for two scales",
            (
                ("How do contextual slopes retain a phrase?", "once_word"),
                ("Which memory retrieves the most complete phrases?", "once_rank"),
                ("What did the extra position field contribute?", "once_position"),
                ("Did the adaptive estimate beat a mixture of fixed plans?", "once_views"),
            ),
        ),
        (
            "Measure the full cost",
            (
                ("How quickly did thirty services deliver the words?", "once_live"),
                ("Can the saving grow with more questions?", "once_reuse"),
                ("Which calls changed between live service and replay?", "once_wait"),
                ("How fast is the rest of the reader?", "detail_host"),
            ),
        ),
        (
            "Test resolution and meaning separately",
            (
                ("What is a finer field?", "detail_read"),
                ("Why is precision cheaper than proof?", "detail_bits"),
                ("Did finer cells give us better quotations?", "detail_words"),
                ("What does a fixed reader pay for the same quality?", "detail_price"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "cost_index",
        "planning_index",
        "Precision and reading budgets",
        "The user’s view and the model’s view",
        "A more precise field can select the right cell more often. This is only useful for a reader if the cell contains information the answer needs.",
    )


def planning_guide(b):
    y = b.section(
        "planning_index",
        "Study 03   /   Additional evidence",
        "Which observations are worth buying?",
        "Follow the cost of precision from individual bits to an entire service. Compare the gain from making each call cheaper with the gain from avoiding a call.",
        3,
    )
    sections = [
        (
            "Fetch only the precision required",
            (
                ("How can we retain every bit a reader has already used?", "bits_once"),
                ("When is selective access slower?", "bits_price"),
                ("How much did faster search save?", "bits_live"),
                ("What remains after both services improve?", "bits_policy"),
            ),
        ),
        (
            "Test a smaller neural network",
            (
                ("How do we teach the smaller model to follow a change?", "less_training"),
                ("Did any of twelve readers meet the quality floor?", "less_cost"),
                ("What changed in fitting the same reader twice?", "less_cross"),
                ("Can the smaller model win on both time and quality?", "less_live"),
            ),
        ),
        (
            "Predict the effect of reading again",
            (
                ("When does buying a second reply help?", "plan_model"),
                ("Do the right questions get the extra effort?", "plan_results"),
                ("Can a large field be quicker to evaluate?", "plan_clock"),
                ("What if we train directly on gains and losses?", "plan_heat"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "context_index",
        "field_index",
        "Choosing words and depth",
        "A gain in a calculation can be hard to see in the final answer",
        "A faster numerical planner saved 54 milliseconds. Getting the actual passages to the reader took seconds.",
    )


def field_guide(b):
    y = b.section(
        "field_index",
        "Study 03   /   Additional evidence",
        "Can the field choose the right words?",
        "Trace a decision from a partial answer to a complete service. See what changes when the planner must protect existing words or decide what to omit.",
        3,
    )
    sections = [
        (
            "Change the question or the number of reads",
            (
                ("Can we keep the context of a frozen word?", "suffix_freeze"),
                ("Did a cheaper layer transfer to another set of articles?", "suffix_transfer"),
                ("What did two decisions buy on 60 prepared books?", "service_twice"),
                ("What if we hold time constant or change precision?", "service_price"),
            ),
        ),
        (
            "Train the reader on complete paths",
            (
                ("What makes one opening sentence look important?", "expand_path"),
                ("Can we protect the less common paths?", "expand_design"),
                ("How much overlap does preserving earlier words cost?", "expand_text"),
                ("Which update won when we retested 2,048 levels?", "expand_replay"),
            ),
        ),
        (
            "Decide how long to process each word",
            (
                ("Which words can change another word’s score?", "passage_terms"),
                ("Is the derivative a better guide than attention?", "passage_agree"),
                ("How far can we trust a local change?", "passage_change"),
                ("Can we plan for 16.8 million budgets?", "passage_scale"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "planning_index",
        "reply_index",
        "Follow the answer from word to passage",
        "A better choice must earn back its cost",
        "A derivative calculated after a complete answer can help train another model. To save time that second model must choose what to read beforehand.",
    )


def reply_guide(b):
    y = b.section(
        "reply_index",
        "Study 03   /   Additional evidence",
        "How much can we keep in a word?",
        "Follow an answer from the first cheap forecast to the final quotation. See what information must be stored, what can be recovered and when additional work changes the answer.",
        3,
    )
    sections = [
        (
            "Choose the words before reading",
            (
                ("How well did the small network forecast influence?", "prior_copies"),
                ("Which tokens need all twelve layers?", "prior_depth"),
                ("Did heat diffusion help the human score?", "prior_isolate"),
                ("Can the queue spend less on the next passage?", "input_select"),
            ),
        ),
        (
            "Say what the equation must preserve",
            (
                ("Can two records share the same field?", "joint_apple"),
                ("Which questions does a single gradient field answer exactly?", "joint_law"),
                ("How much does one extra order of relations buy?", "joint_pairs"),
                ("Why was the saving modest on real quotations?", "joint_support"),
            ),
        ),
        (
            "Return words and verify the cost",
            (
                ("Can a phrase with no probability still win?", "return_rival"),
                ("Which early tests save actual time?", "return_times"),
                ("What would a 5.60 GB cache buy?", "leave_scores"),
                ("When can a head use uncertain information?", "leave_risk"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "field_index",
        "width_index",
        "What the device actually paid",
        "An exact response has a scope",
        "A model can preserve a score exactly and still miss who did what. Test both the information that the writer preserves and the answer a person receives.",
    )


def budget_guide(b):
    y = b.section(
        "width_index",
        "Study 03   /   Additional evidence",
        "From a word to a device measurement",
        "What can a word still say on its way out? Follow one idea through its effect on the answer, its cost in arithmetic and a timing test on the device.",
        3,
    )
    sections = [
        (
            "The last message",
            (
                ("Which updates can still be reproduced exactly?", "once_more"),
                ("How much did the two messages improve real answers?", "once_effect"),
                ("Which gain belongs to diffusion?", "once_selector"),
                ("Would training on whole phrases do better?", "once_training"),
            ),
        ),
        (
            "Make the same choices less expensive",
            (
                ("Why do we pay for two widths at once?", "paid_widths"),
                ("How much can we gain from sorting twice?", "paid_sort"),
                ("Which batches can hold every request?", "paid_grid"),
                ("Is half the arithmetic actually possible?", "width_proof"),
            ),
        ),
        (
            "Check the time and the words",
            (
                ("Which implementation ran fastest?", "paid_trial"),
                ("Where did the rest of the time go?", "paid_timed"),
                ("Which reader gives the stronger quality control?", "paid_replies"),
            ),
        ),
    ]
    return linked_guide(
        b,
        y,
        sections,
        "reply_index",
        "catalog0",
        "Browse every page",
        "Measure each part at the same boundary",
        "The cost of choosing words, moving states and finding passages determines which arithmetic savings survive in a complete service.",
    )


def linked_guide(b, y, sections, back, forward, label_next, heading, detail):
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
    y = b.callout(y + 8, heading, detail)
    b.label(L, y + 25, label_next + "     >", 9.7, BOLD, TEAL, link=forward)
    b.label(R, y + 25, "Previous topics     >", 9.7, BOLD, TEAL, "right", link=back)
    b.stop(y + 28)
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

# Predict what someone will remember, then show the original words

**A simpler writer cleared the two numerical targets in a secondary comparison.** Against the earlier chapter specialist it gained 7.13 points in identification while giving up 0.16 points of ordered word overlap. The lower limits were +4.11 and −0.39. We required at least +4 and −0.5. The primary method, which made chapters compete with one another, missed both lower limits.

[Question](../VOICE.md) · [Learning](../VOICE-FIT.md) · [Selection](../VOICE-MENU.md) · [Mathematics](../THEORY.md#745-how-a-change-in-attention-moves-a-chapters-direction) · [Rebuild](../REPRODUCE.md#ih-predict-chapter-descriptions-and-choose-an-order-of-budgets)

## How the user gets a shorter account

An author may spend many paragraphs introducing a character, while a reader remembers one important decision. Encode source passages separately with BGE. Learn how to weight their directions so the average predicts a likely description of that chapter. A second forecast, based on the words, estimates how much an excerpt contributes to a human account. These estimates help choose intact passages from the edition. The user sees the original words in source order. No generated description is substituted for them.

The **direct writer** rewards a display for matching the expected account of its own chapter. It starts by choosing the 256-word view. It picks a subset of those passages for 144 words, then a subset of that for 64. Opening the views in increasing order therefore keeps every earlier word. The **balanced writer** instead makes scores compete across the entire book, so a good match to one account can reduce the credit available to other matches. Its validation choice builds up from the shortest view. Both use a half share of embedding scores along with the lexical score.

We fitted on 128 books and 7,623 descriptions. On 19 validation books the highest qualifying identification scores were 53.14% among eight balanced writers and 59.13% among eighteen direct alternatives. We [saved both choices](../output/voice-choice.json) before writing any test view. We committed [source positions](../VOICE-TEST-POSITIONS.sha256) before scoring them. The 15 test books have been used in earlier experiments. This is a comparison on familiar material.

## Finding a chapter from a full description

A separate MiniLM encoder matches a human description against the visible text of every chapter of its own book. There were 949 descriptions of 467 test chapters. Each book counts equally. Within a book each chapter counts equally, then each distinct description of that chapter. ROUGE-L measures ordered word overlap with the account. Neither test checks whether a passage captured the cause of an event.

| Words | Specialist | Balanced | Direct | Direct minus specialist, 95% interval | Direct overlap change |
|---:|---:|---:|---:|---:|---:|
| 64 | 37.57 | 42.01 | **48.08** | +10.51 [5.69, 15.28] | −0.33 |
| 144 | 44.91 | 46.23 | **54.78** | +9.87 [1.08, 20.11] | −0.07 |
| 256 | 57.29 | 48.07 | **58.29** | +1.00 [−6.41, 7.03] | −0.07 |
| **Mean** | **46.59** | **45.44** | **53.71** | **+7.13 [4.11, 9.39]** | **−0.16 [−0.39, 0.09]** |

All scores and intervals above are in points on a 100-point scale. We averaged the three levels within each book and drew the same 10,000 paired book resamples as for the primary test. The direct gain was positive in 14 books. Leaving out one book at a time gave gains between 6.79 and 8.32. The 256-word change alone remains uncertain. The direct comparison against the specialist was calculated after seeing the primary outcome. The interval does not account for investigating multiple alternatives.

[Primary targets](../results/voice_test_goals.csv) · [Primary contrasts](../results/voice_test_contrasts.csv) · [Secondary comparisons](../results/voice_secondary.csv) · [Validation](../results/voice_val_summary.csv) · [All test methods](../results/voice_test_summary.csv) · [By book](../results/voice_test_books.csv)

## Was the equation responsible?

| Same inputs with a change of decision | Identification | Ordered overlap |
|---|---:|---:|
| Balanced, building up from 64 | 45.44 | 13.61 |
| Balanced, planning 256 first | 47.55 | 13.36 |
| Balanced, independent at each width | 46.68 | 13.62 |
| Local derivative in place of finite change | 47.28 | 13.46 |
| Normalize each display separately | 46.09 | 13.60 |
| Direct match to own account, building up from 64 | 53.66 | 13.94 |
| Direct match to own account, planning 256 first | **53.71** | 13.87 |
| Reading forecasts without match credit | 44.93 | **14.52** |

Keeping the direction of planning fixed, removing competition gained **8.22 points** in identification. Changing the direct writer to plan backward then added just **0.06** [−4.21, 3.77]. The extra cost of balancing did not buy a better match. The [earlier strong lexical choice](DISTINCTION.md) with specialist credit achieved 50.53 identification and 13.63 overlap. The direct writer gained 3.19 [−2.21, 7.97] and 0.24 [0.04, 0.44] against that choice. A reliable lead over the strongest alternatives remains open.

The competition calculation did what its [bounds](../THEORY.md#747-what-a-round-of-simultaneous-changes-guarantees) promised. Across 557 rounds the bounds classified 314 as beneficial, 210 as harmful and 33 as unresolved for its *own* log score. The sum of the actual changes was 1,706.07 inside [1,656.50, 2,460.51]. For this writer the largest discrepancy in the direct score check was below $3\cdot10^{-14}$. Good numerical agreement is consistent with the wrong reading objective. Some additions also spend the budget on the two reading forecasts, even if they hurt the competition score. [Per round totals](../results/voice_test_rounds.csv)

## Can a longer view be less helpful?

Yes. From 64 to 256 words with the direct writer, identification improved in 148 chapters, stayed unchanged in 257 and fell in 62. Ordered overlap fell in 90. No earlier words disappeared. The three views averaged 61.48, 141.48 and 252.42 words, in 6.94, 12.28 and 17.62 separate runs. One display had **41** disjoint runs. Correctly identifying a chapter does not make an excerpt list a coherent summary. The independent balanced control discarded 4,488 earlier words across transitions.

[Reversals](../results/voice_test_changes.csv) · [Retention](../results/voice_test_retention.csv) · [Original task](../CHAPTER_RETRIEVAL.md)

## What is paid once?

- Encoding 793,752 source units across 162 books and 12,836,584 words took 2,089.50 seconds in the recorded CPU calls. The local source arrays used 612,912,720 bytes. Encoding the training accounts added 490.40 seconds. No evaluation descriptions entered this fitting step.
- The [11,361-parameter network](../results/voice_model.csv) took 54.15 seconds to prepare inputs and 44.90 seconds to fit. Its [fitting accuracy](../results/voice_fit.csv) rose from 53.29% to 73.57%. This used BGE to match training accounts against predicted directions, a different task and judge from the table.
- On the test books alone, 193.99 seconds of source encoding and 5.99 seconds preparing writer inputs precede the actual passage choices. Selection took 2.07 seconds for the backward direct writer, 1.18 for its forward counterpart and 1.76 for the forward balanced writer. The full evaluation of 15 new rules also involved common preparation and checks. Independent judging took 458.33 seconds and is unnecessary to open a view. These are one-thread study measurements while separate long-story work was in progress.
- For one rule, three packed masks per test book took **33,132 bytes across all 15 books** before containers. Reopening them requires the source edition, its boundaries and the requested level. Keeping only those masks would lose the words. A new arbitrary reading preference can require the larger record.

[Encoding](../results/voice_encoding.csv) · [Costs](../results/voice_test_cost.csv) · [Judge](../results/voice_test_judge.csv) · [Saved positions](../output/voice-test.npz) · [Secondary replay](../experiments/voice_secondary.py)

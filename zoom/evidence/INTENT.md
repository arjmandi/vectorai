# Can one answer be reused to answer a different question?

[Failure under edits](ALTER.md) · [First repair](../FOLLOW.md) · [Second repair](../INTENT.md) · [Decision fixed before grading](../INTENT-READ.md) · [Two-turn timing contract](../SECOND.md)

**Yes, when we keep facts in addition to the answer.** Suppose a reader follows two links to find the birthplace of the person who directed a film. If the next question asks for the director, the first link is already the answer. If a reader has compared two dates, it can reuse the dates to compute a different comparison. Neither request can be answered reliably by copying the old text.

This is a test of the operations in [Ho et al.'s edited questions](https://aclanthology.org/2023.findings-eacl.87.pdf#page=7). The reader is specialized to the original task's 34 relations, possible operations and ten supplied articles per question. We know the outcomes on earlier versions of this public benchmark. The result is exploratory.

## Where the first attempt failed

[The old reader](../results/follow_grade.csv) scored 86.55% text-only exact match on the originals and 36.49% on the edits. It expected a chain or a comparison even when the new question explicitly asked for one property. We added one-step questions, reverse comparisons and checked reuse. The [first two syntactic fixes](../FOLLOW-GRAMMAR.md) changed two ordinary records and zero edited predictions in each writer. The code and outputs of the first attempt are preserved separately.

| First extension, all 12,576 edited questions | Exact answer | Token F1 |
|---|---:|---:|
| Return the earlier answer | 5.57 | 8.80 |
| Original reader, new question | 36.49 | 39.34 |
| New operation, fresh read | 53.83 | 56.66 |
| Same grammar, simpler local model | 53.82 | 56.61 |
| Compatible stored facts, read again on a miss | 54.37 | 57.10 |

Only 2,405 requests were recognized as one-step operations. On these, the fresh direct quote achieved 90.98% exact, the related article title 81.62%, and an estimated preferred spelling of that title 88.77%. The prior quoted fact with fresh fallback reached 93.76%. Of all 12,576 requests, **6,345** were answered using prior facts. Their accuracy was 98.12%. The remaining 6,231 scored just 9.81%. The original wording lost 0.65 points. [Paired uncertainty](../results/follow_effects.csv) · [Official answer checks](../results/follow_verified.csv) · [Coverage and distinct texts](../results/follow_report.csv).

## The main correction

The training data sometimes answer a request for a parent through a different parent and a spouse. A direct, explicitly named fact can be preferable. Some comparison forms require a person's name despite starting with a word normally announcing a yes/no question. Some subjects appear without the qualifiers in their article headings. We revised the question recognizer using **no fitted test examples**. We inspected a diagnostic tenth of the questions with article names replaced where possible, counted missing patterns, examined the original training grammar and wrote general rules. The scores of earlier readers on this benchmark were already known.

[The new compiler](../src/intent.py) tries exact subjects, qualifiers, training names, article introductions and a bounded spelling match. It checks whether the explicitly requested property fits a direct projection. For comparisons it separates the requested operation from the properties of the subjects. It can recover the property path by matching the normalized instruction to a training pattern. A changed comparison still has to execute on the quoted operands. [The service](../src/intent_live.py) accepts a saved claim only against a matching source version and compatible typed request. [The proof](../THEORY.md#373-a-syntactic-change-is-evidence-about-the-question-not-its-answer) explains the limits.

| Outside the diagnostic tenth and first four examples, 11,277 requests | Exact answer | Token F1 |
|---|---:|---:|
| Copy previous text | 5.38 | 8.67 |
| Previous grammar, fresh | 54.06 | 56.92 |
| **New grammar, fresh** | **90.40** | **93.56** |
| Allow identical question cache only | 90.39 | 93.55 |
| Reuse only single-property facts, otherwise fresh | 92.57 | 94.81 |
| **Reuse compatible facts and comparisons** | **92.58** | **94.82** |
| Same reuse privileges, local writer | 92.34 | 94.53 |

[All groups and policies](../results/intent_grade.csv). The responder reused evidence in 10,793 of the 11,277 cases. The new answer text changed against a fresh read on 349 questions. There were 278 gains in exact match and 32 losses. Only one additional exact answer came from reusing comparisons once single facts could already be reused. A computation benefit is a separate question.

| Planned exact-match comparison | Difference in points | Adjusted interval |
|---|---:|---:|
| New grammar versus the first extension, fresh | +36.34 | +27.34 to +43.95 |
| Reuse versus fresh | +2.18 | +1.22 to +3.29 |
| Reuse versus local reuse | +0.24 | −0.08 to +0.70 |
| New versus original on all unchanged requests | −0.69 | −0.99 to −0.50 |

[Paired comparisons](../results/intent_effects.csv) use 5,000 resamples of the original shared-title components and a correction for four tests. The remainder contains 6,474 components, the largest covering 2,545 requests. An interval from this procedure does not account for prior rounds of design. Many of the same question patterns recur. **The main gain came from what the question means and what evidence can be reused.** A difference in exact match attributable to the field alone remains uncertain.

## What breaks next

- **New wording.** On the 2,024 remaining cases with a normalized pattern absent from the diagnostics and first four items, reuse scored 82.81% exact. This includes all 204 empty answers in the remainder. Unrecognized proper names can create new patterns. This slice is not an independent natural-language test.
- **Unseen content.** Of 3,477 remaining cases with no referenced source observed in the writer's fitted examples, 89.79% were exact. This condition does not remove other training examples about similar properties.
- **Misses and regressions.** Reuse hits scored 95.23% exact. The 484 misses scored 33.47%. Across all original requests the new grammar scored 85.86% versus 86.55%. Using the old two-step rule where available got back to 86.51%, but the fresh edited score fell from 90.35% to 76.34%. More history is not automatically safer.
- **Scope.** On all 12,576 edits the authors' [independent scorer](../results/intent_verified.csv) confirmed **90.35% exact and 93.51 F1 fresh**, and **92.55% and 94.80 with a previous response**. [Ho et al., Table 4](https://aclanthology.org/2023.findings-eacl.87.pdf#page=7) reported 37.09% exact and 46.07 F1 for the best of their four systems. The fresh result uses the same public task after studying it. The history result uses additional information. Neither establishes a best general model for unfamiliar prose.

[Per-operation coverage](../results/intent_report.csv) · [Forecasts with no answer labels in the reader](../experiments/intent_run.py) · [Grading](../experiments/intent_grade.py) · [Reproduction](../REPRODUCE.md#cm-execute-a-new-request-on-the-same-book-of-evidence)

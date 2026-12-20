# Supplying the correct history did not fix the first failure

On **36 MuSiQue-Ans contexts with exact source wording**, replacing every previous response by the correct answer changed 28 of 41 dependent prompts and 16 output intervals. One step was gained and two were lost. Verification fell from **22 to 21 of 78 steps**. Both versions completed the same five chains. On 24 of the 31 failed chains the first step was already wrong, before any earlier response could interfere. Five others first failed on step two and two on step three.

[Source-group results](hop-held-fixed-cascade.csv) · [Prompt excerpts, responses and paired estimates](hop-held-fixed-cascade.json) · [Intervention](hop_cascade.py) · [Checks](test_hop_cascade.py) · [Registered field comparison](hop-held-fixed.md)

This is a post-score intervention on the raw-wording reference. It starts with the original 20 paragraphs and recomputes the original question and the structured responses. Every saved reference trace reproduced before any intervention. The second pass uses the same fixed head with each earlier placeholder filled by the previous annotated answer. The grader runs both passes. The deployed reader never receives this information. There are no new compressed competitors or extra bytes in the original comparison.

| Outcome | Predicted history | Correct history | Change, points | Paired 95% | Simultaneous 95% |
|---|---:|---:|---:|---:|---:|
| Verified steps / 78 | 22 | 21 | −1.282 | [−6.329, 2.941] | [−7.353, 3.704] |
| Verified final steps / 36 | 8 | 6 | −5.556 | [−15.625, 0] | [−17.857, 0] |

The exploratory limits use 10,000 paired resamples of the 19 source groups, seed 505137, with Bonferroni adjustment for these two outcomes. Neither change is resolved. The two passes took 258.17 seconds including preparation with peak RSS 912,818,176 bytes.

## All three changes in verification

* **276.** With “Ronda, Spain” the next step returned the required 1065. Replacing it by the annotated “Ronda” yielded 1151.
* **1052.** Asking for the source of Gariep Dam elicited the annotated “Thaba Putsoa”. With Orange River in the prompt the head extracted “The course and watershed”.
* **1500.** A duplicated “ABC and ABC” led to “CBS, and NBC”. Substituting NBC for the second ABC recovered exactly “CBS”. This was an intermediate step. The first step remained wrong.

## Why a corrected history cannot repair a whole chain

Suppose the answer head and prompt expansion are deterministic and both runs see the same passage. Assume verification of a step implies that its predicted string, after trimming, equals the annotated string used in later prompts. The original question runs separately. Before the first missed step, every earlier answer is verified, so replacing it by its trimmed annotation makes no change to any subsequent prompt up to and including that first miss. By induction the same query produces the same span and the same verification decision at each of those steps. The first miss therefore cannot move. If every step succeeded, the same argument applies through the end.

This gives an exact constraint for this interface. Correcting previous answer strings alone cannot increase or decrease the number of **fully verified chains**. It can change later steps, including the final one. It need not hold for an intervention on the evidence, an update to the model's internal state, or an interface that accepts paraphrases and passes those paraphrases downstream.

The [compressed failure audit](hop-held-fixed.md#one-wrong-piece-in-each-missing-neighborhood) identified a punctuation defect on item 1500. This separate intervention used exact punctuation throughout. It shows that the question formulation alone can change whether CBS is extracted. For a test measuring information preservation, keep the full-state reference, first error, downstream response and complete chain as separate outcomes. Improving the inverse cannot by itself resolve the failures seen with exact inputs.

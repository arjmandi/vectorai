# Can an adaptive reader guarantee every level with a minimum set of reviews?

The earlier [two budgets](evidence/BIDS.md) study showed a moderate advantage in coverage over a fixed depth, with inconclusive results against stronger comparisons. A quarter of a review budget still changed answers. The [editor clock](results/edit_cost_test_summary.csv) found a further obstacle. Buying fewer comparisons in many calls was slower. These outcomes motivated this additional design. The novel evidence panel has already been used. Treat any quality comparisons as exploratory.

## 1. Science

The display consists of complete paragraphs shown in original book order. At each increasing word limit keep everything already selected, visit the other paragraphs in descending priority and admit each if it fits. A cheaper paragraph may fit even if a more relevant one did not. The order of the selected paragraphs *inside a level* need not be recovered. Every paragraph has an independently attainable interval of possible priorities before review, including the endpoints. Some are known exactly from cheap features. Reviewing a paragraph fixes its priority. Ties follow a stable address index.

What is the least total review cost that proves the exact displays for all requested levels, when all true responses are known to the auditor? Does an online strategy come close without seeing unpaid responses? Seek necessary and sufficient conditions. Include the difference between protecting one view, independent views and a nested sequence. Examine whether a quality-preserving change in the width of the intervals makes verification practical.

[Query-competitive sorting](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.MFCS.2019.7) and [sorting with predictions](https://ijcai.org/proceedings/2023/0619.pdf) study ordering with uncertainty. [Knapsack under explorable uncertainty](https://arxiv.org/abs/2507.02657) asks to identify an optimal or approximately optimal profit packing. Our output is membership under a specified greedy rule with earlier admissions locked. An optimum for total profit or a near-sorted permutation is a different target. No general novelty or competitive-ratio claim follows from this design.

## 2. Architecture

Keep the entire 512-candidate bank with at most 32 paid replies from Ettin 400M. Retain the 10 response bins learned on the fitting titles. Construct tables using only the cheap data.

- Use the existing local Bayesian forecast after each possible bin as a baseline with known attainable bounds. Also consider the local feedback regressor at bin medians.
- The full relative-score teacher depends on all responses. Construct one conditional function per reviewable position by integrating over *hypothetical* others from the fitted finite channel, subject to the given reply in that position. Use averaged responses over a fixed Sobol grid. Also include the simple plug-in mean, the pointwise forecast and a blend. A relative-score teacher run on the actual 32 replies remains the quality control. The new function is a different law. Never present its certificate as a way to reproduce the unrestricted teacher.
- Limit changes around a central forecast with a fixed radius or retain every possible value. Inspect the loss, decision changes and the corresponding lower bound. Keep a direct sort of the same table with all reviews and the earlier full, no-review and quarter-budget comparisons.

## 3. Engineering and evaluation

Use training models fixed in earlier studies, choose on the eight development titles and retain all 20 test books for work. Study a single 1,024-word limit and the nested progression of 256, 512, 1,024 and 1,536 words. Require exact agreement at **every** level with the corresponding fully paid rule. Verify hindsight minima by independent enumeration for small problems and repeated solves against an independent integer optimizer on sampled real instances. Expose lower bounds and any failure to close a search gap. Compare the plain upper-bound approach, inexpensive orderings and forecasts of which observation can matter. No policy sees an unpaid response. Record total reviews, true model input tokens, rounds, worst-case bills and frequency of skipping an entire call. Compare theory with actual timing separately.

Retain the same 1,861-request 19-title primary, all-question and four-source sensitivities, paired title intervals and grouping of linked titles for timing. Report primary 1,024-word complete and fraction metrics with equal title weights and the development criterion of complete plus half fraction. Include shorter and longer views, nesting cost and whether the fully observed law is within one point of the strongest previous full reference. Make direct controls competitive. A reduction in paid observations does not imply a reduction in total runtime.

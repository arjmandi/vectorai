# How much could better selection recover?

[Predeclared diagnostic](../PEONY.md) · [Actual answers](FREESIA.md) · [Proof](../THEORY.md#945-what-nesting-costs-on-a-finite-set-of-actual-answers) · [Paired limits](../results/peony_summary.csv)

**Pointing a better reader at the right evidence and learning to choose among available replies are separate problems.** The current reader scores 15.09 F1 on average across 48, 112 and 224 words. An ideal selector with the answer key could reach 23.47 without dropping any earlier source position. Permitting earlier words to disappear raises the ceiling by only a further 0.90. No method in this analysis can use the answers to make a real decision.

## Hold the source and decoder fixed

For each of 1,800 questions on 60 familiar books, retain the literal displays from all 222 protected policies and the existing short reply to each display. Merge identical addresses within each width. Link a short display to a longer one exactly when the longer keeps all the earlier words at their original positions. Switching between policies is then legal. No answer is regenerated. We separately test the registered, already nested policies with no switching. Later views may contain gaps with explicit source breaks. Each joint solution uses one response per view. This is not a single combined answer assembled from multiple prompts.

An [independent check](../experiments/peony_exhaust.py) rebuilt the sets of individual positions, measured token F1 with a sorted intersection and tried **all 1,761,705 legal paths**. It matched [1,500 book totals](../results/peony_exhaust.csv) against the dynamic program within $10^{-10}$. We also recovered all 222 policies' earlier answer and source totals. Bounds describe these particular choices and this one generator. They do not bound what a larger reader or a different retrieval system could achieve.

| Who chooses? | Mean answer F1 | What is required? |
|---|---:|---|
| Actual selected method | 15.09 | One frozen rule, with nesting |
| Answer key, one earlier nested policy per question | 22.55 | No switches within the question |
| Answer key, switching while retaining earlier words | 23.47 | Only compatible whole displays |
| Answer key, independent choices | 24.37 | Earlier words can disappear |
| Answer key, nesting and preserving every achievable support hit | 22.57 | Never sacrifice a hit that was available at that width |
| Answer key, the preceding constraints plus no F1 decline when feasible | 19.96 | Fall back to the current path for all 70 infeasible questions |

Differences are in F1 points. The nested ceiling exceeds the actual method by 8.388 (paired 95% limits +7.880 to +8.910). Of that room, 7.462 (+6.992 to +7.943) exists within the earlier registered paths, with a further 0.926 (+0.814 to +1.043) from switching. Allowing nonnested choices gains 0.900 (+0.800 to +1.001) beyond the nested ceiling. Requiring every available hit instead costs 0.901 (+0.746 to +1.072) on the nested ceiling. These are reselected **per-question** attainable differences under reference access. We resampled whole books 10,000 times.

## Two obstacles in the same graph

| Words | Average displays | Distinct normalized replies per question | Reachable source hits | Best independent F1 | Cases where attaining best F1 sacrifices an available hit | Any exact reply |
|---|---:|---:|---:|---:|---:|---:|
| 48 | 13.70 | 4.32 | 848 | 23.74 | 107 | 5 |
| 112 | 23.34 | 4.53 | 1,197 | 25.07 | 128 | 6 |
| 224 | 27.58 | 4.20 | 1,315 | 24.32 | 89 | 5 |

Every level has 1,800 requests. An exact reply means normalized word equality with the full reference. It is an unusually strict measure on long, free-form answers. Even the best reply had zero token overlap for 290, 241 and 274 questions respectively. This illustrates both an answer limitation and a reason to require separate meaning tests.

- **There is a choice problem.** A nested alternative could improve at least one of the six scores without hurting any on 1,279 questions. On 279 it could improve answer F1 at all three widths without reducing any source hit. On just two could it strictly improve *both* scores at all levels. Binary hit scores cannot rise above one. The goal concerns paired average gains, so these two cases are not a bound on the overall number of useful changes.
- **There is a compatibility problem.** A nested path achieved every available hit for all 1,800 questions. At a width where no method could find the phrase, this condition gives no credit and imposes no extra constraint. There were 3,360 possible hits across 5,400 displays, versus 2,977 actual hits. A path reaching all three independently best F1 scores existed for 1,317 questions, falling to 1,188 with every available hit also required. Optimizing F1 and then requiring all possible hits cost some F1 for 248 questions.
- **Stability is a weak test by itself.** F1 could stay level or rise on 1,793 questions and do so while retaining all achievable hits on 1,730. A consistently wrong answer counts as stable. The fallback score of 19.96 keeps every infeasible request and estimates how much room remains under the extra condition. It gives the answer key to the selector and can still decline on those fallback cases.

[Whole-book totals](../results/peony_paths.csv) · [Results at each scale](../results/peony_levels.csv) · [All limits and denominators](../results/peony_summary.csv)

**Decision.** Improving the per-question estimate of a particular display's value has more room than relaxing nesting. Test [response agreement and direct alternatives](../POPPY.md) on identical inputs without any answer-key supervision on these books. To go beyond the menu, measure when a more capable reader changes an answer even if the physical evidence does not change.

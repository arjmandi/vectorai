# Can a reader keep all the passages needed for an answer?

[Study](../FABLE.md) · [Data and budgets](../FABLE-READ.md) · [Predictors](../FABLE-FIT.md) · [Rules](../FABLE-TEST.md) · [Derivation](../THEORY.md#756-representing-required-passages-as-a-flow) · [Reproduce](../REPRODUCE.md#ik-predict-all-required-sections-of-a-story)

**Yes for many questions. The equation helped us find an optimal display quickly. Its forecast of which passages belong together contributed little to the quality of that display.** The primary test against a learned direct method failed. The engineering test passed. The two results are compatible because we can solve an inaccurate forecast exactly.

## What went into the field?

An educator asks about a story. A character might promise something in one section and break the promise in another. Showing either passage alone could be insufficient. Suppose the required passages are a random set, written in increasing order of their addresses. A model predicts a start distribution $a$, a strictly forward transition matrix $B$ and probabilities of finishing $e=1-B\mathbf1$. These numbers depend on the question and on comparisons with the story. We never use the supplied answer as an input.

Give section $i$ visibility $x_i$, and let $D$ be the diagonal matrix of those visibilities. Mass passing through visible sections flows according to
$$
p'=p(BD-I),\qquad c'=pe,\qquad p(0)=a^\top D,\quad c(0)=0.
$$
The limit $c(\infty)=F(x)$ is the predicted probability of seeing every required section when the switches are zero or one. [The forward and backward sums](../THEORY.md#757-a-gradient-for-revealing-sections-together) give the gradient of $F$. Split each possible chain's probability equally among its members by integrating that gradient. The resulting credits put an upper bound on the predicted completion of any display. They let us reject whole groups of choices when even their most optimistic score falls short. The [compiled search](../native/fable.cpp) uses those bounds and an exact optimization for the first two levels. No image, rasterization, diffusion model or pixel count enters this calculation. A change of width controls the amount of the source we show. No new information appears in the stored forecast.

## The test on new stories

The [FairytaleQA authors](https://aclanthology.org/2022.acl-long.34/) supply questions and section marks. This is a new test of finding those marks, distinct from scoring a free-form answer. After fitting on 232 stories and choosing methods on 23 other stories, we fixed the addresses before grading 1,007 questions from the last 23 stories. We use 52,546 source words in those stories. Every wider display must preserve **all** earlier source text. Each section is indivisible. A perfect locator is also charged both limits.

| Maximum sections and words | Mean words shown | All marks found | All marks, equal story weight | Selected direct method | Could fit, even with perfect information |
|---|---:|---:|---:|---:|---:|
| 1 and 200 | 123.35 | 502 / 1,007 | 52.02% | 51.95% | 662 / 1,007 |
| 2 and 400 | 289.38 | 798 / 1,007 | 82.42% | 81.84% | 982 / 1,007 |
| 4 and 800 | 580.96 | 914 / 1,007 | 92.20% | 92.32% | 1,006 / 1,007 |

Counts and story-weighted percentages can move in opposite directions. The direct method recovered all marks on 913 questions at the last width. It did slightly better on the average story. Of 93 failures of the widest field display, **92 could have fit**. More room alone cannot explain the errors. With unlimited words at the same section counts, mean success across widths rose from 75.55% to 81.97%. Most of this gain came at the first level.

The primary contrast was **+0.18 percentage points** over the direct method, with a paired 95% interval from **−0.26 to +0.67** over 10,000 resamples of stories. Four stories improved, three lost and sixteen tied on the three-level mean. The last width lost 0.12 points. Neither condition for the proposed advantage passed. The [validation choices](../output/fable-choice.json) paired a first-location model and halved continuation odds with a direct optimizer of summed first-location probabilities. Removing the three questions whose normalized wording was present in other splits leaves a difference of +0.17 points.

| Method with access to the same inputs or a subset | Average complete recovery |
|---|---:|
| BM25 | 64.47% |
| Separate BGE vectors | 59.49% |
| Per-token matches with BGE | 67.35% |
| Joint MiniLM score in rank order | 69.60% |
| Reciprocal rank fusion | 68.48% |
| Learned first mark, rank order | 73.24% |
| Learned first mark, optimized nested sum, selected direct | 75.37% |
| First and subsequent marks, optimized completion | **75.55%** |
| Marginals from that same model, optimized nested sum | 75.77% |
| Learned uniformly sampled mark, optimized nested sum, best direct in hindsight | 75.77% |
| Fresh optimization of completion without nesting | 75.55% |
| Every mark located correctly whenever it fits | 88.52% |

The full model beat the raw joint score by 5.94 points [3.67, 8.35] and its own marginal ranking by 2.27 [0.61, 4.17]. The strong additive controls show that optimizing under the budgets accounts for much of the apparent improvement. Fresh optimization gained 0.004 points over nesting on average but dropped earlier words on 11.56% of first enlargements and 5.42% of second enlargements by story weight. The nested views never dropped an earlier word.

**The difficult distinction is between one useful passage and the whole answer.** Only 87 test questions needed several marked sections. On those, mean recovery of at least one mark was 79.46% and complete recovery was 30.73%, with a 57.85% ceiling across widths. At the widest setting, 81 of 87 showed some support, only 48 showed it all and 86 could have fit. Implicit questions averaged 64.84% complete across widths, prediction questions 39.84%. The [detailed results](../results/fable_test_summary.csv) retain all origins and denominators. These groups are small. A complete address is still no guarantee of a correct answer.

## Which part became cheaper?

| Inputs to the planner | Path forecast | Selected direct | Sets scored, out of 42,961,153 | Time ratio against unrestricted search |
|---|---:|---:|---:|---:|
| Words and layout | 71.82% | 71.92% | 317,322 | 47.15× |
| Plus separate encodings | 74.62% | 74.99% | 327,062 | 47.02× |
| Plus joint comparisons | 75.55% | 75.37% | 311,711 | 48.34× |

For the primary comparison the screened method included 305,116 early sets, evaluated 15,169 bounds and made 4,029 cuts. It scored 0.726% of the sets. Both methods returned identical scores and addresses on all 6,042 test combinations of question, input budget and cap regime. They also agreed on all 27,675 validation combinations across the nine path laws. Seven shuffled rounds of the compiled routines on the primary test yielded **8.88 ms** (8.73–9.21) against **429.11 ms** (427.71–449.84) for all 1,007 questions. These are medians after a warmup on a single CPU thread. Grouping by story and starting with the same probability arrays isolates the display calculation. The worst-case search can still be quartic.

The first use is expensive. The test recorded 14.55 s preparing separate section vectors, 2.73 s encoding queries, 0.12 s scoring them, 316.80 s for 20,364 joint comparisons including setup and 1.11 s computing features and predictions for the joint model. These are separate runs on a shared machine. They do not measure live service latency. Compared with the selected separate-encoding direct method, paying for the joint model and using the path law gave **+0.56 points [−0.17, +1.29]**. Paying this cost for every new question is hard to justify here. Keeping a question's three addresses lets us reopen its existing views without new inference. We still need the text or a separate decoder for the words themselves.

[Choices and validation estimates](../results/fable_val_goals.csv) · [Paired comparisons](../results/fable_test_contrasts.csv) · [Primary and secondary tests](../results/fable_test_goals.csv) · [Input costs and quality](../results/fable_test_budgets.csv) · [Work](../results/fable_test_work.csv) · [Timings](../results/fable_test_clock.csv) · [First encoder](../results/fable_bge.csv) · [Joint encoder](../results/fable_msmarco.csv) · [Predictors](../results/fable_joint_scores.csv) · [Verification](../FABLE-TEST-REPORT.sha256)

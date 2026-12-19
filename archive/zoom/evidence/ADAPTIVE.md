# Who should get the next unit of computation?

**Spend a shared budget on the questions most likely to benefit.** A model can be uncertain about an answer that no passage in its shortlist can fix. Another model can confidently send a reader to the wrong passage. A prediction of the benefit of *each available action* answers a different question from a prediction of confidence.

These experiments use all 10,570 SQuAD 1.1 development questions, searching a common pool of 2,067 paragraphs. Answer F1 is token overlap with the best acceptable reference. Hit means the winning paragraph has the correct source identity. The 440 late cases have a correct paragraph initially in positions 4–8. Questions absent from the eight candidates still count in the overall results. A separate set of 3,000 adversarial questions tests transfer. The latter is a stress test with its own sources and distractors. See the [panel definitions](../PROTOCOL.md), [service measurements](SERVICE.md) and [full commands](../REPRODUCE.md). Differences below use percentage points. The intervals condition on the trained models, selected policies and realized allocation. Repeated analyses of these panels make follow-up results exploratory.

## 1. Scientific question · How much work is unavoidable?

[Section 85](../THEORY.md) defines a linear program over a finite set of actions. Each row is a request. Each action has measured work and outcomes. Minimize average work subject to simultaneous floors on F1 and correct source. The price of a call is its input tokens, plus 20 per check and 16 for a request using checks. These are comparison units. The prices do not include the common encoder and do not measure seconds.

A static mixture draws an action without looking at the request. A clairvoyant mixture can use the outcomes for *that particular request*. An action in either case can itself be a conditional checking policy. For a vector of nonnegative quality prices $\lambda$, every feasible solution costs at least

$$
\lambda^\top b + \frac1N\sum_i \min_a (c_{ia}-\lambda^\top y_{ia}),
$$

where $b$ is the target, $c$ is work and $y$ is achieved quality. Subtract the quality constraint multiplied by $\lambda$ and minimize independently to see the bound. A feasible mixture gives an upper bound. [The implementation](../src/quality_cost.py) computes both. At one point below the eight-read F1 and hit targets, the bounds agree to rounding.

| Admissible choices | Best static cost | Best with hindsight | Checks skipped with hindsight |
|---|---:|---:|---:|
| All widths and rules | 144.62 | 18.81 | 84.31% |
| Only fixed depths and direct acceptance | 183.21 | 18.81 | 84.31% |
| Full width only, plus acceptance | 213.75 | 32.99 | 83.78% |
| At least one check | 144.62 | 109.58 | 0% |
| All rules and an extra floor for late evidence | 151.09 | 18.86 | 84.44% |

[Oracle inputs](../results/action_menu_test.csv) · [Primal and dual values](../results/action_oracle_test.csv) · [Original question](../ACTION_COST.md)

Two implications are actionable. An expensive first check consumes most of the available savings. A reliable estimate of **which** questions to leave alone matters more here than choosing a clever exit rule after that check. The gap between 144.62 and 18.81 is an opportunity under clairvoyance. No deployable reader in the study reaches 18.81. The lower bound applies only to this menu and the observed questions.

## 2. Architectural question · Which observations buy information?

The first stage stores compressed document-only representations and proposes an answer span and a source. The second predictor can receive more than the first model's confidence. A question and passage provide a matrix of positive affinities $W$. Write $C$ for row-normalized $W$ and $D$ for row-normalized $W^\top$. Each passage token can ask the query tokens for information and receive a response. Use a hidden signal $X$ and $\alpha=0.75$.

$$
\dot Z=(1-\alpha)X+\alpha CDZ-Z,\qquad
Y=CDZ^*=C(I-\alpha DC)^{-1}(1-\alpha)DX .
$$

Detailed balance makes this a gradient flow in the passage-degree metric. The equivalence follows from $(I-\alpha DC)D=D(I-\alpha CD)$. A question of $m$ tokens needs only an $m$-dimensional solve. On a synthetic 2,048-by-16 case, a full dense solve took 44.42 ms, the reduced solve 0.1685 ms and one interaction 0.0404 ms. This is a [kernel comparison](../results/question_scale.csv). The [mathematical checks](../QUESTION_FIELD.md) and the [construction](../THEORY.md) describe what the solver computes. A single interaction is cheaper and can supply much of the same predictive signal.

### Teacher supervision versus propagation

The [training study](../DISTILL.md) obtained 74,546 teacher responses on 37,273 questions, each with a relevant and a competing paragraph. It taught a cheaper model to approximate the teacher's distribution over span boundaries. The training questions may have been seen by the teacher. The result below asks how well the proposal can answer **without a full span check**.

| Proposal | Answer F1 | Difference from distilled equilibrium, expressed as equilibrium minus this row |
|---|---:|---:|
| Original head | 68.51 | +2.67 [2.15, 3.18] |
| Query field with hard labels | 69.65 | +1.52 [1.19, 1.84] |
| Distilled local head | 70.35 | +0.82 [0.45, 1.22] |
| Distilled single interaction | 71.13 | +0.04 [−0.17, 0.26] |
| Distilled equilibrium | **71.17** | — |

[Paired comparisons](../results/heads_test.csv). On [adversarial inputs](../results/heads_adv.csv) the equilibrium scored 14.81, versus 15.15 local and 15.10 with one interaction. The support for training on the teacher is stronger than the support for solving to equilibrium. The best bare proposal is still more than 12 points behind the checked reader on ordinary inputs.

### Predicting the value of more work

One model predicts 162 changes in answer F1, paragraph hit and related outcomes. A rank-16 approximation retained 95.30% of training variation for the single forecast. [Training](../results/action_training.csv). Good representation of these training outcomes did not calibrate the price of further work on unseen articles.

With a price selected on the check set, the single model accepted 2.03% immediately, used 181.32 tokens and scored 84.31 F1. Adding a distilled field head led to 3.59% acceptance, 169.61 tokens and 84.17 F1. It cost 211.39 charged units. A price selected *after seeing test outcomes* could have reduced the latter to 111.01 and the fixed-depth variant to 105.37. The latter two numbers are diagnostics only. [Selected](../results/action_test.csv) · [Retrospective](../results/action_hindsight_test.csv). This motivated enforcing a hard cap on an actual queue.

## 3. Engineering question · Can a queue meet its budget exactly?

Give each batch of $n$ questions at most $96n$ **unpadded verifier input tokens**. A request can accept the cheap span, or verify 1, 2, 4 or 8 candidates using one of four widths (64, 96, 128 or the entire available window). This gives 17 known-cost choices. Count question and special tokens on every check. All questions already paid for the common search and first predictions, outside this budget. A single user can receive more than 96 tokens. The limit is a batch total.

For each choice predict the increase in F1 plus a weighted source-hit increase. In decreasing order of marginal value per token on the upper hulls, buy work until the budget binds. This gives a fractional upper bound and an affordable rounded solution. [Section 86](../THEORY.md) shows that the difference between the two bounds eliminates decisions too expensive to belong to an optimum. Keep surviving alternatives, including off-hull choices. A dynamic program over the remaining capacity gives the **exact optimum for the integer-valued predictions**. Its mean loss from rounding the input utilities is at most $2^{-20}$. The theorem says nothing about forecast errors.

[Budget definition](../HARD_BATCH.md) · [Native implementation](../native/allowance.cpp) · [Exhaustive tests](../tests/test_allowance.py) · [Source checks](../HARD_READ.md)

### Primary comparison at 96

The allocation received no reference answers. We used 83 batches in a hashed order, with up to 128 requests in a batch. All 83 stayed below the limit, including the final batch of 74. The last row is a reference with a different cost. The mixture uses the best test-set mean F1 achievable by randomizing over the same fixed actions at equal mean cost. It need only meet the average in expectation.

| Policy | Mean tokens | F1 | Source hit | Late hit |
|---|---:|---:|---:|---:|
| Unused quota stays with the request, two predictors | 77.66 | 80.28 | 87.65% | 41.82% |
| Best static mixture in hindsight | 95.99 | 80.91 | 87.64% | 41.82% |
| Low confidence first | 95.81 | 81.26 | 87.65% | 42.05% |
| Share using one predictor | 95.99 | 82.75 | 89.35% | 50.00% |
| Share using two predictors | **95.99** | **83.28** | **89.45%** | **52.27%** |
| Eight original full reads | 1,492.61 | 83.44 | 88.23% | 55.23% |

[Realized work](../results/hard_batch_test.csv) · [Mixture](../results/hard_batch_test_controls.csv) · [Paired article bootstrap](../results/hard_batch_test_diff.csv)

The two-predictor allocator improved F1 by **2.37 points** [1.85, 2.85] over the equal-cost static mixture and **2.02** [1.56, 2.44] over prioritizing low confidence. It used 0.941 checks per request, accepted 22.33% without any check and gave 95% of requests at most 223 verifier tokens. Relative to the full eight checks it used 8.50× fewer calls and 15.55× fewer verifier tokens. F1 changed by −0.16 [−0.77, +0.50] and source hit by +1.22 [+0.59, +1.86]. Both overall metrics therefore clear the one-point tolerance in this replay. The 440 late cases lost 2.95 points [−8.39, +3.36]. The cap alone does not protect them.

### What changes the result?

* **More input or an equilibrium?** Adding a predictor improved F1 by 0.53 [0.24, 0.84] in the original comparison. Holding the source weight at 0.125 and retraining each alternative, the distilled equilibrium led the local head by 0.08 [−0.17, +0.35] and trailed one interaction by 0.06 [−0.30, +0.19]. [Controlled ablation](../results/second_test_diff.csv). The demonstrated gain comes from using additional predictive information and allocating work. The experiment does not isolate a benefit from an equilibrium.
* **Exactness or good rounding?** [Allocation alone](../results/hard_batch_test_cost.csv) took 19.94 ms over 83 batches, versus 466.44 ms for the full program and 8.74 ms for rounding. Pruning recovered the same optimum. Rounding changed F1 by less than 0.01 points. Exact allocation is useful for a known optimum. The cheaper approximation is competitive here.
* **Stronger distractors?** [Adversarial results](../results/hard_batch_adv.csv) at 96 gave 23.30 F1 versus 24.98 for the eight checks, **−1.68** [−3.28, −0.13]. Source hit rose from 54.23% to 59.17%. The difference from the best fixed mixture at the same work was −0.31 [−1.21, +0.56]. [Paired differences](../results/hard_batch_adv_diff.csv). A reader can select the right paragraph and still extract an incorrect span.

### How much would restoring the difficult cases cost?

| Mean cap | Ordinary F1 | Advantage over static | Ordinary late hit | Adversarial F1 | Adversarial late hit |
|---|---:|---:|---:|---:|---:|
| 64 | 81.62 | +3.52 | 47.95% | 22.14 | 15.81% |
| 96 | 83.28 | +2.37 | 52.27% | 23.30 | 18.38% |
| 128 | 84.01 | +2.23 | 53.86% | 24.21 | 20.94% |
| 160 | 84.42 | +1.96 | 56.59% | 24.95 | 23.50% |
| 256 | 84.57 | +0.58 | 60.00% | 26.08 | 23.08% |
| Eight full checks | 83.44 | — | 55.23% | 24.98 | 22.22% |

The 160-token row recovers the *point estimates* of both late hit rates and comes within 0.04 points of adversarial reference F1. At 256 both panels beat the original eight checks in F1. The adversarial advantage over the equal-cost mixture is still inconclusive (+0.25 [−0.20, +0.76]). The higher caps are exploratory sensitivity checks. Choosing the most attractive one after seeing these data would require fresh evaluation.

## 4. A different contract for the reader who opens three sources

Exactness for the winning answer and exactness of an expanded evidence list can have very different costs.

| Required view | Share of eight-read token work, cumulative | What the reader guarantees |
|---|---:|---|
| First | 26.41% | Exact winning membership for the bounded score |
| Three | 96.16% | Exact first and three-member sets |
| Five | 97.81% | Exact sets at all three visited depths |
| Eight | 97.81% | Include all eight candidates |

[Progressive membership ledger](../results/ledger_test.csv). There were no mismatches using this clipped score and policy. Even the hindsight lower bound for the complete sequence was 91.48% of full token work. To focus only on later candidates, assign each protected address a deadline at the first display depth where it could appear. Checking all 256 candidate subsets after the fact, it still takes at least [5.88 reads](../results/protected_views_test_minimum.csv) on average on these inputs and [7.00](../results/protected_views_adv_minimum.csv) on adversarial ones under the specified guard. The [operating policy](../PROTECT_EVIDENCE.md) uses 7.94 and 7.96 respectively. Changing the certificate or the score information is necessary to reduce this cost substantially.

The alternative [evidence policy](../SECONDARY.md) keeps the answer selected by a bounded rule. It lets another predictor order the supporting passages. A penalty limits the possible unseen mass and a learned correction gives later candidates a chance to move into view. This changes the definition of the remaining list. It forfeits exact agreement on those positions. At three passages the outcome was:

| Evaluation | Questions | Mean checks | Original exhaustive hit | New hit | Change [95% interval] |
|---|---:|---:|---:|---:|---:|
| Ordinary | 10,570 | 2.67 | 95.79% | **96.20%** | +0.41 [0.21, 0.64] |
| Initially in positions 4–8 | 440 | 6.88 | 85.00% | **92.95%** | +7.95 [4.18, 11.97] |
| Adversarial | 3,000 | 5.44 | 70.67% | **71.30%** | +0.63 [0.06, 1.36] |
| Adversarial, positions 4–8 | 234 | 7.03 | 53.85% | 58.12% | +4.27 [−2.16, 10.23] |

[Ordinary](../results/secondary_test.csv) · [Adversarial](../results/secondary_adv.csv) · [Fresh service](../results/supplement_live.csv). One interaction scored 96.18% and 92.50% in the first two rows, close to the equilibrium. This improves the chance of **including a useful source when zooming**. The first returned answer remained fixed by construction. It cannot inherit the gain in third-position coverage.

# Can we know which part of a book deserves another read?

[Design](../GUTEN-INSPECTION.md) · [Evidence task](GUTEN.md) · [Measured time](GUTEN-LIVE.md) · [Numerical criteria](../results/guten_test_ins_limits.csv) · [Proofs](../THEORY.md#790-how-valuable-can-a-single-unread-neighborhood-be)

**On fixed model observations, 17.83% of the neural input sufficed to reproduce every bounded answer and score.** A comparison given all the observations in advance required 17.72%. The difference limits what a better reading order can accomplish under this guarantee. It leaves open changing what must be returned and learning tighter bounds.

## What the proof needs

After a search of the book, there are 32 places to ask the neural model about. Querying the model buys an estimate of the location of a possible quotation and its length. Its center must be in a known region. Before paying, we use only a bound on total importance there. We **impose** the bound on the model's later prediction. The underlying model is allowed to be more optimistic. We compare the two behaviors independently.

Let $m(s)=\operatorname{round}(2^{40}\exp(\min(s-6,0)))$. The inexpensive initial score is $s_j$. The deep score is $t_j$. With allowance $\delta$, set $B_j=m(s_j+\delta)$ and use at most $\min(m(t_j),B_j)$ integer units of credit, distributed over the potential phrases. No joint neural reranker is used here. On the 16 validation books we chose the cheapest allowance within half a point of uncapped recovery. That fixed $\delta=2$ before test.

For any proposed set of **nested** displays, an unread region can earn at most its cap times the number of displays it overlaps. Under the assumed uncertainty this is tight. A single word inside the narrowest intersecting display would earn all those credits simultaneously. Take the earliest plan maximizing this upper bound together with all known rewards.

- If no unread region can still earn positive credit in this plan, we already know its exact value. No alternative can beat it or create an earlier tie. Stop.
- Otherwise there are two possible completions, one attaining the upper bound and one with no remaining credit, that disagree about the winning plan or its score. Read the active region with the largest possible contribution and recompute.

This test is necessary and sufficient for **the returned positions and their numerical scores**, with independent nonnegative masses, known midpoint regions, a fixed response per call and the stated tie order. It can be too demanding if the user cares only about a good excerpt. The test does not verify the truth of a passage. [The overlap transformation](../THEORY.md#791-turning-an-overlap-condition-into-a-containment-condition) lets us use the same event calculation as on fully known quotations.

## How close to optimal was the decision?

| Method on the 60 test books | Regions read | Neural input positions | Share of full | Complete hits |
|---|---:|---:|---:|---:|
| Read all candidates | 57,600 | 9,029,010 | 100% | 2,736 |
| Shortest allowed prefix in original order | 33,975 | 5,323,581 | 58.96% | 2,736 |
| **Adaptive individual reads** | **10,312** | **1,609,839** | **17.83%** | **2,736** |
| Cheapest possible proof given all observations | [10,267](../results/guten_test_ins_bound.csv) | 1,599,814 | 17.72% | 2,736 |

The charge counts input tokens of question and passage at **each** joint call. It does not include padding, the common book and question search or wall-clock overhead. The adaptive reader paid for a median of four regions per request, a mean of 5.73 and a maximum of 31. The prefix control could open 1, 2, 4, 8, 16 or 32 at a time cumulatively. It needed all 32 on 541 questions. Both orders reproduced all three positions and scores for **every** one of the 1,800 requests. [All allowances](../results/guten_test_inspection.csv).

A simple lower bound makes all regions overlapping the winning largest view compulsory if they might contribute. It also requires any region able to beat the measured optimum by itself. That gives only 1,330,109 positions. [The exact bound](../THEORY.md#793-what-even-a-perfect-inspection-order-would-have-to-pay) additionally excludes every competing plan that could win **jointly**. For each unresolved rival at least one of the contributing regions must be inspected. Branch only on those regions and prune costs above an already attainable certificate. A [second algorithm](../THEORY.md#795-an-exact-inspection-bound-that-depends-on-local-crowding) exploits the fact that challengers are local to a largest view. Its [independent replay](../results/guten_certificates.csv) confirmed the two paths on all 3,600 comparisons and the optimum for all 1,800 questions. It visited 80,628 states in total and at most 150 for any single request.

On **1,597** questions the chosen order already attained minimum cost. Across the rest we overspent by only **10,025** positions, 0.63% of the minimum. An algorithm knowing the answer cannot choose a vastly cheaper order under the same information model. This does not lower-bound other encoders, models, guarantees or costs.

## Can a cheaper reader still give good answers?

The uncapped counterpart needed every observation under its wide uncertainty model and recovered 2,732 phrases. The cap affected choices on 20 questions, improving ten views and losing six. Average gain was 0.074 percentage points [−0.111, 0.259]. Compared with the independent original 32-read forecast, the gain was 0.037 [−0.222, 0.296]. The full-information model of the [primary evidence study](GUTEN.md) also uses rerankers and recovered 22 more of the 5,400 phrases than the bounded service. We are measuring the effect of two different designs.

At equal expected neural input, the best randomized mixture from **72 fixed policies** chose five or seven regions by initial score, filling the others with the inexpensive punctuation model. It reached 50.19% versus 50.67% for individual inspection, a difference of **+0.479 percentage points** [0.048, 0.828]. The unrestricted but question-independent mixture can attain its optimum with at most two policies since only the probability sum and one expected cost constraint bind. Reselecting the pair inside each of 10,000 paired book resamples (seed 201218) allows the competitor to adapt to the sampled books. With only 60 test books and a small lower endpoint this is narrow evidence. The [live comparison](GUTEN-LIVE.md) asks whether the saved observations pay for the extra work.

[Work by policy](../results/guten_test_ins_cost.csv) · [Paired changes](../results/guten_test_ins_compare.csv) · [Mixture test](../results/guten_test_ins_mix.csv) · [Public replay](../REPRODUCE.md#iw-inspect-evidence-by-word-window-and-neural-input).

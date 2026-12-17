# Does it matter which question gets another read?

[Secondary design](../DEFER-PRICES.md) · [Earlier selection](DEFER.md) · [Proofs](../THEORY.md#811-three-different-cost-comparisons-at-one-operating-point) · [Rebuild](../REPRODUCE.md#jb-compare-each-choice-with-all-mixtures-of-two-fixed-orders)

**At the same neural input cost, it did.** A two-round reader used 735,660 tokens and recovered complete evidence in 2,725 views. The best randomized fixed alternative at this cost could recover only 2,640.92 in expectation. That gives the adaptive choice a gain of **1.56 points [0.92, 1.95]**. At the specified minimum quality, a fixed competitor meeting the minimum needed **1.50×** as much input. Whether the reader reaches the twofold goal depends on what must be held fixed.

## The stronger competitor

Offer the competitor 65 options. It may read no candidate or always read the first 1 through 32 from either of two rankings. One is the original retrieval order. The other sorts the initial learned scores. The competitor can draw between any options, provided the probabilities stay the same across questions. We chose the mixture with the benefit of the **aggregate evaluation results**. The mixed reader has the benefit of that hindsight. It cannot specialize the mixture for individual questions.

Two options suffice for every cost or quality level. For example, the least expensive way to reach 2,682 expected matches, the one-point eligibility floor, is to use the learned order with four observations on 96.8254% of requests and two on the rest. The expected bill is 1,102,971 tokens. Always choosing four costs 1,120,855. The exact comparison does not pay a full four reads when the threshold falls between two attainable outcomes.

## One experiment, three questions

The first three rows below keep the earlier selection, which protected a half-point margin on validation. The last three use a full point on validation, retaining the same test floor and ranking. This is a secondary analysis on the same books. The less conservative primary choice was the two-round policy with a gap of 0.25, selected before computing these new test combinations. No row changes the earlier primary result.

| Selection and policy | Input | Hits | Eligible | Ratio at floor | Gain at equal bill, points | Ratio at equal hits |
|---|---:|---:|:---:|---:|---:|---:|
| Original, one round | 990,542 | 2,713 | Yes | 1.11× | +0.81 | 1.69× |
| Original, two rounds | 735,660 | 2,725 | Yes | 1.50× | +1.56 | 2.64× |
| Original, after each read | 698,283 | 2,713 | Yes | 1.58× | +1.41 | 2.40× |
| Wider tolerance, one round | 753,669 | 2,671 | No | 1.46× | +0.52 | 1.33× |
| Wider tolerance, two rounds | 501,863 | 2,671 | No | 2.20× | +1.09 | 2.00× |
| Wider tolerance, after each read | 587,280 | 2,679 | No | 1.88× | +1.01 | 1.83× |

- **Same eligibility floor.** The less conservative two-round choice made 3,232 neighborhood reads and spent only 501,863 tokens, but missed the target by 11 hits. It passed both goals in only 1,118 of 10,000 resamples. No single row passed both on the panel.
- **Same bill.** At 501,863 tokens the best fixed mixture used the original first candidate or the top two in the learned order. Its expected 2,611.90 hits were below the observed 2,671 by 1.09 points [0.46, 1.57]. Of 1,800 questions the adaptive rule left 1,289 at one read. It used the whole eight on 80, earning 65 hits on those 80 compared with 27 from the first observation alone.
- **Same evidence.** To match 2,725 hits, the best fixed mix takes the top seven in the learned order with probability 0.96, otherwise the top five. Its expected cost of 1,945,693 is 2.645× the adaptive bill. The paired interval was [1.67, 4.40] among 7,969 resamples where any fixed control could reach that many. The other 2,031 ratios were undefined. This is a different question from the one-point eligibility comparison.

For each of 10,000 resamples of the 60 books we repeated the entire fixed comparison with seed 201232. We checked all attainable single-sample optima against a separate linear program. The uncertainty reflects the evaluated books and held decisions. It does not reflect training, repeated experiments or random variation in a realized mixed policy. A ratio for neural tokens alone cannot be transferred to elapsed time.

## A bound on the remaining information problem

If a selector had access to the actual answer marks for every question, it could choose the no-observation estimate exactly where that estimate wins. Allowing both orderings, **26,437 input tokens** would then be enough to reach 2,682 hits. This minimum uses a separate integer optimization over the realized cost of every prediction. It is an intentionally optimistic lower bound, even benefiting from knowing which questions to abandon. With free access to every recorded answer, the best possible result in this menu is 3,015 hits. Solving an ordering problem alone cannot exceed that ceiling for these outputs.

[All estimates](../results/defer_prices_summary.csv) · [Mixture endpoints](../results/defer_prices_mixtures.csv) · [Question counts](../results/defer_prices_counts.csv) · [Hindsight bounds](../results/defer_prices_ideal.csv)

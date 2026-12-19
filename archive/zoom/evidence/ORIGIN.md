# Can we skip individual predictions while preserving all seven views?

**Yes, relative to a fixed conditional reader.** The 512-start implementation saved 97.42% of the conditional predictions, was 25.94× faster in the ranking and quotation stage, and returned identical text in 13,671 views. The original, unchanged ranking remained within one point at a much lower price. These are different conclusions about the solver and about what to deploy.

[Motivation](../ORIGIN.md) · [Prediction rules](../ORIGIN-LAW.md) · [Charging rules](../ORIGIN-PRICE.md) · [Live comparison](../ORIGIN-LIVE.md) · [Proofs §§174–176](../THEORY.md#174-assign-a-unique-first-supporting-passage)

## 1. Find the first item, then account for all possibilities

The [pivot study](PIVOT.md) requires consistency between potentially contradictory guesses at a starting fact. Here every set has a unique first supporting passage in the initial ranking. Each position has a conditional chance of being the first support, given that none has appeared earlier. The probability of still having seen none follows a piecewise exponential survival equation. Its loss of mass at position $i$ gives the probability $a_i$ of a first support there.

If a lower paragraph $j$ is needed, either it is the first support or an earlier $i$ was first and $j$ supplies something else. Its estimated inclusion probability has the form
$$
 p_j=a_j+\sum_{i<j} a_i b_{ij}.
$$
Each $b_{ij}$ is a conditional prediction. Computing it can require expensive features describing a pair. This identity holds for true probabilities. A fitted collection of predictions can be wrong. The reader combines the new estimate with the individual score and limits how much a pair can change the underlying logit.

The development choice used the first 16 starts, weight 2 on the relative correction, a four-logit limit and a half share for the new forecast. Other start locations retain a base prediction. Using all 512 starts transfers the same parameters far into the candidate list. Many of those starts were very unlikely in training.

[Chosen prediction](../output/origins/policy.json) · [Chosen schedule](../output/origins/pricing.json) · [Training and tests](../REPRODUCE.md)

## 2. What can be skipped?

For every output paragraph, keep a lower and upper score. When a pair is still unknown, the remaining probability mass and the clipping limit bound its effect. For a count budget, admit a set when the lowest possible admitted score beats the highest possible outside score. For a word budget, each outsider must be blocked by **enough words** that are certain to come first. Recheck all budgets after an expansion. A useful feature of the proof is that we can open different numbers of predictions for different output paragraphs.

The required views were the top 8 and 32 sets, a 1,024-word selection, and a locked 256, 512, 1,024 and 1,536-word sequence. Locked views retain everything admitted earlier. Paragraphs are rendered in source order. Equality of membership and source text is the guarantee. The ordering by score inside the chosen set is free to change. No statement follows about the text that a later generative system might write.

## 3. What happened on actual novels?

The trial used all 1,953 requests in the 20 known-title streams. Inputs are the 512 candidates of a previous retrieval. Relevance uses the 1,861 requests in the 19 aligned titles. A 16-start reader changed complete recovery at 32 from **49.76% to 50.40%**, +0.64 points [−0.11, +1.37]. For four-passage questions the result was 47 of 480 versus 46. Using the conditional model alone without a blend lowered complete recovery to 48.41%. The blend matters. A variant with the relational features replaced by an individual forecast scored 50.35%, within a single success of the main result. A secondary two-start transfer scored 50.73%.

| Ranking after initial retrieval | Paid conditional pairs | Seconds for 1,953 | Including incremental setup | Complete at 32 |
|---|---:|---:|---:|---:|
| Unchanged | 0 | 0.26 | 4.49 | 49.76% |
| Independent tree | 0 | 1.69 | 5.92 | 50.30% |
| Two starts, sparse | 894,866 | 4.52 | 8.75 | 50.73% |
| 16 starts, all useful pairs | 15,733,368 | 25.10 | 29.33 | 50.40% |
| 16 starts, whole rows at a time | 14,396,112 | 24.05 | 28.27 | 50.40% |
| **16 starts, sparse** | **2,468,351** | **7.23** | **11.45** | **50.40%** |
| 512 starts, all useful pairs | 255,483,648 | 357.20 | 361.42 | 50.40% |
| **512 starts, sparse** | **6,580,626** | **13.77** | **17.99** | **50.40%** |

At 16, exact sparse evaluation was **3.47× [3.31, 3.64]** faster than the useful triangle and 3.33× [3.18, 3.47] faster than whole-row pruning. Including the same 4.22-second preparation reduced the former to 2.56× [2.39, 2.75]. At 512 the corresponding comparison was **25.94× [22.58, 29.64]** and **20.09× [17.48, 22.92]**. The timers include live base predictions, new pair features, conditional scores, checks, scheduling and emitted source text. Earlier source indexing, question features, tokenization and candidate acquisition are excluded. Ratios are measured in the same interleaved trial. Loading and setup are shared estimates.

Each sparse method matched every requested set and serialized reply of its own exhaustive comparator. Equal aggregate accuracy at 16 and 512 conceals **238 changed top-32 sets** between these different models. The two 1,024-word selections changed on 49 single and 128 locked views. A smaller fixed model cannot be used as an exact substitute.

[Live prices](../results/origin_live_test.csv) · [Paired time ratios](../results/origin_live_test_ratios.csv) · [Per-block parity](../results/origin_live_test_parity.csv) · [Changes across depths](../results/origin_live_test_changes.csv) · [Primary and difficult subsets](../results/origin_test.csv) · [Title intervals](../results/origin_test_diff.csv)

## 4. Numerical and product decisions

One clipped Euler substep per passage changed 851 top-32 sets and reduced the number of complete recoveries from 938 to 933. At 64 substeps, 41 sets still changed while aggregate recovery was back at 938. Two changed at 1,024. At 4,096 and 1,048,576 no top-32 sets differed. The exponential update solves the represented equation in one step. Increasing resolution is useful to study its approximation. There is no reason to implement a million-step loop in production.

Use the exact method when a caller needs the same output as an expensive conditional reader, or when that reader demonstrably improves a valued outcome. For ordinary evidence retrieval, the original one-point criterion also accepts the cheaper unchanged rank. The large ratio does not support a claim about the full system against the best competitive direct reader.

[Numerical changes](../results/origin_grid_test.csv) · [Implementation](../src/origin_box.py) · [Native certificate](../native/origin_box.cpp)

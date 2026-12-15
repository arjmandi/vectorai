# Can the first position of a decoder guide two views of a document?

**Best use here.** Keep a separately labeled generated headline. Use measurements from the first decoder position to choose a longer quotation. On the available human summaries this gained 1.63 ROUGE-L points over generating both views. The headline can fold away as the user expands. A user who requires literal continuity should choose the quotation-only version.

## From attention to a field of editorial effects

An encoder-decoder model has already formed a distribution over source tokens when it prepares its first output. Take a source word, including its subwords. In one cross-attention head write $a$ for its attention mass, $u$ for the mean of its value vectors under that conditional attention, and $m$ for the unmodified head output. Lower its attention logits by $t$. Holding the upstream activations fixed gives

$$
a(t)=\frac{ae^{-t}}{1-a+ae^{-t}},\qquad \frac{dm}{dt}=-a(t)(u-m(t)).
$$

The limiting displacement from deleting this group is $a\lVert u-m(0)\rVert/(1-a)$ for $a<1$. A heavily attended word can have little effect if its value is similar to the rest. The model can also pay little attention to a decisive qualification. Near saturation the [implementation](../src/removal.py) switches to a direct reduction of the remaining terms. This is a local intervention at a frozen head. Recomputing the whole network after deleting words would answer a different question.

Use the actual query, key and value operations at the initial position of BART and PEGASUS. Gather mass and displacement per source word across the heads and layers, add a 128-dimensional encoder projection, then learn predictions of word and sequence agreement. The selected combined predictor also uses textual and graph inputs and soft alignment targets. An ordered selector enforces word caps and the tested cue rules. The source-text path still needs its addresses and original wording. See the [derivation](../THEORY.md#105-a-differential-equation-for-suppressing-one-address), [measurement design](../FIRST.md) and [selection commitments](../FIRST-READOUT.md).

**Coverage check.** The 1,024-token limit affected 145 of 908 test accounts for PEGASUS and 170 for BART. Of 473,306 source words they observed 408,722 and 400,363 respectively. Unseen positions use the declared missing-signal features. The direct head and deletion checks found maximum discrepancies of about $1.91\times10^{-5}$ and $5.94\times10^{-5}$. Small numerical error does not repair input truncation.

## What readers got

Use the long expert-written account as input to a 48-word tiny and a 144-word short view. The 312 cases with both references and 616 with a short reference define the first two columns. The third weights those two columns equally. The last uses only 312 paired cases. Scores are ROUGE-L F1 on a 100-point scale. [Multi-LexSum Table 4](https://arxiv.org/pdf/2206.10883#page=8) is an external point of reference, with its own preprocessing and generation contract. The released models here are measured on the same local inputs as every other row.

| View construction | Tiny | Short | Equal | Paired |
|---|---:|---:|---:|---:|
| Earlier graph excerpts | 22.03 | 44.37 | 33.20 | 31.68 |
| Earlier matched direct | 22.67 | 44.33 | 33.50 | 31.89 |
| Generate both, released PEGASUS and BART | 25.84 | 42.59 | 34.22 | 33.66 |
| First-position progressive excerpts | 23.07 | 45.48 | 34.28 | 32.94 |
| Whole-session version, relaxed excerpt count | 24.20 | 45.42 | 34.81 | 33.41 |
| Generated headline and PEGASUS-guided excerpt | 25.84 | 44.99 | 35.42 | 33.88 |
| Generated headline and combined excerpt | 25.84 | **45.85** | **35.84** | **34.46** |

The progressive model retained its source positions, respected the tested cue restrictions and averaged 27.9 and 111.7 words. Against the earlier matched predictor it gained 0.77 points [0.22, 1.35] at equal weight. Against the two generators the gain was 0.06 [−0.83, 0.87]. The generated headline plus combined long excerpt gained **1.63** [1.14, 2.10] overall and **0.80** [0.13, 1.46] on the paired cases. An independent MiniLM cosine diagnostic rose by 0.0085 [0.0056, 0.0115]. Neither gain identifies an advantage from the differential equation alone. It uses both richer representations and a different division of labor.

A separate [quota test](../FIRST-SERVICE.md) asked whether the system could choose when to generate. Using 308 of 616 generation opportunities, the PEGASUS-based selection gained 0.91 points [0.11, 1.65] on tiny views against a random half. Generating every headline still led by 0.78 points. Choosing which titles to generate and choosing how to summarize a single title are different decisions.

[All options](../results/first_test.csv) · [Paired uncertainty](../results/first_test_diff.csv) · [Independent representation](../results/first_test_independent_diff.csv) · [Title allocation](../results/first_title_test_diff.csv)

## Measured CPU cost on a separate 128-case subset

The timed workload has 128 short references and 64 tiny references. Every case pays the stated computation regardless of reference availability. Each request is measured individually with two CPU threads. The smaller first-position implementation below uses a separately tuned PEGASUS-only predictor and a greedy headline. **The 35.84 quality row above is a different configuration.**

| Method | Seconds for 128 | Equal score |
|---|---:|---:|
| Lexical extraction | 1.48 | 31.18 |
| PEGASUS first-position extraction | 89.26 | 32.99 |
| Greedy headline plus lexical extract | 337.26 | 34.34 |
| Greedy headline plus first-position extract | **359.83** | **35.37** |
| Generate both greedily | 1,657.04 | 33.67 |
| Generate both with beam search | 4,123.48 | 32.99 |

The selected row used **4.61× less time** [4.22, 5.00] than two greedy generations with a 1.70-point gain [0.54, 2.91]. The beam comparison was 11.46× [10.48, 12.45] and +2.39 points [0.65, 4.14]. A greedy title with lexical excerpts was faster by a factor of 1.067 [1.021, 1.121] while losing 1.03 points [0.42, 1.62]. That last comparison determines the cost of the new component. These are preparation costs for writing two views, separate from the repeated-question service target. The original cases have informed several studies, making the follow-ups exploratory.

[Times](../results/first_bills.csv) · [Timing contrasts](../results/first_bills_diff.csv) · [Execution parity](../results/first_bills_parity.csv) · [Earlier summary controls](SUMMARIES.md) · [Source-position continuity](REVEAL.md)

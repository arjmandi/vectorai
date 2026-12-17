# Can solving a learned equation improve an answer?

**Yes, in a controlled word-extraction experiment.** With the same paragraph already chosen, equilibrium raised word F1 by **0.91 points [0.65, 1.17]** on 30,000 questions relative to a matched model trained with one simultaneous update. The advantage appeared in all three blocks and on SQuAD development. On AdversarialQA the estimate was negative with a wide interval. We have one paired training seed. These are exploratory results on repeatedly used collections.

[Question](../FEATHER.md) · [Training plan](../FEATHER-FIT.md) · [Evaluation plan](../FEATHER-QUOTE.md) · [Mathematics](../THEORY.md#701-what-the-local-evidence-equation-represents) · [Rebuild](../REPRODUCE.md)

## Where the equation carries information

The source memory has two projections for each token, one for locating a quotation and one for matching words of the question. A small reader looks at the question, its matches and their surrounding words. It predicts 48 values at each position plus four positive anchor strengths and four nonnegative connections to the next position. A connection can transmit evidence along a phrase. A strong anchor makes its own evidence difficult to move. The four groups of twelve values can use different ranges simultaneously.

For a fixed group, the new AI model is a **generator of numerical gradient fields**. At a state $z$ the field is
$$
\dot z_i=m_i(u_i-z_i)+c_{i-1}(z_{i-1}-z_i)+c_i(z_{i+1}-z_i).
$$
The question and text determine the coefficients and anchors. The computer solves this field to equilibrium by tridiagonal elimination, combines the solution with the local observations, and predicts the endpoints and middle of the answer. The output is a span of the original text. We keep the original words and offsets. The masses and connections specify the smoothing behavior. The local values and character addresses are also needed to recover an answer.

For the matched control, start at $u$ and update every position once by its gradient divided by $m_i+c_{i-1}+c_i$. The two models see the same evidence, learn the same number of coefficients and share all surrounding layers. They also share initialization, six passes with 324,179 training pairs counted with repetitions and the same hard negatives. Each selects its own earliest lowest validation loss. Both have **192,742 learned parameters** and a 774,200-byte weight file. The matched comparison tests training and using a solver as a pair. It does not isolate a unique reason why longer-range information helped.

[Network](../src/feather_net.py) · [Forward and adjoint](../src/feather_torch.py) · [Native solver](../native/feather.cpp) · [Equilibrium fit](../results/feather_equilibrium.csv) · [One update](../results/feather_step.csv)

## Primary comparison at the earlier address

| Questions | Original locator | One update | Equilibrium | Difference vs one update, 95% interval |
|---|---:|---:|---:|---:|
| Original 1 · 10,000 | 63.39 | 66.36 | 67.28 | +0.92 [0.50, 1.35] |
| Original 2 · 10,000 | 62.99 | 65.49 | 66.49 | +1.01 [0.59, 1.36] |
| Original 3 · 10,000 | 63.89 | 66.82 | 67.62 | +0.80 [0.27, 1.33] |
| **Original pooled · 30,000** | **63.42** | **66.22** | **67.13** | **+0.91 [0.65, 1.17]** |
| SQuAD development · 10,570 | 68.51 | 71.15 | 72.42 | +1.27 [0.91, 1.62] |
| AdversarialQA · 3,000 | 13.71 | 15.44 | 15.10 | −0.34 [−1.07, 0.42] |

Intervals use 10,000 paired article resamples within collections. There were 154 article groups in the original pool, 48 on development and 21 on AdversarialQA. The three original blocks draw from the SQuAD training release and have been used in earlier experiments. Neither the benchmark release nor the resampling scheme gives a generalization guarantee. All F1 and exact-match scores here are on a scale of 100.

On the pooled sample, equilibrium improved F1 on **2,254** questions, hurt **1,956** and tied **25,790** relative to the single update. The same source coordinates were returned on 23,790. Exact match rose from 52.39 to 53.13, a gain of 0.74 points [0.38, 1.11]. Source hit remained 87.60% by construction. Requiring the actual annotated source before scoring the answer gave 65.51 versus 64.60 F1.

The original locator scored 63.42. The strongest of six additional earlier models at this address scored 65.82. Equilibrium's gains were 3.71 [3.37, 4.04] and 1.31 [1.01, 1.61] respectively. These models differ in size, training or input features. Only the paired one-update model isolates the transport choice within this architecture.

## Three different uses of the same predictions

| Pooled comparison | One update | Equilibrium | Extra information |
|---|---:|---:|---|
| Earlier selected paragraph | 66.22 | 67.13 | One selected quotation |
| Annotated paragraph when present | 72.32 | 73.40 | Correct address supplied on 29,055 questions |
| Select again using all eight forecasts | 66.81 | 68.33 | Eight predicted quotations |

In the last comparison, source hit reached 89.17% for equilibrium. The difference in answer F1 was +1.52 points [1.22, 1.81]. The original locator chose a single address for every model in the primary experiment. The larger effect when reranking measures an additional use of the scores. It costs more work.

Changing only the transport at deployment is hazardous. Using one update with the parameters fitted for equilibrium lowered the score at the old address to **55.91**. Using equilibrium with parameters fitted for one update yielded **65.98**. A downstream predictor can rely on the distribution produced by its training operator. The 11.23-point drop in the former intervention cannot replace the paired 0.91-point estimate.

[All answers](../results/feather_answers.csv) · [Paired changes](../results/feather_differences.csv) · [Article totals](../results/feather_articles.csv.gz)

## What it costs

Training on one CPU thread took 1,133 seconds for equilibrium and 1,210 seconds for the control. The selected validation losses were 1.1551 after three passes and 1.2425 after six. The two document projections together use 162 bytes per token, including the first projection's scale. This amounts to **52.9 MB** on SQuAD development before token IDs, positions, source text, the retrieval index and model parameters. The second projection may be shared with the [word matcher](GATHER.md). The reader reconstructs the projected values for use in arithmetic.

For the three original blocks combined, issuing all eight forecasts used 240,000 passage pairs covering 40,501,416 document token positions. Equilibrium took 365.74 seconds of elapsed time on the CPU across those batches versus 369.08 for the single update. This was an offline pass with concurrent workloads and different execution kernels. It establishes no general timing advantage. Neither total includes building the retrieval index or encoding all documents. The position decoder had to enforce a valid forward span of at most 30 tokens. Independently maximizing the two endpoints would have failed those conditions 50,819 and 53,676 times respectively.

[Setup and storage](../results/feather_openings.csv) · [Inference and decoding](../results/feather_compute.csv) · [Public replay](../experiments/feather_grade.py)

The [numerical scale test](STRIDE.md) and this task address two different obstacles. We can drop and reconstruct intermediate points exactly in real arithmetic by retaining sufficient elimination data. In these tests the coarse data plus recovery records used the same payload as the original numerical arrays. Solving more accurately cannot supply missing words. The practical question is how often a more accurate cheap answer replaces a full evaluation, including its own cost.

# Can an equation store the meaning of a text?

**Gate 1 · First direct test · 19 December 2026 UTC**

**The first genuinely coupled equation failed the compression test.** Its feedback helped predict attention, and the standalone reader recovered a solution from the equation alone. At the same byte ceiling, an optimized static key/value model predicted the book responses more accurately. On controlled stories, the equation often gave an answer for which it had reconstructed the wrong facts. **Zero of seven required comparisons passed.** The conclusion is about this family and these rates. No evidence here justifies training a field solver.

[Question and decision rule](GATE.md) · [Equation and proofs](THEORY.md) · [Fitting](FIT.md) · [Scoring](SCORE.md) · [Numerical primary results](results/primary.csv)

## What information is in the equation?

The writer sees text once and fits the parameters of a nonlinear system of interacting states. To answer a novel query, it learns how the final attention layer's projected keys and values would respond to a continuum of potential queries. For a controlled story, it instead learns how a sequence of projected sentence states varies with position. These are complementary tests of the hypothesis. They should never be combined into a claim of end-to-end question answering on novels.

* **On four novels** the fixed teacher is virtual full-book attention on 537,196 contextual token positions. All heads evolve together. Each book gets its own fitted coefficients. A fresh reader receives a question projection, evolves 12 coupled 36-channel states from zero and returns 32 components per head. The novel's raw text, keys, values and token identities are absent.
* **On three collections of controlled stories** one coefficient set is tied across all 2,000 to 5,290 clauses of each collection. Each site receives analytic sine and cosine coordinates. The neighboring states interact while evolving from zero. The first 24 endpoint channels predict a task-focused projection of frozen MiniLM hidden states. A shared linear decoder reads facts, and a fixed interpreter answers at a supplied prefix length. The reader receives neither story boundaries nor supporting addresses.
* The only text-specific contents of the DE record are the header, two fitted matrices per parameter group, bias, scales and zero padding. The matrix multiplying the nonlinear function of neighbor and current states is part of the dynamics. The other matrix and bias determine the input drive. Removing either type of contribution changes the model. A separate Python process with a declared file list restored every scored record.

The teacher used the [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [NovelHopQA](https://aclanthology.org/2025.emnlp-main.1328/) questions and the English 1k [bAbI tasks](https://arxiv.org/abs/1502.05698). The whole-book attention operation uses local contextual projections and a global normalization. It is one deliberately specified attention function. No full language-model or unrestricted text-recovery claim follows.

## Decision table

All entries are percentages. For errors, lower is better. For answers, higher is better. A positive gain favors the coupled equation. Each interval uses 10,000 paired resamples and a Bonferroni adjustment for the seven primary comparisons. The strongest static family is chosen again inside each draw.

| Test | Coupled | Best static | Best method | Gain in points | Simultaneous 95% interval |
|---|---:|---:|---|---:|---:|
| Novel attention error | 8.72 | 5.32 | Optimized KV | −3.40 | [−3.48, −3.32] |
| Role state error | 94.16 | 63.10 | Local vector quantization | −31.06 | [−31.61, −30.55] |
| Negation state error | 88.91 | 63.39 | Local vector quantization | −25.52 | [−26.29, −24.77] |
| Composition state error | 91.50 | 57.16 | Local vector quantization | −34.34 | [−34.86, −33.85] |
| Role answer accuracy | 28.8 | 33.9 | Sine network | −5.1 | [−11.3, +0.6] |
| Negation answer accuracy | 57.2 | 57.2 | Tanh network | 0.0 | [−6.2, +4.1] |
| Composition answer accuracy | 16.4 | 25.5 | Shared vector quantization | −9.1 | [−15.03, −3.5] |

Five adjusted intervals lie wholly below zero. Role and negation answers remain inconclusive. The latter is a numerical tie. A tie cannot meet the specified superiority test. Uncertainty here covers resampled questions or stories conditional on these fits, without pretending that four books represent all literature.

## The most revealing test was the evidence for each answer

Suppose a question asks where the apple is. Returning “kitchen” can earn a correct answer even when the equation assigned the object to the wrong person. The strict check also requires the exact supporting positions and the right reconstructed facts at each one. The scorer sees those positions **after** the response. The reader never sees them.

| Out of 1,000 per task | Raw hidden states, answers | Coupled, answers | Coupled, right answer and evidence | Best static, right answer and evidence | Coupled after shuffling, answers |
|---|---:|---:|---:|---:|---:|
| Transfer roles | 998 | 288 | 4 | 184 | 285 |
| Negation | 1,000 | 572 | 60 | 212 | 580 |
| Composition | 1,000 | 164 | 1 | 77 | 158 |

Only **65 of 3,000** coupled responses met the strict check. Local vector quantization obtained **473** with its centroids fully charged. This is the same rival in all three strict comparisons. The two missing raw role answers also occur when the interpreter is given the literal facts. The uncompressed projection recovered all 11,688 facts. A question-only prior got 281, 638 and 187 answers respectively, without supporting evidence. In particular, 57.2% on negation provides little evidence of preserving polarity. The DE got only 70 of 362 affirmative answers. Increasing answer fluency could conceal these failures.

## What worked, and why that is insufficient

The first attention equation beat the mean (38.82% error), direct clustering (22.84%), affine regression (11.57%) and fitting values on clustered keys (10.43%). At 8.72% it still trailed direct tanh (6.84%), direct sine (6.46%) and optimized static KV (5.32%). Error on the differences between books was 11.43% versus 7.85% for optimized KV. The central result survives removing the common response as a denominator. The corresponding centered errors were 22.47% and 13.71%.

Removing all learned recurrent feedback from the fitted system raised novel error from 8.72% to 36.58%. Removing only the cross-site terms raised it to 12.80%. Those changes establish sensitivity to the fitted dynamics. They cannot establish that the dynamics alone created an advantage, because those interventions disrupt a jointly trained model. [Separate fits with altered coupling](COUPLING.md) address this distinction.

The independent high-accuracy calculation differed from the main novel endpoints by at most 4.35 parts per million in relative norm over each complete book. It changed two negation answers and no role or composition answers at the primary caps. It left the gate verdict unchanged. For this fitted model, substantially more accurate integration would still be reconstructing a poor representation.

## The two denominators

The four novel records occupy 131,072 bytes with padding. The source paragraphs occupy 2,295,878 UTF-8 bytes before adding separators, and the two binary16 projected arrays occupy 825,133,056 bytes. These ratios are **17.52× relative to source size** and **6,295× relative to the projected arrays**. They describe the storage used for a lossy response function. Neither is a lossless compression ratio, and a static model at the same cap achieves the same size ratios.

The role, negation and composition statement texts occupy 153,630, 58,417 and 130,613 bytes. Their 2% caps are 3,073, 1,169 and 2,613 bytes, with 3,056, 1,120 and 2,608 bytes used before padding. Every novel DE used 32,000 of 32,768 bytes. The fixed encoder directory is 91,567,205 bytes. The story projection on the writer is 307,708 bytes and the shared attribute reader is 5,128 bytes. Shared VQ adds an 896-byte training-only table at this rate. Without that control, the best composition answer score is 22.5%, still above the equation's 16.4%. Public models, code, new query computation and fitting time have real costs. No runtime or total system cost advantage was tested.

## What this rules out

The previous scalar flows and retrieval studies were not evidence about this inverse problem. Here the equation is genuinely coupled, nonlinear and nonconservative, with a unique forward solution. Those properties are **insufficient** to give this design a storage advantage. A [propagation bound](THEORY.md#why-a-large-ring-can-remain-local) shows that the fitted unit-time local system can remain effectively short-range even when the ring contains thousands of clauses. A [finite-rate example](THEORY.md#an-example-where-exact-recovery-at-2-is-impossible) also rules out universal exact recovery at this rate. Neither proof implies that another coupled representation cannot beat a particular static model on a useful restricted family of texts.

The first decision is to keep the investigation at representation. A credible improvement must preserve the evidence behind the answers, withstand a retrained static competitor with the same resources, and generalize to fresh material. Any later exploration is separate from the seven tests above.

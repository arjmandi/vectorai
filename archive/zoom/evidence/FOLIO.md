# Can we replace a story's attention memory at every layer?

**Four-bit storage saved space on the first four training stories. The fitted field gave up too much accuracy.** The full model chose the correct letter 44 times on 66 questions. A four-bit version of the same memory preserved every choice. A memory using 216 positions per head and fitted to the field and its derivative answered 29 correctly. Doubling the number of fitted positions recovered seven correct answers. Even a reader without the story got 32 right.

[Question](../FOLIO.md) · [Trial](../FOLIO-TRIAL.md) · [Equations](../THEORY.md#564-one-potential-per-internal-attention-head-with-an-exact-external-memory) · [GPU correction](TRIANGLE.md) · [Results](../results/folio_pilot_summary.csv) · [By story](../results/folio_pilot_frames.csv) · [Reproduce](../REPRODUCE.md#fi-exercise-the-language-model-on-short-and-complete-training-examples)

## What is actually in the field?

At each attention head in each of 36 layers, a story supplies directions (keys), positive weights and associated messages (values). The log of the sum of the weighted exponentials of the query scores determines the amount of attention the story can receive. Its derivative in a value coordinate introduced for this purpose returns the weighted message. The story and the incoming words compete for attention. A small memory has to preserve both the message and the competition.

The writer asked the frozen language model to repeat the story and sampled its internal queries. It received none of the evaluation questions or their answer choices. It kept the first sixteen and final eight positions, then selected 96, 192 or 384 interior positions in each group of four query heads. We tried fitting the response alone, fitting its derivative with respect to query strength as well, and sampling two nearby strengths. We also measured selection alone. All answers used the same letter scoring and the **original absolute position** of the question. No correction used the reference model during an ordinary request.

For these 66 questions the memory is an approximation to what one reader uses internally. It does not encode reversible text. Raising its resolution changes which attention interactions the model can represent. It makes no promise that a lower resolution produces a coherent summary.

## Memory and answers

| Memory | MB per story | Correct of 66 | Hard of 31 | Same choice as full | KL |
|---|---:|---:|---:|---:|---:|
| Header only | 1.18 | 32 | 14 | 37 | 2.816 |
| Full, native cache | 1,031.23 | 44 | 20 | 66 | 0 |
| Full, immutable | 1,031.23 | 44 | 20 | 66 | 0 |
| **Four-bit cache** | **290.03** | **44** | **20** | **66** | **0.040** |
| KeyDiff, 192 | 31.85 | 31 | 15 | 37 | 2.478 |
| Peak attention, 192 | 31.85 | 34 | 16 | 42 | 1.978 |
| Fit responses, 192 | 32.10 | 29 | 13 | 42 | 1.818 |
| Fit two strengths, 192 | 32.10 | 28 | 12 | 44 | 1.854 |
| Fit derivatives, 96 | 17.83 | 28 | 14 | 41 | 2.197 |
| **Fit derivatives, 192** | **32.10** | **29** | **13** | **44** | **1.822** |
| Fit derivatives, 384 | 60.63 | 36 | 16 | 48 | 1.180 |
| Fit responses, 384 | 60.63 | 36 | 16 | 48 | 1.139 |
| Peak attention, 384 | 60.16 | 37 | 18 | 51 | 1.343 |

Memory counts reusable tensors in decimal units, including log weights or quantization parameters. The shared model, original source, application buffers and diagnostic states are separate. KL is the mean divergence in natural units from the native distribution on the four answers. Exact choice agreement need not give zero divergence. All four native versus immutable comparisons returned identical recorded letter logits. Four-bit storage changed the scores, even when the letter stayed the same.

At 192 fitted positions the derivative method repaired two mistakes by the full reader but introduced seventeen more. At 384 it repaired three and introduced eleven. The full model itself missed 22 answers. Matching that model has different implications from being right.

## Where did the time go?

| Method | Write all four, s | Answer all 66, s | Combined, s | Speed after writing |
|---|---:|---:|---:|---:|
| Native cache | 118.96 | 40.67 | 159.63 | 1.00× |
| Four-bit cache | 119.17 | 41.92 | 161.09 | 0.97× |
| Uniform spacing, 192 | 119.04 | 26.52 | 145.57 | 1.53× |
| Peak attention, 192 | 304.74 | 26.60 | 331.34 | 1.53× |
| Fit responses, 192 | 309.83 | 26.74 | 336.57 | 1.52× |
| **Fit derivatives, 192** | **314.95** | **27.01** | **341.96** | **1.51×** |
| Fit derivatives, 384 | 317.84 | 27.27 | 345.11 | 1.49× |

The four documents total 27,974 prefix tokens. The fit at 192 needed an additional 196 seconds to write all four. It saved about 0.207 seconds per question once ready. With the same distribution of lengths and costs, the projected crossover is **about 237 questions per story**. The pilot had 16.5. This projection ignores the accuracy loss. At the observed rates the ready reader would still fall short of a twofold lead even with infinitely many requests. The uniform control answered 30 correctly, one more than the fitted derivative reader, and cost less.

We timed pretokenized requests on one local GPU after startup. Every method paid for all its writing stages in the comparison. The shared model load took 0.60 seconds. Pilot peak tracked allocations across methods ranged from 6.07 to 6.84 GB per story. These are engineering measurements on four familiar training examples, with no machine or training variation estimate.

## Did preserving the derivative preserve the answer?

On the first question per story we also checked [55,296 local responses per method](../results/folio_pilot_heads.csv) at identical queries and suffix keys from the full model. At 192, adding the derivative reduced relative error in the derivative of the combined response from 42.74% to 41.89%. Sampling two nearby strengths reached 41.69%. The combined response itself went from 21.02% to 21.09%. Neither fit beat the accuracy of simply keeping the peak entries at this budget.

At 384, derivative error again improved, from 35.26% to 33.75%, while answer accuracy stayed at 36 of 66. A better approximation at an internal query need not improve the requests the compressed model makes at higher layers. The [next comparison](../MATCH-TRIAL.md) tests how to choose those queries, allocate capacity across heads, and reduce work on the newly arriving words. These are four training stories selected for method development. The separate 86-story development panel is reserved for an independently locked test.

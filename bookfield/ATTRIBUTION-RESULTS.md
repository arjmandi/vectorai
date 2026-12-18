# What did the second model actually contribute?

[Project decision](../REVIEW.md) · [Initial audit rules](ATTRIBUTION.md) · [Follow-up checks](ATTRIBUTION-CHECKS.md) · [Numerical audit](ATTRIBUTION-PRECISION.md) · [Original study](README.md)

**A very good imitation of the specified equation can still retrieve the wrong passage.** At 33 nodes the generated field reproduced all 72 of the nonlinear equation's first-three choices as sets. That equation found a marked passage for 33 questions. Applying its weights directly found one for 43. Increasing the grid to 65,537 nodes recovered no extra hits. In a separate attempt to recover words, refinement changed two of 84,765 decisions, both from correct to incorrect.

This audit holds the original records and questions fixed. It distinguishes three experiments that were easy to conflate. One approximates global attention, another scores local passages, and a third reconstructs words. The fitted global attention is **not** the input to the local passage score or to the word decoder. Combining their best figures cannot describe a single path from book to answer.

## 1. Follow one decision from the original question

In *Alice*, question 24 asks which live animals replace the croquet balls. The marked passage is 298, where the answer is hedgehogs. The reader gets three places to look.

| Use the same contextual addresses | Rank of 298 | Passages returned |
|---|---:|---|
| Raw similarity | 1 | 298, 227, 307 |
| Weighted similarity to the passage and its neighbors | 2 | 227, 298, 307 |
| Solve the linear equation with those weights | 2 | 227, 298, 307 |
| Take one nonlinear update from zero | 5 | 373, 227, 378 |
| Solve the nonlinear equation to equilibrium | 9 | 373, 378, 363 |
| Ask the second model for a field, 33 nodes | 9 | 373, 378, 363 |
| Repeat at 65,537 nodes | 9 | 373, 378, 363 |

[All ranks](results/attribution_questions.csv) · [Step-by-step trace](results/attribution_trace.csv) · [The six passages](results/attribution_croquet.csv) · [Question and reference](data/questions.tsv)

The relevant passage has a strong self score of 2.50 and a weak preceding neighbor at −0.38. Passage 373 has a self score of 1.75 and three positive neighbors. Before the nonlinearity the scores favor 298 by 1.958 to 1.483. The first update squeezes large scores toward one, so passage 373 wins by 0.865 to 0.808. The reader is solving the specified problem correctly.

### Does this example explain the full sample?

| With three passages per request | Alice, any | Oz, any | Any of the marked passages | Every marked passage |
|---|---:|---:|---:|---:|
| Raw similarity | 23 | 16 | 39 / 72 | 31 / 72 |
| Weighted clues | 24 | 19 | 43 / 72 | 35 / 72 |
| Linear equilibrium | 24 | 19 | 43 / 72 | 35 / 72 |
| First nonlinear update | 19 | 16 | 35 / 72 | 26 / 72 |
| Nonlinear equilibrium | 18 | 15 | 33 / 72 | 24 / 72 |
| Generated field, 33 or 65,537 nodes | 18 | 15 | 33 / 72 | 24 / 72 |

[Reader outcomes](results/attribution_search.csv) · [Equation changes](results/attribution_law.csv) · [Paired comparisons](results/attribution_law_pairs.csv)

The first nonlinear update gained two hits and lost ten against direct weighting. Convergence then lost two more. At 33 nodes generation changed the order within some sets, but it changed no top-three membership against the equilibrium. Every tested generated grid from three nodes on recovered the same top-three sets. Even perfect solution of this equation with this readout is below the original target of 58 of 72. This is a limit of a specified scoring rule on these data. Alternative passages can be interchangeable, so the last column is intentionally stricter than the original criterion.

**Why the equation matters.** For the four local biases $b_{ij}$ and positive weights $w=(0.7,0.1,0.1,0.1)$ let $a_i=\sum_j w_j b_{ij}$. The linear flow $\dot z_i=a_i-(1-\rho)z_i$, with $\rho=0.45$, has equilibrium $a_i/(1-\rho)$. Multiplication by one positive constant preserves every rank. The nonlinear fixed point is

$$
z_i=T_i(z_i)=\sum_j w_j\tanh(b_{ij}+\rho z_i).
$$

Its derivative lies between zero and 0.45. Contraction gives one solution and $|z_i-z_i^*|\le |T_i(z_i)-z_i|/0.55$. No term in the update reads the evolving state of another passage. All inter-passage information came in through the four biases. A third-to-fourth margin greater than twice the maximum score perturbation guarantees the same top-three set by pairwise subtraction. At 33 nodes the measured margin test alone guarantees 58 of 72 sets, and a direct check shows agreement on all 72. The [double-precision check](experiments/attribution_checks.py) also recovered the recorded equilibrium sets on both books.

## 2. Did higher resolution improve virtual attention?

**Yes, at coarse resolutions.** Here the reader queries 512 fitted entries in each of 12 heads. For every method, including full attention, we held the released four-bit passage addresses fixed. Those addresses were made with the generated 33-node reader. We averaged question responses and ranked by cosine similarity, exactly as in the released [search function](src/response.py).

| Read the same addresses | Error versus full | Error versus direct fit | Hit in first three | Same sets as direct fit |
|---|---:|---:|---:|---:|
| Generated, 2 nodes | 86.00% | 85.98% | 0 | 0 |
| Generated, 5 | 6.48% | 6.11% | 1 | 21 |
| Generated, 9 | 3.11% | 2.25% | 3 | 57 |
| Generated, 33 | 2.762% | 1.752% | 3 | 69 |
| Generated, 65,537 | 2.757% | 1.745% | 3 | 69 |
| True velocity, 33 | 2.150% | 0.0801% | 4 | 71 |
| True velocity, 65,537 | 2.147% | 0.00015% | 4 | 72 |
| Direct fitted softmax | 2.147% | 0 | 4 | 72 |
| Original keys and values | 0 | See note below | 4 | 69 |

[All measured levels](results/attribution_search.csv) · [Original attention errors](results/all_grids.csv) · [Old full-precision address experiment](results/downstream.csv)

Errors are relative Euclidean norms over 847 question-token rows and all heads. The second error column measures deviation of compact solvers from evaluating the stored law directly. The full teacher is outside that solver comparison. The controls retain the original 8,193 gap bins, four denoising stages and 16 integration steps. A denser state grid cannot, by itself, correct errors in the generated velocities. The large difference between generated and true velocities at the finest width identifies one numerical bottleneck.

For the croquet question the direct fit put passage 298 third. Generated velocities at both 33 and 65,537 put it fourth. Direct evaluation made the right evidence visible for that one extra question. The earlier **4 versus 4** result built separate unquantized passage averages for each route. The fixed, quantized address comparison here gives **3 versus 4**. Both experiments still found little relevant evidence despite small response error.

Both compact methods require a 1,598,190-byte fitted record per book plus 89,792 and 114,560 bytes of addresses respectively. Question projections need a shared encoder. A field generator adds its own weights and table. Full teacher responses were computed separately to grade accuracy. Neither compact prediction calls the original attention matrices. These are counts of a layer and an index. They exclude the text or value channel, and they make no claim about service time.

## 3. Did a finer field recover the words?

The word decoder starts from **a different record**, a three-bit code for each of 384 coordinates at every position. It solves one of 4,096 local problems per coordinate and uses a shared affine map and the complete 30,522-entry dictionary. Every test keeps the order of the positions fixed.

| Input to the word decoder | Correct / 84,765 | Negative IDs retained / 785 | Additional negative IDs | Passages entirely intact / 1,063 |
|---|---:|---:|---:|---:|
| Generated, 2 nodes | 72,560 | 728 | 171 | 3 |
| Generated, 33 | 71,765 | 716 | 140 | 2 |
| Generated, 65,537 | 71,763 | 716 | 140 | 2 |
| Exact equilibrium, same decoder | 71,801 | 716 | 140 | 2 |
| Skip the field, same decoder | 76,087 | 769 | 170 | 10 |
| Direct coordinates, own original decoder | 73,084 | 740 | 124 | 3 |

[All tokens at each grid](results/attribution_words.csv) · [Case margins](results/attribution_boundary.csv) · [Training sensitivity](ATTRIBUTION-PRECISION.md)

The earlier 4,096-position sample showed no changes above 33 nodes. The complete census found two. In *Alice* at position 32,338, “course” changed to “slowly”. In *Oz* at 37,186, “give” changed to “take”. The winning margins at 65,537 were 0.00000173 and 0.00000172. Double-precision application of the decoder to the generated coordinates preserved both flips. Sampling the true velocity at either grid and solving to equilibrium kept both original words. These two examples show sensitivity near ties. They do not establish that finer grids generally harm meaning.

The seven IDs are *no, never, not, nothing, nobody, neither* and *none*. Additional IDs count positions where the original token was outside the seven. A mismatch can occur in an already negative contraction. Conversely a role reversal can happen without any of the seven changing. This is a warning signal for semantic evaluation. It cannot certify meaning.

With the original contextual reader and 33 nodes, 33 of 72 requests retrieved a marked passage, 30 included one with every negative ID and position intact, and **zero** included one with all token IDs intact. Among the 34 questions with a negative ID in a marked passage, 15 located such a passage and 13 preserved its negative IDs exactly. All these counts stayed the same at 65,537. [Combined outcomes](results/attribution_joint.csv) and [individual cases](results/attribution_joint_questions.csv) score normalized tokens, short of original typography.

**The size comparison also changes at the level of words.** The two [latent records](results/storage.csv) occupy 12,211,444 bytes. Compressed normalized token IDs and boundaries occupy 130,081 bytes with exact recovery. The latent records are about 94 times as large. These payloads offer different query operations. This is a comparison for restoring words alone, before charging shared vocabulary or model costs.

## 4. A tempting improvement disappeared under a precision check

With direct reading of the latent codes, the original decoder trained on generated fields beat the original directly trained decoder by **3,003 tokens**. Regenerating both training fits recovered the published coefficients. The apparent advantage was real for the stored readers. Its attribution was fragile.

The [original probe](experiments/inversion.py) fits a linear map with an intercept to 80,859 positions in two other books. Let $X$ include the intercept column, $Y$ the target vectors and $\lambda>0$ the recorded ridge penalty. Its linear system is $(X^\top X+\lambda I)W=X^\top Y$. For any unit vector $v$,

$$
v^\top(X^\top X+\lambda I)v=\|Xv\|_2^2+\lambda\ge\lambda.
$$

We took the smallest-eigenvalue direction of each original single-precision matrix and checked it against the underlying rows in double precision. The first two stored values are impossible in exact arithmetic. The third is positive but also violates the bound.

| Training input | Penalty | From original matrix | From design rows with same penalty | From stable matrix |
|---|---:|---:|---:|---:|
| Direct | 1.114 | −0.047 | 1.121 | 1.121 |
| Analytic equilibrium | 1.137 | −1.736 | 1.137 | 1.137 |
| Generated field | 1.136 | 0.585 | 1.183 | 1.183 |

[Directional checks](results/attribution_rayleigh.csv) · [System and residuals](results/attribution_conditioning.csv) · [Independent second solution](experiments/attribution_solver.py)

The stable fits use the same ridge rule, compute products and solve in double precision, then store the result in single precision as before. Cholesky factorization agreed with the stored stable coefficients to within $1.4\times10^{-8}$. With the same direct reading, the effect of training on generated fields changed from +3,003 to **−128 tokens**. It lost four on *Alice* and 124 on *Oz*. Accuracy alone missed another tradeoff. The stable field-trained probe retained 743 negative IDs and inserted 96 elsewhere versus 740 and 124 for the direct fit.

| Training signal, always reading direct coordinates | Original arithmetic | Stable arithmetic | Stable with constant offset omitted at read time |
|---|---:|---:|---:|
| Direct | 73,084 | 73,116 | 79,074 |
| Analytic equilibrium | 72,247 | 72,972 | 79,091 |
| Generated field | 76,087 | 72,988 | 79,089 |

[All stable and original counts](results/attribution_precision.csv) · [Paired changes](results/attribution_precision_pairs.csv) · [Controls for scale and centering](results/attribution_cross.csv) · [Additional IDs](results/attribution_insertions.csv)

The offset is the intercept in the affine readout. Omitting it at test time is a post-hoc diagnostic. At that setting the three methods were within **17** correct tokens of one another. Each returned only **22 of 1,063** complete passages with all IDs intact. High average token accuracy and exact quotation quality give very different assessments of progress.

Two training dimensions were constant. An initial optional scaling diagnostic divided by their zero standard deviations, producing invalid predictions in those two scaling conditions. We rejected both outputs, mapped constant coordinates to the corresponding training mean, added finite-value checks and repeated the comparisons. The main rankings and the original probes never used this scaling.

### What is the effect of solving at read time, after the correction?

[Holding all three stable fits fixed](ATTRIBUTION-SOLVER.md) gives six comparisons. Each entry counts correctly reconstructed token positions out of 84,765.

| Signal used for training | Test intercept | Direct read | Exact equilibrium | Generated at 33 nodes |
|---|---|---:|---:|---:|
| Direct | Kept | **73,116** | 72,078 | 72,052 |
| Analytic | Kept | **72,972** | 71,769 | 71,749 |
| Generated | Kept | **72,988** | 71,780 | 71,757 |
| Direct | Removed | **79,074** | 76,841 | 76,835 |
| Analytic | Removed | **79,091** | 77,490 | 77,484 |
| Generated | Removed | **79,089** | 77,486 | 77,482 |

[Every cell by title](results/attribution_solver.csv) · [Paired contrasts](results/attribution_effects.csv)

Direct reading wins all six comparisons on these books. With the generated training signal and the original intercept convention, direct reading recovered 1,231 more tokens than solving the generated field. Replacing the generated velocity by the exact law recovered just 23 of those 1,231 net losses. The remaining 1,208 are associated with transforming the coordinates by this law. The generated reader won on 1,658 positions and lost on 2,889 against direct reading. Its change was −0.70 percentage points on *Alice* and −2.01 on *Oz*.

**Decision.** The clearest bottleneck in this pilot is the choice of operation. Further precision in field generation alone cannot close the observed gaps to direct weighting, direct reconstruction and lossless storage. This result leaves open whether another stored equation can represent a useful response at lower cost. The next test should require a changed answer when a document's meaning changes.

## How to read the evidence

[Reproduce](REPRODUCE.md#retrospective-audit-of-the-field-and-the-decoder) · [Original comparisons](results/attribution_comparisons.csv) · [Training and readout comparisons](results/attribution_cross_pairs.csv)

The comparisons use every original title, question and position. Reported net counts pool positions. Paired differences in the tables first average within each book and then weight the two titles equally. With two books, 10,000 paired whole-title bootstrap draws have only three possible compositions. The reported endpoints are the two observed title differences. They cannot establish population confidence or adjust for exploration. The 72 hand-authored questions were known before these checks. All follow-ups are retrospective. Exact word recovery here means normalized WordPiece IDs. Complete support, faithful prose, service-time gains and the three fixed word budgets require different tests.

# Can we tell who gave the coin to whom?

[Decision review](../REVIEW.md) · [Scope](ATTRIBUTION-ROLES.md) · [Every original choice](results/swaps.json) · [Original experiment](experiments/swaps.py) · [Recheck](experiments/attribution_roles.py)

> Omar passed the coin to Alice.  
> Alice passed the coin to Omar.  
> Who received the coin from Omar?

**The answer is Alice. Which sentence supports it?** The first. Reversing the direction of the question changes the correct sentence. In this example the original contextual similarity chose the first sentence twice. The quantized projection fixed the second choice. Its weighted form, the exact equation and the generated field all kept both choices.

## Two different tests

* To return a **name**, give a program only the unordered set {Alice, Omar} and the name mentioned in the question. Returning the other name succeeds on **256 of 256**. It sees neither the direction nor even the verb. This is a new diagnostic on the existing questions.
* To select a **source**, identical bags of words in each sentence provide no direction. The original tie rule selects the first sentence and gets half right. The original test scored the sentence, which is the more informative target here. Even this task has a shortcut under the fixed grammar. Select the sentence starting with the name in the question. This also gets **256 of 256**. Explicit sender matching supplies this very distinction before the field is generated.

| Source selection method | Correct choices / 256 | Both right / 128 | One right | Neither right | Choices changed from projection |
|---|---:|---:|---:|---:|---:|
| Unordered words with a fixed tie rule | 128 | 0 | 128 | 0 | 131 |
| Contextual similarity | 196 | 82 | 32 | 14 | 19 |
| Quantized projection | 195 | 79 | 37 | 12 | 0 |
| Weighted neighbors | 195 | 79 | 37 | 12 | 0 |
| Nonlinear equilibrium | 195 | 79 | 37 | 12 | 0 |
| Diffusion-generated field | 195 | 79 | 37 | 12 | 0 |
| Explicit role, then generated field | 256 | 128 | 0 | 0 | 61 |
| Same role, direct lookup | 256 | 128 | 0 | 0 | 61 |

[Recount and all pair outcomes](results/attribution_roles.csv) · [Recomputed scores under both orders](results/attribution_order.csv)

We checked the two references and both source labels per pair, the reversal and token-bag identity, and every model selection. We then interchanged the two sentences in all pairs, reran six scorers and mapped the choices back to their original source IDs. All 1,536 mapped choices were unchanged, with zero ties. These are familiar templates, not estimates of accuracy on books.

## The exact solver cannot rescue a ranking error here

For two same-chapter cells in [the original graph](src/memory.py), the four edges (self, left, right, related) point to $(0,0,1,1)$ for the first cell and $(1,0,1,0)$ for the second. With weights $(0.7,0.1,0.1,0.1)$ these reduce to $(0.8,0.2)$ and $(0.2,0.8)$.

Let $s_0,s_1$ be the original projected similarities and $b_0,b_1$ the centered, standardized, scaled and clipped scores. With just two candidates, before rounding,

$$
b_0=-b_1=0.65\,\frac{s_0-s_1}{\max(|s_0-s_1|,2\cdot10^{-5})}.
$$

Thus outside the small floor the equation sees **only the sign** of the similarity gap. Just one of the 256 questions fell below that threshold. Even there the sign is preserved. The direct weighted difference is $0.6(b_0-b_1)$.

For the nonlinear [equilibrium](src/field.py), let $T_i(x)$ be the weighted sum of hyperbolic tangents in the update for cell $i$. At the same trial state $x$,

$$
T_0(x)-T_1(x)=0.6\,[\tanh(b_0+0.45x)-\tanh(b_1+0.45x)].
$$

If $s_0>s_1$, this is strictly positive. Each $T_i$ is increasing with slope at most 0.45. At the second cell's fixed point $x_1$, $T_0(x_1)>x_1$. Since $T_0(x)-x$ strictly decreases, its unique zero must lie above $x_1$. Reversing the comparison or using equal inputs gives the other two cases. The projection, the direct weights and the exact fixed points therefore induce the same order. This argument concerns the specified two-cell topology in real arithmetic. It does not force the learned generator to behave identically. That agreement is measured.

**Consequence for the decision.** This test could detect an inaccurate solver. It could not demonstrate that a perfect solver understood a relation missing from its input ordering. And it varies the question while keeping both sentences available. A decisive test of the original premise would keep the question fixed, edit the record, include several plausible names, and require both the answer and its supporting source to change.

### Reproduce

From `bookfield/`, `python -S -m experiments.attribution_roles` checks all labels and published counts with the standard library. With the [original model and environment](README.md), `python -m experiments.attribution_roles --encode` also reruns the original and reversed inputs and checks the numerical table. `python -m pytest -q tests/test_attribution_roles.py` covers malformed records, tiny margins, ties and identical source bags. The program writes files only with `--export` and refuses to replace an existing file.

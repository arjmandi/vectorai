# From a book to a field you can query

[Research checkpoint](DECISION.md) · [Full results](STATUS.md) · [The original diagram](../resources/book-field-design.png) · [Try a field in a browser](output/Vectorai-Field.html)

**A book can define a function that answers questions. The choice of what this function returns matters more than how finely we evaluate it.** In the trial scene in *Alice*, the White Rabbit calls the first witness. The Hatter is the witness. A useful one-line answer to “Who was the first witness?” must distinguish these people. A detailed view might add who called him, how he came to court, and the original words. One of our [earlier generated summaries](../bookfield/results/narrative.csv) reversed the roles despite receiving the correct passage.

## 1. How do we link information to a differential equation?

Start with an edition $B$ and a family of permitted questions $Q$. Define the information we want as the answers $A(B,q)$, the supporting locations and the qualifications required to interpret them. Two editions can share one memory precisely to the extent that their differences do not affect those outputs. A reader that must quote any requested passage has a much stricter requirement than one that only names the first witness.

The writer maps $B$ to a finite record $M_B$. For the attention experiment this record holds learned keys $k_i$, weights $\exp(b_i)$ and values $v_i$. Encode a fresh question as query vectors. For one query $q$ and one head the simplest equation is

$$
x_i=\frac{q^\top k_i}{\sqrt d},\quad
p_i(0)=\frac{e^{b_i}}{\sum_j e^{b_j}},\quad
\dot p_i=p_i\left(x_i-\sum_jp_j x_j\right).
$$

The solution is $p_i(t)\propto\exp(b_i+t x_i)$. A read at $t=1$ returns $\sum_i p_i(1)v_i$. It is also a gradient with respect to the value probe $a$ of $\log\sum_i \exp(b_i+t x_i+a^\top v_i)$ at $a=0$. One equation family works for a whole library. **The coefficients carry the differences between books.** The equation alone cannot tell you which book it describes.

A useful check follows immediately. Swap two positions together with their keys, weights and values. The response is unchanged for every possible query. If the swap changes the story, no solver of this unaddressed function can reveal it. A [location channel](THEORY.md#411-a-gradient-for-an-exact-source-address) distinguishes passages. An additional reversible text stream permits exact quotations. We count the cost of each.

## 2. What jobs do information, equations and fields do?

| Part of the proposed system | Job in the tested system | How to check it |
|---|---|---|
| Information | Preserve roles, claims, source links, answers and wording at a chosen scope. | Ask a fresh question, swap two roles, remove a sentence, change an edition. |
| Equation and initial state | Define how attention, evidence or a decision changes with one declared parameter. | Derive the exact answer or compare with a trusted calculation. |
| Gradient or direction field | Give local numerical rates. A gradient is the vector of partial derivatives of a scalar. A direction field can be more general. | Check rates, signs and magnitudes along a trajectory. |
| Solution and decoder | Turn the computed state into an answer, ranking or supported view. | Grade both the intermediate state and the actual evidence or answer. |

The most useful display equation so far assigns credit to addresses and to groups that become useful only when read together. Its solution assigns a price to each address. Decreasing the price reveals more text while keeping the earlier evidence. [The proof](README.md#1--what-is-actually-encoded) applies to a particular class of rewards. A hard word allowance can split a group. A wrong estimate of importance can preserve the wrong idea at every level.

For the function that locates evidence, the useful projection so far has been [the value vector on both sides](evidence/BEARINGS.md). We compared a question word with each occurrence in a paragraph, integrated that score over attention strength, then combined the question words. We replaced the book's original contextual vectors with one table shared by all books, a stream of token codes and a short correction for each paragraph. We can [read this function on new questions](evidence/WIDTHS.md) after discarding the original book vectors. It returned 80.70% of the reference's first eight addresses on four novels. It does not contain every detail of the book.

On [16 larger editions](evidence/SHELVES.md) this took 41.54 MB in place of 4.40 GB of source vectors and retained 80.23% of the first eight addresses. We can [bound the integrated score](evidence/WATER.md) cheaply and check only the likely winners in full. This preserved all eight compact addresses in every search. The trained alternative found complete evidence on 95 more questions. As we increase attention strength in the [stronger model](evidence/VERTICES.md), the equation approaches the maximum for each question token. Storing how those maxima change helped a small record approximate the larger one. At twelve bytes per position it kept 81.39% of the first eight addresses. At three bytes it kept only 71.70%.

## 3. Where does a second AI create a field?

We tried three implementations. A language model emitted numerical velocities. A separately trained diffusion model predicted coefficients of a curve from an equation. A smaller regression network predicted the curve directly. A numerical solver can sample those functions wherever needed. This is the machine-readable equivalent of drawing the arrows. An illustration with only their directions can lose the speed along each path.

On [24 equations at 17 nodes](../bookfield/results/field_comparison.csv), the mean absolute errors of the recovered roots were 0.000422 for diffusion, 0.000470 for direct regression and 0.719561 for one language model prompt. These are small, structured equations. The test did not establish general mathematical drawing ability. Later, a [network with 6,992 parameters](evidence/BRUSH.md) predicted how much each of 32 additional reads could help. Its output can be plotted or integrated. The [live comparison](evidence/FORUM.md) found that a much simpler policy reached essentially the same search quality and time.

We also trained a [reader with 192,742 parameters](evidence/FEATHER.md) that writes a numerical gradient field over the words of a passage. From the question and two stored representations of each word it predicts a local target, a confidence and the strength of the link to the next word. One way to read its prediction is to run the dynamics until they settle. We can also [compute the equilibrium directly and train through it](THEORY.md#703-fitting-the-field-through-its-equilibrium). That lets us compare the result with another reader given the same inputs and one step of the same dynamics.

On 30,000 questions with the paragraph choice held fixed, the equilibrium model improved word F1 from **66.22 to 67.13**. The comparison used the same parameter count and one training seed. On AdversarialQA the estimate was −0.34 points with an interval spanning zero. Allowing [one new proposal before verification](evidence/DIVIDEND.md) then saved 1,002 full evaluations compared with our earlier adaptive reader. The added computation could cost more than those savings.

A [second experiment](evidence/JUNCTION.md) put the question's words inside the equation. Attention in both directions connects each passage position to the question. A signal can now travel between two distant mentions through the same question word. One exchange through this route raised answer F1 to **68.21** on those 30,000 questions. The matched joint equilibrium scored **67.82**. A [bound on the displayed words](THEORY.md#728-which-word-pair-is-certified) proved that 2,317 of 2,560 numerical results would survive further refinement after eight exchanges. This answers a different question from whether the selected words were correct.

## 4. Which kind of resolution helps?

- **Refine the numerical mesh.** Keep the book, equation and question fixed. On [20,328 calculations per strength](evidence/TANGENTS.md), raising the ordinary mesh from 8 to 256 steps cut numerical error from 0.0894% to below 0.000001%. Error against the original responses remained near 6.64%.
- **Give the writer more information.** Train on more directions, match derivatives, retain more coefficients, or add explicit addresses. These changes can improve the equation itself. Derivative labels reduced [between-book response error](results/tangent_pairs.csv) from 11.82% to 10.94% on the first two novels.
- **Ask to see more.** Increase the reading allowance, or inspect a particular claim. On [19 novels](evidence/SCROLL.md) linked excerpts recovered all marked sources on 14.80% of questions at 128 words and 54.27% at 4,096. A longer answer can still introduce a mistake. Check the answer as well as the citations.

## 5. How far did we push scale, and where might a gain appear?

The [first stress test](../bookfield/results/stress.csv) sampled 2,507,969,916 velocities per method. The ranking still found 33 of 72 marked passages in its first three. We also [tested 100 million positions](results/wave_scale.csv) with 100,000 impulses. Skipping empty regions helped enormously against a dense sweep. A direct sparse rule had similar speed. Both results point toward avoiding repeated work whenever the information has structure.

We then [solved and checked a path of 68.7 billion sites](evidence/STRIDE.md) and tested local queries in an implicit domain of 1.126 quadrillion sites. The latter was never traversed in full. At a tolerance of $10^{-12}$, mixed link strengths required about 93 observations per request. Very strong uniform links required exactly 57,946,452 at the midpoint for a worst-case guarantee with arbitrary unseen values in [−1, 1]. [The calculation](THEORY.md#708-the-least-possible-number-of-observations) shows which inputs remain necessary even with perfect arithmetic. These results concern a constructed numerical problem. We still have to show how to generate a sparse part of a useful language model's equation without evaluating the rest.

There is no universal threshold in words. Let $W$ be the additional cost of writing a book, and let $c_0$ and $c_1$ be comparable costs per **new** question at matched quality. With a zero-setup baseline and $W>0$, breaking even requires $c_1<c_0$ and more than $W/(c_0-c_1)$ requests. To save at least half the total cost requires $c_1<c_0/2$ and at least $W/(c_0/2-c_1)$ requests. If both systems need an index, compare $W_1+Nc_1$ with $(W_0+Nc_0)/2$ directly. A cheaper slider movement does not meet the new-question test.

**The practical design keeps three decisions separate.** Specify the meaning that must survive, how much the user wants to see, and how much computation is needed to trust the result. The largest gains so far come from keeping sources together and avoiding redundant work. A finer field helps when the solver is what limits the answer.

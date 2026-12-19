# Can we stop increasing the precision once the purchase is settled?

**16 December 2026.** [The reading task](CUBE.md) · [Decision protocol](CUBE-READ.md) · [Derivation](THEORY.md#493-how-much-does-one-imprecise-gradient-affect-two-different-views) · [Prior on cube projections](https://arxiv.org/pdf/2305.12582#page=23) · [Necessary optimality](https://ki.pwr.edu.pl/zielinski/publications/papers/ejor5.pdf)

This is a numerical diagnostic for one particular use of a predicted field. We have developed the proof before generating the new answers. The test grades have no role in selecting how much of a **previously computed forecast** must be transmitted. We will not count a saving in transmitted bits as a saving in the work of predicting the gradient.

## The question we can settle exactly

Fix the primary budget of 60% per work and the fourteen independent relative scores of the fifteen nonempty screens. All candidates share the same first- and second-stage billing conventions from the main study. Only the single purchase is optimized here. Which measurements at which precisions are sufficient to make every selected screen invariant to the remaining hidden bits? What is the worst possible regret among completions of the current code?

Take each complete, out-of-fold edge forecast as an exact binary64 vector. Recalculate its least-squares potential in rational arithmetic and subtract the value at screen 1. This is possible with a matrix of small integers divided by 96. Check against the ordinary floating solver on the same estimates. If a rounded solution changes a decision, report that. The exact solution is the target of **this diagnostic**. Leave the previously declared main analysis intact.

Compare two representations of that exact same projected prediction.

* **Field.** Transmit the 32 predicted increments. Rank the screens by projecting and solving with the current estimates at the receiver. The uncertainty of a score difference uses the distance-dependent factor of §493. Components that project away are still included in the message.
* **Direct.** At the sender, solve once and send the 14 differences on screens 2 through 15 relative to screen 1. Any two solutions differ by an arbitrary per-question constant. For the decision, no other transmitted values are needed. Direct components are allowed their own quantizer. The receiver uses no gradient for this format.

## Bits and costs

Within each work and each method select the smallest nonnegative exponent $k$ so that every transmitted value becomes an integer after multiplying by $2^k$ for the original gradient, or $3\cdot 2^k$ for the relative scores. Use the smallest common signed bit width $B$ containing these integers. Charge 16 bits for $k$ and 16 for $B$. Add $2^{B-1}$ to each integer, store as an unsigned $B$-bit word, and expose its bits from the most significant downward. After any prefix the set of possible values is an explicit interval on the integer lattice. The center need not be representable. Work with twice its value to keep the arithmetic integral. A singleton interval is exact.

At the receiver take four bits first, capped at $B$. The subsequent cumulative widths are 8, 12, 16, 24, 32, 48, 64 and finally $B$, skipping repeats. First increase the width of every question on the same schedule. Then start again and buy a deeper layer only for questions whose masks differ between the current chosen plan and the worst competitor. Already exact questions stay exact. Each question's components move together. Recompute the maximizing plan and the worst competitor at every step. Follow the same total cost and lexicographic tie rule at all resolutions. A successful certificate must reproduce the choice from the full exact vector in every coordinate.

Count all received bits including the header. In the interactive version also count a return signal of one mask bit per question per nonfinal round, reported separately. Use the same work order, question order, mask order and known price tables at both ends. They are common inputs, excluded from both message sizes. Give an explicit worst-case witness for failed certificates and check it directly by evaluating the two disagreeing plans. Also report the guard time and ordinary exact decision time. Recorded timings of this secondary numerical diagnostic are descriptive. No neural or model inference comparison is intended.

The practical comparison is with the **cheapest direct** method for the same decision. Include the price of sending the final four-bit mask per question when only a single budget will ever be needed and the sender can solve it. A forecast allows the receiver to change the budget or constraints later. A mask alone does not. A certificate at one budget does not guarantee validity at a different one.

# What must a field remember about the words of a possible answer?

[Original questions](DESIGN.md) · [Earlier position-overlap decoder](evidence/DICE.md) · [Context prediction](evidence/MAPLE.md)

A reader assigns probability one half to “red apple” and one half to “green pear.” Another reader is split equally between “red pear” and “green apple.” They agree on the frequency of every word. One says that an apple, when present, is always red. The other says it is never red. Which requests can we still answer after compressing either reader?

## Scientific question

Fix a vocabulary of $V$ words and a maximum answer length $K$. A hypothesis is a nonempty multiset, so repetitions matter. The unknown record is a probability law on these hypotheses. An allowed request supplies a proposed answer and asks how much it overlaps a random hypothesis on average. This formalizes a *specific* family of questions about an uncertain answer, separate from a model of the book itself. The application still has to generate that law from text.

1. For the standard multiset F1 score, find the smallest possible dimension for an **affine** memory that answers every such request exactly. Give a differential equation for querying the memory. Contrast the number of stored coefficients with the number of hypotheses and with a direct calculation. Include the cases with one and two vocabulary entries. Then ask how much of this apparent gain survives when the hypotheses must be contiguous quotations of a real passage.
2. Change a fraction $\eta$ of the utility to intersection over union, keeping the data and requests fixed. Determine the exact dimension needed for any $0<\eta\le1$. Explain whether this singular change in exact dimension has to be expensive **at a given tolerance**.
3. At resolution $h$, preserve all probabilities that up to $h$ specified words reach given occurrence counts, indexed by answer length. Resolution zero preserves just the length law. Compute the largest possible error of the best decoder of expected intersection over union, including nonlinear decoders. Show matching examples and a matching algorithm when $V\ge2K$. Quantify each gain in accuracy and its cost in storage. Make clear which steps refine numerical integration and which need new input information.

## Numerical checks to run before drawing conclusions

Use exact arithmetic on small vocabularies, finite fields only as rank lower bounds, and a positive-definiteness or independent upper bound for equality. Check the representational identities, explicit collisions and rank claims on all positive vocabulary and length pairs through six with at most 400 hypotheses. Enumerate multisets directly, including repeated words. Test both coefficient ranks and agreement with direct expected scores.

Compute the discrete minimax error with **rational certificates** at every length from 1 through 30 for resolutions 0 through 10 and the full order. Compare a separate exhaustive search at small sizes, test unequal lengths, and check both distributions, weights, moments and promised worst-case risk. Compare the finite errors with a continuous bound. Use the same calculations to quantify the cost of adding a 1% weight on the new query. No numerical experiment can establish the universal result. The algebra and a counterexample must support each claim.

## Relation to existing results

The expected F1 decomposition uses the ideas of [Waegeman and colleagues](https://www.jmlr.org/papers/v15/waegeman14a.html). For ordinary sets there are [low-rank upper bounds](https://proceedings.mlr.press/v119/zhang20w.html) and recent preprints on the exact ranks of [F1](https://arxiv.org/abs/2608.08399) and [Jaccard](https://arxiv.org/abs/2608.13549). An occurrence index turns each multiset into a special subset of binary indicators. We derive the dimension on this restricted domain explicitly. The resolution analysis uses the connection between [matching moments and uniform approximation](https://arxiv.org/abs/1504.01227) and an established [best reciprocal approximation](https://arxiv.org/abs/1002.1859). No priority claim is implied. The word experiment is distinct from the earlier question of agreement at the same **position**.

A low dimension is neither a bit count nor a statement that all possible questions about the original text are answered. An arbitrary nonlinear encoding of unlimited precision, a method that needs only the maximizing answer and a model that stores the original sources have different requirements.

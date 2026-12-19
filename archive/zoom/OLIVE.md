# Can we decode an answer before constructing the whole field?

[Expected word-overlap field](WALNUT.md) · [Real quotation counts](evidence/ACORN.md) · [Earlier position bound](evidence/DUEL.md)

The exact memory for every possible expected word F1 request on 2,020 passages is large. It may be cheaper to prove that a particular quotation is already best. The earlier theorem used a sufficient peak probability of 80% for all phrase lengths. Often we know both the shape of the proposed quotation and how long the alternatives might be.

## Information and decision

Take a proposed nonempty answer $A$ of normalized word length $a$ and all nonempty possible returns of length at most $K$. Two answers with the same multiset are interchangeable for F1. The underlying law is arbitrary. It may include a string that normalizes to empty, which contributes zero for every return. Account for it separately. The available information at successively finer levels is

1. Only the probability that the true answer has the same normalized bag as $A$, together with $K$.
2. Also $a$.
3. Also the mass at each possible length among the other answers.

Find the sharp condition so this information **forces** $A$ to maximize expected F1 even if every unseen word is chosen against it. Distinguish a unique maximizing bag from a tied optimum. Require the sufficiency statement to hold on any finite menu containing $A$. Require the converse on a large enough vocabulary with unrestricted competing answers up to the cap. A sufficient condition may give up early and use exact scoring at the remaining sites. Prove optimality of the condition for the information actually used. Do not equate this with a certificate of the correct human answer.

## Controls and checks

Compare with the earlier uniform 80% rule. Enumerate multisets over four words through length five, including repetitions, and check the worst difference against every rival and every possible true outcome of each length. Check adversarial distributions, exact equalities and both sides of the thresholds. For larger caps, independently maximize the response over the length of a rival and how much it overlaps $A$, and test the proposed reduction. Try at least 1,000 different length distributions up to 30. Use exact arithmetic in the checks. Include uniform, single-length and uneven laws.

In a separate reader experiment on real human answers, compare the cost of checking each condition against the complete unshortened calculation, including grouping repeated words and constructing the proposal. Leave all answer labels out of the decision. Measure actual changes of the words, misses of a true optimum, the effect of posterior resolution, and whether the utility model agrees with human answers. The proof will concern a given probability law. Learning that law is a different problem.

# Can an answer survive the removal of one sentence?

[Why ordered changes were insufficient](evidence/PALMETTO.md) · [Reader training](evidence/LOBELIA.md) · [Earlier four-paragraph test](evidence/CUBE.md) · [View construction](src/bluebell.py)

**Exploratory scientific hypothesis.** The same answer can have two different explanations. It may rely on a qualification in one sentence, or it may persist even when the sentence needed to support it is absent. The usual observations at three widths cannot distinguish those cases. Measure the effect of deleting and restoring sentences while holding the visible words, question and reader fixed. Can interactions among these effects correct answers on negation and make them more stable across widths?

## The equation

For each answer separately let $f(S)$ be the reader's score on a subset of the sentences the user can already see. With independent inclusion probabilities $p_i$, the multilinear extension is
$$
 F(p)=\sum_{S\subseteq [m]}f(S)\prod_{i\in S}p_i\prod_{i\notin S}(1-p_i).
$$
Use the field of marginal changes $\nabla F(p)$. Along the diagonal $p=t\mathbf1$, solve $dA_i/dt=\partial_i F(t\mathbf1)$ from $A_i(0)=0$. This recovers the classical Shapley decomposition of the prediction change. The sum alone is available from the endpoint scores. Test which of the individual changes, reversals, interactions and concentrations of influence explain answer errors beyond that sum. This is a question about scores assigned by a reader. A gradient alone cannot certify textual entailment.

[Owen's multilinear extension](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.18.5.64) supplies the mathematics. Related work on [source attribution in retrieval-augmented generation](https://arxiv.org/abs/2507.04480) compares document valuation and approximations. Here the prediction task is to get all related answers right using a *single* version at a time, with an explicit equal-information direct comparison.

## What will be measured?

Use the supplied passages and the existing 48, 112 and 224 word displays of CondaQA. Keep the 7,240 items, 700 passages, 2,057 groups, 1,402 complete quartets and 89 unsupported answers. An unsupported answer is an error. Include all 1,107 scope changes. Treat the question alone as an additional measurement. Use the existing grouped English model, which was a strong control at two widths on this same comparison set. This choice and all follow-ups are exploratory. Use held-passage fitting within the 1,110 development requests for model choice.

For each request generate every subset of its original visible sentence units, coalescing adjacent sentences and preserving exact text and omission markers. No edited version, target, group, hidden words or position of a hidden sentence may enter a prediction. A short view must be recoverable on its own. Check its rendered text, tokenizer input, model output and derived features. Reuse an identical observation only within the same request. Keep the original reading schedule available as a control. Report the full charge even if some measurements coincide between requests.

An input census gave 34,398, 212,830 and 833,426 subsets over the three test widths. The largest single panel has 12 sentences. Full enumeration is deliberately expensive. That limits the study to scientific identification. A useful approximation must preserve results after paying for its own evaluations. Repeating an interpolation at a finer step cannot substitute for an unobserved subset.

## Decision

Freeze feature definitions, learning rules and comparisons before fitting. Include a direct use of all the same observations, matched transformations with the intervention removed and the prior direct and field models. Check untrained scores, endpoint evidence and cheaper singleton and omission readings. Charge all observations and model calls, including expensive columns of earlier ensembles. Test gains in complete groups at **each** nonblank width and on their mean with 10,000 paired passage draws, competitor reselection and family adjustment. Report total correct, correct throughout, losses, complete scope pairs, unknown recovery and quartets. The earlier benchmarks were already inspected. This is neither a fresh book test nor a live latency claim.

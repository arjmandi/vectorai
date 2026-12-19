# Can a short answer and its longer source constrain one another?

[Full pages](CARAWAY.md) · [Common observations](CARAWAY-READ.md) · [Retrieval development](evidence/CARAWAY-LOCATE.md) · [Acceptance tests](GOALS-UPDATE.md)

Fitting and selection article labels are available. The 7,830 full-page validation answer grades are still unopened. This is a separate transfer panel and all research following the earlier explorations is exploratory. The reference-free service uses a fresh question, the stored page and every supplied long candidate. It has no way to retrieve a human label or a prior response to that question.

## Scientific hypothesis

Correct short addresses constrain which long passage can support them. Conversely, evidence for a particular long answer should lower the probability of a compelling short answer in a different passage. A paragraph can support the answer without the converse being certain. There are also questions with no literal short answer. Test whether a single distribution on compatible answers and paragraphs can exploit this asymmetry while permitting refusals, different positions and incomplete recall.

Start with positive weights $p_i$ on proposed long sources including a residual source, and $q_j$ on concrete answers and a residual no-text option. Let $K_{ij}$ indicate that a literal answer fits a source. The no-text option can use any source and the residual source can account for a missing long source. Compare independent distributions, raw product on legal pairs, one round of consistency, and a field relaxing both marginal constraints. With $0<c<1$ define
$$
 \dot u_i=-u_i-c\log\sum_j K_{ij}q_j e^{v_j},\qquad
 \dot v_j=-v_j-c\log\sum_i K_{ij}p_i e^{u_i}.
$$
The equilibrium reweights allowed pairs by $p_i q_j \exp(u_i+v_j)$. Use separate direct sums to verify any accelerated solution. The connection to [unbalanced transport scaling](https://arxiv.org/abs/1607.05816) is deliberate. The experiment is about the answer and source model, with no novelty or quality claim for the solver alone.

## Order

1. Fit predictors of long sources, answer spans and absence on 2,615 human training questions. The shared neural inputs are the [same independent shortlist](CARAWAY-READ.md) for all fits. Keep prior direct lexical and contextual scores, the raw neural span and classification logits, and a control using the full direct learned stack. Add the field signals separately. Make both sets available to both the independent and joint decision rules.
2. Freeze the coupling parameters, nested exposure rules and direct baseline menu before assessing each new policy on the 887 selection rows. Choose any refusal thresholds on these rows alone. Label development-driven adjustments. A reference-free placement must follow exact source-token coordinates, count every exposed word, preserve earlier evidence and retain the original negation guard. Report the wider guard separately. A short answer pointer must select words already visible, except a declared yes/no or refusal. Record unsupported requests, multiple-address answers, contradictory votes, pages outside the shortlist and impossible budgets.
3. Before any full-page evaluation grade, seal the complete policies and predictions. Keep the 7,830 denominator for successes. Report original exact long and short source F1, presence and refusal errors, visibility of entire answers by width, and whether a whole human short answer and its long context can be recovered together. Require paired wins against the strongest direct alternatives of the same budget at each width, reporting independent settings too. Distinguish an optimum for the surrogate from an actual gain. The two-vote rule at evaluation differs from the one-label training rule. Do not equate any of these measures with negation comprehension or a live timing result.

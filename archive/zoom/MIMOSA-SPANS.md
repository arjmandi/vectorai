# Can an internal evidence field distinguish intervals with the same ends held marginally?

[Reader inputs](evidence/MIMOSA-INPUTS.md) · [Teaching signal](MIMOSA-TEACH.md) · [Proposed test](MIMOSA.md)

Exploratory solver design, written before interval fitting. The first challenge is representing a candidate quotation without a separate model call for every pair of endpoints. Do not select candidates using the target, punctuation or a reader score in the fitting objective.

## All legal intervals before applying the view guard

An interval $[a,b)$ contains consecutive whitespace words, all in one original passage. Allow all lengths $1\le L=b-a\le224$. The same model processes the five previously committed passages for a question. Give every candidate and one empty event a joint log probability by normalizing the exponential of its score over the complete set. Multiple eligible exact labels, if any, have equal target mass. If there are none, the empty event is the training target. Do not drop the row. At inference report the empty probability and count its effect separately. Do not let a view crossing a gap earn a spurious match.

Each contextual word has four learned values $s_j,e_j,u_j,v_j$. Use $s_a+e_{b-1}$, a common score on the paragraph and a learned function of length. Use the same paragraph features and length basis for all joint models. Compare these additions to that score.

| Rule | Addition |
|---|---|
| Endpoints | Zero |
| Conditioned endpoints | $\tanh(\log(L/24)) (u_a+v_{b-1})$ |
| Average | Mean of $u$ inside |
| Two parts | Mean of $u$ plus the mean signed $v$ with first half negative and second half positive. An odd central word has sign zero. |
| Additive | $\sum u_j/24$ |
| Scaled | $\sum u_j/\sqrt{24 L}$ |
| **Transport** | $\sum (u_j + (2j+1-a-b)v_j/L)/\sqrt{24 L}$ |

The length factor and varying orientation are the intervention. All controls see the same frozen responses, and their local features can see neighboring words. Compare with independently normalized start and end prediction as an additional training control. Direct prefix sums implementing the same transport score are an exact computational equivalent. This comparison cannot demonstrate that differential equations alone changed the quality.

## Integration, training and verification

Treat the two inputs as piecewise constant between word boundaries. Accumulate their zeroth moments and the first moment of $v$ along the original word coordinate. A candidate subtracts the left state from the right and centers the first moment on the midpoint of the candidate. Verify agreement with explicit per-word summation and continuous integration. Distinguish the expressive power of the additive score from the length-scaled and oriented alternatives. Check all partial derivatives with a separate slow enumerator and finite differences, including spans of one and two words, multiple passages, ties and the empty event.

Use an exact normalizer over the full candidate set. For speed the method may keep only the highest scoring subset **after** normalization for a downstream placement method. Check top positions and retained mass against exhaustive enumeration on small inputs. Charge the omitted probability and the approximation of the final placement separately. Fitting features, regularization, optimizer, training order, stopping rule, choice of view solvers and direct comparisons will be fixed before the corresponding runs. No evaluation marks are needed to develop this numerical layer.

# Can three bits recover four directions?

**Development collection 1, 1,255 positions, 1,792 B.** Using 240 bits for relative signs reduces first-choice errors from 52 to 33 for evolving attention. A direct, frozen conditional calculation makes 32 errors. Merely choosing the individual measurement sites more frequently reduces errors to 21 for evolution and **20 for four direct updates**. This challenges the explanation based on shared observations. These are first-stage measurements before the final lift or answering. There is only one source, so no paired interval.

[Previous spelling and QA comparison](angular.md) · [All relative observations](relative-pilot.json) · [Batch experiment](angular-batch.json) · [Forward audit](relative-audit.json)

## Measurement and exact conditional control

Keep the sharper inverse, active profile, rotation one, gain 12, slope 24 and offsets up to 0.375. The header occupies 32 B and regions occupy 1,075 B. Of the 5,480 remaining signs reserve $B$ bits at the end. Use the same individual prefix with $5{,}480-B$ observations. At each position find the remaining plane with the highest response variance. Rank the positions once more by that variance. For individual measurements take the top $B$ signs. For relative measurements take the top $4B/3$ positions and split them into quadruples. The near version takes neighbors in the ranking. The spread version takes one from each quarter at the same rank within its quarter.

Let $y_i$ be the sign of the measured continuous projection relative to its plane. Within each quadruple pay three bits for $r_j=y_1 y_j$ at $j=2,3,4$. Put $r_1=1$. Both ends reproduce the groups using the integer schedule. The [wire](relative_wire.py) charges the budget, design and geometry in the fixed header. There is no private grouping file.

**There are exactly two possible orientations for each quadruple of signs.** For $s=\pm1$ the signs must be $s r_j$, and either choice satisfies the three products. The products alone can never distinguish these two. Suppose the current independent categorical input probabilities are $p_{ja}$ and candidate $a$ would give sign logit $l_{ja}$. The observed products condition these as follows, with $L_{ja}(s)=\sigma(s r_j l_{ja})$.

$$
m_j(s)=\sum_a p_{ja} L_{ja}(s),\qquad
w(s)=\frac{\prod_j m_j(s)}{\sum_{v=\pm1}\prod_j m_j(v)},\qquad
C_{ja}(p)=\sum_{s=\pm1}w(s)\frac{p_{ja} L_{ja}(s)}{m_j(s)}.
$$

This follows by summing joint likelihoods over the two disjoint possible sign vectors and normalizing. Each quartet needs two weighted passes. The formula is exact under independent candidate priors and conditional independent sign noise. The real text need not satisfy those assumptions. [Tests](test_relative.py) check all $3^4$ assignments of one small case, including a zero input mass. An individual sign uses one possible orientation. Unmeasured rows retain the incoming probabilities.

Write $P(q)$ for the recurrence and full attention update on the prefix from the [previous law](relation-law.md). The [field](relative_law.py) starts at $C(p_{\rm local})$ and follows $\dot q=C(P(q))-q$. Every derivative recomputes attention, recurrence and the orientation probabilities. Finite logits give strictly positive conditional likelihoods and denominators on the compact product of simplices. Smooth attention and the Lipschitz count floor therefore give a Lipschitz right-hand side there. The target is a probability vector, so the simplex is forward invariant by variation of constants. These statements give a unique forward solution, without guaranteeing a useful inverse. One direct observation already eliminates all orientation variables at fixed inputs.

The [derivative check](relative_audit.py) at positions 189 and 188 measures 0.27070 in one direction and −0.00209 in reverse. Removing the attention path makes the first derivative zero. At depth three, four float32 RK4 steps give relative probability error 0.000206 versus 32 float64 steps, changing no winners. Sixteen float64 steps give 0.00000124 and no flips. This verifies the numerical comparison on one record.

## Negative comparisons

All columns below count mistakes, so smaller is better. The prior column already includes exact conditional decoding of the final groups. The frozen control evaluates the initial forcing once and relaxes it analytically. The direct stacks use four full updates or sixteen fractional updates. All use the same packet body per row. [Runner](relative_pilot.py).

| Final bits | Observation | Prior | One | Frozen | Four | Sixteen | Evolving |
|---:|---|---:|---:|---:|---:|---:|---:|
| 96 | Individual | 60 | 40 | 39 | 39 | 37 | 37 |
| 96 | Near | 82 | 47 | 47 | 47 | 46 | 46 |
| 96 | Spread | 90 | 35 | 36 | 35 | 35 | 35 |
| 240 | Individual | 59 | 38 | 37 | 36 | 37 | 36 |
| 240 | Near | 95 | 45 | 46 | 40 | 40 | 41 |
| 240 | Spread | 69 | 33 | **32** | 34 | 33 | 33 |
| 456 | Individual | 95 | 54 | 53 | 52 | 52 | 52 |
| 456 | Near | 145 | 74 | 76 | 73 | 74 | 74 |
| 456 | Spread | 98 | 53 | 53 | 51 | 52 | 52 |

“Naches” survives in every field row. In the 240-bit spread trial the field gets 1,222 correct against 1,223 for the direct frozen calculation. No tested relative field strictly beats every direct control on the same body.

**Why did the individual terminal measurements also improve?** The previous algorithm works in batches of 628 sites. The final partial batch is 456. Stopping 240 bits before the end introduces a new allocation decision in that last batch. This could improve which directions are observed even if the bit itself is measured in exactly the same way. To isolate that mechanism, remove all relative bits and change only how often the next sites are chosen. The [replay](angular_batch.py) checks that the original schedule yields the same packet digest. All new schedules have a paid header choice. [Code](angular_planes.py) · [Wire](angular_wire.py).

| Sites between updates | Ambiguous with nominal target | Prior | One | Frozen | Four | Sixteen | Evolving |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 628 | 467 | 95 | 54 | 53 | 52 | 52 | 52 |
| 314 | 378 | 43 | 26 | 26 | 26 | 25 | 25 |
| 157 | 369 | 36 | 26 | 26 | 25 | 25 | 25 |
| 79 | 374 | 26 | 24 | 24 | 24 | 25 | 24 |
| 40 | 376 | 26 | 24 | 24 | 23 | 24 | 23 |
| 10 | 381 | 24 | 22 | 22 | 20 | 22 | 21 |
| 1 | 381 | 24 | 21 | 22 | 20 | 22 | 21 |

The packet still costs 1,792 bytes. Reallocating after ten measurements cuts 31 field errors and costs about 0.21 s for packing versus 0.16 s for the large batches, excluding common inverse work. Reallocating after every bit takes about 0.53 s. The number of ambiguous sites does not fully explain the improvement. The missed distinctions now have to be identified on the other development collections as well. Test the smaller batch and grouping independently on common inputs, including the full state and answer checks, before deciding whether to keep either.

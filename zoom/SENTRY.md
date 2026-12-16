# Can we protect the answers on a new stream without seeing tomorrow's questions?

A book reader estimates that a short calculation will give the same answer as the full one. Why spend more? Because even confident errors can cluster on a difficult passage. The [calibration rule](VELOCITY-RULES.md) makes an assumption about exchangeability of whole stories. The [finite survey](WITNESS.md) lets us read requests out of order. An ordinary service often has neither advantage.

## Scientific target

Take the next $N$ requests in the order received. Allow a proposed answer to use the paid history of the current request and everything observed earlier. On each proposal choose between releasing it and continuing to the full calculation. Errors count only if an incorrect offer is actually released. Aim for at most $\lfloor N/100\rfloor$ different answers from the full model with at least 95% probability over private checks. This is a whole-stream limit, with equal weight per question. It gives no individual guarantee, no certificate on each book and no assurance the full model is right.

The score and the full answer for the current request must be fixed before the choice to check it. They may depend on all previous checks. A fresh independent coin is essential. On a check, deliver the full answer. Count only those checks on which it disagrees with the offer. Raise the checking rate as discrepancies accumulate. After the last permitted discrepancy complete every remaining request.

We ask two separate questions. Can a finite integer comparison enforce the limit for any confidence function? Can a differential equation help choose **when** to spend the remaining opportunities, including on an unfamiliar collection? A wrong forecast must be allowed to make the system slow without invalidating the statistical guarantee.

## What the equation should represent

A frozen reader offers a sequence of potential early answers. For any proposed confidence threshold, its training trajectories give two estimates. How much work would be saved if nobody checked? How often would the answer disagree? Plot these points in the plane. The economically useful edge is the upper concave envelope of savings versus errors.

Store one potential for each possible number of checks that have caught an error. The potential is expected work saved over the remaining requests. Its derivative is the best immediate saving less the estimated future value lost when a check catches an error. A discrete recurrence has an exact interpretation when the number of remaining requests is known. A continuous equation has an exact interpretation with a clock and Poisson arrivals. Compare both interpretations and coarse approximations, under the same observations and guarantee. The field stores the value of further reading. The content stays in the source.

## Related work

[Gangrade, Kag, Cutkosky and Saligrama](https://proceedings.neurips.cc/paper/2021/hash/79b6245ff93841eb8c120cec9bf8be14-Abstract.html) study online decisions with feedback on abstention. [Kiyani and colleagues](https://arxiv.org/abs/2602.17633) compare weak and strong checks in reasoning. [Gibbs and colleagues, particularly §5.1](https://arxiv.org/pdf/2610.31662#page=9) use randomized audits and inverse probability estimates for total error. [Liu and colleagues](https://arxiv.org/abs/2612.06384) study adaptive verification in a cascade of judges. [Wei and Chen](https://arxiv.org/abs/1408.5497) treat the more general finite-horizon theory of continuous-time Markov decisions.

Here the contract concerns a tail probability for an absolute number of differences on a finite stream. The internal state counts detected mistakes, and a threshold can change within a deployment. We will compare with a single checking probability, an unchanging threshold, a fixed-depth reader and the earlier survey. The survey is permitted to rearrange the queue and wait for its sample. The other readers must serve each question before the next arrives. This is a local design and test. We have no priority claim for the component ideas.

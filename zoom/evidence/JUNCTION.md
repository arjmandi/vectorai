# Can attention carry information through a differential equation?

**Yes. On 30,000 questions one exchange through the question words reached 68.21 answer F1. The earlier passage equation reached 67.13. Solving the joint equation to equilibrium reached 67.82.** The one-exchange reader scored higher on all five panels. The primary hypothesis that equilibrium would win by at least one point failed.

[Equation and fit](../JUNCTION.md) · [Reading plan](../JUNCTION-READ.md) · [Proofs](../THEORY.md#720-a-question-and-passage-as-one-energy) · [Earlier reader](FEATHER.md) · [Rebuild](../REPRODUCE.md)

## Which information crossed the passage?

Imagine two references to a person many words apart. A path through adjacent words can carry information between them. A question word linked to both positions gives another route. The model predicts how strongly each word should hold its original evidence, how much adjacent passage words should exchange, and connections between question and passage words from attention in both directions. These numbers define a quadratic energy. Its negative gradient specifies how local evidence changes.

* **One exchange** takes passage information into the question, then solves the entire passage equation with that new question held fixed. This is already a global calculation.
* **Joint equilibrium** also allows information to return repeatedly. We eliminate the passage variables, solve the remaining small system on question positions and recover the passage. The gradient of the training loss uses the same symmetric solve.
* **Earlier path** has adjacent links and the same surrounding attention features. Only the new two models have question positions inside the solved system.

All readers start with the same paragraph selected by the original locator and must return words from it. The model receives question features and stored representations at each passage position. Each new network has 193,134 parameters, 392 more than the previous path. Each used the same initialization, six passes, 324,179 training pairs counted with repetitions and 2,875 validation cases. The best losses were 1.15388 after pass five for equilibrium and 1.15018 after pass six for one exchange. Each saved weight file is 776,192 bytes. We have one paired training seed.

[Joint training](../results/junction_coupled.csv) · [One exchange](../results/junction_exchange.csv) · [Model](../src/junction_net.py) · [Implicit differentiation](../src/junction.py)

## Did better numerical resolution improve the words?

The primary comparison in the last column subtracts the one-exchange model from joint equilibrium in F1 points. Intervals use 10,000 paired article resamples within panels.

| Collection | Previous path | One exchange | Equilibrium | Equilibrium advantage, 95% interval |
|---|---:|---:|---:|---:|
| Original 1 | 67.28 | 68.40 | 68.07 | −0.34 [−0.65, −0.03] |
| Original 2 | 66.49 | 67.34 | 67.01 | −0.33 [−0.71, 0.03] |
| Original 3 | 67.62 | 68.88 | 68.39 | −0.49 [−0.81, −0.19] |
| **Original pooled** | **67.13** | **68.21** | **67.82** | **−0.38 [−0.58, −0.19]** |
| SQuAD development | 72.42 | 73.07 | 72.95 | −0.12 [−0.42, 0.19] |
| AdversarialQA | 15.10 | 15.90 | 15.53 | −0.37 [−0.87, 0.21] |

On the pooled questions, joint equilibrium won 1,081 times and lost 1,282. The two answers had identical positions 26,417 times. Exact match was 53.83 for equilibrium and 54.29 for one exchange. Both had the annotated source available 87.60% of the time by construction.

An additional comparison made after the primary readout found **+1.08 points [0.83, 1.32]** for one exchange over the older path, +0.65 [0.28, 1.00] on development and +0.80 [0.14, 1.49] on AdversarialQA. The latter remains weak in absolute terms. Equilibrium also beat the previous path by 0.69 points [0.47, 0.92] on the original pool. The previous network has fewer parameters. These are familiar questions, and the intervals represent sampling of articles rather than different training seeds.

### What changes if we keep the weights?

Removing the new links from the trained joint model dropped its pooled score to 65.31, a loss of **2.51 points [2.23, 2.81]**. Keeping the links but replacing its solve by just one exchange produced 67.83, a change of +0.004 [−0.103, 0.112]. Replacing the one-exchange reader's computation by the joint solve lowered it by 0.19 [0.06, 0.32]. This separates part of the effect of training from solving at deployment. We have evidence that the models use the links. The results do not explain why one training procedure beat the other.

[All answers](../results/junction_answers.csv) · [Primary and interventions](../results/junction_differences.csv) · [Additional paired comparisons](../results/junction_contrasts.csv) · [Public article totals](../results/junction_articles.csv.gz)

## Can we prove the displayed words are already settled?

We used the **joint model only** for this numerical question. At the first 512 requests in each of five panels we froze its field and approximated its equilibrium with repeated exchanges. Compare the chosen word pair with a direct solve for the same coefficients. This experiment asks about agreement with a calculation, whereas the first experiment graded the words against human references.

A conservative check bounds every word's remaining movement by the worst residual scaled by its anchor. A tighter check first solves for how strongly each position is driven by passage anchors. It uses that to track the contribution of the question to each remaining error. Both pass the error through the trained nonlinear decoder. A candidate is certified only when its lower score wins against every other upper score under the actual tie convention. See the [local bound](../THEORY.md#727-where-the-error-in-a-question-can-reach-the-passage) and [rounding argument](../THEORY.md#728-which-word-pair-is-certified).

| Exchanges | Same answer as direct solve | Unchanged since last check but wrong | Uniform proof | Local proof |
|---:|---:|---:|---:|---:|
| 1 | 2,428 | — | 0 | 0 |
| 2 | 2,521 | 31 | 0 | 0 |
| 4 | 2,554 | 6 | 115 | 506 |
| 8 | 2,560 | 0 | 1,986 | 2,317 |
| 16 | 2,560 | 0 | 2,551 | 2,559 |
| 32 | 2,560 | 0 | 2,560 | 2,560 |

The tighter proof reduced the average exchange count at first certification from **9.67 to 7.98**. All positive checks agreed with the direct result. The ordinary and higher-precision decisions also agreed on all 2,560. Mathematical bounds use real intermediate arithmetic and the specified final rounding. We checked floating-point evaluations with a numerical allowance. No exhaustive floating-point guarantee follows from these tests.

### Where did the time go?

The direct double-precision solve took 0.409 seconds and its readout 0.607 over those 2,560 cases, after preparing the coefficients. Eight exchanges took 1.116 seconds. Checking the local bound and the readout at four successive checkpoints through eight exchanges took another 4.181 seconds, excluding initial setup. All positions were evaluated for diagnosis. These data do not establish an acceleration. The useful guarantee is that a displayed answer will survive a more accurate solve of that equation.

On the separate 43,570-question measurement, one exchange took 63.40 seconds and joint equilibrium 66.90 for model application and decoding on prepared features. Preparing the panels took 173.54 seconds once, including rebuilding original representations. We used one CPU thread, shared the device with other work and did not run repeated timed trials. Costs exclude the initial retrieval and any downstream full verifier. The two readers processed the same 6,883,939 passage positions. Independent endpoint maxima would violate the length or ordering constraint 2,498 times for the joint model. The actual decoder always searched over valid pairs.

[Steps](../results/junction_levels.csv) · [First proof](../results/junction_stopping.csv) · [Precision and cost](../results/junction_numerical.csv) · [Model timings](../results/junction_compute.csv) · [Preparation](../results/junction_preparation.csv)

**Implication for semantic zoom.** The question can enter the equation itself. More accurate integration can stabilize a choice of words. A reader still needs a representation that preserves the relevant relation, a way to locate the passage, and training that rewards the intended answer at each level of detail.

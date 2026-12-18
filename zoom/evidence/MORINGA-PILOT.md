# Can we tell how much a better placement could help?

**Yes, for a specified model of what deserves space.** On 128 unmarked fitting questions, the predicted gain left for a perfect optimizer was at most 0.00180 on average after 17 sweeps, on a scale from zero to three. A perfect optimizer could still lose to a simple rule on human answers if the prediction assigns the wrong locations high probability.

[Question](../MORINGA.md) · [Derivation](../THEORY.md#1017-a-certificate-for-multi-part-answers-at-three-resolutions) · [Solver](../MORINGA-SOLVE.md) · [Pilot design](../MORINGA-PILOT.md) · [Results](../results/moringa_pilot.csv)

## How the test works

For a fixed question the input is a distribution over quoted answers, each possibly a list. A display earns the probability of an answer once every part is visible. Sum over three expanding displays. Keep a single set of answers and probabilities throughout. This is the predicted number of widths at which a sampled answer would appear in full. Select at most three excerpts per display with 48, 112 and 224 source words in total respectively. Require the whole protected sentence around a cue. Retain the top proposed answer if it fits the small display. That pin was possible on 107 questions.

The algorithm places a charge on each part. Since a part covered early has to remain visible, its charge can be moved to a later screen. Solving each charged screen independently gives an upper bound on the best nested solution. An actual nested path gives a lower bound. Integrating a differential equation with total charge conserved redistributes charges from already visible parts to missing ones, using the current solution as feedback. Each step retains the tightest bounds seen so far. The two bounds need not meet. The charges affect the search, while the actual path is always scored against the original full proposals.

## What changed

| Rule | Sweeps | Mean feasible | Mean upper | Mean gap | Exact cases | Solver calls | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coupled | 1 | 2.27109 | 2.29262 | 0.02153 | 1 | 869 | 0.083 |
| Coupled | 5 | 2.27295 | 2.27814 | 0.00520 | 3 | 4,311 | 0.330 |
| Coupled | 9 | 2.27298 | 2.27609 | 0.00310 | 5 | 7,544 | 0.566 |
| Coupled | 17 | 2.27332 | 2.27511 | 0.00180 | 8 | 13,686 | 1.065 |
| Within each width | 17 | 2.27199 | 2.28601 | 0.01402 | 6 | 15,074 | 1.082 |
| Cyclic transfer | 17 | 2.27166 | 2.28319 | 0.01153 | 2 | 19,399 | 1.194 |
| Only endpoints | 1 | 2.26531 | 2.30000 | 0.03469 | 0 | 871 | 0.172 |
| Whole outer interval | 1 | 2.27142 | 2.63713 | 0.36570 | 0 | 903 | 0.046 |

The whole outer interval heuristic only carries the trivial bound from the total individually feasible rewards. All 128 inputs were also run at one, five and nine sweeps with both iterative controls. The 17-sweep coupled algorithm improved a feasible solution on 34 questions. The mean improvement was 0.00222. Most of the progress was a better *bound*. Its worst remaining gap was 0.04962. The nine-sweep mean gap was 0.00130 larger than at 17, just outside the prespecified 0.001 tolerance. The pilot therefore selected 17.

These scores condition on a proposal being present. The fitted outside probability averaged 73.60%. This is a model output on familiar fitting records. It cannot be used to infer the measured probability that a human answer is absent. Rounding the conditional probabilities to a total of 16,777,216 units cost an average total variation distance of 0.00000126. Exactness here applies to the integer problem.

## Checks and boundaries

[Exhaustive tests](../tests/test_moringa.py) compare the upper and lower bounds to exact mask enumeration, including protected atoms, pins and split answers. The [pilot](../experiments/moringa_pilot.py) independently checked actual positions, full rewards, every nested inclusion, cost, cut, pin and all shorter prefixes. It repeated every numerical result from the source predictions. The empirical seconds cover only the host solver calls during other work. They exclude training, reading and verification. The [full display comparison](../MORINGA-LAYOUT.md) uses the frozen selection, with all allocation controls, to check whether the lower gap predicts better results for a reader.

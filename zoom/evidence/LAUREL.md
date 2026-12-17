# Training on valid phrases failed the matched comparison

[Design](../LAUREL.md) · [Loss and proof](../THEORY.md#908-learning-from-all-admissible-quotations) · [Scores](../results/laurel_summary.csv) · [Paired article contrasts](../results/laurel_paired.csv)

**Neither primary contrast passed.** The added objective got 86.56 F1 at a quarter of passage work. The previous adapted model with the same final messages got 86.91 and an equally trained control got 86.44. The differences were −0.35 [−1.13, +0.48] and +0.12 [−0.04, +0.33] points. Both intervals include zero.

An answer has two endpoints. The earlier training loss treats them separately, even though only certain pairs can form a valid answer. We added a loss that scores complete valid pairs and an option for no answer. It also rewards sharing positions with a marked human answer. This matters when filtering removes an endpoint of the best answer. We kept the original inference rule, so the change in loss adds no new operation at query time.

## Two equal training budgets

[Continued training](../results/laurel_further_fit.csv) and [the new objective](../results/laurel_legal_fit.csv) each started from the previously adapted reader, ran 2,332 optimizer steps on exactly 74,546 pairs and used the same saved ordering and retained positions. The 37,273 positive passages included 35,991 with an available marked interval. Both charged 111.47 trillion unpadded reader multiply-adds for the forward pass, 150.31 trillion padded. These figures exclude optimization, gradients and evaluating the objectives. The recorded total times were 471 and 492 seconds respectively. Single runs do not establish the size of the overhead.

We replayed 32,768 previous choices on each development group, then scored the new weights on the same passages. The reader has the marked source and a rival as its two choices. Intervals use 10,000 paired resamples of the 48 articles in the second group. Both models kept the final messages at the two cuts.

| Fraction | Starting point | Continued training | Added interval loss | Added loss, correct source |
|---|---:|---:|---:|---:|
| 1/8 | 82.27 | 82.49 | 82.51 | 93.65% |
| **1/4** | **86.91** | **86.44** | **86.56** | **95.51%** |
| 5/16 | 87.04 | 87.43 | 87.47 | 95.90% |
| 3/8 | 87.79 | 87.87 | 87.87 | 96.00% |
| 7/16 | 88.44 | 88.50 | 88.48 | 96.39% |
| 1/2 | 88.70 | 88.96 | 88.88 | 96.78% |
| Full | 89.85 | 90.04 | 90.12 | 96.78% |

The original, unadapted full reader got 89.20 with 96.00% source accuracy. All three adapted readers cleared the observed one-point quality screen and the ideal half-work screen at seven sixteenths. The interval loss scored 0.72 points below the original full reader there [−1.88, +0.59]. With ordinary padding this setting still uses 61.72% of full reading. The 90.12 full score also shows why the choice of baseline matters. The smaller reader loses 1.64 points against its own full model.

Without the two transmissions the quarter model with the added loss got 85.77. Their estimated contribution was +0.79 [−0.04, +1.71]. The first development group gave the starting point 88.09, continued training 87.61 and the added loss 87.77 with both messages. The change is too small to justify a new objective on this evidence.

The [unrestricted solution](../THEORY.md#909-a-zero-mass-action-can-acquire-positive-weight-during-training) shows how the overlap reward can favor a correct answer even when a teacher assigns no mass there. A reader with shared endpoint logits cannot set the probability of every interval independently, and overlap in wordpiece positions can disagree with human word overlap. The [163 tests](../tests/test_laurel.py), [implementation](../src/laurel_device.py) and [article totals](../results/laurel_articles.csv) distinguish the mathematical solution, the numerical training signal and the actual answers.

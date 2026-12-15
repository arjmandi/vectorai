# Can we learn which sentences a discussion requires?

**Better confidence estimates explain most of the gain.** Requiring a nonempty answer in the training likelihood improved a three-part score by 1.45 points over the first mixture. A direct classifier trained on the same features improved it by 1.73. Teaching the reader what a complete discussion looks like helped slightly on the actual displays, especially at the middle length.

[Decision rule](../NONEMPTY.md) · [Frozen choices](../NONEMPTY-FIT.md) · [Derivation](../THEORY.md#253-learn-the-evidence-law-on-the-support-of-the-task) · [Reproduction](../REPRODUCE.md#ba-how-much-does-a-nonempty-requirement-set-help)

## A field over possible evidence sets

Suppose a contract says that a receiving party may disclose information with permission. The next sentence adds an exception. For the corresponding question we want the permission and exception together. Predicting how likely each sentence is by itself can miss this dependency. Conversely, if the contract says nothing about the subject, requiring any extract at all encourages false alarms.

We therefore separate the chance that the document discusses a topic from the distribution of which sentences are needed **given a discussion**. For a binary vector of requirements, the model adds rewards for individual sentences and for adjacent pairs. It normalizes the exponential of this sum over every nonempty subset. A backward pass and the distribution of the first required sentence give the gradient of the log normalizer in linear time. Each component is a marginal probability. We can compute how it changes along a direction without drawing the whole space or subtracting two nearly equal probabilities. A one-sentence positive example necessarily has that sentence marked. It reveals nothing about how often the topic occurs.

The shared encoder, its six-layer exit and lexical scorer supply the same observations to the main competitors. The first verdict stays fixed. Development selects the conditional fit with a constant adjacent interaction of 0.4444 and regularization 128. The direct fit uses ordinary logistic regression on discussed examples, no adjacent interaction and post-hoc correction for nonempty support. The [optimizer log](../results/nonempty_fit_one.csv) records the iteration cap on 30 of 94 fits, all at the weakest penalty. The winning penalty avoided that issue. Discrete views use the analytic endpoint of the learned law.

## What changed on the 123 official test documents?

There are 2,091 document-statement pairs. Among the 1,188 discussed pairs, 519 require one segment, 669 require several and 220 contradict the statement. Every method receives all 17 statements without a true discussion flag. For the first two columns, evaluate only discussed cases. Average precision measures ordering *within each pair*. Precision at 80% recall pools the segment scores over those pairs. Signed completion requires a correct verdict and every marked segment, averaged over 48, 112 and 224 words. The score is the equal mean of these three percentages.

| [Model](../results/nonempty_test_one.csv) | Mean AP within pairs | P at 80% recall | Signed completion | Score |
|---|---:|---:|---:|---:|
| Initial mixture | 91.60 | 73.38 | 56.82 | 73.93 |
| Correct only its distribution for nonempty support | 91.60 | 75.75 | 56.82 | 74.72 |
| Direct classifier | **91.82** | 78.15 | 57.01 | 75.66 |
| Conditional fit with independent terms | 91.66 | 76.96 | 57.10 | 75.24 |
| **Conditional fit with adjacent terms** | 91.65 | 77.30 | **57.18** | 75.38 |
| Ordinary path likelihood on discussed examples | 91.76 | **78.18** | 57.15 | **75.70** |

The [two planned tests](../results/nonempty_diff_one.csv) use 5,000 document draws with a 97.5% interval each. Against the initial mixture the difference is +1.45 points [+0.78, +2.28]. Against the direct classifier it is −0.28 [−0.52, +0.24]. We required both lower limits above zero. The primary condition fails.

Precision with silence included is an important check. Taking a conditional occupancy as a score for every pair gave 57.52% precision at 80% recall. Multiplying it by the predicted probability of a discussion raised that to 66.03%, very close to the direct model's 66.14%. A small [reporting fix](../CLARIFICATIONS.md) in the initial mixture affected only a supplementary column and elapsed times.

## Is a more complete display useful?

| Words per statement | Complete set, initial | Complete set, conditional | Signed, initial | Signed, conditional |
|---:|---:|---:|---:|---:|
| 48 | 35.69 | 35.69 | 29.63 | 29.71 |
| 112 | 75.08 | 75.76 | 63.55 | 64.39 |
| 224 | 91.41 | 91.41 | 77.27 | 77.44 |

The middle view gained ten signed successes in 1,188. Across the three lengths, multi-segment signed completion rose from 55.01 to 55.80. Contradictions stayed at 32.73. Removing interactions at display time left the three overall completion rates unchanged at the precision shown. This is a small display effect. Most of the score improvement comes from rescaling confidence across requests.

The [six-layer fit](../results/nonempty_test_early.csv) scored 74.60, versus 74.23 for its direct alternative. [Running in both directions](../results/nonempty_test_two.csv) scored 75.73, versus 75.88. These extra comparisons have different compute costs. Postprocessing begins once the feature sources already exist. For the complete service and the public evidence benchmark see [the matched reader comparison](CLEAN.md). The same test collection is reused across the contract studies.

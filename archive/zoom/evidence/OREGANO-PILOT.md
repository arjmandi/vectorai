# Can we learn to locate every part of a list?

**There are usable examples for 308 training questions with multiple components, of 385 annotated lists.** A better count estimator alone leaves many errors [inside the quotation](CHICORY.md). We have enough examples to test a different representation. A numerical test cannot tell us how well it will generalize.

[Training plan](../OREGANO.md) · [Earlier selection and exclusions](ALMOND-INPUTS.md) · [Answer decisions](../OREGANO-ANSWER.md) · [Display decisions](../OREGANO-ZOOM.md)

## Available evidence

A single quotation needs a first word and a last word. On a list those two roles describe the outside of the entire answer. Add two different roles for the end before and the start after each gap. The training code uses only valid, ordered, non-overlapping components of one original annotation inside one crop. A missing item invalidates the whole target.

| Quantity | Training | Checkpoint selection |
|---|---:|---:|
| Questions | 10,946 | 1,448 |
| One component in annotation | 3,336 | 417 |
| Several components in annotation | 385 | 54 |
| Whole answer available before length and ordering rules | 3,440 | 342 |
| Supported answer after those checks | 3,359 | 334 |
| Supported list | 308 | 37 |
| Crops with a list, counting repeated appearances | 314 | 38 |
| Questions with prompts previously seen by CUMIN | 2,536 | 324 |

The earlier rule substituted a positive fourth crop for 652 training questions. There were no substitutions at checkpoint selection. The two applications use all unmarked crops from their respective original panels. The checkpoint loss can be sensitive to just 37 supported list questions. Prompt matches are potential prior exposure. [Inputs](../results/oregano_inputs.csv) · [Order and sizes](../results/oregano_batches.csv)

On each training pass there are 40,289 negative crops, 3,114 single crops and 198, 66, 25, 14 and 11 crops for two through six components. Direct and structured learning see identical schedules. The two passes use 9,145,088 and 9,143,744 padded subword positions, each over 1,825 updates.

## What was checked?

The [forward equation](../THEORY.md#1004-an-event-equation-with-separate-exterior-and-interior-boundaries) sums the positive weight of every legal answer, including adjacency. The [derivative](../THEORY.md#1005-what-can-one-complete-visible-quotation-certify) assigns a share to its physical words. The [display solver](../native/oregano.cpp) can instead ask which complete answers a specific set of displayed runs contains.

- Across six real training batches the largest discrepancy from the independent loss calculation was 0.00000157. The largest derivative difference was below 0.000000109. Changes to masked token IDs gave zero change. Changing the padded width changed logits by up to 0.01953. We retain identical batch layouts for paired comparisons. [Numerical checks](../results/oregano_parity.csv)
- Each arm repeated six actual device updates. Gradient and model fingerprints matched within the initial pilot and on an independent replay. [Pilot](../results/oregano_pilot.csv)
- Independent enumeration on short sequences checks every positive count, two types of maximizing path, exact coordinate ties, the ordinary and count-scaled derivatives, complete displayed mass and pooled overlapping predictions. [Tests](../tests/test_oregano_field.py)

These tests qualify the implementation for the planned comparison. They provide no answer quality, evidence preservation or time advantage by themselves.

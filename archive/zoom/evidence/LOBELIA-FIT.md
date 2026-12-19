# Can a negation reader learn where the change mattered?

[Hypothesis](../LOBELIA.md) · [Losses](../LOBELIA-FIT.md) · [Checks of the encoder](LOBELIA-PILOT.md) · [Evaluation contract](../LOBELIA-GRADE.md)

**Training for the direction of a change led on development.** It recovered 370 complete groups across the three widths. Adding a local response at the edited words gave 363. Moving that local response to a different position gave 364. The three systems made different tradeoffs across widths. The designated primary remains the localized one.

## What was the model asked to learn?

A question and its versions can have different correct answers after a change in a few words. During training we can reward both correct individual decisions and a relative change in the right direction. The third signal asks whether the last attention layer contributes to that change at the words the editor actually changed. It compares ordinary classification to classification with those words removed **only from the last layer's attention to the classification token**. Everything earlier still sees them. A control moves the intervention to different positions. This is a local contribution test and cannot show what the complete reader would have done with different source words.

Every prediction at evaluation receives just one version and the current excerpt. No intervention, difference mark, partner version or label is provided to the model. The same 1,108,227 trainable parameters were available to each configuration.

| Fitting rule | Selected epoch | All correct at 48 | 112 | 224 | Out of 984 group views | Out of 3,330 individual answers |
|---|---:|---:|---:|---:|---:|---:|
| [Individual](../results/lobelia_fit_ordinary.csv) | 5 | 104 | 125 | 124 | 353 | 2,250 |
| [Group](../results/lobelia_fit_grouped.csv) | 6 | 100 | 128 | 131 | 359 | 2,250 |
| [Direction](../results/lobelia_fit_exchange.csv) | 6 | **116** | **129** | 125 | **370** | **2,269** |
| [Direction plus edit location](../results/lobelia_fit_localized.csv) | 4 | 105 | 126 | **132** | 363 | 2,261 |
| [Moved location](../results/lobelia_fit_moved.csv) | 6 | 115 | 125 | 124 | 364 | 2,256 |

There are 328 groups on 1,110 development questions. The same group can succeed at all three widths. Totals across widths are repeated observations and were used for selection. They do not provide independent test evidence. Epoch selection maximizes complete group views, then the worst width, then the individual count, then favors an earlier epoch. We independently reopened the first and selected weights and verified every resulting development score by digest.

## Budget and exclusions

Each training run made 2,497 updates over six epochs, with 4,568,038 active and 5,056,256 padded positions. The source split has 5,832 requests. We omitted from updates 92 with no supported supervision in their groups and masked unsupported answers in the remainder. Each epoch used 5,740 rows with 5,724 supported targets and the same sequence of batches in all five arms. They encountered 28,116 eligible pair presentations per configuration over the entire run. The ordinary and grouped losses leave the comparison terms unused. No development or evaluation request is removed for unsupported labels.

Total recorded training seconds per fit ranged from 1,185.41 to 1,243.89 while other research runs shared the device. These are workload receipts only. They are unsuitable for a relative inference speed claim.

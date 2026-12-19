# Who needed even one full read?

**A perfect decision before reading has more room to save than a perfect stopping decision after reading.** On the 3,072 design questions the minimum with direct scoring was 1.272 full reads. A reader that knew when to start would need 0.354 on average. A reader that knew when to stop after starting would need 0.719. Both use the answer key. Neither can be deployed.

[Question](../LEVER.md) · [Earlier lower bound](SWEEP.md) · [Derivation](../THEORY.md#681-the-separate-values-of-knowing-when-to-begin-and-when-to-stop) · [Reproduce](../REPRODUCE.md#hh-separate-the-value-of-two-decisions)

## A first read is a decision about the existing answer

Each question already has a proposed quotation, produced at a cost that is common to all these comparisons. Paying for a full read could reveal a different answer. A wrong initial answer may be expensive to fix or impossible to improve. Even if the first answer is right, a paid attempt could displace it with a worse one. We ask how many readings would be enough if we could predict the **difference the additional reading will make**.

Keep four mean scores within a point of exhaustive reading. These include F1 on late and difficult cases. Keep the existing purchase orders and let policies mix independently of the question. Each column gives the exact minimum mean number of paid reads, rounded to six decimals. Only the first cell of the first row uses ordinary information for all three decisions on a new question. All prices and mixtures are optimized in hindsight on this design set.

| Available final choice | Earlier prices | Perfect opening | Perfect stopping | Both perfect |
|---|---:|---:|---:|---:|
| Direct score | **1.272068** | **0.353969** | **0.719104** | **0.288036** |
| Oracle after a rank restriction | 1.111074 | 0.327391 | 0.709578 | 0.283908 |
| Oracle among paid answers | 0.995426 | 0.323494 | 0.663268 | 0.282337 |
| Oracle also allowed the initial answer | 0.912206 | 0.323494 | 0.609948 | 0.282337 |

The opening oracle knows in advance whether to follow a common continuation price or return the existing answer. The stopping oracle has to honor the common opening rule. Once admitted, it must buy at least one reply. It can stop after any number of consecutive purchases. With both choices perfect it can choose any depth including zero. The order and all observed replies stay fixed within each component of the lottery. A more permissive final choice expands the options for every column.

## How many questions need several replies?

| Direct score with hindsight | Zero | One | Two or more |
|---|---:|---:|---:|
| Opening only | 72.59% | 23.73% | 3.68% |
| Stopping only | 36.18% | 59.16% | 4.66% |
| Both | 74.98% | 22.49% | 2.52% |

These are rounded shares in one optimal mixture. Other optima might distribute the work differently. In direct scoring alone, knowing when to open saves 0.918 of a possible 0.984 reads, about **93%** of the achievable decline with both kinds of hindsight. Further improving the final choice reduces the 0.288 ideal by only 0.006 reads. Of the four existing answer classes, none reverses the order of the two opportunities.

The hard part is predicting which three questions out of four are safe to leave alone. The result gives no accuracy estimate for a learned predictor and no guarantee of saving the same amount on new collections. A fast predictor must also repay the cost of calculating its features.

## How we checked

The [integer calculation](../src/lever.py) scans the fee changes in the opposite direction from the [proposer](../src/lever_search.py). For perfect stopping it adds up whole groups of equal opening scores. It verifies all payment and return restrictions, four exact quality totals per mixture, and the histogram of work. Across the twelve comparisons, 42 active policies matched all 192 profile inequalities with zero gap in every cost. Tests on small cases compare both calculations with explicit choices.

[Exact bounds and depth shares](../results/lever_bounds.csv) · [Feasible mixtures](../results/lever_mix.csv) · [All price checks](../results/lever_inequalities.csv) · [Search history](../results/lever_prices.csv) · [Numerical actions](../output/lever-policies.json)

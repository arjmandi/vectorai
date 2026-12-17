# How many distinctions do real quotations require?

[Study plan](../ACORN.md) · [Unrestricted calculation](WALNUT.md) · [Proof on a restricted source](../THEORY.md#890-measure-only-distinctions-that-exist-in-the-source) · [Count table](../results/acorn_summary.csv)

**Only a 1.20× reduction in independent coordinates at 30 wordpieces.** On 2,020 passages from 48 articles, the exact memory for every expected word F1 request had 4,212,074 independent coordinates. It would take 5,036,219 to represent an arbitrary probability distribution on distinct nonempty word bags. Just one passage reached the target factor of two. The median factor was 1.152 and the middle 80% ran from 1.058 to 1.309.

## Where did the savings come from?

Start at every possible wordpiece of each stored SQuAD training passage and take every contiguous interval within the cap. Normalize each original character slice with the exact scorer. We retained repetitions within an answer. One probability law belongs to each passage.

| Distinctions at width 30 | Remaining | Eliminated at this step |
|---|---:|---:|
| All intervals | 8,233,356 | — |
| Contain at least one normalized word | 8,160,176 | 73,180 |
| Different ordered strings of normalized words | 5,079,972 | 3,080,204 |
| Different word bags | 5,038,239 | 41,733 |
| Independent expected word F1 responses | 4,214,094 | 824,145 |

The fourth row is also the rank for expected intersection over union, or a mixture that gives it any positive weight. To turn the last four rows into free probability or memory counts subtract 2,020, one per normalization constraint. For example, 8,158,156 free interval probabilities versus 4,212,074 F1 coordinates gives **1.94×**. Most of that reduction came from counting the same normalized words only once. The additional reduction from the F1 calculation is 16.36% of the distinct-bag count after normalization.

## How does resolution change the answer?

| Maximum original wordpieces | Free interval probabilities | Free bag probabilities | Free F1 coordinates | Interval / F1 | Bag / F1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 237,130 | 167,138 | 167,138 | 1.42× | 1.00× |
| 4 | 1,127,661 | 699,568 | 623,004 | 1.81× | 1.12× |
| 8 | 2,298,121 | 1,422,408 | 1,191,545 | 1.93× | 1.19× |
| 16 | 4,542,160 | 2,807,048 | 2,304,906 | 1.97× | 1.22× |
| 30 | 8,158,156 | 5,036,219 | 4,212,074 | 1.94× | 1.20× |

The larger field must remember more information overall. Its relative advantage stops growing. Each passage allows a small structured subset of all possible word combinations. The very large theoretical savings for unrestricted distributions do not translate to this setting.

## Which representation should we actually store?

At 303,735 source positions, two endpoint scores per position take **607,470** numbers. Those scores restrict which distributions are possible. Even an optimal exact affine record supporting *arbitrary* distributions for expected F1 at width 30 needs 6.93 times that many numbers. A real network also needs parameters, the index, query processing and source positions. This count cannot establish a saving in bytes or inference time. For a known endpoint model, keep that model's smaller parameters unless a different representation can justify its cost.

The [elimination](../src/acorn.py) uses integers of unbounded precision. Consecutive differences of occurrence rows make the calculation sparse. The largest absolute coefficient stored in a normalized pivot needed eight bits on this sample. We independently checked ranks modulo a prime on the first 64 passages at every width, using the original rows. The [first eight passages](../results/acorn_pilot.csv) repeated exactly in the [full run](../results/acorn_all.csv). No model judgments, questions or answer keys were used to select the intervals.

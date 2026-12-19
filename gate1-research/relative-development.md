# Does more frequent allocation help across collections?

**Yes for both readers.** Updating the allocation after about ten signs instead of about 630 adds 353 correct first choices to the plain field and 345 to the plain direct selector. The field gains 1.99 percentage points [1.63, 2.35], simultaneous [1.45, 2.53]. Direct gains 1.95 [1.59, 2.29], simultaneous [1.42, 2.44]. These are the only two positive simultaneous comparisons.

[Raw receipts](relative-development/) · [All counts](relative-development.csv) · [Paired uncertainty](relative-checks.csv) · [Selections and cost](relative-selection.json)

| Design | Evolving correct | Direct selector correct |
|---|---:|---:|
| Large batches | 16,693 | 16,722 |
| Large batches, relative ending | 16,844 | 16,875 |
| Small batches | 17,046 | 17,067 |
| Small batches, relative ending | 17,025 | 17,047 |
| Choose across six designs | 17,073 | 17,090 |

Across all options the field trails by 0.096 points [−0.226, −0.011], simultaneous [−0.328, 0]. The full search took 137.66 s including common preparation. No collection was exact. Two positions are outside the measured region. A smaller batch improves both readers, but the apparent advantage of comparisons between signs does not carry over. Check if these improvements survive the lift and questions, since the [earlier example](angular.md) lost answers while improving the state.

## Design

This follow-up includes all fourteen seen [natural relation collections](relation-blocks.json) at 1,792 B. It keeps all 17,716 cased positions, including any whose true public direction is outside the chosen region. The [screen](relative_development.py) compares initial winners on these observations. It excludes the final contextual lift, question head and fresh prompts. Treat it as exploratory even where the intervals exclude zero.

Use the [previous example](relative.md) to fix a common geometry. Cross two batch sizes, the ceiling of the length divided by two or 128, with three final designs. The plain design uses that batch size to the end. The individual design reserves 240 bits and assigns them once to the highest remaining individual plane tests. The spread design uses those same 240 bits for four-way groups covering 320 sites. The region cost, inverse and sign count are identical between designs within a collection.

The [analysis](relative_report.py) includes the same independent frequency prior, one update, frozen forcing, four full steps, sixteen fractional steps and the field in every cell. Each selector uses first-choice disagreement with the public inverse, breaking ties by mean negative log probability of that inverse. The best direct result can also select among methods. The paired draws resample all fourteen collections with replacement 10,000 times and reselect the best rival in each draw. Intervals for the full set of contrasts also use Bonferroni limits over eighteen checks.

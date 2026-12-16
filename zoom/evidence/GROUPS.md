# Can we use different head budgets without paying for the longest one?

**Yes, with a tradeoff in the number of attention calls.** The [published Qwen3-4B allocation](https://github.com/adamzweiger/compaction/blob/main/head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json) allocates between 26 and 1,740 interior slots per head at an average of 192. A rectangular implementation with one call per layer would store 3.23 times the needed number of slots. A different grouping stores just 3.28% extra while using 120 calls across 36 layers.

[Purpose](../MATCH.md) · [Grouping proof](../THEORY.md#577-optimal-execution-groups-for-unequal-lengths) · [Results](../results/match_groups.csv) · [Tradeoff curve](../results/match_frontier.csv) · [Reader](../src/match_pack.py)

| Price per additional call in slots | Calls | Positions stored | Array payload in MB | Padding |
|---:|---:|---:|---:|---:|
| 0 | 147 | 62,208 | 32.10 | 0% |
| 128 | 120 | 64,247 | 33.15 | 3.28% |
| 512 | 82 | 76,319 | 39.38 | 22.68% |
| 2,048 | 61 | 98,667 | 50.91 | 58.61% |
| 8,192 | 36 | 200,688 | 103.56 | 222.61% |

All rows keep the **same 62,208 useful positions**, including 24 intact entries per head in 288 heads. Each position stores two vectors of 128 two-byte entries and a four-byte log weight. These are decimal megabytes. The payload excludes at most 2,304 additional bytes for head permutations, the model, host metadata and temporary arrays. One call refers to one application of grouped attention in the reader, which may dispatch several hardware kernels. The prices illustrate the tradeoff. No time ratio follows from them.

The [tests](../tests/test_match_budget.py) enumerate all set partitions of short examples and compare the objective with dynamic programming. The [numerical reader tests](../tests/test_match_pack.py) compare the actual grouped calculation with an unpadded calculation one head at a time. They include nontrivial head permutations, weighted and unweighted banks, active tails and full questions. These checks cover arithmetic on controlled inputs. We will measure service performance separately and keep the external schedule distinct from an estimate built without any training-set access.

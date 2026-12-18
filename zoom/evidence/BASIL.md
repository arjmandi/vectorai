# Is there enough room in the page to keep the passages and beat the direct reader?

**Yes in principle.** With the exact answer supplied to a diagnostic search, the 48-word ceiling rose from 2,399 to 2,793 of 7,830 questions when we let the search choose new legal positions. The 112- and 224-word ceilings rose by 325 and 271. We kept every commitment. This identifies a problem in how we generate candidate excerpts. It is an upper bound, not an improvement achieved by a reader.

[Previous finite menu](SAFFRON.md) · [Frozen diagnosis](../BASIL.md) · [Exact feasibility proof](../THEORY.md#972-exact-reachability-with-current-and-future-evidence-obligations) · [Implementation](../src/basil.py)

## What would a successful system have to find?

We kept all Natural Questions evaluation rows. A hit requires one complete accepted text alternative at the original positions. Only 3,340 rows have such an alternative. We applied the same wide boundary rule and at most three excerpts. Every path has to preserve its earlier words and meet every later commitment, even when testing only the first screen.

| Number of questions with complete answers | 48 words | 112 words | 224 words |
|---|---:|---:|---:|
| Original committed layout | 2,218 | 2,483 | 2,723 |
| Current learned placement with protection | 2,239 | 2,502 | 2,726 |
| Best direct by width | 2,416 | 2,635 | 2,832 |
| Best direct with nesting and wide guard | 2,285 | 2,529 | 2,771 |
| Answer key, existing menu with protections | 2,399 | 2,591 | 2,796 |
| Answer key, any legal placement with protections | **2,793** | **2,916** | **3,067** |
| Additional hits needed for a point lead over best direct | 178 | 134 | 107 |
| Additional feasible hits over learned placement | 554 | 414 | 341 |
| Fraction needed, net of any losses | 32.13% | 32.37% | 31.38% |

A positive point difference alone would still miss the paired confidence requirement. This calculation assumes a lead of **one question** and no claim of statistical significance. The broader direct policies are allowed to ignore the wider guard or replace earlier words. They remain the main point of comparison.

## Where the opportunities are

| Change in the search with the answer key | 48 | 112 | 224 |
|---|---:|---:|---:|
| Reorder the existing safe choices perfectly | +160 | +89 | +70 |
| Add arbitrary legal positions, same obligations | +394 | +325 | +271 |
| Remove all commitments, keep wide guard | +121 | +142 | +124 |
| Relax wide guard to the earlier cue rule | +170 | +108 | +60 |
| Final ceiling, still nested and limited to three excerpts | 3,084 | 3,166 | 3,251 |

Expansion of the placement space gave a paired increase of +5.03 [4.52, 5.54], +4.15 [3.69, 4.62] and +3.46 [3.04, 3.89] percentage points in the answer-key ceilings. With protections intact those ceilings exceeded the reselected direct comparisons by +4.81 [4.11, 5.42], +3.59 [2.98, 4.09] and +3.00 [2.47, 3.51]. These are opportunity estimates from 10,000 paired normalized-title draws. The 887 selection rows and both overlap strata are reported separately. All analyses are exploratory.

## Why the first screen matters

If the question were judged on one width alone, protected placement could reach 2,887, 2,982 and 3,067. The need to preserve the answer while fitting later commitments removes 94 and 66 early opportunities. Requiring every original screen word at its corresponding width leaves exactly the original counts. There is no gain here from simply adding more words to those layouts at fixed budgets.

Requiring just the original visible human-confirmed passages and the same pointers admits 2,900, 3,046 and 3,184. The difference from keeping all public candidates is 107, 130 and 117. The system cannot know which public passage a human will endorse. Dropping all pointer obligations while preserving public passages adds only 5, 3 and 2. That isolates the cost of guarding the entire unmarked passage list.

Even perfect placement can show both a complete text answer and its complete matching passage on only 419, 1,423 and 2,338 questions under the full commitments. A claim about complete supporting context would need its own evidence.

[All counts and strata](../results/basil_eval_summary.csv) · [Resampled comparisons](../results/basil_eval_paired.csv) · [Selection counts](../results/basil_val_summary.csv) · [Minimum-cover tests](../tests/test_basil.py)

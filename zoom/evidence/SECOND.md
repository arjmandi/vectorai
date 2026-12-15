# What a different second question costs

[Timing plan](../SECOND.md) · [Changed questions](INTENT.md) · [Earlier single-turn prices](FACT-COST.md) · [All 16 methods](../results/second_test_clock.csv) · [Paired uncertainty](../results/second_test_effects.csv)

A first answer might compare two people's ages. A second question could ask for a different comparison on those same dates. The reader can check both dates against the articles and perform the newly requested operation. Storing only the previous answer would discard the useful intermediate facts.

**Result.** With 10,000 pairs, the primary reader reused facts from the previous answer on 9,578 changed requests. The second call took **3.92 seconds** in total versus 20.85 for the same reader starting again. Exact answers increased from 90.89% to 93.00%. Charging both turns and loading reduced the 5.32× gain to 1.40×. A cheaper version that also kept intermediate facts cost less still. This is a result for a particular pattern of reuse.

## The two arrivals

One origin is a public April 2Wiki development question and its ten unordered candidate articles. The second is the associated changed request from [Ho et al.](https://aclanthology.org/2023.findings-eacl.87/). Exclude the earlier diagnostic sample and the first four cases. Remove any follow-up whose normalized wording occurs among **any** of the 12,576 originals, deduplicate each side, order by the predetermined hashes and take 10,000. Caching by equal text has zero hits. The second question can ask about one previous operand. Both turns receive the articles. The reader has the previous response by conversation index and checks its version before relying on its contents.

The service begins with decoded input in memory. Two passes interleave 128-question sub-batches within randomized 512-question blocks. Times include processing and serializing answers and all the stored information for the reuse arms. The loaded weights are local. We exclude installation, training, compilation and network. The paired total below includes loading once. The first and warm columns exclude it. Each policy starts with an empty collection. Every warm arm pays its first turn in the total.

| Implementation | First, s | Save, s | Second, s | Both with load, s | Exact first | Exact second | Second aligned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full reader, new read | 37.62 | 0 | 20.85 | 59.15 | 87.31 | 90.89 | 88.72 |
| Reuse one fact where applicable | 37.62 | 0.096 | 20.07 | 58.47 | 87.31 | 92.99 | 90.67 |
| **Full compatible reuse** | 37.62 | 0.096 | 3.92 | 42.31 | 87.31 | 93.00 | 90.66 |
| Matched local reader with reuse | 36.45 | 0.095 | 3.92 | 41.06 | 86.67 | 92.73 | 90.39 |
| Four options, new read | 11.45 | 0 | 9.20 | 21.22 | 87.31 | 90.87 | 88.75 |
| **Four options with reuse** | 11.45 | 0.094 | 3.66 | 15.77 | 87.31 | 92.49 | 90.27 |
| Local, four options with reuse | 10.91 | 0.095 | 3.64 | 15.22 | 86.58 | 92.10 | 89.91 |
| One phrase, requested property stored, reuse | 8.81 | 0.095 | 3.42 | 12.89 | 85.68 | 90.33 | 88.59 |
| One phrase, all properties stored, reuse | 9.32 | 0.096 | 3.21 | 13.19 | 85.68 | 90.33 | 88.59 |

The reference answer uses normalized exact match without aliases. The edited questions do not supply a new complete proof. Alignment requires a nonempty returned set of quotations and checks **every returned fact** at the position of an original annotated triple in a support sentence. It permits a subset of the original evidence on the second turn. First-turn alignment also requires all support titles. It cannot certify that all facts needed for the changed request were supplied.

## Which gain survives?

- **Identical first reader.** The 4,579,730-byte record cost 96 ms in total. Additional neural writes went from 17,129 to 789. Answer F1 went from 93.80 to 95.04, and answers both correct and aligned went from 88.16% to 90.11%. The estimate for the warm ratio is 5.32× [5.07, 5.60]. With the initial purchase and load the ratio is 1.40× [1.38, 1.41]. Even a free second turn would give less than 1.55× in this two-turn comparison.
- **Cheaper initial reader.** Fast routing and four candidates per unresolved role cost 15.77 seconds in total with reuse, versus 21.22 fresh. Its warm speedup was 2.51× [2.44, 2.59], its total gain was 1.35× [1.32, 1.36]. Reuse gave 94.64 F1. The simpler model with the same four candidates was cheaper again, but first-turn alignment fell to 80.38% against 81.63% for the primary.
- **Cheapest acceptable competitor.** Require at most one percentage point loss in each of answer exact match, F1 and quotation alignment on **both** turns relative to full compatible reuse. Five arms qualify by their means. None of the arms that restart qualify. The four-option flow is the cheapest in both the paired and warm comparison. The primary costs 2.68 times as much with loading and is 7% slower warm. The equally equipped 16-option local model yields essentially identical warm cost, a ratio of 1.000 [0.995, 1.006]. Only the primary itself met every strict floor.

[Both passes](../results/second_test_runs.csv) gave identical response signatures. The [archived primary, fresh and first replies](../results/second_test_verification.csv) also agreed. The descriptive 95% timing intervals resample paired blocks 5,000 times with both passes averaged and load held fixed. The eligibility test uses observed quality and is not a confidence guarantee. These changes were intentionally tied to a first question. [Mixing paraphrases and changed requests](ECHO.md) tests whether the reader actually recognizes that distinction. Longer, unrelated or version-changing histories require a separate measurement.

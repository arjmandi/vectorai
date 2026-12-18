# Does the negation repair survive human-written questions?

[Plan](../LILAC.md) · [Controlled experiment](HYACINTH.md) · [CondaQA paper](https://aclanthology.org/2022.emnlp-main.598/) · [Pinned inputs](https://huggingface.co/datasets/lasha-nlp/CONDAQA/tree/3c9caa2f2f6960711e7f4d2e800581def2b6c183)

**No test item matched the two-person rule.** All 7,240 items therefore used the ordinary reader. Every contrast between either proposed repair and its fallback is exactly zero in all 10,000 paired passage draws. The apparent success on 216 controlled pairs measures a narrower capability. There were no eligible training or development items either.

## What failed with the full source visible?

Every prediction saw just the current passage and question, without truncation. No related edits, IDs, edit labels or hints about which version was original were provided. The small FLAN-T5 reader ranked yes and no by complete answer likelihood. Giving it a third choice, *don't know*, did not change any decision. The greedy reader could emit arbitrary text. We retained the 89 reference answers outside the fixed three choices and every incomplete group.

| Correct result | Available | Forced answer | Greedy answer |
|---|---:|---:|---:|
| One question | 7,240 | 3,535 (48.83%) | 2,611 (36.06%) |
| All available versions | 2,057 | 209 (10.16%) | 135 (6.56%) |
| All four versions where present | 1,402 | 82 (5.85%) | 35 (2.50%) |
| Original and paraphrase | 1,824 | 809 (44.35%) | 565 (30.98%) |
| Original and scope edit | 1,568 | 278 (17.73%) | 177 (11.29%) |
| Original and affirmative edit | 1,643 | 288 (17.53%) | 175 (10.65%) |

A particularly informative failure occurs when the correct reply **must change**. Of 1,107 scope edits requiring another answer, the forced reader held its previous answer 996 times. It also stayed fixed for 1,094 of 1,276 required changes on affirmative edits. Conversely, in the paraphrase pairs just one reference changed, yet the forced reader flipped on another 138 pairs. This distinguishes insensitivity to important changes from excessive sensitivity to irrelevant ones.

Greedy generation lost 12.76 percentage points of individual accuracy [−14.15, −11.38] and 3.60 points of all-available group correctness [−4.55, −2.67]. Draws kept the 700 original passage groups intact. Scoring standardized spacing, case and apostrophes. Also removing articles and ASCII punctuation raised the greedy result to 36.09%. No group was used for prediction.

## How far from published comparisons?

On the CondaQA test set, [NAACL 2025, Table 1](https://aclanthology.org/2025.naacl-long.413.pdf#page=6) reports 64.9% accuracy and 29.6% group consistency for RoBERTa-large, rising to 68.3% and 34.8% with two additional pretraining tasks. These numbers illustrate how much room remains. Model size, supervision and answer handling differ. Our local evaluator reports both all-available and complete-quartet measures and is not an official leaderboard.

The test used 1,574,241 input tokens before padding. Scoring the fixed alternatives took 358.78 s and greedy generation took 433.32 s in separate offline computations under concurrent load. Greedy generation reached its limit without an end marker on 38 items. On eight training cases independent scoring differed by at most 0.00000261 with no decision change. The data and predictions are local. Only anonymous counts and receipt hashes are in the release.

**Next experiment.** [Ask whether each proposed answer would be correct](../BLUEBELL.md), without a restriction on named people or clause structure. Compare with the same number of ordinary prompts. Use the same physical evidence at each width for both methods. This test remains distinct from measuring service costs or book retrieval.

[Input audit](../results/lilac_inputs.csv) · [Compute](../results/lilac_test_base.csv) · [Outcomes](../results/lilac_summary.csv) · [Anonymous passage counts](../results/lilac_groups.csv) · [Paired uncertainty](../results/lilac_paired.csv)

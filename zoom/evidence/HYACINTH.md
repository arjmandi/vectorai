# Preserving “not” is different from knowing whom it describes

[First controlled test](../FREESIA-PAIRS.md) · [Repair plan](../HYACINTH.md) · [Contrast proof](../THEORY.md#932-which-answer-does-a-complementary-role-contrast-support) · [Results](../results/hyacinth_summary.csv) · [Human transfer plan](../LILAC.md)

**A specific failure was repairable.** On 216 yes/no pairs the original small reader never answered both versions correctly. Two complementary role questions repaired all 216. A simpler direct two-question method also repaired all 216. Neither method applied to a single one of the 7,240 test examples from 700 passage families in the [transfer check](../results/lilac_inputs.csv). There is no general negation or differential-equation victory in this result.

## The failure

Consider two possible records.

- Rita did deliver the letter. Owen did **not** deliver the letter.
- Rita did **not** deliver the letter. Owen did deliver the letter.

Every word has the same frequency. Both records retain both complete sentences. The correct answer to **Did Rita deliver the letter?** changes. A system that ignores position must fail at least one version. Run the same [small reader](../FREESIA.md) in both cases. Vary 12 name pairs, six actions, the assignment of the action, the order of the names and the position of the target sentences. Add whole unrelated sentences to reach exactly 48, 112 and 224 words. Each earlier display occurs literally in the next. A separate location test exchanges two place names.

| Both versions correct | 48 | 112 | 224 | Out of 216 |
|---|---:|---:|---:|---:|
| Who acted? | 63 | 59 | 61 | 183 |
| Who did not? | 65 | 67 | 63 | 195 |
| Did the named person act? | **0** | **0** | **0** | **0** |
| Where did they act? | 66 | 69 | 68 | 203 |
| All four tests, out of 288 at each width | 194 | 195 | 192 | 581/864 |

[1,728 greedy generations](../results/freesia_paired_record.csv) used 324,624 input tokens, with no unknown token or capped answer. None of the paired inputs collided after tokenization. A nesting check caught a reversed padding sequence while preparing the examples, before generating answers. For the yes/no question every normalized output was **no**. Ordinary individual accuracy was therefore 50%. More words alone did nothing to correct it. [All original counts and paired intervals](../results/freesia_paired_results.csv) are retained.

## The intervention

For a single displayed case identify the two actor names before *did*. Do not use the position of *not* to choose. Ask who acted and who did not, and score each actor as the complete answer to each question. Out of the two assignments use the one with greater joint log likelihood. A constant preference for any given name cancels. An equally simple direct control asks “Did Rita …?” and “Did Owen …?” and subtracts their yes/no log odds. A common preference for a label then cancels. The reader sees no edited counterpart in either strategy. Both presume exactly one actor performed the action.

| Decision on the original yes/no pairs | 48 | 112 | 224 | All three widths on the same pair, of 72 |
|---|---:|---:|---:|---:|
| Greedy answer | 0 | 0 | 0 | 0 |
| Choose by likelihood of yes and no | 1 | 4 | 2 | 1 |
| Average both orders of the answer instruction | 0 | 1 | 1 | 0 |
| Use excluded actor alone, by likelihood | 66 | 67 | 63 | 62 |
| Vote using both generated names and a fallback | 64 | 65 | 64 | 59 |
| **Joint assignment** | **72** | **72** | **72** | **72** |
| Direct difference of two polar questions | 72 | 72 | 72 | 72 |
| Literal parser for this grammar | 72 | 72 | 72 | 72 |

Replacing **only** the binary answers raised complete pairs from 581 to 797 of 864 and individual answers from 1,445 to 1,661 of 1,728. The literal parser already solves all 864. On [10,000 paired name-group resamples](../results/hyacinth_paired.csv) the mean gain over the best single role was 9.26 points [1.85, 15.74], simultaneous interval [0, 17.59]. Against the strongest direct method the gain was **zero on every draw**. A degenerate interval on these 12 name groups is no guarantee about other names or constructions.

For 432 questions the joint assignment needs 864 prompts, 161,448 input tokens and 4,104 target tokens. The direct difference uses 864, 161,772 and 3,456 respectively. The [full likelihood experiment](../results/hyacinth_record.csv) evaluated 3,888 prompts and both alternatives for each. The largest sequence or first-token log likelihood discrepancy against 28 unpadded library calls was 0.00000413 with zero changes in the winning options. The grid took 130.7 seconds of measured model work under concurrent load. No twofold speedup is implied.

## Where the rule stops working

The [CondaQA authors](https://aclanthology.org/2022.emnlp-main.598/) constructed human-written contrast sets with paraphrases and changes to negation scope and polarity. Keep the current passage and question separate from the metadata, other edits and references. On the [pinned release](https://huggingface.co/datasets/lasha-nlp/CONDAQA/tree/3c9caa2f2f6960711e7f4d2e800581def2b6c183), zero of 5,832 training, 1,110 development and 7,240 test requests meet the earlier two-person grammar. Both repaired systems therefore equal the original forced choice on every example. This establishes zero applicability for that intervention. Measuring a new unrestricted intervention needs independent decisions, unknown answers, a check of every edit of a question and its own cost.

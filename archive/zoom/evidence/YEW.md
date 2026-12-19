# What does it cost to shorten one passage?

[Data plan](../YEW.md) · [Earlier reader](PINE.md) · [Tuning costs](../results/yew_tune_readers.csv) · [Comparison costs](../results/yew_check_readers.csv) · [Response auditor](../src/yew_record.py)

**Keeping a quarter of passage work used 31.8% of the original unpadded position count across layers. It still required 42.2% of the padded count.** The question and separator positions must be processed too. Batches with unequal lengths cost more again. A target rate in the passage cannot be treated as the same fraction of runtime.

Two development collections contained 2,177 and 2,020 paragraphs. For each, we selected 2,048 distinct new question strings from 48 familiar SQuAD training articles after excluding the respective earlier diagnostic. The original search made eight offers per question. We read all 16,384 candidate pairs with each of 11 readers in each collection. This gives 360,448 observed replies. The unrestricted original reader reproduced all seven fields from the ordinary grouped calls on all 32,768 pairs. Candidate positions, archives and costs can be checked against their fingerprints in the [first](../results/yew_tune_inputs.csv) and [second](../results/yew_check_inputs.csv) collections.

| Second collection | Million positions across layers | After padding | Same span as the original reader out of 16,384 |
|---|---:|---:|---:|
| Original full | 35.19 | 35.94 | 16,384 |
| Adapted full | 35.19 | 35.94 | 12,102 |
| Influence and heat, eighth | 7.19 | 10.39 | 7,016 |
| Influence and heat, quarter | 11.19 | 15.16 | 8,523 |
| Influence and heat, half | 19.19 | 25.10 | 10,392 |
| Attention, quarter | 11.19 | 15.16 | 7,729 |
| Contiguous window, quarter | 11.19 | 13.63 | 8,037 |
| Uniform depth, quarter | 11.19 | 13.63 | 8,142 |

The agreements count repeated source addresses including many paragraphs that are wrong for the question. A reader can also disagree with the original and give a better answer. The adapted full reader is an important control for that reason.

The recorded reader pass, including planning and receipt of scores, took 18.15 seconds for the quarter heat reader versus 46.74 for the full reader in the second collection. The quarter window took 16.17 seconds. The input field alone took another 2.33 seconds to predict on all eight candidates. The experiment also records planning and receipt work. These single passes include materializing diagnostic data and use a fully paid queue. They cannot establish latency for the selective service.

## Two different uses of the same observations

[Restoring missing positions](ASH.md) allows every method to use the eight replies from its own layout. [Choosing the layout at purchase](PEAR.md) instead exposes only the replies ordered by a policy and charges for them. The full data stay local. We publish the manifests, counts and measurements needed to distinguish numerical resolution from paid computation. The earlier [30,000-question wall-clock study](QUEUE-LIVE.md) remains the reference for actual service time.

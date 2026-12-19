# What changes when we score the published retrieval decisions?

[Decision review](../../REVIEW.md) · [Comparison plan](../PAIR-RELEASE.md) · [Earlier local results](LINEAGE.md) · [Reproduce](../REPRODUCE.md#rj-what-did-the-released-passage-decisions-actually-get-right)

**A small gain on HotpotQA, a substantial loss on MuSiQue and a loss on 2Wiki.** The most impressive transfer result changes sign when we compare with the released predictions. The 13-fold speedup is still reproducible against one locally executed model. These two observations answer different questions.

## Three paired external checks

| Supplied pool | Our exact sets | Authors' exact sets | Our gain [95%], points | Our wins / losses |
|---|---:|---:|---:|---:|
| HotpotQA, 7,405 | 7,231 (97.65%) | 7,204 (97.29%) | +0.36 [+0.08, +0.65] | 70 / 43 |
| MuSiQue, 1,252 two-hop | 752 (60.06%) | 1,051 (83.95%) | −23.88 [−26.68, −21.09] | 48 / 347 |
| 2Wiki, 12,576 | 12,496 (99.36%) | 12,569 (99.94%) | −0.58 [−0.72, −0.45] | 5 / 78 |

We used the [original HotpotQA indices](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/hotpot_pred_best_retr.json), [MuSiQue indices](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/musique_pred_best.json) and the [previously aligned 2Wiki indices](TWOWIKI.md). These are author-provided predictions on public development sets. This is a question-paired quality comparison. There are no timings from their machines.

Our first two rows use the same previously chosen HotpotQA reader with a 0.10% calibrated early-exit allowance. The authors give [separate training instructions](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/README.md) for each task. This is a check against the available result on each dataset. It does not isolate a training or architectural advantage. On 2Wiki our different reader predicts how many titles to return. The [published procedure](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/test_model_tmp.py) uses question type for the hop count. The tasks score support sets. No answer generation or reading of a whole collection was tested.

### Why the sign changed

Our earlier comparison ran the [released HotpotQA weights](https://github.com/canghongjian/beam_retriever/issues/1) in a local width-two port. On MuSiQue those **transferred** weights found 643 pairs. We got 752, a gain of +8.71 points. With the published MuSiQue results as the comparator the denominator stays 1,252 and the other reader has 1,051 successes. Algebraically the original 109 extra pairs are outweighed by 408 more pairs for the released output than the local port. Their output also improves set F1 from our 74.04% to 90.97%.

The paper's [Table 3](https://aclanthology.org/2024.naacl-long.96.pdf#page=7) provides an independent check. Across **all 2,417** MuSiQue-Ans development items, including the three- and four-hop questions without a local comparator here, the file recovers 1,917 sets. Both exact match (79.31%) and set F1 (90.51%) round to the reported width-two values. This provides a much stronger external reference than applying the HotpotQA model to this collection. Training data, preprocessing and checkpoints can all matter. The local transfer path joins a title directly to the passage whereas the authors' MuSiQue code inserts a period. The source of the entire 408-pair difference cannot be assigned from the outputs.

The HotpotQA file's numbers, 97.29% and 98.55%, coincide with the paper's width-**one** row. The filename alone does not establish which exact model produced it. The published wider result was 97.52%, and the locally run wider model scored 97.50% (7,220). The primary reader's difference against that local model is only **+0.15 [−0.07, +0.36]**. The simpler score-gap rule found 7,230 on HotpotQA and 752 on MuSiQue. It accounts for nearly all the primary reader's success by these measures.

[Paired comparisons](../results/pair_release_comparisons.csv) · [Release score check](../results/pair_release_authors.csv) · [All policy counts](../results/pair_release_accuracy.csv)

## Was the reader stopping too soon?

On the MuSiQue questions the early decisions accounted for **two more** correct pairs than the published output. The cases where we continued accounted for **301 fewer**.

| Stage of our decision | Questions | Ours | Released | Difference |
|---|---:|---:|---:|---:|
| Stop after lexical evidence | 65 | 65 | 65 | 0 |
| Stop after small reader | 185 | 184 | 182 | +2 |
| Continue | 1,002 | 503 | 804 | −301 |

These groups were decided by the historical model. Their difficulty differs. This is a location of errors, not an experiment that randomly assigned work. A separate breakdown by availability shows **651 vs 833** when the pair was inside the initial shortlist (904 cases) and **101 vs 218** when outside (348). Both availability and deciding among the available candidates matter.

### What better routing alone cannot fix

On this exact roster, only 858 questions have a correct answer under **any** of the 81 local policies. Credit an impossible chooser with every correct set in the initial four, too. Then 904 can succeed inside the shortlist and 121 outside it, or **1,025** in total. The [union argument](../THEORY.md#1056-the-maximum-a-choice-among-saved-readers-can-achieve) proves that no selector restricted to these alternatives can match 1,051 here. The authors succeed on 118 cases beyond that union, and the union succeeds on 92 they missed. The ceiling's deficit is −2.08 [−4.31, +0.24] points when resampling questions. The finite gap is exact. Its sign on another sample is uncertain.

[Stages](../results/pair_release_stages.csv) · [Evidence availability and hard limits](../results/pair_release_frontier.csv)

## How much speed survives?

The previous 768-question HotpotQA service ran each policy on 24 common blocks of 32. We rechecked all decisions, token counts, loads and clock entries. On exactly those requests the local port got 748 correct and the authors' saved file got 746. We attach the 817 seconds only to the port that actually ran.

| Live reader | Correct | Seconds, including required loads | Its time divided by the primary time |
|---|---:|---:|---:|
| Local width-two Beam | 748 | 817.31 | 13.02× |
| Strict joint reader | 752 | 96.08 | 1.53× |
| Simple gap, 0.10% | 752 | 67.51 | 1.08× |
| Primary, 0.10% | 752 | 62.78 | 1.00× |
| Same model, 0.25% | 752 | 54.57 | 0.87× |
| Simple gap, 0.50% | 751 | 44.62 | 0.71× |

The primary reader saved time versus the same-allowance gap rule, with a paired time ratio of 1.075 [1.017, 1.172]. The higher allowances change a risk constraint, so they are not interchangeable with 0.10% in a service promising that setting. Under a pure measured-quality decision against the local width-two reader, the 0.50% gap rule met both observed thresholds at zero and one point allowed. The primary reader took **1.41× as long** as this alternative.

We sampled whole blocks, keeping costs and quality together. The primary reader qualified on both pair measures in 9,649 of 10,000 strict draws and all 10,000 one-point draws. It met qualification and a twofold speed advantage over the cheapest eligible alternative in **zero** draws at either limit. The strict unconditioned ratio has a long upper tail when most rivals and the primary reader itself fail. Counting only favorable ratios would hide the quality failures. This narrow test prices a supplied candidate pool and two returned titles. It does not replace the 10,000-request answer service.

[Clocks for all nine policies](../results/pair_release_clocks.csv) · [Reselection](../results/pair_release_envelope.csv) · [Frequency by policy](../results/pair_release_eligibility.csv)

## Other published numbers and audit trail

[GenDec Table 2](https://arxiv.org/pdf/2402.11166#page=7) reports 98.02% exact and 99.17% F1 on HotpotQA, higher than our 97.65% and 98.77%. These cannot both be scores with our fixed pair convention. With exactly two gold and two returned items, an incorrect answer gets F1 of at most 50%. Even allowing for rounding, 98.02% exact permits at most 99.0125% F1. Also, no integer count of successes on 7,405 questions rounds to 98.02%. A different output cardinality, weighting, denominator or averaging rule might explain this. Without aligned outputs this is a published reference, with no paired claim in either direction. [Derivation](../THEORY.md#1060-are-two-reported-retrieval-scores-compatible-with-choosing-a-pair) · [Rounding check](../results/pair_release_figures.csv)

* We checked both Git blobs, all file digests, unique IDs, every predicted index, hop counts and the candidate position maps. The primary HotpotQA download host did not resolve. The [first public JSON copy](https://huggingface.co/datasets/namlh2004/hotpotqa/blob/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json) and a [second copy](https://huggingface.co/datasets/RAGLAB/data/blob/83ec19575bcf252a53a82f68eda4a8921924ca45/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json) decoded identically. Every source title, paragraph and position matched the local published validation data. No held-out question string hash matched any local HotpotQA training string. This does not address exposure in external model training.
* [MuSiQue](https://github.com/StonyBrookNLP/musique) was scored by paragraph position. On the two-hop subset, 665 pools have repeated titles. Using titles instead would falsely credit 38 more sets in the authors' file. We kept the strict position-based score. No item was dropped.
* We ran 10,000 paired question resamples with all compared scores held together. Grouping by repeated normalized question texts on MuSiQue (1,249 distinct) gave −23.88 [−26.64, −21.04]. Clocks use 10,000 block draws. Intervals above are pointwise 95% percentile intervals. The files include simultaneous bands across exact and set F1 per comparison. These are exploratory checks of familiar development questions.

[Public inputs and pinned URLs](../results/pair_release_sources.csv) · [Local inputs](../results/pair_release_local_inputs.csv) · [Alignment](../results/pair_release_roster.csv)

**Recommendation.** Keep the adaptive early screen as a separate reading-system result. Its value has to be judged with a strong downstream reader, equal risk limits and measured total cost. The previous performance against a transferred model cannot establish leadership. Neither the early screen nor the local Beam comparator requires the original differential-equation solver.
